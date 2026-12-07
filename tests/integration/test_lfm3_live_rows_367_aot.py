"""CPU offline AOT + SM12x GPU verification for #367 LFM3 1.7B NVFP4 ``*d_live_rows`` decode kernels."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]


def _run_cpu_py(code: str, tmp_path: Path, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_lfm3_live_rows_aot_export_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header validation, zero-spill cubin audit, and fail-closed checks."""
    code = rf"""
import inspect
import re
import struct
import subprocess
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import lfm3, pointwise
from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, _StreamNvfp4A4Route, compile_fp8_moe_aot
from b12x.integration.cuteafd._fp8_moe_kernels import MoeCombine, MoePrep
from b12x.integration.cuteafd.inkling2_glue import _Pack, _PackFp8, _PackInt

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

# 1. Verify internal live_rows_ptr signatures and untouched non-live __call__ signatures.
for cls, method in (
    (lfm3.ShortConv, "_launch"),
    (lfm3.ShortConv, "convolve"),
    (lfm3.ShortConv, "commit"),
    (lfm3._Rotary, "_launch"),
    (lfm3._Rotary, "kernel"),
    (lfm3._Embedding, "_launch"),
    (lfm3._Embedding, "kernel"),
    (lfm3._FullGqa, "_launch"),
    (lfm3._SlidingGqa, "_launch"),
    (lfm3._Lfm3RmsNorm, "_launch"),
    (lfm3._Lfm3RmsNorm, "kernel"),
    (lfm3._Lfm3PostNormResidual, "_launch"),
    (lfm3._Lfm3PostNormResidual, "kernel"),
    (lfm3._Lfm3PostNormResidualPreNorm, "_launch"),
    (lfm3._Lfm3PostNormResidualPreNorm, "kernel"),
    (lfm3._QkvPostCore, "kernel"),
    (lfm3._QkvgPost, "_launch"),
    (lfm3._QkvPost, "_launch"),
    (lfm3._GatedSplitMerge, "_launch"),
    (lfm3._GatedSplitMerge, "kernel"),
    (lfm3._SlidingCommitAndGate, "_launch"),
    (lfm3._SlidingCommitAndGate, "kernel"),
    (lfm3._FullGqaGated, "_launch"),
    (lfm3._SlidingGqaGated, "_launch"),
    (_Pack, "_launch"),
    (_Pack, "kernel"),
    (_PackFp8, "_launch"),
    (_PackFp8, "kernel"),
    (_PackInt, "_launch"),
    (_PackInt, "kernel"),
    (MoePrep, "_launch"),
    (MoePrep, "kernel"),
    (MoeCombine, "_launch"),
    (MoeCombine, "kernel"),
    (_StreamNvfp4A4Route, "_launch"),
):
    sig = inspect.signature(getattr(cls, method))
    assert "live_rows_ptr" in sig.parameters, f"{{cls.__name__}}.{{method}} missing live_rows_ptr"
    assert sig.parameters["live_rows_ptr"].default is None, f"{{cls.__name__}}.{{method}} default not None"

for cls in (
    lfm3.ShortConv, lfm3._Rotary, lfm3._Embedding, lfm3._FullGqa, lfm3._SlidingGqa,
    lfm3._Lfm3RmsNorm, lfm3._Lfm3PostNormResidual, lfm3._Lfm3PostNormResidualPreNorm,
    lfm3._QkvgPost, lfm3._QkvPost, lfm3._GatedSplitMerge, lfm3._SlidingCommitAndGate,
    lfm3._FullGqaGated, lfm3._SlidingGqaGated, _Pack, _PackFp8, _PackInt,
    MoePrep, MoeCombine, _StreamNvfp4A4Route,
):
    call_sig = inspect.signature(cls.__call__)
    assert "live_rows_ptr" not in call_sig.parameters, (
        f"{{cls.__name__}}.__call__ must stay unchanged for byte-exact non-live .h preservation"
    )

# 2. Full LFM3 decode program inventory (all 41 LFM3/NVFP4 decode programs + legacy/ungated variants + 8 projections).
cases = [
    ("rms_norm", lambda live: lfm3.compile_rms_norm(width=2048, eps=1e-5, live_rows=live)),
    ("post_norm_residual", lambda live: lfm3.compile_post_norm_residual(width=2048, eps=1e-5, live_rows=live)),
    ("post_norm_residual_pre_norm", lambda live: lfm3.compile_post_norm_residual_pre_norm(width=2048, eps=1e-5, live_rows=live)),
    ("tp1_embed", lambda live: lfm3.compile_embedding(vocab=128000, live_rows=live)),
    ("tp2_embed", lambda live: lfm3.compile_embedding(vocab=64000, live_rows=live)),
    ("tp1_conv", lambda live: lfm3.compile_short_conv(channels=2048, max_rows=64, live_rows=live)),
    ("tp2_conv", lambda live: lfm3.compile_short_conv(channels=1024, max_rows=64, live_rows=live)),
    ("tp1_ffn", lambda live: compile_fp8_moe_aot(
        g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1), route="stream", max_rows=64, wire=False, live_rows=live)),
    ("tp2_ffn", lambda live: compile_fp8_moe_aot(
        g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(2), route="stream", max_rows=64, wire=False, live_rows=live)),
]
for world in (1, 2):
    kv_heads = 4 // world
    for fmt in ("bf16", "fp8", "i8", "i8:i4", "i4"):
        tag = fmt.replace(":", "_")
        cases.append((
            f"tp{{world}}_qkvg_post_full_{{tag}}",
            lambda live, kh=kv_heads, f=fmt: lfm3.compile_qkv_post(
                kv_heads=kh, fmt=f, active_pairs=32, with_gate=True, live_rows=live),
        ))
        cases.append((
            f"tp{{world}}_full_gated_{{tag}}",
            lambda live, kh=kv_heads, f=fmt: lfm3.compile_gqa_gated(
                kv_heads=kh, fmt=f, max_rows=64, sliding=False, live_rows=live),
        ))
        if fmt in ("bf16", "fp8", "i8"):
            cases.append((
                f"tp{{world}}_qkvg_post_swa_{{tag}}",
                lambda live, kh=kv_heads, f=fmt: lfm3.compile_qkv_post(
                    kv_heads=kh, fmt=f, active_pairs=64, with_gate=True, live_rows=live),
            ))
            cases.append((
                f"tp{{world}}_swa_gated_{{tag}}",
                lambda live, kh=kv_heads, f=fmt: lfm3.compile_gqa_gated(
                    kv_heads=kh, fmt=f, max_rows=64, sliding=True, live_rows=live),
            ))

# Ungated & legacy lfm3.py helpers
cases.extend([
    ("tp1_qkv_post_full_fp8", lambda live: lfm3.compile_qkv_post(
        kv_heads=4, fmt="fp8", active_pairs=32, with_gate=False, live_rows=live)),
    ("tp2_qkv_post_swa_bf16", lambda live: lfm3.compile_qkv_post(
        kv_heads=2, fmt="bf16", active_pairs=64, with_gate=False, live_rows=live)),
    ("rotary_h16_p32", lambda live: lfm3.compile_rotary(heads=16, active_pairs=32, live_rows=live)),
    ("rotary_h4_p64", lambda live: lfm3.compile_rotary(heads=4, active_pairs=64, live_rows=live)),
    ("kv_pack_bf16", lambda live: lfm3.compile_kv_pack(kv_heads=4, fmt="bf16", live_rows=live)),
    ("kv_pack_fp8", lambda live: lfm3.compile_kv_pack(kv_heads=4, fmt="fp8", live_rows=live)),
    ("kv_pack_i8", lambda live: lfm3.compile_kv_pack(kv_heads=4, fmt="i8", live_rows=live)),
    ("kv_pack_i8_i4", lambda live: lfm3.compile_kv_pack(kv_heads=2, fmt="i8:i4", live_rows=live)),
    ("kv_pack_i4", lambda live: lfm3.compile_kv_pack(kv_heads=2, fmt="i4", live_rows=live)),
    ("gqa_full_bf16", lambda live: lfm3.compile_gqa(kv_heads=4, fmt="bf16", max_rows=64, sliding=False, live_rows=live)),
    ("gqa_full_i8", lambda live: lfm3.compile_gqa(kv_heads=4, fmt="i8", max_rows=64, sliding=False, live_rows=live)),
    ("gqa_swa_bf16", lambda live: lfm3.compile_gqa(kv_heads=4, fmt="bf16", max_rows=64, sliding=True, live_rows=live)),
    ("gqa_swa_fp8", lambda live: lfm3.compile_gqa(kv_heads=2, fmt="fp8", max_rows=64, sliding=True, live_rows=live)),
])

# Also audit representative LFM3 BF16 projection shapes (already live from #347).
for w_in, w_out in ((2048, 3088), (2048, 6144), (1024, 2048), (2048, 128000)):
    cases.append((
        f"linear_{{w_in}}_{{w_out}}",
        lambda live, wi=w_in, wo=w_out: pointwise.compile_bf16_projection_aot(
            width=wi, outputs=wo, live_rows=live),
    ))

def extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf_magic = b"\x7fELF"
    elf64_le = b"\x7fELF\x02\x01"
    images = []
    offset = 0
    while (offset := blob.find(elf_magic, offset)) != -1:
        start = offset
        offset += 4
        if len(blob) - start < 64:
            continue
        view = memoryview(blob)[start:]
        if bytes(view[:6]) != elf64_le or struct.unpack_from("<H", view, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", view, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", view, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for idx_s in range(shcount):
            entry = shoff + idx_s * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for idx_p in range(phcount):
            entry = phoff + idx_p * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        images.append(bytes(view[:end]))
        offset = start + end
    return images

def audit_object_res_usage(obj_path: Path, scratch_dir: Path) -> list[tuple[str, int, int, int, int]]:
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no embedded CUDA cubins found in {{obj_path}}"
    rows = []
    for ci, cubin in enumerate(cubins):
        cubin_path = scratch_dir / f"{{obj_path.stem}}_{{ci}}.cubin"
        cubin_path.write_bytes(cubin)
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_path)], text=True)
        cur_fn = None
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                cur_fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and cur_fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((
                    cur_fn,
                    int(vals["REG"]),
                    int(vals.get("STACK", "0")),
                    int(vals.get("SHARED", "0")),
                    int(vals.get("LOCAL", "0")),
                ))
                cur_fn = None
    assert rows, f"no GPU functions found in {{obj_path}}"
    return rows

def extract_wrapper_params(header_path: Path, sym: str) -> list[str]:
    text = header_path.read_text()
    m = re.search(rf"int32_t\s+cute_dsl_{{re.escape(sym)}}_wrapper\s*\(([^)]*)\)", text, re.S)
    assert m is not None, f"wrapper declaration not found in {{header_path}}"
    return [p.strip() for p in m.group(1).split(",") if p.strip()]

out_dir = Path({str(tmp_path)!r}) / arch
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

with exportable_compilation():
    for label, build in cases:
        base = build(False)
        live = build(True)

        assert "live_rows_ptr" not in [o.name for o in base.operands], label
        assert "live_rows" not in base.geometry, label

        assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
        assert live.operands[-1].role == "in", label
        assert live.operands[-1].align == 4, label
        assert live.operands[-1].dtype == torch.int32, label
        assert live.scalars == base.scalars, label
        assert live.geometry.get("live_rows") is True, label
        assert {{k: v for k, v in live.geometry.items() if k != "live_rows"}} == base.geometry, label

        sym_base = f"{{label}}_base"
        sym_live = f"{{label}}_live"
        base.export_to_c(str(out_dir), sym_base, sym_base)
        live.export_to_c(str(out_dir), sym_live, sym_live)
        validate_exported_header(base, out_dir / f"{{sym_base}}.h", sym_base)
        validate_exported_header(live, out_dir / f"{{sym_live}}.h", sym_live)

        if not label.startswith("linear_"):
            assert "_None(" not in (out_dir / f"{{sym_base}}.h").read_text(), label

        base_params = extract_wrapper_params(out_dir / f"{{sym_base}}.h", sym_base)
        live_params = extract_wrapper_params(out_dir / f"{{sym_live}}.h", sym_live)
        n_base_ops = len(base.operands)
        assert len(live_params) == len(base_params) + 1, (label, base_params, live_params)
        assert base_params[1 : 1 + n_base_ops] == live_params[1 : 1 + n_base_ops], label
        assert base_params[1 + n_base_ops :] == live_params[2 + n_base_ops :], label
        assert "*" in live_params[1 + n_base_ops], (label, live_params[1 + n_base_ops])

        base_res = audit_object_res_usage(out_dir / f"{{sym_base}}.o", cubin_dir)
        live_res = audit_object_res_usage(out_dir / f"{{sym_live}}.o", cubin_dir)
        assert len(live_res) <= len(base_res), f"{{label}}: duplicate kernels ({{len(live_res)}} > {{len(base_res)}})"
        if label in ("tp1_ffn", "tp2_ffn"):
            # Live NVFP4 A4 FFN: one invariant 16-row-chunk route (9 kernels: MoePrep,
            # ChunkRowsA4, the three SM-scaled sparse gate/up and three sparse down N tiles,
            # MoeCombine); the exact program's wide 128-row gate/up and down are never built.
            assert len(live_res) == 9, f"{{arch}} {{label}}: expected 9 invariant live FFN kernels, got {{live_res}}"
            assert len(base_res) == 11, f"{{arch}} {{label}}: expected 11 exact FFN kernels, got {{base_res}}"
        base_max_stack = max(r[2] for r in base_res)
        live_max_stack = max(r[2] for r in live_res)
        for fn, reg, stack, shared, local in live_res:
            assert local == 0, (
                f"{{arch}} {{label}} live {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
            )
            is_legacy_mimo_fp8_attn = "_mimo_kernelsMimoGqaAttention" in fn and ("_fp8" in label)
            if not is_legacy_mimo_fp8_attn:
                assert stack == 0, (
                    f"{{arch}} {{label}} live {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
                )
        assert live_max_stack <= base_max_stack, (
            f"{{arch}} {{label}}: live STACK ({{live_max_stack}}) regressed vs base STACK ({{base_max_stack}})"
        )
        print(
            f"AUDIT {{arch}} {{label}}: base_k={{len(base_res)}} live_k={{len(live_res)}} "
            f"base_reg={{max(r[1] for r in base_res)}} live_reg={{max(r[1] for r in live_res)}} "
            f"base_stack={{base_max_stack}} live_stack={{live_max_stack}} LOCAL=0",
            flush=True,
        )

# 3. Fail-closed checks: non-bool live_rows and prefill / unsupported fp8_moe routes.
for bad in (1, 0, "true", None):
    for desc, fn in (
        ("short_conv", lambda b=bad: lfm3.compile_short_conv(channels=2048, max_rows=64, live_rows=b)),
        ("rotary", lambda b=bad: lfm3.compile_rotary(heads=16, active_pairs=32, live_rows=b)),
        ("kv_pack", lambda b=bad: lfm3.compile_kv_pack(kv_heads=4, fmt="bf16", live_rows=b)),
        ("embedding", lambda b=bad: lfm3.compile_embedding(vocab=128000, live_rows=b)),
        ("gqa", lambda b=bad: lfm3.compile_gqa(kv_heads=4, fmt="bf16", max_rows=64, live_rows=b)),
        ("rms_norm", lambda b=bad: lfm3.compile_rms_norm(width=2048, live_rows=b)),
        ("post_norm_residual", lambda b=bad: lfm3.compile_post_norm_residual(width=2048, live_rows=b)),
        ("post_norm_residual_pre_norm", lambda b=bad: lfm3.compile_post_norm_residual_pre_norm(width=2048, live_rows=b)),
        ("qkv_post", lambda b=bad: lfm3.compile_qkv_post(kv_heads=4, fmt="bf16", active_pairs=32, live_rows=b)),
        ("gqa_gated", lambda b=bad: lfm3.compile_gqa_gated(kv_heads=4, fmt="bf16", max_rows=64, live_rows=b)),
        ("fp8_moe", lambda b=bad: compile_fp8_moe_aot(
            g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1), route="stream", max_rows=64, wire=False, live_rows=b)),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"{{desc}} did not reject non-bool live_rows={{bad!r}}")

for desc, fn in (
    ("lfm3_ffn_prefill", lambda: compile_fp8_moe_aot(
        g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1), route="prefill", max_rows=64, wire=False, live_rows=True)),
    ("lfm3_ffn_row_addresses", lambda: compile_fp8_moe_aot(
        g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1), route="stream", max_rows=64, wire=False, row_addresses=True, live_rows=True)),
    ("lfm3_ffn_core_only", lambda: compile_fp8_moe_aot(
        g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1), route="stream", max_rows=64, wire=False, core_only=True, live_rows=True)),
    ("fp8_mimo_decode", lambda: compile_fp8_moe_aot(
        g=GEOMETRIES["mimo"].with_tp(4), route="decode", max_rows=64, wire=True, live_rows=True)),
    ("fp8_mimo_prefill", lambda: compile_fp8_moe_aot(
        g=GEOMETRIES["mimo"].with_tp(4), route="prefill", max_rows=256, wire=True, live_rows=True)),
    ("mxfp4_mimop_stream", lambda: compile_fp8_moe_aot(
        g=GEOMETRIES["mimop"].with_tp(2), route="stream", max_rows=64, wire=False, live_rows=True)),
    ("nvfp4_dyn_inkling2", lambda: compile_fp8_moe_aot(
        g=GEOMETRIES["inkling2_nvfp4"].with_tp(4), route="stream", max_rows=64, wire=False, live_rows=True)),
):
    try:
        fn()
    except ValueError:
        pass
    else:
        raise AssertionError(f"{{desc}} did not fail closed for live_rows=True")

assert not torch.cuda.is_initialized()
print(f"TOTAL_AUDITED={{len(cases)}}")
print("OK")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


def test_lfm3_ffn_scratch_layout_and_invariant_route(tmp_path: Path):
    """Pure-CPU regression for Review #911: compiled-capacity metadata scratch extent & invariant live W4A4 route.

    The live route cuts grouped rows into 16-row chunks and runs only the sparse tile_m=16
    kernels; one tile_rows binds MoePrep, the chunk stride, scratch_bytes and reply_layout."""
    code = r"""
import os
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._fp8_moe_kernels import meta_words
from b12x.integration.cuteafd._fp8_moe_stream import STREAM_TILE_M, stream_max_tiles
from b12x.integration.cuteafd.fp8_moe import (
    A4_LIVE_TILE_ROWS,
    GEOMETRIES,
    _Fp8MoeLive,
    _StreamNvfp4A4Route,
    _align,
    compile_fp8_moe_aot,
    fp8_moe_reply_layout,
    fp8_moe_scratch_bytes,
)

describe_target("sm120")
assert A4_LIVE_TILE_ROWS == 16

def expected_a4_layout(g, max_rows: int, bucket: int, fused: bool, tile_rows: int = STREAM_TILE_M) -> tuple[int, int, int]:
    rows = max(int(bucket), 1)
    pairs = rows * g.top_k
    # Independent restatement of the runtime formula: ceil(pairs / T) + min(E, pairs) chunks.
    live_tiles = -(-pairs // tile_rows) + min(g.experts, pairs)
    assert live_tiles == stream_max_tiles(g.experts, pairs, tile_rows)
    padded = live_tiles * tile_rows
    compiled_tiles = -(-(int(max_rows) * g.top_k) // tile_rows) + min(g.experts, int(max_rows) * g.top_k)
    meta_bytes = _align(4 * meta_words(g.experts, compiled_tiles))
    pair_row_at = meta_bytes
    pair_pos_at = pair_row_at + _align(pairs * 4)
    xq_at = pair_pos_at + _align(pairs * 4)
    xs_at = xq_at + _align(padded * g.hidden // 2)
    gate_at = xs_at + _align(padded * g.hidden // 16)
    split = 0 if fused else pairs * g.slice * 2
    up_at = gate_at + _align(split)
    aq_at = up_at + _align(split)
    as_at = aq_at + _align(padded * g.slice // 2)
    y_at = as_at + _align(padded * g.slice // 16)
    total = y_at + _align(pairs * g.hidden * 2)
    return meta_bytes, y_at, total

for world in (1, 2):
    g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(world)

    # Structural check: live_rows=True cuts 16-row chunks and builds only the sparse tile_m=16
    # kernels (live_min=1, live_max=16, one per SM-scaled N tile), so no route depends on the
    # active row count; the exact route keeps 128-row chunks and its 16/17 sparse/wide split.
    route_base = _StreamNvfp4A4Route(g, max_rows=32768, wire=False, live_rows=False)
    route_live = _StreamNvfp4A4Route(g, max_rows=32768, wire=False, live_rows=True)
    assert route_live.gate_up is None and route_live.down is None and route_live.swiglu is None
    assert route_live.tile_rows == 16 and route_live.prep.tile_rows == 16 and route_live.rows_in.chunk_rows == 16
    assert route_live.max_tiles == 32768 // 16 + 1
    assert [p.tile_n for p in route_live.small_gate] == [32, 64, 128]
    assert [p.tile_n for p in route_live.small_down] == [32, 64, 128]
    for p in route_live.small_gate + route_live.small_down:
        assert (p.tile_m, p.live_min, p.live_max, p.chunk_rows) == (16, 1, 16, 16)
        assert ("chunk_rows", 16) in p.key()
    assert route_live.key()[-1] == ("tile_rows", 16)
    assert route_base.tile_rows == 128 and route_base.prep.tile_rows == 128 and route_base.rows_in.chunk_rows == 128
    assert route_base.max_tiles == 32768 // 128 + 1
    assert (route_base.gate_up.live_min, route_base.gate_up.live_max) == (17, 128)
    assert (route_base.down.live_min, route_base.down.live_max) == (17, 128)
    assert len(route_base.small_gate) == 3 and len(route_base.small_down) == 3
    for p in route_base.small_gate + route_base.small_down + (route_base.gate_up, route_base.down, route_base.rows_in):
        assert not any(isinstance(part, tuple) and part[:1] == ("chunk_rows",) for part in p.key())
    assert not any(isinstance(part, tuple) and part[:1] == ("tile_rows",) for part in route_base.key())
    # The unfused A/B form of the live route keeps the same 16-row chunks.
    os.environ["B12X_NVFP4_A4_FUSED"] = "0"
    route_live_unfused = _StreamNvfp4A4Route(g, max_rows=64, wire=False, live_rows=True)
    os.environ["B12X_NVFP4_A4_FUSED"] = "1"
    assert route_live_unfused.small_gate == () and route_live_unfused.small_down == ()
    for p in (route_live_unfused.gate_up, route_live_unfused.down, route_live_unfused.swiglu):
        assert p.chunk_rows == 16
    assert (route_live_unfused.gate_up.tile_m, route_live_unfused.down.tile_m) == (16, 16)

    try:
        _Fp8MoeLive(route_base)
    except ValueError:
        pass
    else:
        raise AssertionError("_Fp8MoeLive must reject a non-live _StreamNvfp4A4Route")

    # Scratch-extent & offset agreement across compiled capacities above the 1024B meta threshold.
    for max_rows in (64, 4096, 32768):
        for fused in (True, False):
            os.environ["B12X_NVFP4_A4_FUSED"] = "1" if fused else "0"
            for bucket in (1, 4, 16, 17, 32, 64):
                for live, tile_rows in ((False, STREAM_TILE_M), (True, 16)):
                    meta_bytes, y_at, expected_total = expected_a4_layout(g, max_rows, bucket, fused, tile_rows)
                    reported = fp8_moe_scratch_bytes(g, "stream", bucket, wire=False, max_rows=max_rows, live_rows=live)
                    reply = fp8_moe_reply_layout(g, route="stream", rows=bucket, max_rows=max_rows, wire=False,
                                                 live_rows=live)
                    assert reported == expected_total, (world, max_rows, fused, bucket, live, reported, expected_total)
                    assert reply["scratch_bytes"] == expected_total
                    assert reply["y_offset"] == y_at
                    assert y_at + bucket * g.top_k * g.hidden * 2 <= reported
                    if not live:
                        assert reported == fp8_moe_scratch_bytes(g, "stream", bucket, wire=False, max_rows=max_rows)

            # Concrete Review #911 boundary: E=1, topk=1, max_rows=32768, bucket=1 -> meta is 2048B vs 1024B!
            if max_rows == 32768:
                meta_b, _, expected_b1 = expected_a4_layout(g, 32768, 1, fused)
                bucket_only = fp8_moe_scratch_bytes(g, "stream", 1, wire=False)
                assert meta_b == 2048, meta_b
                assert expected_b1 == bucket_only + 1024, (expected_b1, bucket_only)
    os.environ["B12X_NVFP4_A4_FUSED"] = "1"

    # End-to-end AotProgram.scratch_bytes(bucket) on compiled max_rows=32768 programs (base & live).
    for live in (False, True):
        tile_rows = 16 if live else STREAM_TILE_M
        prog = compile_fp8_moe_aot(g=g, route="stream", max_rows=32768, wire=False, live_rows=live)
        for bucket in (0, 1, 4, 16, 17, 64, 32768):
            _, _, expected_total = expected_a4_layout(g, 32768, bucket, fused=True, tile_rows=tile_rows)
            assert prog.scratch_bytes(bucket)["scratch"] == expected_total, (world, live, bucket)
            assert expected_total == fp8_moe_scratch_bytes(g, "stream", bucket, wire=False, max_rows=32768,
                                                           live_rows=live)
        if live:
            # Zero-slack boundary: 2049 compiled 16-row chunks reserve 9 KiB of metadata (aligned);
            # a bucket-only (max_rows=1) live table would hold 2 chunks in 1 KiB.
            meta_b, _, _ = expected_a4_layout(g, 32768, 1, True, 16)
            assert meta_b == _align(4 * meta_words(g.experts, 2049)) == 9216, meta_b
            assert prog.scratch_bytes(1)["scratch"] == fp8_moe_scratch_bytes(g, "stream", 1, wire=False,
                                                                              live_rows=True) + 8192
        else:
            assert prog.scratch_bytes(1)["scratch"] == fp8_moe_scratch_bytes(g, "stream", 1, wire=False) + 1024
        for bad_rows in (-1, 32769):
            try:
                prog.scratch_bytes(bad_rows)
            except ValueError:
                pass
            else:
                raise AssertionError(f"scratch_bytes({bad_rows}) did not fail closed")

try:
    fp8_moe_scratch_bytes(GEOMETRIES["lfm3_dense_nvfp4"], "stream", 1, wire=False, max_rows=0)
except ValueError:
    pass
else:
    raise AssertionError("max_rows=0 did not fail closed")

# live_rows layouts exist only for the calibrated W4A4 stream route.
for bad in (
    lambda: fp8_moe_scratch_bytes(GEOMETRIES["mimop"].with_tp(2), "stream", 1, wire=False, max_rows=64, live_rows=True),
    lambda: fp8_moe_scratch_bytes(GEOMETRIES["inkling2_nvfp4"].with_tp(4), "stream", 1, wire=False, max_rows=64,
                                  live_rows=True),
    lambda: fp8_moe_reply_layout(GEOMETRIES["mimop"].with_tp(2), route="stream", rows=1, max_rows=64, wire=False,
                                 live_rows=True),
):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("non-A4 live_rows layout did not fail closed")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


def test_lfm3_fresh_export_reproducibility_and_cache_reuse(tmp_path: Path):
    """Verify (1) warm memory/disk compile-cache reuse and (2) fresh-export .h/.cubin reproducibility."""
    cache_dir = tmp_path / "b12x_compile_cache"
    cache_dir.mkdir()
    out_run1 = tmp_path / "export_run1"
    out_run2 = tmp_path / "export_run2"
    out_run1.mkdir()
    out_run2.mkdir()

    def _run_subprocess(out_dir: Path, expect_warm_disk: bool) -> subprocess.CompletedProcess:
        code = rf"""
import hashlib, json, struct
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x._lib.compiler import compile_cache_info
from b12x.integration.cuteafd._common import exportable_compilation
from b12x.integration.cuteafd import lfm3
from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot

describe_target("sm120")
out = Path({str(out_dir)!r})
expect_warm_disk = {expect_warm_disk!r}

def extract_cubins(blob: bytes) -> list[bytes]:
    magic, hdr = b"\x7fELF", b"\x7fELF\x02\x01"
    imgs, off = [], 0
    while (off := blob.find(magic, off)) != -1:
        start = off
        off += 4
        if len(blob) - start < 64:
            continue
        v = memoryview(blob)[start:]
        if bytes(v[:6]) != hdr or struct.unpack_from("<H", v, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", v, 32)
        phsz, phn, shsz, shn = struct.unpack_from("<HHHH", v, 54)
        end = max(64, phoff + phsz * phn, shoff + shsz * shn)
        for i in range(shn):
            e = shoff + i * shsz
            if struct.unpack_from("<I", v, e + 4)[0] != 8:
                p, s = struct.unpack_from("<QQ", v, e + 24)
                end = max(end, p + s)
        for i in range(phn):
            e = phoff + i * phsz
            p = struct.unpack_from("<Q", v, e + 8)[0]
            s = struct.unpack_from("<Q", v, e + 32)[0]
            end = max(end, p + s)
        imgs.append(bytes(v[:end]))
        off = start + end
    return imgs

progs = [
    ("rms_norm", lambda live: lfm3.compile_rms_norm(width=2048, eps=1e-5, live_rows=live)),
    ("post_norm_residual", lambda live: lfm3.compile_post_norm_residual(width=2048, eps=1e-5, live_rows=live)),
    ("post_norm_residual_pre_norm", lambda live: lfm3.compile_post_norm_residual_pre_norm(width=2048, eps=1e-5, live_rows=live)),
    ("embed", lambda live: lfm3.compile_embedding(vocab=128000, live_rows=live)),
    ("conv", lambda live: lfm3.compile_short_conv(channels=2048, max_rows=64, live_rows=live)),
    ("qkvg_post_full_i8", lambda live: lfm3.compile_qkv_post(kv_heads=4, fmt="i8", active_pairs=32, with_gate=True, live_rows=live)),
    ("full_gated_bf16", lambda live: lfm3.compile_gqa_gated(kv_heads=4, fmt="bf16", max_rows=64, sliding=False, live_rows=live)),
    ("swa_gated_fp8", lambda live: lfm3.compile_gqa_gated(kv_heads=4, fmt="fp8", max_rows=64, sliding=True, live_rows=live)),
    ("ffn_tp1", lambda live: compile_fp8_moe_aot(
        g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1), route="stream", max_rows=64, wire=False, live_rows=live)),
]

# Part 1: actual warm memory-cache and disk-cache reuse (caches enabled).
before_info = compile_cache_info()
expected_count = len(progs) * 2
for _, build in progs:
    for live in (False, True):
        first = build(live)
        second = build(live)
        assert second.compiled is first.compiled, "in-process memory cache did not return cached callable"
after_info = compile_cache_info()
mem_hits = int(after_info["memory_cache_hits"]) - int(before_info["memory_cache_hits"])
assert mem_hits >= expected_count, (mem_hits, expected_count, after_info)
if expect_warm_disk:
    disk_hits = int(after_info["disk_cache_hits"]) - int(before_info["disk_cache_hits"])
    assert disk_hits >= expected_count, (disk_hits, expected_count, after_info)
    assert int(after_info["compile_misses"]) == int(before_info["compile_misses"]), after_info

# Part 2: fresh-export reproducibility (exportable_compilation() disables both caches so export_to_c has IR).
digests = {{}}
with exportable_compilation():
    for name, build in progs:
        for live in (False, True):
            tag = f"{{name}}_{{'live' if live else 'base'}}"
            prog = build(live)
            prog.export_to_c(str(out), tag, tag)
            h_bytes = (out / f"{{tag}}.h").read_bytes()
            cubins = extract_cubins((out / f"{{tag}}.o").read_bytes())
            assert cubins, tag
            digests[tag] = {{
                "h": hashlib.sha256(h_bytes).hexdigest(),
                "cubins": [hashlib.sha256(c).hexdigest() for c in cubins],
            }}

(out / "digests.json").write_text(json.dumps(digests, sort_keys=True))
print("OK")
"""
        return _run_cpu_py(
            code,
            tmp_path,
            extra_env={
                "B12X_COMPILE_DISK_CACHE": "1",
                "B12X_COMPILE_CACHE_DIR": str(cache_dir),
            },
        )

    run1 = _run_subprocess(out_run1, expect_warm_disk=False)
    assert run1.returncode == 0, f"run1 failed:\n{run1.stdout}\n{run1.stderr}"
    run2 = _run_subprocess(out_run2, expect_warm_disk=True)
    assert run2.returncode == 0, f"run2 failed:\n{run2.stdout}\n{run2.stderr}"
    assert (out_run1 / "digests.json").read_text() == (out_run2 / "digests.json").read_text()


# ---------------------------------------------------------------------------
# SM12x GPU verification: bitwise parity, pad-row & sentinel isolation,
# >2 GiB 64-bit addressing, frozen CUDA graph replay, and compute-sanitizer.
# ---------------------------------------------------------------------------


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


def _call(prog, *args):
    n_ops = len(prog.operands)
    assert len(args) == n_ops + len(prog.scalars), (
        f"{prog.name}: expected {n_ops} tensors + {len(prog.scalars)} scalars, got {len(args)}"
    )
    prog.launch(*args[:n_ops], scalars=args[n_ops:])


def _scratch(prog, rows: int) -> int:
    return int(prog.scratch_bytes(rows)["scratch"])


def _launch_with_null_live(prog, *tensors, scalars):
    import cutlass.cute as cute
    from b12x._lib.utils import current_cuda_stream, make_ptr

    stream = current_cuda_stream()
    ptrs = []
    for op, t in zip(prog.operands, tensors):
        if t is None:
            addr = 0 if op.name == "live_rows_ptr" else 16
        else:
            addr = int(t.data_ptr())
        ptrs.append(make_ptr(op.cute_dtype, addr, cute.AddressSpace.gmem, assumed_align=op.align))
    vals = [s.value(v) for s, v in zip(prog.scalars, scalars)]
    prog.compiled(*ptrs, *vals, stream)


def _gpu_alloc_count() -> int:
    import torch

    stats = torch.cuda.memory_stats()
    return int(stats.get("allocation.all.allocated", 0))


def _assert_bits_equal(a, b, msg: str = ""):
    import torch

    if a.dtype == torch.bfloat16:
        assert torch.equal(a.view(torch.uint16), b.view(torch.uint16)), msg
    elif a.dtype == torch.float32:
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), msg
    elif a.dtype == torch.float8_e4m3fn:
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), msg
    else:
        assert torch.equal(a, b), msg


def _assert_finite_nonzero(t, msg: str = ""):
    import torch

    f = t.float()
    assert torch.isfinite(f).all(), f"non-finite values in {msg}"
    assert float(f.abs().max().item()) > 0.0, f"all-zero output in {msg}"


def _rope_tables_gpu(max_pos: int, theta: float, device):
    import torch

    idx = torch.arange(64, dtype=torch.float64)
    inv_freq = 1.0 / (theta ** ((2.0 * idx) / 128.0))
    angles = torch.arange(max_pos, dtype=torch.float64)[:, None] * inv_freq[None, :]
    return (
        angles.cos().float().bfloat16().to(device).contiguous(),
        angles.sin().float().bfloat16().to(device).contiguous(),
    )


def _make_kv_cache(slots: int, kv_heads: int, fmt: str, device, fill_byte: int = 0x5A):
    import torch
    from b12x.integration.cuteafd import lfm3

    rec_bytes = lfm3._gqa_record(kv_heads, fmt)
    if fmt == "bf16":
        raw = torch.full((slots, rec_bytes), fill_byte, dtype=torch.uint8, device=device)
        return raw.view(torch.bfloat16).view(slots, 2 * kv_heads * 128).contiguous()
    return torch.full((slots, rec_bytes), fill_byte, dtype=torch.uint8, device=device)


def _make_lfm3_nvfp4_weights(g, device, seed: int = 123):
    """Build deterministic ModelOpt-convention NVFP4 weights/scales for lfm3_dense_nvfp4."""
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    h, i, e = g.hidden, g.slice, g.experts

    def _operand(rows: int, k: int, in_scale_val: float):
        w = torch.randint(0, 256, (e, rows, k // 2), device=device, generator=gen, dtype=torch.int32).to(torch.uint8)
        exp = torch.randint(4, 11, (e, rows, k // 16), device=device, generator=gen, dtype=torch.int32)
        man = torch.randint(0, 8, (e, rows, k // 16), device=device, generator=gen, dtype=torch.int32)
        sf = (exp * 8 + man).to(torch.uint8)
        alpha = (torch.rand(e, device=device, generator=gen) * 4e-3 + 1e-3).float()
        inscale = torch.full((e,), in_scale_val, device=device, dtype=torch.float32)
        scales = torch.cat([sf.flatten(), alpha.view(torch.uint8), inscale.view(torch.uint8)]).contiguous()
        return w.contiguous(), scales

    w1, s1 = _operand(i, h, 5.0 / (6.0 * 448.0))
    w3, s3 = _operand(i, h, 5.0 / (6.0 * 448.0))
    w2, s2 = _operand(h, i, 40.0 / (6.0 * 448.0))
    return w1, s1, w3, s3, w2, s2


BUCKETS = (4, 8, 16, 32, 64)
LIVE_TARGETS = (0, 1, 3, 4, 7, 16, 17, 31, 64)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_lfm3_norms_live_rows_gpu_bitwise():
    """GPU oracle: rms_norm, post_norm_residual, and post_norm_residual_pre_norm bitwise parity + aliasing."""
    import torch
    from b12x.integration.cuteafd import lfm3

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36701)
    width = 2048

    rms_base = lfm3.compile_rms_norm(width=width, eps=1e-5, live_rows=False)
    rms_live = lfm3.compile_rms_norm(width=width, eps=1e-5, live_rows=True)
    post_base = lfm3.compile_post_norm_residual(width=width, eps=1e-5, live_rows=False)
    post_live = lfm3.compile_post_norm_residual(width=width, eps=1e-5, live_rows=True)
    sand_base = lfm3.compile_post_norm_residual_pre_norm(width=width, eps=1e-5, live_rows=False)
    sand_live = lfm3.compile_post_norm_residual_pre_norm(width=width, eps=1e-5, live_rows=True)

    w_pre = (torch.randn(width, generator=gen) * 0.25 + 1.0).bfloat16().to(device)
    w_post = (torch.randn(width, generator=gen) * 0.25 + 1.0).bfloat16().to(device)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3E21

    for bucket in BUCKETS:
        x_full = (torch.randn(bucket, width, generator=gen) * 1.3).bfloat16().to(device)
        b_full = (torch.randn(bucket, width, generator=gen) * 0.8).bfloat16().to(device)
        live_list = [n for n in LIVE_TARGETS if n <= bucket]

        for live in live_list:
            x_pad = x_full.clone()
            b_pad = b_full.clone()
            if live < bucket:
                x_pad[live:] = float("nan")
                b_pad[live:] = float("inf")
            d_live.fill_(live)

            # 1. rms_norm (disjoint)
            out_live = torch.empty((bucket, width), dtype=torch.bfloat16, device=device)
            out_live.view(torch.uint16).fill_(sentinel_bits)
            _call(rms_live, x_pad, w_pre, out_live, d_live, bucket)
            if live > 0:
                ref = torch.empty((live, width), dtype=torch.bfloat16, device=device)
                _call(rms_base, x_full[:live].contiguous(), w_pre, ref, live)
                _assert_bits_equal(out_live[:live], ref, f"rms_norm b={bucket} l={live}")
                _assert_finite_nonzero(out_live[:live], f"rms_norm b={bucket} l={live}")
            if live < bucket:
                assert bool((out_live[live:].view(torch.uint16) == sentinel_bits).all())

            # 2. rms_norm (in-place out == x)
            x_ip = x_full.clone()
            if live < bucket:
                x_ip[live:].view(torch.uint16).fill_(sentinel_bits)
            _call(rms_live, x_ip, w_pre, x_ip, d_live, bucket)
            if live > 0:
                _assert_bits_equal(x_ip[:live], ref, f"rms_norm inplace b={bucket} l={live}")
            if live < bucket:
                assert bool((x_ip[live:].view(torch.uint16) == sentinel_bits).all())

            # 3. post_norm_residual (in-place hidden_out == hidden)
            h_live = x_full.clone()
            if live < bucket:
                h_live[live:].view(torch.uint16).fill_(sentinel_bits)
            _call(post_live, h_live, b_pad, w_post, h_live, d_live, bucket)
            if live > 0:
                h_ref = x_full[:live].clone().contiguous()
                _call(post_base, h_ref, b_full[:live].contiguous(), w_post, h_ref, live)
                _assert_bits_equal(h_live[:live], h_ref, f"post_norm_res b={bucket} l={live}")
                _assert_finite_nonzero(h_live[:live], f"post_norm_res b={bucket} l={live}")
            if live < bucket:
                assert bool((h_live[live:].view(torch.uint16) == sentinel_bits).all())

            # 4. post_norm_residual_pre_norm (including TP2 alias norm_out == branch & hidden_out == hidden)
            h_s = x_full.clone()
            b_s = b_full.clone()
            if live < bucket:
                h_s[live:].view(torch.uint16).fill_(sentinel_bits)
                b_s[live:].view(torch.uint16).fill_(sentinel_bits)
            _call(sand_live, h_s, b_s, w_post, w_pre, h_s, b_s, d_live, bucket)
            if live > 0:
                h_sr = x_full[:live].clone().contiguous()
                n_sr = torch.empty((live, width), dtype=torch.bfloat16, device=device)
                _call(sand_base, h_sr, b_full[:live].contiguous(), w_post, w_pre, h_sr, n_sr, live)
                _assert_bits_equal(h_s[:live], h_sr, f"sandwich hidden b={bucket} l={live}")
                _assert_bits_equal(b_s[:live], n_sr, f"sandwich norm b={bucket} l={live}")
                _assert_finite_nonzero(b_s[:live], f"sandwich norm b={bucket} l={live}")
            if live < bucket:
                assert bool((h_s[live:].view(torch.uint16) == sentinel_bits).all())
                assert bool((b_s[live:].view(torch.uint16) == sentinel_bits).all())

    # Clamping (<0, >bucket) and NULL live_rows_ptr fallback.
    bucket = 16
    x_full = (torch.randn(bucket, width, generator=gen) * 1.1).bfloat16().to(device)
    ref_full = torch.empty_like(x_full)
    _call(rms_base, x_full, w_pre, ref_full, bucket)

    d_live.fill_(-9)
    out_neg = torch.empty_like(x_full)
    out_neg.view(torch.uint16).fill_(sentinel_bits)
    _call(rms_live, x_full, w_pre, out_neg, d_live, bucket)
    assert bool((out_neg.view(torch.uint16) == sentinel_bits).all())

    d_live.fill_(bucket + 25)
    out_hi = torch.empty_like(x_full)
    _call(rms_live, x_full, w_pre, out_hi, d_live, bucket)
    _assert_bits_equal(out_hi, ref_full, "rms_norm clamp > bucket")

    out_null = torch.empty_like(x_full)
    _launch_with_null_live(rms_live, x_full, w_pre, out_null, None, scalars=(bucket,))
    _assert_bits_equal(out_null, ref_full, "rms_norm NULL live_rows_ptr")
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_lfm3_embedding_and_rotary_live_rows_gpu_bitwise():
    """GPU oracle: lfm3_embedding (TP1/TP2) and lfm3_rotary (partial/full) bitwise parity + OOB pad safety."""
    import torch
    from b12x.integration.cuteafd import lfm3

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36702)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3F13

    for vocab, vocab_start in ((128000, 0), (64000, 64000)):
        emb_base = lfm3.compile_embedding(vocab=vocab, live_rows=False)
        emb_live = lfm3.compile_embedding(vocab=vocab, live_rows=True)
        table = (torch.randn(vocab, 2048, generator=gen) * 0.5).bfloat16().to(device)
        for bucket in (4, 16, 64):
            # Include both in-shard and out-of-shard tokens for TP2 shard zeroing.
            toks_full = torch.randint(0, 128000, (bucket,), generator=gen, dtype=torch.int32).to(device)
            toks_full[0] = vocab_start + 7
            for live in (0, 1, 3, bucket):
                toks_pad = toks_full.clone()
                if live < bucket:
                    toks_pad[live:] = 999_999_999
                out_live = torch.empty((bucket, 2048), dtype=torch.bfloat16, device=device)
                out_live.view(torch.uint16).fill_(sentinel_bits)
                d_live.fill_(live)
                _call(emb_live, table, toks_pad, out_live, d_live, bucket, vocab_start)
                if live > 0:
                    ref = torch.empty((live, 2048), dtype=torch.bfloat16, device=device)
                    _call(emb_base, table, toks_full[:live].contiguous(), ref, live, vocab_start)
                    _assert_bits_equal(out_live[:live], ref, f"embed v={vocab} b={bucket} l={live}")
                    _assert_finite_nonzero(out_live[:live], f"embed v={vocab} b={bucket} l={live}")
                if live < bucket:
                    assert bool((out_live[live:].view(torch.uint16) == sentinel_bits).all())
        # NULL fallback & clamp
        out_null = torch.empty((4, 2048), dtype=torch.bfloat16, device=device)
        tok4 = torch.tensor([vocab_start + 1, vocab_start + 2, 0, vocab_start + 5], dtype=torch.int32, device=device)
        ref4 = torch.empty_like(out_null)
        _call(emb_base, table, tok4, ref4, 4, vocab_start)
        _launch_with_null_live(emb_live, table, tok4, out_null, None, scalars=(4, vocab_start))
        _assert_bits_equal(out_null, ref4, f"embed NULL v={vocab}")

    # Rotary (partial 32 pairs + full 64 pairs)
    cos, sin = _rope_tables_gpu(256, 1_000_000.0, device)
    for heads, pairs in ((16, 32), (4, 64)):
        rot_base = lfm3.compile_rotary(heads=heads, active_pairs=pairs, live_rows=False)
        rot_live = lfm3.compile_rotary(heads=heads, active_pairs=pairs, live_rows=True)
        bucket = 16
        src_full = (torch.randn(bucket, heads, 128, generator=gen) * 0.7).bfloat16().to(device)
        pos_full = torch.randint(0, 200, (bucket,), generator=gen, dtype=torch.int64).to(device)
        pos_full[1] = -1  # Active negative position must stay identity
        for live in (0, 1, 5, 16):
            src_pad = src_full.clone()
            pos_pad = pos_full.clone()
            if live < bucket:
                src_pad[live:] = float("nan")
                pos_pad[live:] = 999_999_999
            out_live = torch.empty_like(src_full)
            out_live.view(torch.uint16).fill_(sentinel_bits)
            d_live.fill_(live)
            _call(rot_live, src_pad, cos, sin, pos_pad, out_live, d_live, bucket)
            if live > 0:
                ref = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=device)
                _call(rot_base, src_full[:live].contiguous(), cos, sin, pos_full[:live].contiguous(), ref, live)
                _assert_bits_equal(out_live[:live], ref, f"rotary h={heads} p={pairs} l={live}")
            if live < bucket:
                assert bool((out_live[live:].view(torch.uint16) == sentinel_bits).all())
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_lfm3_short_conv_live_rows_gpu_bitwise_and_big_pid():
    """GPU oracle: ShortConv convolve+commit bitwise parity, stale padded segment metadata, -1 slots, >2 GiB history."""
    import torch
    from b12x.integration.cuteafd import lfm3

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36703)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3D77

    for channels in (2048, 1024):
        sc_base = lfm3.compile_short_conv(channels=channels, max_rows=64, live_rows=False)
        sc_live = lfm3.compile_short_conv(channels=channels, max_rows=64, live_rows=True)
        weight = (torch.randn(channels, 7, generator=gen) * 0.3).bfloat16().to(device)
        history_stride = 7 * channels
        num_slots = 16
        hist_init = (torch.randn(num_slots, 7, channels, generator=gen) * 0.4).bfloat16().to(device)

        for bucket in (8, 16, 64):
            proj_full = (torch.randn(bucket, 3, channels, generator=gen) * 0.6).bfloat16().to(device)
            # Multi-segment packed layout with an active -1 slot in row 2.
            first_full = torch.zeros(bucket, dtype=torch.int32, device=device)
            slots_full = torch.zeros(bucket, dtype=torch.int32, device=device)
            for r in range(bucket):
                if r < 2:
                    first_full[r] = 0
                    slots_full[r] = 1
                elif r == 2:
                    first_full[r] = 2
                    slots_full[r] = -1  # Active skipped slot -> zero output, no history touch
                elif r < 6:
                    first_full[r] = 3
                    slots_full[r] = 4
                else:
                    first_full[r] = 6
                    slots_full[r] = 7

            for live in [n for n in (0, 1, 3, 5, 6, 16, 31, 64) if n <= bucket]:
                proj_pad = proj_full.clone()
                first_pad = first_full.clone()
                slots_pad = slots_full.clone()
                if live < bucket:
                    proj_pad[live:] = float("nan")
                    # ADVERSARIAL: padded row `live` duplicates the last live row's (first, slot)
                    # to prove commit bounds `row + 1 < effective_rows` instead of `row + 1 < rows`!
                    if live > 0:
                        first_pad[live] = first_full[live - 1]
                        slots_pad[live] = slots_full[live - 1]
                    # Another padded row points at untouched canary slot 11!
                    if live + 1 < bucket:
                        first_pad[live + 1 :] = live + 1
                        slots_pad[live + 1 :] = 11

                hist_live = hist_init.clone()
                out_live = torch.empty((bucket, channels), dtype=torch.bfloat16, device=device)
                out_live.view(torch.uint16).fill_(sentinel_bits)
                d_live.fill_(live)
                _call(sc_live, proj_pad, weight, hist_live, first_pad, slots_pad, out_live, d_live, bucket, history_stride)

                hist_ref = hist_init.clone()
                if live > 0:
                    out_ref = torch.empty((live, channels), dtype=torch.bfloat16, device=device)
                    _call(
                        sc_base,
                        proj_full[:live].contiguous(),
                        weight,
                        hist_ref,
                        first_full[:live].contiguous(),
                        slots_full[:live].contiguous(),
                        out_ref,
                        live,
                        history_stride,
                    )
                    _assert_bits_equal(out_live[:live], out_ref, f"conv out c={channels} b={bucket} l={live}")
                    _assert_finite_nonzero(out_live[:live], f"conv out c={channels} b={bucket} l={live}")
                # History must match exact-row reference across EVERY slot (including slot 11 and last live slot)!
                _assert_bits_equal(hist_live, hist_ref, f"conv history c={channels} b={bucket} l={live}")
                if live < bucket:
                    assert bool((out_live[live:].view(torch.uint16) == sentinel_bits).all())

        # Clamping & NULL fallback
        d_live.fill_(-4)
        hist_neg = hist_init.clone()
        out_neg = torch.empty((8, channels), dtype=torch.bfloat16, device=device)
        out_neg.view(torch.uint16).fill_(sentinel_bits)
        _call(
            sc_live,
            torch.full((8, 3, channels), float("nan"), dtype=torch.bfloat16, device=device),
            weight, hist_neg,
            torch.zeros(8, dtype=torch.int32, device=device),
            torch.full((8,), 11, dtype=torch.int32, device=device),
            out_neg, d_live, 8, history_stride,
        )
        _assert_bits_equal(hist_neg, hist_init, f"conv neg clamp history c={channels}")
        assert bool((out_neg.view(torch.uint16) == sentinel_bits).all())

        proj4 = (torch.randn(4, 3, channels, generator=gen) * 0.5).bfloat16().to(device)
        f4 = torch.tensor([0, 0, 2, 2], dtype=torch.int32, device=device)
        s4 = torch.tensor([2, 2, 5, 5], dtype=torch.int32, device=device)
        h_ref = hist_init.clone()
        o_ref = torch.empty((4, channels), dtype=torch.bfloat16, device=device)
        _call(sc_base, proj4, weight, h_ref, f4, s4, o_ref, 4, history_stride)
        h_null = hist_init.clone()
        o_null = torch.empty_like(o_ref)
        _launch_with_null_live(sc_live, proj4, weight, h_null, f4, s4, o_null, None, scalars=(4, history_stride))
        _assert_bits_equal(o_null, o_ref, f"conv NULL out c={channels}")
        _assert_bits_equal(h_null, h_ref, f"conv NULL history c={channels}")

    # 64-bit addressing > 2 GiB pool test for ShortConv history.
    channels = 2048
    history_stride = 7 * channels  # 14336 BF16 elements = 28672 bytes per slot
    slot_bytes = history_stride * 2
    big_slot = (2**31 // slot_bytes) + 128  # > 2 GiB byte offset
    total_slots = big_slot + 4
    big_hist = torch.empty((total_slots, 7, channels), dtype=torch.bfloat16, device=device)
    init_slice = (torch.randn(7, channels, generator=gen) * 0.3).bfloat16().to(device)
    canary_slice = (torch.randn(7, channels, generator=gen) * 0.7).bfloat16().to(device)
    big_hist[big_slot].copy_(init_slice)
    big_hist[big_slot + 1].copy_(canary_slice)

    sc_base = lfm3.compile_short_conv(channels=channels, max_rows=64, live_rows=False)
    sc_live = lfm3.compile_short_conv(channels=channels, max_rows=64, live_rows=True)
    weight = (torch.randn(channels, 7, generator=gen) * 0.3).bfloat16().to(device)
    proj = (torch.randn(8, 3, channels, generator=gen) * 0.5).bfloat16().to(device)
    proj[3:] = float("nan")
    first = torch.tensor([0, 0, 0, 0, 4, 5, 6, 7], dtype=torch.int32, device=device)
    slots = torch.tensor([big_slot, big_slot, big_slot, big_slot, big_slot + 1, big_slot + 1, -1, -1], dtype=torch.int32, device=device)
    out_big = torch.empty((8, channels), dtype=torch.bfloat16, device=device)
    out_big.view(torch.uint16).fill_(sentinel_bits)
    d_live.fill_(3)
    _call(sc_live, proj, weight, big_hist, first, slots, out_big, d_live, 8, history_stride)

    # Exact-row reference on a tiny 1-slot buffer starting from identical init_slice.
    small_hist = init_slice.unsqueeze(0).clone().contiguous()
    out_ref = torch.empty((3, channels), dtype=torch.bfloat16, device=device)
    _call(
        sc_base,
        proj[:3].contiguous(), weight, small_hist,
        torch.zeros(3, dtype=torch.int32, device=device),
        torch.zeros(3, dtype=torch.int32, device=device),
        out_ref, 3, history_stride,
    )
    _assert_bits_equal(out_big[:3], out_ref, "conv big-pid out")
    _assert_bits_equal(big_hist[big_slot], small_hist[0], "conv big-pid committed history")
    _assert_bits_equal(big_hist[big_slot + 1], canary_slice, "conv big-pid padded slot untouched")
    assert bool((out_big[3:].view(torch.uint16) == sentinel_bits).all())
    del big_hist
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("kv_heads,active_pairs,with_gate", [(4, 32, True), (2, 64, True), (4, 32, False)])
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "i8", "i8:i4", "i4"])
def test_lfm3_qkv_post_live_rows_gpu_bitwise(kv_heads: int, active_pairs: int, with_gate: bool, fmt: str):
    """GPU oracle: lfm3_qkvg_post / lfm3_qkv_post across all 5 KV formats, -1 pos/slot, and poisoned tails."""
    import torch
    from b12x.integration.cuteafd import lfm3

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36710 + kv_heads * 100 + active_pairs)
    heads = 4 * kv_heads
    in_width = (heads + 2 * kv_heads) * 128 + (heads if with_gate else 0)

    prog_base = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=active_pairs, with_gate=with_gate, live_rows=False)
    prog_live = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=active_pairs, with_gate=with_gate, live_rows=True)

    q_w = (torch.randn(128, generator=gen) * 0.25 + 1.0).bfloat16().to(device)
    k_w = (torch.randn(128, generator=gen) * 0.25 + 1.0).bfloat16().to(device)
    cos, sin = _rope_tables_gpu(256, 1_000_000.0 if active_pairs == 32 else 10_000.0, device)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3C99

    bucket = 16
    src_full = (torch.randn(bucket, in_width, generator=gen) * 0.8).bfloat16().to(device)
    pos_full = torch.randint(0, 200, (bucket,), generator=gen, dtype=torch.int64).to(device)
    pos_full[1] = -1  # Active unrotated row
    slots_full = torch.arange(bucket, dtype=torch.int64, device=device) + 2
    slots_full[2] = -1  # Active skipped KV store

    for live in (0, 1, 5, 16):
        src_pad = src_full.clone()
        pos_pad = pos_full.clone()
        slots_pad = slots_full.clone()
        if live < bucket:
            src_pad[live:] = float("nan")
            pos_pad[live:] = 999_999_999
            # Padded rows carry VALID positive slot 0 -> must NEVER corrupt cache[0]!
            slots_pad[live:] = 0

        cache_init = _make_kv_cache(bucket + 4, kv_heads, fmt, device, fill_byte=0x5A)
        cache_live = cache_init.clone()
        q_live = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=device)
        q_live.view(torch.uint16).fill_(sentinel_bits)
        gate_live = torch.empty((bucket, heads), dtype=torch.bfloat16, device=device)
        gate_live.view(torch.uint16).fill_(sentinel_bits)
        d_live.fill_(live)

        if with_gate:
            _call(prog_live, src_pad, q_w, k_w, cos, sin, pos_pad, slots_pad, q_live, cache_live, gate_live, d_live, bucket)
        else:
            _call(prog_live, src_pad, q_w, k_w, cos, sin, pos_pad, slots_pad, q_live, cache_live, d_live, bucket)

        cache_ref = cache_init.clone()
        if live > 0:
            q_ref = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=device)
            gate_ref = torch.empty((live, heads), dtype=torch.bfloat16, device=device)
            if with_gate:
                _call(
                    prog_base,
                    src_full[:live].contiguous(), q_w, k_w, cos, sin,
                    pos_full[:live].contiguous(), slots_full[:live].contiguous(),
                    q_ref, cache_ref, gate_ref, live,
                )
                _assert_bits_equal(gate_live[:live], gate_ref, f"qkv_post gate {fmt} l={live}")
            else:
                _call(
                    prog_base,
                    src_full[:live].contiguous(), q_w, k_w, cos, sin,
                    pos_full[:live].contiguous(), slots_full[:live].contiguous(),
                    q_ref, cache_ref, live,
                )
            _assert_bits_equal(q_live[:live], q_ref, f"qkv_post query {fmt} l={live}")
            _assert_finite_nonzero(q_live[:live], f"qkv_post query {fmt} l={live}")
        _assert_bits_equal(cache_live, cache_ref, f"qkv_post cache {fmt} l={live}")
        if live < bucket:
            assert bool((q_live[live:].view(torch.uint16) == sentinel_bits).all())
            if with_gate:
                assert bool((gate_live[live:].view(torch.uint16) == sentinel_bits).all())

    # NULL fallback check on full bucket
    cache_ref = _make_kv_cache(bucket + 4, kv_heads, fmt, device, fill_byte=0x5A)
    cache_null = cache_ref.clone()
    q_ref = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=device)
    q_null = torch.empty_like(q_ref)
    if with_gate:
        g_ref = torch.empty((bucket, heads), dtype=torch.bfloat16, device=device)
        g_null = torch.empty_like(g_ref)
        _call(prog_base, src_full, q_w, k_w, cos, sin, pos_full, slots_full, q_ref, cache_ref, g_ref, bucket)
        _launch_with_null_live(
            prog_live, src_full, q_w, k_w, cos, sin, pos_full, slots_full, q_null, cache_null, g_null, None,
            scalars=(bucket,),
        )
        _assert_bits_equal(g_null, g_ref, f"qkv_post NULL gate {fmt}")
    else:
        _call(prog_base, src_full, q_w, k_w, cos, sin, pos_full, slots_full, q_ref, cache_ref, bucket)
        _launch_with_null_live(
            prog_live, src_full, q_w, k_w, cos, sin, pos_full, slots_full, q_null, cache_null, None,
            scalars=(bucket,),
        )
    _assert_bits_equal(q_null, q_ref, f"qkv_post NULL q {fmt}")
    _assert_bits_equal(cache_null, cache_ref, f"qkv_post NULL cache {fmt}")
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "i8", "i8:i4", "i4"])
def test_lfm3_kv_pack_live_rows_gpu_bitwise(fmt: str):
    """GPU oracle: lfm3_kv_pack across all 5 KV formats, -1 slots, poisoned tails, and NULL fallback."""
    import torch
    from b12x.integration.cuteafd import lfm3

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36720)
    kv_heads = 4
    pack_base = lfm3.compile_kv_pack(kv_heads=kv_heads, fmt=fmt, live_rows=False)
    pack_live = lfm3.compile_kv_pack(kv_heads=kv_heads, fmt=fmt, live_rows=True)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)

    bucket = 16
    k_full = (torch.randn(bucket, kv_heads, 128, generator=gen) * 0.7).bfloat16().to(device)
    v_full = (torch.randn(bucket, kv_heads, 128, generator=gen) * 0.7).bfloat16().to(device)
    slots_full = torch.arange(bucket, dtype=torch.int64, device=device) + 2
    slots_full[1] = -1

    for live in (0, 1, 5, 16):
        k_pad, v_pad, s_pad = k_full.clone(), v_full.clone(), slots_full.clone()
        if live < bucket:
            k_pad[live:] = float("nan")
            v_pad[live:] = float("nan")
            s_pad[live:] = 0  # Valid canary slot 0 must stay untouched!
        c_init = _make_kv_cache(bucket + 4, kv_heads, fmt, device, fill_byte=0x6B)
        c_live, c_ref = c_init.clone(), c_init.clone()
        d_live.fill_(live)
        _call(pack_live, k_pad, v_pad, s_pad, c_live, d_live, bucket)
        if live > 0:
            _call(pack_base, k_full[:live].contiguous(), v_full[:live].contiguous(), slots_full[:live].contiguous(), c_ref, live)
        _assert_bits_equal(c_live, c_ref, f"kv_pack {fmt} l={live}")
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("kv_heads", [4, 2])
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "i8", "i8:i4", "i4"])
def test_lfm3_full_gqa_gated_and_ungated_live_rows_gpu_bitwise(kv_heads: int, fmt: str):
    """GPU oracle: full paged lfm3_gqa_gated (all 5 formats) + ungated lfm3_gqa bitwise parity & pad isolation."""
    import torch
    from b12x.integration.cuteafd import lfm3

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36730 + kv_heads * 17)
    heads = 4 * kv_heads
    page_rows = 64

    post = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=32, with_gate=True, live_rows=False)
    gqa_base = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=False, live_rows=False)
    gqa_live = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=False, live_rows=True)

    # Populate 6 physical pages (384 KV slots) via real qkv_post so packed records are 100% authentic.
    n_pages = 6
    total_slots = n_pages * page_rows
    cache = _make_kv_cache(total_slots, kv_heads, fmt, device, fill_byte=0x00)
    in_width = (heads + 2 * kv_heads) * 128 + heads
    q_w = (torch.randn(128, generator=gen) * 0.2 + 1.0).bfloat16().to(device)
    k_w = (torch.randn(128, generator=gen) * 0.2 + 1.0).bfloat16().to(device)
    cos, sin = _rope_tables_gpu(total_slots + 16, 1_000_000.0, device)
    fill_src = (torch.randn(total_slots, in_width, generator=gen) * 0.6).bfloat16().to(device)
    fill_pos = torch.arange(total_slots, dtype=torch.int64, device=device)
    fill_slots = torch.arange(total_slots, dtype=torch.int64, device=device)
    fill_q = torch.empty((total_slots, heads, 128), dtype=torch.bfloat16, device=device)
    fill_g = torch.empty((total_slots, heads), dtype=torch.bfloat16, device=device)
    _call(post, fill_src, q_w, k_w, cos, sin, fill_pos, fill_slots, fill_q, cache, fill_g, total_slots)

    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3E45
    bucket = 16
    stride = 6
    splits = 4
    q_full = (torch.randn(bucket, heads, 128, generator=gen) * 0.5).bfloat16().to(device)
    gate_full = (torch.randn(bucket, heads, generator=gen) * 0.9).bfloat16().to(device)
    pos_full = torch.tensor([17, -1, 130, 319, 63, 64, 205, 0, 99, 255, 256, 300, 12, 88, 191, 350],
                            dtype=torch.int64, device=device)
    pages_full = torch.zeros((bucket, stride), dtype=torch.int32, device=device)
    for r in range(bucket):
        pages_full[r] = torch.tensor([(r + p) % n_pages for p in range(stride)], dtype=torch.int32, device=device)

    scratch_live = torch.empty(_scratch(gqa_live, bucket), dtype=torch.uint8, device=device)
    for live in (0, 1, 5, 16):
        q_pad = q_full.clone()
        gate_pad = gate_full.clone()
        pos_pad = pos_full.clone()
        pages_pad = pages_full.clone()
        if live < bucket:
            q_pad[live:] = float("nan")
            gate_pad[live:] = float("nan")
            pos_pad[live:] = 500_000
            pages_pad[live:] = 999_999_999  # OOB page ids must never be dereferenced!
        out_live = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=device)
        out_live.view(torch.uint16).fill_(sentinel_bits)
        d_live.fill_(live)
        _call(gqa_live, q_pad, cache, pos_pad, pages_pad, gate_pad, out_live, scratch_live, d_live, bucket, stride, splits)
        if live > 0:
            scratch_ref = torch.empty(_scratch(gqa_base, live), dtype=torch.uint8, device=device)
            out_ref = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=device)
            _call(
                gqa_base,
                q_full[:live].contiguous(), cache, pos_full[:live].contiguous(),
                pages_full[:live].contiguous(), gate_full[:live].contiguous(),
                out_ref, scratch_ref, live, stride, splits,
            )
            _assert_bits_equal(out_live[:live], out_ref, f"full_gqa_gated kh={kv_heads} fmt={fmt} l={live}")
            # Active row 1 (pos == -1) must be exact zero when live > 1; live row 0 must be finite nonzero.
            _assert_finite_nonzero(out_live[:1], f"full_gqa_gated row0 kh={kv_heads} fmt={fmt}")
            if live > 1:
                assert bool((out_live[1] == 0).all())
        if live < bucket:
            assert bool((out_live[live:].view(torch.uint16) == sentinel_bits).all())

    # Also test ungated compile_gqa(sliding=False) on representative bf16/i8 with poisoned pads at live=5.
    if kv_heads == 4 and fmt in ("bf16", "i8"):
        u_base = lfm3.compile_gqa(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=False, live_rows=False)
        u_live = lfm3.compile_gqa(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=False, live_rows=True)
        q_upad = q_full.clone()
        pos_upad = pos_full.clone()
        pages_upad = pages_full.clone()
        q_upad[5:] = float("nan")
        pos_upad[5:] = 500_000
        pages_upad[5:] = 999_999_999
        out_u = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=device)
        out_u.view(torch.uint16).fill_(sentinel_bits)
        d_live.fill_(5)
        _call(u_live, q_upad, cache, pos_upad, pages_upad, out_u, scratch_live, d_live, bucket, stride, splits)
        out_ur = torch.empty((5, heads, 128), dtype=torch.bfloat16, device=device)
        _call(
            u_base,
            q_full[:5].contiguous(), cache, pos_full[:5].contiguous(),
            pages_full[:5].contiguous(), out_ur,
            torch.empty(_scratch(u_base, 5), dtype=torch.uint8, device=device), 5, stride, splits,
        )
        _assert_bits_equal(out_u[:5], out_ur, f"full_gqa ungated {fmt}")
        assert bool((out_u[5:].view(torch.uint16) == sentinel_bits).all())
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("kv_heads", [4, 2])
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "i8"])
def test_lfm3_swa_gated_and_ungated_live_rows_gpu_bitwise(kv_heads: int, fmt: str):
    """GPU oracle: SWA lfm3_swa_gated + ungated lfm3_swa bitwise parity, adversarial ring_rows commit & pad isolation."""
    import torch
    from b12x.integration.cuteafd import lfm3

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36740 + kv_heads * 29)
    heads = 4 * kv_heads

    pack = lfm3.compile_kv_pack(kv_heads=kv_heads, fmt=fmt, live_rows=False)
    swa_base = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=True, live_rows=False)
    swa_live = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=True, live_rows=True)

    ring_rows = 3  # Small runtime ring_rows to stress `later = row + ring_rows < effective_rows`!
    num_seq_slots = 6
    ring_init = _make_kv_cache(num_seq_slots * ring_rows, kv_heads, fmt, device, fill_byte=0x33)
    # Fill initial ring records authentically.
    rk = (torch.randn(num_seq_slots * ring_rows, kv_heads, 128, generator=gen) * 0.5).bfloat16().to(device)
    rv = (torch.randn(num_seq_slots * ring_rows, kv_heads, 128, generator=gen) * 0.5).bfloat16().to(device)
    _call(pack, rk, rv, torch.arange(num_seq_slots * ring_rows, dtype=torch.int64, device=device), ring_init, num_seq_slots * ring_rows)

    bucket = 16
    step_full = _make_kv_cache(bucket, kv_heads, fmt, device, fill_byte=0x00)
    sk = (torch.randn(bucket, kv_heads, 128, generator=gen) * 0.6).bfloat16().to(device)
    sv = (torch.randn(bucket, kv_heads, 128, generator=gen) * 0.6).bfloat16().to(device)
    _call(pack, sk, sv, torch.arange(bucket, dtype=torch.int64, device=device), step_full, bucket)

    q_full = (torch.randn(bucket, heads, 128, generator=gen) * 0.5).bfloat16().to(device)
    gate_full = (torch.randn(bucket, heads, generator=gen) * 0.8).bfloat16().to(device)
    # Sequence 0 occupies rows 0..4 (length 4 > ring_rows=3!), sequence 1 at rows 4..6 (slot 1), row 6 inactive (-1).
    positions_full = torch.tensor([10, 11, 12, 13, 5, 6, -1, 8, 9, 10, 11, 12, 13, 14, 15, 16],
                                  dtype=torch.int64, device=device)
    first_full = torch.tensor([0, 0, 0, 0, 4, 4, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7],
                              dtype=torch.int32, device=device)
    ring_slots_full = torch.tensor(
        [0 * ring_rows + (p % ring_rows) for p in (10, 11, 12, 13)]
        + [1 * ring_rows + (p % ring_rows) for p in (5, 6)]
        + [-1]
        + [2 * ring_rows + (p % ring_rows) for p in range(8, 17)],
        dtype=torch.int64,
        device=device,
    )

    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3D91

    for live in (0, 1, 4, 7, 16):
        q_pad = q_full.clone()
        gate_pad = gate_full.clone()
        pos_pad = positions_full.clone()
        first_pad = first_full.clone()
        rslots_pad = ring_slots_full.clone()
        step_pad = step_full.clone()
        if live < bucket:
            q_pad[live:] = float("nan")
            gate_pad[live:] = float("nan")
            pos_pad[live:] = 500_000
            # ADVERSARIAL: padded row `live` sets `first[live] = 0` so if `_SlidingCommitAndGate`
            # mistakenly checked `later < rows` instead of `later < effective_rows`, row `live - ring_rows`
            # (e.g. row 1 when live=4, ring_rows=3) would skip committing to the ring!
            first_pad[live] = 0
            # And padded rows point to untouched canary slot 5*ring_rows!
            rslots_pad[live:] = 5 * ring_rows
            if fmt == "bf16":
                step_pad[live:] = float("nan")
            else:
                step_pad[live:] = 0xFF

        ring_live = ring_init.clone()
        out_live = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=device)
        out_live.view(torch.uint16).fill_(sentinel_bits)
        d_live.fill_(live)
        _call(swa_live, q_pad, step_pad, ring_live, pos_pad, rslots_pad, first_pad, gate_pad, out_live, d_live, bucket, ring_rows)

        ring_ref = ring_init.clone()
        if live > 0:
            out_ref = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=device)
            _call(
                swa_base,
                q_full[:live].contiguous(),
                step_full[:live].contiguous(),
                ring_ref,
                positions_full[:live].contiguous(),
                ring_slots_full[:live].contiguous(),
                first_full[:live].contiguous(),
                gate_full[:live].contiguous(),
                out_ref,
                live,
                ring_rows,
            )
            _assert_bits_equal(out_live[:live], out_ref, f"swa_gated out kh={kv_heads} fmt={fmt} l={live}")
            _assert_finite_nonzero(out_live[:1], f"swa_gated row0 kh={kv_heads} fmt={fmt}")
        _assert_bits_equal(ring_live, ring_ref, f"swa_gated ring kh={kv_heads} fmt={fmt} l={live}")
        if live < bucket:
            assert bool((out_live[live:].view(torch.uint16) == sentinel_bits).all())

    # Also test ungated compile_gqa(sliding=True) on representative bf16/fp8.
    # `_SlidingGqa` uses `MimoRingCommit(ring_rows=max_rows)` whose contract requires each active row
    # in a step to target a distinct ring destination; use `ring_rows_u=8` (>=4 active rows) with poisoned
    # padded rows `4..16` targeting untouched canary slot `5 * ring_rows_u`.
    if kv_heads == 4 and fmt in ("bf16", "fp8"):
        u_base = lfm3.compile_gqa(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=True, live_rows=False)
        u_live = lfm3.compile_gqa(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=True, live_rows=True)
        ring_rows_u = 8
        ring_u_init = _make_kv_cache(num_seq_slots * ring_rows_u, kv_heads, fmt, device, fill_byte=0x33)
        rku = (torch.randn(num_seq_slots * ring_rows_u, kv_heads, 128, generator=gen) * 0.5).bfloat16().to(device)
        rvu = (torch.randn(num_seq_slots * ring_rows_u, kv_heads, 128, generator=gen) * 0.5).bfloat16().to(device)
        _call(pack, rku, rvu, torch.arange(num_seq_slots * ring_rows_u, dtype=torch.int64, device=device), ring_u_init, num_seq_slots * ring_rows_u)
        rslots_u_full = torch.tensor(
            [0 * ring_rows_u + (p % ring_rows_u) for p in (10, 11, 12, 13)]
            + [5 * ring_rows_u] * (bucket - 4),
            dtype=torch.int64,
            device=device,
        )
        q_upad = q_full.clone()
        pos_upad = positions_full.clone()
        first_upad = first_full.clone()
        step_upad = step_full.clone()
        q_upad[4:] = float("nan")
        pos_upad[4:] = 500_000
        first_upad[4:] = 0
        if fmt == "bf16":
            step_upad[4:] = float("nan")
        else:
            step_upad[4:] = 0xFF
        ring_u = ring_u_init.clone()
        ring_ur = ring_u_init.clone()
        out_u = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=device)
        out_u.view(torch.uint16).fill_(sentinel_bits)
        d_live.fill_(4)
        _call(u_live, q_upad, step_upad, ring_u, pos_upad, rslots_u_full, first_upad, out_u, d_live, bucket, ring_rows_u)
        out_ur = torch.empty((4, heads, 128), dtype=torch.bfloat16, device=device)
        _call(
            u_base,
            q_full[:4].contiguous(), step_full[:4].contiguous(), ring_ur,
            positions_full[:4].contiguous(), rslots_u_full[:4].contiguous(),
            first_full[:4].contiguous(), out_ur, 4, ring_rows_u,
        )
        _assert_bits_equal(out_u[:4], out_ur, f"swa ungated out {fmt}")
        _assert_bits_equal(ring_u, ring_ur, f"swa ungated ring {fmt}")
        assert bool((out_u[4:].view(torch.uint16) == sentinel_bits).all())
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "i8:i4"])
def test_lfm3_kv_and_attention_big_pid_over_2gib(fmt: str):
    """64-bit addressing regression: >2 GiB paged KV pool and SWA ring for qkvg_post + gqa_gated + swa_gated."""
    import torch
    from b12x.integration.cuteafd import lfm3

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36750)
    kv_heads = 4
    heads = 16
    page_rows = 64
    rec_bytes = lfm3._gqa_record(kv_heads, fmt)
    page_bytes = page_rows * rec_bytes
    big_pid = (2**31 // page_bytes) + 17  # Strictly > 2 GiB byte offset!
    assert big_pid * page_bytes > 2**31
    total_pages = big_pid + 3
    total_slots = total_pages * page_rows
    in_width = (heads + 2 * kv_heads) * 128 + heads

    post_base = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=32, with_gate=True, live_rows=False)
    post_live = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=32, with_gate=True, live_rows=True)
    gqa_base = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=False, live_rows=False)
    gqa_live = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=False, live_rows=True)

    q_w = (torch.randn(128, generator=gen) * 0.2 + 1.0).bfloat16().to(device)
    k_w = (torch.randn(128, generator=gen) * 0.2 + 1.0).bfloat16().to(device)
    cos, sin = _rope_tables_gpu(256, 1_000_000.0, device)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3F21

    # Allocate uninitialized >2 GiB pool and write ONLY the high page `big_pid` via live qkvg_post.
    if fmt == "bf16":
        big_pool = torch.empty((total_slots, 2 * kv_heads * 128), dtype=torch.bfloat16, device=device)
        small_pool = torch.empty((page_rows, 2 * kv_heads * 128), dtype=torch.bfloat16, device=device)
    else:
        big_pool = torch.empty((total_slots, rec_bytes), dtype=torch.uint8, device=device)
        small_pool = torch.empty((page_rows, rec_bytes), dtype=torch.uint8, device=device)

    live_n = 5
    bucket = 8
    src = (torch.randn(bucket, in_width, generator=gen) * 0.6).bfloat16().to(device)
    src[live_n:] = float("nan")
    pos = torch.tensor([0, 1, 2, 3, 4, 999_999, 999_999, 999_999], dtype=torch.int64, device=device)
    big_slots = torch.tensor(
        [big_pid * page_rows + r for r in range(live_n)] + [(big_pid + 1) * page_rows] * (bucket - live_n),
        dtype=torch.int64, device=device,
    )
    canary_slot = (big_pid + 1) * page_rows
    if fmt == "bf16":
        big_pool[canary_slot].view(torch.uint16).fill_(sentinel_bits)
    else:
        big_pool[canary_slot].fill_(0xA7)

    q_big = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=device)
    g_big = torch.empty((bucket, heads), dtype=torch.bfloat16, device=device)
    d_live.fill_(live_n)
    _call(post_live, src, q_w, k_w, cos, sin, pos, big_slots, q_big, big_pool, g_big, d_live, bucket)

    # Exact-row small-pool reference
    q_ref = torch.empty((live_n, heads, 128), dtype=torch.bfloat16, device=device)
    g_ref = torch.empty((live_n, heads), dtype=torch.bfloat16, device=device)
    small_slots = torch.arange(live_n, dtype=torch.int64, device=device)
    _call(post_base, src[:live_n].contiguous(), q_w, k_w, cos, sin, pos[:live_n].contiguous(), small_slots, q_ref, small_pool, g_ref, live_n)

    _assert_bits_equal(q_big[:live_n], q_ref, f"big-pid qkvg_post q {fmt}")
    _assert_bits_equal(g_big[:live_n], g_ref, f"big-pid qkvg_post gate {fmt}")
    _assert_bits_equal(
        big_pool[big_pid * page_rows : big_pid * page_rows + live_n],
        small_pool[:live_n],
        f"big-pid qkvg_post cache {fmt}",
    )
    if fmt == "bf16":
        assert bool((big_pool[canary_slot].view(torch.uint16) == sentinel_bits).all())
    else:
        assert bool((big_pool[canary_slot] == 0xA7).all())

    # Now attend over `big_pid` with `gqa_live` and compare bitwise against `small_pool` page 0!
    pages_big = torch.full((bucket, 1), big_pid, dtype=torch.int32, device=device)
    pages_big[live_n:] = 999_999_999
    pages_small = torch.zeros((live_n, 1), dtype=torch.int32, device=device)
    out_big = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=device)
    out_big.view(torch.uint16).fill_(sentinel_bits)
    out_ref = torch.empty((live_n, heads, 128), dtype=torch.bfloat16, device=device)
    _call(
        gqa_live,
        q_big, big_pool, pos, pages_big, g_big, out_big,
        torch.empty(_scratch(gqa_live, bucket), dtype=torch.uint8, device=device),
        d_live, bucket, 1, 2,
    )
    _call(
        gqa_base,
        q_ref, small_pool, pos[:live_n].contiguous(), pages_small, g_ref, out_ref,
        torch.empty(_scratch(gqa_base, live_n), dtype=torch.uint8, device=device),
        live_n, 1, 2,
    )
    _assert_bits_equal(out_big[:live_n], out_ref, f"big-pid full_gqa_gated out {fmt}")
    _assert_finite_nonzero(out_big[:live_n], f"big-pid full_gqa_gated out {fmt}")
    assert bool((out_big[live_n:].view(torch.uint16) == sentinel_bits).all())

    # Also test >2 GiB SWA ring commit & attention for SWA-supported formats (bf16, fp8).
    if fmt in ("bf16", "fp8"):
        swa_base = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=True, live_rows=False)
        swa_live = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=64, sliding=True, live_rows=True)
        ring_rows = 8
        big_ring_slot = (2**31 // rec_bytes) + 64
        assert big_ring_slot * rec_bytes > 2**31
        # Reuse `big_pool` (which has total_slots >= big_pid*64 + 192 > big_ring_slot + 16)!
        assert total_slots > big_ring_slot + 16
        rslots_big = torch.tensor(
            [big_ring_slot + r for r in range(live_n)] + [big_ring_slot + 10] * (bucket - live_n),
            dtype=torch.int64, device=device,
        )
        rslots_small = torch.arange(live_n, dtype=torch.int64, device=device)
        first_big = torch.zeros(bucket, dtype=torch.int32, device=device)
        first_small = torch.zeros(live_n, dtype=torch.int32, device=device)
        if fmt == "bf16":
            big_pool[big_ring_slot + 10].view(torch.uint16).fill_(sentinel_bits)
        else:
            big_pool[big_ring_slot + 10].fill_(0xC3)
        step_buf = small_pool[:bucket].clone() if small_pool.shape[0] >= bucket else _make_kv_cache(bucket, kv_heads, fmt, device)
        swa_out_big = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=device)
        swa_out_big.view(torch.uint16).fill_(sentinel_bits)
        swa_out_ref = torch.empty((live_n, heads, 128), dtype=torch.bfloat16, device=device)
        swa_ring_small = _make_kv_cache(ring_rows, kv_heads, fmt, device)
        _call(swa_live, q_big, step_buf, big_pool, pos, rslots_big, first_big, g_big, swa_out_big, d_live, bucket, ring_rows)
        _call(swa_base, q_ref, step_buf[:live_n].contiguous(), swa_ring_small, pos[:live_n].contiguous(),
              rslots_small, first_small, g_ref, swa_out_ref, live_n, ring_rows)
        _assert_bits_equal(swa_out_big[:live_n], swa_out_ref, f"big-pid swa_gated out {fmt}")
        _assert_bits_equal(
            big_pool[big_ring_slot : big_ring_slot + live_n],
            swa_ring_small[:live_n],
            f"big-pid swa_gated ring commit {fmt}",
        )
        if fmt == "bf16":
            assert bool((big_pool[big_ring_slot + 10].view(torch.uint16) == sentinel_bits).all())
        else:
            assert bool((big_pool[big_ring_slot + 10] == 0xC3).all())
        assert bool((swa_out_big[live_n:].view(torch.uint16) == sentinel_bits).all())

    del big_pool, small_pool
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("world", [1, 2])
def test_lfm3_dense_nvfp4_ffn_live_rows_gpu_bitwise(world: int):
    """GPU oracle: lfm3_dense_nvfp4 W4A4 FFN vs the exact program (sparse <= 16 / wide >= 17 rows) at
    live counts across the 16-row chunk edges, clamping, NULL, and -1 ids."""
    import torch
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36760 + world)
    g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(world)

    ffn_base = compile_fp8_moe_aot(g=g, route="stream", max_rows=64, wire=False, live_rows=False)
    ffn_live = compile_fp8_moe_aot(g=g, route="stream", max_rows=64, wire=False, live_rows=True)
    w1, s1, w3, s3, w2, s2 = _make_lfm3_nvfp4_weights(g, device, seed=36760 + world)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3E11

    for bucket, live_vals in (
        (1, (0, 1)),
        (4, (0, 1, 4)),
        (16, (0, 1, 5, 15, 16)),
        (32, (0, 1, 5, 16, 17, 23, 32)),
        (64, (0, 1, 7, 16, 17, 32, 33, 64)),
    ):
        x_full = (torch.randn(bucket, g.hidden, generator=gen) * 0.9).bfloat16().to(device)
        ids_full = torch.zeros((bucket, 1), dtype=torch.int32, device=device)
        weights_full = torch.ones((bucket, 1), dtype=torch.float32, device=device)
        scratch_live = torch.empty(_scratch(ffn_live, bucket), dtype=torch.uint8, device=device)

        # Strict bitwise row-invariance oracle (spec == decode): row 0 executed alone must match
        # row 0 at EVERY live count (1, 16, 17, 32, 64) inside every bucket AND match non-live.
        ref_row0 = torch.empty((1, g.hidden), dtype=torch.bfloat16, device=device)
        _call(
            ffn_base,
            x_full[:1].contiguous(), ids_full[:1].contiguous(), weights_full[:1].contiguous(),
            w1, s1, w3, s3, w2, s2, ref_row0,
            torch.empty(_scratch(ffn_base, 1), dtype=torch.uint8, device=device), 1,
        )
        live_row0_across_counts = {}

        for live in live_vals:
            x_pad = x_full.clone()
            ids_pad = ids_full.clone()
            weights_pad = weights_full.clone()
            if live < bucket:
                # Poison padded inputs with NaN and VALID expert id 0 to prove MoePrep+MoeCombine ignore pads!
                x_pad[live:] = float("nan")
                ids_pad[live:] = 0
                weights_pad[live:] = float("nan")
            out_live = torch.empty((bucket, g.hidden), dtype=torch.bfloat16, device=device)
            out_live.view(torch.uint16).fill_(sentinel_bits)
            d_live.fill_(live)
            _call(ffn_live, x_pad, ids_pad, weights_pad, w1, s1, w3, s3, w2, s2, out_live, scratch_live, d_live, bucket)

            if live > 0:
                ref = torch.empty((live, g.hidden), dtype=torch.bfloat16, device=device)
                _call(
                    ffn_base,
                    x_full[:live].contiguous(), ids_full[:live].contiguous(), weights_full[:live].contiguous(),
                    w1, s1, w3, s3, w2, s2, ref,
                    torch.empty(_scratch(ffn_base, live), dtype=torch.uint8, device=device), live,
                )
                _assert_bits_equal(out_live[:live], ref, f"lfm3_ffn tp={world} b={bucket} l={live}")
                _assert_bits_equal(out_live[:1], ref_row0, f"lfm3_ffn row0 spec==decode tp={world} b={bucket} l={live}")
                _assert_finite_nonzero(out_live[:live], f"lfm3_ffn tp={world} b={bucket} l={live}")
                live_row0_across_counts[live] = out_live[:1].clone()
            if live < bucket:
                assert bool((out_live[live:].view(torch.uint16) == sentinel_bits).all())

        if bucket == 64:
            for live_a in (1, 16, 17, 32, 64):
                _assert_bits_equal(
                    live_row0_across_counts[live_a],
                    live_row0_across_counts[1],
                    f"lfm3_ffn strict row0 invariance bucket=64 live={live_a} vs live=1 tp={world}",
                )
            # Every row, not only row 0: rows [0, a) at live a equal the same rows at live 64.
            outs = {}
            for live_a in (1, 16, 17, 32, 64):
                o = torch.empty((bucket, g.hidden), dtype=torch.bfloat16, device=device)
                d_live.fill_(live_a)
                _call(ffn_live, x_full, ids_full, weights_full, w1, s1, w3, s3, w2, s2, o, scratch_live, d_live, bucket)
                outs[live_a] = o
            for live_a in (1, 16, 17, 32):
                _assert_bits_equal(outs[live_a][:live_a], outs[64][:live_a],
                                   f"lfm3_ffn rows invariance bucket=64 live={live_a} vs live=64 tp={world}")

    # Active skipped route (-1 expert id) + negative clamp + >bucket clamp + NULL fallback.
    bucket = 32
    x32 = (torch.randn(bucket, g.hidden, generator=gen) * 0.8).bfloat16().to(device)
    ids32 = torch.zeros((bucket, 1), dtype=torch.int32, device=device)
    ids32[2, 0] = -1  # Active skipped route -> exact zero output
    w32 = torch.ones((bucket, 1), dtype=torch.float32, device=device)
    sc32 = torch.empty(_scratch(ffn_live, bucket), dtype=torch.uint8, device=device)

    out_skip = torch.empty((bucket, g.hidden), dtype=torch.bfloat16, device=device)
    out_skip.view(torch.uint16).fill_(sentinel_bits)
    d_live.fill_(5)
    _call(ffn_live, x32, ids32, w32, w1, s1, w3, s3, w2, s2, out_skip, sc32, d_live, bucket)
    assert bool((out_skip[2] == 0).all())
    assert bool((out_skip[5:].view(torch.uint16) == sentinel_bits).all())

    d_live.fill_(-3)
    out_neg = torch.empty((bucket, g.hidden), dtype=torch.bfloat16, device=device)
    out_neg.view(torch.uint16).fill_(sentinel_bits)
    _call(ffn_live, x32, ids32, w32, w1, s1, w3, s3, w2, s2, out_neg, sc32, d_live, bucket)
    assert bool((out_neg.view(torch.uint16) == sentinel_bits).all())

    ref32 = torch.empty((bucket, g.hidden), dtype=torch.bfloat16, device=device)
    _call(ffn_base, x32, ids32, w32, w1, s1, w3, s3, w2, s2, ref32,
          torch.empty(_scratch(ffn_base, bucket), dtype=torch.uint8, device=device), bucket)

    d_live.fill_(bucket + 11)
    out_hi = torch.empty_like(ref32)
    _call(ffn_live, x32, ids32, w32, w1, s1, w3, s3, w2, s2, out_hi, sc32, d_live, bucket)
    _assert_bits_equal(out_hi, ref32, f"lfm3_ffn clamp > bucket tp={world}")

    out_null = torch.empty_like(ref32)
    _launch_with_null_live(
        ffn_live, x32, ids32, w32, w1, s1, w3, s3, w2, s2, out_null, sc32, None,
        scalars=(bucket,),
    )
    _assert_bits_equal(out_null, ref32, f"lfm3_ffn NULL tp={world}")
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("world", [1, 2])
def test_lfm3_dense_nvfp4_ffn_live_rows_every_count_gpu_bitwise(world: int):
    """spec == decode at every live count 1..64: the live program's rows equal the exact program's and
    the same rows of the full 64-row step in every bucket that holds them (one compiled callable)."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36780 + world)
    g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(world)
    ffn_base = compile_fp8_moe_aot(g=g, route="stream", max_rows=64, wire=False, live_rows=False)
    ffn_live = compile_fp8_moe_aot(g=g, route="stream", max_rows=64, wire=False, live_rows=True)
    w1, s1, w3, s3, w2, s2 = _make_lfm3_nvfp4_weights(g, device, seed=36780 + world)
    x = (torch.randn(64, g.hidden, generator=gen) * 0.9).bfloat16().to(device)
    ids = torch.zeros((64, 1), dtype=torch.int32, device=device)
    weights = torch.ones((64, 1), dtype=torch.float32, device=device)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3E21

    exact = {}
    for live in range(1, 65):
        ref = torch.empty((live, g.hidden), dtype=torch.bfloat16, device=device)
        _call(ffn_base, x[:live].contiguous(), ids[:live].contiguous(), weights[:live].contiguous(),
              w1, s1, w3, s3, w2, s2, ref,
              torch.empty(_scratch(ffn_base, live), dtype=torch.uint8, device=device), live)
        exact[live] = ref
    _assert_finite_nonzero(exact[64], f"lfm3_ffn exact tp={world}")

    full = None
    with kernel_resolution_guard():
        for bucket in (1, 2, 4, 8, 16, 32, 64):
            scratch = torch.empty(_scratch(ffn_live, bucket), dtype=torch.uint8, device=device)
            for live in range(1, bucket + 1):
                x_pad = x[:bucket].clone()
                ids_pad = ids[:bucket].clone()
                weights_pad = weights[:bucket].clone()
                x_pad[live:] = float("nan")
                weights_pad[live:] = float("nan")
                out = torch.empty((bucket, g.hidden), dtype=torch.bfloat16, device=device)
                out.view(torch.uint16).fill_(sentinel_bits)
                d_live.fill_(live)
                _call(ffn_live, x_pad, ids_pad, weights_pad, w1, s1, w3, s3, w2, s2, out, scratch, d_live, bucket)
                if bucket == 64 and live == 64:
                    full = out.clone()
                # Rows equal to the exact program, which runs the wide tile above 16 rows.
                _assert_bits_equal(out[:live], exact[live], f"lfm3_ffn tp={world} b={bucket} l={live}")
                # Row j at any live count equals row j at every other live count.
                _assert_bits_equal(out[:live], exact[64][:live], f"lfm3_ffn rows tp={world} b={bucket} l={live}")
                assert bool((out[live:].view(torch.uint16) == sentinel_bits).all()), (world, bucket, live)
    _assert_bits_equal(full, exact[64], f"lfm3_ffn full tp={world}")
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("world", [1, 2])
def test_lfm3_dense_nvfp4_ffn_large_capacity_small_bucket_scratch_gpu(world: int):
    """GPU + compute-sanitizer regression for Review #911 Blocker: max_rows=32768 with small buckets (1, 4, 16, 64)."""
    import torch
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot, fp8_moe_scratch_bytes

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36770 + world)
    g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(world)
    max_rows = 32768

    ffn_base = compile_fp8_moe_aot(g=g, route="stream", max_rows=max_rows, wire=False, live_rows=False)
    ffn_live = compile_fp8_moe_aot(g=g, route="stream", max_rows=max_rows, wire=False, live_rows=True)
    # Prove we are strictly above the 1024B metadata alignment threshold: exact 2048B vs bucket-only
    # 1024B (128-row chunks), live 9216B vs bucket-only 1024B (2049 compiled 16-row chunks).
    assert _scratch(ffn_base, 1) == fp8_moe_scratch_bytes(g, "stream", 1, wire=False) + 1024
    assert _scratch(ffn_live, 1) == fp8_moe_scratch_bytes(g, "stream", 1, wire=False, live_rows=True) + 8192
    assert _scratch(ffn_live, 1) == fp8_moe_scratch_bytes(g, "stream", 1, wire=False, max_rows=max_rows, live_rows=True)
    guard_bytes, guard_fill = 4096, 0xA5

    w1, s1, w3, s3, w2, s2 = _make_lfm3_nvfp4_weights(g, device, seed=36770 + world)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    sentinel_bits = 0x3E77

    x64 = (torch.randn(64, g.hidden, generator=gen) * 0.85).bfloat16().to(device)
    ids64 = torch.zeros((64, 1), dtype=torch.int32, device=device)
    weights64 = torch.ones((64, 1), dtype=torch.float32, device=device)

    ref_row0 = torch.empty((1, g.hidden), dtype=torch.bfloat16, device=device)
    _call(
        ffn_base,
        x64[:1].contiguous(), ids64[:1].contiguous(), weights64[:1].contiguous(),
        w1, s1, w3, s3, w2, s2, ref_row0,
        torch.empty(_scratch(ffn_base, 1), dtype=torch.uint8, device=device), 1,
    )

    for bucket, live in ((1, 1), (4, 1), (4, 4), (16, 16), (64, 1), (64, 16), (64, 17), (64, 64)):
        x_pad = x64[:bucket].clone().contiguous()
        ids_pad = ids64[:bucket].clone().contiguous()
        weights_pad = weights64[:bucket].clone().contiguous()
        if live < bucket:
            x_pad[live:] = float("nan")
            ids_pad[live:] = 0
            weights_pad[live:] = float("nan")
        out_live = torch.empty((bucket, g.hidden), dtype=torch.bfloat16, device=device)
        out_live.view(torch.uint16).fill_(sentinel_bits)
        # The EXACT reported scratch extent (0 slack): a guard band after it must stay untouched
        # (any write past the extent), and memcheck (PYTORCH_NO_CUDA_MEMORY_CACHING=1) sees reads too.
        extent = _scratch(ffn_live, bucket)
        scratch_guarded = torch.full((extent + guard_bytes,), guard_fill, dtype=torch.uint8, device=device)
        scratch_exact = scratch_guarded[:extent]
        d_live.fill_(live)
        _call(ffn_live, x_pad, ids_pad, weights_pad, w1, s1, w3, s3, w2, s2, out_live, scratch_exact, d_live, bucket)
        assert bool((scratch_guarded[extent:] == guard_fill).all()), (world, bucket, live, "scratch overrun")
        scratch_only = torch.empty(extent, dtype=torch.uint8, device=device)
        _call(ffn_live, x_pad, ids_pad, weights_pad, w1, s1, w3, s3, w2, s2, out_live, scratch_only, d_live, bucket)

        ref = torch.empty((live, g.hidden), dtype=torch.bfloat16, device=device)
        _call(
            ffn_base,
            x64[:live].contiguous(), ids64[:live].contiguous(), weights64[:live].contiguous(),
            w1, s1, w3, s3, w2, s2, ref,
            torch.empty(_scratch(ffn_base, live), dtype=torch.uint8, device=device), live,
        )
        _assert_bits_equal(out_live[:live], ref, f"max32768 tp={world} b={bucket} l={live}")
        _assert_bits_equal(out_live[:1], ref_row0, f"max32768 row0 invariance tp={world} b={bucket} l={live}")
        _assert_finite_nonzero(out_live[:live], f"max32768 tp={world} b={bucket} l={live}")
        if live < bucket:
            assert bool((out_live[live:].view(torch.uint16) == sentinel_bits).all())
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_lfm3_frozen_cuda_graph_replay_zero_allocs():
    """Capture ONE frozen bucket=64 CUDA graph chaining all LFM3 decode kernels; replay across dynamic *d_live_rows."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd import lfm3, pointwise
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(36799)
    bucket = 64
    width = 2048
    kv_heads = 4
    heads = 16
    qkvg_width = (heads + 2 * kv_heads) * 128 + heads
    g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1)

    # Compile all live + base counterparts ahead of graph capture (zero compile during capture/replay).
    emb_live = lfm3.compile_embedding(vocab=128000, live_rows=True)
    emb_base = lfm3.compile_embedding(vocab=128000, live_rows=False)
    rms_live = lfm3.compile_rms_norm(width=width, eps=1e-5, live_rows=True)
    rms_base = lfm3.compile_rms_norm(width=width, eps=1e-5, live_rows=False)
    proj_conv_live = pointwise.compile_bf16_projection_aot(width=width, outputs=3 * width, live_rows=True)
    proj_conv_base = pointwise.compile_bf16_projection_aot(width=width, outputs=3 * width, live_rows=False)
    conv_live = lfm3.compile_short_conv(channels=width, max_rows=bucket, live_rows=True)
    conv_base = lfm3.compile_short_conv(channels=width, max_rows=bucket, live_rows=False)
    sand_live = lfm3.compile_post_norm_residual_pre_norm(width=width, eps=1e-5, live_rows=True)
    sand_base = lfm3.compile_post_norm_residual_pre_norm(width=width, eps=1e-5, live_rows=False)
    ffn_live = compile_fp8_moe_aot(g=g, route="stream", max_rows=bucket, wire=False, live_rows=True)
    ffn_base = compile_fp8_moe_aot(g=g, route="stream", max_rows=bucket, wire=False, live_rows=False)
    proj_qkvg_live = pointwise.compile_bf16_projection_aot(width=width, outputs=qkvg_width, live_rows=True)
    proj_qkvg_base = pointwise.compile_bf16_projection_aot(width=width, outputs=qkvg_width, live_rows=False)
    qkvg_full_live = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt="i8", active_pairs=32, with_gate=True, live_rows=True)
    qkvg_full_base = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt="i8", active_pairs=32, with_gate=True, live_rows=False)
    # `split_row_capacity = max(max_rows, max_splits)` must hold `bucket * splits = 64 * 2 = 128` records.
    gqa_full_live = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt="i8", max_rows=bucket * 2, sliding=False, live_rows=True)
    gqa_full_base = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt="i8", max_rows=bucket * 2, sliding=False, live_rows=False)
    qkvg_swa_live = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt="fp8", active_pairs=64, with_gate=True, live_rows=True)
    qkvg_swa_base = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt="fp8", active_pairs=64, with_gate=True, live_rows=False)
    swa_live = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt="fp8", max_rows=bucket, sliding=True, live_rows=True)
    swa_base = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt="fp8", max_rows=bucket, sliding=True, live_rows=False)
    post_live = lfm3.compile_post_norm_residual(width=width, eps=1e-5, live_rows=True)
    post_base = lfm3.compile_post_norm_residual(width=width, eps=1e-5, live_rows=False)

    # Static weights & tables.
    embed_w = (torch.randn(128000, width, generator=gen) * 0.25).bfloat16().to(device)
    norm_w0 = (torch.randn(width, generator=gen) * 0.2 + 1.0).bfloat16().to(device)
    norm_w1 = (torch.randn(width, generator=gen) * 0.2 + 1.0).bfloat16().to(device)
    norm_w2 = (torch.randn(width, generator=gen) * 0.2 + 1.0).bfloat16().to(device)
    w_conv_in = (torch.randn(3 * width, width, generator=gen) * 0.04).bfloat16().to(device)
    w_taps = (torch.randn(width, 7, generator=gen) * 0.2).bfloat16().to(device)
    w1, s1, w3, s3, w2, s2 = _make_lfm3_nvfp4_weights(g, device, seed=36799)
    w_qkvg = (torch.randn(qkvg_width, width, generator=gen) * 0.04).bfloat16().to(device)
    q_w = (torch.randn(128, generator=gen) * 0.2 + 1.0).bfloat16().to(device)
    k_w = (torch.randn(128, generator=gen) * 0.2 + 1.0).bfloat16().to(device)
    cos_full, sin_full = _rope_tables_gpu(512, 1_000_000.0, device)
    cos_swa, sin_swa = _rope_tables_gpu(512, 10_000.0, device)

    # Persistent graph-captured workspace tensors (fixed addresses across replays).
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    tokens = torch.zeros(bucket, dtype=torch.int32, device=device)
    hidden = torch.zeros((bucket, width), dtype=torch.bfloat16, device=device)
    norm = torch.zeros((bucket, width), dtype=torch.bfloat16, device=device)
    proj_c = torch.zeros((bucket, 3, width), dtype=torch.bfloat16, device=device)
    conv_out = torch.zeros((bucket, width), dtype=torch.bfloat16, device=device)
    ffn_out = torch.zeros((bucket, width), dtype=torch.bfloat16, device=device)
    qkvg_buf = torch.zeros((bucket, qkvg_width), dtype=torch.bfloat16, device=device)
    q_full_buf = torch.zeros((bucket, heads, 128), dtype=torch.bfloat16, device=device)
    g_full_buf = torch.zeros((bucket, heads), dtype=torch.bfloat16, device=device)
    attn_full_out = torch.zeros((bucket, heads, 128), dtype=torch.bfloat16, device=device)
    q_swa_buf = torch.zeros((bucket, heads, 128), dtype=torch.bfloat16, device=device)
    g_swa_buf = torch.zeros((bucket, heads), dtype=torch.bfloat16, device=device)
    attn_swa_out = torch.zeros((bucket, heads, 128), dtype=torch.bfloat16, device=device)

    ids = torch.zeros((bucket, 1), dtype=torch.int32, device=device)
    weights = torch.ones((bucket, 1), dtype=torch.float32, device=device)
    ffn_scratch = torch.empty(_scratch(ffn_live, bucket), dtype=torch.uint8, device=device)
    gqa_scratch = torch.empty(_scratch(gqa_full_live, bucket), dtype=torch.uint8, device=device)

    history_stride = 7 * width
    conv_hist = torch.zeros((8, 7, width), dtype=torch.bfloat16, device=device)
    conv_first = torch.zeros(bucket, dtype=torch.int32, device=device)
    conv_slots = torch.zeros(bucket, dtype=torch.int32, device=device)
    positions = torch.zeros(bucket, dtype=torch.int64, device=device)
    full_slots = torch.zeros(bucket, dtype=torch.int64, device=device)
    pages = torch.zeros((bucket, 2), dtype=torch.int32, device=device)
    full_cache = _make_kv_cache(128, kv_heads, "i8", device, fill_byte=0x00)
    swa_step = _make_kv_cache(bucket, kv_heads, "fp8", device, fill_byte=0x00)
    swa_step_slots = torch.arange(bucket, dtype=torch.int64, device=device)
    swa_ring_rows = 16
    swa_ring = _make_kv_cache(8 * swa_ring_rows, kv_heads, "fp8", device, fill_byte=0x00)
    swa_ring_slots = torch.zeros(bucket, dtype=torch.int64, device=device)

    def _run_chain():
        _call(emb_live, embed_w, tokens, hidden, d_live, bucket, 0)
        _call(rms_live, hidden, norm_w0, norm, d_live, bucket)
        _call(proj_conv_live, norm, w_conv_in, proj_c.view(bucket, 3 * width), d_live, bucket)
        _call(conv_live, proj_c, w_taps, conv_hist, conv_first, conv_slots, conv_out, d_live, bucket, history_stride)
        _call(sand_live, hidden, conv_out, norm_w1, norm_w2, hidden, norm, d_live, bucket)
        _call(ffn_live, norm, ids, weights, w1, s1, w3, s3, w2, s2, ffn_out, ffn_scratch, d_live, bucket)
        _call(sand_live, hidden, ffn_out, norm_w0, norm_w1, hidden, norm, d_live, bucket)
        _call(proj_qkvg_live, norm, w_qkvg, qkvg_buf, d_live, bucket)
        _call(qkvg_full_live, qkvg_buf, q_w, k_w, cos_full, sin_full, positions, full_slots, q_full_buf, full_cache, g_full_buf, d_live, bucket)
        _call(gqa_full_live, q_full_buf, full_cache, positions, pages, g_full_buf, attn_full_out, gqa_scratch, d_live, bucket, 2, 2)
        _call(qkvg_swa_live, qkvg_buf, q_w, k_w, cos_swa, sin_swa, positions, swa_step_slots, q_swa_buf, swa_step, g_swa_buf, d_live, bucket)
        _call(swa_live, q_swa_buf, swa_step, swa_ring, positions, swa_ring_slots, conv_first, g_swa_buf, attn_swa_out, d_live, bucket, swa_ring_rows)
        _call(post_live, hidden, attn_swa_out.view(bucket, width), norm_w2, hidden, d_live, bucket)

    # Warmup on dedicated non-default stream before capture, fencing all default-stream staging first.
    cap_stream = torch.cuda.Stream(device=device)
    d_live.fill_(4)
    tokens.fill_(11)
    positions.copy_(torch.arange(bucket, dtype=torch.int64, device=device))
    full_slots.copy_(torch.arange(bucket, dtype=torch.int64, device=device))
    swa_ring_slots.copy_(torch.arange(bucket, dtype=torch.int64, device=device) % swa_ring_rows)
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        _run_chain()
    cap_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("lfm3 live graph capture"):
        with torch.cuda.graph(graph, stream=cap_stream):
            _run_chain()
    cap_stream.synchronize()

    # Replay the EXACT SAME captured graph across dynamic live row counts with ZERO allocations!
    sentinel_bits = 0x3C55
    base_hist = (torch.randn(8, 7, width, generator=gen) * 0.25).bfloat16().to(device)
    base_full_cache = _make_kv_cache(128, kv_heads, "i8", device, fill_byte=0x22)
    base_swa_ring = _make_kv_cache(8 * swa_ring_rows, kv_heads, "fp8", device, fill_byte=0x44)
    step_toks = torch.randint(0, 128000, (bucket,), generator=gen, dtype=torch.int32).to(device)
    step_pos = torch.arange(bucket, dtype=torch.int64, device=device)
    step_fslots = torch.arange(bucket, dtype=torch.int64, device=device)
    step_rslots = torch.arange(bucket, dtype=torch.int64, device=device) % swa_ring_rows
    step_pages = torch.zeros((bucket, 2), dtype=torch.int32, device=device)
    step_pages[:, 1] = 1

    # Pre-allocate reference buffers outside the alloc-checked replay window.
    for live in (0, 1, 3, 16, 17, 31, 64, 5, 0):
        # Reset inputs/state + poison padded tails.
        tokens.copy_(step_toks)
        positions.copy_(step_pos)
        full_slots.copy_(step_fslots)
        swa_ring_slots.copy_(step_rslots)
        pages.copy_(step_pages)
        conv_first.zero_()
        conv_slots.zero_()
        if live < bucket:
            tokens[live:] = 999_999_999
            positions[live:] = 999_999
            full_slots[live:] = 127  # Canary slot 127 must remain untouched!
            swa_ring_slots[live:] = 7 * swa_ring_rows  # Canary ring slot must remain untouched!
            conv_slots[live:] = 7  # Canary conv slot 7 must remain untouched!
            pages[live:] = 999_999_999
        conv_hist.copy_(base_hist)
        full_cache.copy_(base_full_cache)
        swa_ring.copy_(base_swa_ring)
        hidden.view(torch.uint16).fill_(sentinel_bits)
        attn_full_out.view(torch.uint16).fill_(sentinel_bits)
        attn_swa_out.view(torch.uint16).fill_(sentinel_bits)
        d_live.fill_(live)

        torch.cuda.synchronize()
        allocs_before = _gpu_alloc_count()
        with kernel_resolution_guard("lfm3 live graph replay"):
            with torch.cuda.stream(cap_stream):
                graph.replay()
        cap_stream.synchronize()
        allocs_after = _gpu_alloc_count()
        assert allocs_after == allocs_before, f"CUDA graph replay allocated GPU memory at live={live}"

        # Exact-row non-live eager oracle on `live` rows.
        ref_hist = base_hist.clone()
        ref_fcache = base_full_cache.clone()
        ref_sring = base_swa_ring.clone()
        if live > 0:
            r_hidden = torch.empty((live, width), dtype=torch.bfloat16, device=device)
            r_norm = torch.empty((live, width), dtype=torch.bfloat16, device=device)
            r_proj_c = torch.empty((live, 3, width), dtype=torch.bfloat16, device=device)
            r_conv_out = torch.empty((live, width), dtype=torch.bfloat16, device=device)
            r_ffn_out = torch.empty((live, width), dtype=torch.bfloat16, device=device)
            r_qkvg = torch.empty((live, qkvg_width), dtype=torch.bfloat16, device=device)
            r_qf = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=device)
            r_gf = torch.empty((live, heads), dtype=torch.bfloat16, device=device)
            r_af = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=device)
            r_qs = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=device)
            r_gs = torch.empty((live, heads), dtype=torch.bfloat16, device=device)
            r_as = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=device)
            r_sstep = _make_kv_cache(live, kv_heads, "fp8", device, fill_byte=0x00)

            _call(emb_base, embed_w, step_toks[:live].contiguous(), r_hidden, live, 0)
            _call(rms_base, r_hidden, norm_w0, r_norm, live)
            _call(proj_conv_base, r_norm, w_conv_in, r_proj_c.view(live, 3 * width), live)
            _call(
                conv_base,
                r_proj_c, w_taps, ref_hist,
                torch.zeros(live, dtype=torch.int32, device=device),
                torch.zeros(live, dtype=torch.int32, device=device),
                r_conv_out, live, history_stride,
            )
            _call(sand_base, r_hidden, r_conv_out, norm_w1, norm_w2, r_hidden, r_norm, live)
            _call(
                ffn_base,
                r_norm, ids[:live].contiguous(), weights[:live].contiguous(),
                w1, s1, w3, s3, w2, s2, r_ffn_out,
                torch.empty(_scratch(ffn_base, live), dtype=torch.uint8, device=device), live,
            )
            _call(sand_base, r_hidden, r_ffn_out, norm_w0, norm_w1, r_hidden, r_norm, live)
            _call(proj_qkvg_base, r_norm, w_qkvg, r_qkvg, live)
            _call(
                qkvg_full_base,
                r_qkvg, q_w, k_w, cos_full, sin_full,
                step_pos[:live].contiguous(), step_fslots[:live].contiguous(),
                r_qf, ref_fcache, r_gf, live,
            )
            _call(
                gqa_full_base,
                r_qf, ref_fcache, step_pos[:live].contiguous(), step_pages[:live].contiguous(),
                r_gf, r_af, torch.empty(_scratch(gqa_full_base, live), dtype=torch.uint8, device=device),
                live, 2, 2,
            )
            _call(
                qkvg_swa_base,
                r_qkvg, q_w, k_w, cos_swa, sin_swa,
                step_pos[:live].contiguous(), torch.arange(live, dtype=torch.int64, device=device),
                r_qs, r_sstep, r_gs, live,
            )
            _call(
                swa_base,
                r_qs, r_sstep, ref_sring, step_pos[:live].contiguous(), step_rslots[:live].contiguous(),
                torch.zeros(live, dtype=torch.int32, device=device), r_gs, r_as, live, swa_ring_rows,
            )
            _call(post_base, r_hidden, r_as.view(live, width), norm_w2, r_hidden, live)

            _assert_bits_equal(hidden[:live], r_hidden, f"graph replay hidden live={live}")
            _assert_bits_equal(attn_full_out[:live], r_af, f"graph replay full attn live={live}")
            _assert_bits_equal(attn_swa_out[:live], r_as, f"graph replay swa attn live={live}")
            _assert_finite_nonzero(hidden[:live], f"graph replay hidden live={live}")

        _assert_bits_equal(conv_hist, ref_hist, f"graph replay conv_hist live={live}")
        _assert_bits_equal(full_cache, ref_fcache, f"graph replay full_cache live={live}")
        _assert_bits_equal(swa_ring, ref_sring, f"graph replay swa_ring live={live}")
        if live < bucket:
            assert bool((hidden[live:].view(torch.uint16) == sentinel_bits).all())
            assert bool((attn_full_out[live:].view(torch.uint16) == sentinel_bits).all())
            assert bool((attn_swa_out[live:].view(torch.uint16) == sentinel_bits).all())
    torch.cuda.synchronize()
