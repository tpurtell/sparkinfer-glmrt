"""CPU offline AOT + SM12x GPU verification for #348 MiMo V2.6 Pro ``*d_live_rows`` decode kernels."""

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
        timeout=600,
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_mimo_live_rows_aot_export_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header validation, zero-spill cubin audit, and fail-closed checks."""
    code = rf"""
import inspect
import re
import struct
import subprocess
from dataclasses import replace
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import (
    MIMO_V2_FLASH, MIMO_V26_FLASH, MIMO_V26_PRO, exportable_compilation, validate_exported_header,
)
from b12x.integration.cuteafd._mimo_kernels import (
    MimoGqaAttention, MimoQkvRope, MimoRingCommit, MimoRowSplitMerge, MimoSplitMerge, RouterHiLoAdd,
)
from b12x.integration.cuteafd import mimo_attention as attn
from b12x.integration.cuteafd import mimo_ffn as ffn

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

# 1. Verify internal live_rows_ptr signatures and non-live __call__ signature preservation.
for cls, method in (
    (MimoQkvRope, "_launch"),
    (MimoQkvRope, "kernel"),
    (MimoGqaAttention, "_launch"),
    (MimoGqaAttention, "kernel"),
    (MimoGqaAttention, "verify_i8_d256_kernel"),
    (MimoSplitMerge, "_launch"),
    (MimoSplitMerge, "kernel"),
    (MimoSplitMerge, "warp_kernel_d256"),
    (MimoRowSplitMerge, "_launch"),
    (MimoRowSplitMerge, "kernel"),
    (MimoRowSplitMerge, "warp_kernel"),
    (MimoRingCommit, "_launch"),
    (MimoRingCommit, "kernel"),
    (RouterHiLoAdd, "_launch"),
    (RouterHiLoAdd, "kernel"),
):
    sig = inspect.signature(getattr(cls, method))
    assert "live_rows_ptr" in sig.parameters, f"{{cls.__name__}}.{{method}} missing live_rows_ptr"
    assert sig.parameters["live_rows_ptr"].default is None, f"{{cls.__name__}}.{{method}} default not None"

for cls in (MimoQkvRope, MimoGqaAttention, MimoSplitMerge, MimoRowSplitMerge, MimoRingCommit, RouterHiLoAdd):
    call_sig = inspect.signature(cls.__call__)
    assert "live_rows_ptr" not in call_sig.parameters, (
        f"{{cls.__name__}}.__call__ must stay unchanged for byte-exact non-live .h preservation"
    )

pro = MIMO_V26_PRO
pro2 = replace(pro, name="mimo_v2_pro_tp2", heads=pro.heads // 2, full_kv_heads=pro.full_kv_heads // 2,
               swa_kv_heads=pro.swa_kv_heads // 2, dense_inter=pro.dense_inter // 2)
flash = MIMO_V2_FLASH
flash26 = MIMO_V26_FLASH

cases = [
    # Norms, routers, expert input quant, FP8 LM head
    ("mimop_norm", lambda live: ffn.compile_mimo_norm_aot(pro, live_rows=live)),
    ("mimop_norm_head_split", lambda live: ffn.compile_mimo_norm_aot(pro, head_split=True, live_rows=live)),
    ("mimo_norm", lambda live: ffn.compile_mimo_norm_aot(flash, live_rows=live)),
    ("mimop_router_scores", lambda live: ffn.compile_mimo_router_scores_aot(pro, live_rows=live)),
    ("mimo_router_scores", lambda live: ffn.compile_mimo_router_scores_aot(flash, live_rows=live)),
    ("mimof_router_scores", lambda live: ffn.compile_mimo_router_scores_aot(flash26, live_rows=live)),
    ("mimop_expert_input_quant", lambda live: ffn.compile_mimo_expert_input_quant_aot(pro, live_rows=live)),
    ("mimo_expert_input_quant", lambda live: ffn.compile_mimo_expert_input_quant_aot(flash, live_rows=live)),
    ("mimop_head_fp8", lambda live: attn.compile_mimo_head_fp8_aot(pro, live_rows=live)),
    # Dense FFN (W8 decode TP1/TP2, BF16, dual FP8)
    ("mimop_ffn_w8_m64", lambda live: ffn.compile_mimo_ffn_aot(pro, max_rows=64, fp8_only="decode", live_rows=live)),
    ("mimop2_ffn_w8_m64", lambda live: ffn.compile_mimo_ffn_aot(pro2, max_rows=64, fp8_only="decode", live_rows=live)),
    ("mimop_ffn_bf16_m64", lambda live: ffn.compile_mimo_ffn_aot(pro, max_rows=64, inter=2048, live_rows=live)),
    ("mimop_ffn_fp8_m64", lambda live: ffn.compile_mimo_ffn_aot(pro, max_rows=64, inter=2048, fp8=True, live_rows=live)),
    # Output projection (W8 decode TP1/TP2, dual FP8, BF16)
    ("mimop_o_w8_m64", lambda live: attn.compile_mimo_o_aot(pro, max_rows=64, fp8_only="decode", live_rows=live)),
    ("mimop2_o_w8_m64", lambda live: attn.compile_mimo_o_aot(pro2, max_rows=64, fp8_only="decode", live_rows=live)),
    ("mimop_o_fp8_m64", lambda live: attn.compile_mimo_o_aot(pro, max_rows=64, fp8=True, live_rows=live)),
    ("mimop_o_bf16_m64", lambda live: attn.compile_mimo_o_aot(pro, max_rows=64, fp8=False, live_rows=live)),
    # QKV projection (full + SWA, TP1 + TP2)
    ("mimop_full_qkv_proj_m64", lambda live: attn.compile_mimo_qkv_projection_aot(pro, kind="full", max_rows=64, fp8_only="decode", live_rows=live)),
    ("mimop_swa_qkv_proj_m64", lambda live: attn.compile_mimo_qkv_projection_aot(pro, kind="swa", max_rows=64, fp8_only="decode", live_rows=live)),
    ("mimop2_full_qkv_proj_m64", lambda live: attn.compile_mimo_qkv_projection_aot(pro2, kind="full", max_rows=64, fp8_only="decode", live_rows=live)),
    # QKV post (all KV formats: full bf16/int8/fp8/i8/i8:i4/i4, SWA bf16/int8/fp8/i8)
    ("mimop_full_qkv_post_bf16", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="full", max_rows=64, kv="bf16", live_rows=live)),
    ("mimop_full_qkv_post_int8", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="full", max_rows=64, kv="int8", live_rows=live)),
    ("mimop_full_qkv_post_fp8", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="full", max_rows=64, kv="fp8", live_rows=live)),
    ("mimop_full_qkv_post_i8", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="full", max_rows=64, kv="i8", live_rows=live)),
    ("mimop_full_qkv_post_i8_i4", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="full", max_rows=64, kv="i8:i4", live_rows=live)),
    ("mimop_full_qkv_post_i4", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="full", max_rows=64, kv="i4", live_rows=live)),
    ("mimop_swa_qkv_post_bf16", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="swa", max_rows=64, kv="bf16", live_rows=live)),
    ("mimop_swa_qkv_post_int8", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="swa", max_rows=64, kv="int8", live_rows=live)),
    ("mimop_swa_qkv_post_fp8", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="swa", max_rows=64, kv="fp8", live_rows=live)),
    ("mimop_swa_qkv_post_i8", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="swa", max_rows=64, kv="i8", live_rows=live)),
    # Fused QKV producer (W8 decode, BF16, dual FP8)
    ("mimop_full_producer_w8_m64", lambda live: attn.compile_mimo_producer_aot(pro, kind="full", max_rows=64, fp8_only="decode", kv="bf16", live_rows=live)),
    ("mimop_full_producer_bf16_m64", lambda live: attn.compile_mimo_producer_aot(pro, kind="full", max_rows=64, kv="bf16", live_rows=live)),
    ("mimop_swa_producer_fp8_m64", lambda live: attn.compile_mimo_producer_aot(pro, kind="swa", max_rows=64, fp8=True, kv="fp8", live_rows=live)),
    # GQA decode attention (full + SWA, all KV formats + TP2)
    ("mimop_full_attn_bf16_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="full", route="decode", max_rows=64, kv="bf16", live_rows=live)),
    ("mimop_full_attn_int8_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="full", route="decode", max_rows=64, kv="int8", live_rows=live)),
    ("mimop_full_attn_fp8_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="full", route="decode", max_rows=64, kv="fp8", live_rows=live)),
    ("mimop_full_attn_i8_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="full", route="decode", max_rows=64, kv="i8", live_rows=live)),
    ("mimop_full_attn_i8_i4_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="full", route="decode", max_rows=64, kv="i8:i4", live_rows=live)),
    ("mimop_full_attn_i4_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="full", route="decode", max_rows=64, kv="i4", live_rows=live)),
    ("mimop_swa_attn_bf16_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="swa", route="decode", max_rows=64, kv="bf16", live_rows=live)),
    ("mimop_swa_attn_int8_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="swa", route="decode", max_rows=64, kv="int8", live_rows=live)),
    ("mimop_swa_attn_fp8_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="swa", route="decode", max_rows=64, kv="fp8", live_rows=live)),
    ("mimop_swa_attn_i8_m64", lambda live: attn.compile_mimo_attention_aot(pro, kind="swa", route="decode", max_rows=64, kv="i8", live_rows=live)),
    ("mimop2_full_attn_bf16_m64", lambda live: attn.compile_mimo_attention_aot(pro2, kind="full", route="decode", max_rows=64, kv="bf16", live_rows=live)),
    ("mimop2_swa_attn_bf16_m64", lambda live: attn.compile_mimo_attention_aot(pro2, kind="swa", route="decode", max_rows=64, kv="bf16", live_rows=live)),
]

def extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf_magic = bytes((0x7F, 0x45, 0x4C, 0x46))
    elf64_le = bytes((0x7F, 0x45, 0x4C, 0x46, 0x02, 0x01))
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

        # Verify non-live symbols on all MiMo-owned launch classes never gained a trailing _None mangling.
        if "expert_input_quant" not in label and "head_fp8" not in label and "ffn_fp8" not in label:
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
        base_max_stack = max(r[2] for r in base_res)
        live_max_stack = max(r[2] for r in live_res)
        legacy_kv8_attn = label in (
            "mimop_full_attn_int8_m64", "mimop_full_attn_fp8_m64",
            "mimop_swa_attn_int8_m64", "mimop_swa_attn_fp8_m64",
        )
        for fn, reg, stack, shared, local in live_res:
            assert local == 0, (
                f"{{arch}} {{label}} live {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
            )
            if not legacy_kv8_attn:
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

# 2. Prefill-only / W8A8 prefill paths must fail closed when live_rows=True.
for desc, fn in (
    ("full_qkv_proj_prefill", lambda: attn.compile_mimo_qkv_projection_aot(pro, kind="full", max_rows=512, fp8_only="prefill", live_rows=True)),
    ("swa_qkv_proj_prefill", lambda: attn.compile_mimo_qkv_projection_aot(pro, kind="swa", max_rows=512, fp8_only="prefill", live_rows=True)),
    ("full_producer_prefill", lambda: attn.compile_mimo_producer_aot(pro, kind="full", max_rows=512, fp8_only="prefill", live_rows=True)),
    ("swa_producer_prefill", lambda: attn.compile_mimo_producer_aot(pro, kind="swa", max_rows=512, fp8_only="prefill", live_rows=True)),
    ("full_attn_bf16_prefill", lambda: attn.compile_mimo_attention_aot(pro, kind="full", route="prefill", max_rows=512, kv="bf16", live_rows=True)),
    ("full_attn_int8_prefill", lambda: attn.compile_mimo_attention_aot(pro, kind="full", route="prefill", max_rows=512, kv="int8", live_rows=True)),
    ("full_attn_i8_prefill", lambda: attn.compile_mimo_attention_aot(pro, kind="full", route="prefill", max_rows=512, kv="i8", live_rows=True)),
    ("swa_attn_bf16_prefill", lambda: attn.compile_mimo_attention_aot(pro, kind="swa", route="prefill", max_rows=512, kv="bf16", live_rows=True)),
    ("o_w8_prefill", lambda: attn.compile_mimo_o_aot(pro, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("ffn_w8_prefill", lambda: ffn.compile_mimo_ffn_aot(pro, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("prefill_router_scores", lambda: ffn.compile_mimo_prefill_router_scores_aot(pro, live_rows=True)),
):
    try:
        fn()
    except ValueError:
        pass
    else:
        raise AssertionError(f"{{desc}} did not reject live_rows=True")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


def test_mimo_warm_cache_and_non_live_determinism(tmp_path: Path):
    """Verify cold vs warm disk-cache AOT exports produce byte-identical .h and .cubin files."""
    cache_dir = tmp_path / "b12x_cache"
    cache_dir.mkdir()
    out_cold = tmp_path / "cold"
    out_warm = tmp_path / "warm"
    out_cold.mkdir()
    out_warm.mkdir()

    def _run_export(out_dir: Path) -> subprocess.CompletedProcess:
        code = rf"""
import hashlib, json, struct
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import MIMO_V2_FLASH, MIMO_V26_PRO, exportable_compilation
from b12x.integration.cuteafd import mimo_attention as attn
from b12x.integration.cuteafd import mimo_ffn as ffn

describe_target("sm121")
out = Path({str(out_dir)!r})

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

pro = MIMO_V26_PRO
progs = [
    ("mimop_norm", lambda live: ffn.compile_mimo_norm_aot(pro, live_rows=live)),
    ("mimop_router_scores", lambda live: ffn.compile_mimo_router_scores_aot(pro, live_rows=live)),
    ("mimo_router_scores", lambda live: ffn.compile_mimo_router_scores_aot(MIMO_V2_FLASH, live_rows=live)),
    ("mimop_head_fp8", lambda live: attn.compile_mimo_head_fp8_aot(pro, live_rows=live)),
    ("mimop_full_qkv_proj", lambda live: attn.compile_mimo_qkv_projection_aot(pro, kind="full", max_rows=64, fp8_only="decode", live_rows=live)),
    ("mimop_full_qkv_post_i8", lambda live: attn.compile_mimo_qkv_post_aot(pro, kind="full", max_rows=64, kv="i8", live_rows=live)),
    ("mimop_full_attn_bf16", lambda live: attn.compile_mimo_attention_aot(pro, kind="full", route="decode", max_rows=64, kv="bf16", live_rows=live)),
    ("mimop_swa_attn_bf16", lambda live: attn.compile_mimo_attention_aot(pro, kind="swa", route="decode", max_rows=64, kv="bf16", live_rows=live)),
    ("mimop_o_w8", lambda live: attn.compile_mimo_o_aot(pro, max_rows=64, fp8_only="decode", live_rows=live)),
    ("mimop_ffn_w8", lambda live: ffn.compile_mimo_ffn_aot(pro, max_rows=64, fp8_only="decode", live_rows=live)),
]

# Populate / hit the warm disk+memory caches first (cold on pass 1, warm on pass 2).
for name, build in progs:
    for live in (False, True):
        build(live)
        build(live)
# Also warm-check expert_input_quant cache hits without polluting exportable IR.
for live in (False, True):
    ffn.compile_mimo_expert_input_quant_aot(pro, live_rows=live)
    ffn.compile_mimo_expert_input_quant_aot(pro, live_rows=live)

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
                "B12X_CACHE_DIR": str(cache_dir),
            },
        )

    cold = _run_export(out_cold)
    assert cold.returncode == 0, f"cold failed:\n{cold.stdout}\n{cold.stderr}"
    warm = _run_export(out_warm)
    assert warm.returncode == 0, f"warm failed:\n{warm.stdout}\n{warm.stderr}"
    assert (out_cold / "digests.json").read_text() == (out_warm / "digests.json").read_text()


# ---------------------------------------------------------------------------
# SM12x GPU verification: bitwise parity, pad-row isolation, big-pid 64-bit
# addressing, frozen CUDA graph replay, and compute-sanitizer sweep.
# ---------------------------------------------------------------------------


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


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


def _cos_sin_table(max_pos: int, kind: str, device) -> "torch.Tensor":
    import torch

    theta = 1.0e7 if kind == "full" else 1.0e4
    pos = torch.arange(max_pos + 1, dtype=torch.float32, device=device)
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
    angles = pos[:, None] * inv[None, :]
    return torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()


def _make_row_fp8_weight(n: int, k: int, *, gen, device):
    """Per-row x 128-K scaled E4M3 weight + row-major scale [N, K/128] (MiMo decode ABI)."""
    import torch

    w_bf16 = (torch.randn((n, k), generator=gen) * 0.25).bfloat16().to(device)
    kb = k // 128
    blocks = w_bf16.float().view(n, kb, 128)
    amax = blocks.abs().amax(dim=2).clamp_min(1e-4)
    scale = (amax / 448.0).contiguous()
    w_fp8 = (blocks / scale[:, :, None]).to(torch.float8_e4m3fn).view(n, k).contiguous()
    return w_bf16, w_fp8, scale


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


def _kv_cache_tensor(slots: int, g, kind: str, kv: str, device, fill_byte: int = 0xA5):
    import torch
    from b12x.integration.cuteafd.mimo_attention import record_bytes

    if kv == "bf16":
        raw = torch.full((slots, record_bytes(g, kind, kv)), fill_byte, dtype=torch.uint8, device=device)
        return raw.view(torch.bfloat16).view(slots, g.record_elems(kind))
    return torch.full((slots, record_bytes(g, kind, kv)), fill_byte, dtype=torch.uint8, device=device)


BUCKETS = (4, 8, 16, 32, 64)
LIVE_TARGETS = (0, 1, 3, 4, 7, 16, 31, 64)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("head_split", [False, True])
def test_mimo_norm_live_rows_gpu_bitwise(head_split: bool):
    """GPU oracle: mimo_norm bitwise parity, in-place residual isolation, clamping, NULL fallback."""
    import torch
    from b12x.integration.cuteafd._common import MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_ffn import compile_mimo_norm_aot

    dev = torch.device("cuda")
    g = MIMO_V26_PRO
    h = g.hidden
    gen = torch.Generator(device="cpu").manual_seed(34801 + int(head_split))
    prog_ex = compile_mimo_norm_aot(g, head_split=head_split, live_rows=False)
    prog_lv = compile_mimo_norm_aot(g, head_split=head_split, live_rows=True)

    res_clean = (torch.randn((64, h), generator=gen) * 1.5).bfloat16().to(dev)
    d0_clean = (torch.randn((64, h), generator=gen) * 0.5).bfloat16().to(dev)
    d1_clean = (torch.randn((64, h), generator=gen) * 0.5).bfloat16().to(dev)
    w = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)

    for deltas in (0, 1, 2):
        for bucket in BUCKETS:
            for live in [x for x in LIVE_TARGETS if x <= bucket]:
                res_lv = res_clean[:bucket].clone()
                d0_lv = d0_clean[:bucket].clone()
                d1_lv = d1_clean[:bucket].clone()
                if live < bucket:
                    res_lv[live:].fill_(float("nan"))
                    d0_lv[live:].fill_(float("nan"))
                    d1_lv[live:].fill_(float("nan"))
                out_lv = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                d_live = torch.tensor([live], dtype=torch.int32, device=dev)
                prog_lv.launch(res_lv, d0_lv, d1_lv, w, out_lv, d_live, scalars=(bucket, deltas))
                torch.cuda.synchronize()
                if live > 0:
                    res_rf = res_clean[:live].clone()
                    out_rf = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                    prog_ex.launch(res_rf, d0_clean[:live], d1_clean[:live], w, out_rf, scalars=(live, deltas))
                    torch.cuda.synchronize()
                    _assert_finite_nonzero(out_lv[:live], f"norm hs={head_split} d={deltas} b={bucket} l={live}")
                    _assert_bits_equal(out_lv[:live], out_rf, f"norm out b={bucket} l={live}")
                    _assert_bits_equal(res_lv[:live], res_rf, f"norm res b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(out_lv[live:].float()).all()
                    assert torch.isnan(res_lv[live:].float()).all()

    # Clamping (> bucket -> bucket, negative -> 0) and NULL fallback (-> bucket).
    bucket = 16
    res_rf = res_clean[:bucket].clone()
    out_rf = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    prog_ex.launch(res_rf, d0_clean[:bucket], d1_clean[:bucket], w, out_rf, scalars=(bucket, 1))
    torch.cuda.synchronize()

    res_hi = res_clean[:bucket].clone()
    out_hi = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
    prog_lv.launch(res_hi, d0_clean[:bucket], d1_clean[:bucket], w, out_hi,
                   torch.tensor([999], dtype=torch.int32, device=dev), scalars=(bucket, 1))
    torch.cuda.synchronize()
    _assert_bits_equal(out_hi, out_rf, "norm clamp >bucket")
    _assert_bits_equal(res_hi, res_rf, "norm res clamp >bucket")

    res_neg = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
    out_neg = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
    prog_lv.launch(res_neg, d0_clean[:bucket], d1_clean[:bucket], w, out_neg,
                   torch.tensor([-7], dtype=torch.int32, device=dev), scalars=(bucket, 1))
    torch.cuda.synchronize()
    assert torch.isnan(out_neg.float()).all() and torch.isnan(res_neg.float()).all()

    res_null = res_clean[:bucket].clone()
    out_null = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
    _launch_with_null_live(prog_lv, res_null, d0_clean[:bucket], d1_clean[:bucket], w, out_null, None,
                           scalars=(bucket, 1))
    torch.cuda.synchronize()
    _assert_bits_equal(out_null, out_rf, "norm NULL fallback")
    _assert_bits_equal(res_null, res_rf, "norm res NULL fallback")


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("family", ["pro", "flash"])
def test_mimo_router_scores_and_expert_input_quant_live_rows_gpu(family: str):
    """GPU oracle: MiMo BF16/FP32-HiLo router scores and MXFP8 wire expert_input_quant."""
    import torch
    from b12x.integration.cuteafd._common import MIMO_V2_FLASH, MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_ffn import (
        compile_mimo_expert_input_quant_aot, compile_mimo_router_scores_aot, router_scratch_bytes, split_router_weight,
    )

    dev = torch.device("cuda")
    g = MIMO_V26_PRO if family == "pro" else MIMO_V2_FLASH
    gen = torch.Generator(device="cpu").manual_seed(34810 + int(family == "flash"))

    rtr_ex = compile_mimo_router_scores_aot(g, live_rows=False)
    rtr_lv = compile_mimo_router_scores_aot(g, live_rows=True)
    qnt_ex = compile_mimo_expert_input_quant_aot(g, live_rows=False)
    qnt_lv = compile_mimo_expert_input_quant_aot(g, live_rows=True)

    x_clean = (torch.randn((64, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    w_raw = (torch.randn((g.routed_experts, g.hidden), generator=gen) * 0.2).float()
    w_rtr = (split_router_weight(w_raw) if g.router_fp32 else w_raw.bfloat16()).to(dev)
    sc_buf = torch.empty((router_scratch_bytes(g, 64),), dtype=torch.uint8, device=dev)
    row_bytes = g.hidden + g.hidden // 32
    dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)

    for bucket in BUCKETS:
        for live in [x for x in LIVE_TARGETS if x <= bucket]:
            x_in = x_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)

            logits_lv = torch.full((bucket, g.routed_experts), float("nan"), dtype=torch.float32, device=dev)
            rtr_lv.launch(x_in, w_rtr, logits_lv, sc_buf, d_live, scalars=(bucket,))

            wire_lv = torch.full((bucket, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
            qnt_lv.launch(x_in, wire_lv, wire_lv[:, g.hidden :], dummy_mma, d_live, scalars=(bucket, bucket))
            torch.cuda.synchronize()

            if live > 0:
                logits_rf = torch.empty((live, g.routed_experts), dtype=torch.float32, device=dev)
                rtr_ex.launch(x_clean[:live], w_rtr, logits_rf, sc_buf, scalars=(live,))
                wire_rf = torch.full((live, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
                qnt_ex.launch(x_clean[:live], wire_rf, wire_rf[:, g.hidden :], dummy_mma, scalars=(live, live))
                torch.cuda.synchronize()

                _assert_finite_nonzero(logits_lv[:live], f"router {family} b={bucket} l={live}")
                _assert_bits_equal(logits_lv[:live], logits_rf, f"router {family} b={bucket} l={live}")
                assert torch.equal(wire_lv[:live], wire_rf), f"quant {family} b={bucket} l={live}"
            if live < bucket:
                assert torch.isnan(logits_lv[live:]).all()
                assert (wire_lv[live:] == 0xA5).all()

    # Clamping & NULL fallback on both router and quant.
    bucket = 16
    logits_rf = torch.empty((bucket, g.routed_experts), dtype=torch.float32, device=dev)
    rtr_ex.launch(x_clean[:bucket], w_rtr, logits_rf, sc_buf, scalars=(bucket,))
    wire_rf = torch.full((bucket, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
    qnt_ex.launch(x_clean[:bucket], wire_rf, wire_rf[:, g.hidden :], dummy_mma, scalars=(bucket, bucket))
    torch.cuda.synchronize()

    for label, launcher in (
        ("clamp_hi", lambda lo, wi: (
            rtr_lv.launch(x_clean[:bucket], w_rtr, lo, sc_buf, torch.tensor([128], dtype=torch.int32, device=dev), scalars=(bucket,)),
            qnt_lv.launch(x_clean[:bucket], wi, wi[:, g.hidden :], dummy_mma, torch.tensor([128], dtype=torch.int32, device=dev), scalars=(bucket, bucket)),
        )),
        ("null", lambda lo, wi: (
            _launch_with_null_live(rtr_lv, x_clean[:bucket], w_rtr, lo, sc_buf, None, scalars=(bucket,)),
            _launch_with_null_live(qnt_lv, x_clean[:bucket], wi, wi[:, g.hidden :], dummy_mma, None, scalars=(bucket, bucket)),
        )),
    ):
        lo = torch.full((bucket, g.routed_experts), float("nan"), dtype=torch.float32, device=dev)
        wi = torch.full((bucket, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
        launcher(lo, wi)
        torch.cuda.synchronize()
        _assert_bits_equal(lo, logits_rf, f"router {family} {label}")
        assert torch.equal(wi, wire_rf), f"quant {family} {label}"

    lo_neg = torch.full((bucket, g.routed_experts), float("nan"), dtype=torch.float32, device=dev)
    wi_neg = torch.full((bucket, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
    d_neg = torch.tensor([-3], dtype=torch.int32, device=dev)
    rtr_lv.launch(x_clean[:bucket], w_rtr, lo_neg, sc_buf, d_neg, scalars=(bucket,))
    qnt_lv.launch(x_clean[:bucket], wi_neg, wi_neg[:, g.hidden :], dummy_mma, d_neg, scalars=(bucket, bucket))
    torch.cuda.synchronize()
    assert torch.isnan(lo_neg).all() and (wi_neg == 0xA5).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_mimo_qkv_proj_o_ffn_head_live_rows_gpu():
    """GPU oracle: MiMo qkv_projection, o_proj (W8/dual-FP8/BF16), dense FFN (W8/dual-FP8/BF16), and head_fp8."""
    import torch
    from b12x.integration.cuteafd._common import MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_attention import (
        compile_mimo_head_fp8_aot, compile_mimo_o_aot, compile_mimo_qkv_projection_aot,
    )
    from b12x.integration.cuteafd.mimo_ffn import compile_mimo_ffn_aot

    dev = torch.device("cuda")
    g = MIMO_V26_PRO
    gen = torch.Generator(device="cpu").manual_seed(34820)
    x_clean = (torch.randn((64, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    attn_w = g.heads * g.v_head_dim
    attn_clean = (torch.randn((64, attn_w), generator=gen) * 0.5).bfloat16().to(dev)

    # 1. QKV projections (full + SWA, fp8_rows=64, fp8_rows=0 W8A16, and crossing fp8_rows=16)
    for kind in ("full", "swa"):
        qkv_ex = compile_mimo_qkv_projection_aot(g, kind=kind, max_rows=64, fp8_only="decode", live_rows=False)
        qkv_lv = compile_mimo_qkv_projection_aot(g, kind=kind, max_rows=64, fp8_only="decode", live_rows=True)
        qw = g.qkv_width(kind)
        _, w_fp8, w_s = _make_row_fp8_weight(qw, g.hidden, gen=gen, device=dev)
        sc_bytes = qkv_lv.scratch_bytes(64)["scratch"]
        fp8_modes = (64, 0, 16) if kind == "full" else (64,)
        for fp8_rows in fp8_modes:
            for bucket in BUCKETS:
                for live in [x for x in LIVE_TARGETS if x <= bucket]:
                    x_in = x_clean[:bucket].clone()
                    if live < bucket:
                        x_in[live:].fill_(float("nan"))
                    sc_lv = torch.full((sc_bytes,), 0xFF, dtype=torch.uint8, device=dev)
                    qkv_out = sc_lv[: bucket * qw * 2].view(torch.bfloat16).view(bucket, qw)
                    qkv_out.fill_(float("nan"))
                    d_live = torch.tensor([live], dtype=torch.int32, device=dev)
                    qkv_lv.launch(x_in, w_fp8, w_s, sc_lv, d_live, scalars=(bucket, fp8_rows))
                    torch.cuda.synchronize()
                    if live > 0:
                        sc_rf = torch.empty((sc_bytes,), dtype=torch.uint8, device=dev)
                        qkv_ex.launch(x_clean[:live], w_fp8, w_s, sc_rf, scalars=(live, fp8_rows))
                        torch.cuda.synchronize()
                        ref = sc_rf[: live * qw * 2].view(torch.bfloat16).view(live, qw)
                        _assert_finite_nonzero(qkv_out[:live], f"qkv_proj {kind} fp8={fp8_rows} b={bucket} l={live}")
                        _assert_bits_equal(qkv_out[:live], ref, f"qkv_proj {kind} fp8={fp8_rows} b={bucket} l={live}")
                    if live < bucket:
                        assert torch.isnan(qkv_out[live:].float()).all()
        # NULL & clamping check
        sc_rf = torch.empty((sc_bytes,), dtype=torch.uint8, device=dev)
        qkv_ex.launch(x_clean[:16], w_fp8, w_s, sc_rf, scalars=(16, 64))
        sc_nl = torch.empty((sc_bytes,), dtype=torch.uint8, device=dev)
        _launch_with_null_live(qkv_lv, x_clean[:16], w_fp8, w_s, sc_nl, None, scalars=(16, 64))
        torch.cuda.synchronize()
        _assert_bits_equal(
            sc_nl[: 16 * qw * 2].view(torch.bfloat16), sc_rf[: 16 * qw * 2].view(torch.bfloat16), f"qkv_proj {kind} NULL"
        )

    # 2. o_proj (W8 decode, dual FP8 with fp8_rows=64 and fp8_rows=0, BF16)
    wo_b, wo_f, wo_s = _make_row_fp8_weight(g.hidden, attn_w, gen=gen, device=dev)
    o_w8_ex = compile_mimo_o_aot(g, max_rows=64, fp8_only="decode", live_rows=False)
    o_w8_lv = compile_mimo_o_aot(g, max_rows=64, fp8_only="decode", live_rows=True)
    o_fp8_ex = compile_mimo_o_aot(g, max_rows=64, fp8=True, live_rows=False)
    o_fp8_lv = compile_mimo_o_aot(g, max_rows=64, fp8=True, live_rows=True)
    o_bf_ex = compile_mimo_o_aot(g, max_rows=64, fp8=False, live_rows=False)
    o_bf_lv = compile_mimo_o_aot(g, max_rows=64, fp8=False, live_rows=True)
    o_sc = torch.empty((max(256, o_w8_lv.scratch_bytes(64)["scratch"]),), dtype=torch.uint8, device=dev)

    for bucket in BUCKETS:
        for live in [x for x in LIVE_TARGETS if x <= bucket]:
            a_in = attn_clean[:bucket].clone()
            if live < bucket:
                a_in[live:].fill_(float("nan"))
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)
            for tag, launch_lv, launch_ex in (
                ("o_w8_64",
                 lambda out: o_w8_lv.launch(a_in, wo_f, wo_s, out, o_sc, d_live, scalars=(bucket, 64)),
                 lambda out: o_w8_ex.launch(attn_clean[:live], wo_f, wo_s, out, o_sc, scalars=(live, 64))),
                ("o_w8_0",
                 lambda out: o_w8_lv.launch(a_in, wo_f, wo_s, out, o_sc, d_live, scalars=(bucket, 0)),
                 lambda out: o_w8_ex.launch(attn_clean[:live], wo_f, wo_s, out, o_sc, scalars=(live, 0))),
                ("o_fp8_64",
                 lambda out: o_fp8_lv.launch(a_in, wo_b, wo_f, wo_s, out, d_live, scalars=(bucket, 64)),
                 lambda out: o_fp8_ex.launch(attn_clean[:live], wo_b, wo_f, wo_s, out, scalars=(live, 64))),
                ("o_fp8_0",
                 lambda out: o_fp8_lv.launch(a_in, wo_b, wo_f, wo_s, out, d_live, scalars=(bucket, 0)),
                 lambda out: o_fp8_ex.launch(attn_clean[:live], wo_b, wo_f, wo_s, out, scalars=(live, 0))),
                ("o_bf16",
                 lambda out: o_bf_lv.launch(a_in, wo_b, out, d_live, scalars=(bucket,)),
                 lambda out: o_bf_ex.launch(attn_clean[:live], wo_b, out, scalars=(live,))),
            ):
                out_lv = torch.full((bucket, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
                launch_lv(out_lv)
                torch.cuda.synchronize()
                if live > 0:
                    out_rf = torch.empty((live, g.hidden), dtype=torch.bfloat16, device=dev)
                    launch_ex(out_rf)
                    torch.cuda.synchronize()
                    _assert_finite_nonzero(out_lv[:live], f"{tag} b={bucket} l={live}")
                    _assert_bits_equal(out_lv[:live], out_rf, f"{tag} b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(out_lv[live:].float()).all()

    # 3. Dense FFN (W8 decode at inter=2048 & full Pro inter=16384, dual FP8, BF16)
    inter = 2048
    wgu_b, wgu_f, wgu_s = _make_row_fp8_weight(2 * inter, g.hidden, gen=gen, device=dev)
    wdn_b, wdn_f, wdn_s = _make_row_fp8_weight(g.hidden, inter, gen=gen, device=dev)
    f_w8_ex = compile_mimo_ffn_aot(g, max_rows=64, inter=inter, fp8_only="decode", live_rows=False)
    f_w8_lv = compile_mimo_ffn_aot(g, max_rows=64, inter=inter, fp8_only="decode", live_rows=True)
    f_fp8_ex = compile_mimo_ffn_aot(g, max_rows=64, inter=inter, fp8=True, live_rows=False)
    f_fp8_lv = compile_mimo_ffn_aot(g, max_rows=64, inter=inter, fp8=True, live_rows=True)
    f_bf_ex = compile_mimo_ffn_aot(g, max_rows=64, inter=inter, fp8=False, live_rows=False)
    f_bf_lv = compile_mimo_ffn_aot(g, max_rows=64, inter=inter, fp8=False, live_rows=True)
    f_sc = torch.empty((f_w8_lv.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)

    for bucket in BUCKETS:
        for live in [x for x in LIVE_TARGETS if x <= bucket]:
            x_in = x_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)
            for tag, launch_lv, launch_ex in (
                ("ffn_w8",
                 lambda out: f_w8_lv.launch(x_in, wgu_f, wgu_s, wdn_f, wdn_s, out, f_sc, d_live, scalars=(bucket, 64)),
                 lambda out: f_w8_ex.launch(x_clean[:live], wgu_f, wgu_s, wdn_f, wdn_s, out, f_sc, scalars=(live, 64))),
                ("ffn_fp8",
                 lambda out: f_fp8_lv.launch(x_in, wgu_b, wgu_f, wgu_s, wdn_b, wdn_f, wdn_s, out, f_sc, d_live, scalars=(bucket, 64)),
                 lambda out: f_fp8_ex.launch(x_clean[:live], wgu_b, wgu_f, wgu_s, wdn_b, wdn_f, wdn_s, out, f_sc, scalars=(live, 64))),
                ("ffn_bf16",
                 lambda out: f_bf_lv.launch(x_in, wgu_b, wdn_b, out, f_sc, d_live, scalars=(bucket,)),
                 lambda out: f_bf_ex.launch(x_clean[:live], wgu_b, wdn_b, out, f_sc, scalars=(live,))),
            ):
                out_lv = torch.full((bucket, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
                launch_lv(out_lv)
                torch.cuda.synchronize()
                if live > 0:
                    out_rf = torch.empty((live, g.hidden), dtype=torch.bfloat16, device=dev)
                    launch_ex(out_rf)
                    torch.cuda.synchronize()
                    _assert_finite_nonzero(out_lv[:live], f"{tag} b={bucket} l={live}")
                    _assert_bits_equal(out_lv[:live], out_rf, f"{tag} b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(out_lv[live:].float()).all()

    # 4. FP8 LM head (up to 16 rows per launch)
    from dataclasses import replace
    g_head = replace(g, vocab_size=4096)
    _, wh_f, wh_s = _make_row_fp8_weight(g_head.vocab_size, g_head.hidden, gen=gen, device=dev)
    h_ex = compile_mimo_head_fp8_aot(g_head, live_rows=False)
    h_lv = compile_mimo_head_fp8_aot(g_head, live_rows=True)
    for bucket in (4, 8, 16):
        for live in (0, 1, 3, 4, 7, 16):
            if live > bucket:
                continue
            x_in = x_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
            out_lv = torch.full((bucket, g_head.vocab_size), float("nan"), dtype=torch.float32, device=dev)
            h_lv.launch(x_in, wh_f, wh_s, out_lv, torch.tensor([live], dtype=torch.int32, device=dev), scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                out_rf = torch.empty((live, g_head.vocab_size), dtype=torch.float32, device=dev)
                h_ex.launch(x_clean[:live], wh_f, wh_s, out_rf, scalars=(live,))
                torch.cuda.synchronize()
                _assert_finite_nonzero(out_lv[:live], f"head_fp8 b={bucket} l={live}")
                _assert_bits_equal(out_lv[:live], out_rf, f"head_fp8 b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(out_lv[live:]).all()
    out_nl = torch.full((16, g_head.vocab_size), float("nan"), dtype=torch.float32, device=dev)
    out_rf = torch.empty((16, g_head.vocab_size), dtype=torch.float32, device=dev)
    h_ex.launch(x_clean[:16], wh_f, wh_s, out_rf, scalars=(16,))
    _launch_with_null_live(h_lv, x_clean[:16], wh_f, wh_s, out_nl, None, scalars=(16,))
    torch.cuda.synchronize()
    _assert_bits_equal(out_nl, out_rf, "head_fp8 NULL")


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    "kind,kv",
    [
        ("full", "bf16"), ("full", "int8"), ("full", "fp8"),
        ("full", "i8"), ("full", "i8:i4"), ("full", "i4"),
        ("swa", "bf16"), ("swa", "int8"), ("swa", "fp8"), ("swa", "i8"),
    ],
)
def test_mimo_qkv_post_live_rows_gpu(kind: str, kv: str):
    """GPU oracle: mimo_{full,swa}_qkv_post bitwise parity, negative-slot skip preservation, and pad isolation."""
    import torch
    from b12x.integration.cuteafd._common import MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_attention import compile_mimo_qkv_post_aot

    dev = torch.device("cuda")
    g = MIMO_V26_PRO
    gen = torch.Generator(device="cpu").manual_seed(34830 + hash((kind, kv)) % 1000)

    post_ex = compile_mimo_qkv_post_aot(g, kind=kind, max_rows=64, kv=kv, live_rows=False)
    post_lv = compile_mimo_qkv_post_aot(g, kind=kind, max_rows=64, kv=kv, live_rows=True)

    qw = g.qkv_width(kind)
    qkv_clean = (torch.randn((64, qw), generator=gen) * 0.5).bfloat16().to(dev)
    pos_clean = torch.randint(0, 500, (64,), generator=gen, dtype=torch.int64).to(dev)
    cs = _cos_sin_table(512, kind, dev)

    # Slots layout: [0..63] active slots (with row 1 set to -1 to verify negative-slot skip preservation!),
    # [64..127] sentinel live-memory slots that padded tail rows point at and MUST NEVER write.
    slots_clean = torch.arange(64, dtype=torch.int64, device=dev)
    slots_clean[1] = -1

    for bucket in BUCKETS:
        for live in [x for x in LIVE_TARGETS if x <= bucket]:
            qkv_in = qkv_clean[:bucket].clone()
            pos_in = pos_clean[:bucket].clone()
            slots_in = slots_clean[:bucket].clone()
            if live < bucket:
                qkv_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999_999)
                slots_in[live:] = 64 + torch.arange(bucket - live, dtype=torch.int64, device=dev)

            q_lv = torch.full((bucket, g.heads, g.qk_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
            kv_lv = _kv_cache_tensor(128, g, kind, kv, dev, fill_byte=0xA5)
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)
            post_lv.launch(qkv_in, pos_in, cs, slots_in, q_lv, kv_lv, d_live, scalars=(bucket,))
            torch.cuda.synchronize()

            kv_rf = _kv_cache_tensor(128, g, kind, kv, dev, fill_byte=0xA5)
            if live > 0:
                q_rf = torch.empty((live, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
                post_ex.launch(qkv_clean[:live], pos_clean[:live], cs, slots_clean[:live], q_rf, kv_rf, scalars=(live,))
                torch.cuda.synchronize()
                _assert_finite_nonzero(q_lv[:live], f"qkv_post {kind} {kv} b={bucket} l={live}")
                _assert_bits_equal(q_lv[:live], q_rf, f"qkv_post q {kind} {kv} b={bucket} l={live}")
            # Entire 128-slot KV cache must match byte-for-byte (slot 1 negative-skip untouched, slots 64..127 untouched!)
            assert torch.equal(kv_lv.view(torch.uint8), kv_rf.view(torch.uint8)), (
                f"qkv_post kv {kind} {kv} b={bucket} l={live}"
            )
            if live < bucket:
                assert torch.isnan(q_lv[live:].float()).all()

    # Clamping & NULL fallback
    bucket = 16
    q_rf = torch.empty((bucket, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
    kv_rf = _kv_cache_tensor(128, g, kind, kv, dev, fill_byte=0xA5)
    post_ex.launch(qkv_clean[:bucket], pos_clean[:bucket], cs, slots_clean[:bucket], q_rf, kv_rf, scalars=(bucket,))
    q_nl = torch.full_like(q_rf, float("nan"))
    kv_nl = _kv_cache_tensor(128, g, kind, kv, dev, fill_byte=0xA5)
    _launch_with_null_live(post_lv, qkv_clean[:bucket], pos_clean[:bucket], cs, slots_clean[:bucket], q_nl, kv_nl, None,
                           scalars=(bucket,))
    torch.cuda.synchronize()
    _assert_bits_equal(q_nl, q_rf, f"qkv_post {kind} {kv} NULL")
    assert torch.equal(kv_nl.view(torch.uint8), kv_rf.view(torch.uint8))


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_mimo_fused_producer_live_rows_gpu():
    """GPU oracle: fused compile_mimo_producer_aot (W8 decode, dual FP8, BF16)."""
    import torch
    from b12x.integration.cuteafd._common import MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_attention import compile_mimo_producer_aot

    dev = torch.device("cuda")
    g = MIMO_V26_PRO
    gen = torch.Generator(device="cpu").manual_seed(34835)
    x_clean = (torch.randn((64, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    pos_clean = torch.randint(0, 256, (64,), generator=gen, dtype=torch.int64).to(dev)
    slots_clean = torch.arange(64, dtype=torch.int64, device=dev)
    slots_clean[0] = -1

    for kind, kv, mode in (("full", "bf16", "w8"), ("swa", "fp8", "fp8"), ("full", "i8", "bf16")):
        qw = g.qkv_width(kind)
        wb, wf, ws = _make_row_fp8_weight(qw, g.hidden, gen=gen, device=dev)
        cs = _cos_sin_table(260, kind, dev)
        if mode == "w8":
            p_ex = compile_mimo_producer_aot(g, kind=kind, max_rows=64, fp8_only="decode", kv=kv, live_rows=False)
            p_lv = compile_mimo_producer_aot(g, kind=kind, max_rows=64, fp8_only="decode", kv=kv, live_rows=True)
        elif mode == "fp8":
            p_ex = compile_mimo_producer_aot(g, kind=kind, max_rows=64, fp8=True, kv=kv, live_rows=False)
            p_lv = compile_mimo_producer_aot(g, kind=kind, max_rows=64, fp8=True, kv=kv, live_rows=True)
        else:
            p_ex = compile_mimo_producer_aot(g, kind=kind, max_rows=64, kv=kv, live_rows=False)
            p_lv = compile_mimo_producer_aot(g, kind=kind, max_rows=64, kv=kv, live_rows=True)
        sc = torch.empty((p_lv.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)

        for bucket in (8, 32, 64):
            for live in (0, 1, 7, bucket):
                x_in = x_clean[:bucket].clone()
                pos_in = pos_clean[:bucket].clone()
                slots_in = slots_clean[:bucket].clone()
                if live < bucket:
                    x_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(999_999_999)
                    slots_in[live:] = 64 + torch.arange(bucket - live, dtype=torch.int64, device=dev)
                q_lv = torch.full((bucket, g.heads, g.qk_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
                kv_lv = _kv_cache_tensor(128, g, kind, kv, dev, fill_byte=0xA5)
                d_live = torch.tensor([live], dtype=torch.int32, device=dev)
                if mode == "w8":
                    p_lv.launch(x_in, pos_in, slots_in, cs, wf, ws, kv_lv, q_lv, sc, d_live, scalars=(bucket, 64))
                elif mode == "fp8":
                    p_lv.launch(x_in, pos_in, slots_in, cs, wb, wf, ws, kv_lv, q_lv, sc, d_live, scalars=(bucket, 64))
                else:
                    p_lv.launch(x_in, pos_in, slots_in, cs, wb, kv_lv, q_lv, sc, d_live, scalars=(bucket,))
                torch.cuda.synchronize()

                kv_rf = _kv_cache_tensor(128, g, kind, kv, dev, fill_byte=0xA5)
                if live > 0:
                    q_rf = torch.empty((live, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
                    if mode == "w8":
                        p_ex.launch(x_clean[:live], pos_clean[:live], slots_clean[:live], cs, wf, ws, kv_rf, q_rf, sc, scalars=(live, 64))
                    elif mode == "fp8":
                        p_ex.launch(x_clean[:live], pos_clean[:live], slots_clean[:live], cs, wb, wf, ws, kv_rf, q_rf, sc, scalars=(live, 64))
                    else:
                        p_ex.launch(x_clean[:live], pos_clean[:live], slots_clean[:live], cs, wb, kv_rf, q_rf, sc, scalars=(live,))
                    torch.cuda.synchronize()
                    _assert_bits_equal(q_lv[:live], q_rf, f"producer {mode} {kind} {kv} b={bucket} l={live}")
                assert torch.equal(kv_lv.view(torch.uint8), kv_rf.view(torch.uint8))
                if live < bucket:
                    assert torch.isnan(q_lv[live:].float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("kv", ["bf16", "int8", "fp8", "i8", "i8:i4", "i4"])
def test_mimo_full_attention_live_rows_gpu(kv: str):
    """GPU oracle: MiMo full GQA decode attention (splits=16) across all KV formats + poisoned OOB tail."""
    import torch
    from b12x.integration.cuteafd._common import MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_attention import compile_mimo_attention_aot, compile_mimo_qkv_post_aot

    dev = torch.device("cuda")
    g = MIMO_V26_PRO
    gen = torch.Generator(device="cpu").manual_seed(34840 + hash(kv) % 1000)

    post = compile_mimo_qkv_post_aot(g, kind="full", max_rows=256, kv=kv, live_rows=False)
    attn_ex = compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=kv, live_rows=False)
    attn_lv = compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=kv, live_rows=True)

    # Populate 6 pages (384 slots) of genuine KV records via qkv_post.
    num_pages = 6
    kv_cache = _kv_cache_tensor(num_pages * g.page_rows, g, "full", kv, dev, fill_byte=0xA5)
    cs = _cos_sin_table(512, "full", dev)
    qw = g.qkv_width("full")
    for p in range(num_pages):
        qkv_p = (torch.randn((g.page_rows, qw), generator=gen) * 0.5).bfloat16().to(dev)
        pos_p = torch.arange(p * g.page_rows, (p + 1) * g.page_rows, dtype=torch.int64, device=dev)
        slots_p = torch.arange(p * g.page_rows, (p + 1) * g.page_rows, dtype=torch.int64, device=dev)
        q_tmp = torch.empty((g.page_rows, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
        post.launch(qkv_p, pos_p, cs, slots_p, q_tmp, kv_cache, scalars=(g.page_rows,))
    torch.cuda.synchronize()

    q_clean = (torch.randn((64, g.heads, g.qk_head_dim), generator=gen) * 0.5).bfloat16().to(dev)
    # Mix short (1-page) and multi-page (up to 383 tokens) decode rows with shuffled page tables.
    pos_clean = torch.tensor([(i * 19 + 5) % (num_pages * g.page_rows) for i in range(64)], dtype=torch.int64, device=dev)
    table_stride = num_pages
    pt_clean = torch.zeros((64, table_stride), dtype=torch.int32, device=dev)
    for r in range(64):
        perm = torch.roll(torch.arange(num_pages, dtype=torch.int32, device=dev), shifts=r % num_pages)
        pt_clean[r] = perm

    sc_lv = torch.empty((attn_lv.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    sc_ex = torch.empty((attn_ex.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    splits = 16

    for bucket in BUCKETS:
        for live in [x for x in LIVE_TARGETS if x <= bucket]:
            q_in = q_clean[:bucket].clone()
            pos_in = pos_clean[:bucket].clone()
            pt_in = pt_clean[:bucket].clone()
            if live < bucket:
                q_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999_999)
                pt_in[live:].fill_(999_999_999)

            out_lv = torch.full((bucket, g.heads, g.v_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)
            attn_lv.launch(q_in, kv_cache, pos_in, pt_in, out_lv, sc_lv, d_live, scalars=(bucket, table_stride, splits))
            torch.cuda.synchronize()

            if live > 0:
                out_rf = torch.empty((live, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
                attn_ex.launch(q_clean[:live], kv_cache, pos_clean[:live], pt_clean[:live], out_rf, sc_ex,
                               scalars=(live, table_stride, splits))
                torch.cuda.synchronize()
                _assert_finite_nonzero(out_lv[:live], f"full_attn {kv} b={bucket} l={live}")
                _assert_bits_equal(out_lv[:live], out_rf, f"full_attn {kv} b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(out_lv[live:].float()).all()

    # Clamping (> bucket -> bucket, negative -> 0) and NULL fallback
    bucket = 16
    out_rf = torch.empty((bucket, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
    attn_ex.launch(q_clean[:bucket], kv_cache, pos_clean[:bucket], pt_clean[:bucket], out_rf, sc_ex,
                   scalars=(bucket, table_stride, splits))
    out_hi = torch.full_like(out_rf, float("nan"))
    attn_lv.launch(q_clean[:bucket], kv_cache, pos_clean[:bucket], pt_clean[:bucket], out_hi, sc_lv,
                   torch.tensor([200], dtype=torch.int32, device=dev), scalars=(bucket, table_stride, splits))
    out_nl = torch.full_like(out_rf, float("nan"))
    _launch_with_null_live(attn_lv, q_clean[:bucket], kv_cache, pos_clean[:bucket], pt_clean[:bucket], out_nl, sc_lv,
                           None, scalars=(bucket, table_stride, splits))
    out_neg = torch.full_like(out_rf, float("nan"))
    attn_lv.launch(q_clean[:bucket], kv_cache, pos_clean[:bucket], pt_clean[:bucket], out_neg, sc_lv,
                   torch.tensor([-1], dtype=torch.int32, device=dev), scalars=(bucket, table_stride, splits))
    torch.cuda.synchronize()
    _assert_bits_equal(out_hi, out_rf, f"full_attn {kv} clamp_hi")
    _assert_bits_equal(out_nl, out_rf, f"full_attn {kv} NULL")
    assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("kv", ["bf16", "int8", "fp8", "i8"])
def test_mimo_swa_attention_live_rows_gpu(kv: str):
    """GPU oracle: MiMo SWA decode attention + ring commit across all KV formats + sentinel/negative slot safety."""
    import torch
    from b12x.integration.cuteafd._common import MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_attention import compile_mimo_attention_aot, compile_mimo_qkv_post_aot

    dev = torch.device("cuda")
    g = MIMO_V26_PRO
    gen = torch.Generator(device="cpu").manual_seed(34850 + hash(kv) % 1000)

    post = compile_mimo_qkv_post_aot(g, kind="swa", max_rows=256, kv=kv, live_rows=False)
    attn_ex = compile_mimo_attention_aot(g, kind="swa", route="decode", max_rows=64, kv=kv, live_rows=False)
    attn_lv = compile_mimo_attention_aot(g, kind="swa", route="decode", max_rows=64, kv=kv, live_rows=True)

    # 8 rings: rings 0..3 hold real history, ring 4..6 unused, ring 7 is sentinel ring for poisoned padded rows!
    num_rings = 8
    ring_init = _kv_cache_tensor(num_rings * g.ring_rows, g, "swa", kv, dev, fill_byte=0xA5)
    cs = _cos_sin_table(512, "swa", dev)
    qw = g.qkv_width("swa")

    # Pre-populate rings 0..3 with 160 tokens of history (spanning > window=128).
    hist_len = 160
    for ring_id in range(4):
        qkv_h = (torch.randn((hist_len, qw), generator=gen) * 0.5).bfloat16().to(dev)
        pos_h = torch.arange(hist_len, dtype=torch.int64, device=dev)
        slots_h = ring_id * g.ring_rows + (pos_h % g.ring_rows)
        q_tmp = torch.empty((hist_len, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
        post.launch(qkv_h, pos_h, cs, slots_h, q_tmp, ring_init, scalars=(hist_len,))

    # Build a 64-row decode/verify batch spanning 4 sequences (16 consecutive rows per sequence, or mix).
    # Sequence 0 starts at pos 0 (step-only), seq 1 at pos 30 (ring+step < 1 tile),
    # seq 2 at pos 150 (ring+step spanning 2 tiles), seq 3 at pos 158 (ring+step).
    starts = (0, 30, 150, 158)
    pos_list, rslot_list, sf_list = [], [], []
    for r in range(64):
        seq = r // 16
        off = r % 16
        p = starts[seq] + off
        pos_list.append(p)
        rslot_list.append(seq * g.ring_rows + (p % g.ring_rows))
        sf_list.append(seq * 16)
    pos_clean = torch.tensor(pos_list, dtype=torch.int64, device=dev)
    rslots_clean = torch.tensor(rslot_list, dtype=torch.int64, device=dev)
    sf_clean = torch.tensor(sf_list, dtype=torch.int32, device=dev)
    # Test negative ring_slot skip on active row 2 while still reading from ring/step!
    # Wait: attention uses ring_slots[row] to compute ring_base for older keys; row 0..15 has pos 0..15 all in kv_step!
    # So row 2 (seq 0, pos 2, seq_start 0) reads ONLY kv_step and skips ring commit when ring_slots[2] = -1!
    rslots_clean[2] = -1

    qkv_step_src = (torch.randn((64, qw), generator=gen) * 0.5).bfloat16().to(dev)
    q_clean = torch.empty((64, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
    kv_step_clean = _kv_cache_tensor(64, g, "swa", kv, dev, fill_byte=0xA5)
    step_slots = torch.arange(64, dtype=torch.int64, device=dev)
    post.launch(qkv_step_src, pos_clean, cs, step_slots, q_clean, kv_step_clean, scalars=(64,))
    sinks = (torch.randn((g.heads,), generator=gen) * 0.5).bfloat16().to(dev)
    sc = torch.empty((attn_lv.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    torch.cuda.synchronize()

    for bucket in BUCKETS:
        for live in [x for x in LIVE_TARGETS if x <= bucket]:
            q_in = q_clean[:bucket].clone()
            step_in = kv_step_clean[:bucket].clone()
            pos_in = pos_clean[:bucket].clone()
            rslots_in = rslots_clean[:bucket].clone()
            sf_in = sf_clean[:bucket].clone()
            if live < bucket:
                q_in[live:].fill_(float("nan"))
                step_in.view(torch.uint8)[live:].fill_(0xFF)
                pos_in[live:].fill_(999_999_999)
                # Point padded tail ring_slots at sentinel ring 7 (valid memory, MUST NOT be overwritten!)
                rslots_in[live:] = 7 * g.ring_rows + torch.arange(bucket - live, dtype=torch.int64, device=dev)
                sf_in[live:].fill_(999_999_999)

            ring_lv = ring_init.clone()
            out_lv = torch.full((bucket, g.heads, g.v_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)
            attn_lv.launch(q_in, step_in, ring_lv, pos_in, rslots_in, sf_in, sinks, out_lv, sc, d_live, scalars=(bucket,))
            torch.cuda.synchronize()

            ring_rf = ring_init.clone()
            if live > 0:
                out_rf = torch.empty((live, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
                attn_ex.launch(q_clean[:live], kv_step_clean[:live], ring_rf, pos_clean[:live], rslots_clean[:live],
                               sf_clean[:live], sinks, out_rf, sc, scalars=(live,))
                torch.cuda.synchronize()
                _assert_finite_nonzero(out_lv[:live], f"swa_attn {kv} b={bucket} l={live}")
                _assert_bits_equal(out_lv[:live], out_rf, f"swa_attn out {kv} b={bucket} l={live}")
            # Entire ring buffer (including ring 7 sentinel and skipped row 2) must match exact oracle byte-for-byte!
            assert torch.equal(ring_lv.view(torch.uint8), ring_rf.view(torch.uint8)), (
                f"swa_attn ring {kv} b={bucket} l={live}"
            )
            assert (ring_lv.view(torch.uint8)[7 * g.ring_rows :] == 0xA5).all()
            if live < bucket:
                assert torch.isnan(out_lv[live:].float()).all()

    # Clamping & NULL fallback
    bucket = 16
    ring_rf = ring_init.clone()
    out_rf = torch.empty((bucket, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
    attn_ex.launch(q_clean[:bucket], kv_step_clean[:bucket], ring_rf, pos_clean[:bucket], rslots_clean[:bucket],
                   sf_clean[:bucket], sinks, out_rf, sc, scalars=(bucket,))
    ring_nl = ring_init.clone()
    out_nl = torch.full_like(out_rf, float("nan"))
    _launch_with_null_live(attn_lv, q_clean[:bucket], kv_step_clean[:bucket], ring_nl, pos_clean[:bucket],
                           rslots_clean[:bucket], sf_clean[:bucket], sinks, out_nl, sc, None, scalars=(bucket,))
    ring_neg = ring_init.clone()
    out_neg = torch.full_like(out_rf, float("nan"))
    attn_lv.launch(q_clean[:bucket], kv_step_clean[:bucket], ring_neg, pos_clean[:bucket], rslots_clean[:bucket],
                   sf_clean[:bucket], sinks, out_neg, sc, torch.tensor([-4], dtype=torch.int32, device=dev),
                   scalars=(bucket,))
    torch.cuda.synchronize()
    _assert_bits_equal(out_nl, out_rf, f"swa_attn {kv} NULL")
    assert torch.equal(ring_nl.view(torch.uint8), ring_rf.view(torch.uint8))
    assert torch.isnan(out_neg.float()).all()
    assert torch.equal(ring_neg.view(torch.uint8), ring_init.view(torch.uint8))


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_mimo_live_rows_gpu_big_pid_64bit_addressing():
    """Verify 64-bit Int64 pool-scaled offsets past 2^31 bytes on MiMo KV/SWA pack, GQA full/SWA attention, and ring commit."""
    import torch
    from b12x.integration.cuteafd._common import MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_attention import (
        compile_mimo_attention_aot, compile_mimo_qkv_post_aot, record_bytes,
    )

    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 3 * 1024**3:
        pytest.skip(f"Need >=3 GiB free GPU memory for >2 GiB big-pid test, have {free_bytes}")

    dev = torch.device("cuda")
    g = MIMO_V26_PRO
    gen = torch.Generator(device="cpu").manual_seed(34860)
    bucket, live = 16, 5
    d_live = torch.tensor([live], dtype=torch.int32, device=dev)

    # 1. Full KV pack + full GQA decode attention past 2^31 bytes (bf16 and i8)
    for kv in ("bf16", "i8"):
        rec_b = record_bytes(g, "full", kv)
        page_bytes = g.page_rows * rec_b
        high_page = (2**31) // page_bytes + 4
        pool_pages = high_page + 4
        pool = torch.empty((pool_pages * g.page_rows, rec_b), dtype=torch.uint8, device=dev)
        pool[high_page * g.page_rows : (high_page + 4) * g.page_rows].fill_(0xA5)
        pool_view = pool.view(torch.bfloat16).view(pool_pages * g.page_rows, g.record_elems("full")) if kv == "bf16" else pool

        post_ex = compile_mimo_qkv_post_aot(g, kind="full", max_rows=64, kv=kv, live_rows=False)
        post_lv = compile_mimo_qkv_post_aot(g, kind="full", max_rows=64, kv=kv, live_rows=True)
        attn_ex = compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=kv, live_rows=False)
        attn_lv = compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=kv, live_rows=True)

        cs = _cos_sin_table(256, "full", dev)
        qw = g.qkv_width("full")
        qkv = (torch.randn((bucket, qw), generator=gen) * 0.5).bfloat16().to(dev)
        pos = torch.arange(bucket, dtype=torch.int64, device=dev)
        slots = torch.tensor([high_page * g.page_rows + r for r in range(bucket)], dtype=torch.int64, device=dev)
        qkv[live:].fill_(float("nan"))
        pos[live:].fill_(999_999_999)
        slots[live:] = (high_page + 2) * g.page_rows + torch.arange(bucket - live, dtype=torch.int64, device=dev)

        q_lv = torch.full((bucket, g.heads, g.qk_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
        post_lv.launch(qkv, pos, cs, slots, q_lv, pool_view, d_live, scalars=(bucket,))

        pt_lv = torch.full((bucket, 2), 999_999_999, dtype=torch.int32, device=dev)
        pt_lv[:live, 0] = high_page
        pt_lv[:live, 1] = high_page + 1
        out_lv = torch.full((bucket, g.heads, g.v_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
        sc = torch.empty((attn_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
        attn_lv.launch(q_lv, pool_view, pos, pt_lv, out_lv, sc, d_live, scalars=(bucket, 2, 16))
        torch.cuda.synchronize()

        # Small page-0 oracle
        small = _kv_cache_tensor(2 * g.page_rows, g, "full", kv, dev, fill_byte=0xA5)
        small_slots = torch.arange(live, dtype=torch.int64, device=dev)
        q_rf = torch.empty((live, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
        post_ex.launch(qkv[:live], pos[:live], cs, small_slots, q_rf, small, scalars=(live,))
        pt_rf = torch.zeros((live, 2), dtype=torch.int32, device=dev)
        pt_rf[:, 1] = 1
        out_rf = torch.empty((live, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
        attn_ex.launch(q_rf, small, pos[:live], pt_rf, out_rf, sc, scalars=(live, 2, 16))
        torch.cuda.synchronize()

        _assert_bits_equal(q_lv[:live], q_rf, f"big-pid full {kv} q")
        assert torch.equal(
            pool[high_page * g.page_rows : (high_page + 1) * g.page_rows],
            small.view(torch.uint8)[: g.page_rows],
        ), f"big-pid full {kv} cache bytes"
        assert (pool[(high_page + 2) * g.page_rows : (high_page + 3) * g.page_rows] == 0xA5).all()
        _assert_finite_nonzero(out_lv[:live], f"big-pid full {kv} attn")
        _assert_bits_equal(out_lv[:live], out_rf, f"big-pid full {kv} attn")
        assert torch.isnan(out_lv[live:].float()).all()
        del pool, pool_view
        torch.cuda.empty_cache()

    # 2. SWA ring pack + SWA decode attention + MimoRingCommit past 2^31 bytes (i8)
    kv = "i8"
    rec_b = record_bytes(g, "swa", kv)
    ring_bytes = g.ring_rows * rec_b
    high_ring = (2**31) // ring_bytes + 4
    total_rings = high_ring + 4
    ring_pool = torch.empty((total_rings * g.ring_rows, rec_b), dtype=torch.uint8, device=dev)
    ring_pool[high_ring * g.ring_rows : (high_ring + 4) * g.ring_rows].fill_(0xA5)

    post_ex = compile_mimo_qkv_post_aot(g, kind="swa", max_rows=256, kv=kv, live_rows=False)
    swa_ex = compile_mimo_attention_aot(g, kind="swa", route="decode", max_rows=64, kv=kv, live_rows=False)
    swa_lv = compile_mimo_attention_aot(g, kind="swa", route="decode", max_rows=64, kv=kv, live_rows=True)
    cs = _cos_sin_table(256, "swa", dev)
    qw = g.qkv_width("swa")

    # Seed 10 history tokens at high_ring (positions 0..9) and matching ring 0 in small oracle.
    hist = 10
    qkv_h = (torch.randn((hist, qw), generator=gen) * 0.5).bfloat16().to(dev)
    pos_h = torch.arange(hist, dtype=torch.int64, device=dev)
    q_tmp = torch.empty((hist, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
    post_ex.launch(qkv_h, pos_h, cs, high_ring * g.ring_rows + pos_h, q_tmp, ring_pool, scalars=(hist,))
    small_ring = _kv_cache_tensor(2 * g.ring_rows, g, "swa", kv, dev, fill_byte=0xA5)
    post_ex.launch(qkv_h, pos_h, cs, pos_h, q_tmp, small_ring, scalars=(hist,))

    # Step rows: live=5 rows continuing positions 10..14 on high_ring, plus poisoned tail pointing at high_ring+2!
    qkv_s = (torch.randn((bucket, qw), generator=gen) * 0.5).bfloat16().to(dev)
    pos_s = torch.arange(hist, hist + bucket, dtype=torch.int64, device=dev)
    q_s = torch.empty((bucket, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
    kv_step = _kv_cache_tensor(bucket, g, "swa", kv, dev, fill_byte=0xA5)
    post_ex.launch(qkv_s, pos_s, cs, torch.arange(bucket, dtype=torch.int64, device=dev), q_s, kv_step, scalars=(bucket,))

    rslots_lv = high_ring * g.ring_rows + (pos_s % g.ring_rows)
    sf_lv = torch.zeros((bucket,), dtype=torch.int32, device=dev)
    q_s[live:].fill_(float("nan"))
    pos_s_in = pos_s.clone()
    pos_s_in[live:].fill_(999_999_999)
    rslots_lv[live:] = (high_ring + 2) * g.ring_rows + torch.arange(bucket - live, dtype=torch.int64, device=dev)
    sf_lv[live:].fill_(999_999_999)
    sinks = (torch.randn((g.heads,), generator=gen) * 0.5).bfloat16().to(dev)
    sc = torch.empty((swa_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)

    out_lv = torch.full((bucket, g.heads, g.v_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
    swa_lv.launch(q_s, kv_step, ring_pool, pos_s_in, rslots_lv, sf_lv, sinks, out_lv, sc, d_live, scalars=(bucket,))
    out_rf = torch.empty((live, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
    swa_ex.launch(q_s[:live], kv_step[:live], small_ring, pos_s[:live], pos_s[:live] % g.ring_rows,
                  torch.zeros((live,), dtype=torch.int32, device=dev), sinks, out_rf, sc, scalars=(live,))
    torch.cuda.synchronize()

    _assert_finite_nonzero(out_lv[:live], "big-pid swa i8 attn")
    _assert_bits_equal(out_lv[:live], out_rf, "big-pid swa i8 attn")
    assert torch.equal(
        ring_pool[high_ring * g.ring_rows : (high_ring + 1) * g.ring_rows],
        small_ring[: g.ring_rows],
    ), "big-pid swa i8 ring commit bytes"
    assert (ring_pool[(high_ring + 2) * g.ring_rows : (high_ring + 3) * g.ring_rows] == 0xA5).all()
    assert torch.isnan(out_lv[live:].float()).all()
    del ring_pool
    torch.cuda.empty_cache()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_mimo_live_rows_gpu_frozen_cuda_graph_replay():
    """Capture ONE CUDA graph at bucket=64 for MiMo V2.6 Pro decode kernels and replay across live counts with 0 allocs."""
    import torch
    from dataclasses import replace
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd._common import MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_attention import (
        compile_mimo_attention_aot, compile_mimo_head_fp8_aot, compile_mimo_o_aot,
        compile_mimo_qkv_post_aot, compile_mimo_qkv_projection_aot,
    )
    from b12x.integration.cuteafd.mimo_ffn import (
        compile_mimo_expert_input_quant_aot, compile_mimo_ffn_aot, compile_mimo_norm_aot,
        compile_mimo_router_scores_aot, router_scratch_bytes,
    )

    dev = torch.device("cuda")
    g = MIMO_V26_PRO
    g_head = replace(g, vocab_size=4096)
    bucket = 64
    gen = torch.Generator(device="cpu").manual_seed(34870)
    cs_full = _cos_sin_table(512, "full", dev)
    cs_swa = _cos_sin_table(512, "swa", dev)
    d_live = torch.tensor([16], dtype=torch.int32, device=dev)

    # Precompile all exact & live programs before graph capture.
    norm_ex = compile_mimo_norm_aot(g, live_rows=False)
    norm_lv = compile_mimo_norm_aot(g, live_rows=True)
    fqkv_ex = compile_mimo_qkv_projection_aot(g, kind="full", max_rows=64, fp8_only="decode", live_rows=False)
    fqkv_lv = compile_mimo_qkv_projection_aot(g, kind="full", max_rows=64, fp8_only="decode", live_rows=True)
    fpost_ex = compile_mimo_qkv_post_aot(g, kind="full", max_rows=64, kv="i8", live_rows=False)
    fpost_lv = compile_mimo_qkv_post_aot(g, kind="full", max_rows=64, kv="i8", live_rows=True)
    fattn_ex = compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv="i8", live_rows=False)
    fattn_lv = compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv="i8", live_rows=True)
    sqkv_ex = compile_mimo_qkv_projection_aot(g, kind="swa", max_rows=64, fp8_only="decode", live_rows=False)
    sqkv_lv = compile_mimo_qkv_projection_aot(g, kind="swa", max_rows=64, fp8_only="decode", live_rows=True)
    spost_ex = compile_mimo_qkv_post_aot(g, kind="swa", max_rows=64, kv="bf16", live_rows=False)
    spost_lv = compile_mimo_qkv_post_aot(g, kind="swa", max_rows=64, kv="bf16", live_rows=True)
    sattn_ex = compile_mimo_attention_aot(g, kind="swa", route="decode", max_rows=64, kv="bf16", live_rows=False)
    sattn_lv = compile_mimo_attention_aot(g, kind="swa", route="decode", max_rows=64, kv="bf16", live_rows=True)
    o_ex = compile_mimo_o_aot(g, max_rows=64, fp8_only="decode", live_rows=False)
    o_lv = compile_mimo_o_aot(g, max_rows=64, fp8_only="decode", live_rows=True)
    ffn_ex = compile_mimo_ffn_aot(g, max_rows=64, inter=2048, fp8_only="decode", live_rows=False)
    ffn_lv = compile_mimo_ffn_aot(g, max_rows=64, inter=2048, fp8_only="decode", live_rows=True)
    rtr_ex = compile_mimo_router_scores_aot(g, live_rows=False)
    rtr_lv = compile_mimo_router_scores_aot(g, live_rows=True)
    qnt_ex = compile_mimo_expert_input_quant_aot(g, live_rows=False)
    qnt_lv = compile_mimo_expert_input_quant_aot(g, live_rows=True)
    head_ex = compile_mimo_head_fp8_aot(g_head, live_rows=False)
    head_lv = compile_mimo_head_fp8_aot(g_head, live_rows=True)

    # Weights & fixed graph buffers.
    x_clean = (torch.randn((bucket, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    d0 = (torch.randn((bucket, g.hidden), generator=gen) * 0.25).bfloat16().to(dev)
    w_norm = (0.5 + torch.rand((g.hidden,), generator=gen)).bfloat16().to(dev)
    _, w_fqkv_f, w_fqkv_s = _make_row_fp8_weight(g.qkv_width("full"), g.hidden, gen=gen, device=dev)
    _, w_sqkv_f, w_sqkv_s = _make_row_fp8_weight(g.qkv_width("swa"), g.hidden, gen=gen, device=dev)
    _, w_o_f, w_o_s = _make_row_fp8_weight(g.hidden, g.heads * g.v_head_dim, gen=gen, device=dev)
    _, w_gu_f, w_gu_s = _make_row_fp8_weight(4096, g.hidden, gen=gen, device=dev)
    _, w_dn_f, w_dn_s = _make_row_fp8_weight(g.hidden, 2048, gen=gen, device=dev)
    w_rtr = (torch.randn((g.routed_experts, g.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    _, w_hd_f, w_hd_s = _make_row_fp8_weight(g_head.vocab_size, g_head.hidden, gen=gen, device=dev)
    sinks = (torch.randn((g.heads,), generator=gen) * 0.5).bfloat16().to(dev)

    # Seed page 0 (full) and ring 0 (swa) with 64 history tokens; pages 1/2 and rings 1/2 hold live/sentinel data.
    kv_full_init = _kv_cache_tensor(4 * g.page_rows, g, "full", "i8", dev, fill_byte=0xA5)
    ring_swa_init = _kv_cache_tensor(4 * g.ring_rows, g, "swa", "bf16", dev, fill_byte=0xA5)
    qkv_h = (torch.randn((64, g.qkv_width("full")), generator=gen) * 0.5).bfloat16().to(dev)
    pos_h = torch.arange(64, dtype=torch.int64, device=dev)
    q_tmp = torch.empty((64, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
    fpost_ex.launch(qkv_h, pos_h, cs_full, pos_h, q_tmp, kv_full_init, scalars=(64,))
    spost_ex.launch(qkv_h, pos_h, cs_swa, pos_h, q_tmp, ring_swa_init, scalars=(64,))
    torch.cuda.synchronize()

    pos_clean = torch.arange(64, 64 + bucket, dtype=torch.int64, device=dev)
    fslots_clean = g.page_rows + torch.arange(bucket, dtype=torch.int64, device=dev)
    sslots_clean = torch.arange(bucket, dtype=torch.int64, device=dev)
    rslots_clean = pos_clean % g.ring_rows
    sf_clean = torch.zeros((bucket,), dtype=torch.int32, device=dev)
    pt_clean = torch.tensor([[0, 1]] * bucket, dtype=torch.int32, device=dev)

    res_buf = x_clean.clone()
    norm_out = torch.empty_like(x_clean)
    pos_buf = pos_clean.clone()
    fslots_buf = fslots_clean.clone()
    sslots_buf = sslots_clean.clone()
    rslots_buf = rslots_clean.clone()
    sf_buf = sf_clean.clone()
    pt_buf = pt_clean.clone()
    fqkv_sc = torch.empty((fqkv_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sqkv_sc = torch.empty((sqkv_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    fq_out = torch.empty((bucket, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
    sq_out = torch.empty((bucket, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
    kv_full = kv_full_init.clone()
    kv_step = _kv_cache_tensor(bucket, g, "swa", "bf16", dev, fill_byte=0xA5)
    ring_swa = ring_swa_init.clone()
    fattn_out = torch.empty((bucket, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
    sattn_out = torch.empty((bucket, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
    fattn_sc = torch.empty((fattn_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sattn_sc = torch.empty((sattn_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    o_out = torch.empty_like(x_clean)
    o_sc = torch.empty((max(256, o_lv.scratch_bytes(bucket)["scratch"]),), dtype=torch.uint8, device=dev)
    ffn_out = torch.empty_like(x_clean)
    ffn_sc = torch.empty((ffn_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    rtr_out = torch.empty((bucket, g.routed_experts), dtype=torch.float32, device=dev)
    rtr_sc = torch.empty((router_scratch_bytes(g, bucket),), dtype=torch.uint8, device=dev)
    row_bytes = g.hidden + g.hidden // 32
    wire_out = torch.empty((bucket, row_bytes), dtype=torch.uint8, device=dev)
    dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)
    head_out = torch.empty((16, g_head.vocab_size), dtype=torch.float32, device=dev)

    def launch_graph_body():
        norm_lv.launch(res_buf, d0, d0, w_norm, norm_out, d_live, scalars=(bucket, 1))
        fqkv_lv.launch(norm_out, w_fqkv_f, w_fqkv_s, fqkv_sc, d_live, scalars=(bucket, 64))
        fpost_lv.launch(fqkv_sc, pos_buf, cs_full, fslots_buf, fq_out, kv_full, d_live, scalars=(bucket,))
        fattn_lv.launch(fq_out, kv_full, pos_buf, pt_buf, fattn_out, fattn_sc, d_live, scalars=(bucket, 2, 16))
        sqkv_lv.launch(norm_out, w_sqkv_f, w_sqkv_s, sqkv_sc, d_live, scalars=(bucket, 64))
        spost_lv.launch(sqkv_sc, pos_buf, cs_swa, sslots_buf, sq_out, kv_step, d_live, scalars=(bucket,))
        sattn_lv.launch(sq_out, kv_step, ring_swa, pos_buf, rslots_buf, sf_buf, sinks, sattn_out, sattn_sc, d_live, scalars=(bucket,))
        o_lv.launch(fattn_out, w_o_f, w_o_s, o_out, o_sc, d_live, scalars=(bucket, 64))
        ffn_lv.launch(norm_out, w_gu_f, w_gu_s, w_dn_f, w_dn_s, ffn_out, ffn_sc, d_live, scalars=(bucket, 64))
        rtr_lv.launch(norm_out, w_rtr, rtr_out, rtr_sc, d_live, scalars=(bucket,))
        qnt_lv.launch(norm_out, wire_out, wire_out[:, g.hidden :], dummy_mma, d_live, scalars=(bucket, bucket))
        head_lv.launch(norm_out[:16], w_hd_f, w_hd_s, head_out, d_live, scalars=(16,))

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        launch_graph_body()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard():
        with torch.cuda.graph(graph, stream=cap_stream):
            launch_graph_body()
        torch.cuda.synchronize()

        for live in (0, 1, 3, 4, 7, 16, 31, 64, 4):
            res_buf.copy_(x_clean)
            pos_buf.copy_(pos_clean)
            fslots_buf.copy_(fslots_clean)
            sslots_buf.copy_(sslots_clean)
            rslots_buf.copy_(rslots_clean)
            sf_buf.copy_(sf_clean)
            pt_buf.copy_(pt_clean)
            if live < bucket:
                res_buf[live:].fill_(float("nan"))
                pos_buf[live:].fill_(999_999_999)
                fslots_buf[live:] = 3 * g.page_rows + torch.arange(bucket - live, dtype=torch.int64, device=dev)
                sslots_buf[live:] = torch.arange(live, bucket, dtype=torch.int64, device=dev)
                rslots_buf[live:] = 3 * g.ring_rows + torch.arange(bucket - live, dtype=torch.int64, device=dev)
                sf_buf[live:].fill_(999_999_999)
                pt_buf[live:].fill_(999_999_999)
            norm_out.fill_(float("nan"))
            fq_out.fill_(float("nan"))
            sq_out.fill_(float("nan"))
            fattn_out.fill_(float("nan"))
            sattn_out.fill_(float("nan"))
            o_out.fill_(float("nan"))
            ffn_out.fill_(float("nan"))
            rtr_out.fill_(float("nan"))
            wire_out.fill_(0xA5)
            head_out.fill_(float("nan"))
            kv_full.copy_(kv_full_init)
            kv_step.view(torch.uint8).fill_(0xA5)
            ring_swa.copy_(ring_swa_init)
            d_live.fill_(live)

            alloc_before = _gpu_alloc_count()
            graph.replay()
            torch.cuda.synchronize()
            assert _gpu_alloc_count() == alloc_before, f"replay allocated GPU memory at live={live}"

            kv_full_rf = kv_full_init.clone()
            ring_swa_rf = ring_swa_init.clone()
            if live > 0:
                res_rf = x_clean[:live].clone()
                norm_rf = torch.empty_like(res_rf)
                fq_rf = torch.empty((live, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
                sq_rf = torch.empty((live, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
                kv_step_rf = _kv_cache_tensor(live, g, "swa", "bf16", dev, fill_byte=0xA5)
                fattn_rf = torch.empty((live, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
                sattn_rf = torch.empty((live, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
                o_rf = torch.empty_like(res_rf)
                ffn_rf = torch.empty_like(res_rf)
                rtr_rf = torch.empty((live, g.routed_experts), dtype=torch.float32, device=dev)
                wire_rf = torch.full((live, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
                hlive = min(live, 16)
                head_rf = torch.empty((hlive, g_head.vocab_size), dtype=torch.float32, device=dev)

                norm_ex.launch(res_rf, d0[:live], d0[:live], w_norm, norm_rf, scalars=(live, 1))
                fqkv_ex.launch(norm_rf, w_fqkv_f, w_fqkv_s, fqkv_sc, scalars=(live, 64))
                fpost_ex.launch(fqkv_sc, pos_clean[:live], cs_full, fslots_clean[:live], fq_rf, kv_full_rf, scalars=(live,))
                fattn_ex.launch(fq_rf, kv_full_rf, pos_clean[:live], pt_clean[:live], fattn_rf, fattn_sc, scalars=(live, 2, 16))
                sqkv_ex.launch(norm_rf, w_sqkv_f, w_sqkv_s, sqkv_sc, scalars=(live, 64))
                spost_ex.launch(sqkv_sc, pos_clean[:live], cs_swa, sslots_clean[:live], sq_rf, kv_step_rf, scalars=(live,))
                sattn_ex.launch(sq_rf, kv_step_rf, ring_swa_rf, pos_clean[:live], rslots_clean[:live], sf_clean[:live],
                                sinks, sattn_rf, sattn_sc, scalars=(live,))
                o_ex.launch(fattn_rf, w_o_f, w_o_s, o_rf, o_sc, scalars=(live, 64))
                ffn_ex.launch(norm_rf, w_gu_f, w_gu_s, w_dn_f, w_dn_s, ffn_rf, ffn_sc, scalars=(live, 64))
                rtr_ex.launch(norm_rf, w_rtr, rtr_rf, rtr_sc, scalars=(live,))
                qnt_ex.launch(norm_rf, wire_rf, wire_rf[:, g.hidden :], dummy_mma, scalars=(live, live))
                head_ex.launch(norm_rf[:hlive], w_hd_f, w_hd_s, head_rf, scalars=(hlive,))
                torch.cuda.synchronize()

                _assert_bits_equal(norm_out[:live], norm_rf, f"graph norm live={live}")
                _assert_bits_equal(fq_out[:live], fq_rf, f"graph fq live={live}")
                _assert_bits_equal(fattn_out[:live], fattn_rf, f"graph fattn live={live}")
                _assert_bits_equal(sq_out[:live], sq_rf, f"graph sq live={live}")
                _assert_bits_equal(sattn_out[:live], sattn_rf, f"graph sattn live={live}")
                _assert_bits_equal(o_out[:live], o_rf, f"graph o live={live}")
                _assert_bits_equal(ffn_out[:live], ffn_rf, f"graph ffn live={live}")
                _assert_bits_equal(rtr_out[:live], rtr_rf, f"graph router live={live}")
                assert torch.equal(wire_out[:live], wire_rf), f"graph wire live={live}"
                _assert_bits_equal(head_out[:hlive], head_rf, f"graph head live={live}")
            assert torch.equal(kv_full.view(torch.uint8), kv_full_rf.view(torch.uint8)), f"graph kv_full live={live}"
            assert torch.equal(ring_swa.view(torch.uint8), ring_swa_rf.view(torch.uint8)), f"graph ring_swa live={live}"
            if live < bucket:
                assert torch.isnan(norm_out[live:].float()).all()
                assert torch.isnan(fq_out[live:].float()).all()
                assert torch.isnan(fattn_out[live:].float()).all()
                assert torch.isnan(sq_out[live:].float()).all()
                assert torch.isnan(sattn_out[live:].float()).all()
                assert torch.isnan(o_out[live:].float()).all()
                assert torch.isnan(ffn_out[live:].float()).all()
                assert torch.isnan(rtr_out[live:]).all()
                assert (wire_out[live:] == 0xA5).all()
                assert (kv_full.view(torch.uint8)[3 * g.page_rows :] == 0xA5).all()
                assert (ring_swa.view(torch.uint8)[3 * g.ring_rows :] == 0xA5).all()
            if live < 16:
                assert torch.isnan(head_out[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_mimo_live_rows_gpu_sanitizer_sweep():
    """Focused sweep launching every new MiMo *_live kernel for memcheck/synccheck."""
    import torch
    from dataclasses import replace
    from b12x.integration.cuteafd._common import MIMO_V2_FLASH, MIMO_V26_PRO
    from b12x.integration.cuteafd.mimo_attention import (
        compile_mimo_attention_aot, compile_mimo_head_fp8_aot, compile_mimo_o_aot,
        compile_mimo_producer_aot, compile_mimo_qkv_post_aot, compile_mimo_qkv_projection_aot,
    )
    from b12x.integration.cuteafd.mimo_ffn import (
        compile_mimo_expert_input_quant_aot, compile_mimo_ffn_aot, compile_mimo_norm_aot,
        compile_mimo_router_scores_aot, router_scratch_bytes, split_router_weight,
    )

    dev = torch.device("cuda")
    g = MIMO_V26_PRO
    gf = MIMO_V2_FLASH
    g_head = replace(g, vocab_size=4096)
    bucket = 64
    gen = torch.Generator(device="cpu").manual_seed(34899)
    cs_full = _cos_sin_table(256, "full", dev)
    cs_swa = _cos_sin_table(256, "swa", dev)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    x_clean = (torch.randn((bucket, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    xf_clean = (torch.randn((bucket, gf.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    pos_clean = torch.arange(bucket, dtype=torch.int64, device=dev)
    slots_clean = torch.arange(bucket, dtype=torch.int64, device=dev)
    slots_clean[0] = -1
    rslots_clean = torch.arange(bucket, dtype=torch.int64, device=dev)
    rslots_clean[0] = -1
    sf_clean = torch.zeros((bucket,), dtype=torch.int32, device=dev)
    pt_clean = torch.zeros((bucket, 2), dtype=torch.int32, device=dev)
    pt_clean[:, 1] = 1

    # Compile all distinct MiMo live kernel families.
    p_norm = compile_mimo_norm_aot(g, live_rows=True)
    p_norm_hs = compile_mimo_norm_aot(g, head_split=True, live_rows=True)
    p_rtr_pro = compile_mimo_router_scores_aot(g, live_rows=True)
    p_rtr_fl = compile_mimo_router_scores_aot(gf, live_rows=True)
    p_qnt = compile_mimo_expert_input_quant_aot(g, live_rows=True)
    p_head = compile_mimo_head_fp8_aot(g_head, live_rows=True)
    p_fqkv = compile_mimo_qkv_projection_aot(g, kind="full", max_rows=64, fp8_only="decode", live_rows=True)
    p_sqkv = compile_mimo_qkv_projection_aot(g, kind="swa", max_rows=64, fp8_only="decode", live_rows=True)
    p_fprod = compile_mimo_producer_aot(g, kind="full", max_rows=64, fp8_only="decode", kv="bf16", live_rows=True)
    p_o_w8 = compile_mimo_o_aot(g, max_rows=64, fp8_only="decode", live_rows=True)
    p_o_fp8 = compile_mimo_o_aot(g, max_rows=64, fp8=True, live_rows=True)
    p_o_bf = compile_mimo_o_aot(g, max_rows=64, fp8=False, live_rows=True)
    p_ffn_w8 = compile_mimo_ffn_aot(g, max_rows=64, inter=2048, fp8_only="decode", live_rows=True)
    p_ffn_bf = compile_mimo_ffn_aot(g, max_rows=64, inter=2048, fp8=False, live_rows=True)

    full_kvs = ("bf16", "int8", "fp8", "i8", "i8:i4", "i4")
    swa_kvs = ("bf16", "int8", "fp8", "i8")
    p_fpost = {kv: compile_mimo_qkv_post_aot(g, kind="full", max_rows=64, kv=kv, live_rows=True) for kv in full_kvs}
    p_fattn = {kv: compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=kv, live_rows=True) for kv in full_kvs}
    p_spost = {kv: compile_mimo_qkv_post_aot(g, kind="swa", max_rows=64, kv=kv, live_rows=True) for kv in swa_kvs}
    p_sattn = {kv: compile_mimo_attention_aot(g, kind="swa", route="decode", max_rows=64, kv=kv, live_rows=True) for kv in swa_kvs}

    w_h = (0.5 + torch.rand((g.hidden,), generator=gen)).bfloat16().to(dev)
    w_rtr_p = (torch.randn((g.routed_experts, g.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    w_rtr_f = split_router_weight(torch.randn((gf.routed_experts, gf.hidden), generator=gen) * 0.2).to(dev)
    _, w_hd_f, w_hd_s = _make_row_fp8_weight(g_head.vocab_size, g_head.hidden, gen=gen, device=dev)
    _, w_fq_f, w_fq_s = _make_row_fp8_weight(g.qkv_width("full"), g.hidden, gen=gen, device=dev)
    _, w_sq_f, w_sq_s = _make_row_fp8_weight(g.qkv_width("swa"), g.hidden, gen=gen, device=dev)
    wo_b, wo_f, wo_s = _make_row_fp8_weight(g.hidden, g.heads * g.v_head_dim, gen=gen, device=dev)
    wgu_b, wgu_f, wgu_s = _make_row_fp8_weight(4096, g.hidden, gen=gen, device=dev)
    wdn_b, wdn_f, wdn_s = _make_row_fp8_weight(g.hidden, 2048, gen=gen, device=dev)
    sinks = (torch.randn((g.heads,), generator=gen) * 0.5).bfloat16().to(dev)

    big_sc = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, device=dev)
    dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)
    row_bytes = g.hidden + g.hidden // 32
    qkv_clean = (torch.randn((bucket, g.qkv_width("full")), generator=gen) * 0.5).bfloat16().to(dev)
    q_clean = (torch.randn((bucket, g.heads, g.qk_head_dim), generator=gen) * 0.5).bfloat16().to(dev)
    attn_in = (torch.randn((bucket, g.heads * g.v_head_dim), generator=gen) * 0.5).bfloat16().to(dev)

    # Pre-initialize one KV pool and SWA ring per format.
    full_pools = {kv: _kv_cache_tensor(2 * g.page_rows, g, "full", kv, dev, fill_byte=0) for kv in full_kvs}
    swa_steps = {kv: _kv_cache_tensor(bucket, g, "swa", kv, dev, fill_byte=0) for kv in swa_kvs}
    swa_rings = {kv: _kv_cache_tensor(2 * g.ring_rows, g, "swa", kv, dev, fill_byte=0) for kv in swa_kvs}

    for live in (0, 1, 7, 64):
        d_live.fill_(live)
        x_in = x_clean.clone()
        xf_in = xf_clean.clone()
        pos_in = pos_clean.clone()
        slots_in = slots_clean.clone()
        rslots_in = rslots_clean.clone()
        sf_in = sf_clean.clone()
        pt_in = pt_clean.clone()
        qkv_in = qkv_clean.clone()
        q_in = q_clean.clone()
        a_in = attn_in.clone()
        if live < bucket:
            x_in[live:].fill_(float("nan"))
            xf_in[live:].fill_(float("nan"))
            pos_in[live:].fill_(999_999_999)
            slots_in[live:].fill_(999_999_999)
            rslots_in[live:].fill_(999_999_999)
            sf_in[live:].fill_(999_999_999)
            pt_in[live:].fill_(999_999_999)
            qkv_in[live:].fill_(float("nan"))
            q_in[live:].fill_(float("nan"))
            a_in[live:].fill_(float("nan"))

        out_h = torch.empty_like(x_in)
        p_norm.launch(x_in.clone(), x_in, x_in, w_h, out_h, d_live, scalars=(bucket, 2))
        p_norm_hs.launch(x_in.clone(), x_in, x_in, w_h, out_h, d_live, scalars=(bucket, 2))
        p_rtr_pro.launch(x_in, w_rtr_p, torch.empty((bucket, g.routed_experts), dtype=torch.float32, device=dev),
                         big_sc[: router_scratch_bytes(g, bucket)], d_live, scalars=(bucket,))
        p_rtr_fl.launch(xf_in, w_rtr_f, torch.empty((bucket, gf.routed_experts), dtype=torch.float32, device=dev),
                        big_sc[: router_scratch_bytes(gf, bucket)], d_live, scalars=(bucket,))
        wire = torch.empty((bucket, row_bytes), dtype=torch.uint8, device=dev)
        p_qnt.launch(x_in, wire, wire[:, g.hidden :], dummy_mma, d_live, scalars=(bucket, bucket))
        p_head.launch(x_in[:16], w_hd_f, w_hd_s, torch.empty((16, g_head.vocab_size), dtype=torch.float32, device=dev),
                      d_live, scalars=(16,))
        p_fqkv.launch(x_in, w_fq_f, w_fq_s, big_sc, d_live, scalars=(bucket, 64))
        p_sqkv.launch(x_in, w_sq_f, w_sq_s, big_sc, d_live, scalars=(bucket, 64))
        q_out = torch.empty((bucket, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
        p_fprod.launch(x_in, pos_in, slots_in, cs_full, w_fq_f, w_fq_s, full_pools["bf16"], q_out, big_sc, d_live,
                       scalars=(bucket, 64))
        p_o_w8.launch(a_in, wo_f, wo_s, out_h, big_sc, d_live, scalars=(bucket, 64))
        p_o_fp8.launch(a_in, wo_b, wo_f, wo_s, out_h, d_live, scalars=(bucket, 64))
        p_o_bf.launch(a_in, wo_b, out_h, d_live, scalars=(bucket,))
        p_ffn_w8.launch(x_in, wgu_f, wgu_s, wdn_f, wdn_s, out_h, big_sc, d_live, scalars=(bucket, 64))
        p_ffn_bf.launch(x_in, wgu_b, wdn_b, out_h, big_sc, d_live, scalars=(bucket,))

        attn_out = torch.empty((bucket, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=dev)
        for kv in full_kvs:
            p_fpost[kv].launch(qkv_in, pos_in, cs_full, slots_in, q_out, full_pools[kv], d_live, scalars=(bucket,))
            p_fattn[kv].launch(q_in, full_pools[kv], pos_in, pt_in, attn_out, big_sc, d_live, scalars=(bucket, 2, 16))
        for kv in swa_kvs:
            p_spost[kv].launch(qkv_in, pos_in, cs_swa, slots_in, q_out, swa_steps[kv], d_live, scalars=(bucket,))
            p_sattn[kv].launch(q_in, swa_steps[kv], swa_rings[kv], pos_in, rslots_in, sf_in, sinks, attn_out,
                               big_sc, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
