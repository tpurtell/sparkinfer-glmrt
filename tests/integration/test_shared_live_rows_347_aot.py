"""CPU offline AOT + SM12x GPU verification for #347 shared ``*d_live_rows`` kernels.

Covers:
- ``b12x.integration.cuteafd.native_dense``:
  - ``compile_swiglu_split_aot``
  - ``compile_f32_narrow_pack_aot``
  - fail-closed ``compile_trellis_fp8_prefill_aot``
- ``b12x.integration.cuteafd.pointwise``:
  - ``compile_bf16_projection_aot`` (default, ``wide=True``, ``compensated=True``, BF16/FP32)
  - ``compile_bf16_scaled_projection_aot``
  - ``compile_affine_norm_aot`` (``AffineNorm``, ``RuntimeAffineNorm`` wide/D192/rotary,
    ``_Hy4Bf16RmsNorm`` wide/128, ``round_normalized_before_weight``)
  - ``compile_residual_add_aot`` (BF16/FP32)
  - ``compile_gated_residual_bf16_aot``
  - ``compile_head_gate_aot``
  - ``compile_route_weights_aot``
  - ``compile_post_silu_aot``
  - ``compile_post_silu_split_aot``
  - ``compile_pack_fp8_kv_plane_aot``
  - ``compile_pack_int_kv_plane_aot`` (i8/i4)
- ``b12x.integration.cuteafd.context_split``:
  - ``compile_sparse_mla_partial_aot`` (GLM53 FP8/BF16/i8, GLM53_FLASH, ML4 RoPE/NoPE,
    DSV4 FLASH dual-cache FP8/BF16)
  - fail-closed ``compile_paged_staging_gather_aot`` & ``compile_mla_paged_staging_gather_aot``
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]
BASELINE_COMMIT = "06fcffd4d5d1"

BUCKETS = (4, 8, 16, 32, 64)
LIVE_SWEEP = (0, 1, 3, 4, 7, 16, 31, 64)
GRAPH_MUTATION_SEQ = (0, 1, 3, 7, 16, 31, 64, 4)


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


_SHARED_CASE_SETUP_SNIPPET = r"""
import torch
from b12x.integration.cuteafd._common import FLASH, GLM53, GLM53_FLASH
from b12x.integration.cuteafd import context_split as cs
from b12x.integration.cuteafd import mistral_large4 as ml4
from b12x.integration.cuteafd import native_dense as nd
from b12x.integration.cuteafd import pointwise as pw

ml4_rope = ml4.rope_attention(ml4.ML4)
ml4_nope = ml4.nope_attention(ml4.ML4)

def build_cases(include_live_arg: bool):
    def _kw(live):
        return {"live_rows": live} if include_live_arg else {}

    return [
        # native_dense.py
        ("nd_swiglu_i2048", lambda live: nd.compile_swiglu_split_aot(inter=2048, **_kw(live))),
        ("nd_swiglu_i12288", lambda live: nd.compile_swiglu_split_aot(inter=12288, **_kw(live))),
        ("nd_narrow_pack_576_2624", lambda live: nd.compile_f32_narrow_pack_aot(width=576, pitch=2624, **_kw(live))),
        ("nd_narrow_pack_128_160", lambda live: nd.compile_f32_narrow_pack_aot(width=128, pitch=160, **_kw(live))),
        # pointwise.py — bf16_projection (ML4, Kimi wide/comp, Step-5 f32)
        ("pw_bf16_proj_ml4_index_kw", lambda live: pw.compile_bf16_projection_aot(width=6144, outputs=192, **_kw(live))),
        ("pw_bf16_proj_ml4_draft_fc", lambda live: pw.compile_bf16_projection_aot(width=30720, outputs=6144, **_kw(live))),
        ("pw_bf16_proj_kimi_latent_down", lambda live: pw.compile_bf16_projection_aot(width=7168, outputs=3584, wide=True, **_kw(live))),
        ("pw_bf16_proj_kimi_latent_up", lambda live: pw.compile_bf16_projection_aot(width=3584, outputs=7168, wide=True, **_kw(live))),
        ("pw_bf16_proj_kimi_gate_up_i3072", lambda live: pw.compile_bf16_projection_aot(width=7168, outputs=6144, wide=True, **_kw(live))),
        ("pw_bf16_proj_kimi_kda_out_h96", lambda live: pw.compile_bf16_projection_aot(width=12288, outputs=7168, **_kw(live))),
        ("pw_bf16_proj_step5_router_f32", lambda live: pw.compile_bf16_projection_aot(width=4096, outputs=352, output_dtype=torch.float32, **_kw(live))),
        ("pw_bf16_proj_comp_tiled", lambda live: pw.compile_bf16_projection_aot(width=4096, outputs=6144, compensated=True, **_kw(live))),
        ("pw_bf16_proj_comp_tiled_12288", lambda live: pw.compile_bf16_projection_aot(width=12288, outputs=4096, compensated=True, **_kw(live))),
        ("pw_bf16_proj_comp_plain", lambda live: pw.compile_bf16_projection_aot(width=7168, outputs=6144, compensated=True, **_kw(live))),
        # pointwise.py — scaled projection, norms, residuals, gates, routing, activations, KV plane packers
        ("pw_scaled_proj_step5", lambda live: pw.compile_bf16_scaled_projection_aot(width=4096, outputs=16, prescale=0.5, **_kw(live))),
        ("pw_norm_step5_hidden_wide", lambda live: pw.compile_affine_norm_aot(width=4096, zero_centered=True, eps=None, **_kw(live))),
        ("pw_norm_step5_index_k", lambda live: pw.compile_affine_norm_aot(
            width=256, eps=None, subtract_mean=True, bias=True, rotary=32,
            input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **_kw(live))),
        ("pw_norm_step5_swa_q_d192_r192", lambda live: pw.compile_affine_norm_aot(
            width=192, heads=64, rotary=192, zero_centered=True, eps=None, input_dtype=torch.bfloat16, **_kw(live))),
        ("pw_norm_step5_csa_k_d192_r64", lambda live: pw.compile_affine_norm_aot(
            width=192, heads=4, rotary=64, zero_centered=True, eps=None, input_dtype=torch.bfloat16, **_kw(live))),
        ("pw_norm_hy4_rms_3072", lambda live: pw.compile_affine_norm_aot(
            width=3072, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **_kw(live))),
        ("pw_norm_hy4_rms_6144", lambda live: pw.compile_affine_norm_aot(
            width=6144, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **_kw(live))),
        ("pw_norm_hy4_rms_128", lambda live: pw.compile_affine_norm_aot(
            width=128, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **_kw(live))),
        ("pw_norm_generic_const_eps", lambda live: pw.compile_affine_norm_aot(
            width=256, eps=1e-6, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **_kw(live))),
        ("pw_norm_bf16_before_gamma", lambda live: pw.compile_affine_norm_aot(
            width=256, eps=1e-6, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16,
            round_normalized_before_weight=True, **_kw(live))),
        ("pw_residual_add_bf16", lambda live: pw.compile_residual_add_aot(width=4096, **_kw(live))),
        ("pw_residual_add_f32", lambda live: pw.compile_residual_add_aot(width=4096, delta_dtype=torch.float32, **_kw(live))),
        ("pw_gated_residual_bf16", lambda live: pw.compile_gated_residual_bf16_aot(width=3072, **_kw(live))),
        ("pw_head_gate", lambda live: pw.compile_head_gate_aot(heads=64, dim=192, **_kw(live))),
        ("pw_route_weights", lambda live: pw.compile_route_weights_aot(experts=352, topk=8, **_kw(live))),
        ("pw_post_silu", lambda live: pw.compile_post_silu_aot(width=1536, limit=7.0, **_kw(live))),
        ("pw_post_silu_split", lambda live: pw.compile_post_silu_split_aot(width=1536, limit=7.0, **_kw(live))),
        ("pw_pack_fp8_kv_plane", lambda live: pw.compile_pack_fp8_kv_plane_aot(kv_heads=4, head_dim=192, **_kw(live))),
        ("pw_pack_int_kv_plane_i8", lambda live: pw.compile_pack_int_kv_plane_aot(kv_heads=4, head_dim=192, kv_format="i8", **_kw(live))),
        ("pw_pack_int_kv_plane_i4", lambda live: pw.compile_pack_int_kv_plane_aot(kv_heads=4, head_dim=192, kv_format="i4", **_kw(live))),
        # context_split.py — sparse_mla_partial (GLM53, GLM53_FLASH, ML4 RoPE/NoPE, DSV4 FLASH)
        ("cs_partial_glm53_fp8", lambda live: cs.compile_sparse_mla_partial_aot(
            GLM53, max_rows=64, head_begin=0, head_count=32, num_splits=4, precision="fp8", kv_cache="fp8", **_kw(live))),
        ("cs_partial_glm53_bf16", lambda live: cs.compile_sparse_mla_partial_aot(
            GLM53, max_rows=64, head_begin=32, head_count=32, num_splits=4, precision="bf16", kv_cache="fp8", **_kw(live))),
        ("cs_partial_glm53_i8", lambda live: cs.compile_sparse_mla_partial_aot(
            GLM53, max_rows=64, head_begin=0, head_count=32, num_splits=4, kv_cache="i8", **_kw(live))),
        ("cs_partial_glmf_fp8", lambda live: cs.compile_sparse_mla_partial_aot(
            GLM53_FLASH, max_rows=64, head_begin=0, head_count=16, num_splits=4, precision="fp8", kv_cache="fp8", **_kw(live))),
        ("cs_partial_ml4_rope_bf16_med", lambda live: cs.compile_sparse_mla_partial_aot(
            ml4_rope, max_rows=64, head_begin=0, head_count=32, num_splits=11, precision="bf16", kv_cache="fp8", **_kw(live))),
        ("cs_partial_ml4_nope_fp8", lambda live: cs.compile_sparse_mla_partial_aot(
            ml4_nope, max_rows=64, head_begin=0, head_count=32, num_splits=4, precision="fp8", kv_cache="fp8", **_kw(live))),
        ("cs_partial_dsv4_flash_fp8", lambda live: cs.compile_sparse_mla_partial_aot(
            FLASH, max_rows=64, head_begin=0, head_count=32, num_splits=4, precision="fp8", **_kw(live))),
        ("cs_partial_dsv4_flash_bf16", lambda live: cs.compile_sparse_mla_partial_aot(
            FLASH, max_rows=64, head_begin=0, head_count=32, num_splits=4, precision="bf16", **_kw(live))),
    ]
"""

_EXTRACT_CUBINS_SNIPPET = r"""
import struct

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
"""


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_shared_live_rows_347_aot_export_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header audit, STACK=0/LOCAL=0, and fail-closed checks."""
    code = rf"""
import inspect
import re
import subprocess
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
{_SHARED_CASE_SETUP_SNIPPET}
{_EXTRACT_CUBINS_SNIPPET}

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

# 1. Verify internal live_rows_ptr signatures and untouched non-live __call__ signatures.
for cls, method in (
    (nd._SwiGLUSplit, "_launch"),
    (nd._SwiGLUSplit, "kernel"),
    (nd._NarrowPack, "_launch"),
    (nd._NarrowPack, "kernel"),
    (pw.AffineNorm, "_launch"),
    (pw.AffineNorm, "kernel"),
    (pw.RuntimeAffineNorm, "_launch"),
    (pw.RuntimeAffineNorm, "kernel"),
    (pw._Hy4Bf16RmsNormWide, "_launch"),
    (pw._Hy4Bf16RmsNormWide, "kernel"),
    (pw._Hy4Bf16RmsNorm128, "_launch"),
    (pw._Hy4Bf16RmsNorm128, "kernel"),
    (pw._Hy4Bf16RmsNorm, "_launch"),
    (pw.ResidualAdd, "_launch"),
    (pw.ResidualAdd, "kernel"),
    (pw.GatedResidualBf16, "_launch"),
    (pw.GatedResidualBf16, "kernel"),
    (pw.HeadGate, "_launch"),
    (pw.HeadGate, "kernel"),
    (pw.RouteWeights, "_launch"),
    (pw.RouteWeights, "kernel"),
    (pw.PostSilu, "_launch"),
    (pw.PostSilu, "kernel"),
    (pw.PostSiluSplit, "_launch"),
    (pw.PostSiluSplit, "kernel"),
    (pw.ScaleProjection, "_launch"),
    (pw.ScaleProjection, "scale"),
    (pw.PackFp8KvPlane, "_launch"),
    (pw.PackFp8KvPlane, "kernel"),
    (pw.PackIntKvPlane, "_launch"),
    (pw.PackIntKvPlane, "kernel"),
    (cs._PartialMerge, "_launch"),
    (cs._PartialMerge, "kernel"),
    (cs._Partial, "_launch"),
):
    sig = inspect.signature(getattr(cls, method))
    assert "live_rows_ptr" in sig.parameters, f"{{cls.__name__}}.{{method}} missing live_rows_ptr"
    assert sig.parameters["live_rows_ptr"].default is None, f"{{cls.__name__}}.{{method}} default not None"

for cls in (
    nd._SwiGLUSplit,
    nd._NarrowPack,
    pw.AffineNorm,
    pw.RuntimeAffineNorm,
    pw._Hy4Bf16RmsNormWide,
    pw._Hy4Bf16RmsNorm128,
    pw._Hy4Bf16RmsNorm,
    pw.ResidualAdd,
    pw.GatedResidualBf16,
    pw.HeadGate,
    pw.RouteWeights,
    pw.PostSilu,
    pw.PostSiluSplit,
    pw.ScaleProjection,
    pw.PackFp8KvPlane,
    pw.PackIntKvPlane,
    cs._PartialMerge,
    cs._Partial,
):
    assert "live_rows_ptr" not in inspect.signature(cls.__call__).parameters, (
        f"{{cls.__name__}}.__call__ must stay unchanged for byte-exact non-live .h preservation"
    )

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
    assert m is not None, f"wrapper declaration not found in {{header_path}}: {{text}}"
    return [p.strip() for p in m.group(1).split(",") if p.strip()]

cases = build_cases(include_live_arg=True)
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
        assert live.scratch.keys() == base.scratch.keys(), label
        assert all(live.scratch[k](64) == base.scratch[k](64) for k in base.scratch), label

        sym_base = f"{{label}}_base"
        sym_live = f"{{label}}_live"
        base.export_to_c(str(out_dir), sym_base, sym_base)
        live.export_to_c(str(out_dir), sym_live, sym_live)
        validate_exported_header(base, out_dir / f"{{sym_base}}.h", sym_base)
        validate_exported_header(live, out_dir / f"{{sym_live}}.h", sym_live)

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
        for fn, reg, stack, shared, local in live_res:
            assert stack == 0 and local == 0, (
                f"{{arch}} {{label}} live {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
            )
        print(
            f"AUDIT {{arch}} {{label}}: base_k={{len(base_res)}} live_k={{len(live_res)}} "
            f"base_reg={{max(r[1] for r in base_res)}} live_reg={{max(r[1] for r in live_res)}} "
            f"STACK=0 LOCAL=0",
            flush=True,
        )

# 1b. Verify _Hy4Bf16RmsNorm wide variants instantiate decode with use_pdl=True.
for hy4_w in (3072, 6144):
    hy4_norm = pw._Hy4Bf16RmsNorm(hy4_w, 1e-5)
    assert isinstance(hy4_norm.decode, pw._Hy4Bf16RmsNormWide) and hy4_norm.decode.use_pdl is True
    assert isinstance(hy4_norm.prefill, pw._Hy4Bf16RmsNormWide) and hy4_norm.prefill.use_pdl is False

# 2. Prefill-only and non-bool live_rows paths must fail closed with ValueError.
for desc, fn in (
    ("trellis_fp8_prefill_live", lambda: nd.compile_trellis_fp8_prefill_aot(input_features=2048, output_features=8192, live_rows=True)),
    ("paged_staging_gather_live", lambda: cs.compile_paged_staging_gather_aot(row_bytes=656, page_rows=64, live_rows=True)),
    ("mla_paged_staging_gather_live", lambda: cs.compile_mla_paged_staging_gather_aot(kv_cache="i8", rope_dim=64, live_rows=True)),
    ("scored_index_topk_prefill_live", lambda: cs.compile_scored_index_topk_aot(GLM53, max_rows=64, max_pages=1024, mode="prefill", live_rows=True)),
    ("swiglu_non_bool", lambda: nd.compile_swiglu_split_aot(inter=2048, live_rows="yes")),
    ("narrow_pack_non_bool", lambda: nd.compile_f32_narrow_pack_aot(width=128, pitch=160, live_rows=1)),
    ("bf16_proj_non_bool", lambda: pw.compile_bf16_projection_aot(width=4096, outputs=352, live_rows=1)),
    ("affine_norm_non_bool", lambda: pw.compile_affine_norm_aot(width=256, live_rows="yes")),
    ("sparse_mla_partial_non_bool", lambda: cs.compile_sparse_mla_partial_aot(GLM53, max_rows=64, head_count=32, num_splits=4, live_rows=1)),
):
    try:
        fn()
    except ValueError:
        pass
    else:
        raise AssertionError(f"{{desc}} did not fail closed with ValueError")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_shared_non_live_byte_exact_vs_06fcffd4(tmp_path: Path, arch: str):
    """Non-live (live_rows=False) .h headers and extracted .cubin images must be byte-identical to 06fcffd4d5d1."""
    check_git = subprocess.run(
        ["git", "cat-file", "-e", f"{BASELINE_COMMIT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if check_git.returncode != 0:
        pytest.skip(f"baseline commit {BASELINE_COMMIT} not available in git object store")

    # Build a lightweight baseline repo tree overlaying only the 3 owned files from 06fcffd4d5d1.
    base_repo = tmp_path / f"base_repo_{arch}"
    base_cuteafd = base_repo / "b12x" / "integration" / "cuteafd"
    base_cuteafd.mkdir(parents=True)
    for child in (ROOT / "b12x").iterdir():
        if child.name == "integration":
            continue
        (base_repo / "b12x" / child.name).symlink_to(child)
    for child in (ROOT / "b12x" / "integration").iterdir():
        if child.name == "cuteafd":
            continue
        (base_repo / "b12x" / "integration" / child.name).symlink_to(child)
    owned = {"native_dense.py", "pointwise.py", "context_split.py"}
    for child in (ROOT / "b12x" / "integration" / "cuteafd").iterdir():
        if child.name in owned:
            content = subprocess.check_output(
                ["git", "show", f"{BASELINE_COMMIT}:b12x/integration/cuteafd/{child.name}"],
                cwd=ROOT,
            )
            (base_cuteafd / child.name).write_bytes(content)
        else:
            (base_cuteafd / child.name).symlink_to(child)

    def _export_non_live(repo_root: Path, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        code = rf"""
import hashlib, json
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation
{_SHARED_CASE_SETUP_SNIPPET}
{_EXTRACT_CUBINS_SNIPPET}

describe_target({arch!r})
out = Path({str(out_dir)!r})
digests = {{}}
with exportable_compilation():
    for label, build in build_cases(include_live_arg=False):
        p = build(False)
        p.export_to_c(str(out), label, label)
        h_bytes = (out / f"{{label}}.h").read_bytes()
        cubins = extract_cuda_cubins((out / f"{{label}}.o").read_bytes())
        assert cubins, label
        digests[label] = {{
            "h_sha256": hashlib.sha256(h_bytes).hexdigest(),
            "cubin_sha256": [hashlib.sha256(c).hexdigest() for c in cubins],
        }}
(out / "digests.json").write_text(json.dumps(digests, sort_keys=True, indent=2))
print(f"EXPORTED {{len(digests)}} non-live cases on {arch}")
print("OK")
"""
        res = _run_cpu_py(
            code,
            tmp_path,
            extra_env={"PYTHONPATH": str(repo_root), "B12X_COMPILE_DISK_CACHE": "0"},
        )
        assert res.returncode == 0, f"repo={repo_root}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        assert res.stdout.strip().endswith("OK")

    out_base = tmp_path / f"out_base_{arch}"
    out_head = tmp_path / f"out_head_{arch}"
    _export_non_live(base_repo, out_base)
    _export_non_live(ROOT, out_head)

    import json
    d_base = json.loads((out_base / "digests.json").read_text())
    d_head = json.loads((out_head / "digests.json").read_text())
    assert d_base.keys() == d_head.keys()
    diffs = []
    for label in sorted(d_base):
        if d_base[label] != d_head[label]:
            diffs.append((label, d_base[label], d_head[label]))
    assert not diffs, f"{arch} non-live byte-exact regressions vs {BASELINE_COMMIT}:\n" + "\n".join(str(x) for x in diffs)
    print(f"BYTE-EXACT {arch}: {len(d_base)}/{len(d_base)} non-live .h and .cubin images match {BASELINE_COMMIT}")


def test_shared_live_rows_347_cold_warm_cache_determinism(tmp_path: Path):
    """Cold vs warm B12X_COMPILE_DISK_CACHE=1 exports must produce byte-identical .h and .cubin files."""
    cache_dir = tmp_path / "b12x_cache"
    cache_dir.mkdir()
    out_cold = tmp_path / "cold"
    out_warm = tmp_path / "warm"
    out_cold.mkdir()
    out_warm.mkdir()

    def _run_export(out_dir: Path) -> subprocess.CompletedProcess:
        code = rf"""
import hashlib, json
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import FLASH, GLM53, exportable_compilation
from b12x.integration.cuteafd import context_split as cs
from b12x.integration.cuteafd import native_dense as nd
from b12x.integration.cuteafd import pointwise as pw
{_EXTRACT_CUBINS_SNIPPET}

describe_target("sm121")
out = Path({str(out_dir)!r})

progs = [
    ("nd_swiglu", lambda live: nd.compile_swiglu_split_aot(inter=2048, live_rows=live)),
    ("nd_narrow_pack", lambda live: nd.compile_f32_narrow_pack_aot(width=576, pitch=2624, live_rows=live)),
    ("pw_bf16_proj_wide", lambda live: pw.compile_bf16_projection_aot(width=7168, outputs=3584, wide=True, live_rows=live)),
    ("pw_scaled_proj", lambda live: pw.compile_bf16_scaled_projection_aot(width=4096, outputs=16, prescale=0.5, live_rows=live)),
    ("pw_norm_runtime", lambda live: pw.compile_affine_norm_aot(width=4096, zero_centered=True, eps=None, live_rows=live)),
    ("pw_norm_hy4_3072", lambda live: pw.compile_affine_norm_aot(width=3072, eps=1e-5, input_dtype=__import__("torch").bfloat16, parameter_dtype=__import__("torch").bfloat16, live_rows=live)),
    ("pw_pack_int_i4", lambda live: pw.compile_pack_int_kv_plane_aot(kv_heads=4, head_dim=192, kv_format="i4", live_rows=live)),
    ("cs_partial_glm53", lambda live: cs.compile_sparse_mla_partial_aot(GLM53, max_rows=64, head_begin=0, head_count=32, num_splits=4, live_rows=live)),
    ("cs_partial_dsv4", lambda live: cs.compile_sparse_mla_partial_aot(FLASH, max_rows=64, head_begin=0, head_count=32, num_splits=4, live_rows=live)),
]

digests = {{}}
for name, fn in progs:
    for live in (False, True):
        _ = fn(live)
        _ = fn(live)

with exportable_compilation():
    for name, fn in progs:
        for live in (False, True):
            tag = f"{{name}}_{{'live' if live else 'base'}}"
            p = fn(live)
            p.export_to_c(str(out), tag, tag)
            h_sha = hashlib.sha256((out / f"{{tag}}.h").read_bytes()).hexdigest()
            c_shas = [hashlib.sha256(c).hexdigest() for c in extract_cuda_cubins((out / f"{{tag}}.o").read_bytes())]
            assert c_shas
            digests[tag] = {{"h": h_sha, "cubins": c_shas}}
(out / "digests.json").write_text(json.dumps(digests, sort_keys=True))
print("OK")
"""
        return _run_cpu_py(
            code,
            tmp_path,
            extra_env={"B12X_CACHE_DIR": str(cache_dir), "B12X_COMPILE_DISK_CACHE": "1"},
        )

    res_cold = _run_export(out_cold)
    assert res_cold.returncode == 0, f"cold failed:\n{res_cold.stdout}\n{res_cold.stderr}"
    res_warm = _run_export(out_warm)
    assert res_warm.returncode == 0, f"warm failed:\n{res_warm.stdout}\n{res_warm.stderr}"
    assert (out_cold / "digests.json").read_text() == (out_warm / "digests.json").read_text()


# ===========================================================================
# SM12x GPU Verification Suite
# ===========================================================================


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


def _bit_view(t):
    import torch

    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def _assert_bits_equal(actual, expected):
    import torch

    assert torch.equal(_bit_view(actual), _bit_view(expected))


def _assert_tail_poisoned(tensor, live: int, poison_val):
    import torch

    tail = tensor[live:]
    if isinstance(poison_val, float) and poison_val != poison_val:
        assert torch.isnan(tail).all()
    else:
        assert (tail == poison_val).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_native_dense_live_rows_gpu_bitwise_and_graph():
    """GPU oracle: swiglu_split + f32_narrow_pack across all buckets, clamping, NULL, NaN poison, frozen graph."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.native_dense import (
        compile_f32_narrow_pack_aot,
        compile_swiglu_split_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34701)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # --- 1. swiglu_split ---
    inter = 2048
    p_exact = compile_swiglu_split_aot(inter=inter, live_rows=False)
    p_live = compile_swiglu_split_aot(inter=inter, live_rows=True)
    max_b = max(BUCKETS)
    gate_clean = torch.randn((max_b, inter), dtype=torch.bfloat16, device=dev, generator=gen) * 1.5
    up_clean = torch.randn((max_b, inter), dtype=torch.bfloat16, device=dev, generator=gen) * 1.5
    gate_in = gate_clean.clone()
    up_in = up_clean.clone()
    out_live = torch.empty((max_b, inter), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty_like(out_live)

    def check_swiglu(bucket: int, live: int, expected: int):
        if expected > 0:
            out_ref[:expected].fill_(float("nan"))
            p_exact.launch(gate_clean[:expected], up_clean[:expected], out_ref[:expected], scalars=(expected,))
            torch.cuda.synchronize()
            _assert_bits_equal(out_live[:expected], out_ref[:expected])
            assert torch.isfinite(out_live[:expected]).all()
            assert torch.count_nonzero(out_live[:expected]) > 0
        if expected < bucket:
            _assert_tail_poisoned(out_live[:bucket], expected, float("nan"))

    for bucket in BUCKETS:
        for live in [m for m in LIVE_SWEEP if m <= bucket]:
            gate_in[:bucket].copy_(gate_clean[:bucket])
            up_in[:bucket].copy_(up_clean[:bucket])
            if live < bucket:
                gate_in[live:bucket].fill_(float("nan"))
                up_in[live:bucket].fill_(float("nan"))
            out_live[:bucket].fill_(float("nan"))
            d_live.fill_(live)
            p_live.launch(gate_in[:bucket], up_in[:bucket], out_live[:bucket], d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            check_swiglu(bucket, live, live)

        # Clamp > bucket, negative i32, and NULL fallback
        gate_in[:bucket].copy_(gate_clean[:bucket])
        up_in[:bucket].copy_(up_clean[:bucket])
        out_live[:bucket].fill_(float("nan"))
        d_live.fill_(bucket + 19)
        p_live.launch(gate_in[:bucket], up_in[:bucket], out_live[:bucket], d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        check_swiglu(bucket, bucket + 19, bucket)

        gate_in[:bucket].fill_(float("nan"))
        up_in[:bucket].fill_(float("nan"))
        out_live[:bucket].fill_(float("nan"))
        d_live.fill_(0xFFFFFFFF)
        p_live.launch(gate_in[:bucket], up_in[:bucket], out_live[:bucket], d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        check_swiglu(bucket, -1, 0)

        gate_in[:bucket].copy_(gate_clean[:bucket])
        up_in[:bucket].copy_(up_clean[:bucket])
        out_live[:bucket].fill_(float("nan"))
        _launch_with_null_live(p_live, gate_in[:bucket], up_in[:bucket], out_live[:bucket], None, scalars=(bucket,))
        torch.cuda.synchronize()
        check_swiglu(bucket, bucket, bucket)

    # Frozen CUDA graph capture & replay at bucket=64
    gate_in.copy_(gate_clean)
    up_in.copy_(up_clean)
    d_live.fill_(max_b)
    with kernel_resolution_guard("swiglu_split_live_graph"):
        p_live.launch(gate_in, up_in, out_live, d_live, scalars=(max_b,))
        torch.cuda.synchronize()
        g_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap):
            p_live.launch(gate_in, up_in, out_live, d_live, scalars=(max_b,))
        torch.cuda.synchronize()
        for live in GRAPH_MUTATION_SEQ:
            gate_in.copy_(gate_clean)
            up_in.copy_(up_clean)
            if live < max_b:
                gate_in[live:].fill_(float("nan"))
                up_in[live:].fill_(float("nan"))
            out_live.fill_(float("nan"))
            d_live.fill_(live)
            before = _gpu_alloc_count()
            g_cap.replay()
            after = _gpu_alloc_count()
            torch.cuda.synchronize()
            assert after == before
            check_swiglu(max_b, live, live)

    # --- 2. f32_narrow_pack ---
    width, pitch, c0 = 576, 2624, 2048
    np_exact = compile_f32_narrow_pack_aot(width=width, pitch=pitch, live_rows=False)
    np_live = compile_f32_narrow_pack_aot(width=width, pitch=pitch, live_rows=True)
    x_clean = torch.randn((max_b, width), dtype=torch.float32, device=dev, generator=gen) * 2.0
    x_in = x_clean.clone()
    y_live = torch.empty((max_b, pitch), dtype=torch.bfloat16, device=dev)
    y_ref = torch.empty_like(y_live)

    def check_narrow(bucket: int, expected: int):
        if expected > 0:
            y_ref[:expected].fill_(float("nan"))
            np_exact.launch(x_clean[:expected], y_ref[:expected], scalars=(expected, c0))
            torch.cuda.synchronize()
            _assert_bits_equal(y_live[:expected, c0 : c0 + width], y_ref[:expected, c0 : c0 + width])
            assert torch.isnan(y_live[:expected, :c0]).all()
            assert torch.isfinite(y_live[:expected, c0 : c0 + width]).all()
            assert torch.count_nonzero(y_live[:expected, c0 : c0 + width]) > 0
        if expected < bucket:
            _assert_tail_poisoned(y_live[:bucket], expected, float("nan"))

    for bucket in BUCKETS:
        for live in [m for m in LIVE_SWEEP if m <= bucket]:
            x_in[:bucket].copy_(x_clean[:bucket])
            if live < bucket:
                x_in[live:bucket].fill_(float("nan"))
            y_live[:bucket].fill_(float("nan"))
            d_live.fill_(live)
            np_live.launch(x_in[:bucket], y_live[:bucket], d_live, scalars=(bucket, c0))
            torch.cuda.synchronize()
            check_narrow(bucket, live)

        x_in[:bucket].copy_(x_clean[:bucket])
        y_live[:bucket].fill_(float("nan"))
        d_live.fill_(bucket + 11)
        np_live.launch(x_in[:bucket], y_live[:bucket], d_live, scalars=(bucket, c0))
        torch.cuda.synchronize()
        check_narrow(bucket, bucket)

        x_in[:bucket].fill_(float("nan"))
        y_live[:bucket].fill_(float("nan"))
        d_live.fill_(0xFFFFFFFF)
        np_live.launch(x_in[:bucket], y_live[:bucket], d_live, scalars=(bucket, c0))
        torch.cuda.synchronize()
        check_narrow(bucket, 0)

        x_in[:bucket].copy_(x_clean[:bucket])
        y_live[:bucket].fill_(float("nan"))
        _launch_with_null_live(np_live, x_in[:bucket], y_live[:bucket], None, scalars=(bucket, c0))
        torch.cuda.synchronize()
        check_narrow(bucket, bucket)

    x_in.copy_(x_clean)
    d_live.fill_(max_b)
    with kernel_resolution_guard("f32_narrow_pack_live_graph"):
        np_live.launch(x_in, y_live, d_live, scalars=(max_b, c0))
        torch.cuda.synchronize()
        g_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap):
            np_live.launch(x_in, y_live, d_live, scalars=(max_b, c0))
        torch.cuda.synchronize()
        for live in GRAPH_MUTATION_SEQ:
            x_in.copy_(x_clean)
            if live < max_b:
                x_in[live:].fill_(float("nan"))
            y_live.fill_(float("nan"))
            d_live.fill_(live)
            before = _gpu_alloc_count()
            g_cap.replay()
            after = _gpu_alloc_count()
            torch.cuda.synchronize()
            assert after == before
            check_narrow(max_b, live)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    "label,width,outputs,out_dtype_name,compensated,wide",
    [
        ("ml4_index_kw", 6144, 192, "bfloat16", False, False),
        ("kimi_latent_down_wide", 7168, 3584, "bfloat16", False, True),
        ("kimi_gate_up_i3072_wide", 7168, 6144, "bfloat16", False, True),
        ("step5_router_f32", 4096, 352, "float32", False, False),
        ("step5_q_comp_tiled", 4096, 6144, "bfloat16", True, False),
        ("kimi_comp_plain", 7168, 6144, "bfloat16", True, False),
    ],
)
def test_pointwise_bf16_projection_live_rows_gpu_bitwise_and_graph(
    label: str, width: int, outputs: int, out_dtype_name: str, compensated: bool, wide: bool
):
    """GPU oracle: pointwise compile_bf16_projection_aot across buckets, clamping, NULL, NaN poison, frozen graph."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.pointwise import compile_bf16_projection_aot

    out_dtype = getattr(torch, out_dtype_name)

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34710 + outputs + int(compensated) * 17 + int(wide) * 31)
    p_exact = compile_bf16_projection_aot(
        width=width, outputs=outputs, output_dtype=out_dtype, compensated=compensated, wide=wide, live_rows=False
    )
    p_live = compile_bf16_projection_aot(
        width=width, outputs=outputs, output_dtype=out_dtype, compensated=compensated, wide=wide, live_rows=True
    )

    max_b = max(BUCKETS)
    x_clean = torch.randn((max_b, width), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    w = torch.randn((outputs, width), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    x_in = x_clean.clone()
    out_live = torch.empty((max_b, outputs), dtype=out_dtype, device=dev)
    out_ref = torch.empty_like(out_live)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def check_proj(bucket: int, expected: int):
        if expected > 0:
            out_ref[:expected].fill_(float("nan"))
            p_exact.launch(x_clean[:expected], w, out_ref[:expected], scalars=(expected,))
            torch.cuda.synchronize()
            _assert_bits_equal(out_live[:expected], out_ref[:expected])
            assert torch.isfinite(out_live[:expected]).all()
            assert torch.count_nonzero(out_live[:expected]) > 0
        if expected < bucket:
            _assert_tail_poisoned(out_live[:bucket], expected, float("nan"))

    for bucket in BUCKETS:
        for live in [m for m in LIVE_SWEEP if m <= bucket]:
            x_in[:bucket].copy_(x_clean[:bucket])
            if live < bucket:
                x_in[live:bucket].fill_(float("nan"))
            out_live[:bucket].fill_(float("nan"))
            d_live.fill_(live)
            p_live.launch(x_in[:bucket], w, out_live[:bucket], d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            check_proj(bucket, live)

        x_in[:bucket].copy_(x_clean[:bucket])
        out_live[:bucket].fill_(float("nan"))
        d_live.fill_(bucket + 29)
        p_live.launch(x_in[:bucket], w, out_live[:bucket], d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        check_proj(bucket, bucket)

        x_in[:bucket].fill_(float("nan"))
        out_live[:bucket].fill_(float("nan"))
        d_live.fill_(0xFFFFFFFF)
        p_live.launch(x_in[:bucket], w, out_live[:bucket], d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        check_proj(bucket, 0)

        x_in[:bucket].copy_(x_clean[:bucket])
        out_live[:bucket].fill_(float("nan"))
        _launch_with_null_live(p_live, x_in[:bucket], w, out_live[:bucket], None, scalars=(bucket,))
        torch.cuda.synchronize()
        check_proj(bucket, bucket)

    # Frozen CUDA graph replay at bucket=64
    x_in.copy_(x_clean)
    d_live.fill_(max_b)
    with kernel_resolution_guard(f"bf16_proj_{label}_graph"):
        p_live.launch(x_in, w, out_live, d_live, scalars=(max_b,))
        torch.cuda.synchronize()
        g_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap):
            p_live.launch(x_in, w, out_live, d_live, scalars=(max_b,))
        torch.cuda.synchronize()
        for live in GRAPH_MUTATION_SEQ:
            x_in.copy_(x_clean)
            if live < max_b:
                x_in[live:].fill_(float("nan"))
            out_live.fill_(float("nan"))
            d_live.fill_(live)
            before = _gpu_alloc_count()
            g_cap.replay()
            after = _gpu_alloc_count()
            torch.cuda.synchronize()
            assert after == before
            check_proj(max_b, live)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_pointwise_ops_live_rows_gpu_bitwise_and_graph():
    """GPU oracle: every decode-eligible pointwise op (norms, residuals, gates, routing, activations, KV pack, scaled proj)."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd import pointwise as pw

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34720)
    max_b = max(BUCKETS)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def run_op_suite(
        name: str,
        p_exact,
        p_live,
        make_inputs,
        make_output,
        poison_val,
        extra_scalars=(),
        buckets=BUCKETS,
        poison_tail_fn=None,
    ):
        clean_ins = make_inputs(max_b)
        live_ins = [None if t is None else t.clone() for t in clean_ins]
        out_live = make_output(max_b)
        out_ref = make_output(max_b)

        def slice_ins(ins, n):
            res = []
            for op, t in zip(p_exact.operands[:-1], ins):
                if t is None:
                    res.append(None)
                elif "[rows" in op.shape:
                    res.append(t[:n])
                else:
                    res.append(t)
            return res

        def prep_tail(bucket: int, live: int):
            for op, dst, src in zip(p_exact.operands[:-1], live_ins, clean_ins):
                if dst is None:
                    continue
                if "[rows" in op.shape:
                    dst[:bucket].copy_(src[:bucket])
                    if live < bucket:
                        if op.dtype in (torch.float32, torch.bfloat16):
                            dst[live:bucket].fill_(float("nan"))
                        elif op.dtype in (torch.int32, torch.int64):
                            dst[live:bucket].fill_(99999999)
            if poison_tail_fn is not None and live < bucket:
                poison_tail_fn(live_ins, live, bucket)
            out_live[:bucket].fill_(poison_val)

        def verify(bucket: int, expected: int):
            if expected > 0:
                out_ref[:expected].fill_(poison_val)
                p_exact.launch(*slice_ins(clean_ins, expected), out_ref[:expected], scalars=(expected, *extra_scalars))
                torch.cuda.synchronize()
                _assert_bits_equal(out_live[:expected], out_ref[:expected])
                if out_live.dtype in (torch.float32, torch.bfloat16):
                    assert torch.isfinite(out_live[:expected]).all()
                assert torch.count_nonzero(out_live[:expected]) > 0
            if expected < bucket:
                _assert_tail_poisoned(out_live[:bucket], expected, poison_val)

        for bucket in buckets:
            for live in [m for m in LIVE_SWEEP if m <= bucket]:
                prep_tail(bucket, live)
                d_live.fill_(live)
                p_live.launch(*slice_ins(live_ins, bucket), out_live[:bucket], d_live, scalars=(bucket, *extra_scalars))
                torch.cuda.synchronize()
                verify(bucket, live)

            # Clamp > bucket
            prep_tail(bucket, bucket)
            d_live.fill_(bucket + 13)
            p_live.launch(*slice_ins(live_ins, bucket), out_live[:bucket], d_live, scalars=(bucket, *extra_scalars))
            torch.cuda.synchronize()
            verify(bucket, bucket)

            # Negative i32 -> 0
            prep_tail(bucket, 0)
            d_live.fill_(0xFFFFFFFF)
            p_live.launch(*slice_ins(live_ins, bucket), out_live[:bucket], d_live, scalars=(bucket, *extra_scalars))
            torch.cuda.synchronize()
            verify(bucket, 0)

            # NULL live_rows_ptr -> bucket
            prep_tail(bucket, bucket)
            _launch_with_null_live(
                p_live, *slice_ins(live_ins, bucket), out_live[:bucket], None, scalars=(bucket, *extra_scalars)
            )
            torch.cuda.synchronize()
            verify(bucket, bucket)

        # Frozen CUDA graph capture & replay at largest bucket
        b_cap = max(buckets)
        prep_tail(b_cap, b_cap)
        d_live.fill_(b_cap)
        with kernel_resolution_guard(f"pw_{name}_graph"):
            p_live.launch(*slice_ins(live_ins, b_cap), out_live[:b_cap], d_live, scalars=(b_cap, *extra_scalars))
            torch.cuda.synchronize()
            g_cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cap):
                p_live.launch(*slice_ins(live_ins, b_cap), out_live[:b_cap], d_live, scalars=(b_cap, *extra_scalars))
            torch.cuda.synchronize()
            for live in [m for m in GRAPH_MUTATION_SEQ if m <= b_cap]:
                prep_tail(b_cap, live)
                d_live.fill_(live)
                before = _gpu_alloc_count()
                g_cap.replay()
                after = _gpu_alloc_count()
                torch.cuda.synchronize()
                assert after == before
                verify(b_cap, live)

    # 1. ResidualAdd (bf16 & f32)
    for dt in (torch.bfloat16, torch.float32):
        run_op_suite(
            f"residual_{dt}",
            pw.compile_residual_add_aot(width=4096, delta_dtype=dt, live_rows=False),
            pw.compile_residual_add_aot(width=4096, delta_dtype=dt, live_rows=True),
            lambda r, dt=dt: [
                torch.randn((r, 4096), dtype=torch.float32, device=dev, generator=gen),
                torch.randn((r, 4096), dtype=dt, device=dev, generator=gen),
            ],
            lambda r: torch.empty((r, 4096), dtype=torch.float32, device=dev),
            float("nan"),
        )

    # 2. GatedResidualBf16
    run_op_suite(
        "gated_residual",
        pw.compile_gated_residual_bf16_aot(width=3072, live_rows=False),
        pw.compile_gated_residual_bf16_aot(width=3072, live_rows=True),
        lambda r: [
            torch.randn((r, 3072), dtype=torch.bfloat16, device=dev, generator=gen),
            torch.randn((r, 3072), dtype=torch.bfloat16, device=dev, generator=gen),
            torch.randn((3072,), dtype=torch.bfloat16, device=dev, generator=gen),
        ],
        lambda r: torch.empty((r, 3072), dtype=torch.bfloat16, device=dev),
        float("nan"),
    )

    # 3. HeadGate
    run_op_suite(
        "head_gate",
        pw.compile_head_gate_aot(heads=16, dim=192, live_rows=False),
        pw.compile_head_gate_aot(heads=16, dim=192, live_rows=True),
        lambda r: [
            torch.randn((r, 16, 192), dtype=torch.bfloat16, device=dev, generator=gen),
            torch.randn((r, 16), dtype=torch.bfloat16, device=dev, generator=gen),
        ],
        lambda r: torch.empty((r, 16, 192), dtype=torch.bfloat16, device=dev),
        float("nan"),
    )

    # 4. RouteWeights (tail ids poisoned with OOB 99999999)
    run_op_suite(
        "route_weights",
        pw.compile_route_weights_aot(experts=352, topk=8, live_rows=False),
        pw.compile_route_weights_aot(experts=352, topk=8, live_rows=True),
        lambda r: [
            torch.randn((r, 352), dtype=torch.float32, device=dev, generator=gen),
            torch.randn((352,), dtype=torch.float32, device=dev, generator=gen) * 0.1,
            torch.stack([torch.randperm(352, device=dev)[:8] for _ in range(r)]).to(torch.int32),
        ],
        lambda r: torch.empty((r, 8), dtype=torch.float32, device=dev),
        float("nan"),
    )

    # 5. PostSilu & PostSiluSplit
    run_op_suite(
        "post_silu",
        pw.compile_post_silu_aot(width=1536, limit=7.0, live_rows=False),
        pw.compile_post_silu_aot(width=1536, limit=7.0, live_rows=True),
        lambda r: [torch.randn((r, 3072), dtype=torch.bfloat16, device=dev, generator=gen) * 3.0],
        lambda r: torch.empty((r, 1536), dtype=torch.bfloat16, device=dev),
        float("nan"),
    )
    run_op_suite(
        "post_silu_split",
        pw.compile_post_silu_split_aot(width=1536, limit=7.0, live_rows=False),
        pw.compile_post_silu_split_aot(width=1536, limit=7.0, live_rows=True),
        lambda r: [
            torch.randn((r, 1536), dtype=torch.bfloat16, device=dev, generator=gen) * 3.0,
            torch.randn((r, 1536), dtype=torch.bfloat16, device=dev, generator=gen) * 3.0,
        ],
        lambda r: torch.empty((r, 1536), dtype=torch.bfloat16, device=dev),
        float("nan"),
    )

    # 6. PackFp8KvPlane & PackIntKvPlane (i8, i4)
    p_fp8_ex = pw.compile_pack_fp8_kv_plane_aot(kv_heads=4, head_dim=192, live_rows=False)
    p_fp8_lv = pw.compile_pack_fp8_kv_plane_aot(kv_heads=4, head_dim=192, live_rows=True)
    run_op_suite(
        "pack_fp8_kv_plane",
        p_fp8_ex,
        p_fp8_lv,
        lambda r: [torch.randn((r, 4, 192), dtype=torch.bfloat16, device=dev, generator=gen)],
        lambda r: torch.empty((r, p_fp8_ex.geometry["record_bytes"]), dtype=torch.uint8, device=dev),
        0xA5,
    )
    for fmt in ("i8", "i4"):
        p_int_ex = pw.compile_pack_int_kv_plane_aot(kv_heads=4, head_dim=192, kv_format=fmt, live_rows=False)
        p_int_lv = pw.compile_pack_int_kv_plane_aot(kv_heads=4, head_dim=192, kv_format=fmt, live_rows=True)
        run_op_suite(
            f"pack_int_kv_plane_{fmt}",
            p_int_ex,
            p_int_lv,
            lambda r: [torch.randn((r, 4, 192), dtype=torch.bfloat16, device=dev, generator=gen)],
            lambda r, rb=p_int_ex.geometry["record_bytes"]: torch.empty((r, rb), dtype=torch.uint8, device=dev),
            0x5A,
        )

    # 7. AffineNorm variants: Runtime wide vector_io, Runtime LayerNorm+bias+rotary, D192/R192, D192/R64,
    #    Hy4 wide 3072 (PDL), Hy4 128 (both <=64 and >64 4-warp!), AffineNorm generic + bf16_before_gamma.
    norm_configs = [
        ("runtime_wide_f32", dict(width=4096, heads=1, eps=None, zero_centered=True, subtract_mean=False, bias=False, rotary=0, input_dtype=torch.float32, parameter_dtype=torch.float32), (1e-5,), BUCKETS),
        ("runtime_ln_bias_rot", dict(width=256, heads=2, eps=None, zero_centered=False, subtract_mean=True, bias=True, rotary=32, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16), (1e-5,), BUCKETS),
        ("runtime_d192_r192", dict(width=192, heads=4, eps=None, zero_centered=True, subtract_mean=False, bias=False, rotary=192, input_dtype=torch.bfloat16, parameter_dtype=torch.float32), (1e-5,), BUCKETS),
        ("runtime_d192_r64", dict(width=192, heads=4, eps=None, zero_centered=True, subtract_mean=False, bias=False, rotary=64, input_dtype=torch.bfloat16, parameter_dtype=torch.float32), (1e-5,), BUCKETS),
        ("hy4_wide_3072_pdl", dict(width=3072, heads=1, eps=1e-5, zero_centered=False, subtract_mean=False, bias=False, rotary=0, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16), (), BUCKETS),
        ("hy4_128", dict(width=128, heads=1, eps=1e-5, zero_centered=False, subtract_mean=False, bias=False, rotary=0, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16), (), BUCKETS),
        ("const_eps_generic", dict(width=256, heads=2, eps=1e-6, zero_centered=False, subtract_mean=False, bias=False, rotary=0, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16), (), BUCKETS),
        ("bf16_before_gamma", dict(width=256, heads=2, eps=1e-6, zero_centered=False, subtract_mean=False, bias=False, rotary=0, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, round_normalized_before_weight=True), (), BUCKETS),
    ]
    for name, kw, extra_sc, bkts in norm_configs:
        w_dim, n_heads, rot = kw["width"], kw["heads"], kw["rotary"]
        in_dt, p_dt = kw["input_dtype"], kw["parameter_dtype"]
        p_ex = pw.compile_affine_norm_aot(live_rows=False, **kw)
        p_lv = pw.compile_affine_norm_aot(live_rows=True, **kw)
        pos_len = 128

        def make_norm_ins(r, w_dim=w_dim, n_heads=n_heads, rot=rot, in_dt=in_dt, p_dt=p_dt):
            return [
                torch.randn((r, n_heads, w_dim), dtype=in_dt, device=dev, generator=gen),
                torch.randn((w_dim,), dtype=p_dt, device=dev, generator=gen) * 0.5 + 1.0,
                torch.randn((w_dim,), dtype=p_dt, device=dev, generator=gen) * 0.1 if kw["bias"] else None,
                torch.randn((pos_len, max(1, rot // 2)), dtype=torch.bfloat16, device=dev, generator=gen) if rot else None,
                torch.randn((pos_len, max(1, rot // 2)), dtype=torch.bfloat16, device=dev, generator=gen) if rot else None,
                torch.arange(r, dtype=torch.int64, device=dev) if rot else None,
            ]

        run_op_suite(
            f"norm_{name}",
            p_ex,
            p_lv,
            make_norm_ins,
            lambda r, n_heads=n_heads, w_dim=w_dim: torch.empty((r, n_heads, w_dim), dtype=torch.bfloat16, device=dev),
            float("nan"),
            extra_scalars=extra_sc,
            buckets=bkts,
        )

    # Extra check: Hy4 _Hy4Bf16RmsNorm128 >64-row 4-warp CTA path with partial active CTA & padded CTAs!
    hy4_128_ex = pw.compile_affine_norm_aot(width=128, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, live_rows=False)
    hy4_128_lv = pw.compile_affine_norm_aot(width=128, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, live_rows=True)
    x72_clean = torch.randn((72, 1, 128), dtype=torch.bfloat16, device=dev, generator=gen)
    w128 = torch.randn((128,), dtype=torch.bfloat16, device=dev, generator=gen) + 1.0
    x72_in = x72_clean.clone()
    o72_lv = torch.empty_like(x72_clean)
    o72_ref = torch.empty_like(x72_clean)
    for live in (0, 1, 3, 5, 65, 70, 72):
        x72_in.copy_(x72_clean)
        if live < 72:
            x72_in[live:].fill_(float("nan"))
        o72_lv.fill_(float("nan"))
        d_live.fill_(live)
        hy4_128_lv.launch(x72_in, w128, None, None, None, None, o72_lv, d_live, scalars=(72,))
        torch.cuda.synchronize()
        if live > 0:
            o72_ref[:live].fill_(float("nan"))
            hy4_128_ex.launch(x72_clean[:live], w128, None, None, None, None, o72_ref[:live], scalars=(live,))
            torch.cuda.synchronize()
            _assert_bits_equal(o72_lv[:live], o72_ref[:live])
        if live < 72:
            _assert_tail_poisoned(o72_lv, live, float("nan"))

    # 8. ScaleProjection (has trailing scratch operand before live_rows_ptr)
    sp_ex = pw.compile_bf16_scaled_projection_aot(width=4096, outputs=16, prescale=0.5, live_rows=False)
    sp_lv = pw.compile_bf16_scaled_projection_aot(width=4096, outputs=16, prescale=0.5, live_rows=True)
    sx_clean = torch.randn((max_b, 4096), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    sw = torch.randn((16, 4096), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    sx_in = sx_clean.clone()
    so_lv = torch.empty((max_b, 16), dtype=torch.float32, device=dev)
    so_ref = torch.empty_like(so_lv)
    s_scr = torch.empty((max_b, 16), dtype=torch.bfloat16, device=dev)
    s_scr_ref = torch.empty_like(s_scr)

    def check_sp(bucket: int, expected: int):
        if expected > 0:
            so_ref[:expected].fill_(float("nan"))
            s_scr_ref[:expected].fill_(float("nan"))
            sp_ex.launch(sx_clean[:expected], sw, so_ref[:expected], s_scr_ref[:expected], scalars=(expected,))
            torch.cuda.synchronize()
            _assert_bits_equal(so_lv[:expected], so_ref[:expected])
            assert torch.isfinite(so_lv[:expected]).all()
            assert torch.count_nonzero(so_lv[:expected]) > 0
        if expected < bucket:
            _assert_tail_poisoned(so_lv[:bucket], expected, float("nan"))
            _assert_tail_poisoned(s_scr[:bucket], expected, float("nan"))

    for bucket in BUCKETS:
        for live in [m for m in LIVE_SWEEP if m <= bucket]:
            sx_in[:bucket].copy_(sx_clean[:bucket])
            if live < bucket:
                sx_in[live:bucket].fill_(float("nan"))
            so_lv[:bucket].fill_(float("nan"))
            s_scr[:bucket].fill_(float("nan"))
            d_live.fill_(live)
            sp_lv.launch(sx_in[:bucket], sw, so_lv[:bucket], s_scr[:bucket], d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            check_sp(bucket, live)

        sx_in[:bucket].copy_(sx_clean[:bucket])
        so_lv[:bucket].fill_(float("nan"))
        s_scr[:bucket].fill_(float("nan"))
        d_live.fill_(bucket + 9)
        sp_lv.launch(sx_in[:bucket], sw, so_lv[:bucket], s_scr[:bucket], d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        check_sp(bucket, bucket)

        sx_in[:bucket].fill_(float("nan"))
        so_lv[:bucket].fill_(float("nan"))
        s_scr[:bucket].fill_(float("nan"))
        d_live.fill_(0xFFFFFFFF)
        sp_lv.launch(sx_in[:bucket], sw, so_lv[:bucket], s_scr[:bucket], d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        check_sp(bucket, 0)

        sx_in[:bucket].copy_(sx_clean[:bucket])
        so_lv[:bucket].fill_(float("nan"))
        s_scr[:bucket].fill_(float("nan"))
        _launch_with_null_live(sp_lv, sx_in[:bucket], sw, so_lv[:bucket], s_scr[:bucket], None, scalars=(bucket,))
        torch.cuda.synchronize()
        check_sp(bucket, bucket)

    sx_in.copy_(sx_clean)
    d_live.fill_(max_b)
    with kernel_resolution_guard("scale_proj_live_graph"):
        sp_lv.launch(sx_in, sw, so_lv, s_scr, d_live, scalars=(max_b,))
        torch.cuda.synchronize()
        g_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap):
            sp_lv.launch(sx_in, sw, so_lv, s_scr, d_live, scalars=(max_b,))
        torch.cuda.synchronize()
        for live in GRAPH_MUTATION_SEQ:
            sx_in.copy_(sx_clean)
            if live < max_b:
                sx_in[live:].fill_(float("nan"))
            so_lv.fill_(float("nan"))
            s_scr.fill_(float("nan"))
            d_live.fill_(live)
            before = _gpu_alloc_count()
            g_cap.replay()
            after = _gpu_alloc_count()
            torch.cuda.synchronize()
            assert after == before
            check_sp(max_b, live)


def _make_fp8_glm_records(num_tokens: int, record_bytes: int, has_rope: bool, dev):
    import torch

    gen = torch.Generator(device=dev).manual_seed(34790 + record_bytes)
    rec = torch.zeros((num_tokens, record_bytes), dtype=torch.uint8, device=dev)
    # Valid non-NaN E4M3 payload (small finite exponents)
    latent = (torch.randn((num_tokens, 512), dtype=torch.float32, device=dev, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    rec[:, :512] = latent.view(torch.uint8)
    scales = (torch.rand((num_tokens, 4), dtype=torch.float32, device=dev, generator=gen) * 0.5 + 0.25)
    rec[:, 512:528] = scales.view(torch.uint8)
    if has_rope:
        rope = (torch.randn((num_tokens, 64), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5)
        rec[:, 528:656] = rope.view(torch.uint8)
    return rec


def _make_dsv4_pages(num_pages: int, page_rows: int, page_bytes: int, dev):
    import torch

    gen = torch.Generator(device=dev).manual_seed(34795 + page_rows)
    pages = torch.zeros((num_pages, page_bytes), dtype=torch.uint8, device=dev)
    # 584-byte DSV4 record layout per token: 512B FP8 payload + scales/rope packed within page_bytes.
    # Fill token payload region with finite E4M3 bytes and scale slots with finite FP32 values.
    e4m3 = (torch.randn((num_pages, page_rows, 512), dtype=torch.float32, device=dev, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    pages[:, : page_rows * 512] = e4m3.view(torch.uint8).reshape(num_pages, -1)
    rem = page_bytes - page_rows * 512
    # Fill remaining scale/metadata region with 1.0f repeated (finite, nonzero).
    n_f32 = rem // 4
    ones = torch.ones((num_pages, n_f32), dtype=torch.float32, device=dev).view(torch.uint8)
    pages[:, page_rows * 512 : page_rows * 512 + n_f32 * 4] = ones
    return pages


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    "case_name",
    [
        "glm53_fp8_bigpid",
        "ml4_rope_bf16_med",
        "dsv4_flash_fp8_bigpid",
    ],
)
def test_sparse_mla_partial_live_rows_gpu_bitwise_big_pid_and_graph(case_name: str):
    """GPU oracle: sparse_mla_partial live_rows with >2 GiB big-pid, buckets 4..64, NaN/OOB tail, frozen graph."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd._common import FLASH, GLM53
    from b12x.integration.cuteafd import context_split as cs
    from b12x.integration.cuteafd import mistral_large4 as ml4

    dev = torch.device("cuda")
    max_b = max(BUCKETS)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    if case_name == "glm53_fp8_bigpid":
        g = GLM53
        head_begin, head_count, num_splits, precision, kv_cache = 32, 32, 4, "fp8", "fp8"
        use_big_pid = True
        is_v4 = False
    elif case_name == "ml4_rope_bf16_med":
        g = ml4.rope_attention(ml4.ML4)
        head_begin, head_count, num_splits, precision, kv_cache = 0, 32, 11, "bf16", "fp8"
        use_big_pid = False
        is_v4 = False
    else:
        g = FLASH
        head_begin, head_count, num_splits, precision, kv_cache = 0, 32, 4, "fp8", "fp8"
        use_big_pid = True
        is_v4 = True

    p_exact = cs.compile_sparse_mla_partial_aot(
        g, max_rows=max_b, head_begin=head_begin, head_count=head_count,
        num_splits=num_splits, precision=precision, kv_cache=kv_cache, live_rows=False,
    )
    p_live = cs.compile_sparse_mla_partial_aot(
        g, max_rows=max_b, head_begin=head_begin, head_count=head_count,
        num_splits=num_splits, precision=precision, kv_cache=kv_cache, live_rows=True,
    )

    gen = torch.Generator(device=dev).manual_seed(34750 + head_begin + num_splits)
    qk = 512 if is_v4 else g.latent_dim
    topk = 128 if is_v4 else int(getattr(g, "sparse_topk", g.index_topk))
    extra_topk = g.index_topk if is_v4 else 0
    page_rows = 256 if is_v4 else g.page_rows
    record_bytes = 584 if is_v4 else g.record_bytes
    page_bytes = 149760 if is_v4 else page_rows * record_bytes

    live_pages = 4
    high_page = (torch.iinfo(torch.int32).max // page_bytes + 4) if use_big_pid else 2
    if use_big_pid:
        assert high_page * page_bytes > torch.iinfo(torch.int32).max

    pool = torch.empty((high_page + live_pages + 2, page_bytes), dtype=torch.uint8, device=dev)
    extra_pool = None
    try:
        pool[:2].fill_(0xFF)  # Poison low pages to catch 32-bit offset wraparound!
        if not is_v4 and precision == "fp8" and kv_cache == "fp8":
            # Masked slots stage record 0 when zero_masked_v=False; contract requires finite slot 0 bytes.
            pool[0, :record_bytes].zero_()
        if is_v4:
            pool[high_page : high_page + live_pages] = _make_dsv4_pages(live_pages, page_rows, page_bytes, dev)
            extra_page_rows, extra_page_bytes = 64, 37440
            extra_live_pages = 6
            extra_high_page = torch.iinfo(torch.int32).max // extra_page_bytes + 4
            assert extra_high_page * extra_page_bytes > torch.iinfo(torch.int32).max
            extra_pool = torch.empty((extra_high_page + extra_live_pages + 2, extra_page_bytes), dtype=torch.uint8, device=dev)
            extra_pool[:2].fill_(0xFF)
            extra_pool[extra_high_page : extra_high_page + extra_live_pages] = _make_dsv4_pages(
                extra_live_pages, extra_page_rows, extra_page_bytes, dev
            )
            extra_slots = torch.arange(
                extra_high_page * extra_page_rows,
                (extra_high_page + extra_live_pages) * extra_page_rows,
                dtype=torch.int32,
                device=dev,
            )
        else:
            recs = _make_fp8_glm_records(live_pages * page_rows, record_bytes, g.latent_dim == 576, dev)
            pool[high_page : high_page + live_pages] = recs.view(live_pages, page_bytes)
            extra_pool = torch.empty((1,), dtype=torch.uint8, device=dev)
            extra_slots = None

        main_slots = torch.arange(
            high_page * page_rows,
            (high_page + live_pages) * page_rows,
            dtype=torch.int32,
            device=dev,
        )

        q_clean = torch.randn((max_b, g.heads, qk), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
        idx_clean = torch.full((max_b, topk), -1, dtype=torch.int32, device=dev)
        len_clean = torch.zeros((max_b,), dtype=torch.int32, device=dev)
        eidx_clean = torch.full((max_b, max(1, extra_topk)), -1, dtype=torch.int32, device=dev)
        elen_clean = torch.zeros((max_b,), dtype=torch.int32, device=dev)

        for r in range(max_b):
            if r % 7 == 0:
                # Empty-shard row -> exact 0 out and -inf LSE
                len_clean[r] = 0
                elen_clean[r] = 0
            else:
                n_m = min(topk, int(main_slots.numel()), 32 + (r * 19) % 192)
                perm = torch.randperm(main_slots.numel(), device=dev)[:n_m]
                idx_clean[r, :n_m] = main_slots[perm]
                len_clean[r] = n_m
                if is_v4:
                    n_e = min(extra_topk, int(extra_slots.numel()), 48 + (r * 23) % 256)
                    eperm = torch.randperm(extra_slots.numel(), device=dev)[:n_e]
                    eidx_clean[r, :n_e] = extra_slots[eperm]
                    elen_clean[r] = n_e

        q_in = q_clean.clone()
        idx_in = idx_clean.clone()
        len_in = len_clean.clone()
        eidx_in = eidx_clean.clone()
        elen_in = elen_clean.clone()

        out_live = torch.empty((max_b, head_count, 512), dtype=torch.bfloat16, device=dev)
        lse_live = torch.empty((max_b, head_count), dtype=torch.float32, device=dev)
        out_ref = torch.empty_like(out_live)
        lse_ref = torch.empty_like(lse_live)
        scr_live = torch.empty((p_live.scratch_bytes(max_b)["scratch"],), dtype=torch.uint8, device=dev)
        scr_ref = torch.empty_like(scr_live)

        def prep_tail(bucket: int, live: int):
            q_in[:bucket].copy_(q_clean[:bucket])
            idx_in[:bucket].copy_(idx_clean[:bucket])
            len_in[:bucket].copy_(len_clean[:bucket])
            eidx_in[:bucket].copy_(eidx_clean[:bucket])
            elen_in[:bucket].copy_(elen_clean[:bucket])
            if live < bucket:
                q_in[live:bucket].fill_(float("nan"))
                # OOB slot IDs + huge lengths in padded tail: any padded CTA reading these will fault under memcheck!
                idx_in[live:bucket].fill_(999999999)
                len_in[live:bucket].fill_(999999)
                eidx_in[live:bucket].fill_(999999999)
                elen_in[live:bucket].fill_(999999)
            out_live[:bucket].fill_(float("nan"))
            lse_live[:bucket].fill_(float("nan"))
            scr_live.fill_(0xFF)

        def verify(bucket: int, expected: int):
            if expected > 0:
                out_ref[:expected].fill_(float("nan"))
                lse_ref[:expected].fill_(float("nan"))
                scr_ref.fill_(0xFF)
                p_exact.launch(
                    q_clean[:expected], pool, idx_clean[:expected], len_clean[:expected],
                    extra_pool, eidx_clean[:expected], elen_clean[:expected],
                    out_ref[:expected], lse_ref[:expected], scr_ref,
                    scalars=(expected,),
                )
                torch.cuda.synchronize()
                _assert_bits_equal(out_live[:expected], out_ref[:expected])
                _assert_bits_equal(lse_live[:expected], lse_ref[:expected])
                # Empty row 0 checks
                assert (out_live[0] == 0).all()
                assert (lse_live[0] == float("-inf")).all()
                if expected > 1:
                    assert torch.isfinite(out_live[1:expected]).all()
                    assert torch.count_nonzero(out_live[1:expected]) > 0
            if expected < bucket:
                _assert_tail_poisoned(out_live[:bucket], expected, float("nan"))
                _assert_tail_poisoned(lse_live[:bucket], expected, float("nan"))

        for bucket in BUCKETS:
            for live in [m for m in LIVE_SWEEP if m <= bucket]:
                prep_tail(bucket, live)
                d_live.fill_(live)
                p_live.launch(
                    q_in[:bucket], pool, idx_in[:bucket], len_in[:bucket],
                    extra_pool, eidx_in[:bucket], elen_in[:bucket],
                    out_live[:bucket], lse_live[:bucket], scr_live, d_live,
                    scalars=(bucket,),
                )
                torch.cuda.synchronize()
                verify(bucket, live)

            # Clamp > bucket
            prep_tail(bucket, bucket)
            d_live.fill_(bucket + 17)
            p_live.launch(
                q_in[:bucket], pool, idx_in[:bucket], len_in[:bucket],
                extra_pool, eidx_in[:bucket], elen_in[:bucket],
                out_live[:bucket], lse_live[:bucket], scr_live, d_live,
                scalars=(bucket,),
            )
            torch.cuda.synchronize()
            verify(bucket, bucket)

            # Negative i32 -> 0
            prep_tail(bucket, 0)
            d_live.fill_(0xFFFFFFFF)
            p_live.launch(
                q_in[:bucket], pool, idx_in[:bucket], len_in[:bucket],
                extra_pool, eidx_in[:bucket], elen_in[:bucket],
                out_live[:bucket], lse_live[:bucket], scr_live, d_live,
                scalars=(bucket,),
            )
            torch.cuda.synchronize()
            verify(bucket, 0)

            # NULL live_rows_ptr -> bucket
            prep_tail(bucket, bucket)
            _launch_with_null_live(
                p_live,
                q_in[:bucket], pool, idx_in[:bucket], len_in[:bucket],
                extra_pool, eidx_in[:bucket], elen_in[:bucket],
                out_live[:bucket], lse_live[:bucket], scr_live, None,
                scalars=(bucket,),
            )
            torch.cuda.synchronize()
            verify(bucket, bucket)

        # Frozen CUDA graph capture & replay at bucket=64
        prep_tail(max_b, max_b)
        d_live.fill_(max_b)
        with kernel_resolution_guard(f"sparse_mla_partial_{case_name}_graph"):
            p_live.launch(
                q_in, pool, idx_in, len_in,
                extra_pool, eidx_in, elen_in,
                out_live, lse_live, scr_live, d_live,
                scalars=(max_b,),
            )
            torch.cuda.synchronize()
            g_cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cap):
                p_live.launch(
                    q_in, pool, idx_in, len_in,
                    extra_pool, eidx_in, elen_in,
                    out_live, lse_live, scr_live, d_live,
                    scalars=(max_b,),
                )
            torch.cuda.synchronize()
            for live in GRAPH_MUTATION_SEQ:
                prep_tail(max_b, live)
                d_live.fill_(live)
                before = _gpu_alloc_count()
                g_cap.replay()
                after = _gpu_alloc_count()
                torch.cuda.synchronize()
                assert after == before
                verify(max_b, live)
    finally:
        del pool
        if extra_pool is not None:
            del extra_pool
        torch.cuda.empty_cache()


import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.live_rows import load_live_rows
from b12x._lib.utils import current_cuda_stream, make_ptr


@dsl_user_op
def _nanosleep_ordered(nanoseconds: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(nanoseconds).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_u32_ordered(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u32_ordered(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_i32_ordered(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _PdlLiveRowsProducer:
    @cute.jit
    def __call__(
        self,
        live_rows_ptr: cute.Pointer,
        next_count_ptr: cute.Pointer,
        scratch_ptr: cute.Pointer,
        delay_iters: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            Int64(live_rows_ptr.toint()),
            Int64(next_count_ptr.toint()),
            Int64(scratch_ptr.toint()),
            delay_iters,
        ).launch(grid=(1, 1, 1), block=(32, 1, 1), use_pdl=True, stream=stream)

    @cute.kernel
    def kernel(
        self,
        live_rows_addr: Int64,
        next_count_addr: Int64,
        scratch_addr: Int64,
        delay_iters: Int32,
    ):
        tidx = Int32(cute.arch.thread_idx()[0])
        # Release dependent _Hy4Bf16RmsNormWide grid early BEFORE publishing live_rows_ptr.
        cute.arch.griddepcontrol_launch_dependents()

        acc = Uint32(0)
        if tidx == Int32(0):
            acc = _ld_global_u32_ordered(scratch_addr)
        for _ in range(delay_iters):
            _nanosleep_ordered(Int32(2000))
            if tidx == Int32(0):
                acc = acc * Uint32(1664525) + Uint32(1013904223)
                _st_global_u32_ordered(scratch_addr, acc)
                acc = _ld_global_u32_ordered(scratch_addr)
        if tidx == Int32(0):
            target = Int32(_ld_global_u32_ordered(next_count_addr))
            _st_global_i32_ordered(live_rows_addr, target)
        cute.arch.sync_threads()


class _PdlLiveRowsConsumer:
    @cute.jit
    def __call__(
        self,
        live_rows_ptr: cute.Pointer,
        rmsnorm_out_ptr: cute.Pointer,
        sentinel_ptr: cute.Pointer,
        bucket_rows: Int32,
        width: Int32,
        sentinel_magic: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            live_rows_ptr,
            Int64(rmsnorm_out_ptr.toint()),
            Int64(sentinel_ptr.toint()),
            bucket_rows,
            width,
            sentinel_magic,
        ).launch(grid=(1, 1, 1), block=(32, 1, 1), use_pdl=True, stream=stream)

    @cute.kernel
    def kernel(
        self,
        live_rows_ptr: cute.Pointer,
        rmsnorm_out_addr: Int64,
        sentinel_addr: Int64,
        bucket_rows: Int32,
        width: Int32,
        sentinel_magic: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        observed = load_live_rows(bucket_rows, live_rows_ptr)
        tidx = Int32(cute.arch.thread_idx()[0])
        if tidx == Int32(0):
            row_bytes = Int64(width) * Int64(2)
            row0_word = Uint32(0)
            last_row_word = Uint32(0)
            if observed > Int32(0):
                row0_word = _ld_global_u32_ordered(rmsnorm_out_addr)
                last_row_word = _ld_global_u32_ordered(
                    rmsnorm_out_addr + Int64(observed - Int32(1)) * row_bytes
                )
            _st_global_i32_ordered(sentinel_addr, sentinel_magic)
            _st_global_i32_ordered(sentinel_addr + Int64(4), observed)
            _st_global_u32_ordered(sentinel_addr + Int64(8), row0_word)
            _st_global_u32_ordered(sentinel_addr + Int64(12), last_row_word)
        cute.arch.griddepcontrol_launch_dependents()


def _compile_hy4_pdl_probe_kernels():
    """Compile minimal CuTe DSL PDL producer and downstream consumer kernels for RMSNorm ordering checks."""
    p_i32 = make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    p_u32 = make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    p_bf16 = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    stream = current_cuda_stream()
    producer = cute.compile(_PdlLiveRowsProducer(), p_i32, p_i32, p_u32, Int32(1), stream)
    consumer = cute.compile(
        _PdlLiveRowsConsumer(), p_i32, p_bf16, p_i32, Int32(16), Int32(3072), Int32(1), stream
    )
    return producer, consumer


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("width", [3072, 6144])
def test_hy4_rmsnorm_wide_pdl_producer_ordering_gpu(width: int):
    """GPU regression: _Hy4Bf16RmsNormWide waits on PDL before reading live_rows_ptr and unblocks downstream on 0."""
    import cutlass
    import cutlass.cute as cute
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x._lib.utils import current_cuda_stream, make_ptr
    from b12x.integration.cuteafd import pointwise as pw

    hy4 = pw._Hy4Bf16RmsNorm(width, 1e-5)
    assert isinstance(hy4.decode, pw._Hy4Bf16RmsNormWide) and hy4.decode.use_pdl is True
    assert isinstance(hy4.prefill, pw._Hy4Bf16RmsNormWide) and hy4.prefill.use_pdl is False

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34799 + width)
    bucket = 16
    canary_u16 = 0xBEEF
    sentinel_magic = 0x13572468
    delay_iters = 64

    p_exact = pw.compile_affine_norm_aot(
        width=width,
        heads=1,
        eps=1e-5,
        input_dtype=torch.bfloat16,
        parameter_dtype=torch.bfloat16,
        live_rows=False,
    )
    p_live = pw.compile_affine_norm_aot(
        width=width,
        heads=1,
        eps=1e-5,
        input_dtype=torch.bfloat16,
        parameter_dtype=torch.bfloat16,
        live_rows=True,
    )
    producer, consumer = _compile_hy4_pdl_probe_kernels()

    x_clean = torch.randn((bucket, 1, width), dtype=torch.bfloat16, device=dev, generator=gen)
    w = torch.randn((width,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5 + 1.0
    x_in = x_clean.clone()
    out_live = torch.empty((bucket, 1, width), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty_like(out_live)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)
    d_next = torch.zeros((1,), dtype=torch.int32, device=dev)
    d_scratch = torch.zeros((1,), dtype=torch.uint32, device=dev)
    d_sentinel = torch.zeros((4,), dtype=torch.int32, device=dev)

    pdl_stream = torch.cuda.Stream(device=dev)
    d_live_ptr = make_ptr(cutlass.Int32, int(d_live.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)
    d_next_ptr = make_ptr(cutlass.Int32, int(d_next.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)
    d_scratch_ptr = make_ptr(cutlass.Uint32, int(d_scratch.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)
    out_ptr = make_ptr(cutlass.BFloat16, int(out_live.data_ptr()), cute.AddressSpace.gmem, assumed_align=16)
    d_sentinel_ptr = make_ptr(cutlass.Int32, int(d_sentinel.data_ptr()), cute.AddressSpace.gmem, assumed_align=16)

    def prep_case(stale: int, new_count: int):
        expected = min(max(new_count, 0), bucket)
        x_in.copy_(x_clean)
        if expected < bucket:
            x_in[expected:].fill_(float("nan"))
        out_live.view(torch.uint16).fill_(canary_u16)
        d_live.fill_(stale)
        d_next.fill_(new_count)
        d_scratch.zero_()
        d_sentinel.zero_()

    def launch_chain():
        stream = current_cuda_stream()
        producer(d_live_ptr, d_next_ptr, d_scratch_ptr, cutlass.Int32(delay_iters), stream)
        p_live.launch(x_in, w, None, None, None, None, out_live, d_live, scalars=(bucket,))
        consumer(
            d_live_ptr,
            out_ptr,
            d_sentinel_ptr,
            cutlass.Int32(bucket),
            cutlass.Int32(width),
            cutlass.Int32(sentinel_magic),
            stream,
        )

    def verify_case(new_count: int):
        expected = min(max(new_count, 0), bucket)
        assert int(d_scratch[0].item()) != 0
        assert int(d_live[0].item()) == new_count
        if expected > 0:
            out_ref[:expected].fill_(float("nan"))
            p_exact.launch(x_clean[:expected], w, None, None, None, None, out_ref[:expected], scalars=(expected,))
            torch.cuda.synchronize()
            _assert_bits_equal(out_live[:expected], out_ref[:expected])
            assert torch.isfinite(out_live[:expected]).all()
            assert torch.count_nonzero(out_live[:expected]) > 0
            exp_row0_word = int(out_ref[0, 0, :2].view(torch.int32).item())
            exp_last_word = int(out_ref[expected - 1, 0, :2].view(torch.int32).item())
        else:
            exp_row0_word = 0
            exp_last_word = 0
        if expected < bucket:
            assert (out_live[expected:bucket].view(torch.uint16) == canary_u16).all()
        assert int(d_sentinel[0].item()) == sentinel_magic
        assert int(d_sentinel[1].item()) == expected
        assert int(d_sentinel[2].item()) == exp_row0_word
        assert int(d_sentinel[3].item()) == exp_last_word

    pdl_cases = [
        (2, 5),    # stale smaller -> larger count
        (12, 3),   # stale larger -> smaller count (rows 3..12 must NOT see stale 12)
        (8, 0),    # stale non-zero -> 0 (all RMSNorm CTAs exit early, chain still completes)
        (0, 16),   # stale 0 -> full bucket
        (16, 1),   # full bucket -> single row
        (3, 21),   # clamp > bucket
    ]

    # Warm up driver launch paths so producer -> p_live -> consumer submit back-to-back on GPU.
    with torch.cuda.stream(pdl_stream):
        prep_case(bucket, bucket)
        launch_chain()
    pdl_stream.synchronize()

    # 1. Eager non-default CUDA stream execution.
    for stale, new_count in pdl_cases:
        with torch.cuda.stream(pdl_stream):
            prep_case(stale, new_count)
            launch_chain()
        pdl_stream.synchronize()
        verify_case(new_count)

    # 2. Frozen CUDA graph capture and replay across all (stale, new_count) mutations.
    with kernel_resolution_guard(f"hy4_rmsnorm_{width}_pdl_graph"):
        with torch.cuda.stream(pdl_stream):
            prep_case(bucket, bucket)
            launch_chain()
            pdl_stream.synchronize()
            g_cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cap, stream=pdl_stream):
                launch_chain()
            pdl_stream.synchronize()
            for stale, new_count in pdl_cases:
                prep_case(stale, new_count)
                before = _gpu_alloc_count()
                g_cap.replay()
                after = _gpu_alloc_count()
                pdl_stream.synchronize()
                assert after == before
                verify_case(new_count)
