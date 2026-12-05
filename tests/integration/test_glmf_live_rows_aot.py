"""CPU-only AOT ABI & offline export tests for zero-waste ``live_rows`` GLM 5.3 Flash programs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]


def _run_py(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_glmf_live_rows_aot_export_and_backwards_compat(tmp_path: Path, arch: str):
    """Offline AOT export validates both ``live_rows=False`` preservation and ``live_rows=True`` ABI."""
    code = f"""
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import GLM53_FLASH, validate_exported_header
from b12x.integration.cuteafd.context_split import compile_scored_index_topk_aot
from b12x.integration.cuteafd.dsv4_mhc import compile_dsv4_mhc_post_aot, compile_dsv4_mhc_pre_aot
from b12x.integration.cuteafd.glmf import (
    compile_glmf_add_aot,
    compile_glmf_expert_input_quant_aot,
    compile_glmf_head_aot,
    compile_glmf_index_expand_aot,
    compile_glmf_kda_aot,
    compile_glmf_router_scores_aot,
    mhc_geometry,
)
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
from b12x.integration.cuteafd.glmf_split import (
    compile_glmf_fp8_linear_aot,
    compile_glmf_projected_index_c_aot,
    compile_glmf_stage_aot,
)
from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot
from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

describe_target({arch!r})
assert not torch.cuda.is_initialized()

g = GLM53_FLASH
mg = mhc_geometry(g)
cases = [
    ("mhc_pre", lambda live: compile_dsv4_mhc_pre_aot(mg, live_rows=live)),
    ("mhc_post", lambda live: compile_dsv4_mhc_post_aot(mg, live_rows=live)),
    ("head", lambda live: compile_glmf_head_aot(g, live_rows=live)),
    ("add", lambda live: compile_glmf_add_aot(g, live_rows=live)),
    ("router_scores", lambda live: compile_glmf_router_scores_aot(g, live_rows=live)),
    ("expert_input_quant", lambda live: compile_glmf_expert_input_quant_aot(g, live_rows=live)),
    ("index_expand", lambda live: compile_glmf_index_expand_aot(g, live_rows=live)),
    ("kda_w8", lambda live: compile_glmf_kda_aot(g, max_rows=64, fp8_only="decode", live_rows=live)),
    ("sparse_mla", lambda live: compile_glm_sparse_mla_aot(g, route="decode", max_rows=64, name="glmf_sparse_mla", live_rows=live)),
    ("stage_rank_norm", lambda live: compile_glmf_stage_aot(g, stage="rank_norm", max_rows=64, live_rows=live)),
    ("stage_swiglu", lambda live: compile_glmf_stage_aot(g, stage="swiglu", max_rows=64, inter=2048, live_rows=live)),
    ("projected_index_c", lambda live: compile_glmf_projected_index_c_aot(g, max_rows=64, live_rows=live)),
    ("fp8_linear", lambda live: compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=64, decode=True, live_rows=live)),
    ("trellis_k8_fused", lambda live: compile_trellis_linear_fused_aot(input_features=4096, output_features=4096, bits=8, codebook="mul1", sharded_side=1, max_rows=64, live_rows=live)),
    ("trellis_input", lambda live: compile_trellis_input_aot(features=4096, max_rows=64, live_rows=live)),
    ("scored_index_topk", lambda live: compile_scored_index_topk_aot(g, max_rows=64, max_pages=512, mode="decode", live_rows=live)),
]

out_dir = Path({str(tmp_path)!r}) / {arch!r}
out_dir.mkdir(parents=True, exist_ok=True)

for label, build in cases:
    base = build(False)
    live = build(True)
    # 1. Backwards compatibility: base program has no live_rows operand or geometry flag.
    assert "live_rows_ptr" not in [o.name for o in base.operands], label
    assert not base.geometry.get("live_rows"), label
    # 2. Live program appends live_rows_ptr as trailing operand, preserves all scalars & base operands.
    assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
    assert live.operands[-1].role == "in" and live.operands[-1].align == 4, label
    assert live.scalars == base.scalars, label
    assert live.geometry.get("live_rows") is True, label
    # 3. Export + validate C header for live program.
    sym = f"{{label}}_live"
    live.export_to_c(str(out_dir), sym, sym)
    meta = validate_exported_header(live, out_dir / f"{{sym}}.h", sym)
    assert meta["symbol"] == sym or (out_dir / f"{{sym}}.o").exists(), label

# 4. Prefill entry points reject live_rows=True cleanly.
for bad in (
    lambda: compile_glm_sparse_mla_aot(g, route="prefill", max_rows=4096, live_rows=True),
    lambda: compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=4096, decode=False, live_rows=True),
    lambda: compile_scored_index_topk_aot(g, max_rows=64, max_pages=512, mode="prefill", live_rows=True),
):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("prefill program did not reject live_rows=True")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


def test_live_rows_ptr_subclass_and_callsite_signatures():
    """Audit every subclass overriding a ``live_rows_ptr`` method and inspect key callees."""
    import ast
    import inspect

    # Top-level prefill-only AOT entry-point wrappers whose __call__ IS the exported C ABI
    # (never called polymorphically with live_rows_ptr).
    allowed_abi_overrides = {
        ("b12x/integration/cuteafd/glmf.py", "_KdaFp8Prefill", "__call__"),
        ("b12x/integration/cuteafd/glmf.py", "_KdaW8Prefill", "__call__"),
    }

    # Build module-qualified class table across all of b12x/ so identically named classes
    # in unrelated modules (e.g. glm_attention._Output vs trellis_transform._Output) never collide.
    def mod_name(path: Path) -> str:
        rel = path.relative_to(ROOT).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        return ".".join(parts)

    classes: dict[tuple[str, str], tuple[str, list[tuple[str, str]], dict[str, tuple[int, bool]]]] = {}
    for py in sorted((ROOT / "b12x").rglob("*.py")):
        rel = py.relative_to(ROOT).as_posix()
        mod = mod_name(py)
        tree = ast.parse(py.read_text(), filename=rel)
        imports: dict[str, tuple[str, str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    pkg_parts = mod.split(".")[:-node.level]
                    base_mod = ".".join(pkg_parts + ([node.module] if node.module else []))
                else:
                    base_mod = node.module or ""
                for alias in node.names:
                    local = alias.asname or alias.name
                    imports[local] = (base_mod, alias.name)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            resolved_bases: list[tuple[str, str]] = []
            for base in node.bases:
                if isinstance(base, ast.Name):
                    resolved_bases.append(imports.get(base.id, (mod, base.id)))
            methods: dict[str, tuple[int, bool]] = {}
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    params = [a.arg for a in item.args.posonlyargs + item.args.args + item.args.kwonlyargs]
                    has_live = ("live_rows_ptr" in params) or (item.args.kwarg is not None)
                    methods[item.name] = (item.lineno, has_live)
            classes[(mod, node.name)] = (rel, resolved_bases, methods)

    def inherited_live_methods(key: tuple[str, str], seen: set[tuple[str, str]] | None = None) -> dict[str, tuple[str, str, int]]:
        if seen is None:
            seen = set()
        if key in seen or key not in classes:
            return {}
        seen.add(key)
        rel, bases, methods = classes[key]
        out: dict[str, tuple[str, str, int]] = {}
        for base_key in bases:
            out.update(inherited_live_methods(base_key, seen))
        for mname, (ln, has_live) in methods.items():
            if has_live:
                out[mname] = (rel, key[1], ln)
        return out

    mismatches = []
    for key, (rel, bases, methods) in sorted(classes.items()):
        parent_live: dict[str, tuple[str, str, int]] = {}
        for base_key in bases:
            parent_live.update(inherited_live_methods(base_key))
        for mname, (prel, pcls, pln) in sorted(parent_live.items()):
            if mname in methods:
                mln, has_live = methods[mname]
                if not has_live and (rel, key[1], mname) not in allowed_abi_overrides:
                    mismatches.append(
                        f"{rel}:{mln} {key[1]}.{mname} drops live_rows_ptr inherited from {prel}:{pln} {pcls}.{mname}"
                    )
    assert not mismatches, "Subclass live_rows_ptr signature mismatches:\n" + "\n".join(mismatches)

    # Runtime inspect.signature check on all polymorphic callees passed live_rows_ptr=...
    from b12x.gemm.bf16_gemv._skinny import (
        RoutedBf16Projection,
        RowTiledBf16Projection,
        RowTiledSkinnyBf16Gemv,
        SkinnyBf16Gemv,
        TmaBf16Projection,
    )
    from b12x.integration.cuteafd._fp8_gemv_nc import NcMmaFp8Gemv
    from b12x.integration.cuteafd._fp8_weights import Fp8Projection, MmaFp8Gemv, TmaFp8Gemm
    from b12x.integration.cuteafd._glm_kernels import BatchedBf16Gemm, BatchedFp8Gemm, GlmRankNormPackKV, GlmSwiGLU
    from b12x.integration.cuteafd._glmf_kernels import GlmfKdaConv, GlmfKdaConvRows, GlmfKdaConvState
    from b12x.integration.cuteafd.glmf import _ExpandedW8Run, _Fp8Switch, _Kda, _W8Run
    from b12x.integration.cuteafd.kimi_split import (
        _KdaCore,
        _KdaCoreProjected,
        _NoAuxProjection,
        _NoProjection,
        _ProjectedKdaCore,
    )

    callees = [
        (GlmfKdaConv, "__call__"),
        (GlmfKdaConv, "kernel"),
        (GlmfKdaConvRows, "__call__"),
        (GlmfKdaConvRows, "kernel"),
        (GlmfKdaConvState, "__call__"),
        (GlmfKdaConvState, "kernel"),
        (_Fp8Switch, "run"),
        (_Fp8Switch, "__call__"),
        (_W8Run, "run"),
        (_ExpandedW8Run, "run"),
        (_Kda, "body"),
        (_NoProjection, "run"),
        (_NoAuxProjection, "__call__"),
        (_KdaCore, "__call__"),
        (_KdaCoreProjected, "__call__"),
        (_ProjectedKdaCore, "__call__"),
        (Fp8Projection, "__call__"),
        (MmaFp8Gemv, "__call__"),
        (NcMmaFp8Gemv, "__call__"),
        (TmaFp8Gemm, "__call__"),
        (SkinnyBf16Gemv, "__call__"),
        (RowTiledSkinnyBf16Gemv, "__call__"),
        (TmaBf16Projection, "__call__"),
        (RowTiledBf16Projection, "__call__"),
        (RoutedBf16Projection, "__call__"),
        (BatchedBf16Gemm, "__call__"),
        (BatchedFp8Gemm, "__call__"),
        (GlmRankNormPackKV, "__call__"),
        (GlmSwiGLU, "__call__"),
    ]
    for cls, method in callees:
        sig = inspect.signature(getattr(cls, method))
        assert "live_rows_ptr" in sig.parameters, f"{cls.__name__}.{method} missing live_rows_ptr"
        assert sig.parameters["live_rows_ptr"].default is None, (
            f"{cls.__name__}.{method} live_rows_ptr must default to None"
        )


def test_glmf_prefill_kda_aot_compiles_with_live_rows_callees(tmp_path: Path):
    """Prefill max_rows=4096 KDA variants (prefill_expanded=False/True) compile cleanly on CPU."""
    code = """
from dataclasses import replace
import cutlass
import cutlass.cute as cute
import torch
from b12x._lib.aot_target import describe_target
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.integration.cuteafd._common import GLM53_FLASH
from b12x.integration.cuteafd._glmf_kernels import GlmfKdaConvRows
from b12x.integration.cuteafd.glmf import _ExpandedW8Run, _w8, compile_glmf_kda_aot
from b12x.integration.cuteafd.glmf_split import (
    compile_glmf_kda_core_aot,
    compile_glmf_projected_kda_aot,
)

describe_target("sm120")
assert not torch.cuda.is_initialized()

g = GLM53_FLASH
g_half = replace(
    g,
    heads=g.heads // 2,
    kda_heads=g.kda_heads // 2,
    dense_inter=g.dense_inter // 2,
    moe_inter=g.moe_inter // 2,
)

prefill_cases = [
    ("kda_fp8_prefill_m4096", lambda: compile_glmf_kda_aot(g, max_rows=4096, fp8="prefill")),
    ("kda_w8_prefill_m4096", lambda: compile_glmf_kda_aot(g, max_rows=4096, fp8_only="prefill", prefill_expanded=False)),
    ("kda2_w8_expanded_m4096", lambda: compile_glmf_kda_aot(g_half, max_rows=4096, fp8_only="prefill", prefill_expanded=True)),
    ("kda_core_prefill_m4096", lambda: compile_glmf_kda_core_aot(g, max_rows=4096, decode=False)),
    ("kda_projected_prefill_m4096", lambda: compile_glmf_projected_kda_aot(g, max_rows=4096, decode=False)),
]
for label, build in prefill_cases:
    prog = build()
    assert "live_rows_ptr" not in [o.name for o in prog.operands], label
    assert not prog.geometry.get("live_rows"), label

# GlmfKdaConvRows compiles cleanly for both live_rows_ptr=None and non-None live_rows_ptr.
conv_rows = GlmfKdaConvRows(channels=3 * g.kda_width, proj_width=g.kda_in_width)
p_bf16 = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
p_f32 = make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
p_i32 = make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
p_u32 = make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
stream = current_cuda_stream()
cute.compile(conv_rows, p_bf16, p_f32, p_bf16, p_i32, p_i32, p_bf16, cutlass.Int32(4096), stream, None)
cute.compile(conv_rows, p_bf16, p_f32, p_bf16, p_i32, p_i32, p_bf16, cutlass.Int32(4096), stream, p_u32)

# Prefill-only _ExpandedW8Run.run fails closed if given a non-None live_rows_ptr.
proj = _w8(4096, 4096, 4096, row_scales=True, prefill_mask=2)
exp = _ExpandedW8Run(proj, 4096, 4096)
p_fp8 = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16)
try:
    cute.compile(
        exp.run, p_bf16, p_bf16, p_fp8, p_f32, p_bf16,
        cutlass.Int32(4096), cutlass.Int32(0), cutlass.Int64(0), stream, p_u32,
    )
except ValueError as exc:
    assert "live_rows_ptr" in str(exc)
else:
    raise AssertionError("_ExpandedW8Run.run did not reject non-None live_rows_ptr")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")
