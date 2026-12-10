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
from b12x.integration.cuteafd._common import GLM53_FLASH, exportable_compilation, validate_exported_header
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
    # Exporting needs the IR, which an object-cache hit does not carry.
    with exportable_compilation():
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


def test_export_of_object_cache_hit_names_exportable_compilation(tmp_path: Path):
    """A cached program has no IR; export says so instead of CuTe's "custom op 'None'"."""
    from types import SimpleNamespace

    from b12x.integration.cuteafd._common import AotProgram

    def unreachable(*_args):
        raise AssertionError("export reached CuTe")

    cached = AotProgram(name="cached", compiled=SimpleNamespace(ir_module=None, export_to_c=unreachable),
                        operands=(), scalars=())
    with pytest.raises(RuntimeError, match="no IR to export.*exportable_compilation"):
        cached.export_to_c(str(tmp_path), "cached", "cached")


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
    from b12x.gemm.bf16_gemv._prefill import Bf16PrefillKernel
    from b12x.gemm.bf16_gemv._skinny import (
        RoutedBf16Projection,
        RowTiledBf16Projection,
        RowTiledSkinnyBf16Gemv,
        SkinnyBf16Gemv,
        TmaBf16Projection,
    )
    from b12x.gemm.trellis_linear._fused_k8 import FusedK8TrellisDecode
    from b12x.integration.cuteafd._fp8_gemv_nc import NcMmaFp8Gemv
    from b12x.integration.cuteafd._fp8_weights import (
        Fp8Projection,
        MmaFp8Gemv,
        RoutedFp8Projection,
        TmaFp8Gemm,
    )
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
        (RoutedFp8Projection, "__call__"),
        (MmaFp8Gemv, "__call__"),
        (NcMmaFp8Gemv, "__call__"),
        (TmaFp8Gemm, "__call__"),
        (SkinnyBf16Gemv, "__call__"),
        (RowTiledSkinnyBf16Gemv, "__call__"),
        (Bf16PrefillKernel, "__call__"),
        (TmaBf16Projection, "__call__"),
        (RowTiledBf16Projection, "__call__"),
        (RoutedBf16Projection, "__call__"),
        (FusedK8TrellisDecode, "__call__"),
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


def test_fp8_switch_and_projection_live_boundary_aot_and_dedup(tmp_path: Path):
    """CPU-only verification of _Fp8Switch, Fp8Projection, and RoutedBf16Projection live dispatch.

    Verifies:
    1. All FP8-switch live programs (glmf_ffn fp8=True, glmf_o fp8=True, glmf_fp8_linear decode=True,
       glmf_router_scores) compile and export cleanly on CPU for SM120.
    2. Single-call-site live dispatch emits zero duplicate GPU kernels vs exact-row programs.
    3. All host boundary regimes (limit=0, limit==rows, limit>rows, 0<limit<rows) select the exact
       expected guarded kernel launches without dropping exact-row precision.
    """
    code = f"""
import subprocess
from pathlib import Path
import cutlass
import cutlass.cute as cute
import torch
from b12x._lib.aot_target import describe_target
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.integration.cuteafd._common import GLM53_FLASH, exportable_compilation, validate_exported_header
from b12x.integration.cuteafd._fp8_weights import Fp8Projection, RoutedFp8Projection
from b12x.integration.cuteafd.glmf import (
    _Fp8Switch,
    _GlmfFfnFp8,
    _GlmfFfnFp8Live,
    _Kda,
    compile_glmf_ffn_aot,
    compile_glmf_o_aot,
    compile_glmf_router_scores_aot,
)
from b12x.integration.cuteafd.glmf_split import _Fp8Linear, _Fp8LinearLive, compile_glmf_fp8_linear_aot

describe_target("sm120")
assert not torch.cuda.is_initialized()

out_dir = Path({str(tmp_path)!r})
g = GLM53_FLASH

# 1. Export & validate C headers for FP8-switch and routed-BF16 live AOT programs (including wide max_rows=96).
with exportable_compilation():
    for label, build in (
        ("glmf_ffn_fp8_i2048", lambda live: compile_glmf_ffn_aot(g, inter=2048, max_rows=64, fp8=True, live_rows=live)),
        ("glmf_ffn_w8_i2048", lambda live: compile_glmf_ffn_aot(g, inter=2048, max_rows=64, fp8_only="decode", live_rows=live)),
        ("glmf_o_fp8", lambda live: compile_glmf_o_aot(g, max_rows=64, fp8=True, live_rows=live)),
        ("glmf_fp8_linear_4096", lambda live: compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=64, decode=True, live_rows=live)),
        ("glmf_fp8_linear_w96", lambda live: compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=96, decode=True, live_rows=live)),
        ("glmf_router_scores", lambda live: compile_glmf_router_scores_aot(g, live_rows=live)),
    ):
        base = build(False)
        live = build(True)
        assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
        assert live.scalars == base.scalars, label
        sym = f"{{label}}_live"
        live.export_to_c(str(out_dir), sym, sym)
        validate_exported_header(live, out_dir / f"{{sym}}.h", sym)

# 2. Verify zero duplicate GPU kernels in cubin for _Fp8Switch and Fp8Projection live programs.
stream = current_cuda_stream()
p_bf16 = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
p_fp8 = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16)
p_f32 = make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
p_u8 = make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
p_u32 = make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)

def count_kernels(dump_dir: Path) -> tuple[int, int]:
    kernels = 0
    max_spill = 0
    for f in sorted(dump_dir.glob("*.cubin")):
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(f)], text=True)
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                kernels += 1
            elif s.startswith("REG:"):
                for tok in s.split():
                    if tok.startswith("STACK:") or tok.startswith("LOCAL:"):
                        max_spill = max(max_spill, int(tok.split(":")[1]))
    return kernels, max_spill

with exportable_compilation():
    lin = _Fp8Linear(4096, 4096, 64, True)
    d_exact = out_dir / "lin_exact"; d_exact.mkdir()
    d_live = out_dir / "lin_live"; d_live.mkdir()
    cute.compile(lin, p_bf16, p_u8, p_f32, p_bf16, p_u8, cutlass.Int32(64), cutlass.Int32(64), stream,
                 options=f"--keep-cubin --dump-dir={{d_exact}}")
    cute.compile(_Fp8LinearLive(lin), p_bf16, p_u8, p_f32, p_bf16, p_u8, p_u32,
                 cutlass.Int32(64), cutlass.Int32(64), stream,
                 options=f"--keep-cubin --dump-dir={{d_live}}")
    k_exact, s_exact = count_kernels(d_exact)
    k_live, s_live = count_kernels(d_live)
    assert k_live == k_exact, f"duplicate kernels in Fp8Projection live: {{k_live}} vs {{k_exact}}"
    assert s_exact == 0 and s_live == 0, f"spills detected: exact={{s_exact}}, live={{s_live}}"

    ffn = _GlmfFfnFp8(g, 2048, True, 64)
    d_f_exact = out_dir / "ffn_exact"; d_f_exact.mkdir()
    d_f_live = out_dir / "ffn_live"; d_f_live.mkdir()
    cute.compile(ffn, p_bf16, p_bf16, p_fp8, p_f32, p_bf16, p_fp8, p_f32, p_bf16, p_u8,
                 cutlass.Int32(64), cutlass.Int32(64), stream,
                 options=f"--keep-cubin --dump-dir={{d_f_exact}}")
    cute.compile(_GlmfFfnFp8Live(ffn), p_bf16, p_bf16, p_fp8, p_f32, p_bf16, p_fp8, p_f32, p_bf16, p_u8,
                 p_u32, cutlass.Int32(64), cutlass.Int32(64), stream,
                 options=f"--keep-cubin --dump-dir={{d_f_live}}")
    kf_exact, sf_exact = count_kernels(d_f_exact)
    kf_live, sf_live = count_kernels(d_f_live)
    assert kf_live <= kf_exact, f"duplicate kernels in _Fp8Switch live: {{kf_live}} vs {{kf_exact}}"
    assert sf_exact == 0 and sf_live == 0, f"spills detected: exact={{sf_exact}}, live={{sf_live}}"

    # 3. Also confirm _Fp8Switch, Fp8Projection, RoutedFp8Projection compile directly with live_rows_ptr,
    #    and _Kda chunked prefill route fails closed with ValueError if passed a non-None live_rows_ptr.
    sw = _Fp8Switch(4096, 4096, fp8=True)
    cute.compile(sw, p_bf16, p_bf16, p_fp8, p_f32, p_bf16, cutlass.Int32(32), cutlass.Int32(16), stream, p_u32)
    rf = RoutedFp8Projection(4096, 4096)
    cute.compile(rf, p_bf16, p_bf16, p_fp8, p_f32, p_bf16, cutlass.Int32(96), stream, p_u32)
    kda_chunked = _Kda(g, 256)
    assert kda_chunked.chunked is not None
    p_i32 = make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    try:
        cute.compile(
            kda_chunked, p_bf16, p_bf16, p_bf16, p_f32, p_f32, p_f32, p_bf16, p_bf16,
            p_bf16, p_f32, p_i32, p_i32, p_bf16, p_u8, cutlass.Int32(256), stream, p_u32,
        )
    except ValueError as exc:
        assert "live_rows_ptr" in str(exc)
    else:
        raise AssertionError("_Kda chunked prefill did not reject non-None live_rows_ptr")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_nc_mma_fp8_gemv_live_rows_bitwise_and_graph():
    """GPU oracle: NcMmaFp8Gemv live_rows gating matches exact-row output bit-for-bit."""
    import cutlass
    import cutlass.cute as cute
    import torch
    from b12x._lib.utils import current_cuda_stream, make_ptr
    from b12x.integration.cuteafd._fp8_gemv_nc import NcMmaFp8Gemv

    dev = torch.device("cuda")
    stream = current_cuda_stream()
    g_rng = torch.Generator(device=dev).manual_seed(1234)
    p_u32_null = make_ptr(cutlass.Uint32, 0, cute.AddressSpace.gmem, assumed_align=4)

    for n, k, warps, groups, tiles in (
        (4096, 16384, 4, 2, 2),
        (16384, 1536, 2, 1, 4),
    ):
        gemv = NcMmaFp8Gemv(n, k, max_rows=64, warps=warps, groups=groups, cta_tiles=tiles)
        x_full = torch.randn((64, k), dtype=torch.bfloat16, device=dev, generator=g_rng) * 0.25
        w_f32 = torch.randn((n, k), dtype=torch.float32, device=dev, generator=g_rng) * 0.5
        w_fp8 = w_f32.to(torch.float8_e4m3fn)
        scale = (torch.rand((n // 128, k // 128), dtype=torch.float32, device=dev, generator=g_rng) + 0.25)

        out_ref = torch.empty((64, n), dtype=torch.bfloat16, device=dev)
        out_live = torch.empty((64, n), dtype=torch.bfloat16, device=dev)
        d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

        px = make_ptr(cutlass.BFloat16, x_full.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        pw = make_ptr(cutlass.Float8E4M3FN, w_fp8.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        ps = make_ptr(cutlass.Float32, scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        po_ref = make_ptr(cutlass.BFloat16, out_ref.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        po_live = make_ptr(cutlass.BFloat16, out_live.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        pl = make_ptr(cutlass.Uint32, d_live.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)

        fn_exact = cute.compile(gemv, px, pw, ps, po_ref, cutlass.Int32(64), stream, None)
        fn_live = cute.compile(gemv, px, pw, ps, po_live, cutlass.Int32(64), stream, pl)

        for bucket_rows, live_counts in (
            (32, (0, 1, 8, 16, 17, 32)),
            (64, (0, 1, 8, 16, 17, 32, 33, 64)),
        ):
            # Capture one CUDA graph for this bucket and replay every live count.
            d_live.fill_(bucket_rows)
            fn_live(px, pw, ps, po_live, cutlass.Int32(bucket_rows), current_cuda_stream(), pl)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn_live(px, pw, ps, po_live, cutlass.Int32(bucket_rows), current_cuda_stream(), pl)

            for live in live_counts:
                out_live.fill_(float("nan"))
                d_live.fill_(live)
                graph.replay()
                torch.cuda.synchronize()
                if live > 0:
                    out_ref.fill_(float("nan"))
                    fn_exact(px, pw, ps, po_ref, cutlass.Int32(live), stream, None)
                    torch.cuda.synchronize()
                    assert torch.equal(
                        out_live[:live].view(torch.uint16),
                        out_ref[:live].view(torch.uint16),
                    ), f"NcMmaFp8Gemv mismatch n={n} k={k} bucket={bucket_rows} live={live}"
                    assert torch.isfinite(out_live[:live]).all()
                    assert torch.count_nonzero(out_live[:live]) > 0
                if live < 64:
                    assert torch.isnan(out_live[live:]).all(), (
                        f"NcMmaFp8Gemv overwrote tail n={n} k={k} bucket={bucket_rows} live={live}"
                    )

            # Null live_rows_ptr falls back cleanly to bucket_rows.
            out_live.fill_(float("nan"))
            out_ref.fill_(float("nan"))
            fn_live(px, pw, ps, po_live, cutlass.Int32(bucket_rows), stream, p_u32_null)
            fn_exact(px, pw, ps, po_ref, cutlass.Int32(bucket_rows), stream, None)
            torch.cuda.synchronize()
            assert torch.equal(
                out_live[:bucket_rows].view(torch.uint16),
                out_ref[:bucket_rows].view(torch.uint16),
            )


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_fused_k8_live_rows_bitwise_all_smem_paths():
    """GPU oracle: FusedK8TrellisDecode live_rows subgroup gating matches exact rows bit-for-bit."""
    import torch
    from b12x.gemm.trellis_linear._fused_k8 import fused_scratch_bytes
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot

    dev = torch.device("cuda")
    g_rng = torch.Generator(device=dev).manual_seed(5678)
    cta_limit = 256

    # Cover all three multiply_rot_smem compute paths:
    # (4096, 4096): n16_per_warp=1 (active=2,4)
    # (4096, 12288): n16_per_warp=2 active<=2 (rows=32) + n16_per_warp=1 active=3,4 (rows=48,64)
    # (1024, 65664): vocab head n16_per_warp=2 active=3,4 (rows=48,64)
    for k, n, buckets in (
        (4096, 4096, ((32, (0, 1, 8, 16, 17, 32)), (64, (0, 1, 8, 16, 17, 32, 48, 64)))),
        (4096, 12288, ((32, (0, 1, 8, 16, 17, 32)), (48, (0, 1, 16, 17, 32, 33, 48)), (64, (0, 1, 8, 16, 17, 32, 48, 64)))),
        (1024, 65664, ((48, (0, 1, 16, 17, 32, 33, 48)), (64, (0, 1, 8, 16, 17, 32, 48, 64)))),
    ):
        prog_exact = compile_trellis_linear_fused_aot(
            input_features=k, output_features=n, bits=8, codebook="mul1",
            sharded_side=1, max_rows=64, live_rows=False,
        )
        prog_live = compile_trellis_linear_fused_aot(
            input_features=k, output_features=n, bits=8, codebook="mul1",
            sharded_side=1, max_rows=64, live_rows=True,
        )
        x = torch.randn((64, k), dtype=torch.bfloat16, device=dev, generator=g_rng) * 0.25
        payload = torch.randint(0, 256, (k * n,), dtype=torch.uint8, device=dev, generator=g_rng)
        suh = torch.where(torch.rand((k,), device=dev, generator=g_rng) > 0.5, 1.0, -1.0).to(torch.float16)
        svh = torch.where(torch.rand((n,), device=dev, generator=g_rng) > 0.5, 1.0, -1.0).to(torch.float16)
        scratch = torch.empty((fused_scratch_bytes(64, k, n),), dtype=torch.uint8, device=dev)
        out_ref = torch.empty((64, n), dtype=torch.bfloat16, device=dev)
        out_live = torch.empty((64, n), dtype=torch.bfloat16, device=dev)
        d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

        for bucket_rows, live_counts in buckets:
            d_live.fill_(bucket_rows)
            prog_live.launch(x, payload, suh, svh, scratch, out_live, d_live, scalars=(bucket_rows, cta_limit))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                prog_live.launch(x, payload, suh, svh, scratch, out_live, d_live, scalars=(bucket_rows, cta_limit))

            for live in live_counts:
                out_live.fill_(float("nan"))
                d_live.fill_(live)
                graph.replay()
                torch.cuda.synchronize()
                if live > 0:
                    out_ref.fill_(float("nan"))
                    prog_exact.launch(x, payload, suh, svh, scratch, out_ref, scalars=(live, cta_limit))
                    torch.cuda.synchronize()
                    assert torch.equal(
                        out_live[:live].view(torch.uint16),
                        out_ref[:live].view(torch.uint16),
                    ), f"FusedK8 mismatch k={k} n={n} bucket={bucket_rows} live={live}"
                    assert torch.isfinite(out_live[:live]).all()
                    assert torch.count_nonzero(out_live[:live]) > 0
                if live < 64:
                    assert torch.isnan(out_live[live:]).all(), (
                        f"FusedK8 overwrote tail k={k} n={n} bucket={bucket_rows} live={live}"
                    )


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_fp8_switch_and_fp8_projection_live_rows_boundaries():
    """GPU oracle: _Fp8Switch, Fp8Projection, and RoutedBf16Projection preserve exact-row precision across boundaries."""
    import cutlass.cute as cute
    import torch
    from b12x._lib.utils import current_cuda_stream, make_ptr
    from b12x.integration.cuteafd._common import GLM53_FLASH
    from b12x.integration.cuteafd.glmf import compile_glmf_ffn_aot, compile_glmf_router_scores_aot
    from b12x.integration.cuteafd.glmf_split import compile_glmf_fp8_linear_aot

    def _launch_with_null_live(prog, *tensors, scalars):
        stream = current_cuda_stream()
        ptrs = [
            make_ptr(op.cute_dtype, 0 if t is None else int(t.data_ptr()), cute.AddressSpace.gmem, assumed_align=op.align)
            for op, t in zip(prog.operands, tensors)
        ]
        vals = [s.value(v) for s, v in zip(prog.scalars, scalars)]
        prog.compiled(*ptrs, *vals, stream)

    dev = torch.device("cuda")
    g_rng = torch.Generator(device=dev).manual_seed(9012)
    g = GLM53_FLASH
    h, inter = g.hidden, 2048

    # 1. _Fp8Switch via glmf_ffn (fp8=True): BF16 copy vs distinct E4M3 copy so precision path is observable.
    ffn_exact = compile_glmf_ffn_aot(g, inter=inter, max_rows=64, fp8=True, live_rows=False)
    ffn_live = compile_glmf_ffn_aot(g, inter=inter, max_rows=64, fp8=True, live_rows=True)

    x = torch.randn((64, h), dtype=torch.bfloat16, device=dev, generator=g_rng) * 0.2
    w_gu_bf16 = torch.randn((2 * inter, h), dtype=torch.bfloat16, device=dev, generator=g_rng) * 0.1
    w_gu_fp8 = (w_gu_bf16.float() * 1.35).to(torch.float8_e4m3fn)
    s_gu = torch.full((2 * inter // 128, h // 128), 0.75, dtype=torch.float32, device=dev)
    w_dn_bf16 = torch.randn((h, inter), dtype=torch.bfloat16, device=dev, generator=g_rng) * 0.1
    w_dn_fp8 = (w_dn_bf16.float() * 1.35).to(torch.float8_e4m3fn)
    s_dn = torch.full((h // 128, inter // 128), 0.75, dtype=torch.float32, device=dev)
    scratch = torch.empty((ffn_exact.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    out_ref = torch.empty((64, h), dtype=torch.bfloat16, device=dev)
    out_bf16_check = torch.empty((64, h), dtype=torch.bfloat16, device=dev)
    out_live = torch.empty((64, h), dtype=torch.bfloat16, device=dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # Confirm FP8 and BF16 exact outputs genuinely differ at rows=12 so tests cannot pass vacuously.
    ffn_exact.launch(x, w_gu_bf16, w_gu_fp8, s_gu, w_dn_bf16, w_dn_fp8, s_dn, out_ref, scratch, scalars=(12, 16))
    ffn_exact.launch(x, w_gu_bf16, w_gu_fp8, s_gu, w_dn_bf16, w_dn_fp8, s_dn, out_bf16_check, scratch, scalars=(12, 0))
    torch.cuda.synchronize()
    assert not torch.equal(out_ref[:12].view(torch.uint16), out_bf16_check[:12].view(torch.uint16))

    # Test all boundary regimes: limit=0, limit==rows (32), limit>rows (64), and 0<limit<rows (16, 24).
    for bucket_rows, fp8_rows, live_counts in (
        (32, 0, (0, 1, 12, 32)),
        (32, 32, (0, 1, 12, 16, 17, 32)),
        (32, 64, (0, 1, 12, 16, 17, 32)),
        (32, 16, (0, 1, 12, 16, 17, 20, 32)),
        (48, 24, (0, 1, 16, 24, 25, 48)),
    ):
        d_live.fill_(bucket_rows)
        ffn_live.launch(
            x, w_gu_bf16, w_gu_fp8, s_gu, w_dn_bf16, w_dn_fp8, s_dn, out_live, scratch, d_live,
            scalars=(bucket_rows, fp8_rows),
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ffn_live.launch(
                x, w_gu_bf16, w_gu_fp8, s_gu, w_dn_bf16, w_dn_fp8, s_dn, out_live, scratch, d_live,
                scalars=(bucket_rows, fp8_rows),
            )
        for live in live_counts:
            out_live.fill_(float("nan"))
            d_live.fill_(live)
            graph.replay()
            torch.cuda.synchronize()
            if live > 0:
                out_ref.fill_(float("nan"))
                ffn_exact.launch(
                    x, w_gu_bf16, w_gu_fp8, s_gu, w_dn_bf16, w_dn_fp8, s_dn, out_ref, scratch,
                    scalars=(live, fp8_rows),
                )
                torch.cuda.synchronize()
                assert torch.equal(
                    out_live[:live].view(torch.uint16),
                    out_ref[:live].view(torch.uint16),
                ), f"_Fp8Switch FFN mismatch bucket={bucket_rows} fp8_rows={fp8_rows} live={live}"
                assert torch.isfinite(out_live[:live]).all()
            if live < 64:
                assert torch.isnan(out_live[live:]).all()

    # NULL live_rows_ptr on crossing bucket (32, 16) falls back cleanly to live=32 (BF16).
    out_live.fill_(float("nan"))
    out_ref.fill_(float("nan"))
    _launch_with_null_live(
        ffn_live, x, w_gu_bf16, w_gu_fp8, s_gu, w_dn_bf16, w_dn_fp8, s_dn, out_live, scratch, None,
        scalars=(32, 16),
    )
    ffn_exact.launch(
        x, w_gu_bf16, w_gu_fp8, s_gu, w_dn_bf16, w_dn_fp8, s_dn, out_ref, scratch, scalars=(32, 16),
    )
    torch.cuda.synchronize()
    assert torch.equal(out_live[:32].view(torch.uint16), out_ref[:32].view(torch.uint16))

    # 2. Fp8Projection via glmf_fp8_linear (decode=True): GEMV vs W8A16 crossing boundary.
    lin_exact = compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=64, decode=True, live_rows=False)
    lin_live = compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=64, decode=True, live_rows=True)
    w_lin = (torch.randn((4096, 4096), dtype=torch.float32, device=dev, generator=g_rng) * 0.4).to(torch.float8_e4m3fn).view(torch.uint8)
    s_lin = torch.rand((4096 // 128, 4096 // 128), dtype=torch.float32, device=dev, generator=g_rng) + 0.25
    lin_scratch = torch.empty((lin_exact.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)

    # Confirm GEMV and W8A16 genuinely differ at rows=12.
    lin_exact.launch(x, w_lin, s_lin, out_ref, lin_scratch, scalars=(12, 16))
    lin_exact.launch(x, w_lin, s_lin, out_bf16_check, lin_scratch, scalars=(12, 0))
    torch.cuda.synchronize()
    assert not torch.equal(out_ref[:12].view(torch.uint16), out_bf16_check[:12].view(torch.uint16))

    for bucket_rows, fp8_rows, live_counts in (
        (32, 0, (0, 1, 12, 32)),
        (32, 32, (0, 1, 12, 32)),
        (32, 64, (0, 1, 12, 32)),
        (32, 16, (0, 1, 12, 16, 17, 20, 32)),
    ):
        d_live.fill_(bucket_rows)
        lin_live.launch(x, w_lin, s_lin, out_live, lin_scratch, d_live, scalars=(bucket_rows, fp8_rows))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            lin_live.launch(x, w_lin, s_lin, out_live, lin_scratch, d_live, scalars=(bucket_rows, fp8_rows))
        for live in live_counts:
            out_live.fill_(float("nan"))
            d_live.fill_(live)
            graph.replay()
            torch.cuda.synchronize()
            if live > 0:
                out_ref.fill_(float("nan"))
                lin_exact.launch(x, w_lin, s_lin, out_ref, lin_scratch, scalars=(live, fp8_rows))
                torch.cuda.synchronize()
                assert torch.equal(
                    out_live[:live].view(torch.uint16),
                    out_ref[:live].view(torch.uint16),
                ), f"Fp8Projection mismatch bucket={bucket_rows} fp8_rows={fp8_rows} live={live}"
            if live < 64:
                assert torch.isnan(out_live[live:]).all()

    # NULL live_rows_ptr on crossing bucket (32, 16) falls back cleanly to live=32 (W8A16).
    out_live.fill_(float("nan"))
    out_ref.fill_(float("nan"))
    _launch_with_null_live(lin_live, x, w_lin, s_lin, out_live, lin_scratch, None, scalars=(32, 16))
    lin_exact.launch(x, w_lin, s_lin, out_ref, lin_scratch, scalars=(32, 16))
    torch.cuda.synchronize()
    assert torch.equal(out_live[:32].view(torch.uint16), out_ref[:32].view(torch.uint16))

    # 3. Wide decode bucket (CuteAFD WIDE_ZERO_WASTE_ROW_BUCKETS: bucket=96, fp8_rows=64).
    lin96_exact = compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=96, decode=True, live_rows=False)
    lin96_live = compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=96, decode=True, live_rows=True)
    x96 = torch.randn((96, h), dtype=torch.bfloat16, device=dev, generator=g_rng) * 0.2
    out96_ref = torch.empty((96, h), dtype=torch.bfloat16, device=dev)
    out96_live = torch.empty((96, h), dtype=torch.bfloat16, device=dev)
    lin96_scratch = torch.empty((lin96_exact.scratch_bytes(96)["scratch"],), dtype=torch.uint8, device=dev)
    d_live.fill_(96)
    lin96_live.launch(x96, w_lin, s_lin, out96_live, lin96_scratch, d_live, scalars=(96, 64))
    torch.cuda.synchronize()
    graph96 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph96):
        lin96_live.launch(x96, w_lin, s_lin, out96_live, lin96_scratch, d_live, scalars=(96, 64))
    for live in (0, 1, 12, 64, 65, 96):
        out96_live.fill_(float("nan"))
        d_live.fill_(live)
        graph96.replay()
        torch.cuda.synchronize()
        if live > 0:
            out96_ref.fill_(float("nan"))
            lin96_exact.launch(x96, w_lin, s_lin, out96_ref, lin96_scratch, scalars=(live, 64))
            torch.cuda.synchronize()
            assert torch.equal(
                out96_live[:live].view(torch.uint16),
                out96_ref[:live].view(torch.uint16),
            ), f"Fp8Projection wide bucket=96 fp8_rows=64 live={live}"
        if live < 96:
            assert torch.isnan(out96_live[live:]).all()

    # 4. RoutedBf16Projection via glmf_router_scores: crossing max_skinny_rows=160 in bucket=192.
    rt_exact = compile_glmf_router_scores_aot(g, live_rows=False)
    rt_live = compile_glmf_router_scores_aot(g, live_rows=True)
    x192 = torch.randn((192, h), dtype=torch.bfloat16, device=dev, generator=g_rng) * 0.2
    w_rt = torch.randn((g.routed_experts, h), dtype=torch.bfloat16, device=dev, generator=g_rng) * 0.1
    rt_ref = torch.empty((192, g.routed_experts), dtype=torch.float32, device=dev)
    rt_out = torch.empty((192, g.routed_experts), dtype=torch.float32, device=dev)
    d_live.fill_(192)
    rt_live.launch(x192, w_rt, rt_out, d_live, scalars=(192,))
    torch.cuda.synchronize()
    graph_rt = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_rt):
        rt_live.launch(x192, w_rt, rt_out, d_live, scalars=(192,))
    for live in (0, 1, 16, 160, 161, 192):
        rt_out.fill_(float("nan"))
        d_live.fill_(live)
        graph_rt.replay()
        torch.cuda.synchronize()
        if live > 0:
            rt_ref.fill_(float("nan"))
            rt_exact.launch(x192, w_rt, rt_ref, scalars=(live,))
            torch.cuda.synchronize()
            assert torch.equal(
                rt_out[:live].view(torch.uint32),
                rt_ref[:live].view(torch.uint32),
            ), f"RoutedBf16Projection router mismatch bucket=192 live={live}"
        if live < 192:
            assert torch.isnan(rt_out[live:]).all()
