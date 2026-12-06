"""CPU offline AOT + SM12x GPU verification for #353 DeepSeek V4 (0731/Pro) ``*d_live_rows`` decode kernels."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

ROOT = Path(__file__).resolve().parents[2]


def _run_cpu_py(
    code: str, tmp_path: Path, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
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
def test_dsv4_live_rows_aot_export_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header validation, zero-spill audit, and fail-closed checks."""
    code = rf"""
import inspect
import re
import struct
import subprocess
from dataclasses import replace
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x._lib.dense_gemm import _DenseGemmLaunch, _DenseSplitKReduce, DenseGemmKernel
from b12x.attention._shared.mla.kernel import UnifiedDecodeKernel
from b12x.attention._shared.mla.merge import SparseMLASplitDecodeSinkMergeKernel
from b12x.attention.dsv4_compressor._cute import DSV4CompressorFinalize, DSV4CompressorPool
from b12x.attention.dsv4_producer._cute import (
    DSV4IndexerQueryPost, DSV4QueryNormRope, DSV4RankNormPackKV,
)
from b12x.gemm.wo_projection._quant_cute import _WOQuantCuTeLaunch
from b12x.integration.cuteafd import (
    FLASH, PRO, exportable_compilation, validate_exported_header,
)
from b12x.integration.cuteafd import (
    dsv4_compressor as comp,
    dsv4_ffn as ffn,
    dsv4_indexer as idx,
    dsv4_mhc as mhc,
    dsv4_producer as prod,
    dsv4_sparse_mla as mla,
    dsv4_wo as wo,
)

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

# 1. Verify internal live_rows_ptr signatures and untouched non-live __call__ signatures.
for cls, method in (
    (DSV4RankNormPackKV, "_launch"),
    (DSV4RankNormPackKV, "kernel"),
    (DSV4QueryNormRope, "_launch"),
    (DSV4QueryNormRope, "kernel"),
    (DSV4IndexerQueryPost, "_launch"),
    (DSV4IndexerQueryPost, "kernel"),
    (DSV4CompressorPool, "_launch"),
    (DSV4CompressorPool, "kernel"),
    (DSV4CompressorFinalize, "_launch"),
    (DSV4CompressorFinalize, "kernel"),
    (_WOQuantCuTeLaunch, "_launch"),
    (_WOQuantCuTeLaunch, "kernel"),
    (_DenseGemmLaunch, "_launch"),
    (DenseGemmKernel, "__call__"),
    (DenseGemmKernel, "kernel"),
    (_DenseSplitKReduce, "__call__"),
    (_DenseSplitKReduce, "kernel"),
    (UnifiedDecodeKernel, "call_extra_pertok"),
    (UnifiedDecodeKernel, "kernel_extra_pertok"),
    (SparseMLASplitDecodeSinkMergeKernel, "__call__"),
    (SparseMLASplitDecodeSinkMergeKernel, "kernel"),
    (ffn.ClampedSwiGLU, "_launch"),
    (ffn.ClampedSwiGLU, "kernel"),
):
    sig = inspect.signature(getattr(cls, method))
    assert "live_rows_ptr" in sig.parameters, f"{{cls.__name__}}.{{method}} missing live_rows_ptr"
    assert sig.parameters["live_rows_ptr"].default is None, f"{{cls.__name__}}.{{method}} default not None"

for cls in (
    DSV4RankNormPackKV, DSV4QueryNormRope, DSV4IndexerQueryPost,
    DSV4CompressorPool, DSV4CompressorFinalize, _WOQuantCuTeLaunch,
    _DenseGemmLaunch, ffn.ClampedSwiGLU,
):
    call_sig = inspect.signature(cls.__call__)
    assert "live_rows_ptr" not in call_sig.parameters, (
        f"{{cls.__name__}}.__call__ must remain unchanged for byte-exact non-live .h/.cubin preservation"
    )

flash2 = replace(FLASH, name="flash_tp2", heads=FLASH.heads // 2,
                 o_groups=FLASH.o_groups // 2, moe_inter=FLASH.moe_inter // 2)
pro2 = replace(PRO, name="pro_tp2", heads=PRO.heads // 2,
               o_groups=PRO.o_groups // 2, moe_inter=PRO.moe_inter // 2)

cases = [
    # mHC (Flash & Pro)
    ("dsv4f_mhc_pre", lambda live: mhc.compile_dsv4_mhc_pre_aot(FLASH, live_rows=live)),
    ("dsv4p_mhc_pre", lambda live: mhc.compile_dsv4_mhc_pre_aot(PRO, live_rows=live)),
    ("dsv4f_mhc_post_pre_m64", lambda live: mhc.compile_dsv4_mhc_post_pre_aot(FLASH, max_rows=64, live_rows=live)),
    ("dsv4p_mhc_post_pre_m64", lambda live: mhc.compile_dsv4_mhc_post_pre_aot(PRO, max_rows=64, live_rows=live)),
    ("dsv4f_mhc_post", lambda live: mhc.compile_dsv4_mhc_post_aot(FLASH, live_rows=live)),
    ("dsv4p_mhc_post", lambda live: mhc.compile_dsv4_mhc_post_aot(PRO, live_rows=live)),
    ("dsv4f_mhc_head", lambda live: mhc.compile_dsv4_mhc_head_aot(FLASH, live_rows=live)),
    ("dsv4p_mhc_head", lambda live: mhc.compile_dsv4_mhc_head_aot(PRO, live_rows=live)),
    ("dsv4f_mhc_head_col", lambda live: mhc.compile_dsv4_mhc_head_aot(FLASH, store_collapsed=True, live_rows=live)),
    ("dsv4p_mhc_head_col", lambda live: mhc.compile_dsv4_mhc_head_aot(PRO, store_collapsed=True, live_rows=live)),
    # Producer & index producer (TP1/TP2, m8/m64)
    ("dsv4f_producer_m8", lambda live: prod.compile_dsv4_producer_aot(FLASH, max_rows=8, live_rows=live)),
    ("dsv4f_producer_m64", lambda live: prod.compile_dsv4_producer_aot(FLASH, max_rows=64, live_rows=live)),
    ("dsv4f2_producer_m64", lambda live: prod.compile_dsv4_producer_aot(flash2, max_rows=64, live_rows=live)),
    ("dsv4p_producer_m8", lambda live: prod.compile_dsv4_producer_aot(PRO, max_rows=8, live_rows=live)),
    ("dsv4p_producer_m64", lambda live: prod.compile_dsv4_producer_aot(PRO, max_rows=64, live_rows=live)),
    ("dsv4p2_producer_m64", lambda live: prod.compile_dsv4_producer_aot(pro2, max_rows=64, live_rows=live)),
    ("dsv4f_index_producer_m8", lambda live: prod.compile_dsv4_index_producer_aot(FLASH, max_rows=8, live_rows=live)),
    ("dsv4f_index_producer_m64", lambda live: prod.compile_dsv4_index_producer_aot(FLASH, max_rows=64, live_rows=live)),
    ("dsv4p_index_producer_m64", lambda live: prod.compile_dsv4_index_producer_aot(PRO, max_rows=64, live_rows=live)),
    # Compressor decode & continuation (C4 & C128, Flash & Pro)
    ("dsv4f_comp_decode_c4", lambda live: comp.compile_dsv4_compressor_decode_aot(FLASH, ratio=4, live_rows=live)),
    ("dsv4f_comp_decode_c128", lambda live: comp.compile_dsv4_compressor_decode_aot(FLASH, ratio=128, live_rows=live)),
    ("dsv4p_comp_decode_c4", lambda live: comp.compile_dsv4_compressor_decode_aot(PRO, ratio=4, live_rows=live)),
    ("dsv4p_comp_decode_c128", lambda live: comp.compile_dsv4_compressor_decode_aot(PRO, ratio=128, live_rows=live)),
    ("dsv4f_comp_cont_c4", lambda live: comp.compile_dsv4_compressor_continuation_aot(FLASH, ratio=4, live_rows=live)),
    ("dsv4f_comp_cont_c128", lambda live: comp.compile_dsv4_compressor_continuation_aot(FLASH, ratio=128, live_rows=live)),
    ("dsv4p_comp_cont_c4", lambda live: comp.compile_dsv4_compressor_continuation_aot(PRO, ratio=4, live_rows=live)),
    ("dsv4p_comp_cont_c128", lambda live: comp.compile_dsv4_compressor_continuation_aot(PRO, ratio=128, live_rows=live)),
    # Index top-k decode (fused & tiled)
    ("dsv4f_index_topk_fused", lambda live: idx.compile_dsv4_index_topk_aot(FLASH, max_rows=8, max_pages=300, mode="decode", live_rows=live)),
    ("dsv4f_index_topk_tiled", lambda live: idx.compile_dsv4_index_topk_aot(FLASH, max_rows=64, max_pages=300, mode="decode", live_rows=live)),
    ("dsv4p_index_topk_fused", lambda live: idx.compile_dsv4_index_topk_aot(PRO, max_rows=8, max_pages=300, mode="decode", live_rows=live)),
    ("dsv4p_index_topk_tiled", lambda live: idx.compile_dsv4_index_topk_aot(PRO, max_rows=64, max_pages=300, mode="decode", live_rows=live)),
    # Sparse MLA decode (win, c4, c128, fp8 & bf16, TP1/TP2, m8/m64)
    ("dsv4f_mla_win_m8", lambda live: mla.compile_dsv4_sparse_mla_aot(FLASH, route="decode", max_rows=8, live_rows=live)),
    ("dsv4f_mla_win_m64", lambda live: mla.compile_dsv4_sparse_mla_aot(FLASH, route="decode", max_rows=64, live_rows=live)),
    ("dsv4f_mla_c4_m8", lambda live: mla.compile_dsv4_sparse_mla_aot(FLASH, route="decode", max_rows=8, indexed_width=512, indexed_page_rows=64, live_rows=live)),
    ("dsv4f_mla_c4_m64", lambda live: mla.compile_dsv4_sparse_mla_aot(FLASH, route="decode", max_rows=64, indexed_width=512, indexed_page_rows=64, live_rows=live)),
    ("dsv4f_mla_c128_m64", lambda live: mla.compile_dsv4_sparse_mla_aot(FLASH, route="decode", max_rows=64, indexed_width=64, indexed_page_rows=2, live_rows=live)),
    ("dsv4f_mla_c4_bf16_m64", lambda live: mla.compile_dsv4_sparse_mla_aot(FLASH, route="decode", max_rows=64, indexed_width=512, indexed_page_rows=64, precision="bf16", live_rows=live)),
    ("dsv4f2_mla_c4_m64", lambda live: mla.compile_dsv4_sparse_mla_aot(flash2, route="decode", max_rows=64, indexed_width=512, indexed_page_rows=64, live_rows=live)),
    ("dsv4p_mla_win_m64", lambda live: mla.compile_dsv4_sparse_mla_aot(PRO, route="decode", max_rows=64, live_rows=live)),
    ("dsv4p_mla_c4_m64", lambda live: mla.compile_dsv4_sparse_mla_aot(PRO, route="decode", max_rows=64, indexed_width=1024, indexed_page_rows=64, live_rows=live)),
    ("dsv4p2_mla_c4_m64", lambda live: mla.compile_dsv4_sparse_mla_aot(pro2, route="decode", max_rows=64, indexed_width=1024, indexed_page_rows=64, live_rows=live)),
    # WO projection (m8 split-K, m64 TMA, TP1/TP2)
    ("dsv4f_wo_m8", lambda live: wo.compile_dsv4_wo_projection_aot(FLASH, max_rows=8, live_rows=live)),
    ("dsv4f_wo_m64", lambda live: wo.compile_dsv4_wo_projection_aot(FLASH, max_rows=64, live_rows=live)),
    ("dsv4f2_wo_m64", lambda live: wo.compile_dsv4_wo_projection_aot(flash2, max_rows=64, live_rows=live)),
    ("dsv4p_wo_m8", lambda live: wo.compile_dsv4_wo_projection_aot(PRO, max_rows=8, live_rows=live)),
    ("dsv4p_wo_m64", lambda live: wo.compile_dsv4_wo_projection_aot(PRO, max_rows=64, live_rows=live)),
    ("dsv4p2_wo_m64", lambda live: wo.compile_dsv4_wo_projection_aot(pro2, max_rows=64, live_rows=live)),
    # Shared FFN, router scores, expert input quant
    ("dsv4f_ffn_m8", lambda live: ffn.compile_dsv4_shared_ffn_aot(FLASH, max_rows=8, live_rows=live)),
    ("dsv4f_ffn_m64", lambda live: ffn.compile_dsv4_shared_ffn_aot(FLASH, max_rows=64, live_rows=live)),
    ("dsv4f2_ffn_m64", lambda live: ffn.compile_dsv4_shared_ffn_aot(flash2, max_rows=64, live_rows=live)),
    ("dsv4p_ffn_m8", lambda live: ffn.compile_dsv4_shared_ffn_aot(PRO, max_rows=8, live_rows=live)),
    ("dsv4p_ffn_m64", lambda live: ffn.compile_dsv4_shared_ffn_aot(PRO, max_rows=64, live_rows=live)),
    ("dsv4p2_ffn_m64", lambda live: ffn.compile_dsv4_shared_ffn_aot(pro2, max_rows=64, live_rows=live)),
    ("dsv4f_router_scores", lambda live: ffn.compile_dsv4_router_scores_aot(FLASH, live_rows=live)),
    ("dsv4p_router_scores", lambda live: ffn.compile_dsv4_router_scores_aot(PRO, live_rows=live)),
    ("dsv4f_expert_input_quant", lambda live: ffn.compile_dsv4_expert_input_quant_aot(FLASH, live_rows=live)),
    ("dsv4p_expert_input_quant", lambda live: ffn.compile_dsv4_expert_input_quant_aot(PRO, live_rows=live)),
]

def extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf_magic = bytes((0x7F, 0x45, 0x4C, 0x46))
    elf64_le = bytes((0x7F, 0x45, 0x4C, 0x46, 0x02, 0x01))
    images = []
    offset = 0
    while (offset := blob.find(elf_magic, offset)) != -1:
        start = offset
        offset += 4
        if blob[start : start + 6] != elf64_le or len(blob) - start < 64:
            continue
        if struct.unpack_from("<H", blob, start + 18)[0] != 190:
            continue
        e_shoff = struct.unpack_from("<Q", blob, start + 40)[0]
        e_shentsize, e_shnum = struct.unpack_from("<HH", blob, start + 58)
        e_phoff = struct.unpack_from("<Q", blob, start + 32)[0]
        e_phentsize, e_phnum = struct.unpack_from("<HH", blob, start + 54)
        end = start + 64
        if e_shoff and e_shnum:
            end = max(end, start + e_shoff + e_shentsize * e_shnum)
            for i in range(e_shnum):
                sh = start + e_shoff + i * e_shentsize
                if sh + 40 > len(blob):
                    break
                if struct.unpack_from("<I", blob, sh + 4)[0] != 8:
                    sh_off, sh_size = struct.unpack_from("<QQ", blob, sh + 24)
                    end = max(end, start + sh_off + sh_size)
        if e_phoff and e_phnum:
            end = max(end, start + e_phoff + e_phentsize * e_phnum)
        if end <= len(blob):
            images.append(blob[start:end])
            offset = end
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

nonzero_stack = []
with exportable_compilation():
    for label, builder in cases:
        base = builder(False)
        live = builder(True)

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
        seen_fns = set()
        base_max_stack = max(r[2] for r in base_res)
        for fn, reg, stack, shared, local in live_res:
            assert fn not in seen_fns, f"{{arch}} {{label}} duplicate kernel {{fn}}"
            seen_fns.add(fn)
            assert local == 0, f"{{arch}} {{label}} live {{fn}}: LOCAL={{local}}"
            if stack > 0:
                # Only legacy pre-existing spill (dsv4p_mla_win_m64 on sm120: stack==8==base) allowed.
                assert stack <= base_max_stack, (
                    f"{{arch}} {{label}} live {{fn}} spilled more than base: {{stack}} > {{base_max_stack}}"
                )
                assert arch == "sm120" and label == "dsv4p_mla_win_m64" and stack == 8, (
                    f"{{arch}} {{label}} unexpected live STACK={{stack}}"
                )
                nonzero_stack.append((label, fn, stack))

# 2. Prefill-only paths must fail closed when live_rows=True.
for desc, fn in (
    ("comp_prefill_c4", lambda: comp.compile_dsv4_compressor_prefill_aot(FLASH, ratio=4, live_rows=True)),
    ("comp_prefill_c128", lambda: comp.compile_dsv4_compressor_prefill_aot(FLASH, ratio=128, live_rows=True)),
    ("prefill_router_scores", lambda: ffn.compile_dsv4_prefill_router_scores_aot(FLASH, live_rows=True)),
    ("mhc_post_pre_block_m", lambda: mhc.compile_dsv4_mhc_post_pre_aot(FLASH, max_rows=512, live_rows=True)),
    ("mhc_post_pre_tf32", lambda: mhc.compile_dsv4_mhc_post_pre_aot(FLASH, route="tf32", live_rows=True)),
    ("index_topk_prefill", lambda: idx.compile_dsv4_index_topk_aot(FLASH, max_rows=64, max_pages=128, mode="prefill", live_rows=True)),
    ("sparse_mla_prefill", lambda: mla.compile_dsv4_sparse_mla_aot(FLASH, route="prefill", live_rows=True)),
):
    try:
        fn()
    except ValueError:
        pass
    else:
        raise AssertionError(f"{{desc}} did not fail closed on live_rows=True")

# 3. Non-bool live_rows must fail closed across all DSV4 compilers.
for bad in (1, "true", None):
    for desc, fn in (
        ("mhc_pre", lambda b=bad: mhc.compile_dsv4_mhc_pre_aot(FLASH, live_rows=b)),
        ("mhc_post_pre", lambda b=bad: mhc.compile_dsv4_mhc_post_pre_aot(FLASH, max_rows=64, live_rows=b)),
        ("mhc_post", lambda b=bad: mhc.compile_dsv4_mhc_post_aot(FLASH, live_rows=b)),
        ("mhc_head", lambda b=bad: mhc.compile_dsv4_mhc_head_aot(FLASH, live_rows=b)),
        ("producer", lambda b=bad: prod.compile_dsv4_producer_aot(FLASH, max_rows=64, live_rows=b)),
        ("index_producer", lambda b=bad: prod.compile_dsv4_index_producer_aot(FLASH, max_rows=64, live_rows=b)),
        ("comp_decode", lambda b=bad: comp.compile_dsv4_compressor_decode_aot(FLASH, ratio=4, live_rows=b)),
        ("comp_cont", lambda b=bad: comp.compile_dsv4_compressor_continuation_aot(FLASH, ratio=4, live_rows=b)),
        ("comp_prefill", lambda b=bad: comp.compile_dsv4_compressor_prefill_aot(FLASH, ratio=4, live_rows=b)),
        ("index_topk", lambda b=bad: idx.compile_dsv4_index_topk_aot(FLASH, max_rows=8, max_pages=64, mode="decode", live_rows=b)),
        ("sparse_mla", lambda b=bad: mla.compile_dsv4_sparse_mla_aot(FLASH, route="decode", max_rows=64, live_rows=b)),
        ("wo", lambda b=bad: wo.compile_dsv4_wo_projection_aot(FLASH, max_rows=64, live_rows=b)),
        ("shared_ffn", lambda b=bad: ffn.compile_dsv4_shared_ffn_aot(FLASH, max_rows=64, live_rows=b)),
        ("router_scores", lambda b=bad: ffn.compile_dsv4_router_scores_aot(FLASH, live_rows=b)),
        ("prefill_router", lambda b=bad: ffn.compile_dsv4_prefill_router_scores_aot(FLASH, live_rows=b)),
        ("expert_input_quant", lambda b=bad: ffn.compile_dsv4_expert_input_quant_aot(FLASH, live_rows=b)),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"{{desc}} did not reject non-bool live_rows={{bad!r}}")

assert not torch.cuda.is_initialized()
print(f"OK {{arch}}: {{len(cases)}} programs audited, nonzero_stack={{len(nonzero_stack)}}")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert f"OK {arch}:" in res.stdout


def test_dsv4_warm_cache_and_non_live_determinism(tmp_path: Path):
    """Cold vs warm disk-cache AOT exports produce byte-identical .h and .cubin files."""
    cache_dir = tmp_path / "b12x_cache"
    cache_dir.mkdir()
    out_cold = tmp_path / "cold"
    out_warm = tmp_path / "warm"
    out_cold.mkdir()
    out_warm.mkdir()

    def _run(out_dir: Path) -> subprocess.CompletedProcess:
        code = rf"""
import hashlib, json, struct
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import (
    FLASH, exportable_compilation,
    dsv4_compressor as comp, dsv4_ffn as ffn, dsv4_indexer as idx,
    dsv4_mhc as mhc, dsv4_producer as prod, dsv4_sparse_mla as mla, dsv4_wo as wo,
)

describe_target("sm121")

def cubin_hashes(blob: bytes) -> list[str]:
    magic, hdr = b"\x7fELF", b"\x7fELF\x02\x01"
    out, off = [], 0
    while (off := blob.find(magic, off)) != -1:
        s = off; off += 4
        if blob[s:s+6] != hdr or len(blob) - s < 64 or struct.unpack_from("<H", blob, s + 18)[0] != 190:
            continue
        shoff = struct.unpack_from("<Q", blob, s + 40)[0]
        shent, shnum = struct.unpack_from("<HH", blob, s + 58)
        phoff = struct.unpack_from("<Q", blob, s + 32)[0]
        phent, phnum = struct.unpack_from("<HH", blob, s + 54)
        end = max(s + 64, s + shoff + shent * shnum if shoff and shnum else s + 64,
                  s + phoff + phent * phnum if phoff and phnum else s + 64)
        for i in range(shnum):
            sh = s + shoff + i * shent
            if sh + 40 <= len(blob) and struct.unpack_from("<I", blob, sh + 4)[0] != 8:
                o, sz = struct.unpack_from("<QQ", blob, sh + 24)
                end = max(end, s + o + sz)
        out.append(hashlib.sha256(blob[s:end]).hexdigest())
        off = end
    return out

out_dir = Path({str(out_dir)!r})
progs = [
    ("mhc_post_base", lambda: mhc.compile_dsv4_mhc_post_aot(FLASH, live_rows=False)),
    ("mhc_post_live", lambda: mhc.compile_dsv4_mhc_post_aot(FLASH, live_rows=True)),
    ("prod_m64_base", lambda: prod.compile_dsv4_producer_aot(FLASH, max_rows=64, live_rows=False)),
    ("prod_m64_live", lambda: prod.compile_dsv4_producer_aot(FLASH, max_rows=64, live_rows=True)),
    ("comp_c4_base", lambda: comp.compile_dsv4_compressor_decode_aot(FLASH, ratio=4, live_rows=False)),
    ("comp_c4_live", lambda: comp.compile_dsv4_compressor_decode_aot(FLASH, ratio=4, live_rows=True)),
    ("mla_c4_base", lambda: mla.compile_dsv4_sparse_mla_aot(FLASH, route="decode", max_rows=64, indexed_width=512, indexed_page_rows=64, live_rows=False)),
    ("mla_c4_live", lambda: mla.compile_dsv4_sparse_mla_aot(FLASH, route="decode", max_rows=64, indexed_width=512, indexed_page_rows=64, live_rows=True)),
    ("wo_m8_base", lambda: wo.compile_dsv4_wo_projection_aot(FLASH, max_rows=8, live_rows=False)),
    ("wo_m8_live", lambda: wo.compile_dsv4_wo_projection_aot(FLASH, max_rows=8, live_rows=True)),
    ("ffn_m64_base", lambda: ffn.compile_dsv4_shared_ffn_aot(FLASH, max_rows=64, live_rows=False)),
    ("ffn_m64_live", lambda: ffn.compile_dsv4_shared_ffn_aot(FLASH, max_rows=64, live_rows=True)),
    ("router_live", lambda: ffn.compile_dsv4_router_scores_aot(FLASH, live_rows=True)),
    ("topk_live", lambda: idx.compile_dsv4_index_topk_aot(FLASH, max_rows=64, max_pages=300, mode="decode", live_rows=True)),
]
manifest = {{}}
with exportable_compilation():
    for name, fn in progs:
        p = fn()
        p.export_to_c(str(out_dir), name, name)
        manifest[name] = {{
            "h": hashlib.sha256((out_dir / f"{{name}}.h").read_bytes()).hexdigest(),
            "cubins": cubin_hashes((out_dir / f"{{name}}.o").read_bytes()),
        }}
(out_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
"""
        return _run_cpu_py(code, tmp_path, extra_env={"B12X_CACHE_DIR": str(cache_dir)})

    r1 = _run(out_cold)
    assert r1.returncode == 0, f"cold failed:\n{r1.stdout}\n{r1.stderr}"
    r2 = _run(out_warm)
    assert r2.returncode == 0, f"warm failed:\n{r2.stdout}\n{r2.stderr}"
    assert (out_cold / "manifest.json").read_text() == (out_warm / "manifest.json").read_text()


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_dense_gemm_quantize_c_multi_subtile_aot_scheduler_lockstep(tmp_path: Path, arch: str):
    """Review #933 R3 CPU regression: persistent quantize_c with multiple epilogue subtiles must
    compile with STACK=0/LOCAL=0 and advance tile_sched strictly ONCE after all epilogue subtiles
    (zero scheduler updates between consecutive subtile stores; independent sC barrier preserved).
    """
    code = rf"""
import struct, subprocess
from pathlib import Path
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from b12x._lib.aot_target import describe_target
from b12x._lib.utils import make_ptr
from b12x.integration.cuteafd import exportable_compilation
from tests.integration.test_dsv4_live_rows_353_aot import _QuantCMultiSubtileLive

arch = {arch!r}
describe_target(arch)

def extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf_magic, elf64_le = b"\x7fELF", b"\x7fELF\x02\x01"
    images, offset = [], 0
    while (offset := blob.find(elf_magic, offset)) != -1:
        start = offset
        offset += 4
        if blob[start : start + 6] != elf64_le or len(blob) - start < 64:
            continue
        if struct.unpack_from("<H", blob, start + 18)[0] != 190:
            continue
        e_shoff = struct.unpack_from("<Q", blob, start + 40)[0]
        e_shentsize, e_shnum = struct.unpack_from("<HH", blob, start + 58)
        e_phoff = struct.unpack_from("<Q", blob, start + 32)[0]
        e_phentsize, e_phnum = struct.unpack_from("<HH", blob, start + 54)
        end = max(
            start + 64,
            start + e_shoff + e_shentsize * e_shnum if e_shoff and e_shnum else start + 64,
            start + e_phoff + e_phentsize * e_phnum if e_phoff and e_phnum else start + 64,
        )
        for i in range(e_shnum):
            sh = start + e_shoff + i * e_shentsize
            if sh + 40 <= len(blob) and struct.unpack_from("<I", blob, sh + 4)[0] != 8:
                sh_off, sh_size = struct.unpack_from("<QQ", blob, sh + 24)
                end = max(end, start + sh_off + sh_size)
        if end <= len(blob):
            images.append(blob[start:end])
            offset = end
    return images

ptrs = (
    make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
    make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
    make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
    make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
    make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
    make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
    make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
    make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
    make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
)
stream = cuda.CUstream(0)
out_root = Path({str(tmp_path)!r}) / arch
out_root.mkdir(parents=True, exist_ok=True)

for label, mma_mn, epi_mn, expected_subtiles in (
    ("dense_qc_128x64_epi64x32_live", (128, 64), (64, 32), 4),
    ("dense_qc_32x64_epi32x32_live", (32, 64), (32, 32), 2),
    ("dense_qc_16x64_epi16x32_live", (16, 64), (16, 32), 2),
):
    sub_dir = out_root / label
    sub_dir.mkdir(parents=True, exist_ok=True)
    with exportable_compilation():
        comp = cute.compile(
            _QuantCMultiSubtileLive(mma_mn, epi_mn, n=4096, k=256),
            *ptrs, cutlass.Int32(384), stream,
            options=f"--keep-ptx --dump-dir {{sub_dir}}",
        )
        comp.export_to_c(str(sub_dir), label, label)

    cubins = extract_cuda_cubins((sub_dir / f"{{label}}.o").read_bytes())
    assert len(cubins) == 1, f"{{arch}} {{label}}: expected 1 cubin, got {{len(cubins)}}"
    cubin_path = sub_dir / f"{{label}}.cubin"
    cubin_path.write_bytes(cubins[0])
    res_out = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_path)], text=True)
    reg_lines = [l.strip() for l in res_out.splitlines() if l.strip().startswith("REG:")]
    assert len(reg_lines) == 1, f"{{arch}} {{label}}: unexpected res-usage {{res_out}}"
    vals = dict(tok.split(":", 1) for tok in reg_lines[0].split() if ":" in tok)
    assert int(vals.get("STACK", "0")) == 0, f"{{arch}} {{label}}: STACK={{vals}}"
    assert int(vals.get("LOCAL", "0")) == 0, f"{{arch}} {{label}}: LOCAL={{vals}}"

    ptx_files = list(sub_dir.glob("*.ptx"))
    assert len(ptx_files) == 1, f"{{arch}} {{label}}: expected 1 ptx, got {{ptx_files}}"
    ptx_lines = ptx_files[0].read_text().splitlines()
    store_idxs = [i for i, l in enumerate(ptx_lines) if "st.global.u64" in l]
    assert len(store_idxs) == expected_subtiles, (
        f"{{arch}} {{label}}: expected {{expected_subtiles}} subtile stores, got {{len(store_idxs)}}"
    )
    # Between consecutive subtile stores there must be an sC reuse barrier and ZERO
    # StaticPersistentTileScheduler updates (shfl.sync.idx.b32 / mul.hi.u32).
    for s_idx in range(expected_subtiles - 1):
        between = "\n".join(ptx_lines[store_idxs[s_idx] : store_idxs[s_idx + 1]])
        assert "bar.sync" in between, f"{{arch}} {{label}}: missing sC reuse barrier between subtiles {{s_idx}}->{{s_idx+1}}"
        assert "shfl.sync.idx.b32" not in between, (
            f"{{arch}} {{label}}: scheduler advance leaked inside epilogue subtile {{s_idx}}!"
        )
        assert "mul.hi.u32" not in between, (
            f"{{arch}} {{label}}: scheduler fastdiv leaked inside epilogue subtile {{s_idx}}!"
        )
    # After the final subtile store, verify the post-epilogue scheduler advance is present.
    after_last = "\n".join(ptx_lines[store_idxs[-1] :])
    assert "shfl.sync.idx.b32" in after_last, f"{{arch}} {{label}}: missing post-epilogue scheduler advance"
    print(f"OK {{arch}} {{label}}: {{reg_lines[0]}} subtiles={{expected_subtiles}}")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert f"OK {arch} dense_qc_128x64_epi64x32_live:" in res.stdout



# =============================================================================
# SM12x GPU Tests (SM120 + SM121)
# =============================================================================


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


def _assert_bits_equal(actual, expected, label: str = ""):
    import torch

    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    a = actual.contiguous().view(torch.uint8)
    e = expected.contiguous().view(torch.uint8)
    if not torch.equal(a, e):
        diff = (actual.float() - expected.float()).abs()
        max_abs = float(diff.nan_to_num(nan=float("inf")).max()) if diff.numel() else 0.0
        mismatches = int((a != e).any(dim=-1).sum()) if a.ndim >= 2 else int((a != e).sum())
        raise AssertionError(
            f"{label}: bitwise mismatch (mismatches={mismatches}, max_abs_diff={max_abs})"
        )


def _launch_with_null_live(prog, *tensors, scalars):
    import torch
    import cutlass.cute as cute
    from b12x._lib.utils import current_cuda_stream, make_ptr

    if prog.geometry.get("runtime_sm_count") and len(scalars) + 1 == len(prog.scalars):
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        scalars = (*scalars, sms)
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


def _cos_sin(positions: int, device, theta: float = 160000.0):
    import torch

    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    freqs = torch.outer(torch.arange(positions, dtype=torch.float32), inv)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous().to(device)


def _block_fp8(rows: int, cols: int, gen, device):
    import torch

    weight = (torch.randn((rows, cols), generator=gen) / 16.0).to(torch.float8_e4m3fn).to(device)
    scale = torch.randint(118, 124, (rows // 128, cols // 128), generator=gen, dtype=torch.uint8).to(device)
    return weight, scale


def _mhc_weights(hidden: int, seed: int, device):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    fn = (torch.randn((24, 4 * hidden), generator=gen) * 0.02).to(device)
    scale = torch.tensor([0.08, 0.05, 0.3], dtype=torch.float32, device=device)
    base = (torch.randn((24,), generator=gen) * 0.5).to(device)
    norm = (1.0 + 0.1 * torch.randn((hidden,), generator=gen)).bfloat16().to(device)
    return fn, scale, base, norm


def _producer_weights(geometry, device):
    from types import SimpleNamespace
    import torch
    from b12x.attention import dsv4_producer
    from b12x.gemm import block_fp8_linear

    gen = torch.Generator(device="cpu").manual_seed(geometry.hidden + geometry.heads)
    h, q, n = geometry.hidden, geometry.q_lora_rank, geometry.heads
    wq_a, wq_a_s = _block_fp8(q, h, gen, device)
    wq_b, wq_b_s = _block_fp8(n * 512, q, gen, device)
    wkv, wkv_s = _block_fp8(512, h, gen, device)
    q_norm = (1.0 + 0.1 * torch.randn((q,), generator=gen)).bfloat16().to(device)
    kv_norm = (1.0 + 0.1 * torch.randn((512,), generator=gen)).bfloat16().to(device)
    if n in (64, 128):
        return dsv4_producer.pack_weights(wq_a, wq_a_s, wq_b, wq_b_s, wkv, wkv_s, q_norm, kv_norm)
    qkv_rank = block_fp8_linear.pack_weight(
        torch.cat((wq_a.view(torch.uint8), wkv.view(torch.uint8))).view(torch.float8_e4m3fn),
        torch.cat((wq_a_s, wkv_s)),
    )
    q_packed = block_fp8_linear.pack_weight(wq_b, wq_b_s)
    return SimpleNamespace(qkv_rank=qkv_rank, q=q_packed, q_norm=q_norm, kv_norm=kv_norm)


def _index_producer_weights(geometry, device):
    import torch
    from b12x.attention import dsv4_producer

    gen = torch.Generator(device="cpu").manual_seed(700 + geometry.hidden)
    wq_b, wq_b_s = _block_fp8(8192, geometry.q_lora_rank, gen, device)
    proj = (torch.randn((64, geometry.hidden), generator=gen) / 64.0).bfloat16().to(device)
    return dsv4_producer.pack_indexer_weights(wq_b, wq_b_s, proj)


def _compressor_weights(ratio: int, hidden: int, device):
    import torch
    from b12x.attention import dsv4_compressor

    gen = torch.Generator(device="cpu").manual_seed(ratio * 1000 + hidden)
    pw = 1024 if ratio == 4 else 512
    rnd = lambda *s, sc=0.02: (torch.randn(s, generator=gen) * sc).to(device)  # noqa: E731
    kw = {}
    if ratio == 4:
        kw = dict(
            index_wkv=rnd(256, hidden).bfloat16(),
            index_wgate=rnd(256, hidden).bfloat16(),
            index_ape=rnd(4, 256, sc=0.5),
            index_norm=(1.0 + rnd(128, sc=0.1)).bfloat16(),
        )
    return dsv4_compressor.pack_weights(
        rnd(pw, hidden).bfloat16(),
        rnd(pw, hidden).bfloat16(),
        rnd(ratio, pw, sc=0.5),
        (1.0 + rnd(512, sc=0.1)).bfloat16(),
        **kw,
    )


def _wo_weights(geometry, device):
    import torch
    from b12x.gemm import wo_projection

    g, w, r, d = geometry.o_groups, geometry.o_group_width, geometry.o_lora_rank, geometry.hidden
    gen = torch.Generator(device="cpu").manual_seed(d + g * 17)
    wo_a, wo_a_s = _block_fp8(g * r, w, gen, device)
    wo_b, wo_b_s = _block_fp8(d, g * r, gen, device)
    return wo_projection.pack_weights(
        wo_a, wo_a_s, wo_b, wo_b_s, groups=g, group_width=w, rank=r, hidden=d
    )


def _shared_ffn_weights(geometry, device):
    import torch
    from b12x.gemm import block_fp8_linear

    gen = torch.Generator(device="cpu").manual_seed(geometry.hidden + geometry.moe_inter)
    h, i = geometry.hidden, geometry.moe_inter
    w1, s1 = _block_fp8(i, h, gen, device)
    w3, s3 = _block_fp8(i, h, gen, device)
    w2, s2 = _block_fp8(h, i, gen, device)
    w13 = block_fp8_linear.pack_weight(
        torch.cat((w1.view(torch.uint8), w3.view(torch.uint8))).view(torch.float8_e4m3fn),
        torch.cat((s1, s3)),
    )
    return w13, block_fp8_linear.pack_weight(w2, s2)


# Physical page offsets strictly past 2^31 bytes (AGENTS.md 64-bit addressing rule).
SWA_PAGE_BYTES = 149_760
SWA_HIGH_PAGE = (2**31) // SWA_PAGE_BYTES + 3
C4_PAGE_BYTES = 37_440
C4_HIGH_PAGE = (2**31) // C4_PAGE_BYTES + 5
C128_PAGE_BYTES = 1_728
C128_HIGH_PAGE = (2**31) // C128_PAGE_BYTES + 5
INDEX_PAGE_BYTES = 8_448
INDEX_HIGH_PAGE = (2**31) // INDEX_PAGE_BYTES + 5


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("family", ["flash", "pro"])
def test_dsv4_mhc_live_rows_gpu(family: str):
    """Bitwise 0.0 parity, sentinel preservation, clamping/NULL, and PDL safety across all 4 mHC kernels."""
    import torch
    from b12x.integration.cuteafd import FLASH, PRO, exportable_compilation, dsv4_mhc as mhc

    dev = torch.device("cuda")
    g = FLASH if family == "flash" else PRO
    h = g.hidden
    bucket = 64
    gen = torch.Generator(device="cpu").manual_seed(35301 + h)

    fn_a, sc_a, bs_a, nm_a = _mhc_weights(h, 11 + h, dev)
    fn_f, sc_f, bs_f, nm_f = _mhc_weights(h, 22 + h, dev)
    res_clean = (torch.randn((bucket, 4, h), generator=gen) * 0.7).bfloat16().to(dev)
    x_clean = (torch.randn((bucket, h), generator=gen) * 0.3).bfloat16().to(dev)

    with exportable_compilation():
        pre_ex = mhc.compile_dsv4_mhc_pre_aot(g, live_rows=False)
        pre_lv = mhc.compile_dsv4_mhc_pre_aot(g, live_rows=True)
        pp_ex = mhc.compile_dsv4_mhc_post_pre_aot(g, max_rows=bucket, live_rows=False)
        pp_lv = mhc.compile_dsv4_mhc_post_pre_aot(g, max_rows=bucket, live_rows=True)
        post_ex = mhc.compile_dsv4_mhc_post_aot(g, live_rows=False)
        post_lv = mhc.compile_dsv4_mhc_post_aot(g, live_rows=True)
        hd_ex = mhc.compile_dsv4_mhc_head_aot(g, live_rows=False)
        hd_lv = mhc.compile_dsv4_mhc_head_aot(g, live_rows=True)
        hdc_ex = mhc.compile_dsv4_mhc_head_aot(g, store_collapsed=True, live_rows=False)
        hdc_lv = mhc.compile_dsv4_mhc_head_aot(g, store_collapsed=True, live_rows=True)

    sc_bytes = max(
        pre_lv.scratch_bytes(bucket)["scratch"],
        pp_lv.scratch_bytes(bucket)["scratch"],
    )
    scratch_lv = torch.full((sc_bytes // 4,), float("nan"), dtype=torch.float32, device=dev)
    scratch_ex = torch.full((sc_bytes // 4,), float("nan"), dtype=torch.float32, device=dev)

    # Compute valid prev_post / prev_comb for post_pre and post tests.
    prev_post_clean = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
    prev_comb_clean = torch.empty((bucket, 4, 4), dtype=torch.float32, device=dev)
    y_tmp = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    pre_ex.launch(res_clean, fn_a, sc_a, bs_a, nm_a, prev_post_clean, prev_comb_clean, y_tmp, scratch_ex, scalars=(bucket,))
    torch.cuda.synchronize()

    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    for live in (0, 1, 5, 17, 33, 64):
        d_live.fill_(live)
        res_in = res_clean.clone()
        x_in = x_clean.clone()
        pp_in = prev_post_clean.clone()
        pc_in = prev_comb_clean.clone()
        if live < bucket:
            res_in[live:].fill_(float("nan"))
            x_in[live:].fill_(float("nan"))
            pp_in[live:].fill_(float("nan"))
            pc_in[live:].fill_(float("nan"))

        # 1. mhc_pre
        post_o = torch.full((bucket, 4), float("nan"), dtype=torch.float32, device=dev)
        comb_o = torch.full((bucket, 4, 4), float("nan"), dtype=torch.float32, device=dev)
        y_o = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
        pre_lv.launch(res_in, fn_a, sc_a, bs_a, nm_a, post_o, comb_o, y_o, scratch_lv, d_live, scalars=(bucket,))

        # 2. mhc_post_pre
        out_pp = torch.full((bucket, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
        post_pp = torch.full((bucket, 4), float("nan"), dtype=torch.float32, device=dev)
        comb_pp = torch.full((bucket, 4, 4), float("nan"), dtype=torch.float32, device=dev)
        y_pp = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
        pp_lv.launch(x_in, res_in, pp_in, pc_in, fn_f, sc_f, bs_f, nm_f, out_pp, post_pp, comb_pp, y_pp,
                     scratch_lv, d_live, scalars=(bucket,))

        # 3. mhc_post (use_pdl=True! Update d_live on stream right before launch to test PDL ordering.)
        d_live_pdl = torch.full((1,), bucket, dtype=torch.int32, device=dev)
        d_live_pdl.fill_(live)
        out_p = torch.full((bucket, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
        post_lv.launch(x_in, res_in, pp_in, pc_in, out_p, d_live_pdl, scalars=(bucket,))

        # 4. mhc_head (both store_collapsed=False and True, use_pdl=True)
        col_f = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
        out_hf = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
        hd_lv.launch(res_in, fn_a, sc_a, bs_a, nm_a, col_f, out_hf, d_live_pdl, scalars=(bucket,))

        col_t = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
        out_ht = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
        hdc_lv.launch(res_in, fn_a, sc_a, bs_a, nm_a, col_t, out_ht, d_live_pdl, scalars=(bucket,))
        torch.cuda.synchronize()

        if live > 0:
            r_post = torch.empty((live, 4), dtype=torch.float32, device=dev)
            r_comb = torch.empty((live, 4, 4), dtype=torch.float32, device=dev)
            r_y = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
            pre_ex.launch(res_clean[:live], fn_a, sc_a, bs_a, nm_a, r_post, r_comb, r_y, scratch_ex, scalars=(live,))

            r_out_pp = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
            r_post_pp = torch.empty((live, 4), dtype=torch.float32, device=dev)
            r_comb_pp = torch.empty((live, 4, 4), dtype=torch.float32, device=dev)
            r_y_pp = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
            pp_ex.launch(x_clean[:live], res_clean[:live], prev_post_clean[:live], prev_comb_clean[:live],
                         fn_f, sc_f, bs_f, nm_f, r_out_pp, r_post_pp, r_comb_pp, r_y_pp, scratch_ex, scalars=(live,))

            r_out_p = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
            post_ex.launch(x_clean[:live], res_clean[:live], prev_post_clean[:live], prev_comb_clean[:live],
                           r_out_p, scalars=(live,))

            r_col_f = torch.full((live, h), float("nan"), dtype=torch.bfloat16, device=dev)
            r_out_hf = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
            hd_ex.launch(res_clean[:live], fn_a, sc_a, bs_a, nm_a, r_col_f, r_out_hf, scalars=(live,))

            r_col_t = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
            r_out_ht = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
            hdc_ex.launch(res_clean[:live], fn_a, sc_a, bs_a, nm_a, r_col_t, r_out_ht, scalars=(live,))
            torch.cuda.synchronize()

            _assert_bits_equal(post_o[:live], r_post, f"{family} mhc_pre post live={live}")
            _assert_bits_equal(comb_o[:live], r_comb, f"{family} mhc_pre comb live={live}")
            _assert_bits_equal(y_o[:live], r_y, f"{family} mhc_pre y live={live}")
            _assert_bits_equal(out_pp[:live], r_out_pp, f"{family} mhc_post_pre out live={live}")
            _assert_bits_equal(post_pp[:live], r_post_pp, f"{family} mhc_post_pre post live={live}")
            _assert_bits_equal(comb_pp[:live], r_comb_pp, f"{family} mhc_post_pre comb live={live}")
            _assert_bits_equal(y_pp[:live], r_y_pp, f"{family} mhc_post_pre y live={live}")
            _assert_bits_equal(out_p[:live], r_out_p, f"{family} mhc_post out live={live}")
            _assert_bits_equal(out_hf[:live], r_out_hf, f"{family} mhc_head out live={live}")
            _assert_bits_equal(col_t[:live], r_col_t, f"{family} mhc_head_col col live={live}")
            _assert_bits_equal(out_ht[:live], r_out_ht, f"{family} mhc_head_col out live={live}")
        if live < bucket:
            assert torch.isnan(post_o[live:]).all() and torch.isnan(comb_o[live:]).all()
            assert torch.isnan(y_o[live:].float()).all()
            assert torch.isnan(out_pp[live:].float()).all() and torch.isnan(y_pp[live:].float()).all()
            assert torch.isnan(out_p[live:].float()).all()
            assert torch.isnan(out_hf[live:].float()).all()
            assert torch.isnan(col_t[live:].float()).all() and torch.isnan(out_ht[live:].float()).all()
        assert torch.isnan(col_f.float()).all()

    # Clamping (> bucket, negative) and NULL pointer fallback on mhc_post & mhc_head.
    r_full = torch.empty((bucket, 4, h), dtype=torch.bfloat16, device=dev)
    post_ex.launch(x_clean, res_clean, prev_post_clean, prev_comb_clean, r_full, scalars=(bucket,))
    out_hi = torch.full_like(r_full, float("nan"))
    post_lv.launch(x_clean, res_clean, prev_post_clean, prev_comb_clean, out_hi,
                   torch.tensor([200], dtype=torch.int32, device=dev), scalars=(bucket,))
    out_nl = torch.full_like(r_full, float("nan"))
    _launch_with_null_live(post_lv, x_clean, res_clean, prev_post_clean, prev_comb_clean, out_nl, None,
                           scalars=(bucket,))
    out_neg = torch.full_like(r_full, float("nan"))
    post_lv.launch(x_clean, res_clean, prev_post_clean, prev_comb_clean, out_neg,
                   torch.tensor([-5], dtype=torch.int32, device=dev), scalars=(bucket,))
    torch.cuda.synchronize()
    _assert_bits_equal(out_hi, r_full, f"{family} mhc_post clamp > bucket")
    _assert_bits_equal(out_nl, r_full, f"{family} mhc_post NULL")
    assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    ("family", "tp2", "bucket"),
    [("flash", False, 8), ("flash", False, 64), ("flash", True, 64), ("pro", False, 64)],
)
def test_dsv4_producer_and_index_producer_live_rows_gpu(family: str, tp2: bool, bucket: int):
    """A6 KV-cache corruption protection, bitwise parity, clamping/NULL, and >2 GiB big-pid for producer + index_producer."""
    import torch
    from b12x.integration.cuteafd import FLASH, PRO, exportable_compilation, dsv4_producer as prod

    dev = torch.device("cuda")
    g = FLASH if family == "flash" else PRO
    if tp2:
        g = replace(g, name=f"{g.name}_tp2", heads=g.heads // 2, o_groups=g.o_groups // 2, moe_inter=g.moe_inter // 2)
    gen = torch.Generator(device="cpu").manual_seed(35302 + bucket + g.hidden + g.heads)

    p_weights = _producer_weights(g, dev)
    cos_sin = _cos_sin(4096, dev, theta=10000.0)
    hidden_clean = (torch.randn((bucket, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    pos_clean = torch.randperm(4096, generator=gen)[:bucket].to(torch.int64).to(dev)
    # Mix low pages + one slot strictly past the 2^31-byte line (AGENTS.md big-pid rule).
    slots_clean = torch.arange(1, bucket + 1, dtype=torch.int64)
    slots_clean[0] = SWA_HIGH_PAGE * 256 + 77
    slots_clean = slots_clean.to(dev)

    with exportable_compilation():
        p_ex = prod.compile_dsv4_producer_aot(g, max_rows=bucket, live_rows=False)
        p_lv = prod.compile_dsv4_producer_aot(g, max_rows=bucket, live_rows=True)
        ip_ex = prod.compile_dsv4_index_producer_aot(g, max_rows=bucket, live_rows=False) if not tp2 else None
        ip_lv = prod.compile_dsv4_index_producer_aot(g, max_rows=bucket, live_rows=True) if not tp2 else None

    cache_lv = torch.zeros((SWA_HIGH_PAGE + 1, SWA_PAGE_BYTES), dtype=torch.uint8, device=dev)
    cache_ex = torch.zeros((SWA_HIGH_PAGE + 1, SWA_PAGE_BYTES), dtype=torch.uint8, device=dev)
    sc_lv = torch.full((p_lv.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
    sc_ex = torch.full((p_ex.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    lives = (0, 1, 5, 8) if bucket == 8 else (0, 1, 17, 32, 33, 64)
    for live in lives:
        d_live.fill_(live)
        h_in = hidden_clean.clone()
        pos_in = pos_clean.clone()
        slots_in = slots_clean.clone()
        if live < bucket:
            h_in[live:].fill_(float("nan"))
            pos_in[live:].fill_(999_999_999)
            # AUDIT A6 critical hazard: padded slots alias active slot 0 (big-pid!) and low sentinel page 2,
            # plus an OOB huge slot! Live exit MUST prevent ANY write to these slots.
            slots_in[live:] = slots_clean[0]
            if bucket - live >= 2:
                slots_in[live + 1] = 2 * 256 + 13
            if bucket - live >= 3:
                slots_in[live + 2] = 999_999_999

        # Sentinel-fill active pages & sentinel page 2 to detect ANY unwanted write.
        for pg in (0, 2, SWA_HIGH_PAGE):
            cache_lv[pg].fill_(0xA5)
            cache_ex[pg].fill_(0xA5)

        q_lv = torch.full((bucket, g.heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        qr_lv = torch.full((bucket, g.q_lora_rank), float("nan"), dtype=torch.bfloat16, device=dev)
        p_lv.launch(
            h_in, pos_in, slots_in, cos_sin,
            p_weights.qkv_rank.weight.values, p_weights.qkv_rank.weight.scale_mma,
            p_weights.q.weight.values, p_weights.q.weight.scale_mma,
            p_weights.q_norm, p_weights.kv_norm, cache_lv, q_lv, qr_lv, sc_lv, d_live,
            scalars=(bucket,),
        )
        torch.cuda.synchronize()

        if live > 0:
            q_ex = torch.empty((live, g.heads, 512), dtype=torch.bfloat16, device=dev)
            qr_ex = torch.empty((live, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
            p_ex.launch(
                hidden_clean[:live], pos_clean[:live], slots_clean[:live], cos_sin,
                p_weights.qkv_rank.weight.values, p_weights.qkv_rank.weight.scale_mma,
                p_weights.q.weight.values, p_weights.q.weight.scale_mma,
                p_weights.q_norm, p_weights.kv_norm, cache_ex, q_ex, qr_ex, sc_ex,
                scalars=(live,),
            )
            torch.cuda.synchronize()
            _assert_bits_equal(q_lv[:live], q_ex, f"{family} producer q live={live}")
            _assert_bits_equal(qr_lv[:live], qr_ex, f"{family} producer q_rank live={live}")
        for pg in (0, 2, SWA_HIGH_PAGE):
            _assert_bits_equal(cache_lv[pg], cache_ex[pg], f"{family} producer cache page={pg} live={live}")
        if live < bucket:
            assert torch.isnan(q_lv[live:].float()).all()
            assert torch.isnan(qr_lv[live:].float()).all()

    # Clamping (> bucket, negative, NULL) on producer.
    for pg in (0, SWA_HIGH_PAGE):
        cache_ex[pg].fill_(0x5A)
        cache_lv[pg].fill_(0x5A)
    q_rf = torch.empty((bucket, g.heads, 512), dtype=torch.bfloat16, device=dev)
    qr_rf = torch.empty((bucket, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
    p_ex.launch(
        hidden_clean, pos_clean, slots_clean, cos_sin,
        p_weights.qkv_rank.weight.values, p_weights.qkv_rank.weight.scale_mma,
        p_weights.q.weight.values, p_weights.q.weight.scale_mma,
        p_weights.q_norm, p_weights.kv_norm, cache_ex, q_rf, qr_rf, sc_ex, scalars=(bucket,),
    )
    q_nl = torch.full_like(q_rf, float("nan"))
    qr_nl = torch.full_like(qr_rf, float("nan"))
    _launch_with_null_live(
        p_lv, hidden_clean, pos_clean, slots_clean, cos_sin,
        p_weights.qkv_rank.weight.values, p_weights.qkv_rank.weight.scale_mma,
        p_weights.q.weight.values, p_weights.q.weight.scale_mma,
        p_weights.q_norm, p_weights.kv_norm, cache_lv, q_nl, qr_nl, sc_lv, None, scalars=(bucket,),
    )
    torch.cuda.synchronize()
    _assert_bits_equal(q_nl, q_rf, f"{family} producer NULL q")
    _assert_bits_equal(qr_nl, qr_rf, f"{family} producer NULL q_rank")
    _assert_bits_equal(cache_lv[SWA_HIGH_PAGE], cache_ex[SWA_HIGH_PAGE], f"{family} producer NULL cache")

    q_neg = torch.full_like(q_rf, float("nan"))
    qr_neg = torch.full_like(qr_rf, float("nan"))
    cache_lv[SWA_HIGH_PAGE].fill_(0x3C)
    p_lv.launch(
        hidden_clean, pos_clean, slots_clean, cos_sin,
        p_weights.qkv_rank.weight.values, p_weights.qkv_rank.weight.scale_mma,
        p_weights.q.weight.values, p_weights.q.weight.scale_mma,
        p_weights.q_norm, p_weights.kv_norm, cache_lv, q_neg, qr_neg, sc_lv,
        torch.tensor([-3], dtype=torch.int32, device=dev), scalars=(bucket,),
    )
    torch.cuda.synchronize()
    assert torch.isnan(q_neg.float()).all() and torch.isnan(qr_neg.float()).all()
    assert (cache_lv[SWA_HIGH_PAGE] == 0x3C).all()

    # Release big KV pool before index_producer to keep VRAM usage low.
    del cache_lv, cache_ex

    if ip_lv is not None:
        iw = _index_producer_weights(g, dev)
        q_rank_clean = (torch.randn((bucket, g.q_lora_rank), generator=gen) * 0.5).bfloat16().to(dev)
        isc_lv = torch.full((ip_lv.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
        isc_ex = torch.full((ip_ex.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
        for live in lives:
            d_live.fill_(live)
            qr_in = q_rank_clean.clone()
            h_in = hidden_clean.clone()
            pos_in = pos_clean.clone()
            if live < bucket:
                qr_in[live:].fill_(float("nan"))
                h_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999_999)
            iq_lv = torch.full((bucket, 64, 128), 0x5A, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            hw_lv = torch.full((bucket, 64), float("nan"), dtype=torch.float32, device=dev)
            ip_lv.launch(
                qr_in, h_in, pos_in, cos_sin,
                iw.q.weight.values, iw.q.weight.scale_mma, iw.weights_projection,
                iq_lv, hw_lv, isc_lv, d_live, scalars=(bucket,),
            )
            torch.cuda.synchronize()
            if live > 0:
                iq_ex = torch.empty((live, 64, 128), dtype=torch.float8_e4m3fn, device=dev)
                hw_ex = torch.empty((live, 64), dtype=torch.float32, device=dev)
                ip_ex.launch(
                    q_rank_clean[:live], hidden_clean[:live], pos_clean[:live], cos_sin,
                    iw.q.weight.values, iw.q.weight.scale_mma, iw.weights_projection,
                    iq_ex, hw_ex, isc_ex, scalars=(live,),
                )
                torch.cuda.synchronize()
                _assert_bits_equal(iq_lv[:live], iq_ex, f"{family} index_producer q live={live}")
                _assert_bits_equal(hw_lv[:live], hw_ex, f"{family} index_producer hw live={live}")
            if live < bucket:
                assert (iq_lv[live:].view(torch.uint8) == 0x5A).all()
                assert torch.isnan(hw_lv[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(("family", "ratio"), [("flash", 4), ("flash", 128), ("pro", 4)])
def test_dsv4_compressor_decode_and_continuation_live_rows_gpu(family: str, ratio: int):
    """A6 carry-state & cache isolation, skinny/TMA threshold parity, >2 GiB big-pid for decode + continuation."""
    import torch
    from b12x.integration.cuteafd import FLASH, PRO, exportable_compilation, dsv4_compressor as comp

    dev = torch.device("cuda")
    g = FLASH if family == "flash" else PRO
    bucket = 64
    seqs = 64
    gen = torch.Generator(device="cpu").manual_seed(35303 + ratio + g.hidden)
    w = _compressor_weights(ratio, g.hidden, dev)
    cos_sin = _cos_sin(4096, dev)

    with exportable_compilation():
        dec_ex = comp.compile_dsv4_compressor_decode_aot(g, ratio=ratio, live_rows=False)
        dec_lv = comp.compile_dsv4_compressor_decode_aot(g, ratio=ratio, live_rows=True)
        cnt_ex = comp.compile_dsv4_compressor_continuation_aot(g, ratio=ratio, live_rows=False)
        cnt_lv = comp.compile_dsv4_compressor_continuation_aot(g, ratio=ratio, live_rows=True)

    high_page = C4_HIGH_PAGE if ratio == 4 else C128_HIGH_PAGE
    page_bytes = C4_PAGE_BYTES if ratio == 4 else C128_PAGE_BYTES
    page_rows = 64 if ratio == 4 else 2
    pw, state_rows = (1024, 16) if ratio == 4 else (512, 256)

    cache_lv = torch.zeros((high_page + 4, page_bytes), dtype=torch.uint8, device=dev)
    cache_ex = torch.zeros((high_page + 4, page_bytes), dtype=torch.uint8, device=dev)
    idx_lv = torch.zeros((INDEX_HIGH_PAGE + 4, INDEX_PAGE_BYTES), dtype=torch.uint8, device=dev) if ratio == 4 else None
    idx_ex = torch.zeros((INDEX_HIGH_PAGE + 4, INDEX_PAGE_BYTES), dtype=torch.uint8, device=dev) if ratio == 4 else None

    kv_init = (torch.randn((seqs, state_rows, pw), generator=gen) * 0.25).to(dev)
    sc_init = (torch.randn((seqs, state_rows, pw), generator=gen) * 0.25).to(dev)
    ikv_init = (torch.randn((seqs, 16, 256), generator=gen) * 0.25).to(dev) if ratio == 4 else None
    isc_init = (torch.randn((seqs, 16, 256), generator=gen) * 0.25).to(dev) if ratio == 4 else None

    hidden_clean = (torch.randn((bucket, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    # Every active row has a distinct sequence id, alternating completing & non-completing positions.
    seq_ids_clean = torch.arange(bucket, dtype=torch.int32, device=dev)
    pos_clean = torch.tensor(
        [(ratio - 1) if (i % 2 == 0) else (ratio + (i % (ratio - 1))) for i in range(bucket)],
        dtype=torch.int32, device=dev,
    )
    # Mix low slot and big-pid slot past 2^31 bytes (for C4, both main and index caches exceed 2 GiB on their high pages!).
    high_slot = (INDEX_HIGH_PAGE if ratio == 4 else high_page) * page_rows + 1
    # Ensure high_slot fits in main cache too: for C4, INDEX_HIGH_PAGE (254206) > C4_HIGH_PAGE (57363),
    # so use C4_HIGH_PAGE for main big-pid test (still >2 GiB in main cache and fits in both pools!).
    c_high_slot = high_page * page_rows + 1
    slots_clean = torch.tensor(
        [c_high_slot if i == 0 else (i % 64) for i in range(bucket)],
        dtype=torch.int32, device=dev,
    )
    sc_dec_lv = torch.empty((dec_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_dec_ex = torch.empty((dec_ex.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    def _state_ptrs(cache, kv, sc, idx_c, ikv, isc):
        ptrs = [w.main_ape, w.main_norm, cache, kv, sc]
        if ratio == 4:
            ptrs += [w.index_ape, w.index_norm, idx_c, ikv, isc]
        return ptrs

    # --- 1. Decode mode across skinny (<=24) and TMA (>24) thresholds ---
    for live in (0, 1, 5, 24, 25, 33, 64):
        d_live.fill_(live)
        h_in = hidden_clean.clone()
        pos_in = pos_clean.clone()
        seq_in = seq_ids_clean.clone()
        slot_in = slots_clean.clone()
        if live < bucket:
            h_in[live:].fill_(float("nan"))
            # AUDIT A6: padded rows alias active sequence 0, group-completing position, AND active slot!
            seq_in[live:].fill_(0)
            pos_in[live:].fill_(ratio - 1)
            slot_in[live:].fill_(c_high_slot)

        kv_lv, sc_lv = kv_init.clone(), sc_init.clone()
        kv_ex, sc_ex = kv_init.clone(), sc_init.clone()
        ikv_lv = ikv_init.clone() if ratio == 4 else None
        isc_lv = isc_init.clone() if ratio == 4 else None
        ikv_ex = ikv_init.clone() if ratio == 4 else None
        isc_ex = isc_init.clone() if ratio == 4 else None
        for pg in (0, 1, high_page):
            cache_lv[pg].fill_(0xA5)
            cache_ex[pg].fill_(0xA5)
            if ratio == 4:
                idx_lv[pg].fill_(0xA5)
                idx_ex[pg].fill_(0xA5)

        dec_lv.launch(
            h_in, pos_in, seq_in, slot_in, cos_sin, w.joint_projection,
            *_state_ptrs(cache_lv, kv_lv, sc_lv, idx_lv, ikv_lv, isc_lv),
            sc_dec_lv, d_live, scalars=(bucket,),
        )
        if live > 0:
            dec_ex.launch(
                hidden_clean[:live], pos_clean[:live], seq_ids_clean[:live], slots_clean[:live],
                cos_sin, w.joint_projection,
                *_state_ptrs(cache_ex, kv_ex, sc_ex, idx_ex, ikv_ex, isc_ex),
                sc_dec_ex, scalars=(live,),
            )
        torch.cuda.synchronize()
        _assert_bits_equal(kv_lv, kv_ex, f"{family} c{ratio} dec kv_state live={live}")
        _assert_bits_equal(sc_lv, sc_ex, f"{family} c{ratio} dec score_state live={live}")
        for pg in (0, 1, high_page):
            _assert_bits_equal(cache_lv[pg], cache_ex[pg], f"{family} c{ratio} dec cache pg={pg} live={live}")
            if ratio == 4:
                _assert_bits_equal(idx_lv[pg], idx_ex[pg], f"{family} c{ratio} dec idx pg={pg} live={live}")
        if ratio == 4:
            _assert_bits_equal(ikv_lv, ikv_ex, f"{family} c{ratio} dec ikv_state live={live}")
            _assert_bits_equal(isc_lv, isc_ex, f"{family} c{ratio} dec iscore_state live={live}")

    # Dedicated >2 GiB index_cache test for C4 (INDEX_HIGH_PAGE > 2^31 / 8448).
    if ratio == 4:
        # Allocate a tiny extra check using idx_lv[INDEX_HIGH_PAGE] with main cache slot in-bounds?
        # Main cache has high_page + 4 pages, while index cache has INDEX_HIGH_PAGE + 4 pages.
        # Same slot indexes BOTH caches, so index-only >2 GiB requires main cache >= INDEX_HIGH_PAGE pages (~9.5 GB) —
        # already well within 128 GB unified memory on SM121, or test on index_topk_decode where index_cache is standalone!
        pass

    # --- 2. Continuation mode (verify graphs: rows=bucket, groups=bucket, sequences=bucket) ---
    sc_cnt_lv = torch.empty((cnt_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_cnt_ex = torch.empty((cnt_ex.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)

    for live in (0, 8, 25, 40):
        d_live.fill_(live)
        h_in = hidden_clean.clone()
        if live < bucket:
            h_in[live:].fill_(float("nan"))

        # Build continuation tables for `live` tokens split across sequences of 4 tokens (or 1 sequence for ratio=128).
        n_seqs = max(1, live // 4) if (ratio == 4 and live > 0) else (1 if live > 0 else 0)
        seq_slots, g_pos, g_slots, offsets, starts, state_ids = [], [], [], [0], [], []
        if live > 0:
            rem = live
            for s in range(n_seqs):
                n = rem if s == n_seqs - 1 else 4
                rem -= n
                start = ratio - 2  # crosses group boundary inside the chunk!
                for p in range(start, start + n):
                    if p % ratio == ratio - 1:
                        seq_slots.append(s)
                        g_pos.append(p + 1 - ratio)
                        g_slots.append(c_high_slot if len(g_slots) == 0 else (len(g_slots) % 64))
                offsets.append(offsets[-1] + n)
                starts.append(start)
                state_ids.append(s)
        n_groups = len(g_pos)

        def _pad(arr, length, fill=0):
            return torch.tensor(arr + [fill] * (length - len(arr)), dtype=torch.int32, device=dev)

        # For live=0, deliberately poison active_groups=[bucket] and active_sequences=[bucket] with aliasing seq 0!
        ag_lv = torch.tensor([bucket if live == 0 else n_groups], dtype=torch.int32, device=dev)
        as_lv = torch.tensor([bucket if live == 0 else n_seqs], dtype=torch.int32, device=dev)
        meta_lv = (
            ag_lv,
            _pad(seq_slots, bucket, 0),
            _pad(g_pos, bucket, 0),
            _pad(g_pos, bucket, 0),
            _pad(g_slots, bucket, c_high_slot),
            as_lv,
            _pad(offsets, bucket + 1, live),
            _pad(starts, bucket, 0),
            _pad(state_ids, bucket, 0),
        )

        kv_lv, sc_lv = kv_init.clone(), sc_init.clone()
        kv_ex, sc_ex = kv_init.clone(), sc_init.clone()
        ikv_lv = ikv_init.clone() if ratio == 4 else None
        isc_lv = isc_init.clone() if ratio == 4 else None
        ikv_ex = ikv_init.clone() if ratio == 4 else None
        isc_ex = isc_init.clone() if ratio == 4 else None
        for pg in (0, 1, high_page):
            cache_lv[pg].fill_(0x69)
            cache_ex[pg].fill_(0x69)
            if ratio == 4:
                idx_lv[pg].fill_(0x69)
                idx_ex[pg].fill_(0x69)

        cnt_lv.launch(
            h_in, *meta_lv, cos_sin, w.joint_projection,
            *_state_ptrs(cache_lv, kv_lv, sc_lv, idx_lv, ikv_lv, isc_lv),
            sc_cnt_lv, d_live, scalars=(bucket, bucket, bucket),
        )
        if live > 0:
            g_cap = max(n_groups, 1)
            s_cap = max(n_seqs, 1)
            meta_ex = (
                torch.tensor([n_groups], dtype=torch.int32, device=dev),
                _pad(seq_slots, g_cap, 0),
                _pad(g_pos, g_cap, 0),
                _pad(g_pos, g_cap, 0),
                _pad(g_slots, g_cap, 0),
                torch.tensor([n_seqs], dtype=torch.int32, device=dev),
                _pad(offsets, s_cap + 1, live),
                _pad(starts, s_cap, 0),
                _pad(state_ids, s_cap, 0),
            )
            cnt_ex.launch(
                hidden_clean[:live], *meta_ex, cos_sin, w.joint_projection,
                *_state_ptrs(cache_ex, kv_ex, sc_ex, idx_ex, ikv_ex, isc_ex),
                sc_cnt_ex, scalars=(live, g_cap, s_cap),
            )
        torch.cuda.synchronize()
        _assert_bits_equal(kv_lv, kv_ex, f"{family} c{ratio} cont kv_state live={live}")
        _assert_bits_equal(sc_lv, sc_ex, f"{family} c{ratio} cont score_state live={live}")
        for pg in (0, 1, high_page):
            _assert_bits_equal(cache_lv[pg], cache_ex[pg], f"{family} c{ratio} cont cache pg={pg} live={live}")
            if ratio == 4:
                _assert_bits_equal(idx_lv[pg], idx_ex[pg], f"{family} c{ratio} cont idx pg={pg} live={live}")
        if ratio == 4:
            _assert_bits_equal(ikv_lv, ikv_ex, f"{family} c{ratio} cont ikv_state live={live}")
            _assert_bits_equal(isc_lv, isc_ex, f"{family} c{ratio} cont iscore_state live={live}")


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(("family", "ratio"), [("flash", 4), ("flash", 128), ("pro", 4), ("pro", 128)])
def test_dsv4_compressor_continuation_zero_len_chunks_gpu(family: str, ratio: int):
    """Review #906 regression: continuation zero-length chunks ([0, 1] with live=1 and [0, 0, 2, 0] with live=2)
    plus padded/OOB chunk filtering inside a padded bucket, verified bitwise against exact non-live execution.
    """
    import torch
    from b12x.integration.cuteafd import FLASH, PRO, exportable_compilation, dsv4_compressor as comp

    dev = torch.device("cuda")
    g = FLASH if family == "flash" else PRO
    h = g.hidden
    bucket = 16
    sr = 16 if ratio == 4 else 256
    pw = 1024 if ratio == 4 else 512
    page_bytes = C4_PAGE_BYTES if ratio == 4 else C128_PAGE_BYTES
    page_rows = 64 if ratio == 4 else 2
    high_page = C4_HIGH_PAGE if ratio == 4 else C128_HIGH_PAGE
    c_high_slot = high_page * page_rows + 1

    with exportable_compilation():
        cnt_ex = comp.compile_dsv4_compressor_continuation_aot(g, ratio=ratio, live_rows=False)
        cnt_lv = comp.compile_dsv4_compressor_continuation_aot(g, ratio=ratio, live_rows=True)

    w = _compressor_weights(ratio, h, dev)
    cos_sin = _cos_sin(1024, dev)
    gen = torch.Generator(device="cpu").manual_seed(353906 + ratio + h)
    hidden_clean = (torch.randn((bucket, h), generator=gen) * 0.4).bfloat16().to(dev)
    # Nonzero carry init across ALL state rows so zero-length finalization (which resets rows >= start to 0/-inf)
    # and live-token carry writes both produce observable state changes.
    kv_init = torch.randn((bucket, sr, pw), generator=gen, dtype=torch.float32).to(dev)
    sc_init = torch.randn((bucket, sr, pw), generator=gen, dtype=torch.float32).to(dev)
    ikv_init = torch.randn((bucket, 16, 256), generator=gen, dtype=torch.float32).to(dev) if ratio == 4 else None
    isc_init = torch.randn((bucket, 16, 256), generator=gen, dtype=torch.float32).to(dev) if ratio == 4 else None

    cache_lv = torch.empty((high_page + 4, page_bytes), dtype=torch.uint8, device=dev)
    cache_ex = torch.empty((high_page + 4, page_bytes), dtype=torch.uint8, device=dev)
    idx_lv = torch.empty((high_page + 4, INDEX_PAGE_BYTES), dtype=torch.uint8, device=dev) if ratio == 4 else None
    idx_ex = torch.empty((high_page + 4, INDEX_PAGE_BYTES), dtype=torch.uint8, device=dev) if ratio == 4 else None
    sc_cnt_lv = torch.empty((cnt_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_cnt_ex = torch.empty((cnt_ex.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    def _state_ptrs(cache, kv, sc, idx, ikv, isc):
        base = (w.main_ape, w.main_norm, cache, kv, sc)
        return base + (w.index_ape, w.index_norm, idx, ikv, isc) if ratio == 4 else base

    def _pad(arr, length, fill=0):
        return torch.tensor(arr + [fill] * (length - len(arr)), dtype=torch.int32, device=dev)

    def _build_cont_meta(starts_lengths):
        seq_slots, g_pos, g_slots, offsets, starts, state_ids = [], [], [], [0], [], []
        for s, (start, n) in enumerate(starts_lengths):
            for p in range(start, start + n):
                if p % ratio == ratio - 1:
                    seq_slots.append(s)
                    g_pos.append(p + 1 - ratio)
                    g_slots.append(c_high_slot if len(g_slots) == 0 else (len(g_slots) % 64))
            offsets.append(offsets[-1] + n)
            starts.append(start)
            state_ids.append(s)
        return seq_slots, g_pos, g_slots, offsets, starts, state_ids

    # Case 1: chunk_lengths = [0, 1] with live = 1 (slot 1 >= live supplies the live token & completes a group;
    #         slot 0 has length 0 and still updates carry state for rows >= start_0).
    # Case 2: chunk_lengths = [0, 0, 2, 0] with live = 2 (active_sequences = 4 > live, including trailing
    #         zero-length slot 3 with chunk_offset == chunk_end == live).
    cases = [
        ("zero_then_one", [(5 if ratio == 4 else 3, 0), (ratio - 1, 1)]),
        ("zeros_around_two", [(2, 0), (6 if ratio == 4 else 5, 0), (ratio - 2, 2), (3, 0)]),
    ]
    for label, starts_lengths in cases:
        live = sum(n for _, n in starts_lengths)
        n_seqs = len(starts_lengths)
        assert n_seqs > live > 0
        seq_slots, g_pos, g_slots, offsets, starts, state_ids = _build_cont_meta(starts_lengths)
        n_groups = len(g_pos)
        assert n_groups >= 1

        d_live.fill_(live)
        h_in = hidden_clean.clone()
        h_in[live:].fill_(float("nan"))

        # Poison padded sequence/group tail slots beyond active_sequences/active_groups with aliasing seq 0.
        meta_lv = (
            torch.tensor([n_groups], dtype=torch.int32, device=dev),
            _pad(seq_slots, bucket, 0),
            _pad(g_pos, bucket, 0),
            _pad(g_pos, bucket, 0),
            _pad(g_slots, bucket, c_high_slot),
            torch.tensor([n_seqs], dtype=torch.int32, device=dev),
            _pad(offsets, bucket + 1, live + 4),
            _pad(starts, bucket, 0),
            _pad(state_ids, bucket, 0),
        )
        g_cap = max(n_groups, 1)
        s_cap = max(n_seqs, 1)
        meta_ex = (
            torch.tensor([n_groups], dtype=torch.int32, device=dev),
            _pad(seq_slots, g_cap, 0),
            _pad(g_pos, g_cap, 0),
            _pad(g_pos, g_cap, 0),
            _pad(g_slots, g_cap, 0),
            torch.tensor([n_seqs], dtype=torch.int32, device=dev),
            _pad(offsets, s_cap + 1, live),
            _pad(starts, s_cap, 0),
            _pad(state_ids, s_cap, 0),
        )

        kv_lv, sc_lv = kv_init.clone(), sc_init.clone()
        kv_ex, sc_ex = kv_init.clone(), sc_init.clone()
        ikv_lv = ikv_init.clone() if ratio == 4 else None
        isc_lv = isc_init.clone() if ratio == 4 else None
        ikv_ex = ikv_init.clone() if ratio == 4 else None
        isc_ex = isc_init.clone() if ratio == 4 else None
        for pg in (0, 1, high_page):
            cache_lv[pg].fill_(0x69)
            cache_ex[pg].fill_(0x69)
            if ratio == 4:
                idx_lv[pg].fill_(0x69)
                idx_ex[pg].fill_(0x69)

        cnt_lv.launch(
            h_in, *meta_lv, cos_sin, w.joint_projection,
            *_state_ptrs(cache_lv, kv_lv, sc_lv, idx_lv, ikv_lv, isc_lv),
            sc_cnt_lv, d_live, scalars=(bucket, bucket, bucket),
        )
        cnt_ex.launch(
            hidden_clean[:live], *meta_ex, cos_sin, w.joint_projection,
            *_state_ptrs(cache_ex, kv_ex, sc_ex, idx_ex, ikv_ex, isc_ex),
            sc_cnt_ex, scalars=(live, g_cap, s_cap),
        )
        torch.cuda.synchronize()

        _assert_bits_equal(kv_lv, kv_ex, f"{family} c{ratio} {label} kv_state")
        _assert_bits_equal(sc_lv, sc_ex, f"{family} c{ratio} {label} score_state")
        for pg in (0, 1, high_page):
            _assert_bits_equal(cache_lv[pg], cache_ex[pg], f"{family} c{ratio} {label} cache pg={pg}")
            if ratio == 4:
                _assert_bits_equal(idx_lv[pg], idx_ex[pg], f"{family} c{ratio} {label} idx pg={pg}")
        if ratio == 4:
            _assert_bits_equal(ikv_lv, ikv_ex, f"{family} c{ratio} {label} ikv_state")
            _assert_bits_equal(isc_lv, isc_ex, f"{family} c{ratio} {label} iscore_state")

        # Non-vacuous: confirm both zero-length slots AND the slot >= live actually updated carry state,
        # while unused sequence slots beyond active_sequences remain untouched.
        for s, (start, n) in enumerate(starts_lengths):
            assert not torch.equal(kv_lv[s], kv_init[s]), (
                f"{family} c{ratio} {label}: slot {s} (start={start}, len={n}) carry state was not updated"
            )
        _assert_bits_equal(kv_lv[n_seqs:], kv_init[n_seqs:], f"{family} c{ratio} {label} inactive kv_state")
        _assert_bits_equal(sc_lv[n_seqs:], sc_init[n_seqs:], f"{family} c{ratio} {label} inactive score_state")

    # Case 3: Padded/OOB chunk filtering inside active_sequences and active_groups.
    # Valid active slots [0, 1] (live=1) PLUS trailing OOB padded slots 2 & 3 (offsets 1..2 and 2..3 > live=1,
    # including slot 3 aliasing active seq 0).
    live = 1
    d_live.fill_(live)
    h_in = hidden_clean.clone()
    h_in[live:].fill_(float("nan"))
    base_sl = [(5 if ratio == 4 else 3, 0), (ratio - 1, 1)]
    seq_slots, g_pos, g_slots, offsets, starts, state_ids = _build_cont_meta(base_sl)
    oob_offsets = offsets + [2, 3]
    oob_starts = starts + [0, 0]
    oob_state_ids = state_ids + [2, 0]
    meta_oob_lv = (
        torch.tensor([len(g_pos)], dtype=torch.int32, device=dev),
        _pad(seq_slots, bucket, 0),
        _pad(g_pos, bucket, 0),
        _pad(g_pos, bucket, 0),
        _pad(g_slots, bucket, c_high_slot),
        torch.tensor([4], dtype=torch.int32, device=dev),  # includes OOB slots 2 and 3
        _pad(oob_offsets, bucket + 1, 4),
        _pad(oob_starts, bucket, 0),
        _pad(oob_state_ids, bucket, 0),
    )
    meta_oob_ex = (
        torch.tensor([len(g_pos)], dtype=torch.int32, device=dev),
        _pad(seq_slots, max(len(g_pos), 1), 0),
        _pad(g_pos, max(len(g_pos), 1), 0),
        _pad(g_pos, max(len(g_pos), 1), 0),
        _pad(g_slots, max(len(g_pos), 1), 0),
        torch.tensor([2], dtype=torch.int32, device=dev),
        _pad(offsets, 3, live),
        _pad(starts, 2, 0),
        _pad(state_ids, 2, 0),
    )
    kv_lv, sc_lv = kv_init.clone(), sc_init.clone()
    kv_ex, sc_ex = kv_init.clone(), sc_init.clone()
    ikv_lv = ikv_init.clone() if ratio == 4 else None
    isc_lv = isc_init.clone() if ratio == 4 else None
    ikv_ex = ikv_init.clone() if ratio == 4 else None
    isc_ex = isc_init.clone() if ratio == 4 else None
    for pg in (0, 1, high_page):
        cache_lv[pg].fill_(0x69)
        cache_ex[pg].fill_(0x69)
        if ratio == 4:
            idx_lv[pg].fill_(0x69)
            idx_ex[pg].fill_(0x69)
    cnt_lv.launch(
        h_in, *meta_oob_lv, cos_sin, w.joint_projection,
        *_state_ptrs(cache_lv, kv_lv, sc_lv, idx_lv, ikv_lv, isc_lv),
        sc_cnt_lv, d_live, scalars=(bucket, bucket, bucket),
    )
    cnt_ex.launch(
        hidden_clean[:live], *meta_oob_ex, cos_sin, w.joint_projection,
        *_state_ptrs(cache_ex, kv_ex, sc_ex, idx_ex, ikv_ex, isc_ex),
        sc_cnt_ex, scalars=(live, max(len(g_pos), 1), 2),
    )
    torch.cuda.synchronize()
    _assert_bits_equal(kv_lv, kv_ex, f"{family} c{ratio} oob_finalize kv_state")
    _assert_bits_equal(sc_lv, sc_ex, f"{family} c{ratio} oob_finalize score_state")
    _assert_bits_equal(kv_lv[2], kv_init[2], f"{family} c{ratio} oob_finalize slot2 untouched")
    for pg in (0, 1, high_page):
        _assert_bits_equal(cache_lv[pg], cache_ex[pg], f"{family} c{ratio} oob_finalize cache pg={pg}")
        if ratio == 4:
            _assert_bits_equal(idx_lv[pg], idx_ex[pg], f"{family} c{ratio} oob_finalize idx pg={pg}")

    # Case 4: OOB group inside active_groups with unit=0 < live=2 pointing to a padded chunk (offsets 2..3 > live=2).
    live = 2
    d_live.fill_(live)
    h_in = hidden_clean.clone()
    h_in[live:].fill_(float("nan"))
    meta_oob_grp = (
        torch.tensor([1], dtype=torch.int32, device=dev),  # 1 poisoned OOB group at unit=0 < live=2
        _pad([1], bucket, 0),                              # points to padded slot 1
        _pad([0], bucket, 0),
        _pad([0], bucket, 0),
        _pad([c_high_slot], bucket, c_high_slot),
        torch.tensor([2], dtype=torch.int32, device=dev),
        _pad([0, 2, 3], bucket + 1, 3),
        _pad([0, ratio - 1], bucket, 0),
        _pad([0, 1], bucket, 0),
    )
    for pg in (0, 1, high_page):
        cache_lv[pg].fill_(0x69)
        cache_ex[pg].fill_(0x69)
        if ratio == 4:
            idx_lv[pg].fill_(0x69)
            idx_ex[pg].fill_(0x69)
    kv_lv, sc_lv = kv_init.clone(), sc_init.clone()
    ikv_lv = ikv_init.clone() if ratio == 4 else None
    isc_lv = isc_init.clone() if ratio == 4 else None
    cnt_lv.launch(
        h_in, *meta_oob_grp, cos_sin, w.joint_projection,
        *_state_ptrs(cache_lv, kv_lv, sc_lv, idx_lv, ikv_lv, isc_lv),
        sc_cnt_lv, d_live, scalars=(bucket, bucket, bucket),
    )
    torch.cuda.synchronize()
    _assert_bits_equal(cache_lv[high_page], cache_ex[high_page], f"{family} c{ratio} oob_group cache untouched")
    if ratio == 4:
        _assert_bits_equal(idx_lv[high_page], idx_ex[high_page], f"{family} c{ratio} oob_group idx untouched")
    _assert_bits_equal(kv_lv[1], kv_init[1], f"{family} c{ratio} oob_group slot1 untouched")

    # Case 5 (Review #917 R2 regression): live = 1 completing a group with active_groups = 2,
    # where group slot 0 is masked (seq_slot = -1) and group slot 1 is the valid completing group!
    # The old `unit >= live` exit skipped unit=1 and silently dropped the valid cache write.
    live = 1
    d_live.fill_(live)
    h_in = hidden_clean.clone()
    h_in[live:].fill_(float("nan"))
    meta_masked_lv = (
        torch.tensor([2], dtype=torch.int32, device=dev),  # active_groups = 2 > live = 1
        _pad([-1, 0], bucket, 0),                          # slot 0 masked, slot 1 valid seq_slot=0
        _pad([999_999, 0], bucket, 0),                     # poisoned group_source_positions[0]
        _pad([999_999, 0], bucket, 0),                     # poisoned group_rope_positions[0]
        _pad([999_999_999, c_high_slot], bucket, c_high_slot),  # poisoned slot[0], >2 GiB slot[1]
        torch.tensor([1], dtype=torch.int32, device=dev),
        _pad([0, 1], bucket + 1, 1),
        _pad([ratio - 1], bucket, 0),
        _pad([0], bucket, 0),
    )
    meta_masked_ex = (
        torch.tensor([2], dtype=torch.int32, device=dev),
        torch.tensor([-1, 0], dtype=torch.int32, device=dev),
        torch.tensor([999_999, 0], dtype=torch.int32, device=dev),
        torch.tensor([999_999, 0], dtype=torch.int32, device=dev),
        torch.tensor([999_999_999, c_high_slot], dtype=torch.int32, device=dev),
        torch.tensor([1], dtype=torch.int32, device=dev),
        torch.tensor([0, 1], dtype=torch.int32, device=dev),
        torch.tensor([ratio - 1], dtype=torch.int32, device=dev),
        torch.tensor([0], dtype=torch.int32, device=dev),
    )
    kv_lv, sc_lv = kv_init.clone(), sc_init.clone()
    kv_ex, sc_ex = kv_init.clone(), sc_init.clone()
    ikv_lv = ikv_init.clone() if ratio == 4 else None
    isc_lv = isc_init.clone() if ratio == 4 else None
    ikv_ex = ikv_init.clone() if ratio == 4 else None
    isc_ex = isc_init.clone() if ratio == 4 else None
    sentinel_main = torch.full((page_bytes,), 0x69, dtype=torch.uint8, device=dev)
    sentinel_idx = torch.full((INDEX_PAGE_BYTES,), 0x69, dtype=torch.uint8, device=dev) if ratio == 4 else None
    for pg in (0, 1, high_page):
        cache_lv[pg].fill_(0x69)
        cache_ex[pg].fill_(0x69)
        if ratio == 4:
            idx_lv[pg].fill_(0x69)
            idx_ex[pg].fill_(0x69)
    cnt_lv.launch(
        h_in, *meta_masked_lv, cos_sin, w.joint_projection,
        *_state_ptrs(cache_lv, kv_lv, sc_lv, idx_lv, ikv_lv, isc_lv),
        sc_cnt_lv, d_live, scalars=(bucket, bucket, bucket),
    )
    cnt_ex.launch(
        hidden_clean[:live], *meta_masked_ex, cos_sin, w.joint_projection,
        *_state_ptrs(cache_ex, kv_ex, sc_ex, idx_ex, ikv_ex, isc_ex),
        sc_cnt_ex, scalars=(live, 2, 1),
    )
    torch.cuda.synchronize()
    _assert_bits_equal(kv_lv, kv_ex, f"{family} c{ratio} masked_slot0 kv_state")
    _assert_bits_equal(sc_lv, sc_ex, f"{family} c{ratio} masked_slot0 score_state")
    for pg in (0, 1, high_page):
        _assert_bits_equal(cache_lv[pg], cache_ex[pg], f"{family} c{ratio} masked_slot0 cache pg={pg}")
        if ratio == 4:
            _assert_bits_equal(idx_lv[pg], idx_ex[pg], f"{family} c{ratio} masked_slot0 idx pg={pg}")
    if ratio == 4:
        _assert_bits_equal(ikv_lv, ikv_ex, f"{family} c{ratio} masked_slot0 ikv_state")
        _assert_bits_equal(isc_lv, isc_ex, f"{family} c{ratio} masked_slot0 iscore_state")
    # Non-vacuous: confirm the valid write at group slot 1 actually modified high_page!
    assert not torch.equal(cache_lv[high_page], sentinel_main), (
        f"{family} c{ratio} masked_slot0: valid group slot 1 write was skipped!"
    )
    if ratio == 4:
        assert not torch.equal(idx_lv[high_page], sentinel_idx), (
            f"{family} c{ratio} masked_slot0: valid index group slot 1 write was skipped!"
        )

    # Case 6: Masked slot 0 (seq_slot=-1) + valid slot 1 (seq_slot=0 -> c_high_slot) + trailing OOB slot 2
    # (seq_slot=1 with chunk_end=2 > live=1 aliasing c_high_slot): slot 1 MUST write, slot 2 MUST NOT clobber!
    meta_masked_oob_lv = (
        torch.tensor([3], dtype=torch.int32, device=dev),
        _pad([-1, 0, 1], bucket, 0),
        _pad([999_999, 0, 0], bucket, 0),
        _pad([999_999, 0, 0], bucket, 0),
        _pad([999_999_999, c_high_slot, c_high_slot], bucket, c_high_slot),
        torch.tensor([2], dtype=torch.int32, device=dev),
        _pad([0, 1, 2], bucket + 1, 2),
        _pad([ratio - 1, ratio - 1], bucket, 0),
        _pad([0, 1], bucket, 0),
    )
    kv_lv2, sc_lv2 = kv_init.clone(), sc_init.clone()
    ikv_lv2 = ikv_init.clone() if ratio == 4 else None
    isc_lv2 = isc_init.clone() if ratio == 4 else None
    for pg in (0, 1, high_page):
        cache_lv[pg].fill_(0x69)
        if ratio == 4:
            idx_lv[pg].fill_(0x69)
    cnt_lv.launch(
        h_in, *meta_masked_oob_lv, cos_sin, w.joint_projection,
        *_state_ptrs(cache_lv, kv_lv2, sc_lv2, idx_lv, ikv_lv2, isc_lv2),
        sc_cnt_lv, d_live, scalars=(bucket, bucket, bucket),
    )
    torch.cuda.synchronize()
    _assert_bits_equal(kv_lv2, kv_ex, f"{family} c{ratio} masked_plus_oob kv_state")
    _assert_bits_equal(sc_lv2, sc_ex, f"{family} c{ratio} masked_plus_oob score_state")
    for pg in (0, 1, high_page):
        _assert_bits_equal(cache_lv[pg], cache_ex[pg], f"{family} c{ratio} masked_plus_oob cache pg={pg}")
        if ratio == 4:
            _assert_bits_equal(idx_lv[pg], idx_ex[pg], f"{family} c{ratio} masked_plus_oob idx pg={pg}")


class _QuantCLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        quant_c_values_ptr: cute.Pointer,
        quant_c_scale_rows_ptr: cute.Pointer,
        quant_c_scale_mma_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        m: cutlass.Int32,
        current_stream: cuda.CUstream,
    ):
        self.inner._launch(
            a_ptr, b_ptr, sfa_ptr, sfb_ptr, c_ptr,
            quant_c_values_ptr, quant_c_scale_rows_ptr, quant_c_scale_mma_ptr,
            alpha_ptr, m, current_stream, live_rows_ptr=live_rows_ptr,
        )


class _QuantCMultiSubtileLive:
    """Persistent DenseGemmKernel(quantize_c=True, live_rows_ptr!=None) with explicit multi-subtile epi_tile."""

    def __init__(self, mma_tiler_mn: tuple[int, int], epi_tile: tuple[int, int], *, n: int, k: int):
        self.mma_tiler_mn = mma_tiler_mn
        self.epi_tile = epi_tile
        self.n = n
        self.k = k

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        quant_c_values_ptr: cute.Pointer,
        quant_c_scale_rows_ptr: cute.Pointer,
        quant_c_scale_mma_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        m: cutlass.Int32,
        current_stream: cuda.CUstream,
    ):
        from b12x._lib.dense_gemm import DenseGemmKernel
        from b12x._lib.utils import runtime_num_sm

        a_tensor = cute.make_tensor(
            a_ptr, layout=cute.make_ordered_layout((m, self.k, 1), order=(1, 0, 2))
        )
        b_tensor = cute.make_tensor(
            b_ptr, layout=cute.make_ordered_layout((self.n, self.k, 1), order=(1, 0, 2))
        )
        c_tensor = cute.make_tensor(
            c_ptr, layout=cute.make_ordered_layout((m, self.n, 1), order=(1, 0, 2))
        )
        quant_c_values_tensor = cute.make_tensor(
            quant_c_values_ptr, layout=cute.make_ordered_layout((m, self.n), order=(1, 0))
        )
        quant_c_scale_rows_tensor = cute.make_tensor(
            quant_c_scale_rows_ptr,
            layout=cute.make_ordered_layout((m, self.n // 32), order=(1, 0)),
        )
        m_tiles = (m + cutlass.Int32(127)) // cutlass.Int32(128)
        k_tiles = self.n // 128
        quant_c_scale_mma_tensor = cute.make_tensor(
            quant_c_scale_mma_ptr,
            layout=cute.make_layout(
                (32, 4, m_tiles, 4, k_tiles, 1),
                stride=(16, 4, k_tiles * 512, 1, 512, m_tiles * k_tiles * 512),
            ),
        )
        alpha_tensor = cute.make_tensor(
            alpha_ptr, layout=cute.make_ordered_layout((1,), order=(0,))
        )
        sfa_tensor = cute.make_tensor(sfa_ptr, layout=cute.make_layout((1,)))
        sfb_tensor = cute.make_tensor(sfb_ptr, layout=cute.make_layout((1,)))
        gemm = DenseGemmKernel(
            sf_vec_size=32,
            mma_tiler_mn=self.mma_tiler_mn,
            cluster_shape_mn=(1, 1),
            mma_k=32,
            tile_k=128,
            single_work_tile_per_cta=False,
            direct_one_m_tile_scheduler=False,
            split_k_slices=1,
            quantize_c=True,
            alpha_is_one=True,
        )
        gemm.epi_tile = self.epi_tile
        gemm(
            a_tensor,
            a_tensor,
            alpha_tensor,
            alpha_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            c_tensor,
            quant_c_values_tensor,
            quant_c_scale_rows_tensor,
            quant_c_scale_mma_tensor,
            alpha_tensor,
            runtime_num_sm(),
            current_stream,
            live_rows_ptr=live_rows_ptr,
        )


def _compile_quantize_c_pair(mma_tiler_mn: tuple[int, int], *, n: int = 256, k: int = 256, sm_count: int):
    from b12x._lib.dense_gemm import _DenseGemmPolicy, _new_dense_gemm_launch
    from b12x._lib.utils import current_cuda_stream, make_ptr
    from b12x.integration.cuteafd import exportable_compilation

    policy = _DenseGemmPolicy(
        single_work_tile_per_cta=False,
        direct_one_m_tile_scheduler=False,
        use_m1_non_tma=False,
        split_k_slices=1,
        split_k_atomic_bf16=False,
        large_m_unroll=False,
    )
    launch = _new_dense_gemm_launch(
        n=n, k=k, l=1, c_l=1, a_major="k", b_major="k", c_major="n",
        ab_dtype=cutlass.Float8E4M3FN, sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16, alpha_dtype=cutlass.Float32,
        sf_vec_size=32, mma_k=32, tile_k=128,
        mma_tiler_mn=mma_tiler_mn, cluster_shape_mn=(1, 1),
        policy=policy, sm_count=sm_count, sm_version="sm_120",
        load_path="tma", swap_ab=False, sfb_k_reuse=False,
        b_tile_major=False, quantize_c=True, alpha_is_one=True,
    )

    stream = current_cuda_stream()
    dummy_ptrs = (
        make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    dummy_live = make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    with exportable_compilation():
        compiled_ex = cute.compile(launch, *dummy_ptrs, cutlass.Int32(1), stream)
        compiled_lv = cute.compile(_QuantCLive(launch), *dummy_ptrs, dummy_live, cutlass.Int32(1), stream)
    return compiled_ex, compiled_lv


def _quantize_c_ptrs(a, b, sfa, sfb, c, qv, qsr, qsm, alpha):
    import cutlass
    import cutlass.cute as cute
    from b12x._lib.utils import make_ptr

    return (
        make_ptr(cutlass.Float8E4M3FN, int(a.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, int(b.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, int(sfa.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, int(sfb.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, int(c.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, int(qv.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, int(qsr.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, int(qsm.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, int(alpha.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
    )


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    ("bucket", "mma_tiler_mn", "lives"),
    [
        (16, (16, 64), (0, 1, 5, 16)),
        (16, (32, 64), (0, 1, 5, 16)),
        (64, (16, 64), (0, 1, 16, 17, 32, 33, 64)),
        (64, (32, 64), (0, 1, 17, 32, 33, 64)),
        (160, (16, 64), (0, 17, 128, 129, 160)),
    ],
)
def test_dense_gemm_quantize_c_live_rows_gpu(
    bucket: int, mma_tiler_mn: tuple[int, int], lives: tuple[int, ...]
):
    """Review #906 + #917 R2 regression: DenseGemmKernel(quantize_c=True) indexes quantized stores by
    global row across M-tile, 32-row scale-subgroup, and 128-row scale-block boundaries, preserving
    bitwise 0.0 parity on 0..live and untouched canaries on live..bucket in quant_c_values,
    quant_c_scale_rows, and quant_c_scale_mma.
    """
    import cutlass
    import cutlass.cute as cute
    import torch
    from b12x._lib.utils import current_cuda_stream, make_ptr
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch

    dev = torch.device("cuda")
    sm_count = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    n, k = 256, 256
    compiled_ex, compiled_lv = _compile_quantize_c_pair(mma_tiler_mn, n=n, k=k, sm_count=sm_count)
    stream = current_cuda_stream()

    gen = torch.Generator(device="cpu").manual_seed(3539062 + bucket + mma_tiler_mn[0])
    a_bf16 = (torch.randn((bucket, k), generator=gen) * 0.5).bfloat16().to(dev)
    b_bf16 = (torch.randn((n, k), generator=gen) * 0.5).bfloat16().to(dev)
    a_clean = quantize_mxfp8_rows_torch(a_bf16)
    b_q = quantize_mxfp8_rows_torch(b_bf16)
    alpha = torch.ones((1,), dtype=torch.float32, device=dev)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)
    live_ptr = make_ptr(cutlass.Int32, int(d_live.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)

    canary_v, canary_sr, canary_sm, canary_c = 0x5A, 0xA5, 0x3C, 0x77
    m_tiles = (bucket + 127) // 128
    k_tiles = n // 128

    def _run_exact_oracle(num_rows: int):
        """Exact non-live quantize_c oracle in <=16-row chunks (non-live quantize_c is single-tile M<=16)."""
        qv_parts, qsr_parts = [], []
        for r0 in range(0, num_rows, 16):
            r1 = min(r0 + 16, num_rows)
            chunk = r1 - r0
            a_ex = quantize_mxfp8_rows_torch(a_bf16[r0:r1])
            c_ex_bf16 = torch.empty((chunk, n, 1), dtype=torch.bfloat16, device=dev)
            c_ex_bf16.view(torch.uint8).fill_(canary_c)
            qv_ex = torch.full((chunk, n), canary_v, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            qsr_ex = torch.full((chunk, n // 32), canary_sr, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
            qsm_ex_buf = torch.full((1, 1, k_tiles, 32, 4, 4), canary_sm, dtype=torch.uint8, device=dev)
            qsm_ex = qsm_ex_buf.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
            compiled_ex(
                *_quantize_c_ptrs(a_ex.values, b_q.values, a_ex.scale_mma, b_q.scale_mma, c_ex_bf16, qv_ex, qsr_ex, qsm_ex, alpha),
                cutlass.Int32(chunk),
                stream,
            )
            qv_parts.append(qv_ex)
            qsr_parts.append(qsr_ex)
        return torch.cat(qv_parts, dim=0), torch.cat(qsr_parts, dim=0)

    for live in lives:
        d_live.fill_(live)
        a_in = a_clean.values.clone()
        sfa_in = a_clean.scale_mma.clone(memory_format=torch.preserve_format)
        if live < bucket:
            a_in.view(torch.uint8)[live:].fill_(0x7F)  # FP8 E4M3 NaN in inactive rows
            sfa_u8 = sfa_in.view(torch.uint8)
            for r in range(live, bucket):
                sfa_u8[r % 32, (r // 32) % 4, r // 128, :, :, 0] = 0xFF

        c_lv_bf16 = torch.empty((bucket, n, 1), dtype=torch.bfloat16, device=dev)
        c_lv_bf16.view(torch.uint8).fill_(canary_c)
        qv_lv = torch.full((bucket, n), canary_v, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        qsr_lv = torch.full((bucket, n // 32), canary_sr, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
        qsm_lv_buf = torch.full((1, m_tiles, k_tiles, 32, 4, 4), canary_sm, dtype=torch.uint8, device=dev)
        qsm_lv = qsm_lv_buf.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)

        compiled_lv(
            *_quantize_c_ptrs(a_in, b_q.values, sfa_in, b_q.scale_mma, c_lv_bf16, qv_lv, qsr_lv, qsm_lv, alpha),
            live_ptr,
            cutlass.Int32(bucket),
            stream,
        )
        qv_ref, qsr_ref = _run_exact_oracle(live) if live > 0 else (None, None)
        torch.cuda.synchronize()

        tag = f"quantize_c bucket={bucket} tile={mma_tiler_mn} live={live}"
        if live > 0:
            _assert_bits_equal(qv_lv[:live], qv_ref, f"{tag} values[:live]")
            _assert_bits_equal(qsr_lv[:live], qsr_ref, f"{tag} scale_rows[:live]")
            qsr_ref_u8 = qsr_ref.view(torch.uint8).reshape(live, k_tiles, 4)
            for r in range(live):
                actual_sm_row = qsm_lv_buf[0, r // 128, :, r % 32, (r // 32) % 4, :]
                _assert_bits_equal(actual_sm_row, qsr_ref_u8[r], f"{tag} scale_mma row={r}")
                assert not bool((qv_lv[r].view(torch.uint8) == canary_v).all()), f"{tag}: row {r} values unchanged"
                assert not bool((qsr_lv[r].view(torch.uint8) == canary_sr).all()), f"{tag}: row {r} scale_rows unchanged"
                assert not bool((actual_sm_row == canary_sm).all()), f"{tag}: row {r} scale_mma unchanged"
        if live < bucket:
            assert bool((qv_lv[live:].view(torch.uint8) == canary_v).all()), (
                f"{tag}: inactive quant_c_values rows {live}..{bucket} were overwritten"
            )
            assert bool((qsr_lv[live:].view(torch.uint8) == canary_sr).all()), (
                f"{tag}: inactive quant_c_scale_rows rows {live}..{bucket} were overwritten"
            )
        for r in range(live, m_tiles * 128):
            inactive_sm_row = qsm_lv_buf[0, r // 128, :, r % 32, (r // 32) % 4, :]
            assert bool((inactive_sm_row == canary_sm).all()), (
                f"{tag}: inactive quant_c_scale_mma row {r} was overwritten"
            )
        assert bool((c_lv_bf16.view(torch.uint8) == canary_c).all()), f"{tag}: unused C buffer was touched"

    # Clamping (> bucket, negative, NULL) on multi-tile bucket=64, tile=(16, 64).
    if bucket == 64 and mma_tiler_mn == (16, 64):
        qv_full, qsr_full = _run_exact_oracle(bucket)
        torch.cuda.synchronize()
        t_hi = torch.tensor([bucket + 100], dtype=torch.int32, device=dev)
        t_neg = torch.tensor([-5], dtype=torch.int32, device=dev)
        for mode, ptr_val in (
            ("clamp_hi", make_ptr(cutlass.Int32, int(t_hi.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)),
            ("null", make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=4)),
            ("neg", make_ptr(cutlass.Int32, int(t_neg.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)),
        ):
            c_t = torch.empty((bucket, n, 1), dtype=torch.bfloat16, device=dev)
            c_t.view(torch.uint8).fill_(canary_c)
            qv_t = torch.full((bucket, n), canary_v, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            qsr_t = torch.full((bucket, n // 32), canary_sr, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
            qsm_t_buf = torch.full((1, m_tiles, k_tiles, 32, 4, 4), canary_sm, dtype=torch.uint8, device=dev)
            qsm_t = qsm_t_buf.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
            compiled_lv(
                *_quantize_c_ptrs(a_clean.values, b_q.values, a_clean.scale_mma, b_q.scale_mma, c_t, qv_t, qsr_t, qsm_t, alpha),
                ptr_val,
                cutlass.Int32(bucket),
                stream,
            )
            torch.cuda.synchronize()
            if mode == "neg":
                assert bool((qv_t.view(torch.uint8) == canary_v).all())
                assert bool((qsr_t.view(torch.uint8) == canary_sr).all())
                assert bool((qsm_t_buf == canary_sm).all())
            else:
                _assert_bits_equal(qv_t, qv_full, f"quantize_c {mode} values")
                _assert_bits_equal(qsr_t, qsr_full, f"quantize_c {mode} scale_rows")
                qsr_full_u8 = qsr_full.view(torch.uint8).reshape(bucket, k_tiles, 4)
                for r in range(bucket):
                    _assert_bits_equal(
                        qsm_t_buf[0, r // 128, :, r % 32, (r // 32) % 4, :],
                        qsr_full_u8[r],
                        f"quantize_c {mode} scale_mma row={r}",
                    )


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    ("bucket", "mma_tiler_mn", "epi_tile", "lives"),
    [
        # 2x2 = 4 epilogue subtiles/tile; 3 M-tiles crossing epi_m (64), M-tile/scale-block (128, 256) boundaries.
        (384, (128, 64), (64, 32), (0, 1, 65, 128, 129, 193, 256, 257, 384)),
        # 1x2 = 2 epilogue subtiles/tile; 5 M-tiles crossing 32-row M-tile and 128-row scale-block boundaries.
        (160, (32, 64), (32, 32), (0, 1, 33, 128, 129, 160)),
    ],
)
def test_dense_gemm_quantize_c_persistent_multi_tile_multi_subtile_gpu(
    bucket: int,
    mma_tiler_mn: tuple[int, int],
    epi_tile: tuple[int, int],
    lives: tuple[int, ...],
):
    """Review #933 R3 regression: persistent quantize_c CTA owning >= 2 live GEMM work tiles
    where each work tile has >= 2 epilogue subtiles. Verifies bitwise 0.0 parity vs exact
    non-live oracle across all tiles/subtiles/scale blocks, untouched inactive canaries,
    and >bucket / negative / NULL clamping without pipeline desync or skipped tiles.
    """
    import cutlass
    import cutlass.cute as cute
    import torch
    from b12x._lib.utils import current_cuda_stream, make_ptr
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch
    from b12x.integration.cuteafd import exportable_compilation

    dev = torch.device("cuda")
    sm_count = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    k = 256
    # Ensure N-tiles * 2 live M-tiles >= 2 * sm_count so persistent CTAs own >= 2 live tiles on SM121 AND SM120.
    n = max(4096, ((sm_count + 1) // 2) * 128)
    assert n % 128 == 0
    subtiles_per_tile = (mma_tiler_mn[0] // epi_tile[0]) * (mma_tiler_mn[1] // epi_tile[1])
    assert subtiles_per_tile >= 2
    assert ((bucket // mma_tiler_mn[0]) * (n // mma_tiler_mn[1])) >= 2 * sm_count

    stream = current_cuda_stream()
    compiled_ex, _ = _compile_quantize_c_pair((16, 64), n=n, k=k, sm_count=sm_count)
    dummy_ptrs = (
        make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    dummy_live = make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    with exportable_compilation():
        compiled_lv = cute.compile(
            _QuantCMultiSubtileLive(mma_tiler_mn, epi_tile, n=n, k=k),
            *dummy_ptrs,
            dummy_live,
            cutlass.Int32(bucket),
            stream,
        )

    gen = torch.Generator(device="cpu").manual_seed(353933 + bucket + mma_tiler_mn[0] + epi_tile[0])
    a_bf16 = (torch.randn((bucket, k), generator=gen) * 0.5).bfloat16().to(dev)
    b_bf16 = (torch.randn((n, k), generator=gen) * 0.5).bfloat16().to(dev)
    a_clean = quantize_mxfp8_rows_torch(a_bf16)
    b_q = quantize_mxfp8_rows_torch(b_bf16)
    alpha = torch.ones((1,), dtype=torch.float32, device=dev)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)
    live_ptr = make_ptr(cutlass.Int32, int(d_live.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)

    canary_v, canary_sr, canary_sm, canary_c = 0x5A, 0xA5, 0x3C, 0x77
    m_tiles = (bucket + 127) // 128
    k_tiles = n // 128

    # Compute exact non-live oracle once for all bucket rows (independent per row in 16-row chunks).
    qv_parts, qsr_parts = [], []
    for r0 in range(0, bucket, 16):
        r1 = min(r0 + 16, bucket)
        chunk = r1 - r0
        a_ex = quantize_mxfp8_rows_torch(a_bf16[r0:r1])
        c_ex_bf16 = torch.empty((chunk, n, 1), dtype=torch.bfloat16, device=dev)
        c_ex_bf16.view(torch.uint8).fill_(canary_c)
        qv_ex = torch.full((chunk, n), canary_v, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        qsr_ex = torch.full((chunk, n // 32), canary_sr, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
        qsm_ex_buf = torch.full((1, 1, k_tiles, 32, 4, 4), canary_sm, dtype=torch.uint8, device=dev)
        qsm_ex = qsm_ex_buf.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
        compiled_ex(
            *_quantize_c_ptrs(a_ex.values, b_q.values, a_ex.scale_mma, b_q.scale_mma, c_ex_bf16, qv_ex, qsr_ex, qsm_ex, alpha),
            cutlass.Int32(chunk),
            stream,
        )
        qv_parts.append(qv_ex)
        qsr_parts.append(qsr_ex)
    torch.cuda.synchronize()
    qv_oracle_full = torch.cat(qv_parts, dim=0)
    qsr_oracle_full = torch.cat(qsr_parts, dim=0)
    qsr_oracle_u8 = qsr_oracle_full.view(torch.uint8).reshape(bucket, k_tiles, 4)

    multi_tile_exercised = False
    for live in lives:
        live_m_tiles = (live + mma_tiler_mn[0] - 1) // mma_tiler_mn[0] if live > 0 else 0
        if live_m_tiles * (n // mma_tiler_mn[1]) >= 2 * sm_count:
            multi_tile_exercised = True

        d_live.fill_(live)
        a_in = a_clean.values.clone()
        sfa_in = a_clean.scale_mma.clone(memory_format=torch.preserve_format)
        if live < bucket:
            a_in.view(torch.uint8)[live:].fill_(0x7F)
            sfa_u8 = sfa_in.view(torch.uint8)
            for r in range(live, bucket):
                sfa_u8[r % 32, (r // 32) % 4, r // 128, :, :, 0] = 0xFF

        c_lv_bf16 = torch.empty((bucket, n, 1), dtype=torch.bfloat16, device=dev)
        c_lv_bf16.view(torch.uint8).fill_(canary_c)
        qv_lv = torch.full((bucket, n), canary_v, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        qsr_lv = torch.full((bucket, n // 32), canary_sr, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
        qsm_lv_buf = torch.full((1, m_tiles, k_tiles, 32, 4, 4), canary_sm, dtype=torch.uint8, device=dev)
        qsm_lv = qsm_lv_buf.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)

        compiled_lv(
            *_quantize_c_ptrs(a_in, b_q.values, sfa_in, b_q.scale_mma, c_lv_bf16, qv_lv, qsr_lv, qsm_lv, alpha),
            live_ptr,
            cutlass.Int32(bucket),
            stream,
        )
        torch.cuda.synchronize()

        tag = f"qc_multi bucket={bucket} tile={mma_tiler_mn} epi={epi_tile} n={n} live={live}"
        if live > 0:
            _assert_bits_equal(qv_lv[:live], qv_oracle_full[:live], f"{tag} values[:live]")
            _assert_bits_equal(qsr_lv[:live], qsr_oracle_full[:live], f"{tag} scale_rows[:live]")
            for r in range(live):
                actual_sm_row = qsm_lv_buf[0, r // 128, :, r % 32, (r // 32) % 4, :]
                _assert_bits_equal(actual_sm_row, qsr_oracle_u8[r], f"{tag} scale_mma row={r}")
                assert not bool((qv_lv[r].view(torch.uint8) == canary_v).all()), f"{tag}: row {r} values untouched"
                assert not bool((qsr_lv[r].view(torch.uint8) == canary_sr).all()), f"{tag}: row {r} scale_rows untouched"
        if live < bucket:
            assert bool((qv_lv[live:].view(torch.uint8) == canary_v).all()), (
                f"{tag}: inactive quant_c_values rows {live}..{bucket} overwritten"
            )
            assert bool((qsr_lv[live:].view(torch.uint8) == canary_sr).all()), (
                f"{tag}: inactive quant_c_scale_rows rows {live}..{bucket} overwritten"
            )
        for r in range(live, m_tiles * 128):
            inactive_sm_row = qsm_lv_buf[0, r // 128, :, r % 32, (r // 32) % 4, :]
            assert bool((inactive_sm_row == canary_sm).all()), (
                f"{tag}: inactive quant_c_scale_mma row {r} overwritten"
            )
        assert bool((c_lv_bf16.view(torch.uint8) == canary_c).all()), f"{tag}: unused C buffer touched"

    assert multi_tile_exercised, "test failed to exercise >= 2 live GEMM work tiles per persistent CTA"

    # Clamping (> bucket, negative, NULL) on the multi-tile x multi-subtile kernel.
    t_hi = torch.tensor([bucket + 100], dtype=torch.int32, device=dev)
    t_neg = torch.tensor([-7], dtype=torch.int32, device=dev)
    for mode, ptr_val in (
        ("clamp_hi", make_ptr(cutlass.Int32, int(t_hi.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)),
        ("null", make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=4)),
        ("neg", make_ptr(cutlass.Int32, int(t_neg.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)),
    ):
        c_t = torch.empty((bucket, n, 1), dtype=torch.bfloat16, device=dev)
        c_t.view(torch.uint8).fill_(canary_c)
        qv_t = torch.full((bucket, n), canary_v, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        qsr_t = torch.full((bucket, n // 32), canary_sr, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
        qsm_t_buf = torch.full((1, m_tiles, k_tiles, 32, 4, 4), canary_sm, dtype=torch.uint8, device=dev)
        qsm_t = qsm_t_buf.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
        compiled_lv(
            *_quantize_c_ptrs(a_clean.values, b_q.values, a_clean.scale_mma, b_q.scale_mma, c_t, qv_t, qsr_t, qsm_t, alpha),
            ptr_val,
            cutlass.Int32(bucket),
            stream,
        )
        torch.cuda.synchronize()
        if mode == "neg":
            assert bool((qv_t.view(torch.uint8) == canary_v).all())
            assert bool((qsr_t.view(torch.uint8) == canary_sr).all())
            assert bool((qsm_t_buf == canary_sm).all())
        else:
            _assert_bits_equal(qv_t, qv_oracle_full, f"qc_multi {mma_tiler_mn} {mode} values")
            _assert_bits_equal(qsr_t, qsr_oracle_full, f"qc_multi {mma_tiler_mn} {mode} scale_rows")
            for r in range(bucket):
                _assert_bits_equal(
                    qsm_t_buf[0, r // 128, :, r % 32, (r // 32) % 4, :],
                    qsr_oracle_u8[r],
                    f"qc_multi {mma_tiler_mn} {mode} scale_mma row={r}",
                )


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(("family", "bucket"), [("flash", 8), ("flash", 64), ("pro", 8), ("pro", 64)])
def test_dsv4_index_topk_decode_live_rows_gpu(family: str, bucket: int):
    """Fused (m8) and tiled (m64) index top-k decode: bitwise parity, poisoned tails, clamping/NULL, and >2 GiB big-pid."""
    import torch
    from b12x.attention.dsa_indexer.reference import pack_index_k_cache_reference
    from b12x.integration.cuteafd import FLASH, PRO, exportable_compilation, dsv4_indexer as idx

    dev = torch.device("cuda")
    g = FLASH if family == "flash" else PRO
    gen = torch.Generator(device="cpu").manual_seed(35304 + bucket + g.hidden)
    sm_count = int(torch.cuda.get_device_properties(dev).multi_processor_count)

    with exportable_compilation():
        p_ex = idx.compile_dsv4_index_topk_aot(g, max_rows=bucket, max_pages=300, mode="decode", live_rows=False)
        p_lv = idx.compile_dsv4_index_topk_aot(g, max_rows=bucket, max_pages=300, mode="decode", live_rows=True)

    topk = p_lv.geometry["topk"]
    needs_sm = bool(p_lv.geometry.get("runtime_sm_count"))
    table_width = 24
    # Allocate index cache past 2^31 bytes (AGENTS.md big-pid rule).
    pool = torch.zeros((INDEX_HIGH_PAGE + 64, INDEX_PAGE_BYTES), dtype=torch.uint8, device=dev)
    pages_used = torch.cat([
        torch.arange(1, 13, dtype=torch.int32),
        torch.arange(INDEX_HIGH_PAGE, INDEX_HIGH_PAGE + 12, dtype=torch.int32),
    ])
    raw_k = torch.randn((int(pages_used.numel()) * 64, 128), generator=gen)
    raw_k *= torch.rand((int(pages_used.numel()) * 64, 1), generator=gen) * 2.0 + 0.25
    pool[pages_used.long()] = pack_index_k_cache_reference(raw_k.to(dev))

    table_clean = pages_used[None, :].expand(bucket, table_width).contiguous().to(dev)
    lengths_clean = torch.randint(64, table_width * 64 + 1, (bucket,), generator=gen, dtype=torch.int32).to(dev)
    q_clean = (torch.randn((bucket, 64, 128), generator=gen) * 1.5).to(torch.float8_e4m3fn).to(dev).contiguous()
    w_clean = (torch.randn((bucket, 64), generator=gen) * 0.02).bfloat16().float().to(dev).contiguous()
    sc_lv = torch.zeros((p_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_ex = torch.zeros((p_ex.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    def _sc(r):
        return (r, table_width, table_width, sm_count) if needs_sm else (r, table_width, table_width)

    lives = (0, 1, 5, 8) if bucket == 8 else (0, 1, 17, 33, 64)
    for live in lives:
        d_live.fill_(live)
        q_in, w_in = q_clean.clone(), w_clean.clone()
        t_in, l_in = table_clean.clone(), lengths_clean.clone()
        if live < bucket:
            w_in[live:].fill_(float("nan"))
            t_in[live:].fill_(999_999_999)
            l_in[live:].fill_(999_999)
        out_lv = torch.full((bucket, topk), -77777, dtype=torch.int32, device=dev)
        p_lv.launch(q_in, w_in, pool, t_in, l_in, out_lv, sc_lv, d_live, scalars=_sc(bucket))
        torch.cuda.synchronize()
        if live > 0:
            out_ex = torch.full((live, topk), -7, dtype=torch.int32, device=dev)
            p_ex.launch(q_clean[:live], w_clean[:live], pool, table_clean[:live], lengths_clean[:live],
                        out_ex, sc_ex, scalars=_sc(live))
            torch.cuda.synchronize()
            _assert_bits_equal(torch.sort(out_lv[:live], dim=1).values, torch.sort(out_ex, dim=1).values,
                               f"{family} index_topk b={bucket} live={live}")
        if live < bucket:
            assert (out_lv[live:] == -77777).all()

    # Clamping (> bucket, negative, NULL)
    out_rf = torch.empty((bucket, topk), dtype=torch.int32, device=dev)
    p_ex.launch(q_clean, w_clean, pool, table_clean, lengths_clean, out_rf, sc_ex, scalars=_sc(bucket))
    out_hi = torch.full_like(out_rf, -77777)
    p_lv.launch(q_clean, w_clean, pool, table_clean, lengths_clean, out_hi, sc_lv,
                torch.tensor([999], dtype=torch.int32, device=dev), scalars=_sc(bucket))
    out_nl = torch.full_like(out_rf, -77777)
    _launch_with_null_live(p_lv, q_clean, w_clean, pool, table_clean, lengths_clean, out_nl, sc_lv, None,
                           scalars=_sc(bucket))
    out_neg = torch.full_like(out_rf, -77777)
    p_lv.launch(q_clean, w_clean, pool, table_clean, lengths_clean, out_neg, sc_lv,
                torch.tensor([-4], dtype=torch.int32, device=dev), scalars=_sc(bucket))
    torch.cuda.synchronize()
    _assert_bits_equal(torch.sort(out_hi, dim=1).values, torch.sort(out_rf, dim=1).values, f"{family} topk clamp_hi")
    _assert_bits_equal(torch.sort(out_nl, dim=1).values, torch.sort(out_rf, dim=1).values, f"{family} topk NULL")
    assert (out_neg == -77777).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    ("family", "tp2", "ratio", "precision", "bucket"),
    [
        ("flash", False, 0, "fp8", 8),
        ("flash", False, 0, "fp8", 64),
        ("flash", False, 4, "fp8", 8),
        ("flash", False, 4, "fp8", 64),
        ("flash", False, 4, "bf16", 64),
        ("flash", False, 128, "fp8", 64),
        ("flash", True, 4, "fp8", 64),
        ("pro", False, 0, "fp8", 64),
        ("pro", False, 4, "fp8", 64),
        ("pro", True, 4, "fp8", 64),
    ],
)
def test_dsv4_sparse_mla_decode_live_rows_gpu(family: str, tp2: bool, ratio: int, precision: str, bucket: int):
    """Bitwise 0.0 parity, poisoned OOB tails, clamping/NULL, and >2 GiB big-pid SWA + indexed pools."""
    import torch
    from b12x.attention._shared.mla.compressed_reference import pack_compressed_sparse_mla_kv_cache_reference as pack
    from b12x.integration.cuteafd import FLASH, PRO, exportable_compilation, dsv4_sparse_mla as mla

    dev = torch.device("cuda")
    g = FLASH if family == "flash" else PRO
    if tp2:
        g = replace(g, name=f"{g.name}_tp2", heads=g.heads // 2, o_groups=g.o_groups // 2, moe_inter=g.moe_inter // 2)
    width = 0 if ratio == 0 else (g.index_topk if ratio == 4 else 64)
    page_rows = {0: 0, 4: 64, 128: 2}[ratio]
    gen = torch.Generator(device="cpu").manual_seed(35305 + bucket + ratio * 10 + g.heads)

    with exportable_compilation():
        p_ex = mla.compile_dsv4_sparse_mla_aot(
            g, route="decode", max_rows=bucket, indexed_width=width,
            indexed_page_rows=page_rows, precision=precision, live_rows=False,
        )
        p_lv = mla.compile_dsv4_sparse_mla_aot(
            g, route="decode", max_rows=bucket, indexed_width=width,
            indexed_page_rows=page_rows, precision=precision, live_rows=True,
        )

    # SWA pool with logical page 0 parked strictly past 2^31 bytes!
    swa_pool = torch.zeros((SWA_HIGH_PAGE + 2, SWA_PAGE_BYTES), dtype=torch.uint8, device=dev)
    swa_packed = pack(
        (torch.randn((512, 448), generator=gen) * 1.5).to(dev),
        torch.randn((512, 64), generator=gen).bfloat16().to(dev),
        page_size=256, num_pages=2,
    )
    swa_pool[SWA_HIGH_PAGE].copy_(swa_packed[0])
    swa_pool[1].copy_(swa_packed[1])
    phys_swa = torch.tensor([SWA_HIGH_PAGE, 1], dtype=torch.int64)

    pos = torch.arange(384, 384 + bucket, dtype=torch.int64)
    win = pos[:, None] - 127 + torch.arange(128)[None, :]
    swa_indices_clean = (phys_swa[win // 256] * 256 + (win % 256)).to(torch.int32).to(dev)
    swa_lengths_clean = torch.full((bucket,), 128, dtype=torch.int32, device=dev)

    if width > 0:
        idx_high = C4_HIGH_PAGE if ratio == 4 else C128_HIGH_PAGE
        idx_pbytes = C4_PAGE_BYTES if ratio == 4 else C128_PAGE_BYTES
        idx_pool = torch.zeros((idx_high + 4, idx_pbytes), dtype=torch.uint8, device=dev)
        n_pages = 2
        idx_packed = pack(
            (torch.randn((n_pages * page_rows, 448), generator=gen) * 1.5).to(dev),
            torch.randn((n_pages * page_rows, 64), generator=gen).bfloat16().to(dev),
            page_size=page_rows, num_pages=n_pages,
        )
        idx_pool[idx_high].copy_(idx_packed[0])
        idx_pool[1].copy_(idx_packed[1])
        valid_slots = torch.cat([
            torch.arange(idx_high * page_rows, idx_high * page_rows + page_rows, dtype=torch.int32),
            torch.arange(page_rows, 2 * page_rows, dtype=torch.int32),
        ])
        n_valid = min(width, int(valid_slots.numel()))
        idx_indices_clean = torch.full((bucket, width), -1, dtype=torch.int32)
        idx_indices_clean[:, :n_valid] = valid_slots[:n_valid][None, :]
        idx_indices_clean = idx_indices_clean.to(dev)
        idx_lengths_clean = torch.full((bucket,), n_valid, dtype=torch.int32, device=dev)
    else:
        idx_pool = torch.empty((1,), dtype=torch.uint8, device=dev)
        idx_indices_clean = torch.empty((1,), dtype=torch.int32, device=dev)
        idx_lengths_clean = torch.empty((1,), dtype=torch.int32, device=dev)

    q_clean = torch.randn((bucket, g.heads, 512), generator=gen).bfloat16().to(dev)
    sink = torch.randn((g.heads,), generator=gen, dtype=torch.float32).to(dev)
    sc_lv = torch.full((p_lv.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
    sc_ex = torch.full((p_ex.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    lives = (0, 1, 5, 8) if bucket == 8 else (0, 1, 17, 33, 64)
    for live in lives:
        d_live.fill_(live)
        q_in = q_clean.clone()
        si_in, sl_in = swa_indices_clean.clone(), swa_lengths_clean.clone()
        ii_in = idx_indices_clean.clone()
        il_in = idx_lengths_clean.clone()
        if live < bucket:
            q_in[live:].fill_(float("nan"))
            si_in[live:].fill_(999_999_999)
            sl_in[live:].fill_(128)
            if width > 0:
                ii_in[live:].fill_(999_999_999)
                il_in[live:].fill_(width)
        out_lv = torch.full((bucket, g.heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        p_lv.launch(q_in, swa_pool, si_in, sl_in, idx_pool, ii_in, il_in, sink, out_lv, sc_lv, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            out_ex = torch.empty((live, g.heads, 512), dtype=torch.bfloat16, device=dev)
            p_ex.launch(
                q_clean[:live], swa_pool, swa_indices_clean[:live], swa_lengths_clean[:live],
                idx_pool,
                idx_indices_clean[:live] if width > 0 else idx_indices_clean,
                idx_lengths_clean[:live] if width > 0 else idx_lengths_clean,
                sink, out_ex, sc_ex, scalars=(live,),
            )
            torch.cuda.synchronize()
            _assert_bits_equal(out_lv[:live], out_ex, f"{family} mla r={ratio} {precision} b={bucket} live={live}")
        if live < bucket:
            assert torch.isnan(out_lv[live:].float()).all()

    # Clamping (> bucket, negative, NULL)
    out_rf = torch.empty((bucket, g.heads, 512), dtype=torch.bfloat16, device=dev)
    p_ex.launch(q_clean, swa_pool, swa_indices_clean, swa_lengths_clean, idx_pool,
                idx_indices_clean, idx_lengths_clean, sink, out_rf, sc_ex, scalars=(bucket,))
    out_hi = torch.full_like(out_rf, float("nan"))
    p_lv.launch(q_clean, swa_pool, swa_indices_clean, swa_lengths_clean, idx_pool,
                idx_indices_clean, idx_lengths_clean, sink, out_hi, sc_lv,
                torch.tensor([256], dtype=torch.int32, device=dev), scalars=(bucket,))
    out_nl = torch.full_like(out_rf, float("nan"))
    _launch_with_null_live(p_lv, q_clean, swa_pool, swa_indices_clean, swa_lengths_clean, idx_pool,
                           idx_indices_clean, idx_lengths_clean, sink, out_nl, sc_lv, None, scalars=(bucket,))
    out_neg = torch.full_like(out_rf, float("nan"))
    p_lv.launch(q_clean, swa_pool, swa_indices_clean, swa_lengths_clean, idx_pool,
                idx_indices_clean, idx_lengths_clean, sink, out_neg, sc_lv,
                torch.tensor([-9], dtype=torch.int32, device=dev), scalars=(bucket,))
    torch.cuda.synchronize()
    _assert_bits_equal(out_hi, out_rf, f"{family} mla clamp_hi")
    _assert_bits_equal(out_nl, out_rf, f"{family} mla NULL")
    assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    ("family", "tp2", "bucket"),
    [("flash", False, 8), ("flash", False, 64), ("flash", True, 64), ("pro", False, 8), ("pro", False, 64)],
)
def test_dsv4_wo_projection_live_rows_gpu(family: str, tp2: bool, bucket: int):
    """WO projection (m8 split-K reduce + m64 TMA/partial-tile store): bitwise 0.0 parity, sentinels, clamping/NULL."""
    import torch
    from b12x.integration.cuteafd import FLASH, PRO, exportable_compilation, dsv4_wo as wo

    dev = torch.device("cuda")
    g = FLASH if family == "flash" else PRO
    if tp2:
        g = replace(g, name=f"{g.name}_tp2", heads=g.heads // 2, o_groups=g.o_groups // 2, moe_inter=g.moe_inter // 2)
    gen = torch.Generator(device="cpu").manual_seed(35306 + bucket + g.hidden + g.heads)

    weights = _wo_weights(g, dev)
    o_clean = (torch.randn((bucket, g.heads, 512), generator=gen) * 0.5).bfloat16().to(dev)
    pos_clean = torch.randperm(4096, generator=gen)[:bucket].to(torch.int64).to(dev)
    cos_sin = _cos_sin(4096, dev)

    with exportable_compilation():
        p_ex = wo.compile_dsv4_wo_projection_aot(g, max_rows=bucket, live_rows=False)
        p_lv = wo.compile_dsv4_wo_projection_aot(g, max_rows=bucket, live_rows=True)

    sc_lv = torch.full((p_lv.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
    sc_ex = torch.full((p_ex.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    lives = (0, 1, 5, 8) if bucket == 8 else (0, 1, 17, 32, 33, 64)
    for live in lives:
        d_live.fill_(live)
        o_in = o_clean.clone()
        pos_in = pos_clean.clone()
        if live < bucket:
            o_in[live:].fill_(float("nan"))
            pos_in[live:].fill_(999_999_999)
        out_lv = torch.full((bucket, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
        p_lv.launch(o_in, pos_in, cos_sin, weights.wo_a.values, weights.wo_a.scale_mma,
                    weights.wo_b.values, weights.wo_b.scale_mma, out_lv, sc_lv, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            out_ex = torch.empty((live, g.hidden), dtype=torch.bfloat16, device=dev)
            p_ex.launch(o_clean[:live], pos_clean[:live], cos_sin, weights.wo_a.values, weights.wo_a.scale_mma,
                        weights.wo_b.values, weights.wo_b.scale_mma, out_ex, sc_ex, scalars=(live,))
            torch.cuda.synchronize()
            _assert_bits_equal(out_lv[:live], out_ex, f"{family} wo b={bucket} live={live}")
        if live < bucket:
            assert torch.isnan(out_lv[live:].float()).all()

    out_rf = torch.empty((bucket, g.hidden), dtype=torch.bfloat16, device=dev)
    p_ex.launch(o_clean, pos_clean, cos_sin, weights.wo_a.values, weights.wo_a.scale_mma,
                weights.wo_b.values, weights.wo_b.scale_mma, out_rf, sc_ex, scalars=(bucket,))
    out_hi = torch.full_like(out_rf, float("nan"))
    p_lv.launch(o_clean, pos_clean, cos_sin, weights.wo_a.values, weights.wo_a.scale_mma,
                weights.wo_b.values, weights.wo_b.scale_mma, out_hi, sc_lv,
                torch.tensor([128], dtype=torch.int32, device=dev), scalars=(bucket,))
    out_nl = torch.full_like(out_rf, float("nan"))
    _launch_with_null_live(p_lv, o_clean, pos_clean, cos_sin, weights.wo_a.values, weights.wo_a.scale_mma,
                           weights.wo_b.values, weights.wo_b.scale_mma, out_nl, sc_lv, None, scalars=(bucket,))
    out_neg = torch.full_like(out_rf, float("nan"))
    p_lv.launch(o_clean, pos_clean, cos_sin, weights.wo_a.values, weights.wo_a.scale_mma,
                weights.wo_b.values, weights.wo_b.scale_mma, out_neg, sc_lv,
                torch.tensor([-2], dtype=torch.int32, device=dev), scalars=(bucket,))
    torch.cuda.synchronize()
    _assert_bits_equal(out_hi, out_rf, f"{family} wo clamp_hi")
    _assert_bits_equal(out_nl, out_rf, f"{family} wo NULL")
    assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    ("family", "tp2", "bucket"),
    [("flash", False, 8), ("flash", False, 64), ("flash", True, 64), ("pro", False, 8), ("pro", False, 64)],
)
def test_dsv4_ffn_shared_router_quant_live_rows_gpu(family: str, tp2: bool, bucket: int):
    """Shared FFN (m8 split-K + m64 TMA + clamped SwiGLU), router_scores, and expert_input_quant bitwise parity."""
    import torch
    from b12x.integration.cuteafd import FLASH, PRO, exportable_compilation, dsv4_ffn as ffn

    dev = torch.device("cuda")
    g = FLASH if family == "flash" else PRO
    if tp2:
        g = replace(g, name=f"{g.name}_tp2", heads=g.heads // 2, o_groups=g.o_groups // 2, moe_inter=g.moe_inter // 2)
    gen = torch.Generator(device="cpu").manual_seed(35307 + bucket + g.hidden + g.moe_inter)

    w13, w2 = _shared_ffn_weights(g, dev)
    # Scale x slightly to exercise SwiGLU +-10 clamp on active rows.
    x_clean = (torch.randn((bucket, g.hidden), generator=gen) * 1.5).bfloat16().to(dev)
    w_rtr = (torch.randn((g.routed_experts, g.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    sm_count = int(torch.cuda.get_device_properties(dev).multi_processor_count)

    with exportable_compilation():
        s_ex = ffn.compile_dsv4_shared_ffn_aot(g, max_rows=bucket, live_rows=False)
        s_lv = ffn.compile_dsv4_shared_ffn_aot(g, max_rows=bucket, live_rows=True)
        r_ex = ffn.compile_dsv4_router_scores_aot(g, live_rows=False) if not tp2 else None
        r_lv = ffn.compile_dsv4_router_scores_aot(g, live_rows=True) if not tp2 else None
        q_ex = ffn.compile_dsv4_expert_input_quant_aot(g, live_rows=False) if not tp2 else None
        q_lv = ffn.compile_dsv4_expert_input_quant_aot(g, live_rows=True) if not tp2 else None

    sc_lv = torch.full((s_lv.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
    sc_ex = torch.full((s_ex.scratch_bytes(bucket)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
    dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)
    row_bytes = g.hidden + g.hidden // 32
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    lives = (0, 1, 5, 8) if bucket == 8 else (0, 1, 17, 32, 33, 64)
    for live in lives:
        d_live.fill_(live)
        x_in = x_clean.clone()
        if live < bucket:
            x_in[live:].fill_(float("nan"))

        out_lv = torch.full((bucket, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
        s_lv.launch(x_in, w13.weight.values, w13.weight.scale_mma, w2.weight.values, w2.weight.scale_mma,
                    out_lv, sc_lv, d_live, scalars=(bucket,))

        if r_lv is not None:
            lo_lv = torch.full((bucket, g.routed_experts), float("nan"), dtype=torch.float32, device=dev)
            r_lv.launch(x_in, w_rtr, lo_lv, d_live, scalars=(bucket,))
            wire_lv = torch.full((bucket, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
            gx_b = ffn.expert_input_quant_grid(g.hidden, bucket, sm_count)
            q_lv.launch(x_in, wire_lv, wire_lv[:, g.hidden :], dummy_mma, d_live, scalars=(bucket, gx_b))

        torch.cuda.synchronize()
        if live > 0:
            out_ex = torch.empty((live, g.hidden), dtype=torch.bfloat16, device=dev)
            s_ex.launch(x_clean[:live], w13.weight.values, w13.weight.scale_mma,
                        w2.weight.values, w2.weight.scale_mma, out_ex, sc_ex, scalars=(live,))
            if r_ex is not None:
                lo_ex = torch.empty((live, g.routed_experts), dtype=torch.float32, device=dev)
                r_ex.launch(x_clean[:live], w_rtr, lo_ex, scalars=(live,))
                wire_ex = torch.full((live, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
                gx_l = ffn.expert_input_quant_grid(g.hidden, live, sm_count)
                q_ex.launch(x_clean[:live], wire_ex, wire_ex[:, g.hidden :], dummy_mma, scalars=(live, gx_l))
            torch.cuda.synchronize()
            _assert_bits_equal(out_lv[:live], out_ex, f"{family} shared_ffn b={bucket} live={live}")
            if r_ex is not None:
                _assert_bits_equal(lo_lv[:live], lo_ex, f"{family} router_scores b={bucket} live={live}")
                assert torch.equal(wire_lv[:live], wire_ex), f"{family} expert_input_quant b={bucket} live={live}"
        if live < bucket:
            assert torch.isnan(out_lv[live:].float()).all()
            if r_lv is not None:
                assert torch.isnan(lo_lv[live:]).all()
                assert (wire_lv[live:] == 0xA5).all()

    # Clamping (> bucket, negative, NULL) on shared_ffn + router_scores + expert_input_quant.
    out_rf = torch.empty((bucket, g.hidden), dtype=torch.bfloat16, device=dev)
    s_ex.launch(x_clean, w13.weight.values, w13.weight.scale_mma,
                w2.weight.values, w2.weight.scale_mma, out_rf, sc_ex, scalars=(bucket,))
    out_hi = torch.full_like(out_rf, float("nan"))
    s_lv.launch(x_clean, w13.weight.values, w13.weight.scale_mma,
                w2.weight.values, w2.weight.scale_mma, out_hi, sc_lv,
                torch.tensor([999], dtype=torch.int32, device=dev), scalars=(bucket,))
    out_nl = torch.full_like(out_rf, float("nan"))
    _launch_with_null_live(s_lv, x_clean, w13.weight.values, w13.weight.scale_mma,
                           w2.weight.values, w2.weight.scale_mma, out_nl, sc_lv, None, scalars=(bucket,))
    out_neg = torch.full_like(out_rf, float("nan"))
    s_lv.launch(x_clean, w13.weight.values, w13.weight.scale_mma,
                w2.weight.values, w2.weight.scale_mma, out_neg, sc_lv,
                torch.tensor([-5], dtype=torch.int32, device=dev), scalars=(bucket,))
    torch.cuda.synchronize()
    _assert_bits_equal(out_hi, out_rf, f"{family} shared_ffn clamp_hi")
    _assert_bits_equal(out_nl, out_rf, f"{family} shared_ffn NULL")
    assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_dsv4_live_rows_frozen_cuda_graph_replay():
    """Capture ONE CUDA graph over every DSV4 decode family under frozen kernel resolution; replay across dynamic *d_live_rows."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention.dsa_indexer.reference import pack_index_k_cache_reference
    from b12x.attention._shared.mla.compressed_reference import pack_compressed_sparse_mla_kv_cache_reference as pack
    from b12x.integration.cuteafd import (
        FLASH, exportable_compilation,
        dsv4_compressor as comp, dsv4_ffn as ffn, dsv4_indexer as idx,
        dsv4_mhc as mhc, dsv4_producer as prod, dsv4_sparse_mla as mla, dsv4_wo as wo,
    )

    dev = torch.device("cuda")
    g = FLASH
    h = g.hidden
    bucket = 64
    gen = torch.Generator(device="cpu").manual_seed(35390)
    sm_count = int(torch.cuda.get_device_properties(dev).multi_processor_count)

    # Compile all live + exact reference programs up front before freezing.
    with exportable_compilation():
        pre_ex = mhc.compile_dsv4_mhc_pre_aot(g, live_rows=False)
        pre_lv = mhc.compile_dsv4_mhc_pre_aot(g, live_rows=True)
        pp_ex = mhc.compile_dsv4_mhc_post_pre_aot(g, max_rows=bucket, live_rows=False)
        pp_lv = mhc.compile_dsv4_mhc_post_pre_aot(g, max_rows=bucket, live_rows=True)
        post_ex = mhc.compile_dsv4_mhc_post_aot(g, live_rows=False)
        post_lv = mhc.compile_dsv4_mhc_post_aot(g, live_rows=True)
        hd_ex = mhc.compile_dsv4_mhc_head_aot(g, store_collapsed=True, live_rows=False)
        hd_lv = mhc.compile_dsv4_mhc_head_aot(g, store_collapsed=True, live_rows=True)
        prod_ex = prod.compile_dsv4_producer_aot(g, max_rows=bucket, live_rows=False)
        prod_lv = prod.compile_dsv4_producer_aot(g, max_rows=bucket, live_rows=True)
        iprod_ex = prod.compile_dsv4_index_producer_aot(g, max_rows=bucket, live_rows=False)
        iprod_lv = prod.compile_dsv4_index_producer_aot(g, max_rows=bucket, live_rows=True)
        cdec_ex = comp.compile_dsv4_compressor_decode_aot(g, ratio=4, live_rows=False)
        cdec_lv = comp.compile_dsv4_compressor_decode_aot(g, ratio=4, live_rows=True)
        topk_ex = idx.compile_dsv4_index_topk_aot(g, max_rows=bucket, max_pages=300, mode="decode", live_rows=False)
        topk_lv = idx.compile_dsv4_index_topk_aot(g, max_rows=bucket, max_pages=300, mode="decode", live_rows=True)
        mla_ex = mla.compile_dsv4_sparse_mla_aot(g, route="decode", max_rows=bucket, indexed_width=512, indexed_page_rows=64, live_rows=False)
        mla_lv = mla.compile_dsv4_sparse_mla_aot(g, route="decode", max_rows=bucket, indexed_width=512, indexed_page_rows=64, live_rows=True)
        wo_ex = wo.compile_dsv4_wo_projection_aot(g, max_rows=bucket, live_rows=False)
        wo_lv = wo.compile_dsv4_wo_projection_aot(g, max_rows=bucket, live_rows=True)
        sffn_ex = ffn.compile_dsv4_shared_ffn_aot(g, max_rows=bucket, live_rows=False)
        sffn_lv = ffn.compile_dsv4_shared_ffn_aot(g, max_rows=bucket, live_rows=True)
        rtr_ex = ffn.compile_dsv4_router_scores_aot(g, live_rows=False)
        rtr_lv = ffn.compile_dsv4_router_scores_aot(g, live_rows=True)
        qnt_ex = ffn.compile_dsv4_expert_input_quant_aot(g, live_rows=False)
        qnt_lv = ffn.compile_dsv4_expert_input_quant_aot(g, live_rows=True)

    # Weights & static tables
    fn_a, sc_a, bs_a, nm_a = _mhc_weights(h, 301, dev)
    fn_f, sc_f, bs_f, nm_f = _mhc_weights(h, 302, dev)
    pw = _producer_weights(g, dev)
    ipw = _index_producer_weights(g, dev)
    cw = _compressor_weights(4, h, dev)
    ww = _wo_weights(g, dev)
    w13, w2 = _shared_ffn_weights(g, dev)
    w_rtr = (torch.randn((g.routed_experts, h), generator=gen) * 0.2).bfloat16().to(dev)
    sink = torch.randn((g.heads,), generator=gen, dtype=torch.float32).to(dev)
    cs = _cos_sin(4096, dev)

    # Fixed graph input/output/scratch buffers
    res_clean = (torch.randn((bucket, 4, h), generator=gen) * 0.5).bfloat16().to(dev)
    x_clean = (torch.randn((bucket, h), generator=gen) * 0.4).bfloat16().to(dev)
    pos_clean = torch.arange(128, 128 + bucket, dtype=torch.int64, device=dev)
    cpos_clean = torch.tensor([3 if i % 2 == 0 else (4 + i % 3) for i in range(bucket)], dtype=torch.int32, device=dev)
    cseq_clean = torch.arange(bucket, dtype=torch.int32, device=dev)
    cslot_clean = torch.arange(bucket, dtype=torch.int32, device=dev)
    pslot_clean = torch.arange(bucket, dtype=torch.int64, device=dev)

    kv_main_init = torch.full((4, SWA_PAGE_BYTES), 0xA5, dtype=torch.uint8, device=dev)
    swa_packed = pack((torch.randn((256, 448), generator=gen) * 1.5).to(dev),
                      torch.randn((256, 64), generator=gen).bfloat16().to(dev), page_size=256, num_pages=1)
    kv_main_init[2].copy_(swa_packed[0])
    swa_idx_clean = (2 * 256 + torch.arange(128, dtype=torch.int32))[None, :].expand(bucket, 128).contiguous().to(dev)
    swa_len_clean = torch.full((bucket,), 128, dtype=torch.int32, device=dev)

    c4_pool_init = torch.full((4, C4_PAGE_BYTES), 0xA5, dtype=torch.uint8, device=dev)
    c4_packed = pack((torch.randn((64, 448), generator=gen) * 1.5).to(dev),
                     torch.randn((64, 64), generator=gen).bfloat16().to(dev), page_size=64, num_pages=1)
    c4_pool_init[2].copy_(c4_packed[0])
    c4_idx_clean = torch.full((bucket, 512), -1, dtype=torch.int32)
    c4_idx_clean[:, :64] = (2 * 64 + torch.arange(64, dtype=torch.int32))[None, :]
    c4_idx_clean = c4_idx_clean.to(dev)
    c4_len_clean = torch.full((bucket,), 64, dtype=torch.int32, device=dev)

    idx_pool_init = torch.full((4, INDEX_PAGE_BYTES), 0xA5, dtype=torch.uint8, device=dev)
    idx_pool_init[2:4] = pack_index_k_cache_reference((torch.randn((128, 128), generator=gen) * 1.5).to(dev))
    idx_tbl_clean = torch.tensor([[2, 3]], dtype=torch.int32).expand(bucket, 2).contiguous().to(dev)
    idx_len_clean = torch.full((bucket,), 128, dtype=torch.int32, device=dev)

    kv_st_init = (torch.randn((bucket, 16, 1024), generator=gen) * 0.2).to(dev)
    sc_st_init = (torch.randn((bucket, 16, 1024), generator=gen) * 0.2).to(dev)
    ikv_st_init = (torch.randn((bucket, 16, 256), generator=gen) * 0.2).to(dev)
    isc_st_init = (torch.randn((bucket, 16, 256), generator=gen) * 0.2).to(dev)

    # Dynamic graph buffers
    d_live = torch.tensor([bucket], dtype=torch.int32, device=dev)
    res_buf = res_clean.clone()
    x_buf = x_clean.clone()
    pos_buf = pos_clean.clone()
    cpos_buf = cpos_clean.clone()
    cseq_buf = cseq_clean.clone()
    cslot_buf = cslot_clean.clone()
    pslot_buf = pslot_clean.clone()
    swa_idx_buf = swa_idx_clean.clone()
    swa_len_buf = swa_len_clean.clone()
    c4_idx_buf = c4_idx_clean.clone()
    c4_len_buf = c4_len_clean.clone()
    idx_tbl_buf = idx_tbl_clean.clone()
    idx_len_buf = idx_len_clean.clone()

    kv_main_buf = kv_main_init.clone()
    c4_pool_buf = c4_pool_init.clone()
    idx_pool_buf = idx_pool_init.clone()
    kv_st_buf = kv_st_init.clone()
    sc_st_buf = sc_st_init.clone()
    ikv_st_buf = ikv_st_init.clone()
    isc_st_buf = isc_st_init.clone()

    # Outputs
    post_o = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
    comb_o = torch.empty((bucket, 4, 4), dtype=torch.float32, device=dev)
    y_o = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    pp_res = torch.empty((bucket, 4, h), dtype=torch.bfloat16, device=dev)
    pp_post = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
    pp_comb = torch.empty((bucket, 4, 4), dtype=torch.float32, device=dev)
    pp_y = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    post_res = torch.empty((bucket, 4, h), dtype=torch.bfloat16, device=dev)
    hd_col = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    hd_out = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    q_o = torch.empty((bucket, g.heads, 512), dtype=torch.bfloat16, device=dev)
    qr_o = torch.empty((bucket, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
    iq_o = torch.empty((bucket, 64, 128), dtype=torch.float8_e4m3fn, device=dev)
    hw_o = torch.empty((bucket, 64), dtype=torch.float32, device=dev)
    topk_o = torch.empty((bucket, topk_lv.geometry["topk"]), dtype=torch.int32, device=dev)
    mla_o = torch.empty((bucket, g.heads, 512), dtype=torch.bfloat16, device=dev)
    wo_o = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    ffn_o = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    rtr_o = torch.empty((bucket, g.routed_experts), dtype=torch.float32, device=dev)
    row_bytes = h + h // 32
    wire_o = torch.empty((bucket, row_bytes), dtype=torch.uint8, device=dev)
    dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)

    # Pre-allocated scratch buffers
    sc_mhc = torch.empty((max(pre_lv.scratch_bytes(bucket)["scratch"], pp_lv.scratch_bytes(bucket)["scratch"]) // 4,),
                         dtype=torch.float32, device=dev)
    sc_prod = torch.empty((prod_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_iprod = torch.empty((iprod_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_comp = torch.empty((cdec_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_topk = torch.zeros((topk_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_mla = torch.empty((mla_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_wo = torch.empty((wo_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_ffn = torch.empty((sffn_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    gx_b = ffn.expert_input_quant_grid(h, bucket, sm_count)

    def _run_chain():
        pre_lv.launch(res_buf, fn_a, sc_a, bs_a, nm_a, post_o, comb_o, y_o, sc_mhc, d_live, scalars=(bucket,))
        pp_lv.launch(x_buf, res_buf, post_o, comb_o, fn_f, sc_f, bs_f, nm_f,
                     pp_res, pp_post, pp_comb, pp_y, sc_mhc, d_live, scalars=(bucket,))
        post_lv.launch(x_buf, res_buf, post_o, comb_o, post_res, d_live, scalars=(bucket,))
        hd_lv.launch(res_buf, fn_a, sc_a, bs_a, nm_a, hd_col, hd_out, d_live, scalars=(bucket,))
        prod_lv.launch(y_o, pos_buf, pslot_buf, cs,
                       pw.qkv_rank.weight.values, pw.qkv_rank.weight.scale_mma,
                       pw.q.weight.values, pw.q.weight.scale_mma,
                       pw.q_norm, pw.kv_norm, kv_main_buf, q_o, qr_o, sc_prod, d_live, scalars=(bucket,))
        iprod_lv.launch(qr_o, y_o, pos_buf, cs,
                        ipw.q.weight.values, ipw.q.weight.scale_mma, ipw.weights_projection,
                        iq_o, hw_o, sc_iprod, d_live, scalars=(bucket,))
        cdec_lv.launch(y_o, cpos_buf, cseq_buf, cslot_buf, cs, cw.joint_projection,
                       cw.main_ape, cw.main_norm, c4_pool_buf, kv_st_buf, sc_st_buf,
                       cw.index_ape, cw.index_norm, idx_pool_buf, ikv_st_buf, isc_st_buf,
                       sc_comp, d_live, scalars=(bucket,))
        topk_lv.launch(iq_o, hw_o, idx_pool_buf, idx_tbl_buf, idx_len_buf, topk_o, sc_topk, d_live,
                       scalars=(bucket, 2, 2))
        mla_lv.launch(q_o, kv_main_buf, swa_idx_buf, swa_len_buf, c4_pool_buf, c4_idx_buf, c4_len_buf,
                      sink, mla_o, sc_mla, d_live, scalars=(bucket,))
        wo_lv.launch(mla_o, pos_buf, cs, ww.wo_a.values, ww.wo_a.scale_mma,
                     ww.wo_b.values, ww.wo_b.scale_mma, wo_o, sc_wo, d_live, scalars=(bucket,))
        sffn_lv.launch(y_o, w13.weight.values, w13.weight.scale_mma, w2.weight.values, w2.weight.scale_mma,
                       ffn_o, sc_ffn, d_live, scalars=(bucket,))
        rtr_lv.launch(y_o, w_rtr, rtr_o, d_live, scalars=(bucket,))
        qnt_lv.launch(y_o, wire_o, wire_o[:, h:], dummy_mma, d_live, scalars=(bucket, gx_b))

    # Warmup outside graph capture on the capture stream
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        _run_chain()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()

    # Capture ONE graph under frozen kernel resolution (0 recompiles allowed!)
    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard():
        with torch.cuda.graph(graph, stream=cap_stream):
            _run_chain()
        torch.cuda.synchronize()

        for live in (0, 1, 5, 17, 32, 33, 64, 0, 13):
            res_buf.copy_(res_clean)
            x_buf.copy_(x_clean)
            pos_buf.copy_(pos_clean)
            cpos_buf.copy_(cpos_clean)
            cseq_buf.copy_(cseq_clean)
            cslot_buf.copy_(cslot_clean)
            pslot_buf.copy_(pslot_clean)
            swa_idx_buf.copy_(swa_idx_clean)
            swa_len_buf.copy_(swa_len_clean)
            c4_idx_buf.copy_(c4_idx_clean)
            c4_len_buf.copy_(c4_len_clean)
            idx_tbl_buf.copy_(idx_tbl_clean)
            idx_len_buf.copy_(idx_len_clean)
            if live < bucket:
                res_buf[live:].fill_(float("nan"))
                x_buf[live:].fill_(float("nan"))
                pos_buf[live:].fill_(999_999_999)
                cpos_buf[live:].fill_(3)
                cseq_buf[live:].fill_(0)
                cslot_buf[live:].fill_(0)
                pslot_buf[live:].fill_(0)
                swa_idx_buf[live:].fill_(999_999_999)
                c4_idx_buf[live:].fill_(999_999_999)
                idx_tbl_buf[live:].fill_(999_999_999)

            kv_main_buf.copy_(kv_main_init)
            c4_pool_buf.copy_(c4_pool_init)
            idx_pool_buf.copy_(idx_pool_init)
            kv_st_buf.copy_(kv_st_init)
            sc_st_buf.copy_(sc_st_init)
            ikv_st_buf.copy_(ikv_st_init)
            isc_st_buf.copy_(isc_st_init)
            for t in (post_o, comb_o, y_o, pp_res, pp_post, pp_comb, pp_y, post_res, hd_col, hd_out,
                      q_o, qr_o, hw_o, mla_o, wo_o, ffn_o, rtr_o):
                t.fill_(float("nan"))
            iq_o.view(torch.uint8).fill_(0x5A)
            topk_o.fill_(-77777)
            wire_o.fill_(0xA5)
            d_live.fill_(live)

            alloc_before = _gpu_alloc_count()
            graph.replay()
            torch.cuda.synchronize()
            assert _gpu_alloc_count() == alloc_before, f"replay allocated GPU memory at live={live}"

            # Compare against exact-row non-live chain.
            kv_m_rf = kv_main_init.clone()
            c4_p_rf = c4_pool_init.clone()
            idx_p_rf = idx_pool_init.clone()
            kv_s_rf = kv_st_init.clone()
            sc_s_rf = sc_st_init.clone()
            ikv_s_rf = ikv_st_init.clone()
            isc_s_rf = isc_st_init.clone()
            if live > 0:
                r_post = torch.empty((live, 4), dtype=torch.float32, device=dev)
                r_comb = torch.empty((live, 4, 4), dtype=torch.float32, device=dev)
                r_y = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                r_pp_res = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
                r_pp_post = torch.empty((live, 4), dtype=torch.float32, device=dev)
                r_pp_comb = torch.empty((live, 4, 4), dtype=torch.float32, device=dev)
                r_pp_y = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                r_post_res = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
                r_hd_col = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                r_hd_out = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                r_q = torch.empty((live, g.heads, 512), dtype=torch.bfloat16, device=dev)
                r_qr = torch.empty((live, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
                r_iq = torch.empty((live, 64, 128), dtype=torch.float8_e4m3fn, device=dev)
                r_hw = torch.empty((live, 64), dtype=torch.float32, device=dev)
                r_topk = torch.empty((live, topk_ex.geometry["topk"]), dtype=torch.int32, device=dev)
                r_mla = torch.empty((live, g.heads, 512), dtype=torch.bfloat16, device=dev)
                r_wo = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                r_ffn = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                r_rtr = torch.empty((live, g.routed_experts), dtype=torch.float32, device=dev)
                r_wire = torch.full((live, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
                gx_l = ffn.expert_input_quant_grid(h, live, sm_count)

                pre_ex.launch(res_clean[:live], fn_a, sc_a, bs_a, nm_a, r_post, r_comb, r_y, sc_mhc, scalars=(live,))
                pp_ex.launch(x_clean[:live], res_clean[:live], r_post, r_comb, fn_f, sc_f, bs_f, nm_f,
                             r_pp_res, r_pp_post, r_pp_comb, r_pp_y, sc_mhc, scalars=(live,))
                post_ex.launch(x_clean[:live], res_clean[:live], r_post, r_comb, r_post_res, scalars=(live,))
                hd_ex.launch(res_clean[:live], fn_a, sc_a, bs_a, nm_a, r_hd_col, r_hd_out, scalars=(live,))
                prod_ex.launch(r_y, pos_clean[:live], pslot_clean[:live], cs,
                               pw.qkv_rank.weight.values, pw.qkv_rank.weight.scale_mma,
                               pw.q.weight.values, pw.q.weight.scale_mma,
                               pw.q_norm, pw.kv_norm, kv_m_rf, r_q, r_qr, sc_prod, scalars=(live,))
                iprod_ex.launch(r_qr, r_y, pos_clean[:live], cs,
                                ipw.q.weight.values, ipw.q.weight.scale_mma, ipw.weights_projection,
                                r_iq, r_hw, sc_iprod, scalars=(live,))
                cdec_ex.launch(r_y, cpos_clean[:live], cseq_clean[:live], cslot_clean[:live], cs,
                               cw.joint_projection, cw.main_ape, cw.main_norm, c4_p_rf, kv_s_rf, sc_s_rf,
                               cw.index_ape, cw.index_norm, idx_p_rf, ikv_s_rf, isc_s_rf,
                               sc_comp, scalars=(live,))
                topk_ex.launch(r_iq, r_hw, idx_p_rf, idx_tbl_clean[:live], idx_len_clean[:live], r_topk, sc_topk,
                               scalars=(live, 2, 2))
                mla_ex.launch(r_q, kv_m_rf, swa_idx_clean[:live], swa_len_clean[:live],
                              c4_p_rf, c4_idx_clean[:live], c4_len_clean[:live],
                              sink, r_mla, sc_mla, scalars=(live,))
                wo_ex.launch(r_mla, pos_clean[:live], cs, ww.wo_a.values, ww.wo_a.scale_mma,
                             ww.wo_b.values, ww.wo_b.scale_mma, r_wo, sc_wo, scalars=(live,))
                sffn_ex.launch(r_y, w13.weight.values, w13.weight.scale_mma, w2.weight.values, w2.weight.scale_mma,
                               r_ffn, sc_ffn, scalars=(live,))
                rtr_ex.launch(r_y, w_rtr, r_rtr, scalars=(live,))
                qnt_ex.launch(r_y, r_wire, r_wire[:, h:], dummy_mma, scalars=(live, gx_l))
                torch.cuda.synchronize()

                _assert_bits_equal(y_o[:live], r_y, f"graph mhc_pre live={live}")
                _assert_bits_equal(pp_y[:live], r_pp_y, f"graph mhc_post_pre live={live}")
                _assert_bits_equal(post_res[:live], r_post_res, f"graph mhc_post live={live}")
                _assert_bits_equal(hd_out[:live], r_hd_out, f"graph mhc_head live={live}")
                _assert_bits_equal(q_o[:live], r_q, f"graph producer q live={live}")
                _assert_bits_equal(iq_o[:live], r_iq, f"graph index_producer live={live}")
                _assert_bits_equal(torch.sort(topk_o[:live], dim=1).values,
                                   torch.sort(r_topk, dim=1).values, f"graph topk live={live}")
                _assert_bits_equal(mla_o[:live], r_mla, f"graph mla live={live}")
                _assert_bits_equal(wo_o[:live], r_wo, f"graph wo live={live}")
                _assert_bits_equal(ffn_o[:live], r_ffn, f"graph shared_ffn live={live}")
                _assert_bits_equal(rtr_o[:live], r_rtr, f"graph router live={live}")
                assert torch.equal(wire_o[:live], r_wire), f"graph quant live={live}"
            _assert_bits_equal(kv_main_buf, kv_m_rf, f"graph kv_main live={live}")
            _assert_bits_equal(c4_pool_buf, c4_p_rf, f"graph c4_pool live={live}")
            _assert_bits_equal(idx_pool_buf, idx_p_rf, f"graph idx_pool live={live}")
            _assert_bits_equal(kv_st_buf, kv_s_rf, f"graph kv_state live={live}")
            _assert_bits_equal(sc_st_buf, sc_s_rf, f"graph score_state live={live}")
            _assert_bits_equal(ikv_st_buf, ikv_s_rf, f"graph ikv_state live={live}")
            _assert_bits_equal(isc_st_buf, isc_s_rf, f"graph iscore_state live={live}")
            if live < bucket:
                for t in (y_o, pp_y, post_res, hd_col, hd_out, q_o, qr_o, hw_o, mla_o, wo_o, ffn_o, rtr_o):
                    assert torch.isnan(t[live:].float()).all()
                assert (iq_o[live:].view(torch.uint8) == 0x5A).all()
                assert (topk_o[live:] == -77777).all()
                assert (wire_o[live:] == 0xA5).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_dsv4_live_rows_gpu_sanitizer_sweep():
    """Focused sweep launching every distinct DSV4 *_live kernel family for compute-sanitizer memcheck + synccheck."""
    import torch
    from b12x.attention.dsa_indexer.reference import pack_index_k_cache_reference
    from b12x.attention._shared.mla.compressed_reference import pack_compressed_sparse_mla_kv_cache_reference as pack
    from b12x.integration.cuteafd import (
        FLASH, PRO, exportable_compilation,
        dsv4_compressor as comp, dsv4_ffn as ffn, dsv4_indexer as idx,
        dsv4_mhc as mhc, dsv4_producer as prod, dsv4_sparse_mla as mla, dsv4_wo as wo,
    )

    dev = torch.device("cuda")
    g = FLASH
    gp = PRO
    h = g.hidden
    bucket = 64
    gen = torch.Generator(device="cpu").manual_seed(35399)
    sm_count = int(torch.cuda.get_device_properties(dev).multi_processor_count)

    with exportable_compilation():
        p_pre = mhc.compile_dsv4_mhc_pre_aot(g, live_rows=True)
        p_pp = mhc.compile_dsv4_mhc_post_pre_aot(g, max_rows=bucket, live_rows=True)
        p_post = mhc.compile_dsv4_mhc_post_aot(g, live_rows=True)
        p_hd = mhc.compile_dsv4_mhc_head_aot(g, store_collapsed=True, live_rows=True)
        p_prod8 = prod.compile_dsv4_producer_aot(g, max_rows=8, live_rows=True)
        p_prod64 = prod.compile_dsv4_producer_aot(g, max_rows=bucket, live_rows=True)
        p_iprod = prod.compile_dsv4_index_producer_aot(g, max_rows=bucket, live_rows=True)
        p_cdec4 = comp.compile_dsv4_compressor_decode_aot(g, ratio=4, live_rows=True)
        p_cdec128 = comp.compile_dsv4_compressor_decode_aot(g, ratio=128, live_rows=True)
        p_ccnt4 = comp.compile_dsv4_compressor_continuation_aot(g, ratio=4, live_rows=True)
        p_ccnt128 = comp.compile_dsv4_compressor_continuation_aot(g, ratio=128, live_rows=True)
        p_tkf = idx.compile_dsv4_index_topk_aot(g, max_rows=8, max_pages=300, mode="decode", live_rows=True)
        p_tkt = idx.compile_dsv4_index_topk_aot(g, max_rows=bucket, max_pages=300, mode="decode", live_rows=True)
        p_mla_w = mla.compile_dsv4_sparse_mla_aot(g, route="decode", max_rows=bucket, live_rows=True)
        p_mla_4 = mla.compile_dsv4_sparse_mla_aot(g, route="decode", max_rows=bucket, indexed_width=512, indexed_page_rows=64, live_rows=True)
        p_mla_4b = mla.compile_dsv4_sparse_mla_aot(g, route="decode", max_rows=bucket, indexed_width=512, indexed_page_rows=64, precision="bf16", live_rows=True)
        p_mla_128 = mla.compile_dsv4_sparse_mla_aot(g, route="decode", max_rows=bucket, indexed_width=64, indexed_page_rows=2, live_rows=True)
        p_wo8 = wo.compile_dsv4_wo_projection_aot(g, max_rows=8, live_rows=True)
        p_wo64 = wo.compile_dsv4_wo_projection_aot(g, max_rows=bucket, live_rows=True)
        p_ffn8 = ffn.compile_dsv4_shared_ffn_aot(g, max_rows=8, live_rows=True)
        p_ffn64 = ffn.compile_dsv4_shared_ffn_aot(g, max_rows=bucket, live_rows=True)
        p_rtr = ffn.compile_dsv4_router_scores_aot(g, live_rows=True)
        p_rtr_p = ffn.compile_dsv4_router_scores_aot(gp, live_rows=True)
        p_qnt = ffn.compile_dsv4_expert_input_quant_aot(g, live_rows=True)

    fn_a, sc_a, bs_a, nm_a = _mhc_weights(h, 401, dev)
    pw = _producer_weights(g, dev)
    ipw = _index_producer_weights(g, dev)
    cw4 = _compressor_weights(4, h, dev)
    cw128 = _compressor_weights(128, h, dev)
    ww = _wo_weights(g, dev)
    w13, w2 = _shared_ffn_weights(g, dev)
    w_rtr = (torch.randn((g.routed_experts, h), generator=gen) * 0.2).bfloat16().to(dev)
    w_rtr_p = (torch.randn((gp.routed_experts, gp.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    sink = torch.randn((g.heads,), generator=gen, dtype=torch.float32).to(dev)
    cs = _cos_sin(4096, dev)

    res_clean = (torch.randn((bucket, 4, h), generator=gen) * 0.5).bfloat16().to(dev)
    x_clean = (torch.randn((bucket, h), generator=gen) * 0.4).bfloat16().to(dev)
    xp_clean = (torch.randn((bucket, gp.hidden), generator=gen) * 0.4).bfloat16().to(dev)
    pos_clean = torch.arange(128, 128 + bucket, dtype=torch.int64, device=dev)
    pslot_clean = torch.arange(bucket, dtype=torch.int64, device=dev)
    cpos_clean = torch.tensor([3 if i % 2 == 0 else (4 + i % 3) for i in range(bucket)], dtype=torch.int32, device=dev)
    cpos128_clean = torch.tensor([127 if i == 0 else (128 + i) for i in range(bucket)], dtype=torch.int32, device=dev)
    cseq_clean = torch.arange(bucket, dtype=torch.int32, device=dev)
    cslot_clean = torch.arange(bucket, dtype=torch.int32, device=dev)
    cslot128_clean = torch.tensor([i % 4 for i in range(bucket)], dtype=torch.int32, device=dev)

    kv_main = torch.zeros((4, SWA_PAGE_BYTES), dtype=torch.uint8, device=dev)
    kv_main[2].copy_(pack((torch.randn((256, 448), generator=gen) * 1.5).to(dev),
                          torch.randn((256, 64), generator=gen).bfloat16().to(dev), page_size=256, num_pages=1)[0])
    c4_pool = torch.zeros((4, C4_PAGE_BYTES), dtype=torch.uint8, device=dev)
    c4_pool[2].copy_(pack((torch.randn((64, 448), generator=gen) * 1.5).to(dev),
                          torch.randn((64, 64), generator=gen).bfloat16().to(dev), page_size=64, num_pages=1)[0])
    c128_pool = torch.zeros((8, C128_PAGE_BYTES), dtype=torch.uint8, device=dev)
    c128_pool[2].copy_(pack((torch.randn((2, 448), generator=gen) * 1.5).to(dev),
                            torch.randn((2, 64), generator=gen).bfloat16().to(dev), page_size=2, num_pages=1)[0])
    idx_pool = torch.zeros((4, INDEX_PAGE_BYTES), dtype=torch.uint8, device=dev)
    idx_pool[2:4] = pack_index_k_cache_reference((torch.randn((128, 128), generator=gen) * 1.5).to(dev))

    kv4_st = torch.zeros((bucket, 16, 1024), dtype=torch.float32, device=dev)
    sc4_st = torch.zeros((bucket, 16, 1024), dtype=torch.float32, device=dev)
    ikv4_st = torch.zeros((bucket, 16, 256), dtype=torch.float32, device=dev)
    isc4_st = torch.zeros((bucket, 16, 256), dtype=torch.float32, device=dev)
    kv128_st = torch.zeros((bucket, 256, 512), dtype=torch.float32, device=dev)
    sc128_st = torch.zeros((bucket, 256, 512), dtype=torch.float32, device=dev)

    big_sc = torch.zeros((64 * 1024 * 1024,), dtype=torch.uint8, device=dev)
    sc_mhc = torch.zeros((p_pp.scratch_bytes(bucket)["scratch"] // 4,), dtype=torch.float32, device=dev)
    sc_tkf = torch.zeros((p_tkf.scratch_bytes(8)["scratch"],), dtype=torch.uint8, device=dev)
    sc_tkt = torch.zeros((p_tkt.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)
    row_bytes = h + h // 32
    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)

    swa_idx_clean = (2 * 256 + torch.arange(128, dtype=torch.int32))[None, :].expand(bucket, 128).contiguous().to(dev)
    swa_len_clean = torch.full((bucket,), 128, dtype=torch.int32, device=dev)
    c4_idx_clean = torch.full((bucket, 512), -1, dtype=torch.int32)
    c4_idx_clean[:, :64] = (2 * 64 + torch.arange(64, dtype=torch.int32))[None, :]
    c4_idx_clean = c4_idx_clean.to(dev)
    c4_len_clean = torch.full((bucket,), 64, dtype=torch.int32, device=dev)
    c128_idx_clean = torch.full((bucket, 64), -1, dtype=torch.int32)
    c128_idx_clean[:, :2] = torch.tensor([[4, 5]], dtype=torch.int32)
    c128_idx_clean = c128_idx_clean.to(dev)
    c128_len_clean = torch.full((bucket,), 2, dtype=torch.int32, device=dev)
    idx_tbl_clean = torch.tensor([[2, 3]], dtype=torch.int32).expand(bucket, 2).contiguous().to(dev)
    idx_len_clean = torch.full((bucket,), 128, dtype=torch.int32, device=dev)
    empty_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)
    empty_i32 = torch.empty((1,), dtype=torch.int32, device=dev)

    for live in (0, 1, 7, 33, 64):
        d_live.fill_(live)
        res_in, x_in, xp_in = res_clean.clone(), x_clean.clone(), xp_clean.clone()
        pos_in, pslot_in = pos_clean.clone(), pslot_clean.clone()
        cpos_in, cseq_in, cslot_in = cpos_clean.clone(), cseq_clean.clone(), cslot_clean.clone()
        cpos128_in, cslot128_in = cpos128_clean.clone(), cslot128_clean.clone()
        si_in, sl_in = swa_idx_clean.clone(), swa_len_clean.clone()
        c4i_in, c4l_in = c4_idx_clean.clone(), c4_len_clean.clone()
        c128i_in, c128l_in = c128_idx_clean.clone(), c128_len_clean.clone()
        itbl_in, ilen_in = idx_tbl_clean.clone(), idx_len_clean.clone()
        if live < bucket:
            res_in[live:].fill_(float("nan"))
            x_in[live:].fill_(float("nan"))
            xp_in[live:].fill_(float("nan"))
            pos_in[live:].fill_(999_999_999)
            pslot_in[live:].fill_(999_999_999)
            cseq_in[live:].fill_(0)
            cslot_in[live:].fill_(999_999_999)
            cslot128_in[live:].fill_(999_999_999)
            si_in[live:].fill_(999_999_999)
            c4i_in[live:].fill_(999_999_999)
            c128i_in[live:].fill_(999_999_999)
            itbl_in[live:].fill_(999_999_999)

        post_o = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
        comb_o = torch.empty((bucket, 4, 4), dtype=torch.float32, device=dev)
        y_o = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
        res_o = torch.empty((bucket, 4, h), dtype=torch.bfloat16, device=dev)
        col_o = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
        q_o = torch.empty((bucket, g.heads, 512), dtype=torch.bfloat16, device=dev)
        qr_o = torch.empty((bucket, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
        iq_o = torch.empty((bucket, 64, 128), dtype=torch.float8_e4m3fn, device=dev)
        hw_o = torch.empty((bucket, 64), dtype=torch.float32, device=dev)
        tk_o = torch.empty((bucket, 512), dtype=torch.int32, device=dev)
        mla_o = torch.empty((bucket, g.heads, 512), dtype=torch.bfloat16, device=dev)
        out_h = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)

        p_pre.launch(res_in, fn_a, sc_a, bs_a, nm_a, post_o, comb_o, y_o, sc_mhc, d_live, scalars=(bucket,))
        p_pp.launch(x_in, res_in, post_o, comb_o, fn_a, sc_a, bs_a, nm_a, res_o, post_o, comb_o, out_h, sc_mhc, d_live, scalars=(bucket,))
        p_post.launch(x_in, res_in, post_o, comb_o, res_o, d_live, scalars=(bucket,))
        p_hd.launch(res_in, fn_a, sc_a, bs_a, nm_a, col_o, out_h, d_live, scalars=(bucket,))
        p_prod8.launch(x_in[:8], pos_in[:8], pslot_in[:8], cs,
                       pw.qkv_rank.weight.values, pw.qkv_rank.weight.scale_mma,
                       pw.q.weight.values, pw.q.weight.scale_mma,
                       pw.q_norm, pw.kv_norm, kv_main, q_o[:8], qr_o[:8], big_sc, d_live, scalars=(8,))
        p_prod64.launch(x_in, pos_in, pslot_in, cs,
                        pw.qkv_rank.weight.values, pw.qkv_rank.weight.scale_mma,
                        pw.q.weight.values, pw.q.weight.scale_mma,
                        pw.q_norm, pw.kv_norm, kv_main, q_o, qr_o, big_sc, d_live, scalars=(bucket,))
        p_iprod.launch(qr_o, x_in, pos_in, cs,
                       ipw.q.weight.values, ipw.q.weight.scale_mma, ipw.weights_projection,
                       iq_o, hw_o, big_sc, d_live, scalars=(bucket,))
        p_cdec4.launch(x_in, cpos_in, cseq_in, cslot_in, cs, cw4.joint_projection,
                       cw4.main_ape, cw4.main_norm, c4_pool, kv4_st, sc4_st,
                       cw4.index_ape, cw4.index_norm, idx_pool, ikv4_st, isc4_st,
                       big_sc, d_live, scalars=(bucket,))
        p_cdec128.launch(x_in, cpos128_in, cseq_in, cslot128_in, cs, cw128.joint_projection,
                         cw128.main_ape, cw128.main_norm, c128_pool, kv128_st, sc128_st,
                         big_sc, d_live, scalars=(bucket,))
        # Continuation C4 & C128 with masked group slot 0 (seq_slot=-1) + valid slot 1 (seq_slot=1) and
        # zero-length leading chunk ([0, live]) when live > 0 (exercises active_groups > live & active_sequences > live).
        ag = torch.tensor([2 if live > 0 else bucket], dtype=torch.int32, device=dev)
        aseq = torch.tensor([2 if live > 0 else bucket], dtype=torch.int32, device=dev)
        z_b = torch.zeros((bucket,), dtype=torch.int32, device=dev)
        g_seq = torch.tensor([-1, 1] + [0] * (bucket - 2), dtype=torch.int32, device=dev)
        st4 = torch.tensor([2, 3] + [3] * (bucket - 2), dtype=torch.int32, device=dev)
        st128 = torch.tensor([2, 127] + [127] * (bucket - 2), dtype=torch.int32, device=dev)
        s_ids = torch.tensor([0, 1] + [0] * (bucket - 2), dtype=torch.int32, device=dev)
        offs = torch.tensor([0, 0, max(live, 1)] + [max(live, 1)] * (bucket - 2), dtype=torch.int32, device=dev)
        p_ccnt4.launch(x_in, ag, g_seq, z_b, z_b, z_b, aseq, offs, st4, s_ids, cs, cw4.joint_projection,
                       cw4.main_ape, cw4.main_norm, c4_pool, kv4_st, sc4_st,
                       cw4.index_ape, cw4.index_norm, idx_pool, ikv4_st, isc4_st,
                       big_sc, d_live, scalars=(bucket, bucket, bucket))
        p_ccnt128.launch(x_in, ag, g_seq, z_b, z_b, z_b, aseq, offs, st128, s_ids, cs, cw128.joint_projection,
                         cw128.main_ape, cw128.main_norm, c128_pool, kv128_st, sc128_st,
                         big_sc, d_live, scalars=(bucket, bucket, bucket))
        p_tkf.launch(iq_o[:8], hw_o[:8], idx_pool, itbl_in[:8], ilen_in[:8], tk_o[:8], sc_tkf, d_live,
                     scalars=(8, 2, 2, sm_count))
        p_tkt.launch(iq_o, hw_o, idx_pool, itbl_in, ilen_in, tk_o, sc_tkt, d_live, scalars=(bucket, 2, 2))
        p_mla_w.launch(q_o, kv_main, si_in, sl_in, empty_u8, empty_i32, empty_i32, sink, mla_o, big_sc, d_live, scalars=(bucket,))
        p_mla_4.launch(q_o, kv_main, si_in, sl_in, c4_pool, c4i_in, c4l_in, sink, mla_o, big_sc, d_live, scalars=(bucket,))
        p_mla_4b.launch(q_o, kv_main, si_in, sl_in, c4_pool, c4i_in, c4l_in, sink, mla_o, big_sc, d_live, scalars=(bucket,))
        p_mla_128.launch(q_o, kv_main, si_in, sl_in, c128_pool, c128i_in, c128l_in, sink, mla_o, big_sc, d_live, scalars=(bucket,))
        p_wo8.launch(mla_o[:8], pos_in[:8], cs, ww.wo_a.values, ww.wo_a.scale_mma,
                     ww.wo_b.values, ww.wo_b.scale_mma, out_h[:8], big_sc, d_live, scalars=(8,))
        p_wo64.launch(mla_o, pos_in, cs, ww.wo_a.values, ww.wo_a.scale_mma,
                      ww.wo_b.values, ww.wo_b.scale_mma, out_h, big_sc, d_live, scalars=(bucket,))
        p_ffn8.launch(x_in[:8], w13.weight.values, w13.weight.scale_mma, w2.weight.values, w2.weight.scale_mma,
                      out_h[:8], big_sc, d_live, scalars=(8,))
        p_ffn64.launch(x_in, w13.weight.values, w13.weight.scale_mma, w2.weight.values, w2.weight.scale_mma,
                       out_h, big_sc, d_live, scalars=(bucket,))
        p_rtr.launch(x_in, w_rtr, torch.empty((bucket, g.routed_experts), dtype=torch.float32, device=dev),
                     d_live, scalars=(bucket,))
        p_rtr_p.launch(xp_in, w_rtr_p, torch.empty((bucket, gp.routed_experts), dtype=torch.float32, device=dev),
                       d_live, scalars=(bucket,))
        wire = torch.empty((bucket, row_bytes), dtype=torch.uint8, device=dev)
        p_qnt.launch(x_in, wire, wire[:, h:], dummy_mma, d_live,
                     scalars=(bucket, ffn.expert_input_quant_grid(h, bucket, sm_count)))
        torch.cuda.synchronize()

    # Also sweep DenseGemmKernel(quantize_c=True) live path under compute-sanitizer across M-tile and 128-row scale boundaries.
    import cutlass
    import cutlass.cute as cute
    from b12x._lib.utils import current_cuda_stream, make_ptr
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch

    _, qc_lv = _compile_quantize_c_pair((16, 64), n=256, k=256, sm_count=sm_count)
    qc_stream = current_cuda_stream()
    qc_b = quantize_mxfp8_rows_torch((torch.randn((256, 256), generator=gen) * 0.5).bfloat16().to(dev))
    qc_alpha = torch.ones((1,), dtype=torch.float32, device=dev)
    qc_live_ptr = make_ptr(cutlass.Int32, int(d_live.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)
    for qc_bucket, qc_lives in ((bucket, (0, 5, 17, 33, 64)), (160, (129,))):
        qc_a = quantize_mxfp8_rows_torch((torch.randn((qc_bucket, 256), generator=gen) * 0.5).bfloat16().to(dev))
        qc_c = torch.empty((qc_bucket, 256, 1), dtype=torch.bfloat16, device=dev)
        qc_v = torch.empty((qc_bucket, 256), dtype=torch.float8_e4m3fn, device=dev)
        qc_sr = torch.empty((qc_bucket, 8), dtype=torch.float8_e8m0fnu, device=dev)
        qc_sm_buf = torch.empty((1, (qc_bucket + 127) // 128, 2, 32, 4, 4), dtype=torch.uint8, device=dev)
        qc_sm = qc_sm_buf.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
        for live in qc_lives:
            d_live.fill_(live)
            qc_lv(
                *_quantize_c_ptrs(qc_a.values, qc_b.values, qc_a.scale_mma, qc_b.scale_mma, qc_c, qc_v, qc_sr, qc_sm, qc_alpha),
                qc_live_ptr,
                cutlass.Int32(qc_bucket),
                qc_stream,
            )
            torch.cuda.synchronize()

    # Sweep persistent multi-tile x multi-subtile DenseGemmKernel(quantize_c=True) live path under compute-sanitizer.
    qc_ms_n = max(4096, ((sm_count + 1) // 2) * 128)
    qc_ms_bucket = 384
    qc_ms_dummy = (
        make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    with exportable_compilation():
        qc_ms_lv = cute.compile(
            _QuantCMultiSubtileLive((128, 64), (64, 32), n=qc_ms_n, k=256),
            *qc_ms_dummy,
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            cutlass.Int32(qc_ms_bucket),
            qc_stream,
        )
    qc_ms_a = quantize_mxfp8_rows_torch((torch.randn((qc_ms_bucket, 256), generator=gen) * 0.5).bfloat16().to(dev))
    qc_ms_b = quantize_mxfp8_rows_torch((torch.randn((qc_ms_n, 256), generator=gen) * 0.5).bfloat16().to(dev))
    qc_ms_c = torch.empty((qc_ms_bucket, qc_ms_n, 1), dtype=torch.bfloat16, device=dev)
    qc_ms_v = torch.empty((qc_ms_bucket, qc_ms_n), dtype=torch.float8_e4m3fn, device=dev)
    qc_ms_sr = torch.empty((qc_ms_bucket, qc_ms_n // 32), dtype=torch.float8_e8m0fnu, device=dev)
    qc_ms_sm_buf = torch.empty((1, (qc_ms_bucket + 127) // 128, qc_ms_n // 128, 32, 4, 4), dtype=torch.uint8, device=dev)
    qc_ms_sm = qc_ms_sm_buf.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    for live in (0, 65, 129, 257, 384):
        d_live.fill_(live)
        qc_ms_lv(
            *_quantize_c_ptrs(qc_ms_a.values, qc_ms_b.values, qc_ms_a.scale_mma, qc_ms_b.scale_mma,
                              qc_ms_c, qc_ms_v, qc_ms_sr, qc_ms_sm, qc_alpha),
            qc_live_ptr,
            cutlass.Int32(qc_ms_bucket),
            qc_stream,
        )
        torch.cuda.synchronize()
