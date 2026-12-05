"""CPU-only AST and ABI verification for Kimi PMUL1x-F16 K1.5 AOT wrappers and kernels."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = ROOT / "b12x/integration/cuteafd"
KERNEL_PATH = ROOT / "b12x/moe/_shared/kernels/w4a16/pmul_k1p5.py"
GLUE_PATH = INTEGRATION / "pmul_glue.py"
A16_PATH = INTEGRATION / "pmul.py"
CONTRACT_PATH = INTEGRATION / "pmul_contract.py"


def _load_contract():
    spec = importlib.util.spec_from_file_location("_pmul_contract_aot_cpu", CONTRACT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pc = _load_contract()


def _call_params(path: Path, cls_name: str) -> tuple[str, ...]:
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    call = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    return tuple(arg.arg for arg in call.args.args[1:])


@pytest.mark.parametrize("schedule,cls_name", [
    (pc.Schedule.DECODE, "_PmulGroup"),
    (pc.Schedule.PREFILL, "_PmulGroup"),
    (pc.Schedule.SEGMENTS, "_PmulGroupSegments"),
])
def test_group_wrapper_signature_matches_contract(schedule, cls_name):
    grp_ptrs, _ = pc.operands(schedule)
    grp_sc, _ = pc.scalars(schedule)
    expected = grp_ptrs + tuple(s.name for s in grp_sc) + ("stream",)
    assert _call_params(GLUE_PATH, cls_name) == expected


@pytest.mark.parametrize("schedule,cls_name", [
    (pc.Schedule.DECODE, "_PmulA16Pointers"),
    (pc.Schedule.PREFILL, "_PmulA16Pointers"),
    (pc.Schedule.SEGMENTS, "_PmulA16SegmentPointers"),
])
def test_a16_wrapper_signature_matches_contract(schedule, cls_name):
    _, a16_ptrs = pc.operands(schedule)
    _, a16_sc = pc.scalars(schedule)
    expected = a16_ptrs + tuple(s.name for s in a16_sc) + ("stream",)
    assert _call_params(A16_PATH, cls_name) == expected


def test_pmul_kernels_have_no_glm_e4m3_rounding_or_dense_cache():
    kernel_src = KERNEL_PATH.read_text()
    glue_src = GLUE_PATH.read_text()
    assert "_e4m3_round_half2" not in kernel_src
    assert "_e4m3_round_half2" not in glue_src
    assert "fc1_splits" not in kernel_src
    assert "shf.r.wrap.b32" in kernel_src
    assert "0x13755ec1" in kernel_src and "0xf8d9b559" in kernel_src
    # Grouping must stay <=256 threads (GROUP_THREADS), never launch expert_domain=1024 threads.
    assert "block=(GROUP_THREADS, 1, 1)" in glue_src
    assert "block=(self.expert_domain" not in glue_src
    assert "atom.shared.add.u32" in glue_src
    # 64-bit tile byte addressing required.
    assert "tile.to(Int64) * Int64(TILE_BYTES)" in kernel_src


def test_legacy_glm_exlr8_files_untouched():
    # Ensure legacy GLM EXLR8 modules were not modified with Kimi PMUL names.
    for rel in ("b12x/integration/cuteafd/exlr8.py", "b12x/integration/cuteafd/exlr8_glue.py"):
        text = (ROOT / rel).read_text()
        assert "pmul1x" not in text and "kimi_pmul1x" not in text
