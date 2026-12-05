"""CPU-only AST and ABI verification for Kimi PMUL1x-F16 K1.5 AOT wrappers and kernels."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = ROOT / "b12x/integration/cuteafd"
KERNEL_PATH = ROOT / "b12x/moe/_shared/kernels/w4a16/pmul_k1p5.py"
GLUE_PATH = INTEGRATION / "pmul_glue.py"
A16_PATH = INTEGRATION / "pmul.py"
CONTRACT_PATH = INTEGRATION / "pmul_contract.py"
EXPORT_SCRIPT_PATH = ROOT / "scripts/export_kimi_pmul_k1p5_aot.py"
QUALIFY_SCRIPT_PATH = ROOT / "scripts/qualify_kimi_pmul_k1p5_sm121.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pc = _load_module("_pmul_contract_aot_cpu", CONTRACT_PATH)
exporter = _load_module("_pmul_export_aot_cpu", EXPORT_SCRIPT_PATH)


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


def _make_minimal_cuda_elf64(flags: int = 0x00780000) -> bytes:
    """Build a minimal valid little-endian ELF64 CUDA image (EM_CUDA=190) for CPU tests."""
    ehdr = bytearray(64)
    ehdr[0:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", ehdr, 18, 190)
    struct.pack_into("<QQ", ehdr, 32, 0, 64)  # phoff=0, shoff=64
    struct.pack_into("<I", ehdr, 48, flags)
    struct.pack_into("<HHHH", ehdr, 54, 56, 0, 64, 1)
    shdr = bytearray(64)
    struct.pack_into("<I", shdr, 4, 1)  # SHT_PROGBITS
    return bytes(ehdr) + bytes(shdr)


def test_audit_object_resources_requires_records_per_cubin_image(tmp_path, monkeypatch):
    cubin0 = _make_minimal_cuda_elf64(flags=0x780001)
    cubin1 = _make_minimal_cuda_elf64(flags=0x790002)
    obj_path = tmp_path / "dual_cubin.o"
    obj_path.write_bytes(b"hdr" + cubin0 + b"mid" + cubin1 + b"end")

    valid_rec = (
        "Resource usage info for Function kernel_main:\n"
        " REG:64 STACK:0 SHARED:16384 LOCAL:0 CONSTANT[0]:384\n"
    )

    def _fake_check_output(cmd, **_kwargs):
        return valid_rec

    monkeypatch.setattr(exporter.subprocess, "check_output", _fake_check_output)
    records, total_bytes, sha256s = exporter.audit_object_resources(obj_path, cuobjdump="fake-cuobjdump")
    assert len(records) == 2
    assert [r["image_index"] for r in records] == [0, 1]
    assert total_bytes == len(cubin0) + len(cubin1)
    assert len(sha256s) == 2

    # If image 1 returns zero parsed records while image 0 succeeds, audit must fail naming image 1.
    def _empty_img1(cmd, **_kwargs):
        return valid_rec if Path(cmd[-1]).name.endswith(".0.cubin") else ""

    monkeypatch.setattr(exporter.subprocess, "check_output", _empty_img1)
    with pytest.raises(RuntimeError, match=r"cubin image 1"):
        exporter.audit_object_resources(obj_path, cuobjdump="fake-cuobjdump")

    # Likewise if image 0 returns unrecognized text while image 1 succeeds, fail naming image 0.
    def _empty_img0(cmd, **_kwargs):
        return "Fatbin elf code:\n================\n" if Path(cmd[-1]).name.endswith(".0.cubin") else valid_rec

    monkeypatch.setattr(exporter.subprocess, "check_output", _empty_img0)
    with pytest.raises(RuntimeError, match=r"cubin image 0"):
        exporter.audit_object_resources(obj_path, cuobjdump="fake-cuobjdump")

    # Missing STACK/LOCAL fields in a function record must also fail closed with the image index.
    def _incomplete_img1(cmd, **_kwargs):
        return valid_rec if Path(cmd[-1]).name.endswith(".0.cubin") else "Function k1:\n REG:32\n"

    monkeypatch.setattr(exporter.subprocess, "check_output", _incomplete_img1)
    with pytest.raises(RuntimeError, match=r"cubin image 1.*missing resource fields"):
        exporter.audit_object_resources(obj_path, cuobjdump="fake-cuobjdump")


def test_qualification_and_export_scripts_have_no_assert_checks():
    for path in (QUALIFY_SCRIPT_PATH, EXPORT_SCRIPT_PATH):
        tree = ast.parse(path.read_text())
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert not asserts, f"{path.name} still contains strippable assert statements at lines {asserts}"
    qual_src = QUALIFY_SCRIPT_PATH.read_text()
    assert "_require_non_optimized()" in qual_src
    assert "__debug__" in qual_src
    assert "pytorch_cuda_allocator_capture_" in qual_src
    assert "pytorch_cuda_allocator_replay_" in qual_src
