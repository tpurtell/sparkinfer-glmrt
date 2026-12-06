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


def test_pmul_glue_inline_asm_memory_ordering():
    """Every inline PTX memory op in pmul_glue.py (and SMEM/barrier helpers in
    pmul_k1p5.py) must declare has_side_effects=True and ~{memory} clobber."""
    mem_ops = ("ld.shared", "st.shared", "atom.shared", "ld.global", "st.global", "atom.global")

    def _check_inline_asm_calls(path: Path, *, required_funcs: set[str] | None = None):
        tree = ast.parse(path.read_text())
        seen_funcs: set[str] = set()
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            for call in ast.walk(node):
                if not isinstance(call, ast.Call):
                    continue
                if not (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "inline_asm"
                ):
                    continue
                if len(call.args) < 4:
                    continue
                asm_node, cons_node = call.args[2], call.args[3]
                asm_str = asm_node.value if isinstance(asm_node, ast.Constant) and isinstance(asm_node.value, str) else ""
                cons_str = cons_node.value if isinstance(cons_node, ast.Constant) and isinstance(cons_node.value, str) else ""
                side_eff = None
                for kw in call.keywords:
                    if kw.arg == "has_side_effects" and isinstance(kw.value, ast.Constant):
                        side_eff = kw.value.value
                needs_check = (
                    any(op in asm_str for op in mem_ops)
                    if required_funcs is None
                    else node.name in required_funcs
                )
                if needs_check:
                    seen_funcs.add(node.name)
                    assert side_eff is True, (
                        f"{path.name}:{node.name}: inline PTX memory/barrier op must set has_side_effects=True"
                    )
                    assert "~{memory}" in cons_str, (
                        f"{path.name}:{node.name}: inline PTX memory/barrier op missing ~{{memory}} clobber (got {cons_str!r})"
                    )
        if required_funcs is not None:
            assert seen_funcs == required_funcs, f"missing expected helpers in {path.name}: {required_funcs - seen_funcs}"
        else:
            assert {"_atomic_add_shared_i32", "_st_shared_v4_zero", "_ld_shared_v4_i32", "_st_shared_v4_i32", "_st_global_v4_neg1"} <= seen_funcs

    _check_inline_asm_calls(GLUE_PATH)
    _check_inline_asm_calls(
        KERNEL_PATH,
        required_funcs={
            "_bar_sync_consumers",
            "_bar_sync_wg",
            "_bar_sync_prod",
            "_st_shared_v2_f32",
            "_st_shared_b16",
            "_ld_shared_b16_u32",
        },
    )


def test_pmul_a16_grid_cap_clamps_to_cta_limit():
    """Verify decode and prefill grid caps in PmulK1p5Kernel.__call__ clamp to cta_limit
    (specifically cta_limit=1 must never exceed 1 CTA for FC1, FC2, or Reduce)."""
    tree = ast.parse(KERNEL_PATH.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PmulK1p5Kernel")
    call = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")

    assigned: dict[str, ast.AST] = {}
    for node in ast.walk(call):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("dec_grid_cap", "sm_grid"):
                assigned[node.targets[0].id] = node.value

    for name in ("dec_grid_cap", "sm_grid"):
        assert name in assigned, f"missing {name} assignment in PmulK1p5Kernel.__call__"
        val = assigned[name]
        assert isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "min", (
            f"{name} must be clamped via min(..., cta_limit)"
        )
        arg_names = [a.id for a in val.args if isinstance(a, ast.Name)]
        assert "cta_limit" in arg_names, f"{name} min() must clamp against cta_limit"

    # Exhaustive integer check including cta_limit=1 across all schedules and unit_limits.
    for sched in (pc.Schedule.DECODE, pc.Schedule.PREFILL, pc.Schedule.SEGMENTS):
        g = pc.geometry(pc.Role.RTX, sched)
        max_groups = int(g["max_groups"])
        blocks = int(g["k_blocks"])
        for cta_limit in (1, 2, 3, 4, 5, 48, 192, 752):
            sm_est = max(1, cta_limit // pc.CTAS_PER_SM)
            cap = min(max(1, sm_est * 2), cta_limit) if sched is pc.Schedule.DECODE else min(sm_est, cta_limit)
            assert 1 <= cap <= cta_limit
            for unit_limit in (1, 4, 12, 24):
                fc1_grid = min(max_groups * unit_limit, cap)
                fc2_grid = min(max_groups * (blocks // 2), cap)
                assert 1 <= fc1_grid <= cta_limit
                assert 1 <= fc2_grid <= cta_limit


def test_pmul_situ4_25_preserves_negative_sigmoid_tail():
    """_situ4_25 must use an exp-based sigmoid preserving the negative tail (not 0.5*tanh(g/2)+0.5)."""
    src = KERNEL_PATH.read_text()
    assert "_sigmoid_approx_f32" in src
    assert "ex2.approx.f32" in src
    assert "_tanh_approx_f32(gate * Float32(0.5))" not in src


def test_pmul_group_grid_cap_and_single_cta_contract():
    """Verify both _PmulGroup and _PmulGroupSegments clamp gridDimX to cta_limit
    (including cta_limit=1 -> gridDimX=1), synchronize CTA 0 between pack and
    single-CTA ingress, and keep multi-CTA grids unchanged for cta_limit >= 2."""
    tree = ast.parse(GLUE_PATH.read_text())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    assert {"_PmulGroup", "_PmulGroupSegments"} <= set(classes)

    # CODE_VERSION must be bumped to >= 6 for the single-CTA grouping ABI/kernel fix.
    code_ver = None
    for stmt in classes["_PmulGroup"].body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id == "CODE_VERSION" and isinstance(stmt.value, ast.Constant):
                code_ver = stmt.value.value
    assert isinstance(code_ver, int) and code_ver >= 6, f"expected _PmulGroup.CODE_VERSION >= 6, got {code_ver!r}"

    # Both grouping wrappers must clamp grid_x via min(..., cta_limit) and pass grid=(grid_x, 1, 1).
    for cls_name in ("_PmulGroup", "_PmulGroupSegments"):
        call = next(
            n for n in classes[cls_name].body if isinstance(n, ast.FunctionDef) and n.name == "__call__"
        )
        grid_assign = None
        launch_grid = None
        for node in ast.walk(call):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "grid_x":
                    grid_assign = node.value
                assert node.targets[0].id != "ingress_cap", (
                    f"{cls_name}.__call__ still defines floored ingress_cap"
                )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "launch":
                for kw in node.keywords:
                    if kw.arg == "grid":
                        launch_grid = kw.value
        assert isinstance(grid_assign, ast.Call) and isinstance(grid_assign.func, ast.Name) and grid_assign.func.id == "min", (
            f"{cls_name}.__call__ must compute grid_x = min(..., cta_limit)"
        )
        arg_names = [a.id for a in grid_assign.args if isinstance(a, ast.Name)]
        assert "cta_limit" in arg_names, f"{cls_name}.__call__ grid_x min() must clamp against cta_limit"
        assert isinstance(launch_grid, ast.Tuple) and len(launch_grid.elts) == 3
        assert isinstance(launch_grid.elts[0], ast.Name) and launch_grid.elts[0].id == "grid_x"

    # kernel() must handle gdim == 1 by running sync_threads() after pack and running ingress on CTA 0.
    kernel_fn = next(
        n for n in classes["_PmulGroup"].body if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    )
    ingress_fn = next(
        n for n in classes["_PmulGroup"].body if isinstance(n, ast.FunctionDef) and n.name == "ingress"
    )
    ingress_params = tuple(a.arg for a in ingress_fn.args.args[1:])
    assert ingress_params[-2:] == ("ingress_bid", "ingress_grid"), (
        f"_PmulGroup.ingress must accept explicit (ingress_bid, ingress_grid), got {ingress_params}"
    )
    has_grid_dim = any(
        isinstance(n, ast.Attribute) and n.attr == "grid_dim" for n in ast.walk(kernel_fn)
    )
    has_sync_threads = any(
        isinstance(n, ast.Attribute) and n.attr == "sync_threads" for n in ast.walk(kernel_fn)
    )
    ingress_calls = [
        n for n in ast.walk(kernel_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "ingress"
    ]
    assert has_grid_dim, "_PmulGroup.kernel must inspect grid_dim()[0] for single-CTA mode"
    assert has_sync_threads, "_PmulGroup.kernel must call sync_threads() between pack and single-CTA ingress"
    assert ingress_calls and all(len(c.args) == 6 for c in ingress_calls), (
        "_PmulGroup.kernel must pass (x, signs_in, activation, rows, ingress_bid, ingress_grid) to self.ingress"
    )

    # Exhaustive integer check over schedules, row counts, and cta_limit values.
    for sched in (pc.Schedule.DECODE, pc.Schedule.PREFILL, pc.Schedule.SEGMENTS):
        g = pc.geometry(pc.Role.RTX, sched)
        max_rows = int(g["max_rows"])
        for rows in (1, 2, 16, 64, min(73, max_rows), min(256, max_rows), max_rows):
            total_tasks = rows * pc.K_BLOCKS
            ingress = (total_tasks + pc.INGRESS_WARPS - 1) // pc.INGRESS_WARPS
            for cta_limit in (1, 2, 3, 4, 5, 6, 48, 192, 752):
                grid_x = min(1 + ingress, cta_limit)
                assert 1 <= grid_x <= cta_limit
                if cta_limit == 1:
                    assert grid_x == 1
                else:
                    assert grid_x == 1 + min(ingress, cta_limit - 1)
                # Verify CTA task partition covers every ingress task [0, total_tasks) exactly once.
                if grid_x == 1:
                    ingress_ctas = [(0, 1)]
                else:
                    ingress_ctas = [(bid - 1, grid_x - 1) for bid in range(1, grid_x)]
                covered: list[int] = []
                for ibid, igrid in ingress_ctas:
                    step = igrid * pc.INGRESS_WARPS
                    for warp in range(pc.INGRESS_WARPS):
                        task = ibid * pc.INGRESS_WARPS + warp
                        while task < total_tasks:
                            covered.append(task)
                            task += step
                assert sorted(covered) == list(range(total_tasks))


def test_pmul_contract_fc2_is_opaque_a16_private_with_frozen_abi():
    """fc2 preserves frozen ABI v1 shape/dtype/extent while documenting opaque a16-private scratch."""
    assert pc.ABI_VERSION == 1
    for role in (pc.Role.RTX, pc.Role.SPARK):
        for sched in (pc.Schedule.DECODE, pc.Schedule.PREFILL, pc.Schedule.SEGMENTS):
            _, a16_ops = pc.operand_specs(role, sched)
            fc2 = next(o for o in a16_ops if o.name == "fc2")
            max_rows = int(pc.geometry(role, sched)["max_rows"])
            routes = max_rows * pc.TOP_K
            assert (fc2.dtype, fc2.shape, fc2.role, fc2.align) == (
                "float32", f"[{routes},{pc.HIDDEN}]", "scratch", 16
            )
            assert pc.scratch_bytes(sched, pc.UNITS)["fc2"] == routes * pc.HIDDEN * 4
            assert "opaque" in fc2.note.lower() and "a16-private" in fc2.note.lower()
            assert "fc2[0]" in fc2.note
