"""CPU-only tests for the frozen Kimi EXLR8-v4 PMUL1x-F16 K1.5 serving contract."""
from __future__ import annotations

import ast
import copy
import importlib.util
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "b12x/integration/cuteafd/pmul_contract.py"


def _load_contract():
    spec = importlib.util.spec_from_file_location("_pmul_contract_cpu", CONTRACT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pc = _load_contract()


def _manifest_entry(role: pc.Role, schedule: pc.Schedule, stage: pc.Stage) -> dict:
    group_name, a16_name = pc.programs(role, schedule)
    group_ops, a16_ops = pc.operand_specs(role, schedule)
    group_sc, a16_sc = pc.scalars(schedule)
    geom = pc.geometry(role, schedule)
    ops = group_ops if stage is pc.Stage.GROUP else a16_ops
    scs = group_sc if stage is pc.Stage.GROUP else a16_sc
    return {
        "name": group_name if stage is pc.Stage.GROUP else a16_name,
        "capacity_rows": geom["max_rows"],
        "geometry": geom,
        "pointers": [
            {"name": o.name, "dtype": o.dtype, "shape": o.shape, "role": o.role}
            for o in ops
        ],
        "scalars": [{"name": s.name, "type": s.ctype} for s in scs],
        "scratch_bytes_at_capacity": {} if stage is pc.Stage.GROUP else pc.a16_scratch_bytes(schedule),
    }


def test_contract_is_cuda_and_torch_free():
    tree = ast.parse(CONTRACT_PATH.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & {"torch", "cuda", "cutlass", "cupy", "triton"})


def test_pmul_scale_constant_is_exact_fp16_0x1eee():
    raw = struct.pack("<H", pc.PMUL_SCALE_F16_BITS)
    val = struct.unpack("<e", raw)[0]
    assert val == pc.PMUL_SCALE == 0.00676727294921875


@pytest.mark.parametrize("role", [pc.Role.RTX, pc.Role.SPARK])
@pytest.mark.parametrize("schedule,max_rows,group_rows,max_groups,worst,cons", [
    (pc.Schedule.DECODE, 64, 16, 1024, 904, 960),
    (pc.Schedule.PREFILL, 4096, 64, 1920, 1906, 1920),
    (pc.Schedule.SEGMENTS, 8192, 64, 2944, 2930, 2944),
])
def test_geometry_and_capacities(role, schedule, max_rows, group_rows, max_groups, worst, cons):
    g = pc.geometry(role, schedule)
    assert g["abi_version"] == 1
    assert g["family"] == "kimi_k3"
    assert g["codec"] == "pmul1x-f16"
    assert g["width"] == "k1p5"
    assert g["activation"] == "situ4_25"
    assert (g["hidden"], g["intermediate"], g["units"], g["top_k"], g["experts"]) == (3584, 3072, 24, 16, 896)
    assert (g["k_blocks"], g["fc1_passes"]) == (28, 1)
    assert (g["input_format"], g["input_row_bytes"]) == ("fp8_k32", 3696)
    assert (g["tile_bytes"], g["unit_bytes"]) == (48, 86016)
    assert (g["max_rows"], g["group_rows"], g["max_groups"]) == (max_rows, group_rows, max_groups)
    assert g["row_addresses"] is (schedule is pc.Schedule.SEGMENTS)
    assert pc.worst_case_groups(max_rows, group_rows) == worst
    assert pc.conservative_groups(max_rows, group_rows) == cons
    assert worst <= cons <= max_groups
    if role is pc.Role.RTX:
        assert (g["role"], g["partial_dtype"], g["sm"]) == ("coordinator", "float32", 120)
        assert pc.output_row_bytes(role) == 3584 * 4
    else:
        assert (g["role"], g["partial_dtype"], g["sm"]) == ("spark", "bfloat16", 121)
        assert pc.output_row_bytes(role) == 3584 * 2
    assert not ({"sms", "sm_count", "physical_sms", "l2_bytes", "reply_format", "fc1_splits"} & set(g))


def test_program_names_and_inventory_no_legacy_glm_collision():
    inv = pc.program_inventory("all")
    assert len(inv) == 6
    assert pc.program_inventory("coordinator") == tuple(p for p in inv if p[0] is pc.Role.RTX)
    assert pc.program_inventory("spark") == tuple(p for p in inv if p[0] is pc.Role.SPARK)
    seen = set()
    for role, sched in inv:
        grp, a16 = pc.programs(role, sched)
        assert grp.startswith("kimi_pmul1x_k1p5_") and not grp.startswith("exlr8_")
        assert a16.startswith("kimi_pmul1x_k1p5_") and not a16.startswith("exlr8_")
        assert pc.parse_program_name(grp) == (role, sched, pc.Stage.GROUP)
        assert pc.parse_program_name(a16) == (role, sched, pc.Stage.A16)
        seen.update((grp, a16))
    assert len(seen) == 12
    # Single decode route per role: no DecodeCompact / DecodeGrouped split.
    rtx_names = [n for r, s in pc.program_inventory("coordinator") for n in pc.programs(r, s)]
    assert [n for n in rtx_names if "decode" in n] == [
        "kimi_pmul1x_k1p5_coordinator_decode_group",
        "kimi_pmul1x_k1p5_coordinator_decode_a16",
    ]
    for legacy in ("exlr8_a16_serving", "exlr8_group", "exlr8_glmf_a16_grouped",
                   "kimi_pmul1x_k1p5_rtx_decode_a16", "kimi_pmul1x_k1p5_spark_decode_reply1"):
        with pytest.raises(ValueError):
            pc.parse_program_name(legacy)


@pytest.mark.parametrize("role", [pc.Role.RTX, pc.Role.SPARK])
@pytest.mark.parametrize("schedule", [pc.Schedule.DECODE, pc.Schedule.PREFILL, pc.Schedule.SEGMENTS])
def test_operands_and_scalars_contract(role, schedule):
    grp_names, a16_names = pc.operands(schedule)
    grp_ops, a16_ops = pc.operand_specs(role, schedule)
    grp_sc, a16_sc = pc.scalars(schedule)
    assert tuple(o.name for o in grp_ops) == grp_names
    assert tuple(o.name for o in a16_ops) == a16_names
    assert "bits" not in a16_names
    assert "fc1" not in a16_names
    assert "route_group_lane" not in grp_names and "route_group_lane" not in a16_names
    assert tuple((s.name, s.ctype) for s in grp_sc) == (("rows", "int32"), ("cta_limit", "int32"))
    assert tuple((s.name, s.ctype) for s in a16_sc) == (
        ("rows", "int32"), ("cta_limit", "int32"), ("unit_limit", "int32"), ("l2_bytes", "int32"),
    )
    if schedule is pc.Schedule.SEGMENTS:
        assert grp_ops[1].name == "input_rows" and grp_ops[1].dtype == "int64" and grp_ops[1].shape == "[rows]"
        assert a16_ops[-1].name == "output_rows" and a16_ops[-1].dtype == "int64" and a16_ops[-1].shape == "[rows]"
    else:
        assert grp_ops[1].name == "x" and grp_ops[1].dtype == "uint8" and grp_ops[1].shape == "[rows,3696]"
        expected_out = "float32" if role is pc.Role.RTX else "bfloat16"
        assert a16_ops[-1].name == "output" and a16_ops[-1].dtype == expected_out and a16_ops[-1].shape == "[rows,3584]"
    # Scratch roles on a16 are strictly intermediate and fc2.
    assert [o.name for o in a16_ops if o.role == "scratch"] == ["intermediate", "fc2"]
    assert [o.name for o in grp_ops if o.role == "scratch"] == []


@pytest.mark.parametrize("schedule,routes,lanes,groups", [
    (pc.Schedule.DECODE, 1024, 16, 1024),
    (pc.Schedule.PREFILL, 65536, 64, 1920),
    (pc.Schedule.SEGMENTS, 131072, 64, 2944),
])
@pytest.mark.parametrize("unit_limit", [1, 4, 12, 24])
def test_scratch_bytes_exact(schedule, routes, lanes, groups, unit_limit):
    s = pc.scratch_bytes(schedule, unit_limit)
    rows = routes // 16
    assert s == {
        "group_expert": groups * 4,
        "route_slots": groups * lanes * 4,
        "group_count": 4,
        "activation": rows * 3584 * 2,
        "intermediate": routes * unit_limit * 128 * 2,
        "fc2": routes * 3584 * 4,
    }
    assert "fc1" not in s
    a16 = pc.a16_scratch_bytes(schedule, unit_limit)
    assert a16 == {"intermediate": s["intermediate"], "fc2": s["fc2"]}
    full = pc.a16_scratch_bytes(schedule, pc.UNITS)
    assert full["intermediate"] % pc.UNITS == 0
    assert (full["intermediate"] // pc.UNITS) * unit_limit == a16["intermediate"]


@pytest.mark.parametrize("bad_limit", [0, -1, 25, 1.5, True, False, "4"])
def test_scratch_bytes_rejects_invalid_unit_limit(bad_limit):
    with pytest.raises(ValueError, match="unit_limit"):
        pc.scratch_bytes(pc.Schedule.DECODE, bad_limit)


def test_decode_chunks_canonical():
    assert pc.decode_chunks(0) == ()
    for r in (1, 7, 8, 15, 16, 63, 64):
        assert pc.decode_chunks(r) == ((0, r),)
    for r in (65, 66, 96, 127, 128):
        chunks = pc.decode_chunks(r)
        assert chunks == ((0, 64), (64, r - 64))
        assert sum(n for _, n in chunks) == r
        assert all(1 <= n <= 64 for _, n in chunks)
    for bad in (-1, 129, 256, 64.0, True):
        with pytest.raises(ValueError):
            pc.decode_chunks(bad)


def test_manifest_validation_positive_and_negative():
    for role, sched in pc.program_inventory("all"):
        for stage in (pc.Stage.GROUP, pc.Stage.A16):
            entry = _manifest_entry(role, sched, stage)
            assert pc.validate_manifest_entry(entry) == (role, sched, stage)

    base = _manifest_entry(pc.Role.RTX, pc.Schedule.DECODE, pc.Stage.A16)

    # Swapped output dtype on coordinator (BF16 instead of F32) fails closed.
    bad = copy.deepcopy(base)
    bad["pointers"][-1]["dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="pointer"):
        pc.validate_manifest_entry(bad)

    # Swapped output dtype on spark (F32 instead of BF16) fails closed.
    spark_base = _manifest_entry(pc.Role.SPARK, pc.Schedule.DECODE, pc.Stage.A16)
    bad = copy.deepcopy(spark_base)
    bad["pointers"][-1]["dtype"] = "float32"
    with pytest.raises(ValueError, match="pointer"):
        pc.validate_manifest_entry(bad)

    # Compressed Spark reply_format rejected.
    bad = copy.deepcopy(spark_base)
    bad["geometry"]["reply_format"] = 1
    with pytest.raises(ValueError, match="forbidden"):
        pc.validate_manifest_entry(bad)

    # Legacy GLM fc1 scratch rejected.
    bad = copy.deepcopy(base)
    bad["scratch_bytes_at_capacity"]["fc1"] = 1234
    with pytest.raises(ValueError, match="scratch"):
        pc.validate_manifest_entry(bad)

    # SM count or L2 bytes in geometry rejected.
    for key in ("sm_count", "l2_bytes", "fc1_splits"):
        bad = copy.deepcopy(base)
        bad["geometry"][key] = 1
        with pytest.raises(ValueError, match="forbidden"):
            pc.validate_manifest_entry(bad)

    # card_plans rejected.
    bad = copy.deepcopy(base)
    bad["card_plans"] = [{"sms": 48}]
    with pytest.raises(ValueError, match="SM-count-independent"):
        pc.validate_manifest_entry(bad)

    # Wrong SM for role rejected.
    bad = copy.deepcopy(base)
    bad["geometry"]["sm"] = 121
    with pytest.raises(ValueError, match="geometry mismatch"):
        pc.validate_manifest_entry(bad)

    # Tuple-form AotProgram.abi pointers & scalars also accepted.
    tuple_entry = copy.deepcopy(base)
    tuple_entry["pointers"] = [(p["name"], p["dtype"], p["shape"], p["role"]) for p in base["pointers"]]
    tuple_entry["scalars"] = [(s["name"], s["type"]) for s in base["scalars"]]
    assert pc.validate_manifest_entry(tuple_entry) == (pc.Role.RTX, pc.Schedule.DECODE, pc.Stage.A16)


def test_manifest_validation_rejects_json_type_confusion():
    decode_base = _manifest_entry(pc.Role.RTX, pc.Schedule.DECODE, pc.Stage.A16)
    segments_base = _manifest_entry(pc.Role.RTX, pc.Schedule.SEGMENTS, pc.Stage.A16)

    # bool/int/float confusion in geometry must fail closed despite Python == equality.
    geom_mutations = [
        (decode_base, "abi_version", True),
        (decode_base, "abi_version", 1.0),
        (decode_base, "fc1_passes", True),
        (decode_base, "row_addresses", 0),
        (decode_base, "row_addresses", 0.0),
        (segments_base, "row_addresses", 1),
        (segments_base, "row_addresses", 1.0),
        (decode_base, "max_rows", 64.0),
        (decode_base, "max_groups", 1024.0),
        (decode_base, "group_rows", 16.0),
        (decode_base, "sm", 120.0),
        (decode_base, "role", pc.Role.RTX),
    ]
    for template, key, bad_val in geom_mutations:
        bad = copy.deepcopy(template)
        bad["geometry"][key] = bad_val
        with pytest.raises(ValueError, match="geometry mismatch"):
            pc.validate_manifest_entry(bad)

    # capacity_rows float / bool confusion rejected.
    for bad_cap in (64.0, True):
        bad = copy.deepcopy(decode_base)
        bad["capacity_rows"] = bad_cap
        with pytest.raises(ValueError, match="capacity_rows"):
            pc.validate_manifest_entry(bad)

    # scratch_bytes_at_capacity float / bool confusion rejected.
    for bad_scratch_val in (float(decode_base["scratch_bytes_at_capacity"]["intermediate"]), True, False):
        bad = copy.deepcopy(decode_base)
        bad["scratch_bytes_at_capacity"]["intermediate"] = bad_scratch_val
        with pytest.raises(ValueError, match="scratch_bytes_at_capacity"):
            pc.validate_manifest_entry(bad)
    for bad_scratch_val in (float(decode_base["scratch_bytes_at_capacity"]["fc2"]), True):
        bad = copy.deepcopy(decode_base)
        bad["scratch_bytes_at_capacity"]["fc2"] = bad_scratch_val
        with pytest.raises(ValueError, match="scratch_bytes_at_capacity"):
            pc.validate_manifest_entry(bad)

    # String-subclass or conflicting scalar type/ctype rejected.
    class _StrSub(str):
        pass

    bad = copy.deepcopy(decode_base)
    bad["name"] = _StrSub(bad["name"])
    with pytest.raises(ValueError):
        pc.validate_manifest_entry(bad)

    bad = copy.deepcopy(decode_base)
    bad["pointers"][0]["dtype"] = _StrSub(bad["pointers"][0]["dtype"])
    with pytest.raises(ValueError, match="pointer"):
        pc.validate_manifest_entry(bad)

    bad = copy.deepcopy(decode_base)
    bad["scalars"][0]["type"] = _StrSub(bad["scalars"][0]["type"])
    with pytest.raises(ValueError, match="scalar"):
        pc.validate_manifest_entry(bad)

    bad = copy.deepcopy(decode_base)
    bad["scalars"][0]["ctype"] = "int64"
    with pytest.raises(ValueError, match="scalar"):
        pc.validate_manifest_entry(bad)
