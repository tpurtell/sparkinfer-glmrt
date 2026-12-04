"""Offline routed-expert ABI, scratch bounds and loader-map regression tests."""

import hashlib
import importlib
import json
import os
from pathlib import Path

import pytest
import torch

from b12x.integration.cuteafd import qwen4moe_w8a8 as moe


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("export_qwen4moe_w8a8")


# Captured from the runtime RankUnits::fingerprint for target layer 0 and MTP.
@pytest.mark.parametrize(
    "world,rank,layer,units,owned,expected",
    [
        (1, 0, 0, 4, 1024, "d8a4d69d7035b2f6707353d53c45640dc285ad4419834eca762ce9960384f15d"),
        (3, 0, 0, 2, 512, "5f0f63ef945f5cd6601420a68fe20c61eba8787eadc89097606e837c793794b9"),
        (3, 0, 1, 1, 256, "f0551e312e4f0d297694341026a0fa5c6bf954d347a2779602e34924776424cb"),
        (5, 0, 0, 1, 205, "52d72ba9ba172b1437d40560ef160bc8062db6f667bdc796fee872ef9de69800"),
        (5, 4, 0, 1, 204, "4d8d918e7abc06a7897a517c5ac056641f7d7f9ab6c62400c6043011b688fd95"),
        (8, 7, 40, 1, 128, "bd523343a778a7a6d924273c3dd2981e226abbc59545766bc58c6e2353a99d2e"),
    ],
)
def test_topology_binding(exporter, world, rank, layer, units, owned, expected):
    binding = dict(world=world, rank=rank, layer=layer, unit_map_fingerprint=expected)
    assert exporter.attest_rank(binding, units, owned)["unit_map_fingerprint"] == expected
    with pytest.raises(ValueError, match="fingerprint"):
        exporter.attest_rank(dict(binding, unit_map_fingerprint=expected[::-1]), units, owned)
    with pytest.raises(ValueError, match="count"):
        exporter.attest_rank(binding, units, owned + 1)
    with pytest.raises(ValueError, match="width"):
        exporter.attest_rank(binding, 2 if units == 1 else 1, owned)


@pytest.mark.parametrize("rows", [1, 16, 17, 64, 2752, 4096, 8192])
@pytest.mark.parametrize("units,owned", [(1, 171), (2, 512), (4, 1024)])
def test_planned_workspace(rows, units, owned):
    plan = moe.ExpertPlan(rows, units, owned)
    end = 0
    for off, size in plan.regions().values():
        assert off >= end and off % 16 == 0 and size > 0
        end = off + size
    assert end == plan.scratch_bytes
    assert plan.regions()["x_scales"][1] == rows * 16 * 4
    assert plan.regions()["act_scales"][1] == rows * 8 * units * 4
    assert plan.regions()["down_out"][1] == rows * 8 * 2048 * 2
    # Upper bound for arbitrary dispatch including one unfinished tile per expert.
    pairs = rows * 8
    active = min(256, pairs)
    extent = (pairs - active) // 16 + active
    assert moe._max_tiles(rows) == extent


def test_typed_program(monkeypatch):
    monkeypatch.setattr(moe, "compile_program", lambda launch, **kw: kw)
    prog = moe.compile_qwen4moe_w8a8_aot(max_rows=64, units_per_expert=1, owned_units=205)
    abi = prog["operands"]
    assert [x.name for x in abi] == [
        "x",
        "ids",
        "weights",
        "first_unit",
        "gate",
        "gate_scale",
        "up",
        "up_scale",
        "down",
        "down_scale",
        "out",
        "scratch",
    ]
    assert [x.dtype for x in abi[:4]] == [torch.bfloat16, torch.int32, torch.bfloat16, torch.int16]
    assert [x.dtype for x in abi[4:10]] == [torch.float8_e4m3fn, torch.float32] * 3
    assert abi[8].shape == "[205,2048,128]" and abi[9].shape == "[205,16,1]"
    assert [(x.name, x.ctype) for x in prog["scalars"]] == [("rows", "int32")]
    assert prog["scratch"]["scratch"](1) == prog["scratch"]["scratch"](64)
    assert prog["geometry"]["recipe"] == "qwen4moe:fp8"


@pytest.mark.parametrize(
    "rows,units,count", [(0, 1, 128), (8193, 1, 128), (64, 3, 256), (64, 2, 511), (64, 1, 257)]
)
def test_reject_invalid_geometry(rows, units, count):
    with pytest.raises(ValueError):
        moe.ExpertPlan(rows, units, count)


def test_offline_export_receipt(exporter):
    path = os.getenv("QWEN4MOE_AOT_RECEIPT")
    if not path:
        pytest.skip("set QWEN4MOE_AOT_RECEIPT to a targeted offline export receipt")
    p = Path(path)
    receipt = json.loads(p.read_text())
    name = receipt["name"]
    blob = (p.parent / (name + ".o")).read_bytes()
    assert receipt["object_sha256"] == hashlib.sha256(blob).hexdigest()
    assert all((f >> 8) & 255 == receipt["arch"] for f in exporter.cuda_elf_flags(blob))
    assert receipt["header"]["argument_count"] == 14
    assert receipt["abi"]["scalars"] == [["rows", "int32"]]
    geometry = receipt["geometry"]
    plan = moe.ExpertPlan(geometry["max_rows"], geometry["units_per_expert"], geometry["owned_units"])
    assert receipt["scratch_bytes"] == {"scratch": plan.scratch_bytes}
    assert geometry["scratch_regions"] == {k: list(v) for k, v in plan.regions().items()}
    assert receipt["rank_bindings"]
    for binding in receipt["rank_bindings"]:
        assert exporter.attest_rank(binding, plan.units_per_expert, plan.owned_units) == binding
