"""Offline routed-expert ABI, topology inventory and dual-arch export tests."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import pytest
import torch

from b12x.integration.cuteafd import qwen4moe_w8a8 as moe


ROOT = Path(__file__).resolve().parents[2]


def _extract_cuda_cubins(blob: bytes) -> list[bytes]:
    """Extract embedded little-endian ELF64 CUDA images from a relocatable host object."""
    images = []
    offset = 0
    while (offset := blob.find(b"\x7fELF", offset)) != -1:
        start = offset
        offset += 4
        if len(blob) - start < 64:
            continue
        view = memoryview(blob)[start:]
        if bytes(view[:6]) != b"\x7fELF\x02\x01" or struct.unpack_from("<H", view, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", view, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", view, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for idx in range(shcount):
            entry = shoff + idx * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for idx in range(phcount):
            entry = phoff + idx * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        images.append(bytes(view[:end]))
        offset = start + end
    return images


def _find_cuobjdump() -> str | None:
    candidate = Path("/usr/local/cuda/bin/cuobjdump")
    if candidate.is_file():
        return str(candidate)
    return shutil.which("cuobjdump")


def _assert_zero_stack_local(object_blob: bytes, scratch_dir: Path) -> int:
    cubins = _extract_cuda_cubins(object_blob)
    assert cubins
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        return 0
    kernel_count = 0
    for idx, cubin in enumerate(cubins):
        cubin_path = scratch_dir / f"image_{idx}.cubin"
        cubin_path.write_bytes(cubin)
        usage = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
        )
        records = re.findall(
            r"Function (\S+):\s*REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", usage
        )
        assert records
        for fn, regs, stack, local in records:
            assert int(regs) > 0, fn
            assert int(stack) == 0, f"{fn} spilled stack={stack}"
            assert int(local) == 0, f"{fn} used local={local}"
        kernel_count += len(records)
    assert kernel_count == 7
    return kernel_count


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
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


def test_topology_inventory_covers_all_worlds_and_wide_spark(exporter):
    all_grouped = moe.topology_bindings(moe.ALL_WORLDS)
    assert sorted(all_grouped) == [
        (1, 128),
        (1, 146),
        (1, 147),
        (1, 170),
        (1, 171),
        (1, 204),
        (1, 205),
        (1, 256),
        (2, 512),
        (4, 1024),
    ]
    assert sum(len(v) for v in all_grouped.values()) == sum(range(1, 9)) * 41

    wide_grouped = moe.topology_bindings(moe.WIDE_SPARK_WORLDS)
    assert sorted(wide_grouped) == [
        (1, 128),
        (1, 146),
        (1, 147),
        (1, 170),
        (1, 171),
        (1, 204),
        (1, 205),
    ]
    assert sum(len(v) for v in wide_grouped.values()) == (5 + 6 + 7 + 8) * 41
    for (units, owned), bindings in wide_grouped.items():
        for binding in bindings:
            attested = exporter.attest_rank(binding, units, owned)
            assert attested["unit_map_fingerprint"] == binding["unit_map_fingerprint"]
            assert attested["first_unit_le_i16_sha256"] == binding["first_unit_le_i16_sha256"]

    tp5 = moe.topology_bindings((5,))
    assert {k: len(v) for k, v in tp5.items()} == {(1, 204): 41, (1, 205): 164}
    layer0_tp5 = {
        b["rank"]: b["owned_units"]
        for bindings in tp5.values()
        for b in bindings
        if b["layer"] == 0
    }
    assert layer0_tp5 == {0: 205, 1: 205, 2: 205, 3: 205, 4: 204}

    inventory = moe.program_inventory()
    assert len(inventory) == 32
    assert {(s["max_rows"], s["units_per_expert"], s["owned_units"]) for s in inventory} >= {
        (4096, 1, 204),
        (4096, 1, 205),
        (4096, 1, 170),
        (4096, 1, 171),
        (4096, 1, 146),
        (4096, 1, 147),
        (4096, 1, 128),
        (4096, 1, 256),
        (4096, 2, 512),
        (4096, 4, 1024),
        (128, 1, 204),
        (128, 1, 205),
        (128, 1, 128),
    }


@pytest.mark.parametrize("rows", [1, 16, 17, 64, 128, 2752, 4096, 8192])
@pytest.mark.parametrize("units,owned", [(1, 171), (1, 204), (1, 205), (2, 512), (4, 1024)])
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
    for spec in moe.program_inventory():
        rows = spec["max_rows"]
        units = spec["units_per_expert"]
        owned = spec["owned_units"]
        prog = moe.compile_qwen4moe_w8a8_aot(
            max_rows=rows, units_per_expert=units, owned_units=owned
        )
        assert prog["name"] == f"qwen4moe_w8a8_h2048_i512_u{units}"
        assert prog["key"] == (rows, units, owned)
        assert [(x.name, x.ctype) for x in prog["scalars"]] == [("rows", "int32")]
        expected_scratch = moe.ExpertPlan(rows, units, owned).scratch_bytes
        assert prog["scratch"]["scratch"](1) == expected_scratch
        assert prog["scratch"]["scratch"](rows) == expected_scratch
        assert prog["geometry"]["recipe"] == "qwen4moe:fp8"
        decode = rows <= moe.DECODE_CAPACITY_MAX
        assert prog["geometry"]["fc1_tiles"] == ([1, 4] if decode else [4, 1])
        assert prog["geometry"]["fc2_tiles"] == ([2, 1] if decode else [4, 1])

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


@pytest.mark.parametrize("rows", [1, 64, 128, 129, 2752, 4096])
def test_project_tiles_follow_static_capacity(rows):
    """Decode/verify capacities split gate|up's K over four warps; prefill capacities keep one K pass.
    Only the static capacity selects the shape, so every live row count of a program shares its order."""
    fc1, fc2 = moe.project_tiles(rows)
    if rows <= 128:
        assert (fc1, fc2) == (moe.ProjectTiles(1, 4), moe.ProjectTiles(2, 1))
    else:
        assert (fc1, fc2) == (moe.ProjectTiles(4, 1), moe.ProjectTiles(4, 1))
    for units in (1, 2, 4):
        moe._Experts(moe.ExpertPlan(rows, units, 256 * units), fc1, fc2)


@pytest.mark.parametrize("tiles,k_blocks", [((3, 1), 16), ((1, 3), 16), ((1, 8), 4), ((8, 4), 16), ((1, 4), 2)])
def test_reject_invalid_project_tiles(tiles, k_blocks):
    with pytest.raises(ValueError):
        moe.ProjectTiles(*tiles).check(k_blocks)


@pytest.mark.parametrize(
    "rows,units,count", [(0, 1, 128), (8193, 1, 128), (64, 3, 256), (64, 2, 511), (64, 1, 257)]
)
def test_reject_invalid_geometry(rows, units, count):
    with pytest.raises(ValueError):
        moe.ExpertPlan(rows, units, count)


def _offline_env() -> dict[str, str]:
    pythonpath = os.pathsep.join(
        [str(ROOT), *(p for p in [os.environ.get("PYTHONPATH")] if p)]
    )
    return {**os.environ, "PYTHONPATH": pythonpath, "CUDA_VISIBLE_DEVICES": ""}


@pytest.mark.parametrize("arch", (120, 121))
def test_export_tp5_4096_dual_arch(exporter, tmp_path, arch):
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/export_qwen4moe_w8a8.py"),
            "--arch",
            str(arch),
            "--inventory",
            "tp5-4096",
            "--output",
            str(tmp_path),
        ],
        check=True,
        env=_offline_env(),
    )
    index = json.loads((tmp_path / "inventory.json").read_text())
    assert index["package"] == "qwen4moe:fp8"
    assert index["arch"] == arch
    assert index["host_machine"] == ("x86_64" if arch == 120 else "aarch64")
    entries = {e["path"]: e for e in index["programs"]}
    assert set(entries) == {f"sm{arch}-r4096-u1-n204", f"sm{arch}-r4096-u1-n205"}

    expected_machine = 62 if arch == 120 else 183
    expected_scratch = moe.ExpertPlan(4096, 1, 204).scratch_bytes
    seen_layer0_ranks = {}
    for owned, expected_count in ((204, 41), (205, 164)):
        rel = f"sm{arch}-r4096-u1-n{owned}"
        entry = entries[rel]
        assert (entry["units"], entry["owned_units"], entry["max_rows"]) == (1, owned, 4096)
        assert entry["bindings"] == expected_count
        assert entry["scratch_bytes"] == expected_scratch
        prog_dir = tmp_path / rel
        receipt = json.loads((prog_dir / "receipt.json").read_text())
        blob = (prog_dir / f"{receipt['name']}.o").read_bytes()
        assert int.from_bytes(blob[18:20], "little") == expected_machine
        assert hashlib.sha256(blob).hexdigest() == receipt["object_sha256"]
        assert all((flag >> 8) & 0xFF == arch for flag in exporter.cuda_elf_flags(blob))
        assert receipt["header"]["argument_count"] == 14
        assert receipt["abi"]["scalars"] == [["rows", "int32"]]
        assert len(receipt["rank_bindings"]) == expected_count
        for binding in receipt["rank_bindings"]:
            assert binding["world"] == 5
            assert exporter.attest_rank(binding, 1, owned) == binding
            if binding["layer"] == 0:
                seen_layer0_ranks[binding["rank"]] = owned
        _assert_zero_stack_local(blob, prog_dir)
    assert seen_layer0_ranks == {0: 205, 1: 205, 2: 205, 3: 205, 4: 204}


def test_export_wide_spark_cross_host_device_parity(exporter, tmp_path):
    env = _offline_env()
    bindings_file = tmp_path / "tp8-n128.json"
    bindings = moe.topology_bindings((8,))[(1, 128)]
    bindings_file.write_text(json.dumps(bindings))
    cubins_by_host = {}
    headers_by_host = {}
    for host, expected_machine in (("aarch64", 183), ("x86_64", 62)):
        out_dir = tmp_path / host
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/export_qwen4moe_w8a8.py"),
                "--arch",
                "121",
                "--host-machine",
                host,
                "--rows",
                "128",
                "--units-per-expert",
                "1",
                "--owned-units",
                "128",
                "--bindings",
                str(bindings_file),
                "--output",
                str(out_dir),
            ],
            check=True,
            env=env,
        )
        receipt = json.loads((out_dir / "receipt.json").read_text())
        blob = (out_dir / f"{receipt['name']}.o").read_bytes()
        assert int.from_bytes(blob[18:20], "little") == expected_machine
        headers_by_host[host] = (out_dir / f"{receipt['name']}.h").read_bytes()
        cubins_by_host[host] = [
            hashlib.sha256(img).hexdigest() for img in _extract_cuda_cubins(blob)
        ]
        assert len(receipt["rank_bindings"]) == 328
        _assert_zero_stack_local(blob, out_dir)
    assert headers_by_host["aarch64"] == headers_by_host["x86_64"]
    assert cubins_by_host["aarch64"] == cubins_by_host["x86_64"]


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
