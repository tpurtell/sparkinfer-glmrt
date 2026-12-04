"""Export planned Qwen4-MoE W8A8 rank layouts, with typed standalone receipts."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from b12x.integration.cuteafd._qwen4moe_topology import (
    ALL_WORLDS,
    CAPACITIES,
    WIDE_SPARK_WORLDS,
    first_unit_digest,
    program_inventory,
    rank_layer_layout,
    rank_unit_fingerprint,
)
from export_ernie55_mla_dsa import cuda_elf_flags

_ELF_MACHINE = {"x86_64": 62, "aarch64": 183}
_INVENTORY_PRESETS = {
    "all": {"worlds": ALL_WORLDS, "default_capacities": CAPACITIES, "default_rep": True},
    "wide-spark": {
        "worlds": WIDE_SPARK_WORLDS,
        "default_capacities": CAPACITIES,
        "default_rep": False,
    },
    "tp5-4096": {"worlds": (5,), "default_capacities": (4096,), "default_rep": False},
}


def attest_rank(binding, units_per_expert, owned_units):
    """Reproduce the loader's RankUnits::fingerprint and physical i16 lookup."""
    world, rank, layer = (binding[k] for k in ("world", "rank", "layer"))
    logical_units, first_unit, computed_units, offset = rank_layer_layout(world, rank, layer)
    if computed_units != units_per_expert:
        raise ValueError("rank has a different local width than the exported projection")
    if offset != owned_units:
        raise ValueError("physical unit count differs from exported weight geometry")
    fingerprint = rank_unit_fingerprint(world, rank, layer, logical_units)
    if fingerprint != binding["unit_map_fingerprint"]:
        raise ValueError("unit-map fingerprint disagrees with loader")
    return {
        "world": world,
        "rank": rank,
        "layer": layer,
        "owned_units": owned_units,
        "unit_map_fingerprint": fingerprint,
        "first_unit_le_i16_sha256": first_unit_digest(first_unit),
    }


def _export_shape(
    *,
    arch: int,
    host_machine: str,
    rows: int,
    units_per_expert: int,
    owned_units: int,
    raw_bindings: list[dict],
    output_dir: Path,
) -> dict:
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
    from b12x.integration.cuteafd.qwen4moe_w8a8 import compile_qwen4moe_w8a8_aot

    bindings = [attest_rank(b, units_per_expert, owned_units) for b in raw_bindings]
    if not bindings or len({(b["world"], b["rank"], b["layer"]) for b in bindings}) != len(bindings):
        raise ValueError("expected distinct, nonempty topology bindings")

    output_dir.mkdir(parents=True, exist_ok=True)
    with exportable_compilation():
        program = compile_qwen4moe_w8a8_aot(
            max_rows=rows, units_per_expert=units_per_expert, owned_units=owned_units
        )
        program.export_to_c(str(output_dir), program.name, program.name, host_machine=host_machine)
    header_path = output_dir / f"{program.name}.h"
    obj_path = output_dir / f"{program.name}.o"
    header = validate_exported_header(program, header_path, program.name)
    blob = obj_path.read_bytes()
    machine = int.from_bytes(blob[18:20], "little")
    if blob[:6] != b"\x7fELF\x02\x01" or machine != _ELF_MACHINE[host_machine]:
        raise ValueError(
            f"{program.name}: expected {host_machine} host ELF (e_machine={_ELF_MACHINE[host_machine]}), got {machine}"
        )
    flags = cuda_elf_flags(blob)
    if not flags or any((f >> 8) & 0xFF != arch for f in flags):
        raise ValueError(f"Unexpected embedded device target flags {flags}")
    object_sha = hashlib.sha256(blob).hexdigest()
    receipt = {
        "schema": "qwen4moe.w8a8-rank-program.v1",
        "rank_bindings": bindings,
        "name": program.name,
        "arch": arch,
        "abi": program.abi,
        "geometry": program.geometry,
        "scratch_bytes": program.scratch_bytes(rows),
        "header": header,
        "object_sha256": object_sha,
        "cuda_elf_flags": flags,
    }
    receipt_path = output_dir / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    return {
        "name": program.name,
        "arch": arch,
        "units": units_per_expert,
        "owned_units": owned_units,
        "max_rows": rows,
        "scratch_bytes": receipt["scratch_bytes"]["scratch"],
        "bindings": len(bindings),
        "sha256": {
            obj_path.name: object_sha,
            header_path.name: hashlib.sha256(header_path.read_bytes()).hexdigest(),
            "receipt.json": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
        },
    }


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", type=int, choices=(120, 121), required=True)
    parser.add_argument(
        "--host-machine",
        choices=("x86_64", "aarch64"),
        help="default: x86_64 for SM120 and aarch64 for SM121",
    )
    parser.add_argument(
        "--inventory",
        choices=tuple(_INVENTORY_PRESETS),
        help="export a canonical attested program inventory into --output",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        action="append",
        help="row capacity for --inventory mode (repeatable)",
    )
    parser.add_argument(
        "--no-representative",
        action="store_true",
        help="omit non-standard representative shapes (1, 8192) in --inventory all",
    )
    parser.add_argument("--rows", type=int)
    parser.add_argument("--units-per-expert", type=int, choices=(1, 2, 4))
    parser.add_argument("--owned-units", type=int)
    parser.add_argument(
        "--bindings",
        type=Path,
        help="JSON array of loader world/rank/layer fingerprints for single-shape export",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    single_args = (args.rows, args.units_per_expert, args.owned_units, args.bindings)
    if args.inventory is not None:
        if any(v is not None for v in single_args):
            parser.error("--inventory cannot be combined with single-shape arguments")
    elif any(v is None for v in single_args):
        parser.error("single-shape export requires --rows, --units-per-expert, --owned-units and --bindings")
    return args


def main(argv=None):
    args = _parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    host_machine = args.host_machine or ("x86_64" if args.arch == 120 else "aarch64")

    import torch
    from b12x._lib.aot_target import describe_target

    describe_target(args.arch)
    if args.inventory is None:
        _export_shape(
            arch=args.arch,
            host_machine=host_machine,
            rows=args.rows,
            units_per_expert=args.units_per_expert,
            owned_units=args.owned_units,
            raw_bindings=json.loads(args.bindings.read_text()),
            output_dir=args.output,
        )
    else:
        preset = _INVENTORY_PRESETS[args.inventory]
        capacities = tuple(args.capacity) if args.capacity else preset["default_capacities"]
        specs = program_inventory(
            capacities=capacities,
            worlds=preset["worlds"],
            include_representative=preset["default_rep"] and not args.no_representative,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        programs = []
        for spec in specs:
            rows = int(spec["max_rows"])
            units = int(spec["units_per_expert"])
            owned = int(spec["owned_units"])
            rel = f"sm{args.arch}-r{rows}-u{units}-n{owned}"
            entry = _export_shape(
                arch=args.arch,
                host_machine=host_machine,
                rows=rows,
                units_per_expert=units,
                owned_units=owned,
                raw_bindings=spec["bindings"],
                output_dir=args.output / rel,
            )
            programs.append({"path": rel, **entry})
            print(f"exported sm{args.arch} ({host_machine}) {rel}", flush=True)
        index = {
            "package": "qwen4moe:fp8",
            "scope": f"offline {args.inventory} exports",
            "arch": args.arch,
            "host_machine": host_machine,
            "programs": programs,
        }
        (args.output / "inventory.json").write_text(json.dumps(index, indent=2) + "\n")
    if torch.cuda.is_initialized():
        raise RuntimeError("Offline export initialized the CUDA runtime")


if __name__ == "__main__":
    main()
