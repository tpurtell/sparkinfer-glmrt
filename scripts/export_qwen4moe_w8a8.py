"""Export one planned Qwen4-MoE W8A8 rank layout, with a typed standalone receipt."""

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

from export_ernie55_mla_dsa import cuda_elf_flags


def attest_rank(binding, units_per_expert, owned_units):
    """Reproduce the loader's RankUnits::fingerprint and physical i16 lookup."""
    world, rank, layer = (binding[k] for k in ("world", "rank", "layer"))
    if not (1 <= world <= 8 and 0 <= rank < world and 0 <= layer <= 40):
        raise ValueError("invalid Qwen4-MoE rank/layer")
    logical_units = []
    first_unit = []
    offset = 0
    if world <= 4:
        base, remainder = divmod(4, world)
        canonical = (rank - layer) % world if remainder else rank
        start = canonical * base + min(canonical, remainder)
        span = list(range(start, start + base + int(canonical < remainder)))
    for expert in range(256):
        units = span if world <= 4 else [u for u in range(4) if (4 * expert + u + layer) % world == rank]
        if units and len(units) != units_per_expert:
            raise ValueError("rank has a different local width than the exported projection")
        logical_units.append(units)
        first_unit.append(offset if units else -1)
        offset += len(units)
    if offset != owned_units:
        raise ValueError("physical unit count differs from exported weight geometry")
    identity = hashlib.sha256(b"cuteafd-tp-units-v1")
    identity.update(struct.pack("<6Q", layer, rank, world, 128, 4, 256))
    for units in logical_units:
        identity.update(struct.pack(f"<{len(units) + 1}Q", len(units), *units))
    fingerprint = identity.hexdigest()
    if fingerprint != binding["unit_map_fingerprint"]:
        raise ValueError("unit-map fingerprint disagrees with loader")
    return {
        "world": world,
        "rank": rank,
        "layer": layer,
        "owned_units": owned_units,
        "unit_map_fingerprint": fingerprint,
        "first_unit_le_i16_sha256": hashlib.sha256(struct.pack("<256h", *first_unit)).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", type=int, choices=(120, 121), required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--units-per-expert", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--owned-units", type=int, required=True)
    parser.add_argument(
        "--bindings",
        type=Path,
        required=True,
        help="JSON array of loader world/rank/layer fingerprints for this shape",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bindings = [
        attest_rank(b, args.units_per_expert, args.owned_units) for b in json.loads(args.bindings.read_text())
    ]
    if not bindings or len({(b["world"], b["rank"], b["layer"]) for b in bindings}) != len(bindings):
        raise ValueError("expected distinct, nonempty topology bindings")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
    from b12x.integration.cuteafd.qwen4moe_w8a8 import compile_qwen4moe_w8a8_aot

    describe_target(args.arch)
    args.output.mkdir(parents=True, exist_ok=True)
    with exportable_compilation():
        program = compile_qwen4moe_w8a8_aot(
            max_rows=args.rows, units_per_expert=args.units_per_expert, owned_units=args.owned_units
        )
        program.export_to_c(str(args.output), program.name, program.name)
    header = validate_exported_header(program, args.output / f"{program.name}.h", program.name)
    blob = (args.output / f"{program.name}.o").read_bytes()
    flags = cuda_elf_flags(blob)
    if not flags or any((f >> 8) & 0xFF != args.arch for f in flags):
        raise ValueError(f"Unexpected embedded device target flags {flags}")
    receipt = {
        "schema": "qwen4moe.w8a8-rank-program.v1",
        "rank_bindings": bindings,
        "name": program.name,
        "arch": args.arch,
        "abi": program.abi,
        "geometry": program.geometry,
        "scratch_bytes": program.scratch_bytes(args.rows),
        "header": header,
        "object_sha256": hashlib.sha256(blob).hexdigest(),
        "cuda_elf_flags": flags,
    }
    if torch.cuda.is_initialized():
        raise RuntimeError("Offline export initialized the CUDA runtime")
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
