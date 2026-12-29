"""Compile named Qwen4 MoE nonexpert CuTe templates CPU-only for one target."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from export_ernie55_mla_dsa import cuda_elf_flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, type=int, choices=(120, 121))
    parser.add_argument("--host-machine", choices=("x86_64", "aarch64"),
                        help="default: x86_64 for RTX SM120 and aarch64 for GB10 SM121")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--program", action="append", help="one public link name, repeatable; defaults to all")
    parser.add_argument("--include-bms", action="store_true", help="include opt-in BMS (i4m / i8:i4m) core programs")
    parser.add_argument("--include-rht128", action="store_true", help="include opt-in RHT_128 BMS (i4mr / i8:i4mr) core programs")
    parser.add_argument("--include-compact", action="store_true",
                        help="include the opt-in MC compact-core (K8/K6 trellis) projection seams")
    parser.add_argument("--include-head-split", action="store_true",
                        help="include the qwen4moe2_* two-GPU head-split BF16 core programs (including *_live)")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core, head_split_program_inventory, program_inventory

    describe_target(args.arch)
    host = args.host_machine or ("x86_64" if args.arch == 120 else "aarch64")
    inventory = program_inventory(
        include_bms=bool(args.include_bms or args.program),
        include_rht128=bool(args.include_rht128 or args.program),
        include_compact=bool(args.include_compact or args.program),
    )
    if args.include_head_split or args.program:
        inventory |= head_split_program_inventory(include_live=True)
    chosen = args.program or list(inventory)
    if len(set(chosen)) != len(chosen) or not set(chosen) <= inventory.keys():
        parser.error("expected distinct supported Qwen4 MoE nonexpert program names")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in chosen:
        cap, _ = inventory[name]
        with exportable_compilation():
            program = compile_qwen4moe_core(name)
            program.export_to_c(str(args.output), name, name, host_machine=host)
        header = validate_exported_header(program, args.output / f"{name}.h", name)
        blob = (args.output / f"{name}.o").read_bytes()
        machine = int.from_bytes(blob[18:20], "little")
        if blob[:6] != b"\x7fELF\x02\x01" or machine != {"x86_64": 62, "aarch64": 183}[host]:
            raise ValueError(f"{name}: expected {host} host ELF, got e_machine {machine}")
        flags = cuda_elf_flags(blob)
        if not flags or any((flag >> 8) & 0xFF != args.arch for flag in flags):
            raise ValueError(f"{name}: unexpected embedded device target flags {flags}")
        receipt = dict(schema="qwen4moe.bf16-core-program.v1", name=name, arch=args.arch, host_machine=host, capacity_rows=cap, abi=program.abi, geometry=program.geometry,
                       scratch_bytes=program.scratch_bytes(cap), header=header, cuda_elf_flags=flags,
                       object_sha256=hashlib.sha256(blob).hexdigest())
        (args.output / f"{name}.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"exported sm{args.arch} {name}", flush=True)
    if torch.cuda.is_initialized():
        raise RuntimeError("offline export initialized CUDA")


if __name__ == "__main__":
    main()
