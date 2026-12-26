"""Compile Ling-3.3-flash core CuTe DSL AOT programs CPU-only for SM120 or SM121.

Exports Ling-3.3-flash coordinator programs from ``b12x.integration.cuteafd.ling33_csa``:
- K1: ``ling33_index_producer_c_m{64,128,4096}`` (+ ``_live``), 1,680 B tail / 640 B replay
- K2: ``ling33_kda_commit_c_m{64,128}{,_bf16}`` (and TP2 ``ling332_``)
- K3: ``ling33_index_topk_{decode,prefill}_m*`` (+ ``_live``), ``ling33_index_expand`` (+ ``_live``)
- K4: ``ling33_mla_{q_absorb,uv,gate_uv}_bf16_h{64,32}_{decode,prefill}`` (+ ``_live``),
      ``ling33_mla_rank_norm_pack_*`` (+ ``_live``), ``ling33_mla_bms_*``,
      ``ling33_sparse_mla_{decode,prefill}_h{64,32}_*`` across all 8 MLA KV modes
- K5: ``ling33_add_rmsnorm_h4096{,_head_split}{,_live}``,
      ``ling33_kda_core_m{64,128,4096}{,_bf16}{,_live}`` (and TP2 ``ling332_``)

Strictly CPU-only: sets ``CUDA_VISIBLE_DEVICES=""``, configures ``describe_target``,
verifies every generated header against ``program.abi``, verifies ELF64 host machine
and embedded CUDA device arch flags, and asserts ``not torch.cuda.is_initialized()``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import struct


def cuda_elf_flags(blob: bytes) -> list[int]:
    """Find embedded little-endian ELF64 CUDA device objects (e_machine=190) in host ELF."""
    flags: list[int] = []
    offset = 0
    while (offset := blob.find(b"\x7fELF", offset)) != -1:
        if (
            blob[offset + 4 : offset + 7] == b"\x02\x01\x01"
            and len(blob) - offset >= 64
            and struct.unpack_from("<H", blob, offset + 18)[0] == 190
        ):
            flags.append(struct.unpack_from("<I", blob, offset + 48)[0])
        offset += 4
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, type=int, choices=(120, 121))
    parser.add_argument(
        "--host-machine",
        choices=("x86_64", "aarch64"),
        help="default: x86_64 for SM120 and aarch64 for SM121",
    )
    parser.add_argument("--sm-count", type=int, default=None, help="override offline target SM count")
    parser.add_argument("--l2-bytes", type=int, default=None, help="override offline target L2 cache bytes")
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1, help="KDA TP rank layout (1=64H, 2=32H)")
    parser.add_argument("--heads", type=int, choices=(32, 64), default=64, help="MLA head count (64 or 32)")
    parser.add_argument("--max-pool-pages", type=int, default=16384, help="CSA index pool page capacity")
    parser.add_argument("--prefill-rows", type=int, default=4096, help="prefill row capacity")
    parser.add_argument("--include-bms", action="store_true", help="include opt-in BMS i4m / i4m:i8 MLA programs")
    parser.add_argument("--no-live", action="store_true", help="omit *_live decode graph twins")
    parser.add_argument("--no-bf16-kda-state", action="store_true", help="omit BF16 KDA state programs")
    parser.add_argument(
        "--sparse-mla-sm-count",
        type=int,
        default=None,
        help="explicit SM count for sparse_mla decode split planning (avoid host target baking)",
    )
    parser.add_argument("--program", action="append", help="export only named program(s); repeatable")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("CUDA_VISIBLE_DEVICES must be empty for CPU-only AOT export")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd import ling33_csa as m
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header

    describe_target(
        args.arch,
        sm_count=args.sm_count,
        l2_cache_size=args.l2_bytes,
        preserve_existing=False,
    )
    host = args.host_machine or ("x86_64" if args.arch == 120 else "aarch64")
    inventory = m.ling33_core_program_inventory(
        tp=args.tp,
        heads=args.heads,
        include_bms=bool(args.include_bms or args.program),
        include_live=not args.no_live,
        include_bf16_kda_state=not args.no_bf16_kda_state,
        max_pool_pages=args.max_pool_pages,
        prefill_rows=args.prefill_rows,
        sm_count=args.sparse_mla_sm_count,
    )
    chosen = args.program or list(inventory)
    if len(set(chosen)) != len(chosen) or not set(chosen) <= inventory.keys():
        unknown = sorted(set(chosen) - set(inventory))
        parser.error(f"unknown or duplicate Ling-3.3 program name(s): {unknown}")

    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "ling33.core-program.v1",
        "arch": args.arch,
        "host_machine": host,
        "sm_count": args.sm_count,
        "l2_bytes": args.l2_bytes,
        "tp": args.tp,
        "heads": args.heads,
        "source_sha256": hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),
        "cutlass_version": importlib.metadata.version("nvidia-cutlass-dsl"),
        "torch_version": torch.__version__,
        "programs": [],
    }
    expected_machine = {"x86_64": 62, "aarch64": 183}[host]
    for name in chosen:
        cap, thunk = inventory[name]
        # Follow CuteAFD's One-SM120-Build contract (export_b12x_dsv4_aot.py:5076):
        # non-BMS sparse_mla_decode emits explicit card plans (_sm170 and _sm188) on SM120
        # so the build never bakes the build host's SM count, while BMS decode and every other
        # program emit a single card-independent .o. On SM121, pass explicit 48 SMs.
        is_non_bms_sparse_decode = (
            name.startswith("ling33_sparse_mla_decode_") and "_i4m" not in name
        )
        if is_non_bms_sparse_decode and args.sparse_mla_sm_count is None:
            if args.arch == 120:
                plan_specs = [(f"{name}_sm170", 170), (f"{name}_sm188", 188)]
            else:
                plan_specs = [(name, 48)]
        else:
            plan_specs = [(name, args.sparse_mla_sm_count if is_non_bms_sparse_decode else None)]

        for label, card_sm in plan_specs:
            print(f"exporting sm{args.arch} ({host}) {label} (cap={cap})", flush=True)
            with exportable_compilation():
                if card_sm is None:
                    program = thunk()
                else:
                    program = thunk(sm_count=card_sm, name=label)
                program.export_to_c(str(args.output), label, label, host_machine=host)
            header = validate_exported_header(program, args.output / f"{label}.h", label)
            blob = (args.output / f"{label}.o").read_bytes()
            machine = int.from_bytes(blob[18:20], "little")
            if blob[:6] != b"\x7fELF\x02\x01" or machine != expected_machine:
                raise ValueError(f"{label}: expected {host} ELF64 (e_machine={expected_machine}), got {machine}")
            flags = cuda_elf_flags(blob)
            if not flags or any((flag >> 8) & 0xFF != args.arch for flag in flags):
                raise ValueError(f"{label}: unexpected embedded CUDA ELF flags {[hex(f) for f in flags]}")
            entry = {
                "name": label,
                "base_program": name,
                "capacity_rows": cap,
                **({"card_sm_count": card_sm} if card_sm is not None else {}),
                "abi": program.abi,
                "geometry": program.geometry,
                "scratch_bytes": program.scratch_bytes(cap),
                "header": header,
                "cuda_elf_flags": [hex(f) for f in flags],
                "object_sha256": hashlib.sha256(blob).hexdigest(),
            }
            receipt["programs"].append(entry)
            (args.output / f"{label}.json").write_text(json.dumps(entry, indent=2) + "\n")
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if torch.cuda.is_initialized():
        raise RuntimeError("offline CPU-only export initialized CUDA")


if __name__ == "__main__":
    main()
