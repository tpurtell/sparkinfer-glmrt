#!/usr/bin/env python3
"""CPU-only AOT package of the shared Ergo rank and partial reply ABI."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.ergo_exl3_rank import compile_ergo_exl3_rank_aot, compile_ergo_exl3_route_rows_aot, WIDTHS
from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", required=True, choices=("120", "121"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--rows", type=int, default=2048)
    args = p.parse_args()
    describe_target(int(args.arch))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"arch": "sm" + args.arch, "programs": {}}
    pending = [(f"ergo_exl3_rank_{width}", compile_ergo_exl3_rank_aot,
                dict(width=width, max_rows=args.rows)) for width in WIDTHS]
    pending.extend((f"ergo_exl3_{name}", compile_ergo_exl3_route_rows_aot,
                    dict(ingress=ingress, max_rows=args.rows))
                   for name, ingress in (("gather", True), ("scatter", False)))
    pending.extend((f"ergo_exl3_partial_{fmt}", compile_expert_partial_aot,
                    dict(width=8192, topk=8, format=fmt, rotated=False))
                   for fmt in ("bf16", "fp8", "nvfp4"))
    for name, factory, kw in pending:
        print(name, kw, flush=True)
        with exportable_compilation():
            program = factory(**kw)
            program.export_to_c(str(args.output), name, name)
        header = args.output / (name + ".h")
        obj = args.output / (name + ".o")
        manifest["programs"][name] = dict(abi=program.abi, geometry=program.geometry,
            scratch=program.scratch_bytes(args.rows),
            header=validate_exported_header(program, header, name),
            object_sha256=hashlib.sha256(obj.read_bytes()).hexdigest(),
            header_sha256=hashlib.sha256(header.read_bytes()).hexdigest())
        assert not torch.cuda.is_initialized(), "unexpected live CUDA initialization"
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
