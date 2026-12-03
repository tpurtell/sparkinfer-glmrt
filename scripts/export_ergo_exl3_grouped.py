#!/usr/bin/env python3
"""CPU-only AOT package of device-grouped local Ergo EXL3 ranks."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.ergo_exl3_grouped import compile_ergo_exl3_grouped_aot, LOCAL_WIDTHS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", required=True, choices=("120", "121"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--rows", type=int, default=4096)
    args = p.parse_args()
    describe_target(int(args.arch))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"arch": "sm" + args.arch, "programs": {}}
    pending = [(f"ergo_exl3_grouped_{width}", compile_ergo_exl3_grouped_aot,
                dict(width=width, max_rows=args.rows)) for width in LOCAL_WIDTHS]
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
