#!/usr/bin/env python3
"""Export one Ling-3.3 FITQ2 or wide FP8 expert program offline for ABI and codegen checks.

Use CuteAFD's shared EXL3 and FP8 packagers for production manifests. 65..128 INT8 rows use
two launches of the m64 program. The width-256 spill probe is audit-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import fitq2_slot_programs as fsp


def programs(arch):
    for other in (False, True):
        for p in fsp.work(arch, "LMHX", "ling33", other):
            if p["width"] != 256 and p["path"] != "c6_decode":
                yield p


def fp8_programs(arch):
    # Spark merges two retained wire units. RTX uses direct BF16 rows.
    for name in ("ling33", "ling33_post10"):
        for tp in range(1, 9) if arch == "sm_121a" else (1, 2):
            for cap in (64, 128, 2752, 4096):
                yield dict(arch=arch, geometry=name, tp=tp, cap=cap, row_addresses=False)
            if arch == "sm_121a":
                yield dict(arch=arch, geometry=name, tp=tp, cap=8192, row_addresses=True)


def compile_fp8(p):
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot

    g = GEOMETRIES[p["geometry"]].with_tp(p["tp"])
    segmented = p["row_addresses"]
    return compile_fp8_moe_aot(g, route="stream" if segmented else "auto",
                               max_rows=p["cap"], wire=p["arch"] == "sm_121a",
                               row_addresses=segmented)


def export(p, output, *, physical_sms=None):
    workspace_sms = fsp.SMS[p["arch"]]
    if physical_sms is None:
        physical_sms = workspace_sms
    if not 0 < physical_sms <= workspace_sms:
        raise ValueError(f"physical_sms must be in 1..{workspace_sms}")
    from b12x._lib.aot_target import describe_target

    target = describe_target(p["arch"], sm_count=physical_sms)
    from b12x.integration.cuteafd._common import exportable_compilation

    if "geometry" in p:
        with exportable_compilation():
            program = compile_fp8(p)
        return emit(output, [("fp8_moe", program)], dict(
            p, physical_sms=physical_sms, abi=program.abi, binding=program.geometry,
            scratch=program.scratch_bytes(p["cap"])["scratch"]))
    with exportable_compilation():
        launch = fsp.compile_program(p, p["cls"], target)
    bound = (launch.slot_class, launch.route_num_experts, launch.intermediate_size,
             launch.activation, launch.path, launch.live_rows, launch.size_m,
             float(launch.kernel.driver.swiglu_limit) or None)
    expected = (p["cls"], p["experts"], p["width"], p["activation"],
                p["path"].removesuffix("_live"), p["path"].endswith("_live"), p["cap"], p["swiglu_limit"])
    if bound != expected:
        raise ValueError(f"compiler bound {bound}, expected {expected}")
    emit(output, [("v41_exl3_core", launch.compiled), ("v41_exl3_sum", launch.topk_sum.compiled)],
         dict(p, physical_sms=physical_sms, workspace_sms=workspace_sms,
              menu=launch.code_menu, shared_bytes=launch.shared_memory_bytes))


def emit(output, programs, manifest):
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for label, program in programs:
        program.export_to_c(str(output), label, "cuteafd_" + label)
        for suffix in (".h", ".o"):
            file = output / (label + suffix)
            hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest["sha256"] = hashes
    (output / "program.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=sorted(fsp.SMS), required=True)
    parser.add_argument("--physical-sms", type=int)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--program", help="exact name from --list")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    choices = {fsp.name(p): p for p in programs(args.arch)}
    for p in fp8_programs(args.arch):
        choices["{arch} {geometry} fp8 tp{tp} cap={cap}".format(**p)] = p
    if args.list:
        print(*choices, sep="\n")
        return
    if args.program not in choices or args.output is None:
        parser.error("select --program from --list and supply --output")
    export(choices[args.program], args.output, physical_sms=args.physical_sms)


if __name__ == "__main__":
    main()
