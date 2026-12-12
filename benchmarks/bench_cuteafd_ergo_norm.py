#!/usr/bin/env python3
"""Ergo RMS norm: the shipped ``ErgoNorm`` (vector loads, ``ctas`` CTAs a row) against the scalar
one-CTA ``VectorizedRms`` it replaced, bit for bit, and timed.

For ``pre`` (F32 -> BF16) and ``post`` (BF16 -> F32) and each row count: the reference program
(``VectorizedRms(8192)`` with Ergo's operands, the old exact route), ``ErgoNorm`` at one fixed
``ctas`` for every ``ctas``, the shipped ``NORM_CTAS_BY_ROWS`` route and its ``_live`` twin
(``*live_rows_ptr`` = rows, then rows - 1, whose last row must stay untouched). Outputs start as NaN and are compared on integer views.

Timing: 200 back-to-back launches enqueued while the GPU sleeps, the median of 9 runs divided
by 200. Inputs stay L2-resident, as a decode norm's input does.

  python benchmarks/bench_cuteafd_ergo_norm.py [--rows 1,2,4,8,16,64] [--json out.json] [--compile-only]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

CTAS = (1, 2, 4, 8, 16)


def graph_us(launch, reps: int = 200, runs: int = 9) -> float:
    """Time per launch of ``reps`` back-to-back launches enqueued while the GPU sleeps (median of runs)."""
    launch()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        torch.cuda._sleep(20_000_000)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            launch()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / reps)
    return sorted(times)[len(times) // 2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", default="1,2,4,8,16,64,65")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    rows_list = [int(v) for v in args.rows.split(",")]

    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows
    from b12x.integration.cuteafd.ergo_residual import ErgoNorm, _ErgoNormLive
    from b12x.integration.cuteafd.vision_rms import VectorizedRms
    import cutlass
    import cutlass.cute as cute

    class Reference:
        def __init__(self):
            self.norm = VectorizedRms(8192)

        @cute.jit
        def __call__(self, x, weight, out, rows, stream):
            self.norm(x, weight, out, rows, cutlass.Float32(1e-12), stream)

    def program(launch, op, live, key):
        src, dst = (torch.float32, torch.bfloat16) if op == "pre" else (torch.bfloat16, torch.float32)
        return compile_program(launch, name=f"bench_ergo_norm_{op}", operands=with_live_rows((
            Operand("x", src, "[rows,8192]"), Operand("weight", torch.float32, "[8192]"),
            Operand("out", dst, "[rows,8192]", "out")), live), scalars=(Scalar("rows"),), key=key)

    if args.compile_only:
        from b12x._lib.aot_target import describe_target

        describe_target(120)
        for op in ("pre", "post"):
            program(Reference(), op, False, (op, "reference"))
            for c in CTAS:
                program(ErgoNorm(((2**31 - 1, c),)), op, False, (op, "ctas", c))
            program(ErgoNorm(), op, False, (op, "shipped") + ErgoNorm().key())
            program(_ErgoNormLive(), op, True, (op, "live") + ErgoNorm().key())
        print("compiled")
        return 0

    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(0)
    status, results = "passed", []
    for op in ("pre", "post"):
        src, dst = (torch.float32, torch.bfloat16) if op == "pre" else (torch.bfloat16, torch.float32)
        view = torch.int16 if dst == torch.bfloat16 else torch.int32
        ref = program(Reference(), op, False, (op, "reference"))
        arms = [(f"ctas{c}", program(ErgoNorm(((2**31 - 1, c),)), op, False, (op, "ctas", c)), False) for c in CTAS]
        arms.append(("shipped", program(ErgoNorm(), op, False, (op, "shipped") + ErgoNorm().key()), False))
        arms.append(("live", program(_ErgoNormLive(), op, True, (op, "live") + ErgoNorm().key()), True))
        weight = (1.0 + 0.1 * torch.randn(8192, generator=gen, device=dev)).float()
        for rows in rows_list:
            x = (3.0 * torch.randn((rows, 8192), generator=gen, device=dev)).to(src)
            out = torch.empty((rows, 8192), dtype=dst, device=dev)
            live = torch.tensor([rows], dtype=torch.int32, device=dev)

            def launcher(prog, is_live, live_ptr=live):
                ops = (x, weight, out) + ((live_ptr,) if is_live else ())
                return lambda: prog.launch(*ops, scalars=(rows,))

            out.fill_(float("nan"))
            launcher(ref, False)()
            torch.cuda.synchronize()
            want = out.clone()
            line = f"{op} rows {rows:3d}: reference {graph_us(launcher(ref, False)):6.2f} us"
            for name, prog, is_live in arms:
                out.fill_(float("nan"))
                launcher(prog, is_live)()
                torch.cuda.synchronize()
                same = bool(torch.equal(want.view(view), out.view(view)))
                if is_live and rows > 1:
                    short = torch.tensor([rows - 1], dtype=torch.int32, device=dev)
                    out.fill_(float("nan"))
                    launcher(prog, True, short)()
                    torch.cuda.synchronize()
                    same = same and bool(torch.equal(want[:-1].view(view), out[:-1].view(view))) \
                        and bool(torch.isnan(out[-1].float()).all())
                us = graph_us(launcher(prog, is_live))
                results.append({"op": op, "rows": rows, "arm": name, "us": round(us, 3), "same_bits": same})
                status = status if same else "mismatch"
                line += f"  {name} {us:6.2f}{' ' if same else '!'}"
            print(line, flush=True)
    if args.json is not None:
        args.json.write_text(json.dumps({"benchmark": "bench_cuteafd_ergo_norm", "status": status,
                                         "device": torch.cuda.get_device_name(), "results": results}, indent=2))
    if status != "passed":
        print("MISMATCH: an arm marked '!' differs in bits from the reference norm")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
