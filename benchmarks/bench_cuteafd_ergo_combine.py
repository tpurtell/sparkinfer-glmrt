#!/usr/bin/env python3
"""Time the Ergo TP reply combine (``compile_ergo_tp_combine_aot``) at decode shapes.

Six Spark ranks' replies (the Spark writer's records of random partials), top-8 routes of 256
experts with one masked slot, per-expert output norm scales. For each format and row count:
the median per launch of 9 runs of 50 back-to-back launches enqueued while the GPU sleeps (replies stay
L2-resident, as RDMA-landed decode replies do), and ``--cold``: one launch after an L2 flush.
Output rows are checked finite and stable across launches (correctness against the reference
operation order is tests/integration/test_cuteafd_tp_replies.py).

  python benchmarks/bench_cuteafd_ergo_combine.py [--formats bf16,fp8] [--rows 1,2,4,8,16,64] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def graph_us(launch, reps: int = 50, runs: int = 9) -> float:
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


def cold_us(launch, flush: torch.Tensor, iters: int = 30) -> float:
    times = []
    for _ in range(iters):
        flush.max()
        torch.cuda._sleep(2_000_000)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        launch()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return sorted(times)[len(times) // 2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--formats", default="bf16,fp8")
    parser.add_argument("--rows", default="1,2,4,8,16,64")
    parser.add_argument("--ranks", type=int, default=6)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    formats = args.formats.split(",")
    rows_list = [int(v) for v in args.rows.split(",")]

    from b12x.integration.cuteafd.ergo_exl3_rank import compile_ergo_exl3_partial_aot
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot

    if args.compile_only:
        from b12x._lib.aot_target import describe_target

        describe_target(120)
        for format in formats:
            compile_ergo_tp_combine_aot(format=format)
            compile_ergo_tp_combine_aot(format=format, live_rows=True)
        print("compiled")
        return 0

    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(596)
    flush = torch.zeros(512 << 20, dtype=torch.uint8, device=dev)
    topk, width, ranks = 8, 8192, args.ranks
    results = []
    for format in formats:
        writer = compile_ergo_exl3_partial_aot(format=format)
        reader = compile_ergo_tp_combine_aot(format=format)
        record = width if format == "bf16" else writer.geometry["row_bytes"]
        dtype = torch.bfloat16 if format == "bf16" else torch.uint8
        empty = torch.empty(1, device=dev)
        for rows in rows_list:
            rowmap = torch.arange(rows, dtype=torch.int32, device=dev).view(torch.uint32)
            replies = []
            for _ in range(ranks):
                part = torch.randn((rows, topk, width), generator=gen, device=dev)
                reply = torch.empty(rows, topk, record, dtype=dtype, device=dev)
                writer.launch(part, empty, empty, empty, rowmap, reply, scalars=[rows, rows, 0, 0])
                replies.append(reply)
            table = torch.tensor([r.data_ptr() for r in replies], dtype=torch.int64, device=dev)
            ids = torch.stack([torch.randperm(256, generator=gen, device=dev)[:topk] for _ in range(rows)])
            ids = ids.to(torch.int32)
            ids[0, 3] = -1
            weights = torch.rand((rows, topk), generator=gen, device=dev) + 0.1
            scale = 0.5 + torch.rand((256, width), generator=gen, device=dev)
            out = torch.full((rows, width), float("nan"), dtype=torch.bfloat16, device=dev)
            operands = (table, rowmap, ids.view(torch.uint32), weights, scale, out)

            def launch():
                reader.launch(*operands, scalars=[ranks, rows, rows])

            launch()
            torch.cuda.synchronize()
            first = out.clone()
            warm = graph_us(launch)
            cold = cold_us(launch, flush)
            stable = bool(torch.equal(first.view(torch.int16), out.view(torch.int16)))
            finite = bool(torch.isfinite(first.float()).all())
            results.append({"format": format, "rows": rows, "ranks": ranks, "warm_us": round(warm, 2),
                            "cold_us": round(cold, 2), "finite": finite, "stable": stable})
            print(f"{format:6s} rows {rows:3d}: warm {warm:7.2f} us  cold {cold:7.2f} us"
                  f"{'' if finite and stable else '  NOT FINITE/STABLE'}", flush=True)
    status = "passed" if all(r["finite"] and r["stable"] for r in results) else "failed"
    if args.json is not None:
        args.json.write_text(json.dumps({"benchmark": "bench_cuteafd_ergo_combine", "status": status,
                                         "device": torch.cuda.get_device_name(), "results": results}, indent=2))
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
