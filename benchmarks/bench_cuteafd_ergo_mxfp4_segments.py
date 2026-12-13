"""GB10 / SM121 microbenchmark for Ergo MXFP4 A8 capacity-8192 row-addressed waves.

Compares, with bitwise parity verified before timing:
- two_singletons: 2 separate contiguous singleton launches (m4096)
- merged_copy_out (when 2*unit_rows <= 4096): 1 contiguous m4096 launch + 2 D2D copy-outs
- row_addressed_segments: 1 row-addressed m8192 segments launch writing directly to
  separate member send slots (zero copy-out)

Default target mirrors ergo-mxfp4-min (TP6 width 704, fp8 wire input, i8 replies,
2x2752 = 5504 rows, plus 2x1024, 2x2048, 2x4096).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess

import torch

from b12x.integration.cuteafd.ergo_mxfp4_a8 import compile_ergo_mxfp4_a8_partials_aot
from b12x.moe._shared.kernels.w4a16.expert_partial import partial_row_bytes

HIDDEN = 8192
EXPERTS = 256
TOPK = 8


def _make_planes(width: int, device):
    g = torch.Generator().manual_seed(width)
    up = torch.randint(0, 256, (EXPERTS, width, 4096), dtype=torch.uint8, generator=g).to(device)
    us = torch.randint(118, 124, (EXPERTS, width, 256), dtype=torch.uint8, generator=g).to(device)
    down = torch.randint(0, 256, (EXPERTS, HIDDEN, width // 2), dtype=torch.uint8, generator=g).to(device)
    ds = torch.randint(118, 124, (EXPERTS, HIDDEN, width // 32), dtype=torch.uint8, generator=g).to(device)
    return up, us, down, ds


def _make_fp8_rows(rows: int, seed: int, device):
    g = torch.Generator().manual_seed(seed)
    vals = torch.randint(0, 120, (rows, HIDDEN), dtype=torch.uint8, generator=g)
    scales = torch.randint(120, 128, (rows, HIDDEN // 32), dtype=torch.uint8, generator=g)
    return torch.cat([vals, scales], dim=-1).to(device).contiguous()


def _make_ids(rows: int, seed: int, device):
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand(rows, EXPERTS, generator=g)
    return scores.topk(TOPK, dim=-1).indices.to(dtype=torch.int32, device=device).contiguous()


def _time_us(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(times)


def _gpu_info() -> dict:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,clocks.current.sm,temperature.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    return {"nvidia_smi": out}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--widths", default="704,672")
    p.add_argument("--formats", default="i8,fp8,bf16")
    p.add_argument("--unit-rows", default="1024,2048,2752,4096")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--iters", type=int, default=15)
    args = p.parse_args()

    device = torch.device("cuda")
    widths = [int(w) for w in args.widths.split(",")]
    formats = [f.strip() for f in args.formats.split(",")]
    unit_sizes = [int(r) for r in args.unit_rows.split(",")]

    results = []
    info = _gpu_info()
    print(json.dumps(info), flush=True)

    for width in widths:
        planes = _make_planes(width, device)
        for fmt in formats:
            singleton = compile_ergo_mxfp4_a8_partials_aot(
                slice_width=width, input_format="fp8", format=fmt, max_rows=4096, row_addresses=False
            )
            segments = compile_ergo_mxfp4_a8_partials_aot(
                slice_width=width, input_format="fp8", format=fmt, max_rows=8192, row_addresses=True
            )
            rec_bytes = partial_row_bytes(HIDDEN, fmt)
            out_row_bytes = TOPK * rec_bytes
            out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
            out_cols = HIDDEN if fmt == "bf16" else rec_bytes
            in_row_bytes = HIDDEN + HIDDEN // 32

            for unit_rows in unit_sizes:
                total = 2 * unit_rows
                scratch = torch.empty(segments.scratch_bytes(total)["scratch"], dtype=torch.uint8, device=device)
                x0 = _make_fp8_rows(unit_rows, 100 + unit_rows, device)
                x1 = _make_fp8_rows(unit_rows, 200 + unit_rows, device)
                ids0 = _make_ids(unit_rows, 300 + unit_rows, device)
                ids1 = _make_ids(unit_rows, 400 + unit_rows, device)
                rm_u = torch.arange(unit_rows, dtype=torch.int32, device=device).view(torch.uint32)
                rm_w = torch.arange(total, dtype=torch.int32, device=device).view(torch.uint32)

                ref0 = torch.empty((unit_rows, TOPK, out_cols), dtype=out_dtype, device=device)
                ref1 = torch.empty((unit_rows, TOPK, out_cols), dtype=out_dtype, device=device)
                seg0 = torch.empty_like(ref0)
                seg1 = torch.empty_like(ref1)

                x_addrs = torch.tensor(
                    [int(x0.data_ptr()) + r * in_row_bytes for r in range(unit_rows)]
                    + [int(x1.data_ptr()) + r * in_row_bytes for r in range(unit_rows)],
                    dtype=torch.int64,
                    device=device,
                )
                out_addrs = torch.tensor(
                    [int(seg0.data_ptr()) + r * out_row_bytes for r in range(unit_rows)]
                    + [int(seg1.data_ptr()) + r * out_row_bytes for r in range(unit_rows)],
                    dtype=torch.int64,
                    device=device,
                )
                merged_ids = torch.cat([ids0, ids1], dim=0).contiguous()

                def run_two_singletons():
                    singleton.launch(x0, ids0, *planes, rm_u, ref0, scratch, scalars=(unit_rows, unit_rows))
                    singleton.launch(x1, ids1, *planes, rm_u, ref1, scratch, scalars=(unit_rows, unit_rows))

                def run_segments():
                    segments.launch(x_addrs, merged_ids, *planes, rm_w, out_addrs, scratch, scalars=(total, total))

                # Correctness gate before timing.
                seg0.zero_()
                seg1.zero_()
                run_two_singletons()
                run_segments()
                torch.cuda.synchronize()
                assert torch.equal(seg0, ref0), f"member 0 mismatch w={width} fmt={fmt} unit={unit_rows}"
                assert torch.equal(seg1, ref1), f"member 1 mismatch w={width} fmt={fmt} unit={unit_rows}"

                two_us = _time_us(run_two_singletons, args.warmup, args.iters)
                seg_us = _time_us(run_segments, args.warmup, args.iters)

                row = {
                    "width": width,
                    "format": fmt,
                    "unit_rows": unit_rows,
                    "wave_rows": total,
                    "bitwise_equal": True,
                    "two_singletons_us": round(two_us, 1),
                    "segments_us": round(seg_us, 1),
                    "speedup_vs_singletons": round(two_us / seg_us, 3),
                }

                if total <= 4096:
                    x_cat = torch.cat([x0, x1], dim=0).contiguous()
                    merged_plane = torch.empty((total, TOPK, out_cols), dtype=out_dtype, device=device)
                    cp0 = torch.empty_like(ref0)
                    cp1 = torch.empty_like(ref1)

                    def run_contig_merged():
                        singleton.launch(x_cat, merged_ids, *planes, rm_w, merged_plane, scratch,
                                         scalars=(total, total))

                    def run_contig_plus_copy():
                        run_contig_merged()
                        cp0.copy_(merged_plane[:unit_rows])
                        cp1.copy_(merged_plane[unit_rows:])

                    run_contig_plus_copy()
                    torch.cuda.synchronize()
                    assert torch.equal(cp0, ref0) and torch.equal(cp1, ref1)
                    contig_us = _time_us(run_contig_merged, args.warmup, args.iters)
                    copy_total_us = _time_us(run_contig_plus_copy, args.warmup, args.iters)
                    row["contig_merged_us"] = round(contig_us, 1)
                    row["contig_plus_copy_out_us"] = round(copy_total_us, 1)
                    row["segments_vs_contig_ratio"] = round(seg_us / contig_us, 3)
                    row["segments_vs_copy_out_speedup"] = round(copy_total_us / seg_us, 3)

                results.append(row)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
