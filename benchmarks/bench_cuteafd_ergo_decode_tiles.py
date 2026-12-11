#!/usr/bin/env python3
"""Time Ergo's static BF16 core projections alone: ``prefill_config`` (today's route at every row
count), the shared ``decode_tma_tiles`` default, and candidate row tiles.

Ergo exports its BF16 core as ``TmaBf16Projection(n, k, tiles_by_rows=())`` (``*_static``): one
``prefill_config`` tile (64 x 128 or 64 x 64, no K split) at every live row count, so the 8192-wide
projections launch 64 CTAs and the 256-expert router 4 CTAs on 188 SMs. Row tiles retile the same
per-element K16 MMA accumulation (``RowTiledBf16Projection``), so every tile must give
``prefill_config``'s bits.

Per shape and row count, one program per arm (random BF16 weights and activations):

  current  ``TmaBf16Projection(n, k, tiles_by_rows=())``
  default  ``TmaBf16Projection(n, k)``: the shared ``decode_tma_tiles(n, k)`` table
  cand     one tile alone (``warp_layout``, ``tile_m``, ``tile_n``, stages, ``tile_k``); 16-row tiles
           are timed at rows <= 16, 32/64-row tiles at rows > 8

Timing: ``--iters`` launches back to back over distinct weight copies (more bytes than L2, so the
weights stream cold as in a decode step), enqueued while the GPU sleeps; the median time per
launch of 5 runs, the arms taken in turn.
Outputs start as NaN and every arm is compared with ``current`` on integer views; a difference is
marked ``!`` and fails the run. ``--compile-only`` builds every program without a GPU (fills the
b12x disk compile cache for the timed run).

  python benchmarks/bench_cuteafd_ergo_decode_tiles.py [--json out.json] [--iters 30]
      [--rows 1,2,4,8,16,32,64] [--shapes 256x8192,...] [--compile-only]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from functools import partial
from pathlib import Path

import torch

# Ergo's static BF16 core, [N, K] -> (label, output dtype, launches per 1-RTX C1 step).
SHAPES = {
    (256, 8192): ("router (F32)", "f32", 63),
    (8192, 8192): ("wo | shared up | shared down", "bf16", 190),
    (10240, 8192): ("qkv", "bf16", 64),
    (32768, 8192): ("dense up", "bf16", 1),
    (8192, 32768): ("dense down", "bf16", 1),
    # TP2 rank shapes (2-RTX cards).
    (5120, 8192): ("TP2 qkv", "bf16", 64),
    (8192, 4096): ("TP2 wo | shared down (F32)", "f32", 127),
    (4096, 8192): ("TP2 shared up", "bf16", 63),
    (16384, 8192): ("TP2 dense up", "bf16", 1),
    (8192, 16384): ("TP2 dense down (F32)", "f32", 1),
}
SMEM_LIMIT = 99 * 1024


def _fits(tile_m: int, tile_n: int, stages: int, tile_k: int) -> bool:
    return (tile_m + tile_n) * tile_k * 2 * stages + 1024 <= SMEM_LIMIT


def candidates(n: int, k: int) -> list[tuple]:
    """(warp_m, warp_n, tile_m, tile_n, stages, tile_k) tiles: 16-row tiles, and 32/64-row tiles."""
    out = []
    if n <= 1024:
        small = itertools.product((8, 16, 32), (1, 2, 4), (6, 10, 16), (64, 128, 256))
    else:
        small = itertools.product((16, 32, 64), (1, 2, 4), (4, 8, 12), (64, 128))
    for tile_n, warp_n, stages, tile_k in small:
        if tile_n % (8 * warp_n) or k % tile_k or not _fits(16, tile_n, stages, tile_k):
            continue
        out.append((1, warp_n, 16, tile_n, stages, tile_k))
    widths = (8, 16, 32) if n <= 1024 else (64, 128)
    for tile_m, warp_m, tile_n, warp_n, stages in itertools.product((32, 64), (2, 4), widths, (1, 2), (4, 6, 8)):
        if tile_m % (16 * warp_m) or tile_n % (8 * warp_n) or not _fits(tile_m, tile_n, stages, 64):
            continue
        out.append((warp_m, warp_n, tile_m, tile_n, stages, 64))
    return out


def tile_name(t) -> str:
    return f"{t[2]}m/{t[3]}n/w{t[0]}x{t[1]}/s{t[4]}/k{t[5]}"


def time_us(launches, iters: int, copies: int) -> list[tuple[float, float]]:
    """Per arm: ``iters`` launches back to back over ``copies`` distinct weight copies (more bytes
    than L2, so every launch streams its weights cold, as in a decode step), enqueued while the GPU
    sleeps; the time per launch of 5 such runs (median, min), the arms taken in turn every run."""
    for launch in launches:
        launch(0)
    torch.cuda.synchronize()
    times = [[] for _ in launches]
    for _ in range(5):
        for arm, launch in enumerate(launches):
            torch.cuda._sleep(20_000_000)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for i in range(iters):
                launch(i % copies)
            end.record()
            end.synchronize()
            times[arm].append(start.elapsed_time(end) * 1000.0 / iters)
    return [(sorted(t)[len(t) // 2], min(t)) for t in times]


def _torch_dtype(output: str):
    return torch.float32 if output == "f32" else torch.bfloat16


def program(launch, n: int, k: int, output: str, key: tuple):
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    return compile_program(
        launch, name="bench_ergo_decode_tiles",
        operands=(Operand("x", torch.bfloat16, f"[rows,{k}]"), Operand("w", torch.bfloat16, f"[{n},{k}]"),
                  Operand("out", _torch_dtype(output), f"[rows,{n}]", "out")),
        scalars=(Scalar("rows"),), key=(output,) + key)


def run(launch, out: torch.Tensor) -> torch.Tensor:
    out.fill_(float("nan"))
    launch()
    torch.cuda.synchronize()
    return out.clone()


def same_bits(want: torch.Tensor, got: torch.Tensor) -> bool:
    view = torch.int32 if want.dtype == torch.float32 else torch.int16
    return not bool(torch.isnan(want).any()) and bool(torch.equal(want.view(view), got.view(view)))


def timed_at(tile, rows: int) -> bool:
    return rows <= 16 if tile[2] == 16 else rows > 8


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--iters", type=int, default=64)
    parser.add_argument("--rows", default="1,2,4,8,16,32,64")
    parser.add_argument("--shapes", default=",".join(f"{n}x{k}" for n, k in SHAPES))
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    rows_list = [int(v) for v in args.rows.split(",")]
    shapes = [tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",")]
    if any(s not in SHAPES for s in shapes):
        parser.error(f"--shapes takes {list(SHAPES)}")

    import cutlass
    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection, decode_tma_tiles

    def build(n, k):
        output = SHAPES[(n, k)][1]
        dtype = cutlass.Float32 if output == "f32" else cutlass.BFloat16
        cur = TmaBf16Projection(n, k, out_dtype=dtype, tiles_by_rows=())
        dflt = TmaBf16Projection(n, k, out_dtype=dtype)
        arms = [("current", None, cur, program(cur, n, k, output, ("cur",) + cur.key())),
                ("default", None, dflt, program(dflt, n, k, output, ("dflt",) + dflt.key()))]
        for t in candidates(n, k):
            proj = TmaBf16Projection(n, k, out_dtype=dtype, tiles_by_rows=(), warp_layout=(t[0], t[1]),
                                     tile_m=t[2], tile_n=t[3], num_stages=t[4], tile_k=t[5])
            arms.append(("cand", t, proj, program(proj, n, k, output, ("cand",) + proj.key())))
        return arms

    if args.compile_only:
        from b12x._lib.aot_target import describe_target

        describe_target(120)  # CPU-only: compile for the RTX target without a driver
        total = 0
        for n, k in shapes:
            arms = build(n, k)
            total += len(arms)
            print(f"[{n}, {k}] {SHAPES[(n, k)][0]}: {len(arms)} programs; decode_tma_tiles {decode_tma_tiles(n, k)}",
                  flush=True)
        print(f"compiled {total} programs")
        return 0

    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(0)
    props = torch.cuda.get_device_properties(0)
    results, status = [], "passed"
    for n, k in shapes:
        arms = build(n, k)
        label, output, per_step = SHAPES[(n, k)]
        copies = max(2, min(64, -(-(768 << 20) // (n * k * 2))))
        ws = [(torch.randn((n, k), generator=gen, device=dev) / 16).bfloat16() for _ in range(copies)]
        x = torch.randn((max(rows_list), k), generator=gen, device=dev).bfloat16()
        mib = n * k * 2 / 2**20
        print(f"\n[{n}, {k}] {label} ({mib:.0f} MiB, x{per_step} a C1 step); decode_tma_tiles {decode_tma_tiles(n, k)}")
        for rows in rows_list:
            out = torch.empty((rows, n), dtype=_torch_dtype(output), device=dev)
            live = [a for a in arms if a[0] != "cand" or timed_at(a[1], rows)]
            launches = [lambda i, p=a[3]: p.launch(x[:rows], ws[i], out, scalars=(rows,)) for a in live]
            outputs = [run(partial(launch, 0), out) for launch in launches]
            same = [same_bits(outputs[0], got) for got in outputs]
            timed = time_us(launches, args.iters, copies)
            cells = []
            for (arm, tile, _, _), ok, (median, low) in zip(live, same, timed):
                cells.append({"shape": [n, k], "rows": rows, "arm": arm, "tile": tile, "us": round(median, 2),
                              "min_us": round(low, 2), "same_bits": ok})
                if not ok:
                    status = "mismatch"
            results += cells
            cur, dflt = cells[0], cells[1]
            cands = sorted((c for c in cells[2:] if c["same_bits"]), key=lambda c: c["us"])
            line = (f"  rows {rows:3d}: current {cur['us']:8.2f} ({n * k * 2 / cur['us'] / 1e3:5.0f} GB/s)"
                    f"  default {dflt['us']:8.2f}{' ' if dflt['same_bits'] else '!'}")
            for c in cands[:3]:
                line += f"  {c['us']:8.2f} {tile_name(c['tile'])}"
            line += f"  ({sum(not c['same_bits'] for c in cells)} mismatches)"
            print(line, flush=True)
    report = {"benchmark": "bench_cuteafd_ergo_decode_tiles", "command": sys.argv, "device": props.name,
              "sms": props.multi_processor_count, "iters": args.iters, "timing": "back-to-back launches over L2-exceeding weight copies, median of 5",
              "status": status, "results": results}
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    if status != "passed":
        print("MISMATCH: an arm marked '!' differs in bits from prefill_config's tile")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
