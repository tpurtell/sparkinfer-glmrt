#!/usr/bin/env python3
"""Time Qwen4 MoE's fixed-route BF16 projections alone: ``prefill_config`` (today's route for every
row count), the shared ``decode_tma_tiles`` default, and candidate 16-row tiles.

Qwen4 MoE builds its BF16 core projections as ``TmaBf16Projection(n, k, tiles_by_rows=())``: one
``prefill_config`` tile (64 or 128 columns, no K split) at every live row count, so the narrow
decode shapes launch 5 to 16 CTAs. Row tiles retile the same per-element K16 MMA accumulation
(``RowTiledBf16Projection``), so every tile here must give ``prefill_config``'s bits.

Per shape and row count, one program per arm (random BF16 weights and activations):

  current  ``TmaBf16Projection(n, k, tiles_by_rows=())``
  default  ``TmaBf16Projection(n, k)``: the shared ``decode_tma_tiles(n, k)`` table
  cand     one tile alone (``warp_layout``, ``tile_m`` 16, ``tile_n``, stages, ``tile_k``), timed at
           rows <= 16 only

Timing: the median of CUDA-event timings of one launch, L2 flushed before each launch and the GPU
held busy while the host enqueues, the arms taken in turn every iteration (L2-cold weights).
Outputs start as NaN and every arm is compared with ``current`` on int16 views; a difference is
marked ``!`` and fails the run. ``--compile-only`` builds every program without a GPU (fills the
b12x disk compile cache for the timed run).

  python benchmarks/bench_cuteafd_qwen4moe_decode_tiles.py [--json out.json] [--iters 30]
      [--rows 1,2,4,8,16,32,64] [--shapes 260x8192,...] [--compile-only]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from functools import partial
from pathlib import Path

import torch

# Qwen4-35B-A3B fixed BF16 projections, [N, K], with per-step launches at C1 (40 layers: 30 GDN, 10
# full attention; HC down/up twice a layer plus the final mixer).
SHAPES = {
    (260, 8192): ("HC down + inject", 80),
    (256, 8192): ("HC final mixer down", 1),
    (8192, 256): ("HC up", 81),
    (2048, 4096): ("GDN / attention o_proj", 40),
    (1025, 2048): ("shared expert gate|up|gate", 40),
    (2048, 512): ("shared expert down", 40),
    (12352, 2048): ("GDN in_proj", 30),
    (9856, 2048): ("attention in_proj", 10),
    (10240, 2048): ("PLE key|value", 1),
}
SMEM_LIMIT = 99 * 1024


def candidates(n: int) -> list[tuple]:
    """(warp_m, warp_n, tile_m, tile_n, stages, tile_k) 16-row tiles. The wide in_proj shapes (N > 8192)
    launch N / 128 CTAs on ``prefill_config`` (97 for GDN in_proj on 188 SMs): try 32 and 64 columns."""
    out = []
    widths = (32, 64) if n > 8192 else (8, 16, 32, 64)
    for tile_n, warp_n, stages, tile_k in itertools.product(widths, (1, 2, 4), (6, 10), (64, 128)):
        if tile_n % (8 * warp_n) or (16 + tile_n) * tile_k * 2 * stages + 1024 > SMEM_LIMIT:
            continue
        out.append((1, warp_n, 16, tile_n, stages, tile_k))
    return out


def tile_name(t) -> str:
    return f"{t[3]}n/w{t[1]}/s{t[4]}/k{t[5]}"


def time_us(launches, iters: int, flush: torch.Tensor) -> list[tuple[float, float]]:
    for launch in launches:
        launch()
    torch.cuda.synchronize()
    times = [[] for _ in launches]
    for _ in range(iters):
        for arm, launch in enumerate(launches):
            flush.max()
            torch.cuda._sleep(3_000_000)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            launch()
            end.record()
            end.synchronize()
            times[arm].append(start.elapsed_time(end) * 1000.0)
    return [(sorted(t)[len(t) // 2], min(t)) for t in times]


def program(launch, n: int, k: int, key: tuple):
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    return compile_program(
        launch, name="bench_qwen4moe_decode_tiles",
        operands=(Operand("x", torch.bfloat16, f"[rows,{k}]"), Operand("w", torch.bfloat16, f"[{n},{k}]"),
                  Operand("out", torch.bfloat16, f"[rows,{n}]", "out")),
        scalars=(Scalar("rows"),), key=key)


def run(launch, out: torch.Tensor) -> torch.Tensor:
    out.fill_(float("nan"))
    launch()
    torch.cuda.synchronize()
    return out.clone()


def same_bits(want: torch.Tensor, got: torch.Tensor) -> bool:
    return not bool(torch.isnan(want).any()) and bool(torch.equal(want.view(torch.int16), got.view(torch.int16)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--rows", default="1,2,4,8,16,32,64")
    parser.add_argument("--shapes", default=",".join(f"{n}x{k}" for n, k in SHAPES))
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    rows_list = [int(v) for v in args.rows.split(",")]
    shapes = [tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",")]
    if any(s not in SHAPES for s in shapes):
        parser.error(f"--shapes takes {list(SHAPES)}")

    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection, decode_tma_tiles

    def build(n, k):
        cur = TmaBf16Projection(n, k, tiles_by_rows=())
        dflt = TmaBf16Projection(n, k)
        arms = [("current", None, cur, program(cur, n, k, ("cur",) + cur.key())),
                ("default", None, dflt, program(dflt, n, k, ("dflt",) + dflt.key()))]
        for t in candidates(n):
            proj = TmaBf16Projection(n, k, tiles_by_rows=(), warp_layout=(t[0], t[1]), tile_m=t[2], tile_n=t[3],
                                     num_stages=t[4], tile_k=t[5])
            arms.append(("cand", t, proj, program(proj, n, k, ("cand",) + proj.key())))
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
    flush = torch.zeros(512 << 20, dtype=torch.uint8, device=dev)
    props = torch.cuda.get_device_properties(0)
    results, status = [], "passed"
    for n, k in shapes:
        arms = build(n, k)
        w = (torch.randn((n, k), generator=gen, device=dev) / 16).bfloat16()
        x = torch.randn((max(rows_list), k), generator=gen, device=dev).bfloat16()
        label, per_step = SHAPES[(n, k)]
        print(f"\n[{n}, {k}] {label} (x{per_step} a C1 step); decode_tma_tiles {decode_tma_tiles(n, k)}")
        for rows in rows_list:
            out = torch.empty((rows, n), dtype=torch.bfloat16, device=dev)
            live = [a for a in arms if a[0] != "cand" or rows <= 16]
            launches = [partial(a[3].launch, x[:rows], w, out, scalars=(rows,)) for a in live]
            outputs = [run(launch, out) for launch in launches]
            same = [same_bits(outputs[0], got) for got in outputs]
            timed = time_us(launches, args.iters, flush)
            cells = []
            for (arm, tile, _, _), ok, (median, low) in zip(live, same, timed):
                cells.append({"shape": [n, k], "rows": rows, "arm": arm, "tile": tile, "us": round(median, 2),
                              "min_us": round(low, 2), "same_bits": ok})
                if not ok:
                    status = "mismatch"
            results += cells
            cur, dflt = cells[0], cells[1]
            cands = [c for c in cells[2:] if c["same_bits"]]
            best = min(cands, key=lambda c: c["us"]) if cands else None
            line = (f"  rows {rows:3d}: current {cur['us']:8.2f}  default {dflt['us']:8.2f}{' ' if dflt['same_bits'] else '!'}")
            if best:
                line += f"  best {best['us']:8.2f} {tile_name(best['tile'])}"
            line += f"  ({sum(not c['same_bits'] for c in cells)} mismatches)"
            print(line, flush=True)
    report = {"benchmark": "bench_cuteafd_qwen4moe_decode_tiles", "command": sys.argv, "device": props.name,
              "sms": props.multi_processor_count, "iters": args.iters, "timing": "L2-cold median, CUDA events",
              "status": status, "results": results}
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    if status != "passed":
        print("MISMATCH: an arm marked '!' differs in bits from prefill_config's tile")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
