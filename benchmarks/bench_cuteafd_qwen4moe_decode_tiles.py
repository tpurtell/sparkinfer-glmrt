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
import subprocess
import sys
from functools import partial
from pathlib import Path

import cutlass
import torch

# Qwen4-35B-A3B fixed BF16 projections, [N, K], with per-step launches at C1 (40 layers: 30 GDN, 10
# full attention; HC down/up twice a layer plus the final mixer).
SHAPES = {
    (260, 8192): ("HC down + inject", 80, "bf16"),
    (256, 8192): ("HC final mixer down", 1, "bf16"),
    (8192, 256): ("HC up", 81, "bf16"),
    (2048, 4096): ("GDN / attention o_proj", 40, "bf16"),
    (1025, 2048): ("shared expert gate|up|gate", 40, "bf16"),
    (2048, 512): ("shared expert down", 40, "bf16"),
    (12352, 2048): ("GDN in_proj", 30, "bf16"),
    (9856, 2048): ("attention in_proj", 10, "bf16"),
    (10240, 2048): ("PLE key|value", 1, "bf16"),
}

# Qwen4-35B-A3B two-GPU head-split ("qwen4moe2") fixed projections, [N, K], with production output dtype.
HEAD_SPLIT_SHAPES = {
    (6176, 2048): ("GDN in_proj (tp2 half)", 30, "bf16"),
    (5248, 2048): ("attention in_proj (tp2 half)", 10, "bf16"),
    (2048, 2048): ("GDN / attention o_proj (tp2 half)", 40, "fp32"),
    (513, 2048): ("shared expert gate|up|gate (tp2 half)", 40, "bf16"),
    (2048, 256): ("shared expert down (tp2 half)", 40, "fp32"),
}

ALL_SHAPES = {**SHAPES, **HEAD_SPLIT_SHAPES}
SMEM_LIMIT = 99 * 1024


def _gpu_snapshot() -> dict[str, str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,pstate,clocks.sm,clocks.mem,power.draw,clocks_event_reasons.active",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        idx = torch.cuda.current_device()
        line = lines[idx] if idx < len(lines) else (lines[0] if lines else "")
        parts = [p.strip() for p in line.split(",")]
        keys = ("index", "uuid", "name", "pstate", "sm_clock", "mem_clock", "power_draw", "throttle_mask")
        return dict(zip(keys, parts))
    except Exception as exc:
        return {"error": str(exc)}


def _stages_for(k: int, tile_k: int, tile_m: int, tile_n: int) -> tuple[int, ...]:
    k_tiles = k // tile_k
    if k_tiles <= 4:
        return (2, 4) if tile_k == 64 else (2,)
    if tile_m == 16:
        if tile_k == 64:
            return (6, 9) if tile_n == 64 else (6, 10)
        return (4,) if tile_n == 64 else (6,)
    if tile_m == 32:
        if tile_k == 64:
            return (8,) if tile_n == 64 else (8, 10)
        return (6,) if tile_n <= 16 else (4,)
    return (6,) if tile_n == 64 else (6, 7)


def candidates(n: int, k: int, *, wide_rows: bool = False) -> list[tuple]:
    """(warp_m, warp_n, tile_m, tile_n, stages, tile_k) tiles."""
    out = []
    if not wide_rows:
        widths = (32, 64) if n > 8192 else (8, 16, 32, 64)
        for tile_n, warp_n, stages, tile_k in itertools.product(widths, (1, 2, 4), (6, 10), (64, 128)):
            if k % tile_k or tile_n % (8 * warp_n) or (16 + tile_n) * tile_k * 2 * stages + 1024 > SMEM_LIMIT:
                continue
            out.append((1, warp_n, 16, tile_n, stages, tile_k))
        return out

    # Focused high-signal decode/verify sweep across tile_m in {16, 32, 64}.
    widths_16 = (16, 32, 64) if n >= 5248 else (8, 16, 32, 64)
    for tile_n, warp_n, tile_k in itertools.product(widths_16, (1, 2, 4), (64, 128)):
        if k % tile_k or tile_n % (8 * warp_n) or (tile_n == 64 and warp_n == 1):
            continue
        for stages in _stages_for(k, tile_k, 16, tile_n):
            if (16 + tile_n) * tile_k * 2 * stages + 1024 <= SMEM_LIMIT:
                out.append((1, warp_n, 16, tile_n, stages, tile_k))

    widths_32 = (32, 64) if n >= 5248 else (8, 16, 32, 64)
    for (warp_m, warp_n), tile_n, tile_k in itertools.product(((2, 1), (2, 2)), widths_32, (64, 128)):
        if k % tile_k or tile_n % (8 * warp_n) or (warp_n == 1 and tile_n > 32):
            continue
        if tile_k == 128 and tile_n > 32:
            continue
        for stages in _stages_for(k, tile_k, 32, tile_n):
            if (32 + tile_n) * tile_k * 2 * stages + 1024 <= SMEM_LIMIT:
                out.append((warp_m, warp_n, 32, tile_n, stages, tile_k))

    widths_64 = (32, 64) if n >= 5248 else (16, 32, 64)
    for (warp_m, warp_n), tile_n in itertools.product(((2, 2), (4, 1)), widths_64):
        if tile_n % (8 * warp_n) or (warp_m == 4 and tile_n == 64):
            continue
        for stages in _stages_for(k, 64, 64, tile_n):
            if (64 + tile_n) * 64 * 2 * stages + 1024 <= SMEM_LIMIT:
                out.append((warp_m, warp_n, 64, tile_n, stages, 64))
    return out


def tile_name(t) -> str:
    return f"m{t[2]}/{t[3]}n/w{t[0]}x{t[1]}/s{t[4]}/k{t[5]}"


def time_us(launches, iters: int, flush: torch.Tensor, *, batch_launches: int = 1) -> list[tuple[float, float]]:
    for launch in launches:
        launch(0)
    torch.cuda.synchronize()
    times = [[] for _ in launches]
    n_arms = len(launches)
    for it in range(iters):
        order = range(n_arms) if (it % 2 == 0) else range(n_arms - 1, -1, -1)
        for arm in order:
            launch = launches[arm]
            flush.max()
            torch.cuda._sleep(3_000_000)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for j in range(batch_launches):
                launch(j)
            end.record()
            end.synchronize()
            times[arm].append((start.elapsed_time(end) * 1000.0) / batch_launches)
    return [(sorted(t)[len(t) // 2], min(t)) for t in times]


def program(launch, n: int, k: int, out_dtype: str, key: tuple):
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    torch_dt = torch.float32 if out_dtype == "fp32" else torch.bfloat16
    return compile_program(
        launch, name="bench_qwen4moe_decode_tiles",
        operands=(Operand("x", torch.bfloat16, f"[rows,{k}]"), Operand("w", torch.bfloat16, f"[{n},{k}]"),
                  Operand("out", torch_dt, f"[rows,{n}]", "out")),
        scalars=(Scalar("rows"),), key=(out_dtype,) + key)


def run(launch, out: torch.Tensor) -> torch.Tensor:
    out.fill_(float("nan"))
    launch(0)
    torch.cuda.synchronize()
    return out.clone()


def same_bits(want: torch.Tensor, got: torch.Tensor) -> bool:
    view_dt = torch.int32 if want.dtype == torch.float32 else torch.int16
    return not bool(torch.isnan(want).any()) and bool(torch.equal(want.view(view_dt), got.view(view_dt)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--launches", type=int, default=1,
                        help="back-to-back L2-cold launches per timed sample (default 1)")
    parser.add_argument("--rows", default="1,2,4,8,16,32,64")
    parser.add_argument("--head-split", action="store_true",
                        help="benchmark the 5 qwen4moe2 two-GPU head-split shapes")
    parser.add_argument("--wide-rows", action="store_true",
                        help="sweep tile_m in {16, 32, 64} candidates across all requested row counts")
    parser.add_argument("--out-dtype", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--shapes")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    rows_list = [int(v) for v in args.rows.split(",")]
    shape_map = HEAD_SPLIT_SHAPES if args.head_split else SHAPES
    if args.shapes is None:
        shapes = list(shape_map)
    else:
        shapes = [tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",")]
        if any(s not in ALL_SHAPES for s in shapes):
            parser.error(f"--shapes takes {list(ALL_SHAPES)}")

    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection, decode_tma_tiles

    def dtype_of(n, k):
        return ALL_SHAPES[(n, k)][2] if args.out_dtype == "auto" else args.out_dtype

    def build(n, k, out_dtype):
        cute_dt = cutlass.Float32 if out_dtype == "fp32" else cutlass.BFloat16
        cur = TmaBf16Projection(n, k, out_dtype=cute_dt, tiles_by_rows=())
        dflt = TmaBf16Projection(n, k, out_dtype=cute_dt)
        arms = [("current", None, cur, program(cur, n, k, out_dtype, ("cur",) + cur.key())),
                ("default", None, dflt, program(dflt, n, k, out_dtype, ("dflt",) + dflt.key()))]
        for t in candidates(n, k, wide_rows=args.wide_rows):
            proj = TmaBf16Projection(n, k, out_dtype=cute_dt, tiles_by_rows=(),
                                     warp_layout=(t[0], t[1]), tile_m=t[2], tile_n=t[3],
                                     num_stages=t[4], tile_k=t[5])
            arms.append(("cand", t, proj, program(proj, n, k, out_dtype, ("cand",) + proj.key())))
        return arms

    if args.compile_only:
        from b12x._lib.aot_target import describe_target

        describe_target(120)  # CPU-only: compile for the RTX target without a driver
        total = 0
        for n, k in shapes:
            dt = dtype_of(n, k)
            arms = build(n, k, dt)
            total += len(arms)
            print(f"[{n}, {k}] {dt} {ALL_SHAPES[(n, k)][0]}: {len(arms)} programs; "
                  f"decode_tma_tiles {decode_tma_tiles(n, k)}", flush=True)
        print(f"compiled {total} programs")
        return 0

    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(0)
    flush = torch.zeros(512 << 20, dtype=torch.uint8, device=dev)
    props = torch.cuda.get_device_properties(0)
    gpu_before = _gpu_snapshot()
    print(f"GPU before: {gpu_before}", flush=True)
    results, status = [], "passed"
    for n, k in shapes:
        dt = dtype_of(n, k)
        torch_dt = torch.float32 if dt == "fp32" else torch.bfloat16
        arms = build(n, k, dt)
        w_bytes = n * k * 2
        n_copies = 1 if args.launches <= 1 else max(1, (256 * 1024 * 1024 + w_bytes - 1) // w_bytes)
        weights = [(torch.randn((n, k), generator=gen, device=dev) / 16).bfloat16() for _ in range(n_copies)]
        x = torch.randn((max(rows_list), k), generator=gen, device=dev).bfloat16()
        label, per_step, _ = ALL_SHAPES[(n, k)]
        print(f"\n[{n}, {k}] {dt} {label} (x{per_step}/step, {n_copies} weight copies x {args.launches} launches); "
              f"decode_tma_tiles {decode_tma_tiles(n, k)}")
        for rows in rows_list:
            out = torch.empty((rows, n), dtype=torch_dt, device=dev)
            if args.wide_rows:
                live = [a for a in arms if a[0] != "cand" or a[1][2] <= max(16, rows)]
            else:
                live = [a for a in arms if a[0] != "cand" or rows <= 16]
            x_r = x[:rows].contiguous()
            launches = [
                (lambda j, prog=a[3]: prog.launch(x_r, weights[j % n_copies], out, scalars=(rows,)))
                for a in live
            ]
            outputs = [run(launch, out) for launch in launches]
            same = [same_bits(outputs[0], got) for got in outputs]
            timed = time_us(launches, args.iters, flush, batch_launches=args.launches)
            cells = []
            for (arm, tile, _, _), ok, (median, low) in zip(live, same, timed):
                cells.append({"shape": [n, k], "out_dtype": dt, "rows": rows, "arm": arm, "tile": tile,
                              "us": round(median, 3), "min_us": round(low, 3), "same_bits": ok})
                if not ok:
                    status = "mismatch"
            results += cells
            cur, dflt = cells[0], cells[1]
            cands = sorted([c for c in cells[2:] if c["same_bits"]], key=lambda c: c["us"])
            best = cands[0] if cands else None
            line = (f"  rows {rows:3d}: current {cur['us']:8.3f}  default {dflt['us']:8.3f}"
                    f"{' ' if dflt['same_bits'] else '!'}")
            if best:
                ratio = cur["us"] / best["us"] if best["us"] > 0 else 0.0
                line += f"  best {best['us']:8.3f} ({ratio:.2f}x) {tile_name(best['tile'])}"
                if len(cands) > 1:
                    second = cands[1]
                    line += f" | 2nd {second['us']:7.3f} {tile_name(second['tile'])}"
            line += f"  ({sum(not c['same_bits'] for c in cells)} mismatches)"
            print(line, flush=True)
        del weights
        torch.cuda.empty_cache()
    gpu_after = _gpu_snapshot()
    print(f"\nGPU after: {gpu_after}", flush=True)
    report = {"benchmark": "bench_cuteafd_qwen4moe_decode_tiles", "command": sys.argv, "device": props.name,
              "sms": props.multi_processor_count, "iters": args.iters, "launches": args.launches,
              "timing": f"L2-cold median, CUDA events ({args.launches} launches/sample)",
              "gpu_before": gpu_before, "gpu_after": gpu_after, "status": status, "results": results}
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    if status != "passed":
        print("MISMATCH: an arm marked '!' differs in bits from prefill_config's tile")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
