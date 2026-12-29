#!/usr/bin/env python3
"""Time of the Qwen4 GDN recurrence per decode step: spread over the sequences in groups of rows against the kernel of
another revision (CuteAFD #1632).

One step is one speculative recurrence launch for each of 30 layers. Arms: ``base`` / ``control`` (``--baseline``
twice), ``new`` (this tree's kernel) and ``gN`` (the same in groups of N rows at every row count). Suffixes: ``/live``
the live-row form at the next decode bucket, ``/up`` the same one bucket wider, ``/graph`` replayed from a CUDA graph,
``/nopdl`` without early dependent launch. Back to back, these launches overlap at their ends through early dependent
launch; in a GDN layer the kernels around them do not take part in it, so ``/nopdl`` is what a layer sees.
The state pool has 32 slots per layer; a step of n sequences is timed over 32 / n disjoint slot sets back to back, so
2 GB lie between two reads of a state (the L2 holds 128 MB). Steps are queued behind a spin
kernel, arms interleaved in rotating order.

  git show REV:b12x/integration/cuteafd/_qwen4_gdn_kernels.py > /tmp/base.py
  bench_cuteafd_qwen4_gdn_groups.py --baseline /tmp/base.py --out F"""
import argparse
import json
import statistics
import sys

import torch

from b12x.integration.cuteafd._qwen4_gdn_kernels import gdn_replay_layout
from tests.integration.test_cuteafd_qwen4_gdn_groups import KEY_HEADS, recurrence_program

LAYERS, SLOTS, RECORD_ROWS = 30, 32, 256
BUCKETS = (1, 4, 8, 16, 32, 48, 64, 96, 128, 256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--arms",
                    default="base/nopdl,control/nopdl,new/nopdl,base/live/graph/nopdl,"
                            "control/live/graph/nopdl,new/live/graph/nopdl")
    ap.add_argument("--configs", default="1x1,1x4,1x8,4x4,4x8,8x4,8x8,16x1,16x4,16x8,32x1,32x4,32x8,5x4,9x4")
    a = ap.parse_args()
    h, arms = a.heads, a.arms.split(",")
    sink = open(a.out, "a")

    def emit(**k):
        print(json.dumps(k), flush=True)
        sink.write(json.dumps(k) + "\n")
        sink.flush()

    programs = {}
    for arm in arms:
        name, *flags = arm.split("/")
        programs[arm] = recurrence_program(h, live="live" in flags, use_pdl="nopdl" not in flags,
                                           baseline=a.baseline if name in ("base", "control") else None,
                                           group_rows=int(name[1:]) if name[0] == "g" else None,
                                           record_rows=RECORD_ROWS)
    device = torch.cuda.get_device_properties(0)
    emit(kind="device", name=device.name, sms=device.multi_processor_count, heads=h, arms=arms, iters=a.iters)
    gen = torch.Generator(device="cuda").manual_seed(1632)
    rand = lambda *shape: torch.randn(shape, generator=gen, device="cuda")  # noqa: E731
    width = (2 * KEY_HEADS + h) * 128
    qkv = [rand(RECORD_ROWS, width).bfloat16() for _ in range(4)]
    ba = [rand(RECORD_ROWS, 2 * h).bfloat16() for _ in range(4)]
    a_log, dt = torch.log(1 + 15 * torch.rand(h, generator=gen, device="cuda")), -5 + rand(h)
    state = rand(LAYERS, SLOTS, h, 128, 128) * 0.05
    out = torch.empty((RECORD_ROWS, h * 128), dtype=torch.bfloat16, device="cuda")
    record = torch.empty((LAYERS, gdn_replay_layout(KEY_HEADS, h, width, RECORD_ROWS)["bytes"] // 4), device="cuda")

    for n, each in (tuple(int(v) for v in c.split("x")) for c in a.configs.split(",")):
        rows, sets = n * each, SLOTS // n
        bucket = next(b for b in BUCKETS if b >= rows)
        wide = next((b for b in BUCKETS if b > bucket), bucket)
        header = torch.tensor([rows, bucket, 1, 0], dtype=torch.int32, device="cuda")
        pad = lambda values: torch.tensor(values, dtype=torch.int32, device="cuda")  # noqa: E731
        first = pad([i // each * each for i in range(rows)] + list(range(rows, wide)))
        slots = [pad([s * n + i // each for i in range(rows)] + [-1] * (wide - rows)) for s in range(sets)]

        def step(arm):
            live = "/live" in arm
            launch_rows = wide if "/up" in arm else bucket if live else rows
            for s in range(sets):
                for layer in range(LAYERS):
                    i = (3 * layer + s) % len(qkv)
                    programs[arm].launch(qkv[i], ba[i][:, h:], ba[i], a_log, dt, state[layer], slots[s], first, out,
                                         record[layer], *([header] if live else []),
                                         scalars=(1, launch_rows))

        graphs = {}
        for arm in arms:
            if "/graph" in arm:
                step(arm)
                graphs[arm] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[arm]):
                    step(arm)
        samples = {arm: [] for arm in arms}
        covered = 0
        for t in range(-6, a.iters):
            k = t % len(arms)
            for arm in (arms[k:] + arms[:k])[::1 if t % 2 else -1]:
                torch.cuda.synchronize()
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                torch.cuda._sleep(20_000_000 if arm in graphs else 60_000_000 + 6_000_000 * sets)
                begin.record()
                graphs[arm].replay() if arm in graphs else step(arm)
                end.record()
                queued = not begin.query()  # the whole step was queued before the GPU reached it
                end.synchronize()
                if t >= 0:
                    covered += queued
                    samples[arm].append(begin.elapsed_time(end) * 1e3 / sets)
        for arm in arms:
            x = sorted(samples[arm])
            emit(kind="time", seqs=n, rows=each, bucket=bucket, arm=arm,
                 us=round(statistics.median(x), 1), p25=round(x[len(x) // 4], 1), p75=round(x[3 * len(x) // 4], 1),
                 low=round(x[0], 1), high=round(x[-1], 1), n=len(x))
        emit(kind="queue", seqs=n, rows=each, covered=covered, of=a.iters * len(arms))
        del graphs


if __name__ == "__main__":
    sys.exit(main())
