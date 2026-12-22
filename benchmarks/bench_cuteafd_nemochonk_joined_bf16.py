#!/usr/bin/env python3
"""NemoChonk decode (#1131): BF16 products that read the same input, as today's launches against one joined launch.

Groups, one RTX of two, with their launches per step: ``gdp`` (decay 20 + beta 60, 40 layers), ``moe`` (router 512 FP32 +
experts' input 1536, 36), ``index`` (key 128 + weights 8, 12) and ``index_q`` (query 1024, 12: one matrix). Arms:

  control  ``today`` again, timed as its own arm
  today    one ``compile_bf16_projection_aot`` launch per matrix, in the engine's order
  joined   one launch, same bits (``index_q``: today's kernel with the joined kernel's pipeline)
  whole16  moe only: ``joined``, reading 16 rows of the input at 1 to 16 rows
  split    gdp and index: one launch, K split over threads. Other rounding

``--bits`` compares every layer's outputs byte for byte, with NaN behind the live rows; a wrong weight must be caught. It
also reports the FP32 error of ``today`` and ``split`` against FP64. ``--time``: every weight set of a group once per
batch, more than 3 times the L2 cache, so weights come from memory; arms interleaved, CUDA events, captured graphs.

  python benchmarks/bench_cuteafd_nemochonk_joined_bf16.py --snapshot DIR --out F [--compile-only | --bits | --time]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import torch

K, CAP, GUARD = 5632, 832, 64
A = "layers.{}.attention."
GROUPS = {  # layers, ((tensor, rows of card 0, output), ...)
    "gdp": (40, ((A + "w_decay", 20, "bf16"), (A + "w_beta", 60, "bf16"))),
    "moe": (36, (("layers.{}.gate", 512, "f32"), ("layers.{}.routed_expert_down_proj", 1536, "bf16"))),
    "index": (12, ((A + "indexer.wk", 128, "bf16"), (A + "indexer.weights_proj", 8, "bf16"))),
    "index_q": (12, ((A + "indexer.wq_b", 1024, "bf16"),)),
}
DTYPE = {"bf16": torch.bfloat16, "f32": torch.float32}
Q_TILES = ((16, 1, 2, 16, 16, 12, 128), (64, 2, 2, 32, 16, 8, 128))
STEP_US = {4: 21340.0, 64: 41780.0}  # traced step on two RTX (#1124)
CALC_US = {4: {"gdp": 446, "moe": 236, "index": 137, "index_q": 40}, 64: {"gdp": 670, "moe": 640, "index": 161, "index_q": 40}}


def programs():
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd.native_projection import compile_bf16_joined_projection_aot, compile_bf16_projection_aot
    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection

    def plain(launch, name, n, key):
        return compile_program(launch, name=name, scalars=(Scalar("rows"),), key=key, operands=(
            Operand("x", torch.bfloat16, f"[rows,{K}]"), Operand("w", torch.bfloat16, f"[{n},{K}]"),
            Operand("out", torch.bfloat16, f"[rows,{n}]", "out")))

    start, result = time.time(), {}
    for name, (_, parts) in GROUPS.items():
        widths, outputs = tuple(n for _, n, _ in parts), tuple(o for *_, o in parts)
        for n, o in zip(widths, outputs):
            result["today", n, o] = compile_bf16_projection_aot(input_features=K, output_features=n, output=o)
        if len(parts) == 2:
            result["joined", name] = compile_bf16_joined_projection_aot(input_features=K, output_features=widths, outputs=outputs)
        if name == "moe":
            result["whole16", name] = compile_bf16_joined_projection_aot(input_features=K, output_features=widths,
                                                                         outputs=outputs, whole_tile=True)
        elif len(parts) == 2:
            result["split", name] = compile_bf16_joined_projection_aot(input_features=K, output_features=widths,
                                                                       outputs=outputs, reduction="split_k")
    q = TmaBf16Projection(1024, K, tiles_by_rows=Q_TILES, cross_stage_pipe=True)
    result["joined", "index_q"] = plain(q, "bench1131_q", 1024, q.key())
    print(f"{len(result)} programs ready in {time.time() - start:.0f} s", flush=True)
    return result


def load(snapshot, name):
    """``[[weight, ...]]`` of card 0 in every layer that has the group."""
    count, parts = GROUPS[name]
    if snapshot is None:
        gen = torch.Generator().manual_seed(1131)
        return [[(torch.randn((n, K), generator=gen) / 64).bfloat16() for _, n, _ in parts] for _ in range(count)]
    from safetensors import safe_open
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    files, layers = {}, []
    for layer in range(200):
        keys = [stem.format(layer) + ".weight" for stem, *_ in parts]
        if any(key not in index for key in keys):
            continue
        sets = []
        for key, (_, n, _) in zip(keys, parts):
            file = files.setdefault(index[key], safe_open(snapshot / index[key], "pt"))
            sets.append(file.get_tensor(key)[:n].clone())
            assert sets[-1].dtype == torch.bfloat16 and sets[-1].shape == (n, K), key
        layers.append(sets)
    assert len(layers) == count, (name, len(layers))
    return layers


class Group:
    def __init__(self, name, progs, layers, copies):
        self.name, self.parts, self.p = name, GROUPS[name][1], progs
        self.widths = [n for _, n, _ in self.parts]
        self.sets = [[w.cuda() for w in sets] for _ in range(copies) for sets in layers]
        gen = torch.Generator(device="cuda").manual_seed(1131)
        x = torch.randn((CAP, K), generator=gen, device="cuda") * torch.exp(torch.randn((CAP, 1), generator=gen, device="cuda"))
        x[:, :64] *= 30.0
        self.x = x.bfloat16()
        self.outs = [torch.zeros(CAP * n + GUARD, dtype=DTYPE[o], device="cuda") for _, n, o in self.parts]

    def today(self, i, rows):
        for w, out, (_, n, o) in zip(self.sets[i], self.outs, self.parts):
            self.p["today", n, o].launch(self.x, w, out, scalars=(rows,))

    def one(self, arm):
        return lambda i, rows: self.p[arm, self.name].launch(self.x, *self.sets[i], *self.outs, scalars=(rows,))

    def arms(self):
        return {"control": self.today, "today": self.today} | {
            arm: self.one(arm) for arm in ("joined", "whole16", "split") if (arm, self.name) in self.p}


def raw(t):
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def bits(g: Group, rows_list, emit):
    failed = caught = 0
    arms = g.arms()

    def run(arm, i, rows):
        for out in g.outs:
            out.fill_(float("nan"))
        arm(i, rows)
        torch.cuda.synchronize()
        return [out.clone() for out in g.outs]

    def clean(outs, rows):  # finite where live, untouched behind
        return all(bool(torch.isfinite(a[:rows * n]).all() and torch.isnan(a[rows * n:]).all()) for a, n in zip(outs, g.widths))

    errors, first = {"today": 0.0, "split": 0.0}, None
    for i in range(len(g.sets)):
        for rows in rows_list:
            want = run(arms["today"], i, rows)
            good = clean(want, rows)
            for arm in ("joined", "whole16"):
                if arm in arms:
                    if arm == "whole16":  # what stands behind the live rows may not matter
                        keep = g.x[rows:16].clone()
                        g.x[rows:16] = float("nan")
                    got = run(arms[arm], i, rows)
                    if arm == "whole16":
                        g.x[rows:16] = keep
                    good &= clean(got, rows) and all(torch.equal(raw(a), raw(b)) for a, b in zip(want, got))
            if "split" in arms:
                got = run(arms["split"], i, rows)
                good &= clean(got, rows)
                if rows == rows_list[0]:
                    first = [a[:n].clone() for a, n in zip(got, g.widths)]
                if rows <= 128:  # row 0 may not depend on the batch
                    good &= all(torch.equal(raw(f), raw(a[:n])) for f, a, n in zip(first, got, g.widths))
                else:  # today's kernels
                    good &= all(torch.equal(raw(a), raw(b)) for a, b in zip(want, got))
                if rows == 64:
                    exact = g.x[:64].double() @ torch.cat(g.sets[i]).double().T
                    for arm, outs in (("today", want), ("split", got)):
                        value = torch.cat([a[:64 * n].view(64, n) for a, n in zip(outs, g.widths)], 1).double()
                        errors[arm] = max(errors[arm], float((value - exact).pow(2).mean().sqrt() / exact.abs().mean()))
            failed += not good
            if not good:
                print(f"FAILED {g.name} set {i} rows {rows}", flush=True)
            if i == 0:
                caught += not torch.equal(raw(want[-1]), raw(run(arms["joined"], 1, rows)[-1]))
    failed += caught != len(rows_list)
    emit(kind="bits", group=g.name, layers=len(g.sets), rows=list(rows_list), failed=failed, wrong_weight_caught=caught,
         **({"rms_error_bf16_out": errors} if "split" in arms else {}))
    return failed


def measure(g: Group, rows: int, iters: int, replays: int, emit):
    cursor, runs = 0, {}
    for name, arm in g.arms().items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(len(g.sets)):
                arm(i, rows)
        runs[name] = graph.replay
    samples, order = {name: [] for name in runs}, list(runs)
    for it in range(-3, iters):
        k = (it + 3) % len(order)
        turn = order[k:] + order[:k]
        for name in turn[::-1] if it % 2 else turn:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(replays):
                runs[name]()
            b.record()
            b.synchronize()
            if it >= 0:
                samples[name].append(a.elapsed_time(b) * 1e3 / (len(g.sets) * replays))
    for name, v in samples.items():
        q = sorted(v)
        emit(kind="time", group=g.name, rows=rows, arm=name, us=round(st.median(v), 3), p25=round(q[len(q) // 4], 3),
             p75=round(q[3 * len(q) // 4], 3), sets=len(g.sets), n=len(v),
             saved_paired_us=round(st.median(x - y for x, y in zip(samples["today"], v)), 3))
    return {name: st.median(v) for name, v in samples.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--load-only", action="store_true", help="CPU: read and check the checkpoint's tensors")
    ap.add_argument("--bits", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--rows", default="1,4,8,16,32,64")
    ap.add_argument("--bit-rows", default="1,2,3,4,7,8,15,16,17,31,32,33,48,63,64,65,128,832")
    ap.add_argument("--iters", type=int, default=31)
    ap.add_argument("--replays", type=int, default=2)
    ap.add_argument("--target-mb", type=int, default=420, help="distinct weights of a group per batch")
    args = ap.parse_args()
    names = args.groups.split(",")
    if args.load_only:
        for name in names:
            layers = load(args.snapshot, name)
            print(name, len(layers), "layers,", [tuple(w.shape) for w in layers[0]])
        return 0
    if args.compile_only:
        if not torch.cuda.is_available():
            from b12x._lib.aot_target import describe_target
            describe_target("sm120")
        programs()
        return 0
    file = open(args.out, "a") if args.out else sys.stdout

    def emit(**record):
        file.write(json.dumps(record) + "\n")
        file.flush()
        if file is not sys.stdout:
            print(json.dumps(record), flush=True)

    torch.cuda.set_per_process_memory_fraction(0.3)
    progs, failed, table = programs(), 0, {}
    p = torch.cuda.get_device_properties(0)
    emit(kind="device", name=p.name, sms=p.multi_processor_count, weights=str(args.snapshot or "random"))
    for name in names:
        layers = load(args.snapshot, name)
        size = sum(n for _, n, _ in GROUPS[name][1]) * K * 2 * len(layers)
        g = Group(name, progs, layers, -(-args.target_mb * 1_000_000 // size) if args.time else 1)
        if args.bits:
            failed += bits(g, [int(r) for r in args.bit_rows.split(",")], emit)
        if args.time:
            for rows in map(int, args.rows.split(",")):
                table[name, rows] = measure(g, rows, args.iters, args.replays, emit)
        del g
        torch.cuda.empty_cache()
    for rows, step in STEP_US.items() if set(names) == set(GROUPS) and args.time else ():
        # index_q keeps today's kernel
        for plan in ({"gdp": "joined", "moe": "joined", "index": "joined"}, {"gdp": "split", "moe": "joined", "index": "split"},
                     {"gdp": "split", "moe": "whole16", "index": "split"}):
            saved = {n: GROUPS[n][0] * (table[n, rows]["today"] - table[n, rows][arm]) for n, arm in plan.items()}
            total, calc = sum(saved.values()), sum(CALC_US[rows].values())
            emit(kind="step", rows=rows, arms=plan, saved_us={n: round(v, 1) for n, v in saved.items()}, total_us=round(total, 1),
                 share=round(total / step, 4), calculated_us=calc, of_calculated=round(total / calc, 3))
    emit(kind="done", failed=failed)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
