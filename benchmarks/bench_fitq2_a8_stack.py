#!/usr/bin/env python3
"""Qwen4 MoE INT8 decode (#1119): the core matrices of a layer that read the same input, as separate launches (#1111:
one input step, then GEMM and output transform per matrix) against one launch of the matrices stacked along the outputs.

Groups, with the launches a decode step makes: ``gate_up`` (gate + up, 40 layers), ``qkvi`` (q + k + v + index, 10) and
``qkv_z`` (qkv + z, 30). Arms:

  control    ``separate`` again, timed as its own arm
  separate   input step, then GEMM + output transform per matrix (the engine's launch order and shared scratch)
  stacked    input step, one GEMM, one output transform of the summed width
  pointers   ``stacked`` with every matrix's own payload and signs, one pointer each (the engine's form): no weight moves
  ptr:NAME   ``pointers`` on other routes (``ROUTES``)
  joined     ``stacked`` on the routes of ``pointers``: what the pointers cost
  stacked16  ``stacked`` on the N16 route from 32 rows up (the wide groups: their default is the shared-memory route)
  sep+pack   ``separate`` plus the row pack that joins its outputs today and that a stacked output makes unnecessary

Weights are the checkpoint's (``--snapshot``) or random. A stacked payload is the matrices' tiles one after another, then
their row scales. ``--bits`` compares F32 accumulators and BF16 outputs of every layer, byte for byte, with garbage in
the scratch and guards behind every buffer; one swapped matrix must be caught. Timing: every weight set of a group once
per batch (more than 3 times the L2 cache, so weights come from memory), arms interleaved in rotating order, CUDA events,
as a captured graph and as plain launches queued behind a busy GPU. 128 rows are two 64-row passes over the same weights:
the INT8 decode programs stop at 64 rows.

  python benchmarks/bench_fitq2_a8_stack.py --snapshot DIR --out F [--compile-only [--shard i/n] | --bits | --time]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch

K, CAP, CODE = 2048, 64, "fitq_q4k6"
LAYERS = "model.language_model.layers.{}.{}.weight"
GROUPS = {
    "gate_up": (40, (("mlp.shared_expert.gate_proj", 512), ("mlp.shared_expert.up_proj", 512))),
    "qkvi": (10, (("self_attn.q_proj", 8192), ("self_attn.k_proj", 512), ("self_attn.v_proj", 512),
                  ("self_attn.indexer.index_qk_proj", 640))),
    "qkv_z": (30, (("linear_attn.in_proj_qkv", 8192), ("linear_attn.in_proj_z", 4096))),
}
OWNER = 8192  # the widest output of K2048 in the engine's package: its GEMM owns the counters
TILE_WORDS = 48
# Other routes for the pointer form: (rows bucket, 8-token blocks, sub-warps, splits per warp, mode). ``b8``: 8 sub-warps
# also above 16 rows, for gate|up's 64 output tiles.
ROUTES = {"gate_up": {"b8": tuple((r, r // 8, 8, 1, "q") for r in (8, 16, 32, 48, 64))}, "qkvi": {}, "qkv_z": {}}
GUARD = 4096
STEP_US = {4: 6930.0, 64: 17050.0}  # untraced step before #1111 (#1109)
CALC_US = {4: {"gate_up": 212, "qkvi": 153, "qkv_z": 101}, 64: {"gate_up": 297, "qkvi": 233, "qkv_z": 260}}


def programs(shard=(0, 1)):
    """Every program, or a compile shard of them (one process each; they meet in b12x's disk cache)."""
    global cute, cutlass  # CuTe resolves the annotations of Join in this module
    from b12x.integration.cuteafd import trellis_linear as tl
    from b12x.integration.cuteafd._common import QWEN4_MOE, Operand, Scalar, compile_program
    from b12x.integration.cuteafd.qwen4moe_split import _RowPack, compile_qwen4moe_attn_pack_aot
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_aot
    import cutlass
    import cutlass.cute as cute

    class Join:
        """The gate|up pack inside ``qwen4moe_shared_act``."""
        def __init__(self):
            self.pack = _RowPack((512, 512))

        @cute.jit
        def __call__(self, a: cute.Pointer, b: cute.Pointer, out: cute.Pointer, rows: cutlass.Int32, stream):
            self.pack(a, b, a, a, out, rows, stream)

    def gemm(n, owner):
        return tl.compile_trellis_linear_a8_decode_prequant_aot(
            input_features=K, output_features=n, bits=6, codebook=CODE, max_rows=CAP, counter_owner=owner)

    work = {}
    sums = {name: sum(n for _, n in parts) for name, (_, parts) in GROUPS.items()}
    for n in {OWNER, *sums.values()}:
        work["in", n] = lambda n=n: tl.compile_trellis_input_a8_decode_aot(input_features=K, output_features=n,
                                                                          codebook=CODE, max_rows=CAP)
    singles = {n for _, parts in GROUPS.values() for _, n in parts}
    for n in singles | set(sums.values()):
        work["out", n] = lambda n=n: compile_trellis_output_aot(features=n, output_dtype="bf16", max_rows=4096)
        work["gemm", n] = lambda n=n: gemm(n, n == OWNER or n in sums.values() and n != sums["gate_up"])
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_stack_routes
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_stacked_aot

    def joined(n, owner):
        """The single-payload program of width ``n`` on the stack's own routes: what the pointers cost."""
        g = tl._a8_decode_geometry("joined", K, n, bits=6, codebook=CODE, sharded_side=1, max_rows=CAP, input_dtype="bf16")
        launch = tl._FitqA8DecodePrequantPointers(g, owner)
        launch.core = Fitq2A8Decode(K, n, CODE, max_rows=CAP, counters=owner, routes=a8d_stack_routes(K, n, kind="fq6"))
        return compile_program(
            launch, name="bench1119_joined", scalars=(Scalar("rows"), Scalar("cta_limit")), key=(n, owner, launch.core.routes),
            operands=(Operand("payload", torch.uint8, "[bytes]"), Operand("scratch", torch.uint8, "[bytes]", "scratch"),
                      Operand("output", torch.float32, f"[rows,{n}]", "out")))

    for name, others in ROUTES.items():
        widths = tuple(n for _, n in GROUPS[name][1])
        for route, routes in {"": None, **others}.items():
            work["ptr" + route, sums[name]] = lambda widths=widths, owner=name != "gate_up", routes=routes: (
                tl.compile_trellis_linear_a8_decode_stacked_aot(
                    input_features=K, output_widths=widths, codebook=CODE, max_rows=CAP, counter_owner=owner, routes=routes))
        work["ptrout", sums[name]] = lambda widths=widths: compile_trellis_output_stacked_aot(widths=widths)
        work["joined", sums[name]] = lambda n=sums[name], owner=name != "gate_up": joined(n, owner)
    for name in ("qkvi", "qkv_z"):
        work["gemm16", sums[name]] = lambda n=sums[name]: gemm(n, False)
    work["pack", "qkvi"] = lambda: compile_qwen4moe_attn_pack_aot()
    work["pack", "gate_up"] = lambda: compile_program(
        Join(), name="bench1119_join", scalars=(Scalar("rows"),), key=(512, 512),
        operands=(Operand("a", torch.bfloat16, "[rows,512]"), Operand("b", torch.bfloat16, "[rows,512]"),
                  Operand("out", torch.bfloat16, "[rows,1024]", "out")))
    assert QWEN4_MOE.attn_in_width == sums["qkvi"]
    start = time.time()
    result = {key: work[key]() for key in sorted(work, key=lambda key: (-key[1] if type(key[1]) is int else 0, key[0]))[shard[0]::shard[1]]}
    print(f"{len(result)} programs ready in {time.time() - start:.0f} s", flush=True)
    return result


class Matrix:
    """Engine bytes of one matrix ``[n, K]``: tiles (``n128``, ``k16``, ``n16``), FP32 row scales, output signs."""

    def __init__(self, n, words, srow, svh):
        from b12x.gemm.trellis_linear._fitq2 import fitq2_stage_dense_words
        self.n = n
        self.disk = words  # [K/16, n/16, words]
        blocks = words.reshape(K // 16, n // 128, 8, TILE_WORDS).transpose(1, 0, 2, 3)
        self.tiles = np.ascontiguousarray(fitq2_stage_dense_words(blocks, CODE)).view(np.uint8).reshape(-1)
        self.srow = np.ascontiguousarray(srow.astype("<f4")).view(np.uint8).reshape(-1)
        self.svh = svh


def signs(bits, count):
    return np.where(np.unpackbits(bits.astype("<u4").view(np.uint8), bitorder="little")[:count] == 1, -1.0, 1.0)


def load(snapshot, name):
    """``[(input signs, [Matrix])]`` of a group in every layer that has it."""
    count, parts = GROUPS[name]
    if snapshot is None:
        rng = np.random.default_rng(1119)
        return [(rng.choice([-1.0, 1.0], K), [Matrix(n, rng.integers(0, 1 << 32, (K // 16, n // 16, TILE_WORDS), dtype=np.uint32),
                                                     rng.uniform(0.25, 4.0, n), rng.choice([-1.0, 1.0], n)) for _, n in parts])
                for _ in range(count)]
    from safetensors import safe_open
    modules = json.loads((snapshot / "fitq_manifest.json").read_text())["tensors"]
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}

    def tensor(key):
        file = index[key]
        if file not in files:
            files[file] = safe_open(snapshot / file, "np")
        return files[file].get_tensor(key)

    layers = []
    for layer in range(40):
        records = [modules.get(LAYERS.format(layer, stem)) for stem, _ in parts]
        if records[0] is None:
            continue
        assert all(r["code"] == "fq6" and r["tile_order"] == "input_major" and r["shape"] == [n, K]
                   and r["unit"] == records[0]["unit"] for r, (_, n) in zip(records, parts)), layer
        assert len({r["sign_in"] for r in records}) == 1, f"layer {layer}: input signs differ"
        matrices = [Matrix(n, tensor(r["parts"]["streams"]).astype("<u4").reshape(K // 16, n // 16, TILE_WORDS),
                           tensor(r["parts"]["s_row"]).reshape(n), signs(tensor(r["parts"]["out_signs"]), n))
                    for r, (_, n) in zip(records, parts)]
        layers.append((signs(tensor(modules[records[0]["sign_in"]]["parts"]["bits"]), K), matrices))
    assert len(layers) == count
    return layers


class Weights:
    """One group of one layer on the GPU: separate payloads, and the stacked one."""

    def __init__(self, suh, matrices, check=False):
        half = lambda v: torch.tensor(np.ascontiguousarray(v), dtype=torch.float16, device="cuda")
        byte = lambda *parts: torch.from_numpy(np.concatenate(parts)).cuda()
        self.suh = half(suh)
        self.payload = [byte(m.tiles, m.srow) for m in matrices]
        self.svh = [half(m.svh) for m in matrices]
        self.stacked = byte(*(m.tiles for m in matrices), *(m.srow for m in matrices))
        self.stacked_svh = half(np.concatenate([m.svh for m in matrices]))
        if check:  # the same bytes as staging one wide matrix
            wide = Matrix(sum(m.n for m in matrices), np.concatenate([m.disk for m in matrices], axis=1),
                          np.concatenate([m.srow.view("<f4") for m in matrices]), None)
            assert torch.equal(self.stacked, byte(wide.tiles, wide.srow))


class Group:
    def __init__(self, name, progs, layers, copies):
        from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
        self.name, self.widths = name, [n for _, n in GROUPS[name][1]]
        self.total = sum(self.widths)
        self.p = progs
        self.limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
        self.sets = [Weights(suh, matrices, check=c == 0) for c in range(copies) for suh, matrices in layers]
        buffer = lambda count, dtype: torch.zeros(count, dtype=dtype, device="cuda")
        self.scratch_sep = buffer(a8d_scratch_bytes(CAP, K, OWNER) + GUARD, torch.uint8)
        # gate|up uses no counters: in every arm it runs on the shared input step of the widest matrix, as in the engine.
        self.step = OWNER if name == "gate_up" else self.total
        self.scratch_stack = self.scratch_sep if name == "gate_up" else \
            buffer(a8d_scratch_bytes(CAP, K, self.total) + GUARD, torch.uint8)
        self.acc = buffer(CAP * self.total + GUARD, torch.float32)
        self.accs = [self.acc] * len(self.widths)
        self.outs = [buffer(CAP * n + GUARD, torch.bfloat16) for n in self.widths]
        self.out = buffer(CAP * self.total + GUARD, torch.bfloat16)
        gen = torch.Generator(device="cuda").manual_seed(1119)
        x = torch.randn((CAP, K), generator=gen, device="cuda") * torch.exp(torch.randn((CAP, 1), generator=gen, device="cuda"))
        x[:, :128] *= 40.0
        x[3, 128:256] = 0.0
        self.x = x.to(torch.bfloat16)

    def separate(self, w, rows):
        s = (rows, self.limit)
        self.p["in", OWNER].launch(self.x, w.suh, self.scratch_sep, scalars=s)
        for n, payload, svh, acc, out in zip(self.widths, w.payload, w.svh, self.accs, self.outs):
            self.p["gemm", n].launch(payload, self.scratch_sep, acc, scalars=s)
            self.p["out", n].launch(acc, svh, out, scalars=s)

    def packed(self, w, rows):
        self.separate(w, rows)
        self.p["pack", self.name].launch(*self.outs, self.out, scalars=(rows,))

    def stacked(self, w, rows, gemm="gemm"):
        s = (rows, self.limit)
        self.p["in", self.step].launch(self.x, w.suh, self.scratch_stack, scalars=s)
        self.p[gemm, self.total].launch(w.stacked, self.scratch_stack, self.acc, scalars=s)
        self.p["out", self.total].launch(self.acc, w.stacked_svh, self.out, scalars=s)

    def pointers(self, w, rows, route=""):
        s = (rows, self.limit)
        self.p["in", self.step].launch(self.x, w.suh, self.scratch_stack, scalars=s)
        self.p["ptr" + route, self.total].launch(*w.payload, self.scratch_stack, self.acc, scalars=s)
        self.p["ptrout", self.total].launch(self.acc, *w.svh, self.out, scalars=s)

    def arms(self, rows):
        arms = {"control": self.separate, "separate": self.separate, "stacked": self.stacked}
        if self.name in ROUTES:
            arms["pointers"] = self.pointers
            arms["joined"] = lambda w, m: self.stacked(w, m, "joined")
            if ROUTES[self.name]:
                arms |= {f"ptr:{r}": lambda w, m, r=r: self.pointers(w, m, r) for r in ROUTES[self.name]}
        if ("gemm16", self.total) in self.p and rows > 16:
            arms["stacked16"] = lambda w, m: self.stacked(w, m, "gemm16")
        if ("pack", self.name) in self.p:
            arms["sep+pack"] = self.packed
        return arms


def same(a, b):
    view = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def bits(g: Group, layers: int, rows_list, emit):
    """Every layer: stacked columns against the separate launches. Returns the number of failed cases."""
    failed = 0
    g.accs = [torch.zeros(CAP * n + GUARD, device="cuda") for n in g.widths]
    gen = torch.Generator(device="cuda").manual_seed(7)
    scratches, floats = (g.scratch_sep, g.scratch_stack), (*g.accs, *g.outs, g.acc, g.out)
    caught = 0
    for index, w in enumerate(g.sets[:layers]):
        for rows in rows_list:
            def fill():
                for s in scratches:
                    s.random_(0, 256, generator=gen)
                    s[-GUARD:] = 0xA5
                for f in floats:
                    f.fill_(float("nan"))
            fill()
            g.packed(w, rows) if ("pack", g.name) in g.p else g.separate(w, rows)
            packed = g.out[:rows * g.total].clone()
            forms = {"gemm": g.stacked}
            if ("gemm16", g.total) in g.p:
                forms["gemm16"] = lambda w, m: g.stacked(w, m, "gemm16")
            forms |= {arm: run for arm, run in g.arms(rows).items() if arm.startswith(("ptr:", "pointers", "joined"))}
            for gemm, run in forms.items():
                g.acc.fill_(float("nan"))
                g.out.fill_(float("nan"))
                run(w, rows)
                torch.cuda.synchronize()
                acc, out = g.acc[:rows * g.total].view(rows, -1), g.out[:rows * g.total].view(rows, -1)
                at, good = 0, True
                for n, a, o in zip(g.widths, g.accs, g.outs):
                    good &= same(acc[:, at:at + n], a[:rows * n].view(rows, n)) and same(out[:, at:at + n], o[:rows * n].view(rows, n))
                    good &= bool(torch.isfinite(a[:rows * n]).all()) and bool(torch.isnan(a[rows * n:]).all()) and bool(torch.isnan(o[rows * n:]).all())
                    at += n
                good &= bool(torch.isnan(g.acc[rows * g.total:]).all()) and bool(torch.isnan(g.out[rows * g.total:]).all())
                good &= all(bool((s[-GUARD:] == 0xA5).all()) for s in scratches)
                if ("pack", g.name) in g.p:
                    good &= same(out.reshape(-1), packed)
                failed += not good
                if not good:
                    print(f"FAILED {g.name} set {index} rows {rows} {gemm}", flush=True)
            # The check must see a wrong weight: the first matrix of the next layer in place of this one's.
            if index == 0:
                other = g.sets[1]
                tiles = g.widths[0] * K // 256 * TILE_WORDS * 4
                bad = w.stacked.clone()
                bad[:tiles] = other.stacked[:tiles]
                g.p["in", g.step].launch(g.x, w.suh, g.scratch_stack, scalars=(rows, g.limit))
                g.p["gemm", g.total].launch(bad, g.scratch_stack, g.acc, scalars=(rows, g.limit))
                n = g.widths[0]
                caught += not same(g.acc[:rows * g.total].view(rows, -1)[:, :n], g.accs[0][:rows * n].view(rows, n))
    failed += caught != len(rows_list)
    emit(kind="bits", group=g.name, layers=layers, rows=list(rows_list), failed=failed, wrong_weight_caught=caught)
    g.accs = [g.acc] * len(g.widths)
    return failed


def timed(run, replays, busy=0):
    if busy:
        torch.cuda._sleep(busy)
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(replays):
        run()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1e3


def measure(g: Group, rows: int, mode: str, iters: int, replays: int, emit):
    arms = g.arms(rows)
    passes = (64, 64) if rows == 128 else (rows,)
    count = len(g.sets) if mode == "graph" else min(64, len(g.sets))  # plain launches: within the stream's queue
    cursor = 0

    def batch(arm):  # consecutive batches walk through the weight sets, so none finds its weights in the L2 cache
        nonlocal cursor
        sets = [g.sets[(cursor + i) % len(g.sets)] for i in range(count)]
        cursor += count
        for w in sets:
            for m in passes:
                arm(w, m)

    runs = {}
    for name, arm in arms.items():
        if mode == "graph":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                batch(arm)
            runs[name] = graph.replay
        else:
            runs[name] = lambda arm=arm: batch(arm)
            begin = time.perf_counter()
            batch(arm)
            host = time.perf_counter() - begin
            torch.cuda.synchronize()
            busy = int(max(host, 0.002) * 1.5 * 2.8e9)  # keep the GPU busy while the host queues the batch
            runs[name] = (runs[name], busy)
    samples = {name: [] for name in arms}
    order = list(arms)
    for it in range(-3, iters):
        k = (it + 3) % len(order)
        turn = order[k:] + order[:k]
        for name in turn[::-1] if it % 2 else turn:
            us = timed(runs[name], replays) if mode == "graph" else timed(runs[name][0], 1, runs[name][1])
            if it >= 0:
                samples[name].append(us / (count * (replays if mode == "graph" else 1)))
    base = st.median(samples["separate"])
    saved = {arm: st.median(a - b for a, b in zip(samples["separate"], v)) for arm, v in samples.items()}
    for name, v in samples.items():
        q = sorted(v)
        emit(kind="time", mode=mode, group=g.name, rows=rows, arm=name, us=round(st.median(v), 3), p25=round(q[len(q) // 4], 3),
             p75=round(q[3 * len(q) // 4], 3), vs_separate=round(st.median(v) / base, 4), sets=count, n=len(v),
             saved_paired_us=round(saved[name], 3))
    return {name: st.median(v) for name, v in samples.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--load-only", action="store_true", help="CPU: read and check the checkpoint's groups")
    ap.add_argument("--bits", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--rows", default="1,2,4,8,16,32,64,128")
    ap.add_argument("--bit-rows", default="1,2,3,4,8,9,16,17,32,33,48,49,64")
    ap.add_argument("--bit-layers", type=int, default=40)
    ap.add_argument("--iters", type=int, default=31)
    ap.add_argument("--replays", type=int, default=3)
    ap.add_argument("--target-mb", type=int, default=420, help="distinct weights of a group per batch")
    ap.add_argument("--shard", default="0/1", help="i/n: with --compile-only, every n-th program from the i-th")
    args = ap.parse_args()
    if args.load_only:
        for name in args.groups.split(","):
            layers = load(args.snapshot, name)
            print(name, len(layers), "layers,", [m.n for m in layers[0][1]], layers[0][1][0].tiles.size, "tile bytes")
        return 0
    if args.compile_only:
        if not torch.cuda.is_available():
            from b12x._lib.aot_target import describe_target
            describe_target("sm120")
        programs(tuple(map(int, args.shard.split("/"))))
        return 0
    file = open(args.out, "a") if args.out else sys.stdout

    def emit(**record):
        file.write(json.dumps(record) + "\n")
        file.flush()
        print(json.dumps(record), flush=True)

    torch.cuda.set_per_process_memory_fraction(0.3)
    progs = programs()
    p = torch.cuda.get_device_properties(0)
    emit(kind="device", name=p.name, sms=p.multi_processor_count, weights=str(args.snapshot or "random"))
    failed, table = 0, {}
    for name in args.groups.split(","):
        layers = load(args.snapshot, name)
        size = sum(n for _, n in GROUPS[name][1]) * K * 3 // 4
        copies = max(1, -(-args.target_mb * 1_000_000 // (size * len(layers)))) if args.time else 1
        g = Group(name, progs, layers, copies)
        if args.bits:
            failed += bits(g, min(args.bit_layers, len(layers)), [int(r) for r in args.bit_rows.split(",")], emit)
        if args.time:
            for rows in map(int, args.rows.split(",")):
                for mode in ("graph", "eager"):
                    table[mode, name, rows] = measure(g, rows, mode, args.iters, args.replays, emit)
        del g
        torch.cuda.empty_cache()
    for mode in ("graph", "eager"):
        for rows, step in STEP_US.items():
            names = args.groups.split(",")
            for arm in ("stacked", "joined", "pointers"):
                if not all(arm in table.get((mode, name, rows), ()) for name in names):
                    continue
                per = {name: GROUPS[name][0] * (table[mode, name, rows]["separate"] - table[mode, name, rows][arm])
                       for name in names}
                packs = sum(GROUPS[name][0] * (table[mode, name, rows]["sep+pack"] - table[mode, name, rows]["separate"])
                            for name in names if name != "qkv_z")
                calc = sum(CALC_US[rows][name] for name in names)
                emit(kind="step", mode=mode, rows=rows, arm=arm, saved_us={k: round(v, 1) for k, v in per.items()},
                     total_us=round(sum(per.values()), 1), share=round(sum(per.values()) / step, 4), calculated_us=calc,
                     of_calculated=round(sum(per.values()) / calc, 3), packs_us=round(packs, 1))
    emit(kind="done", failed=failed)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
