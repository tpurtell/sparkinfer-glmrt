#!/usr/bin/env python3
"""Step5 decode (#1144): the small BF16 products of a step, as today's launches against split or joined kernels.

Groups, two RTX, with their launches per target step on the critical path. Every program is the ``live_rows`` twin that the
captured decode graphs run, at a bucket of rows:

  csa     23 sparse layers: attention gate 64, index query 4096, index key 256, index z 256, index weight 16 (halved, FP32)
  gate32  69 sliding layers: the attention gate of one card's 32 heads. No partner in the compact views
  gate64  the whole gate: the drafter, and one RTX
  router  88 layers: 352 scores, FP32

Arms: ``control`` (``today`` again), ``today`` (the exported programs in the engine's order), ``pairs`` (csa: the two pairs
that #1131's shipped programs can form, without live rows and without the halving), and one prototype kernel with one tile for
every decode width: ``chain`` / ``chain4`` / ``chain5`` (the ordered K16 chain, today's bits; csa: 4 products with the query on
its own, or all 5) and ``split`` / ``split4`` (K split over threads, other rounding).

``--bits`` compares every layer byte for byte, with NaN behind the live rows. ``--time``: distinct weights of more than 3 times
the L2 cache per batch, arms interleaved, CUDA events, captured graphs.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync

from b12x._lib.intrinsics import pack_f32x2_to_bfloat2, st_global_u32
from b12x._lib.live_rows import exit_thread, load_live_rows
from b12x.gemm.bf16_gemv._joined import CHAIN_TILE, SKINNY_TILE, _JoinedKernel, _JoinedSkinnyKernel, _split_threads
from b12x.gemm.bf16_gemv._prefill import Bf16PrefillKernel, _assume_tma_source_aligned
from b12x.gemm.bf16_gemv._skinny import SkinnyBf16Gemv

K, CAP, GUARD = 4096, 160, 64
A = "model.layers.{}.self_attn."
GROUPS = {  # layers with the group, launches per step, ((tensor, rows of card 0, output), ...)
    "csa": (23, 23, ((A + "g_proj", 64, "bf16"), (A + "sparse_indexer_q", 4096, "bf16"), (A + "sparse_indexer_k", 256, "bf16"),
                     (A + "sparse_indexer_z", 256, "bf16"), (A + "sparse_indexer_w", 16, "half"))),
    "gate32": (69, 69, ((A + "g_proj", 32, "bf16"),)),
    "gate64": (69, 6, ((A + "g_proj", 64, "bf16"),)),
    "router": (88, 88, (("model.layers.{}.moe.gate", 352, "f32"),)),
}
TORCH = {"bf16": torch.bfloat16, "f32": torch.float32, "half": torch.float32}
CUTE = {"bf16": BFloat16, "f32": Float32, "half": Float32}
WIDE = {"router": ((4, 8), (8, 8))}  # further split tiles (columns, rows): two columns are too few at 64 rows
BUCKETS = (1, 4, 8, 16, 32, 48, 64, 96, 128)
STEP_US = {4: 37970.0, 64: 134540.0}  # one cycle on the card of 2026-12-16, 2 RTX + 6 Sparks, 1 and 16 requests


def halved(value):
    return value.to(BFloat16).to(Float32) * Float32(0.5)


class Chain(_JoinedKernel):
    """``_JoinedKernel`` for any number of weights, with live rows."""

    def __init__(self, widths, kinds, tile=CHAIN_TILE):
        warp_m, warp_n, tile_m, tile_n, stages = tile
        self.ahead, self.widths, self.kinds, self.tile = 3, tuple(widths), tuple(kinds), tuple(tile)
        Bf16PrefillKernel.__init__(self, sum(widths), K, compensated=False, tile_k=128, warp_layout=(warp_m, warp_n),
                                   tile_m=tile_m, tile_n=tile_n, num_stages=stages)
        self.ends = [0]
        for n in widths:
            self.ends.append(self.ends[-1] + (n + tile_n - 1) // tile_n)

    @cute.jit
    def _launch(self, x: cute.Pointer, weights: tuple, outs: tuple, live_rows_ptr: cute.Pointer, rows: Int32,
                stream: cuda.CUstream):
        sA_layout, sB_layout = self._get_smem_layouts()
        storage = self._get_shared_storage_cls(sA_layout, sB_layout)
        tile_a, tile_b = cute.slice_(sA_layout, (None, None, 0)), cute.slice_(sB_layout, (None, None, 0))
        m_tiles = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        xt = cute.make_tensor(x, cute.make_layout((m_tiles * Int32(self.tile_m), self.k), stride=(self.k, 1)))
        op = cpasync.CopyBulkTensorTileG2SOp()
        atom_a, tma_a = cpasync.make_tiled_tma_atom(
            op, _assume_tma_source_aligned(xt), tile_a, (self.tile_m, self.tile_k), num_multicast=1)
        made = [cpasync.make_tiled_tma_atom(
            op, _assume_tma_source_aligned(cute.make_tensor(w, cute.make_layout((n, self.k), stride=(self.k, 1)))),
            tile_b, (self.tile_n, self.tile_k), num_multicast=1) for w, n in zip(weights, self.widths)]
        atoms, tmas = tuple(a for a, _ in made), tuple(t for _, t in made)
        self.kernel(tma_a, tmas, outs, atom_a, atoms, sA_layout, sB_layout, self._get_tiled_mma(), storage, rows,
                    live_rows_ptr).launch(
            grid=(m_tiles, self.ends[-1], 1), block=[self.num_threads, 1, 1], stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, x: cute.Tensor, weights: tuple, outs: tuple, atom_a: cute.CopyAtom, atoms: tuple,
               sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tiled_mma: cute.TiledMma,
               SharedStorage: cutlass.Constexpr, rows: Int32, live_rows_ptr: cute.Pointer):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, block_n, _ = cute.arch.block_idx()
        live = load_live_rows(rows, live_rows_ptr)
        if m_tile * Int32(self.tile_m) >= live:
            exit_thread()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        storage = cutlass_utils.SmemAllocator().allocate(SharedStorage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        load = pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_compute_warps),
            tx_count=(self.tile_m + self.tile_n) * self.tile_k * 2,
            barrier_storage=storage.mbar_ptr.data_ptr(), cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)))
        cute.arch.sync_threads()
        if warp_idx < Int32(self.num_compute_warps):
            thr_mma = tiled_mma.get_slice(tidx)
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.tile_m, self.tile_n)), Float32)
            acc.fill(0.0)
            self._consume(load, tiled_mma, thr_mma, acc, sA, sB, tidx)
            coordinates = thr_mma.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n)))
            for part in cutlass.range_constexpr(len(self.widths)):
                if (block_n >= Int32(self.ends[part])) & (block_n < Int32(self.ends[part + 1])):
                    self._store_part(acc, coordinates, outs[part], m_tile, block_n - Int32(self.ends[part]), live, part)
        elif warp_idx == Int32(self.producer_warp):
            for part in cutlass.range_constexpr(len(self.widths)):
                if (block_n >= Int32(self.ends[part])) & (block_n < Int32(self.ends[part + 1])):
                    self._load(load, atom_a, atoms[part], x, weights[part], sA, sB, m_tile,
                               block_n - Int32(self.ends[part]))

    @cute.jit
    def _store_part(self, acc, coordinates, out: cute.Pointer, m_tile: Int32, n_tile: Int32, live: Int32,
                    part: cutlass.Constexpr):
        width = self.widths[part]
        for pair in cutlass.range_constexpr(cute.size(acc) // 2):
            at = coordinates[2 * pair]
            row = m_tile * Int32(self.tile_m) + at[0]
            column = n_tile * Int32(self.tile_n) + at[1]
            if row < live and column < Int32(width):
                offset = Int64(row) * Int64(width) + Int64(column)
                if cutlass.const_expr(self.kinds[part] == "bf16"):
                    st_global_u32(Int64(out.toint()) + offset * Int64(2),
                                  pack_f32x2_to_bfloat2(acc[2 * pair], acc[2 * pair + 1]))
                else:
                    target = cute.make_tensor(out + offset, cute.make_layout((2,)))
                    for i in cutlass.range_constexpr(2):
                        value = acc[2 * pair + i]
                        if cutlass.const_expr(self.kinds[part] == "half"):
                            value = halved(value)
                        target[i] = value


class _HalvedGemv(SkinnyBf16Gemv):
    @cute.jit
    def _epilogue(self, value: Float32):
        return halved(value)


class Split(_JoinedSkinnyKernel):
    """``_JoinedSkinnyKernel`` for any number of weights, with live rows."""

    def __init__(self, widths, kinds, tile=SKINNY_TILE):
        self.k, self.cols, self.rows_per_tile, self.threads = K, int(tile[0]), int(tile[1]), _split_threads(K)
        self.widths, self.kinds, self.tile = tuple(widths), tuple(kinds), tuple(tile)
        self.parts = [(_HalvedGemv if kind == "half" else SkinnyBf16Gemv)(
            n, K, out_dtype=CUTE[kind], cols=self.cols, rows_per_tile=self.rows_per_tile, threads=self.threads)
            for n, kind in zip(widths, kinds)]
        self.gemv = self.parts[0]
        self.ends = [0]
        for n in widths:
            self.ends.append(self.ends[-1] + n // self.cols)

    @cute.jit
    def _launch(self, x: cute.Pointer, weights: tuple, outs: tuple, live_rows_ptr: cute.Pointer, rows: Int32,
                stream: cuda.CUstream):
        self.kernel(x, weights, outs, live_rows_ptr, rows).launch(
            grid=(self.ends[-1], (rows + Int32(self.rows_per_tile - 1)) // Int32(self.rows_per_tile), 1),
            block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, weights: tuple, outs: tuple, live_rows_ptr: cute.Pointer, rows: Int32):
        tidx = Int32(cute.arch.thread_idx()[0])
        block = Int32(cute.arch.block_idx()[0])
        row0 = Int32(cute.arch.block_idx()[1]) * Int32(self.rows_per_tile)
        total = load_live_rows(rows, live_rows_ptr)
        if row0 >= total:
            exit_thread()
        live = total - row0
        weight, column = Int64(weights[0].toint()), Int64(block) * Int64(self.cols)
        for part in cutlass.range_constexpr(1, len(self.widths)):
            if block >= Int32(self.ends[part]):
                weight, column = Int64(weights[part].toint()), Int64(block - Int32(self.ends[part])) * Int64(self.cols)
        storage = cutlass_utils.SmemAllocator().allocate(self.gemv._storage())
        partial = storage.partial.get_tensor(
            cute.make_layout((self.gemv.warps, self.gemv.outputs), stride=(self.gemv.outputs, 1)))
        acc = cute.make_rmem_tensor(cute.make_layout((self.gemv.outputs,), stride=(1,)), Float32)
        for i in cutlass.range_constexpr(self.gemv.outputs):
            acc[i] = Float32(0.0)
        w_base = weight + column * Int64(self.k * 2) + Int64(tidx) * Int64(16)
        x_base = Int64(x.toint()) + Int64(row0) * Int64(self.k * 2) + Int64(tidx) * Int64(16)
        self._loop(acc, w_base, x_base, live)
        for i in cutlass.range_constexpr(self.gemv.outputs):
            value = acc[i]
            for shift in cutlass.range_constexpr(5):
                value = value + cute.arch.shuffle_sync_bfly(value, offset=1 << shift)
            acc[i] = value
        if tidx % Int32(32) == Int32(0):
            for i in cutlass.range_constexpr(self.gemv.outputs):
                partial[tidx // Int32(32), i] = acc[i]
        cute.arch.sync_threads()
        if tidx < Int32(self.gemv.outputs):
            for part in cutlass.range_constexpr(len(self.widths)):
                if (block >= Int32(self.ends[part])) & (block < Int32(self.ends[part + 1])):
                    self.parts[part]._store(partial, outs[part], column, row0, live, tidx)


class One:
    def __init__(self, kernel):
        self.inner = kernel

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, out0: cute.Pointer, live: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(x, (w0,), (out0,), live, rows, stream)


class Four:
    def __init__(self, kernel):
        self.inner = kernel

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer, w2: cute.Pointer, w3: cute.Pointer,
                 out0: cute.Pointer, out1: cute.Pointer, out2: cute.Pointer, out3: cute.Pointer, live: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, (w0, w1, w2, w3), (out0, out1, out2, out3), live, rows, stream)


class Five:
    def __init__(self, kernel):
        self.inner = kernel

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer, w2: cute.Pointer, w3: cute.Pointer,
                 w4: cute.Pointer, out0: cute.Pointer, out1: cute.Pointer, out2: cute.Pointer, out3: cute.Pointer,
                 out4: cute.Pointer, live: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, (w0, w1, w2, w3, w4), (out0, out1, out2, out3, out4), live, rows, stream)


def programs(names):
    from b12x.integration.cuteafd import pointwise as p
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows
    from b12x.integration.cuteafd.native_projection import compile_bf16_joined_projection_aot

    def candidate(kernel):
        widths, kinds = kernel.widths, kernel.kinds
        return compile_program({1: One, 4: Four, 5: Five}[len(widths)](kernel), name="bench1144", scalars=(Scalar("rows"),),
                               key=(type(kernel).__name__, widths, kinds, kernel.tile), operands=with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{K}]"),
            *(Operand(f"w{i}", torch.bfloat16, f"[{n},{K}]") for i, n in enumerate(widths)),
            *(Operand(f"out{i}", TORCH[o], f"[rows,{n}]", "out") for i, (n, o) in enumerate(zip(widths, kinds)))), True))

    start, result = time.time(), {}
    for name in names:
        parts = GROUPS[name][2]
        for _, n, kind in parts:
            if ("today", n, kind) not in result:
                result["today", n, kind] = p.compile_bf16_scaled_projection_aot(
                    width=K, outputs=n, prescale=0.5, live_rows=True) if kind == "half" else p.compile_bf16_projection_aot(
                    width=K, outputs=n, output_dtype=TORCH[kind], live_rows=True)
        widths, kinds = tuple(n for _, n, _ in parts), tuple(o for *_, o in parts)
        if name == "csa":
            small = [0, 2, 3, 4]
            w4, k4 = tuple(widths[i] for i in small), tuple(kinds[i] for i in small)
            result["chain4"] = candidate(Chain(w4, k4))
            result["split4"] = candidate(Split(w4, k4))
            result["chain5"] = candidate(Chain(widths, kinds))
            result["pair_kz"] = compile_bf16_joined_projection_aot(
                input_features=K, output_features=(256, 256), outputs=("bf16", "bf16"), reduction="ordered_k16")
            result["pair_gw"] = compile_bf16_joined_projection_aot(
                input_features=K, output_features=(64, 16), outputs=("bf16", "bf16"), reduction="split_k")
        else:
            result["chain", name] = candidate(Chain(widths, kinds))
            result["split", name] = candidate(Split(widths, kinds))
            for tile in WIDE.get(name, ()):
                result["split" + "x".join(map(str, tile)), name] = candidate(Split(widths, kinds, tile))
    print(f"{len(result)} programs ready in {time.time() - start:.0f} s", flush=True)
    return result


def load(snapshot, name):
    """``[[weight, ...]]`` of card 0 in every layer that has the group."""
    count, _, parts = GROUPS[name]
    if snapshot is None:
        gen = torch.Generator().manual_seed(1144)
        return [[(torch.randn((n, K), generator=gen) / 64).bfloat16() for _, n, _ in parts] for _ in range(count)]
    from safetensors import safe_open
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    files, layers = {}, []
    for layer in range(92):
        if name.startswith("gate") and "model.layers.{}.self_attn.sparse_indexer_k.weight".format(layer) in index:
            continue
        keys = [stem.format(layer) + ".weight" for stem, *_ in parts]
        if any(key not in index for key in keys):
            continue
        sets = []
        for key, (_, n, kind) in zip(keys, parts):
            tensor = files.setdefault(index[key], safe_open(snapshot / index[key], "pt")).get_tensor(key)
            assert tensor.dtype == (torch.float32 if kind == "half" else torch.bfloat16) and tensor.shape[1] == K, key
            sets.append(tensor[:n].bfloat16().clone())
        layers.append(sets)
    assert len(layers) == count, (name, len(layers))
    return layers


class Group:
    def __init__(self, name, progs, layers, copies):
        self.name, self.parts, self.p = name, GROUPS[name][2], progs
        self.widths = [n for _, n, _ in self.parts]
        self.sets = [[w.cuda() for w in sets] for _ in range(copies) for sets in layers]
        gen = torch.Generator(device="cuda").manual_seed(1144)
        x = torch.randn((CAP, K), generator=gen, device="cuda") * torch.exp(torch.randn((CAP, 1), generator=gen, device="cuda"))
        x[:, :64] *= 30.0
        self.x = x.bfloat16()
        self.outs = [torch.zeros(CAP * n + GUARD, dtype=TORCH[o], device="cuda") for _, n, o in self.parts]
        self.scratch = torch.zeros(CAP * 16, dtype=torch.bfloat16, device="cuda")
        self.live = torch.zeros(4, dtype=torch.int32, device="cuda")

    def product(self, i, part, rows):
        _, n, kind = self.parts[part]
        extra = (self.scratch,) if kind == "half" else ()
        self.p["today", n, kind].launch(self.x, self.sets[i][part], self.outs[part], *extra, self.live, scalars=(rows,))

    def today(self, i, rows):
        for part in range(len(self.parts)):
            self.product(i, part, rows)

    def joined(self, key, small=None):
        pick = (lambda v: v) if small is None else (lambda v: [v[k] for k in small])

        def run(i, rows):
            self.p[key].launch(self.x, *pick(self.sets[i]), *pick(self.outs), self.live, scalars=(rows,))
            if small is not None:
                self.product(i, 1, rows)
        return run

    def pairs(self, i, rows):
        w, o = self.sets[i], self.outs
        self.p["pair_gw"].launch(self.x, w[0], w[4], o[0], self.scratch, scalars=(rows,))
        self.p["pair_kz"].launch(self.x, w[2], w[3], o[2], o[3], scalars=(rows,))
        self.product(i, 1, rows)

    def arms(self, timing=False):
        base = {"control": self.today, "today": self.today} if timing else {"today": self.today}
        if self.name != "csa":
            return base | {arm: self.joined((arm, self.name)) for arm in ("chain", "split", *("split" + "x".join(map(str, t)) for t in WIDE.get(self.name, ())))}
        small = [0, 2, 3, 4]
        return base | {"chain4": self.joined("chain4", small), "split4": self.joined("split4", small),
                       "chain5": self.joined("chain5")} | ({"pairs": self.pairs} if timing else {})


def raw(t):
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def bits(g: Group, rows_list, emit):
    failed, arms, nan = 0, g.arms(), float("nan")

    def run(arm, i, live):
        rows = next(b for b in BUCKETS if b >= live)  # the captured bucket
        g.live.fill_(live)
        for out in g.outs:
            out.fill_(nan)
        arm(i, rows)
        torch.cuda.synchronize()
        return [out.clone() for out in g.outs]

    def clean(outs, rows):  # finite where live, untouched behind
        return all(bool(torch.isfinite(a[:rows * n]).all() and torch.isnan(a[rows * n:]).all()) for a, n in zip(outs, g.widths))

    errors, caught = {"today": 0.0}, 0
    for i in range(len(g.sets)):
        full = {arm: run(arms[arm], i, 128) for arm in arms}
        for rows in rows_list:
            want = run(arms["today"], i, rows)
            good = {"today": clean(want, rows)}
            for arm in arms.keys() - {"today"}:
                keep = g.x[rows:].clone()  # what stands behind the live rows may not matter
                g.x[rows:] = nan
                got = run(arms[arm], i, rows)
                g.x[rows:] = keep
                like = full[arm] if arm.startswith("split") else want
                good[arm] = clean(got, rows) and all(
                    torch.equal(raw(a[:rows * n]), raw(b[:rows * n])) for a, b, n in zip(like, got, g.widths))
                if arm.startswith("chain") and rows == 64 and i == 0:
                    caught += not torch.equal(raw(want[0]), raw(run(arms[arm], 1, rows)[0]))
            if rows == 64:
                for arm in ("today", *(a for a in arms if a.startswith("split"))):
                    outs = want if arm == "today" else full[arm]
                    for part, (out, n, (*_, kind)) in enumerate(zip(outs, g.widths, g.parts)):
                        exact = g.x[:64].double() @ g.sets[i][part].double().T * (0.5 if kind == "half" else 1.0)
                        delta = (out[:64 * n].view(64, n).double() - exact).pow(2).mean().sqrt() / exact.abs().mean()
                        errors[f"{arm}/{n}"] = max(errors.get(f"{arm}/{n}", 0.0), float(delta))
            bad = [arm for arm, ok in good.items() if not ok]
            failed += len(bad)
            if bad:
                print(f"FAILED {g.name} set {i} rows {rows}: {bad}", flush=True)
    failed += caught != sum(arm.startswith("chain") for arm in arms)
    errors.pop("today")
    emit(kind="bits", group=g.name, layers=len(g.sets), rows=list(rows_list), failed=failed, wrong_weight_caught=caught,
         arms=list(arms), rms_error=errors)
    return failed


def measure(g: Group, rows: int, iters: int, replays: int, emit):
    runs = {}
    g.live.fill_(rows)
    for name, arm in g.arms(True).items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(len(g.sets)):
                arm(i, rows)
        runs[name] = graph.replay
    samples, order = {name: [] for name in runs}, list(runs)
    for it in range(-2, iters):
        k = (it + 2) % len(order)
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--load-only", action="store_true", help="CPU: read and check the checkpoint's tensors")
    ap.add_argument("--bits", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--groups", default="csa,gate32,gate64,router")
    ap.add_argument("--rows", default="1,4,16,64,128")
    ap.add_argument("--bit-rows", default="1,3,4,7,8,9,15,16,17,31,32,33,48,63,64,65,127,128")
    ap.add_argument("--iters", type=int, default=21)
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
        programs(names)
        return 0
    file = open(args.out, "a") if args.out else sys.stdout

    def emit(**record):
        file.write(json.dumps(record) + "\n")
        file.flush()
        if file is not sys.stdout:
            print(json.dumps(record), flush=True)

    torch.cuda.set_per_process_memory_fraction(0.3)
    progs, failed, table = programs(names), 0, {}
    p = torch.cuda.get_device_properties(0)
    emit(kind="device", name=p.name, sms=p.multi_processor_count, weights=str(args.snapshot or "random"))
    for name in names:
        layers = load(args.snapshot, name)
        size = sum(n for _, n, _ in GROUPS[name][2]) * K * 2 * len(layers)
        g = Group(name, progs, layers, -(-args.target_mb * 1_000_000 // size) if args.time else 1)
        if args.bits:
            failed += bits(g, [int(r) for r in args.bit_rows.split(",")], emit)
        if args.time:
            for rows in map(int, args.rows.split(",")):
                table[name, rows] = measure(g, rows, args.iters, args.replays, emit)
        del g
        torch.cuda.empty_cache()
    for rows, step in STEP_US.items() if args.time else ():
        for name in names:
            if (name, rows) in table:
                t = table[name, rows]
                emit(kind="step", rows=rows, group=name, saved_us={
                    arm: round(GROUPS[name][1] * (t["today"] - v), 1) for arm, v in t.items()},
                    share={arm: round(GROUPS[name][1] * (t["today"] - v) / step, 4) for arm, v in t.items()})
    emit(kind="done", failed=failed)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
