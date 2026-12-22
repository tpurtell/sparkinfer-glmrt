#!/usr/bin/env python3
"""Qwen4 GDN decode state traffic (CuteAFD #1121): recurrence + commit against a recurrence split over
the sequences and against a recurrence that first applies the last steps' accepted rows itself.

One simulated decode step = every GDN layer's recurrence (``spec`` = 1), then the commit of the accepted rows.
Arms: ``base`` (today's two kernels) and ``control`` (the same programs again); ``sC`` (sequences split over
CTAs, groups of C rows, today's commit); ``fC/N`` (fold: pending rows applied by the next recurrence, each
sequence's state stored every N steps, no commit); ``pC/N`` (the same fold with the pending rows' records loaded
ahead, together with the state, instead of row after row).
Every arm owns 16 state slots per layer. A step of n sequences runs for 16 / n disjoint slot sets, all
recurrences before all commits, so that at least 1 GB lies between two reads of one state (the L2 is 128 MB).
Bits: every output row and the flushed state against ``base``, with fixed and random sequence shapes.
Times: CUDA events around each step, launches queued behind a spin kernel, arms interleaved in rotating order.
  bench_cuteafd_qwen4_gdn_fold.py --out F [--bits-only | --time-only | --compile-only] [--heads 32] [--iters 24]"""
import argparse, json, random, statistics, sys, time

import torch

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import ld_global_nc_v2_u32, ld_global_v4_f32, ld_shared_v4_f32, shared_ptr_to_u32, \
    st_global_v4_f32, st_shared_v4_f32, u32_as_f32
from b12x._lib.live_rows import ld_global_i32_held
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd._glm_kernels import _rsqrt, _warp_sum
from b12x.integration.cuteafd._glmf_kernels import _sigmoid
from b12x.integration.cuteafd._live_rows import exit_thread
from b12x.integration.cuteafd._qwen4_gdn_kernels import HEAD, Qwen4GdnCommit, Qwen4GdnRecurrent, _replay_f32, \
    gdn_replay_layout
from b12x.integration.cuteafd._qwen4_kernels import _bf16

LAYERS, SLOTS, KEY_HEADS = 30, 16, 16
STEP_ROWS = 128                # rows of today's replay record
HALF = 32                      # pending rows per slot and half of the fold's record area
FOLD_ROWS = SLOTS * 2 * HALF   # rows of the fold's record
AHEAD = 8                      # pending rows whose records a thread holds in registers at once


class GdnFold(Qwen4GdnRecurrent):
    """``Qwen4GdnRecurrent`` with sequences split over CTAs: group z owns the sequences whose first row lies in
    ``[z * group, (z + 1) * group)``. ``fold``: ``tables`` i32 ``[4, rows]`` holds each row's record row and, at a
    sequence's first row, its first pending record row, its pending rows and whether to store the state after them."""

    def __init__(self, *, group: int, fold: bool, ahead: bool, **kw):
        super().__init__(use_pdl=False, **kw)
        self.group, self.fold, self.ahead = int(group), bool(fold), bool(ahead)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, a_raw: cute.Pointer, b_raw: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, tables: cute.Pointer, spec: Int32, rows: Int32, stream):
        m = Int64(rows)
        qkv_t = cute.make_tensor(qkv, cute.make_layout((m, self.qkv_width), stride=(self.qkv_width, 1)))
        a_t = cute.make_tensor(a_raw, cute.make_layout((m, self.heads), stride=(self.ab_stride, 1)))
        b_t = cute.make_tensor(b_raw, cute.make_layout((m, self.heads), stride=(self.ab_stride, 1)))
        alog_t = cute.make_tensor(a_log, cute.make_layout((self.heads,)))
        dt_t = cute.make_tensor(dt_bias, cute.make_layout((self.heads,)))
        slots_t = cute.make_tensor(slots, cute.make_layout((m,)))
        first_t = cute.make_tensor(seq_first, cute.make_layout((m,)))
        out_t = cute.make_tensor(out, cute.make_layout((m, self.width), stride=(self.width, 1)))
        tables_t = cute.make_tensor(tables, cute.make_layout((4, m), stride=(m, 1)))
        self.kernel(qkv_t, a_t, b_t, alog_t, dt_t, state, slots_t, first_t, out_t, replay, tables_t, spec, rows).launch(
            grid=(self.heads, HEAD // self.v_block, (rows + Int32(self.group - 1)) // Int32(self.group)),
            block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _load_ahead(self, k_at: Int64, g_at: Int64, v_at: Int64, pending: Int64, begin: Int32, count: Int32,
                    pk: cute.Tensor, pg: cute.Tensor, pv: cute.Tensor):
        """Issues the record loads of pending rows ``begin .. begin + AHEAD`` (below ``count``) without using any."""
        for i in cutlass.range_constexpr(AHEAD):
            if begin + Int32(i) < count:
                at = pending + Int64(begin + Int32(i))
                k_0, k_1, k_2, k_3 = ld_global_v4_f32(k_at + at * Int64(self.key_heads * HEAD * 4))
                pk[4 * i] = k_0
                pk[4 * i + 1] = k_1
                pk[4 * i + 2] = k_2
                pk[4 * i + 3] = k_3
                g0, g1 = ld_global_nc_v2_u32(g_at + at * Int64(self.heads * 2 * 4))
                pg[2 * i] = u32_as_f32(g0)
                pg[2 * i + 1] = u32_as_f32(g1)
                pv[i] = u32_as_f32(Uint32(ld_global_i32_held(v_at + at * Int64(self.heads * HEAD * 4))))

    @cute.kernel
    def kernel(self, qkv: cute.Tensor, a_raw: cute.Tensor, b_raw: cute.Tensor, a_log: cute.Tensor,
               dt_bias: cute.Tensor, state: cute.Pointer, slots: cute.Tensor, seq_first: cute.Tensor,
               out: cute.Tensor, replay_ptr: cute.Pointer, tables: cute.Tensor, spec: Int32, rows: Int32):
        head = Int64(cute.arch.block_idx()[0])
        v_cta = Int64(cute.arch.block_idx()[1])
        begin = Int32(cute.arch.block_idx()[2]) * Int32(self.group)
        end = begin + Int32(self.group)
        end = cutlass.select_(end < rows, end, rows)
        tidx = Int32(cute.arch.thread_idx()[0])
        lane = tidx & Int32(31)
        warp_id = tidx >> Int32(5)

        # The group's rows: from its first sequence start to the end of its last sequence.
        r0 = begin
        go = Int32(1)
        while go == Int32(1):
            go = Int32(0)
            if r0 < end:
                if Int32(seq_first[Int64(r0)]) != r0:
                    r0 = r0 + Int32(1)
                    go = Int32(1)
        if r0 >= end:
            exit_thread()
        live = end
        go = Int32(1)
        while go == Int32(1):
            go = Int32(0)
            if live < rows:
                if Int32(seq_first[Int64(live)]) < end:
                    live = live + Int32(1)
                    go = Int32(1)

        rate = Float32(0.0)
        bias = Float32(0.0)
        if lane == Int32(0):
            rate = cute.math.exp(Float32(a_log[head]), fastmath=False)
            bias = Float32(dt_bias[head])

        smem = cutlass_utils.SmemAllocator()
        s_q = smem.allocate_tensor(element_type=Float32, byte_alignment=16,
                                   layout=cute.make_layout((self.t_block, HEAD), stride=(HEAD, 1)))
        s_k = smem.allocate_tensor(element_type=Float32, byte_alignment=16,
                                   layout=cute.make_layout((self.t_block, HEAD), stride=(HEAD, 1)))
        s_decay = smem.allocate_tensor(element_type=Float32, byte_alignment=16,
                                   layout=cute.make_layout((self.t_block,), stride=(1,)))
        s_beta = smem.allocate_tensor(element_type=Float32, byte_alignment=16,
                                   layout=cute.make_layout((self.t_block,), stride=(1,)))
        s_v = smem.allocate_tensor(element_type=Float32, byte_alignment=16,
                                   layout=cute.make_layout((self.t_block, self.v_block), stride=(self.v_block, 1)))
        s_q_addr = shared_ptr_to_u32(s_q.iterator)
        s_k_addr = shared_ptr_to_u32(s_k.iterator)

        layout = gdn_replay_layout(self.key_heads, self.heads, self.qkv_width, self.replay_rows)
        base = Int64(replay_ptr.toint())
        replay_v = _replay_f32(base + Int64(layout["v"]), self.heads, HEAD, self.replay_rows)
        replay_g = _replay_f32(base + Int64(layout["gates"]), self.heads, 2, self.replay_rows)
        replay_k_base = base + Int64(layout["k"])
        first_cta = Int32(cute.arch.block_idx()[1]) == Int32(0)
        key_head = head % Int64(self.ratio) == Int64(0)
        v_row = v_cta * Int64(self.v_block) + Int64(warp_id)
        k0 = Int64(lane) * Int64(4)
        kh = head // Int64(self.ratio)
        kcol = kh * Int64(HEAD)
        vcol = Int64(2 * self.key_width) + head * Int64(HEAD)
        qkv_base = Int64(qkv.iterator.toint())
        state_base = Int64(state.toint()) + (head * Int64(HEAD * HEAD) + v_row * Int64(HEAD) + k0) * Int64(4)
        slot_bytes = Int64(self.heads * HEAD * HEAD * 4)

        current = Int64(slots[Int64(r0)])
        s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if current >= Int64(0):
            s0, s1, s2, s3 = ld_global_v4_f32(state_base + current * slot_bytes)

        pk = cute.make_rmem_tensor(cute.make_layout((4 * AHEAD,), stride=(1,)), Float32)
        pg = cute.make_rmem_tensor(cute.make_layout((2 * AHEAD,), stride=(1,)), Float32)
        pv = cute.make_rmem_tensor(cute.make_layout((AHEAD,), stride=(1,)), Float32)
        pending = Int64(0)
        count = Int32(0)
        k_at = replay_k_base + (kh * Int64(HEAD) + k0) * Int64(4)
        g_at = base + Int64(layout["gates"]) + head * Int64(2 * 4)
        v_at = base + Int64(layout["v"]) + (head * Int64(HEAD) + v_row) * Int64(4)
        if cutlass.const_expr(self.ahead):
            pending = Int64(tables[1, Int64(r0)])
            count = Int32(tables[2, Int64(r0)])
            self._load_ahead(k_at, g_at, v_at, pending, Int32(0), count, pk, pg, pv)

        t0 = r0
        while t0 < live:
            rem = live - t0
            tile_len = cutlass.select_(rem < Int32(self.t_block), rem, Int32(self.t_block))
            if warp_id < tile_len:
                p_row = Int64(t0 + warp_id)
                record = p_row
                if cutlass.const_expr(self.fold):
                    record = Int64(tables[0, p_row])
                row_qkv = qkv_base + p_row * Int64(self.qkv_width * 2)
                qw0, qw1 = ld_global_nc_v2_u32(row_qkv + (kcol + k0) * Int64(2))
                kw0, kw1 = ld_global_nc_v2_u32(row_qkv + (Int64(self.key_width) + kcol + k0) * Int64(2))
                q0, q1, q2, q3 = _bf16_lo(qw0), _bf16_hi(qw0), _bf16_lo(qw1), _bf16_hi(qw1)
                k_0, k_1, k_2, k_3 = _bf16_lo(kw0), _bf16_hi(kw0), _bf16_lo(kw1), _bf16_hi(kw1)
                q_inv = _rsqrt(_warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + Float32(self.eps))
                k_inv = _rsqrt(_warp_sum(k_0 * k_0 + k_1 * k_1 + k_2 * k_2 + k_3 * k_3) + Float32(self.eps))
                q_sc = q_inv * Float32(self.scale)
                q0, q1, q2, q3 = q0 * q_sc, q1 * q_sc, q2 * q_sc, q3 * q_sc
                k_0, k_1, k_2, k_3 = k_0 * k_inv, k_1 * k_inv, k_2 * k_inv, k_3 * k_inv
                sm_off = (warp_id * Int32(HEAD) + Int32(k0)) * Int32(4)
                st_shared_v4_f32(s_q_addr + sm_off, q0, q1, q2, q3)
                st_shared_v4_f32(s_k_addr + sm_off, k_0, k_1, k_2, k_3)
                if lane == Int32(0):
                    x = Float32(a_raw[p_row, head]) + bias
                    softplus = x
                    if x <= Float32(20.0):
                        softplus = cute.math.log1p(cute.math.exp(x, fastmath=False), fastmath=False)
                    dec = cute.math.exp(-rate * softplus, fastmath=False)
                    bet = _bf16(_sigmoid(Float32(b_raw[p_row, head])))
                    s_decay[warp_id] = dec
                    s_beta[warp_id] = bet
                    if spec != Int32(0):
                        if first_cta:
                            replay_g[record, head, 0] = dec
                            replay_g[record, head, 1] = bet
                if spec != Int32(0):
                    if first_cta:
                        if key_head:
                            st_global_v4_f32(replay_k_base + ((record * Int64(self.key_heads) + kh) * Int64(HEAD) + k0)
                                             * Int64(4), k_0, k_1, k_2, k_3)
                if lane < Int32(self.v_block):
                    v_idx = v_cta * Int64(self.v_block) + Int64(lane)
                    v_val = Float32(qkv[p_row, vcol + v_idx])
                    s_v[warp_id, lane] = v_val
                    if spec != Int32(0):
                        replay_v[record, head, v_idx] = v_val
            cute.arch.sync_threads()

            for dt in cutlass.range(tile_len, unroll=1):
                row = Int64(t0 + dt)
                slot = Int64(slots[row])
                if slot != current:
                    if current >= Int64(0):
                        if spec == Int32(0):
                            st_global_v4_f32(state_base + current * slot_bytes, s0, s1, s2, s3)
                    if slot >= Int64(0):
                        s0, s1, s2, s3 = ld_global_v4_f32(state_base + slot * slot_bytes)
                    else:
                        s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    current = slot
                    if cutlass.const_expr(self.ahead):
                        pending = Int64(tables[1, row])
                        count = Int32(tables[2, row])
                        self._load_ahead(k_at, g_at, v_at, pending, Int32(0), count, pk, pg, pv)
                if cutlass.const_expr(self.ahead):
                    if Int32(seq_first[row]) == Int32(row):
                        done = Int32(0)
                        go = Int32(1)
                        while go == Int32(1):
                            go = Int32(0)
                            for i in cutlass.range_constexpr(AHEAD):
                                if done + Int32(i) < count:
                                    decay = pg[2 * i]
                                    s0, s1, s2, s3 = s0 * decay, s1 * decay, s2 * decay, s3 * decay
                                    memory = s0 * pk[4 * i] + s1 * pk[4 * i + 1] + s2 * pk[4 * i + 2] + s3 * pk[4 * i + 3]
                                    delta = (pv[i] - _warp_sum(memory)) * pg[2 * i + 1]
                                    s0 = s0 + pk[4 * i] * delta
                                    s1 = s1 + pk[4 * i + 1] * delta
                                    s2 = s2 + pk[4 * i + 2] * delta
                                    s3 = s3 + pk[4 * i + 3] * delta
                            done = done + Int32(AHEAD)
                            if done < count:
                                self._load_ahead(k_at, g_at, v_at, pending, done, count, pk, pg, pv)
                                go = Int32(1)
                        if Int32(tables[3, row]) != Int32(0):
                            st_global_v4_f32(state_base + slot * slot_bytes, s0, s1, s2, s3)
                elif cutlass.const_expr(self.fold):
                    if Int32(seq_first[row]) == Int32(row):
                        pending = Int64(tables[1, row])
                        count = Int32(tables[2, row])
                        # Qwen4GdnCommit's loop over the sequence's accepted rows.
                        for t in cutlass.range(count, unroll=1):
                            at = pending + Int64(t)
                            k_0, k_1, k_2, k_3 = ld_global_v4_f32(
                                replay_k_base + ((at * Int64(self.key_heads) + kh) * Int64(HEAD) + k0) * Int64(4))
                            decay = replay_g[at, head, 0]
                            beta = replay_g[at, head, 1]
                            v = replay_v[at, head, v_row]
                            s0, s1, s2, s3 = s0 * decay, s1 * decay, s2 * decay, s3 * decay
                            memory = s0 * k_0 + s1 * k_1 + s2 * k_2 + s3 * k_3
                            delta = (v - _warp_sum(memory)) * beta
                            s0 = s0 + k_0 * delta
                            s1 = s1 + k_1 * delta
                            s2 = s2 + k_2 * delta
                            s3 = s3 + k_3 * delta
                        if Int32(tables[3, row]) != Int32(0):
                            st_global_v4_f32(state_base + slot * slot_bytes, s0, s1, s2, s3)

                sm_off = (dt * Int32(HEAD) + Int32(k0)) * Int32(4)
                k_0, k_1, k_2, k_3 = ld_shared_v4_f32(s_k_addr + sm_off)
                q0, q1, q2, q3 = ld_shared_v4_f32(s_q_addr + sm_off)
                decay = Float32(s_decay[dt])
                beta = Float32(s_beta[dt])
                v = Float32(s_v[dt, warp_id])
                s0, s1, s2, s3 = s0 * decay, s1 * decay, s2 * decay, s3 * decay
                memory = s0 * k_0 + s1 * k_1 + s2 * k_2 + s3 * k_3
                delta = (v - _warp_sum(memory)) * beta
                s0 = s0 + k_0 * delta
                s1 = s1 + k_1 * delta
                s2 = s2 + k_2 * delta
                s3 = s3 + k_3 * delta
                o = _warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3)
                if lane == Int32(0):
                    out[row, head * Int64(HEAD) + v_row] = o.to(BFloat16)
            t0 = t0 + Int32(self.t_block)
            if t0 < live:
                cute.arch.sync_threads()

        if current >= Int64(0):
            if spec == Int32(0):
                st_global_v4_f32(state_base + current * slot_bytes, s0, s1, s2, s3)


class BaseRecurrent(Qwen4GdnRecurrent):
    @cute.jit
    def __call__(self, qkv: cute.Pointer, a_raw: cute.Pointer, b_raw: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, spec: Int32, rows: Int32, stream):
        self._launch(qkv, a_raw, b_raw, a_log, dt_bias, state, slots, out, replay, spec, rows, stream)


class Commit(Qwen4GdnCommit):
    @cute.jit
    def __call__(self, state: cute.Pointer, replay: cute.Pointer, tables: cute.Pointer, sequences: Int32,
                 layers: Int32, slots: Int32, stream):
        Qwen4GdnCommit.__call__(self, state, replay, tables, sequences, layers, slots, stream)


def programs(heads, arms):
    f32, i32, bf = torch.float32, torch.int32, torch.bfloat16
    op = lambda n, d, a=16: Operand(n, d, "", align=a)  # noqa: E731
    kw = dict(heads=heads, key_heads=KEY_HEADS, ab_stride=2 * heads)
    head = (op("qkv", bf), op("a_raw", bf, 2), op("b_raw", bf, 2), op("a_log", f32, 4), op("dt_bias", f32, 4),
            op("state", f32), op("slots", i32, 4))
    step = (Scalar("spec"), Scalar("rows"))
    out = {"base": compile_program(BaseRecurrent(replay_rows=STEP_ROWS, use_pdl=False, **kw), name="bench1121_base",
                                   operands=(*head, op("out", bf), op("replay", f32)), scalars=step,
                                   key=("bench1121", heads, STEP_ROWS))}
    for rows in (STEP_ROWS, FOLD_ROWS):
        k = Commit(heads=heads, key_heads=KEY_HEADS, channels=(2 * KEY_HEADS + heads) * HEAD, replay_rows=rows)
        out["commit", rows] = compile_program(
            k, name="bench1121_commit", operands=(op("state", f32), op("replay", f32), op("tables", i32, 4)),
            scalars=(Scalar("sequences"), Scalar("layers"), Scalar("slots")), key=("bench1121", heads, rows))
    for kind, group in sorted({(a[0], int(a[1:].split("/")[0])) for a in arms}):
        fold = kind != "s"
        k = GdnFold(group=group, fold=fold, ahead=kind == "p", replay_rows=FOLD_ROWS if fold else STEP_ROWS, **kw)
        out[kind, group] = compile_program(
            k, name="bench1121_split", operands=(*head, op("seq_first", i32, 4), op("out", bf), op("replay", f32),
                                                 op("tables", i32, 4)),
            scalars=step, key=("bench1121", heads, group, kind))
    return out


class Arm:
    """One arm's state pool, records and host bookkeeping."""

    def __init__(self, name, progs, state0, sets):
        self.name, self.p, self.heads = name, progs, state0.shape[2]
        self.state = state0.clone()
        self.fold = name[0] in "fp"
        self.kind = "base" if name in ("base", "control") else (name[0], int(name[1:].split("/")[0]))
        self.every = int(name.split("/")[1]) if self.fold else 1
        rows = FOLD_ROWS if self.fold else STEP_ROWS
        size = gdn_replay_layout(KEY_HEADS, self.heads, (2 * KEY_HEADS + self.heads) * HEAD, rows)["bytes"] // 4
        self.replay = torch.zeros((1 if self.fold else sets, LAYERS, size), device="cuda")
        self.commit, self.tick, self.sabotage = progs["commit", rows], 0, False
        self.pending = {s: (s * 2 * HALF, 0) for s in range(SLOTS)}

    def plan(self, sets):
        """Device tables of one step; ``sets``: per set the ``(slot, rows, accepted)`` of its sequences."""
        cuda = lambda x: torch.tensor(x, dtype=torch.int32, device="cuda")  # noqa: E731
        steps = []
        for seqs in sets:
            slots, first, tables, commit = [], [], [[], [], [], []], [[], [], []]
            for slot, rows, keep in seqs:
                at = len(slots)
                slots += [slot] * rows
                first += [at] * rows
                for column, value in zip(commit, (slot, at, keep)):
                    column.append(value)
                if self.fold:
                    start, count = self.pending[slot]
                    lo = slot * 2 * HALF
                    half = lo + (start - lo) // HALF * HALF
                    store = count > 0 and ((slot + self.tick) % self.every == 0 or start + count + rows > half + HALF)
                    new = (lo + HALF if half == lo else lo) if store else start + count
                    assert rows <= HALF
                    for column, value in zip(tables, ([new + r for r in range(rows)], [start] * rows,
                                                      [count - int(self.sabotage and count > 0)] * rows, [int(store)] * rows)):
                        column += value
                    self.pending[slot] = (new, keep) if store else (start, count + keep)
            steps.append((cuda(slots), cuda(first), cuda(tables) if self.fold else None, cuda(commit), len(slots), len(seqs)))
        self.tick += 1
        return steps

    def recur(self, steps, inputs, tick, outs=None, scratch=None, spec=1):
        qkv, ba, a_log, dt = inputs
        for s, (slots, first, tables, _, rows, _) in enumerate(steps):
            for l in range(LAYERS):
                i = (5 * tick + 3 * l + s) % len(qkv)
                x = (qkv[i], ba[i][:, self.heads:], ba[i], a_log, dt, self.state[l], slots)
                o = scratch if outs is None else outs[s][l]
                r = self.replay[0 if self.fold else s, l]
                if self.kind == "base":
                    self.p["base"].launch(*x, o, r, scalars=(spec, rows))
                else:
                    self.p[self.kind].launch(*x, first, o, r, tables, scalars=(spec, rows))

    def commits(self, steps):
        if not self.fold:
            for s, (*_, table, _, n) in enumerate(steps):
                self.commit.launch(self.state, self.replay[s], table, scalars=(n, LAYERS, SLOTS))

    def flush(self):
        if self.fold:
            todo = [(s, a, n) for s, (a, n) in self.pending.items() if n]
            if todo:
                table = torch.tensor(todo, dtype=torch.int32, device="cuda").T.contiguous()
                self.commit.launch(self.state, self.replay[0], table, scalars=(len(todo), LAYERS, SLOTS))
            self.pending = {s: (s * 2 * HALF, 0) for s in range(SLOTS)}


def accepted(mode, rows, slot, tick):
    if mode == "none":
        return 1
    return rows if mode == "all" else 1 + (rows - 1 + (slot + tick) % 2) // 2


def fixed(n, rows, mode, tick):
    return [[(s, rows, accepted(mode, rows, s, tick)) for s in range(at, at + n)] for at in range(0, SLOTS, n)]


def mixed(rng):
    """One set of random sequences (some slots sit the step out), at most STEP_ROWS rows."""
    seqs, left = [], STEP_ROWS
    for slot in rng.sample(range(SLOTS), rng.randint(1, SLOTS)):
        rows = min(rng.choice([1, 1, 2, 3, 4, 5, 8, 11, 17, 31]), left)
        if rows:
            seqs.append((slot, rows, rng.randint(1, rows)))
            left -= rows
    return [seqs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--arms", default="s8,p4/1,p4/2,p8/1,p8/2")
    ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--bits-only", action="store_true")
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--configs", default="1x4,4x4,8x4,16x4,16x1,16x8")
    ap.add_argument("--memory-fraction", type=float, default=0.6)
    a = ap.parse_args()
    if a.compile_only:
        from b12x._lib.aot_target import describe_target
        describe_target("sm120")
    names = a.arms.split(",")
    began = time.time()
    progs = programs(a.heads, names)
    print(f"programs ready in {time.time() - began:.1f} s", flush=True)
    if a.compile_only:
        return 0
    sink = open(a.out, "a") if a.out else None

    def emit(**k):
        line = json.dumps(k)
        print(line, flush=True)
        if sink:
            sink.write(line + "\n")
            sink.flush()

    torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    device = torch.cuda.get_device_properties(0)
    emit(kind="device", name=device.name, sms=device.multi_processor_count, heads=a.heads, arms=names)
    gen = torch.Generator(device="cuda").manual_seed(1121)
    rand = lambda *shape: torch.randn(shape, generator=gen, device="cuda")  # noqa: E731
    h, width = a.heads, (2 * KEY_HEADS + a.heads) * HEAD
    inputs = ([rand(STEP_ROWS, width).bfloat16() for _ in range(8)],
              [rand(STEP_ROWS, 2 * h).bfloat16() for _ in range(8)],
              torch.log(1 + 15 * torch.rand(h, generator=gen, device="cuda")), -5 + rand(h))
    state0 = rand(LAYERS, SLOTS, h, HEAD, HEAD) * 0.05
    failed = False
    differing = lambda x, y, t: int((x.view(t) != y.view(t)).sum())  # noqa: E731
    configs = [tuple(int(v) for v in c.split("x")) for c in a.configs.split(",")]

    # Bits: outputs of every step, the state after a flush and one plain (spec = 0) step of one row per slot.
    cases = [(f"{n}x{rows} {mode}", [fixed(n, rows, mode, t) for t in range(9)]) for n, rows in configs
             for mode in (("none", "half", "all") if rows > 1 else ("none",))]
    rng = random.Random(1121)
    cases += [(f"random {i}", [mixed(rng) for _ in range(12)]) for i in range(6)]
    for label, steps in () if a.time_only else cases:
        reference = None
        for name in ["base", *names, *[n + " sabotaged" for n in names if label == "random 0" and n in ("f4/2", "p8/2")]]:
            arm = Arm(name.split()[0], progs, state0, max(len(s) for s in steps))
            arm.sabotage = "sabotaged" in name
            got = []
            for t, sets in enumerate(steps):
                plan = arm.plan(sets)
                outs = [torch.full((LAYERS, p[4], h * HEAD), 7.0, dtype=torch.bfloat16, device="cuda") for p in plan]
                arm.recur(plan, inputs, t, outs)
                arm.commits(plan)
                got += outs
            if name.endswith("/1"):  # the pending rows go through the commit program, else through the plain step
                arm.flush()
            plain = arm.plan([[(s, 1, 0) for s in range(SLOTS)]])
            o = torch.zeros((LAYERS, SLOTS, h * HEAD), dtype=torch.bfloat16, device="cuda")
            arm.recur(plain, inputs, 99, [o], spec=0)
            torch.cuda.synchronize()
            got.append(o)
            if reference is None:
                reference, truth = got, arm.state
                emit(kind="reference", case=label, out_std=float(got[-1].float().std()),
                     state_std=float(arm.state.std()), moved=differing(arm.state, state0, torch.int32) / state0.numel(),
                     finite=bool(torch.isfinite(arm.state).all()))
                failed |= not bool(torch.isfinite(arm.state).all())
                continue
            out_bits = sum(differing(x, y, torch.int16) for x, y in zip(got, reference))
            state_bits = differing(arm.state, truth, torch.int32)
            wrong = (out_bits + state_bits == 0) if arm.sabotage else (out_bits + state_bits > 0)
            failed |= wrong
            emit(kind="bits", case=label, arm=name, out_differ=out_bits, state_differ=state_bits, ok=not wrong)
            del arm
        del reference, truth
    if a.bits_only or failed:
        emit(kind="done", bits_failed=failed)
        return int(failed)

    order = ["control", "base", *names]
    scratch = torch.empty((STEP_ROWS, h * HEAD), dtype=torch.bfloat16, device="cuda")
    for n, rows in configs:
        for mode in (("none", "half", "all") if rows > 1 else ("none",)):
            arms = {name: Arm(name, progs, state0, SLOTS // n) for name in order}
            samples = {name: [] for name in order}
            for t in range(-8, a.iters):
                k = t % len(order)
                for name in (order[k:] + order[:k])[::1 if t % 2 else -1]:
                    arm = arms[name]
                    plan = arm.plan(fixed(n, rows, mode, t + 8))
                    torch.cuda.synchronize()
                    marks = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                    torch.cuda._sleep(200_000_000 if n == 1 else 30_000_000)
                    marks[0].record()
                    arm.recur(plan, inputs, t + 8, scratch=scratch)
                    marks[1].record()
                    arm.commits(plan)
                    marks[2].record()
                    covered = not marks[0].query()   # the whole step was queued before the GPU reached it
                    marks[2].synchronize()
                    if t >= 0:
                        us = [marks[i].elapsed_time(marks[i + 1]) * 1e3 * n / SLOTS for i in (0, 1)]
                        samples[name].append((us[0], us[1], covered))
            # The states must still agree after all timed steps.
            for arm in arms.values():
                arm.flush()
            torch.cuda.synchronize()
            for name in order:
                x = samples[name]
                total = sorted(r + c for r, c, _ in x)
                same = differing(arms[name].state, arms["base"].state, torch.int32)
                failed |= same > 0
                emit(kind="time", seqs=n, rows=rows, accepted=mode, arm=name, us=round(statistics.median(total), 1),
                     p25=round(total[len(total) // 4], 1), p75=round(total[3 * len(total) // 4], 1),
                     recurrence=round(statistics.median(r for r, _, _ in x), 1),
                     commit=round(statistics.median(c for _, c, _ in x), 1), n=len(x),
                     covered=sum(c for *_, c in x), state_differ=same)
            del arms, arm
            torch.cuda.empty_cache()
    emit(kind="done", bits_failed=failed)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
