"""Token-sharded MLA building blocks; no peer exchange or engine policy.

Candidates are FP32 scores and int32 *global logical* indices, ordered by
(score descending, logical index ascending), padded with (-inf, -1). Index
pages contain 64 keys for all three families (GLM Flash keys are pools of
four tokens). A compact shard table enumerates every second logical page.
Partials are normalized BF16 outputs with FP32 base-2 LSE, without a sink.
V4's natural-log per-head sink is added exactly once by lse_combine2.

All quantities that change per request are runtime scalars. Buffers belong
to the caller; launches neither allocate nor resolve kernels.
"""
from __future__ import annotations

from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64

from b12x.attention._shared.cute.ops import LOG2_E
from ._common import GLM53, GLM53_FLASH, FLASH, Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows

__all__ = ["compile_scored_index_topk_aot", "compile_dsa_candidate_merge_aot",
           "compile_sparse_mla_partial_aot", "compile_lse_combine2_aot",
           "compile_paged_staging_gather_aot", "compile_mla_paged_staging_gather_aot",
           "sparse_mla_partial_split_plan"]


@cute.jit
def _pair_before(av: Float32, a: Int32, bv: Float32, b: Int32):
    return (a >= Int32(0)) and ((b < Int32(0)) or (av > bv) or ((av == bv) and (a < b)))


@cute.jit
def _sort_pairs(values: cute.Tensor, indices: cute.Tensor,
                size: cutlass.Constexpr, by_score: cutlass.Constexpr,
                merge_only: cutlass.Constexpr = False):
    """Warp-contiguous bitonic order; only the three warp bits use shared memory."""
    tid = Int32(cute.arch.thread_idx()[0])
    base = (tid // Int32(32)) * Int32(size // 8) + tid % Int32(32)
    warp_bits = size.bit_length() - 4
    rv = cute.make_rmem_tensor((size // 256,), Float32)
    ri = cute.make_rmem_tensor((size // 256,), Int32)
    nv = cute.make_rmem_tensor((size // 256,), Float32)
    ni = cute.make_rmem_tensor((size // 256,), Int32)
    for slot in cutlass.range_constexpr(size // 256):
        ri[slot] = indices[base + Int32(slot * 32)]
        if cutlass.const_expr(by_score):
            rv[slot] = values[base + Int32(slot * 32)]
        else:
            rv[slot] = Float32(0)
            if ri[slot] < Int32(0):
                ri[slot] = Int32(2147483647)
    for level in cutlass.range_constexpr(1, size.bit_length()):
        if cutlass.const_expr(not merge_only or level == size.bit_length() - 1):
            for step in cutlass.range_constexpr(level - 1, -1, -1):
                if cutlass.const_expr(step >= warp_bits):
                    for slot in cutlass.range_constexpr(size // 256):
                        indices[base + Int32(slot * 32)] = ri[slot]
                        if cutlass.const_expr(by_score):
                            values[base + Int32(slot * 32)] = rv[slot]
                    cute.arch.sync_threads()
                for slot in cutlass.range_constexpr(size // 256):
                    i = base + Int32(slot * 32)
                    a, av = ri[slot], rv[slot]
                    bv = Float32(0)
                    if cutlass.const_expr(step < 5):
                        b = cute.arch.shuffle_sync_bfly(a, offset=1 << step)
                        if cutlass.const_expr(by_score):
                            bv = cute.arch.shuffle_sync_bfly(av, offset=1 << step)
                    elif cutlass.const_expr(step < warp_bits):
                        b = ri[slot ^ (1 << (step - 5))]
                        if cutlass.const_expr(by_score):
                            bv = rv[slot ^ (1 << (step - 5))]
                    else:
                        b = Int32(indices[i ^ Int32(1 << step)])
                        if cutlass.const_expr(by_score):
                            bv = Float32(values[i ^ Int32(1 << step)])
                    take_first = ((i & Int32(1 << level)) == Int32(0)) == ((i & Int32(1 << step)) == Int32(0))
                    if cutlass.const_expr(by_score):
                        ni[slot], nv[slot] = a, av
                        if _pair_before(av, a, bv, b) != take_first:
                            ni[slot], nv[slot] = b, bv
                    else:
                        ni[slot] = min(a, b) if take_first else max(a, b)
                for slot in cutlass.range_constexpr(size // 256):
                    ri[slot] = ni[slot]
                    if cutlass.const_expr(by_score):
                        rv[slot] = nv[slot]
                if cutlass.const_expr(step >= warp_bits):
                    cute.arch.sync_threads()
    for slot in cutlass.range_constexpr(size // 256):
        idx = ri[slot]
        if cutlass.const_expr(not by_score):
            idx = idx if idx != Int32(2147483647) else Int32(-1)
        indices[base + Int32(slot * 32)] = idx
        if cutlass.const_expr(by_score):
            values[base + Int32(slot * 32)] = rv[slot]
    cute.arch.sync_threads()


class _ScoreOrder:
    def __init__(self, k: int):
        self.k = int(k)

    @cute.jit
    def __call__(self, scores: cute.Pointer, indices: cute.Pointer,
                 out_scores: cute.Pointer, out_indices: cute.Pointer,
                 rows: Int32, page_stride: Int32, page_offset: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(scores, indices, out_scores, out_indices, page_stride,
                        page_offset).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(scores, indices, out_scores, out_indices, page_stride,
                        page_offset, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, scores: cute.Pointer, indices: cute.Pointer,
               out_scores: cute.Pointer, out_indices: cute.Pointer,
               page_stride: Int32, page_offset: Int32,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        smem = utils.SmemAllocator()
        sv = smem.allocate_tensor(Float32, cute.make_layout((self.k,)), 16)
        si = smem.allocate_tensor(Int32, cute.make_layout((self.k,)), 16)
        for slot in cutlass.range_constexpr(self.k // 256):
            i = tid + Int32(slot * 256)
            idx = Int32(indices[row * Int64(self.k) + Int64(i)])
            if idx >= Int32(0):
                idx = ((idx // Int32(64)) * page_stride + page_offset) * Int32(64) + idx % Int32(64)
            si[i] = idx
            sv[i] = Float32(scores[row * Int64(self.k) + Int64(i)]) if idx >= Int32(0) else Float32(float("-inf"))
        cute.arch.sync_threads()
        _sort_pairs(sv, si, self.k, True)
        for slot in cutlass.range_constexpr(self.k // 256):
            i = tid + Int32(slot * 256)
            out_indices[row * Int64(self.k) + Int64(i)] = si[i]
            out_scores[row * Int64(self.k) + Int64(i)] = sv[i]


class _ScoredIndex:
    def __init__(self, g, max_rows: int, max_pages: int, mode: str):
        from .dsv4_indexer import _TopK
        self.topk = _TopK(g, max_rows, max_pages, mode, heads=g.index_heads, scored_logical=True)
        self.order = _ScoreOrder(self.topk.topk)

    @cute.jit
    def __call__(self, q: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                 table: cute.Pointer, lengths: cute.Pointer, indices: cute.Pointer,
                 scores: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 table_width: Int32, table_stride: Int32, page_stride: Int32,
                 page_offset: Int32, stream: cuda.CUstream):
        self.topk(q, weights, cache, table, lengths, indices, scratch,
                  rows, table_width, table_stride, stream)
        values = cute.make_ptr(Float32, Int64(scratch.toint()) + Int64(self.topk.layout.topk_values_offset_bytes),
                               cute.AddressSpace.gmem, assumed_align=16)
        self.order(values, indices, scores, indices, rows, page_stride, page_offset, stream)



class _ScoredDecodeIndex(_ScoredIndex):
    @cute.jit
    def __call__(self, q: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                 table: cute.Pointer, lengths: cute.Pointer, indices: cute.Pointer,
                 scores: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 table_width: Int32, table_stride: Int32, page_stride: Int32,
                 page_offset: Int32, admitted_pages: Int32, stream: cuda.CUstream):
        self.topk._decode_scored(q, weights, cache, table, lengths, indices, scratch,
                                 rows, table_width, table_stride, admitted_pages, stream)
        values = cute.make_ptr(Float32, Int64(scratch.toint()) + Int64(self.topk.layout.topk_values_offset_bytes),
                               cute.AddressSpace.gmem, assumed_align=16)
        self.order(values, indices, scores, indices, rows, page_stride, page_offset, stream)


class _ScoredDecodeIndexLive:
    def __init__(self, launch: _ScoredDecodeIndex):
        self.launch = launch

    @cute.jit
    def __call__(self, q: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                 table: cute.Pointer, lengths: cute.Pointer, indices: cute.Pointer,
                 scores: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32,
                 table_width: Int32, table_stride: Int32, page_stride: Int32,
                 page_offset: Int32, admitted_pages: Int32, stream: cuda.CUstream):
        self.launch.topk._decode_scored(q, weights, cache, table, lengths, indices, scratch,
                                        rows, table_width, table_stride, admitted_pages, stream,
                                        live_rows_ptr=live_rows_ptr)
        values = cute.make_ptr(Float32, Int64(scratch.toint()) + Int64(self.launch.topk.layout.topk_values_offset_bytes),
                               cute.AddressSpace.gmem, assumed_align=16)
        self.launch.order(values, indices, scores, indices, rows, page_stride, page_offset, stream,
                          live_rows_ptr=live_rows_ptr)


def compile_scored_index_topk_aot(g=GLM53, *, max_rows: int, max_pages: int, mode="decode",
                                  live_rows: bool = False):
    """ABI: q FP8 [R,I,128], weights f32 [R,I], cache u8 [P,8448],
    table i32 [R,stride] (prefill: shared [width]), lengths i32 [R] in compact
    shard coordinates, indices i32 [R,K] out, scores f32 [R,K] out, scratch u8.
    Scalars: rows, table_width, table_stride, page_stride, page_offset;
    decode adds admitted_pages, fixed for the deployment before graph capture.
    Decode scratch is admitted_tile.prefix_bytes plus ceil(rows_capacity/32)
    *32*ceil(admitted_pages*64/512)*512*4 bytes (logits last).
    Use (2,rank) for an interleaved half table and (1,0) for a full table.
    GLM Flash K=512 pools; V4 K=512/1024; GLM K=2048.
    """
    from .glmf import _PoolTopK
    if g is GLM53_FLASH or hasattr(g, "index_kpool"):
        g = _PoolTopK(g.index_topk // g.index_kpool, g.index_heads)
    if not hasattr(g, "index_heads"):
        g = _PoolTopK(g.index_topk, 64)
    if mode not in ("decode", "prefill") or min(max_rows, max_pages) <= 0:
        raise ValueError("positive capacities and mode=decode|prefill required")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for mode='decode'")
    launch = (_ScoredDecodeIndex if mode == "decode" else _ScoredIndex)(g, int(max_rows), int(max_pages), mode)
    k, h = g.index_topk, g.index_heads
    operands = with_live_rows((Operand("q", torch.float8_e4m3fn, f"[rows,{h},128]"),
                               Operand("weights", torch.float32, f"[rows,{h}]"),
                               Operand("cache", torch.uint8, "[pages,8448]"),
                               Operand("table", torch.int32, "[rows,table_stride]", align=4),
                               Operand("lengths", torch.int32, "[rows]", align=4),
                               Operand("indices", torch.int32, f"[rows,{k}]", "out", align=4),
                               Operand("scores", torch.float32, f"[rows,{k}]", "out", align=4),
                               Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch")), live_rows)
    callable_ = _ScoredDecodeIndexLive(launch) if live_rows else launch
    return compile_program(callable_, name="scored_index_topk", operands=operands,
                           scalars=tuple(Scalar(x) for x in ("rows", "table_width", "table_stride", "page_stride", "page_offset"))
                               + ((Scalar("admitted_pages"),) if mode == "decode" else ()),
                           key=(launch.topk.key(), "scored-logical", mode) + (("live_rows",) if live_rows else ()),
                           geometry={"topk": k, "heads": h, "route": launch.topk.route,
                                     "stream_scorer_ctas": int(launch.topk.layout.stream_scorer_ctas),
                                     "supertile_tokens": int(launch.topk.layout.supertile_tokens),
                                     "tile_logits_bytes": int(launch.topk.layout.tile_logits_elements) * 4,
                                     "device_live_width": launch.topk.route == "paged_tiled",
                                     **({"live_rows": True} if live_rows else {}),
                                     **({"admitted_tile": {"prefix_bytes": launch.topk.layout.tile_logits_offset_bytes,
                                         "page_rows": 64, "tile_rows": 32, "tile_columns": 512,
                                         "element_bytes": 4, "capacity_rows": int(max_rows),
                                         "capacity_pages": int(max_pages)}} if mode == "decode" else {})},
                           scratch={"scratch": lambda rows: launch.topk.layout.nbytes}, doc=compile_scored_index_topk_aot.__doc__)


def compile_dsa_candidate_merge_aot(*, topk: int, unit_rows: int = 64, live_rows: bool = False):
    """Merge disjoint shards' candidates: scores f32 and indices i32 [R,2K]
    (GPU0 first, GPU1 second), each K run already in total score order;
    out_scores/out_indices [R,K] in total score
    order; compact table [R,stride], local_slots [R,K] in ascending logical
    order (-1 padded), local_lengths [R]. Scalars: rows, table_stride, rank.
    unit_rows is 64 index records (including GLM Flash pools and V4 C4).
    With ``live_rows=True``, appends ``live_rows_ptr`` so padded CTAs
    ``row >= *live_rows_ptr`` exit early without reading inputs or writing
    outputs.
    """
    if topk not in (512, 1024, 2048) or unit_rows != 64:
        raise ValueError("topk=512|1024|2048 and unit_rows=64 required")
    launch = _CandidateMerge(topk, unit_rows)
    operands = with_live_rows((Operand("scores", torch.float32, f"[rows,{2*topk}]", align=4),
                               Operand("indices", torch.int32, f"[rows,{2*topk}]", align=4),
                               Operand("out_scores", torch.float32, f"[rows,{topk}]", "out", align=4),
                               Operand("out_indices", torch.int32, f"[rows,{topk}]", "out", align=4),
                               Operand("table", torch.int32, "[rows,table_stride]", align=4),
                               Operand("local_slots", torch.int32, f"[rows,{topk}]", "out", align=4),
                               Operand("local_lengths", torch.int32, "[rows]", "out", align=4)), live_rows)
    callable_ = _CandidateMergeLive(launch) if live_rows else launch
    return compile_program(callable_, name="dsa_candidate_merge", operands=operands,
                           scalars=(Scalar("rows"), Scalar("table_stride"), Scalar("rank")),
                           key=(topk, unit_rows) + (("live_rows",) if live_rows else ()),
                           geometry={"topk": topk, "unit_rows": unit_rows,
                                     **({"live_rows": True} if live_rows else {})},
                           doc=compile_dsa_candidate_merge_aot.__doc__)


class _CandidateMerge:
    def __init__(self, k, unit_rows):
        self.k, self.unit_rows = int(k), int(unit_rows)

    @cute.jit
    def _launch(self, scores: cute.Pointer, indices: cute.Pointer,
                out_scores: cute.Pointer, out_indices: cute.Pointer,
                table: cute.Pointer, local_slots: cute.Pointer, local_lengths: cute.Pointer,
                rows: Int32, table_stride: Int32, rank: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(scores, indices, out_scores, out_indices, table, local_slots,
                        local_lengths, table_stride, rank).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(scores, indices, out_scores, out_indices, table, local_slots,
                        local_lengths, table_stride, rank, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, scores: cute.Pointer, indices: cute.Pointer,
                 out_scores: cute.Pointer, out_indices: cute.Pointer,
                 table: cute.Pointer, local_slots: cute.Pointer, local_lengths: cute.Pointer,
                 rows: Int32, table_stride: Int32, rank: Int32, stream: cuda.CUstream):
        self._launch(scores, indices, out_scores, out_indices, table, local_slots,
                     local_lengths, rows, table_stride, rank, stream)

    @cute.kernel
    def kernel(self, scores: cute.Pointer, indices: cute.Pointer,
               out_scores: cute.Pointer, out_indices: cute.Pointer,
               table: cute.Pointer, local_slots: cute.Pointer, local_lengths: cute.Pointer,
               table_stride: Int32, rank: Int32,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        smem = utils.SmemAllocator()
        sv = smem.allocate_tensor(Float32, cute.make_layout((self.k,)), 16)
        si = smem.allocate_tensor(Int32, cute.make_layout((self.k,)), 16)
        # A + reverse(B) is bitonic in the full (score, logical index) order.
        # Its first compare-exchange retains exactly the global best K pairs.
        for slot in cutlass.range_constexpr(self.k//256):
            i = tid + Int32(slot*256)
            a = row*Int64(2*self.k) + Int64(i)
            b = row*Int64(2*self.k) + Int64(2*self.k-1) - Int64(i)
            ai, av = Int32(indices[a]), Float32(scores[a])
            bi, bv = Int32(indices[b]), Float32(scores[b])
            si[i], sv[i] = bi, bv
            if _pair_before(av, ai, bv, bi):
                si[i], sv[i] = ai, av
        cute.arch.sync_threads()
        _sort_pairs(sv, si, self.k, True, True)
        picked = cute.make_rmem_tensor((self.k//256,), Int32)
        for slot in cutlass.range_constexpr(self.k//256):
            i = tid + Int32(slot*256)
            idx, val = Int32(si[i]), Float32(sv[i])
            out_indices[row*Int64(self.k)+Int64(i)] = idx
            out_scores[row*Int64(self.k)+Int64(i)] = val if idx >= Int32(0) else Float32(float("-inf"))
            if (idx < Int32(0)) or ((idx//Int32(self.unit_rows))%Int32(2) != rank):
                idx = Int32(-1)
            picked[slot] = idx
        cute.arch.sync_threads()
        for slot in cutlass.range_constexpr(self.k//256):
            si[tid+Int32(slot*256)] = picked[slot]
        cute.arch.sync_threads()
        _sort_pairs(sv, si, self.k, False)
        for slot in cutlass.range_constexpr(self.k//256):
            i = tid+Int32(slot*256)
            idx = Int32(si[i])
            physical = Int32(-1)
            if idx >= Int32(0):
                page = Int32(table[row*Int64(table_stride)+Int64(idx//Int32(self.unit_rows*2))])
                physical = page*Int32(self.unit_rows)+idx%Int32(self.unit_rows)
            local_slots[row*Int64(self.k)+Int64(i)] = physical
            if (i == Int32(0)) and (idx < Int32(0)):
                local_lengths[row] = Int32(0)
            if idx >= Int32(0):
                if i == Int32(self.k-1):
                    local_lengths[row] = Int32(self.k)
                elif Int32(si[i+Int32(1)]) < Int32(0):
                    local_lengths[row] = i+Int32(1)


class _CandidateMergeLive:
    def __init__(self, launch: _CandidateMerge):
        self.launch = launch

    @cute.jit
    def __call__(self, scores: cute.Pointer, indices: cute.Pointer,
                 out_scores: cute.Pointer, out_indices: cute.Pointer,
                 table: cute.Pointer, local_slots: cute.Pointer, local_lengths: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, table_stride: Int32, rank: Int32,
                 stream: cuda.CUstream):
        self.launch._launch(scores, indices, out_scores, out_indices, table, local_slots,
                            local_lengths, rows, table_stride, rank, stream,
                            live_rows_ptr=live_rows_ptr)


class _Combine:
    def __init__(self, heads: int, sink: bool):
        self.heads, self.sink = int(heads), bool(sink)

    @cute.jit
    def _launch(self, o0: cute.Pointer, l0: cute.Pointer, o1: cute.Pointer,
                l1: cute.Pointer, sink: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(o0, l0, o1, l1, sink, out).launch(
                grid=(rows, self.heads, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(o0, l0, o1, l1, sink, out, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, o0: cute.Pointer, l0: cute.Pointer, o1: cute.Pointer,
                 l1: cute.Pointer, sink: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(o0, l0, o1, l1, sink, out, rows, stream)

    @cute.kernel
    def kernel(self, o0: cute.Pointer, l0: cute.Pointer, o1: cute.Pointer,
               l1: cute.Pointer, sink: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        lh = Int64(row) * Int64(self.heads) + Int64(head)
        a, b = Float32(l0[lh]), Float32(l1[lh])
        m = cute.math.max(a, b)
        if cutlass.const_expr(self.sink):
            m = cute.math.max(m, Float32(sink[head]) * Float32(LOG2_E))
        wa, wb, ws = Float32(0), Float32(0), Float32(0)
        if a > Float32(float("-inf")):
            wa = cute.math.exp2(a - m, fastmath=True)
        if b > Float32(float("-inf")):
            wb = cute.math.exp2(b - m, fastmath=True)
        if cutlass.const_expr(self.sink):
            s = Float32(sink[head]) * Float32(LOG2_E)
            if s > Float32(float("-inf")):
                ws = cute.math.exp2(s - m, fastmath=True)
        denom = wa + wb + ws
        for i in cutlass.range_constexpr(2):
            off = lh * Int64(512) + Int64(tid + Int32(i * 256))
            v = Float32(0)
            # Do not read undefined/poisoned partials for empty shards.
            if wa > Float32(0):
                v += wa * Float32(o0[off])
            if wb > Float32(0):
                v += wb * Float32(o1[off])
            if denom > Float32(0):
                v = v / denom
            out[off] = v.to(cutlass.BFloat16)


class _CombineLive:
    def __init__(self, launch: _Combine):
        self.launch = launch

    @cute.jit
    def __call__(self, o0: cute.Pointer, l0: cute.Pointer, o1: cute.Pointer,
                 l1: cute.Pointer, sink: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.launch._launch(o0, l0, o1, l1, sink, out, rows, stream,
                            live_rows_ptr=live_rows_ptr)


def compile_lse_combine2_aot(*, heads: int, has_sink: bool = False, live_rows: bool = False):
    """o0 BF16 [R,H,512], l0 f32 [R,H], o1/l1 same, sink f32 [H]
    (ignored without has_sink), out BF16 [R,H,512]; scalar rows. LSE base2,
    sink natural-log units. Fixed GPU0 then GPU1 order; both empty -> zero.
    With ``live_rows=True``, appends ``live_rows_ptr`` so padded CTAs
    ``row >= *live_rows_ptr`` exit early without reading inputs or writing
    outputs.
    """
    if heads <= 0:
        raise ValueError("heads must be positive")
    operands = with_live_rows(tuple(Operand(name, dtype, shape, role, align=align) for name, dtype, shape, role, align in (
        ("o0", torch.bfloat16, f"[rows,{heads},512]", "in", 16),
        ("l0", torch.float32, f"[rows,{heads}]", "in", 4),
        ("o1", torch.bfloat16, f"[rows,{heads},512]", "in", 16),
        ("l1", torch.float32, f"[rows,{heads}]", "in", 4),
        ("sink", torch.float32, f"[{heads}]", "in", 4),
        ("out", torch.bfloat16, f"[rows,{heads},512]", "out", 16))), live_rows)
    launch = _Combine(heads, has_sink)
    callable_ = _CombineLive(launch) if live_rows else launch
    return compile_program(callable_, name="lse_combine2", operands=operands,
                           scalars=(Scalar("rows"),),
                           key=(heads, has_sink) + (("live_rows",) if live_rows else ()),
                           geometry={"heads": heads, "has_sink": has_sink,
                                     **({"live_rows": True} if live_rows else {})},
                           doc=compile_lse_combine2_aot.__doc__)


class _Gather:
    def __init__(self, row_bytes: int, page_rows: int, page_bytes: int):
        self.row_bytes, self.page_rows, self.page_bytes = row_bytes, page_rows, page_bytes

    @cute.jit
    def __call__(self, pool: cute.Pointer, table: cute.Pointer, staging: cute.Pointer,
                 rows: Int32, page_stride: Int32, page_offset: Int32, stream: cuda.CUstream):
        pages = (rows + Int32(self.page_rows - 1)) // Int32(self.page_rows)
        self.kernel(pool, table, staging, page_stride, page_offset).launch(
            grid=(pages, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, pool: cute.Pointer, table: cute.Pointer, staging: cute.Pointer,
               page_stride: Int32, page_offset: Int32):
        col = Int64(cute.arch.block_idx()[0])
        page = Int64(table[col])
        logical_page = col * Int64(page_stride) + Int64(page_offset)
        i = Int32(cute.arch.thread_idx()[0])
        if page >= Int64(0):
            src = cute.make_ptr(cutlass.Uint128, Int64(pool.toint()) + page*Int64(self.page_bytes), cute.AddressSpace.gmem, assumed_align=16)
            dst = cute.make_ptr(cutlass.Uint128, Int64(staging.toint()) + logical_page*Int64(self.page_bytes), cute.AddressSpace.gmem, assumed_align=16)
            while i < Int32(self.page_bytes//16):
                cute.arch.store(dst+Int64(i), cute.arch.load(src+Int64(i), cutlass.Uint128))
                i += Int32(256)


_UNIFIED_DECODE_EXTRA_LIVE_CLS = None


def _unified_decode_extra_live_cls():
    """Cached ``UnifiedDecodeKernel`` subclass adding ``live_rows_ptr`` to dual-cache pertok."""
    global _UNIFIED_DECODE_EXTRA_LIVE_CLS
    if _UNIFIED_DECODE_EXTRA_LIVE_CLS is None:
        from b12x.attention._shared.mla.kernel import UnifiedDecodeKernel

        class _UnifiedDecodeExtraLive(UnifiedDecodeKernel):
            @cute.jit
            def call_extra_pertok_live(
                self,
                q_all: cute.Tensor,
                kv_cache_u8: cute.Tensor,
                swa_indices: cute.Tensor,
                mid_out: cute.Tensor,
                mid_lse: cute.Tensor,
                sm_scale_log2: Float32,
                latent_scale: Float32,
                topk_length: cute.Tensor,
                stride_kv_block: Int64,
                extra_kv_cache_u8: cute.Tensor,
                extra_indices: cute.Tensor,
                extra_topk_length: cute.Tensor,
                num_main_chunks: Int32,
                stride_extra_kv_block: Int64,
                num_tokens: Int32,
                stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer,
            ):
                self.kernel_extra_pertok_live(
                    q_all,
                    kv_cache_u8,
                    swa_indices,
                    mid_out,
                    mid_lse,
                    sm_scale_log2,
                    latent_scale,
                    topk_length,
                    stride_kv_block,
                    extra_kv_cache_u8,
                    extra_indices,
                    extra_topk_length,
                    num_main_chunks,
                    stride_extra_kv_block,
                    num_tokens,
                    live_rows_ptr,
                ).launch(
                    grid=(num_tokens, self.h_blocks, self.num_splits),
                    block=[self.block_threads, 1, 1],
                    min_blocks_per_mp=1,
                    stream=stream,
                )

            @cute.kernel
            def kernel_extra_pertok_live(
                self,
                q_all: cute.Tensor,
                kv_cache_u8: cute.Tensor,
                swa_indices: cute.Tensor,
                mid_out: cute.Tensor,
                mid_lse: cute.Tensor,
                sm_scale_log2: Float32,
                latent_scale: Float32,
                topk_length: cute.Tensor,
                stride_kv_block: Int64,
                extra_kv_cache_u8: cute.Tensor,
                extra_indices: cute.Tensor,
                extra_topk_length: cute.Tensor,
                num_main_chunks: Int32,
                stride_extra_kv_block: Int64,
                num_tokens: Int32,
                live_rows_ptr: cute.Pointer,
            ):
                self._kernel_body(
                    q_all,
                    kv_cache_u8,
                    swa_indices,
                    mid_out,
                    mid_lse,
                    sm_scale_log2,
                    latent_scale,
                    Int32(0),
                    stride_kv_block,
                    extra_kv_cache_u8,
                    extra_indices,
                    Int32(0),
                    num_main_chunks,
                    stride_extra_kv_block,
                    topk_length,
                    extra_topk_length,
                    has_extra=True,
                    per_token_len=True,
                    live_rows_cap=num_tokens,
                    live_rows_ptr=live_rows_ptr,
                )

        _UNIFIED_DECODE_EXTRA_LIVE_CLS = _UnifiedDecodeExtraLive
    return _UNIFIED_DECODE_EXTRA_LIVE_CLS


class _PartialMerge:
    def __init__(self, heads: int, splits: int):
        self.heads, self.splits = heads, splits

    @cute.jit
    def _launch(self, partial: cute.Tensor, partial_lse: cute.Tensor,
                out: cute.Pointer, lse: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial, partial_lse, out, lse).launch(
                grid=(rows, self.heads, 1), block=(128, 1, 1), stream=stream)
        else:
            self.kernel(partial, partial_lse, out, lse, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, partial: cute.Tensor, partial_lse: cute.Tensor,
                 out: cute.Pointer, lse: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(partial, partial_lse, out, lse, rows, stream)

    @cute.kernel
    def kernel(self, partial: cute.Tensor, partial_lse: cute.Tensor,
               out: cute.Pointer, lse: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        weights = cute.make_rmem_tensor((self.splits,), Float32)
        m = Float32(float("-inf"))
        for s in cutlass.range_constexpr(self.splits):
            weights[s] = Float32(partial_lse[row, head, s])
            m = cute.math.max(m, weights[s])
        d = Float32(0)
        for s in cutlass.range_constexpr(self.splits):
            w = Float32(0)
            if weights[s] > Float32(float("-inf")):
                w = cute.math.exp2(weights[s] - m, fastmath=True)
            weights[s] = w
            d += w
        inv = Float32(0)
        if d > Float32(0):
            inv = cute.arch.rcp_approx(d)
        for s in cutlass.range_constexpr(self.splits):
            weights[s] *= inv
        for part in cutlass.range_constexpr(4):
            dim = tid + Int32(part * 128)
            value = Float32(0)
            for s in cutlass.range_constexpr(self.splits):
                # An empty split may leave its output storage poisoned.
                if weights[s] > Float32(0):
                    value += weights[s] * Float32(partial[row, head, s, dim])
            out[(Int64(row) * Int64(self.heads) + Int64(head)) * Int64(512) + Int64(dim)] = value.to(cutlass.BFloat16)
        if tid == Int32(0):
            if d > Float32(0):
                m += cute.math.log2(d, fastmath=True)
            lse[Int64(row) * Int64(self.heads) + Int64(head)] = m

def sparse_mla_partial_split_plan(g=GLM53, *, max_rows: int, head_count: int, sm_count: int) -> int:
    """Load-time per-device numerics/launch choice; never a live-request policy."""
    from b12x.attention._shared.mla.kernel import plan_unified_decode_splits
    from ._common import DSV4Geometry
    from .glm_sparse_mla import _topk
    width = 128 + g.index_topk if isinstance(g, DSV4Geometry) else _topk(g)
    return plan_unified_decode_splits(topk=width, max_chunks=(width+63)//64,
                                     num_tokens=max_rows, h_blocks=head_count//16,
                                     sm_count=sm_count)[1]


class _Partial:
    def __init__(self, g, max_rows: int, begin: int, heads: int, num_splits: int | None, precision: str,
                 kv_cache: str = "fp8", live_rows: bool = False):
        from b12x.attention._shared.mla.kernel import UnifiedDecodeKernel, plan_unified_decode_splits
        from b12x.attention._shared.mla.smem import make_smem_layout
        from ._common import DSV4Geometry
        from .glm_sparse_mla import _traits, _topk, _kv_layout
        from b12x.attention._shared.kv_int_quant import (
            KV_BMS_SEAL_ROWS,
            mla_bms_page_layout,
            mla_kv_cache_tag,
        )
        from .dsv4_sparse_mla import _traits as v4_traits
        self.v4 = isinstance(g, DSV4Geometry)
        self.begin, self.heads, self.total_heads = begin, heads, g.heads
        self.qk = 512 if self.v4 else g.latent_dim
        self.topk = 128 if self.v4 else _topk(g)
        self.extra_topk = g.index_topk if self.v4 else 0
        self.page_rows = 256 if self.v4 else g.page_rows
        if self.v4 and kv_cache != "fp8":
            raise ValueError("DeepSeek V4 ContextSplit uses its fixed native cache")
        kv_layout = None if self.v4 else _kv_layout(g, kv_cache)
        self.kv_tag = "fp8" if self.v4 else mla_kv_cache_tag(kv_layout)
        self.is_bms = (not self.v4) and kv_layout.content_fmt == "i4m"
        native_fp8 = self.v4 or kv_layout.content_fmt == "fp8"
        self.record_bytes = 584 if self.v4 else kv_layout.record_bytes
        if self.v4:
            self.page_bytes = 149760
        elif self.is_bms:
            if self.page_rows != KV_BMS_SEAL_ROWS:
                raise ValueError(
                    f"MLA BMS partial reader requires page_rows == {KV_BMS_SEAL_ROWS}, got {self.page_rows}"
                )
            self.page_bytes = mla_bms_page_layout(kv_layout, page_rows=self.page_rows).page_stride_bytes
        else:
            self.page_bytes = self.page_rows * self.record_bytes
        self.extra_page_bytes = 37440 if self.v4 else 0
        self.scale = (512 ** -0.5) if self.v4 else g.softmax_scale
        traits = v4_traits() if self.v4 else _traits(g, kv_cache)
        if self.is_bms:
            from b12x.attention._shared.mla.traits import with_int_decode_record_ring
            traits = with_int_decode_record_ring(traits)
        if native_fp8 and precision == "bf16":
            from b12x.attention._shared.mla.traits import with_bf16_attention
            traits = replace(with_bf16_attention(traits), q_nope_stride=traits.d_nope + 8)
        hpb = traits.hpb
        if heads % hpb:
            raise ValueError(f"head_count must be divisible by {hpb}")
        width = self.topk + self.extra_topk
        _, self.splits, chunks = plan_unified_decode_splits(
            topk=width, max_chunks=(width + 63) // 64, num_tokens=max_rows,
            h_blocks=heads // hpb, forced_num_splits=num_splits,
            sm_count=(None if num_splits is not None else
                      torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count))
        # In the ML4 RoPE three-chunk recipe, at least one split per rank
        # is typically empty and active splits can fill the next record tile.
        medium_rope = (native_fp8 and precision == "bf16" and not self.v4 and traits.d_rope == 64
                       and g.qk_head_dim == 128 and chunks == 3)
        if native_fp8 and precision == "bf16":
            from b12x.attention._shared.mla.traits import with_bf16_attention
            # Same producers as full decode, using this shard's frozen split
            # length. The local slot indices, split boundaries and merge stay local.
            ring = medium_rope or (not self.v4 and chunks >= (4 if traits.d_rope else 3))
            q_stride = traits.d_nope + 8
            if self.v4:
                q_stride += traits.d_rope
            elif ring and traits.d_rope:
                q_stride -= 192
            traits = replace(with_bf16_attention(traits), q_nope_stride=q_stride,
                             packed_bf16_decode=self.v4, glm_record_ring=ring)
        n, s = heads, self.splits
        decode_cls = _unified_decode_extra_live_cls() if (self.v4 and live_rows) else UnifiedDecodeKernel
        self.decode = decode_cls(
            traits, make_smem_layout(traits), self.page_rows, chunks,
            h_blocks=n // hpb, num_splits=s, num_heads=n, q_head_dim=self.qk,
            topk=self.topk, extra_topk=self.extra_topk,
            q_stride=(g.heads * self.qk, self.qk, 1), swa_indices_stride0=self.topk,
            extra_indices_stride0=self.extra_topk if self.v4 else self.topk,
            mid_out_stride=(n*s*512, s*512, 512, 1), mid_lse_stride=(n*s, s, 1),
            has_extra=self.v4, pbs_extra=64 if self.v4 else 1,
            valid_hpb=hpb, head_block_offset=0, per_token_len=True,
            native_glm_h8=False, native_dsv4_h8=False, native_dsv4_h16=False,
            native_dsv41_fp8=False, vector_q=True,
            zero_masked_v=(not self.v4 and (not native_fp8 or precision == "bf16")),
            skip_empty_context_split=medium_rope)
        self.merge = _PartialMerge(n, s)

    def scratch_bytes(self, rows):
        size = max(rows, 1) * self.heads * self.splits
        return (size * 512 * 2 + 1023) // 1024 * 1024 + size * 4

    @cute.jit
    def _launch(self, q: cute.Pointer, cache: cute.Pointer, indices: cute.Pointer,
                lengths: cute.Pointer, extra_cache: cute.Pointer, extra_indices: cute.Pointer,
                extra_lengths: cute.Pointer, out: cute.Pointer, lse: cute.Pointer,
                scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        m, n, s = Int64(rows), self.heads, self.splits
        base = Int64(scratch.toint())
        po = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, base, cute.AddressSpace.gmem, assumed_align=16),
                              cute.make_layout((m,n,s,512), stride=(n*s*512,s*512,512,1)))
        off = (m * Int64(n*s*512*2) + Int64(1023)) // Int64(1024) * Int64(1024)
        pl = cute.make_tensor(cute.make_ptr(Float32, base+off, cute.AddressSpace.gmem, assumed_align=16),
                              cute.make_layout((m,n,s), stride=(n*s,s,1)))
        qt = cute.make_tensor(q + Int64(self.begin*self.qk),
                              cute.make_layout((m,n,self.qk), stride=(self.total_heads*self.qk,self.qk,1)))
        kv = cute.make_tensor(cache, cute.make_layout((1,)))
        ix = cute.make_tensor(indices, cute.make_layout((m,self.topk), stride=(self.topk,1)))
        ln = cute.make_tensor(lengths, cute.make_layout((m,)))
        scale = Float32(self.scale * LOG2_E)
        if cutlass.const_expr(self.v4):
            if cutlass.const_expr(live_rows_ptr is None):
                self.decode.call_extra_pertok(qt, kv, ix, po, pl, scale, Float32(1), ln,
                    Int64(self.page_bytes),
                    cute.make_tensor(extra_cache, cute.make_layout((1,))),
                    cute.make_tensor(extra_indices, cute.make_layout((m,self.extra_topk), stride=(self.extra_topk,1))),
                    cute.make_tensor(extra_lengths, cute.make_layout((m,))),
                    Int32(2), Int64(self.extra_page_bytes), rows, stream)
            else:
                self.decode.call_extra_pertok_live(qt, kv, ix, po, pl, scale, Float32(1), ln,
                    Int64(self.page_bytes),
                    cute.make_tensor(extra_cache, cute.make_layout((1,))),
                    cute.make_tensor(extra_indices, cute.make_layout((m,self.extra_topk), stride=(self.extra_topk,1))),
                    cute.make_tensor(extra_lengths, cute.make_layout((m,))),
                    Int32(2), Int64(self.extra_page_bytes), rows, stream, live_rows_ptr)
        else:
            if cutlass.const_expr(live_rows_ptr is None):
                self.decode.call_pertok(qt, kv, ix, po, pl, scale, Float32(1), ln,
                                       Int64(self.page_bytes), rows, stream)
            else:
                self.decode.call_pertok(qt, kv, ix, po, pl, scale, Float32(1), ln,
                                       Int64(self.page_bytes), rows, stream,
                                       live_rows_ptr=live_rows_ptr)
        self.merge._launch(po, pl, out, lse, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, indices: cute.Pointer,
                 lengths: cute.Pointer, extra_cache: cute.Pointer, extra_indices: cute.Pointer,
                 extra_lengths: cute.Pointer, out: cute.Pointer, lse: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(q, cache, indices, lengths, extra_cache, extra_indices,
                     extra_lengths, out, lse, scratch, rows, stream)


class _PartialLive:
    def __init__(self, launch: _Partial):
        self.launch = launch

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, indices: cute.Pointer,
                 lengths: cute.Pointer, extra_cache: cute.Pointer, extra_indices: cute.Pointer,
                 extra_lengths: cute.Pointer, out: cute.Pointer, lse: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.launch._launch(q, cache, indices, lengths, extra_cache, extra_indices,
                            extra_lengths, out, lse, scratch, rows, stream,
                            live_rows_ptr=live_rows_ptr)


def compile_sparse_mla_partial_aot(g=GLM53, *, max_rows: int, head_begin: int = 0,
                                   head_count: int | None = None, num_splits: int | None = None,
                                   precision: str = "fp8", kv_cache: str = "fp8",
                                   live_rows: bool = False):
    """Normalized partial + base2 LSE, no sink. ABI: q BF16 [R,H,D],
    cache u8 [P,page_bytes], indices i32 [R,K], lengths i32 [R], extra_cache,
    extra_indices, extra_lengths (ignored for GLM), out BF16 [R,N,512],
    lse f32 [R,N], scratch u8; scalar rows. [head_begin,head_begin+N) reads
    the full query row and emits compact outputs. V4 main is its 128-window
    list (256 records/page), extra is C4 (64 records/page, K=512/1024).
    Empty lists produce zero output and -inf LSE. Caller supplies shard slots.
    Export explicit num_splits variants for each supported device, choose once
    at load via sparse_mla_partial_split_plan; never choose by live rows.
    kv_cache selects the K1 physical record for GLM-family targets. precision
    selects the native FP8 record's compute mode; BF16/int records always
    use their K2 BF16 reader. V4 retains its fixed native cache.
    With ``live_rows=True``, appends ``live_rows_ptr`` so padded CTAs
    ``row >= *live_rows_ptr`` exit early without reading inputs or writing
    outputs.
    """
    head_count = g.heads - head_begin if head_count is None else int(head_count)
    if max_rows <= 0 or head_begin < 0 or head_count <= 0 or head_begin + head_count > g.heads:
        raise ValueError("positive capacity and an in-bounds head range required")
    if num_splits is not None and num_splits <= 0:
        raise ValueError("num_splits must be positive")
    if precision not in ("fp8", "bf16"):
        raise ValueError("precision must be 'fp8' or 'bf16'")
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")
    launch = _Partial(g, int(max_rows), int(head_begin), head_count, num_splits, precision, kv_cache,
                      live_rows=live_rows)
    operands = with_live_rows((Operand("q", torch.bfloat16, f"[rows,{g.heads},{launch.qk}]"),
                Operand("cache", torch.uint8, f"[pages,{launch.page_bytes}]"),
                Operand("indices", torch.int32, f"[rows,{launch.topk}]", align=4),
                Operand("lengths", torch.int32, "[rows]", align=4),
                Operand("extra_cache", torch.uint8, "[pages_c,37440]"),
                Operand("extra_indices", torch.int32, f"[rows,{launch.extra_topk}]", align=4),
                Operand("extra_lengths", torch.int32, "[rows]", align=4),
                Operand("out", torch.bfloat16, f"[rows,{head_count},512]", "out"),
                Operand("lse", torch.float32, f"[rows,{head_count}]", "out", align=4),
                Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch")), live_rows)
    callable_ = _PartialLive(launch) if live_rows else launch
    from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION
    from b12x.attention._shared.mla.bms import MLA_BMS_HEADER_BYTES

    return compile_program(callable_, name="sparse_mla_partial", operands=operands,
                           scalars=(Scalar("rows"),),
                           key=(g.heads, launch.qk, launch.topk, launch.extra_topk,
                                head_begin, head_count, max_rows, launch.splits, launch.record_bytes,
                                # The softmax scale is a geometry fact (GLM's 256^-0.5, Mistral Large 4's
                                # 128^-0.5 at the same record): two scales are two programs.
                                float(launch.scale)) + (("bf16",) if precision == "bf16" and launch.kv_tag == "fp8" else ())
                               + (("kv_cache", launch.kv_tag) if launch.kv_tag != "fp8" else ())
                               + (("live_rows",) if live_rows else ()),
                           geometry={"heads": g.heads, "head_begin": head_begin, "head_count": head_count,
                                     "record_bytes": launch.record_bytes, "num_splits": launch.splits,
                                     **({"attention_precision": "bf16"} if precision == "bf16" or launch.kv_tag != "fp8" else {}),
                                     **({"kv_cache": launch.kv_tag, "page_bytes": launch.page_bytes}
                                        if launch.kv_tag != "fp8" else {}),
                                     **({"page_stride_bytes": launch.page_bytes,
                                         "header_bytes": MLA_BMS_HEADER_BYTES,
                                         "bms_version": KV_BMS_PAGE_VERSION,
                                         "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                                         "page_rows": launch.page_rows}
                                        if launch.is_bms else {}),
                                     **({"live_rows": True} if live_rows else {})},
                           scratch={"scratch": launch.scratch_bytes}, doc=compile_sparse_mla_partial_aot.__doc__)


def compile_paged_staging_gather_aot(*, row_bytes: int, page_rows: int, page_bytes: int | None = None,
                                     live_rows: bool = False):
    """Byte copy: pool u8 [P,page_bytes], compact table i32 [ceil(rows/page_rows)],
    staging u8 [logical_pages,page_bytes]. Scalars rows (local live rows),
    page_stride, page_offset: (2,rank) interleaves shards, (1,0) full gather.
    Copies whole pages including footer scales/padding and the allocated tail
    page: V4 and indexer use planar page payload + scales, GLM uses records.
    No conversion; 64-bit pool/staging offsets; caller allocates full pages.
    """
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")
    if live_rows:
        raise ValueError("live_rows is not supported for prefill/history paged_staging_gather")
    page_bytes = page_rows * row_bytes if page_bytes is None else int(page_bytes)
    if min(row_bytes, page_rows) <= 0 or page_bytes < page_rows * row_bytes or page_bytes % 16:
        raise ValueError("positive geometry and a sufficient 16-byte-aligned page stride required")
    operands = (Operand("pool", torch.uint8, f"[pages,{page_bytes}]"),
                Operand("table", torch.int32, "[pages_local]", align=4),
                Operand("staging", torch.uint8, f"[pages_logical,{page_bytes}]", "out"))
    return compile_program(_Gather(row_bytes, page_rows, page_bytes), name="paged_staging_gather",
                           operands=operands, scalars=(Scalar("rows"), Scalar("page_stride"), Scalar("page_offset")),
                           key=(row_bytes, page_rows, page_bytes),
                           geometry={"row_bytes": row_bytes, "page_rows": page_rows, "page_bytes": page_bytes},
                           doc=compile_paged_staging_gather_aot.__doc__)


def compile_mla_paged_staging_gather_aot(*, kv_cache: str, rope_dim: int = 64,
                                         page_rows: int = 64, live_rows: bool = False):
    """Gather complete K1 MLA records without conversion or metadata loss.

    Use the same raw page-copy program and ABI as the native gather. All
    widths come from the frozen layout, including padding. This entry point
    is for MLA record pages, not native planar indexer or DeepSeek pages.
    """
    from b12x.attention._shared.kv_int_quant import (
        KV_BMS_SEAL_ROWS,
        mla_bms_page_layout,
        parse_mla_kv_cache,
    )

    if isinstance(kv_cache, str) and "i4mr" in kv_cache:
        raise ValueError(
            f"rotated BMS KV format {kv_cache!r} (+RHT_128) is not supported for MLA"
        )
    layout = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    if layout.content_fmt == "i4m":
        if int(page_rows) != KV_BMS_SEAL_ROWS:
            raise ValueError(
                f"MLA BMS staging gather requires page_rows == {KV_BMS_SEAL_ROWS}, got {page_rows}"
            )
        page_bytes = mla_bms_page_layout(layout, page_rows=page_rows).page_stride_bytes
    else:
        page_bytes = None
    return compile_paged_staging_gather_aot(row_bytes=layout.record_bytes,
                                           page_rows=page_rows, page_bytes=page_bytes, live_rows=live_rows)
