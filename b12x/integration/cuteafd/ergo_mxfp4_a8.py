"""Ergo W4A8 TP expert partials on SM120/121: MXFP8 activations x checkpoint MXFP4 weights.

The opt-in A8 sibling of ``ergo_mxfp4`` (W4A4), with the same operands, scalars, row
map, route prep, bucketed tile regimes and partial writers. Only the activation
numerics differ:

- Expert input: MXFP8 K32 rows. FP8 wire input is used as it arrives (the coordinator's
  wire rows, E4M3 + UE8M0, are copied without any re-quantization); BF16 input
  (RTX onboarding) is quantized with the wire's own rule (``mxfp8_rows``: UE8M0
  ``pow2_ceil(max(amax, 1e-4) / 448)`` per 32, E4M3 RN satfinite), so a row that
  crosses the wire and one that does not reach the GEMM with the same bits.
- ReLU^2 intermediate: ``bf16(relu(bf16(acc))^2)`` as in A4, then MXFP8 per 32
  columns: UE8M0 ``pow2_ceil(max(amax, 448 * 2^-126) / 448)``, E4M3 RN satfinite.
- Both GEMMs run block-scaled ``kind::mxf8f6f4`` m16n8k32 E4M3 x E2M1 MMAs
  (``mxfp8_mma_m16n8k32_f32_e2m1``); the packed weights are spread to QMMA byte
  containers in registers (``e2m1x8_to_qmma_e2m1x8``). FP32 accumulation.

Weights stay MXFP4 in their checkpoint layout. A row's partial is computed by the same
per-route code path at every row extent, so spec == decode bit invariance holds as in A4.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64, const_expr

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred_l2hint,
    create_l2_evict_first_policy,
    div_rn_f32,
    e2m1x8_to_qmma_e2m1x8,
    ld_global_nc_u8,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_u8,
    ld_shared_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    mxfp8_mma_m16n8k32_f32_e2m1,
    pow2_ceil_ue8m0,
    shared_ptr_to_u32,
    st_global_u8,
    st_global_u32,
    st_global_v4_u32,
    st_shared_i32,
    st_shared_u8,
    st_shared_u16,
    st_shared_u32,
    st_shared_v4_u32,
    weight_stream_policy,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from b12x.moe._shared.kernels.w4a16.expert_partial import PartialWriter
from ._common import Operand, Scalar, compile_program
from ._fp8_moe_kernels import META_HEAD
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .ergo_mxfp4 import (
    CHUNK_ROWS,
    EXPERTS,
    HIDDEN,
    MAX_ROWS,
    PARTIAL_FORMATS,
    SEGMENT_MAX_ROWS,
    TILE_ROWS,
    TOPK,
    ErgoMxfp4Partials,
    _aligned,
    _ceil,
    _cvt_f32x2_to_e4m3x2,
    _ErgoMxfp4PartialsLive,
    _ErgoPrep,
    _ErgoPrepLive,
    _ld_global_nc_i64,
    _size,
    _tiles,
    _TiledMxfp4Projection,
)
from .pointwise import _view

E4M3_MAX = 448.0
WIRE_AMAX_FLOOR = 1e-4


def _regions_a8(rows, width):
    """Scratch regions: meta, compact ids, pair indices, MXFP8 input rows and scales,
    MXFP8 intermediate rows and scales (A4 halves both activation planes)."""
    pairs = rows * TOPK
    groups = min(pairs, EXPERTS)
    tiles = groups + (pairs - groups) // TILE_ROWS
    return ((META_HEAD + 3 * EXPERTS) * 4 + tiles * 4, pairs * 4, pairs * 4,
            rows * HIDDEN, rows * (HIDDEN // 32),
            pairs * width, pairs * (width // 32))


def ergo_mxfp4_a8_scratch_bytes(rows: int, width: int) -> int:
    return sum(_size(n) for n in _regions_a8(rows, width))


@cute.jit
def _e4m3_row_scale(amax: Float32):
    """Intermediate rule: UE8M0 pow2_ceil(max(amax, 448 * 2^-126) / 448)."""
    return pow2_ceil_ue8m0(div_rn_f32(cutlass.max(amax, Float32(E4M3_MAX * 2.0 ** -126)), Float32(E4M3_MAX)))


class _TiledMxfp4A8Projection(_TiledMxfp4Projection):
    """``_TiledMxfp4Projection`` with an E4M3 A operand (K bytes per row) and K32
    E4M3 x E2M1 block-scaled MMAs. Weights, their scales, A scales, tile/bucket
    walk and the partial-writer epilogue are unchanged; the up epilogue writes
    MXFP8 instead of E2M1."""

    def __init__(self, **kw):
        super().__init__(**kw)
        if self.warp_cols < 32 or self.k_block < 128 or self.k_block % 128:
            raise ValueError("A8 projections need >= 32 warp columns and a 128-multiple K block")
        if self.preload_scales:
            raise ValueError("A8 projections load scales per stage (K32 tails need byte loads)")
        self.a_row_bytes = self.k_block
        self.a_chunks = self.a_row_bytes // 16
        self.tile_bytes = self.tile_m * self.a_row_bytes
        self.sfa_off = self.tile_bytes + self.weight_bytes
        self.sfb_off = self.sfa_off + self.sfa_bytes
        self.stage_bytes = _size(self.sfb_off + self.sfb_bytes)
        if self.up:
            epi_bytes = _size(self.tile_m * self.tile_n + self.tile_m * (self.tile_n // 32))
        else:
            from .ergo_mxfp4 import _compute_epi_bytes
            epi_bytes = _compute_epi_bytes(False, self.tile_m, self.tile_n, self.warp_cols, self.writer.format)
        self.ring_bytes = max(self.stages * self.stage_bytes, epi_bytes)
        pair_bytes = 0 if self.up else (8 if self.row_addresses else 4) * self.tile_m
        smem = self.ring_bytes + self.sfb_slab_bytes + pair_bytes
        if smem > 99 * 1024:
            raise ValueError(f"A8 projection shared memory {smem} exceeds 99 KiB")

    @cute.jit
    def _swizzle_a(self, row: Int32) -> Int32:
        return row & Int32(7)

    @cute.jit
    def _load_stage(self, block: Int32, ring: Int32, a_src: cute.Tensor, as_src: Int64,
                    w_base: Int64, ws_base: Int64, live_cols: Int32, ws_aligned: Int32,
                    l2_policy: Uint64, tidx: Int32):
        stage = ring + (block % Int32(self.stages)) * Int32(self.stage_bytes)
        iters_a = _ceil(self.tile_m * self.a_chunks, self.threads)
        for q in cutlass.range_constexpr(iters_a):
            idx = tidx + Int32(q * self.threads)
            row = idx // Int32(self.a_chunks)
            piece = idx % Int32(self.a_chunks)
            if const_expr((self.tile_m * self.a_chunks) % self.threads == 0) or row < Int32(self.tile_m):
                dst = stage + row * Int32(self.a_row_bytes) + (piece ^ self._swizzle_a(row)) * Int32(16)
                if a_src[q] >= Int64(0):
                    if const_expr(self.k % self.k_block == 0):
                        cp_async4_shared_global(dst, a_src[q] + Int64(block) * Int64(self.a_row_bytes))
                    else:
                        if block * Int32(self.a_row_bytes) + piece * Int32(16) < Int32(self.k):
                            cp_async4_shared_global(dst, a_src[q] + Int64(block) * Int64(self.a_row_bytes))
                        else:
                            st_shared_v4_u32(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        iters_w = _ceil(self.tile_n * self.chunks, self.threads)
        for q in cutlass.range_constexpr(iters_w):
            idx = tidx + Int32(q * self.threads)
            row = idx // Int32(self.chunks)
            piece = idx % Int32(self.chunks)
            if const_expr((self.tile_n * self.chunks) % self.threads == 0) or row < Int32(self.tile_n):
                dst = stage + Int32(self.tile_bytes) + row * Int32(self.row_bytes) + (
                    piece ^ self._swizzle(row)) * Int32(16)
                valid_n = Int32(1) if const_expr(self.n % self.tile_n == 0) else Int32(row < live_cols)
                valid_k = Int32(1) if const_expr(self.k % self.k_block == 0) else Int32(
                    block * Int32(self.row_bytes) + piece * Int32(16) < Int32(self.k // 2))
                if (valid_n != Int32(0)) & (valid_k != Int32(0)):
                    src = w_base + Int64(row) * Int64(self.k // 2) + Int64(block) * Int64(self.row_bytes) + Int64(
                        piece) * Int64(16)
                    if const_expr(self.use_l2_evict):
                        cp_async4_shared_global_pred_l2hint(dst, src, Int32(1), l2_policy)
                    else:
                        cp_async4_shared_global(dst, src)
                else:
                    st_shared_v4_u32(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        if tidx < Int32(self.tile_m):
            dst = stage + Int32(self.sfa_off) + tidx * Int32(self.s_stride)
            if as_src >= Int64(0):
                self._load_sf_row(dst, as_src, block, True, Int32(1))
            else:
                for wi in cutlass.range_constexpr(self.s_words):
                    st_shared_u32(dst + Int32(wi * 4), Uint32(0))
        if const_expr(not self.preload_up_sfb):
            for q in cutlass.range_constexpr(_ceil(self.tile_n, self.threads)):
                ws_row = tidx + Int32(q * self.threads)
                if const_expr(self.tile_n % self.threads == 0) or ws_row < Int32(self.tile_n):
                    dst = stage + Int32(self.sfb_off) + ws_row * Int32(self.s_stride)
                    if const_expr(self.n % self.tile_n == 0) or ws_row < live_cols:
                        self._load_sf_row(dst, ws_base + Int64(ws_row) * Int64(self.k_groups),
                                          block, self.up, ws_aligned)
                    else:
                        for wi in cutlass.range_constexpr(self.s_words):
                            st_shared_u32(dst + Int32(wi * 4), Uint32(0))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _mma_stage(self, block: Int32, stage: Int32, sfa_slab: Int32, sfb_slab: Int32,
                   acc: cute.Tensor, warp_m: Int32, warp_n: Int32,
                   q: Int32, c: Int32, mat: Int32, mrow: Int32):
        sa = stage
        sw = stage + Int32(self.tile_bytes)
        ssa = stage + Int32(self.sfa_off)
        ssb = stage + Int32(self.sfb_off)
        aswz = self._swizzle_a(mrow)
        shift = (Uint32(c) % Uint32(2)) * Uint32(16)
        for ks in cutlass.range_constexpr(self.k_block // 32):
            k32 = block * Int32(self.s_bytes) + Int32(ks)
            live_k = Int32(1)
            if const_expr(self.k % self.k_block != 0):
                live_k = (k32 < Int32(self.k_groups)).to(Int32)
            if live_k != Int32(0):
                word_off = Int32((ks // 4) * 4)
                apiece = ((Int32(2 * ks) + (mat >> Int32(1))) ^ aswz) * Int32(16)
                sfa = cute.make_rmem_tensor((self.m_tiles,), Uint32)
                a = cute.make_rmem_tensor((4 * self.m_tiles,), Uint32)
                for mt in cutlass.range_constexpr(self.m_tiles):
                    r0 = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + q + Int32(8) * (c & Int32(1))
                    sfa[mt] = ld_shared_u32(ssa + r0 * Int32(self.s_stride) + word_off)
                    arow = warp_m * Int32(self.warp_rows) + Int32(16 * mt) + Int32(8) * (mat & Int32(1)) + mrow
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sa + arow * Int32(self.a_row_bytes) + apiece)
                    a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3] = a0, a1, a2, a3
                for nt in cutlass.range_constexpr(self.n_tiles):
                    col = warp_n * Int32(self.warp_cols) + Int32(8 * nt) + q
                    v0, v1, v2, v3 = ld_shared_v4_u32(
                        sw + col * Int32(self.row_bytes) + ((Int32(ks) ^ self._swizzle(col)) * Int32(16)))
                    lo, hi = v0, v2
                    if c >= Int32(2):
                        lo, hi = v1, v3
                    packed = ((lo >> shift) & Uint32(0xFFFF)) | (((hi >> shift) & Uint32(0xFFFF)) << Uint32(16))
                    b0, b1 = e2m1x8_to_qmma_e2m1x8(packed)
                    if const_expr(self.preload_up_sfb):
                        bsc = ld_shared_u32(sfb_slab + col * Int32(self.k_groups) + (k32 & Int32(-4)))
                    else:
                        bsc = ld_shared_u32(ssb + col * Int32(self.s_stride) + word_off)
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        f = 4 * (self.n_tiles * mt + nt)
                        d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            acc[f], acc[f + 1], acc[f + 2], acc[f + 3],
                            a[4 * mt], a[4 * mt + 1], a[4 * mt + 2], a[4 * mt + 3], b0, b1,
                            sfa[mt], bsc, bid_a=ks % 4, bid_b=ks % 4)
                        acc[f], acc[f + 1], acc[f + 2], acc[f + 3] = d0, d1, d2, d3

    @cute.jit
    def _epilogue_up_a8(self, epi_smem: Int32, acc: cute.Tensor, out: cute.Pointer, out_sf: cute.Pointer,
                        first: Int64, n0: Int32, live: Int32, warp_active, warp_m: Int32, warp_n: Int32,
                        q: Int32, c: Int32, tidx: Int32):
        g_per_row = self.tile_n // 32
        ring_sf = epi_smem + Int32(self.tile_m * self.tile_n)
        if warp_active:
            for mt in cutlass.range_constexpr(self.m_tiles):
                for half in cutlass.range_constexpr(2):
                    r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                    for g32 in cutlass.range_constexpr(self.n_tiles // 4):
                        vals = cute.make_rmem_tensor((8,), Float32)
                        amax = Float32(0.0)
                        for k in cutlass.range_constexpr(4):
                            f = 4 * (self.n_tiles * mt + 4 * g32 + k) + 2 * half
                            v0 = cutlass.max(Float32(BFloat16(acc[f])), Float32(0.0))
                            v0 = Float32(BFloat16(v0 * v0))
                            v1 = cutlass.max(Float32(BFloat16(acc[f + 1])), Float32(0.0))
                            v1 = Float32(BFloat16(v1 * v1))
                            vals[2 * k] = v0
                            vals[2 * k + 1] = v1
                            amax = cutlass.max(amax, v0)
                            amax = cutlass.max(amax, v1)
                        amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1, mask=0xFFFFFFFF))
                        amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=2, mask=0xFFFFFFFF))
                        scale, sf_code = _e4m3_row_scale(amax)
                        col_g = warp_n * Int32(self.warp_cols) + Int32(32 * g32)
                        for k in cutlass.range_constexpr(4):
                            pair16 = _cvt_f32x2_to_e4m3x2(div_rn_f32(vals[2 * k], scale),
                                                          div_rn_f32(vals[2 * k + 1], scale))
                            st_shared_u16(epi_smem + r * Int32(self.tile_n) + col_g + Int32(8 * k) + Int32(2) * c,
                                          pair16)
                        if c == Int32(0):
                            st_shared_u8(ring_sf + r * Int32(g_per_row) + (col_g // Int32(32)), Uint8(sf_code))
        cute.arch.sync_threads()
        chunks_row = self.tile_n // 16
        out_base = Int64(out.toint())
        for it in cutlass.range_constexpr(_ceil(self.tile_m * chunks_row, self.threads)):
            ci = tidx + Int32(it * self.threads)
            row = ci // Int32(chunks_row)
            ch = ci % Int32(chunks_row)
            if row < live and row < Int32(self.tile_m) and (
                    const_expr(self.n % self.tile_n == 0) or n0 + ch * Int32(16) < Int32(self.n)):
                v0, v1, v2, v3 = ld_shared_v4_u32(epi_smem + row * Int32(self.tile_n) + ch * Int32(16))
                grouped = first + Int64(row)
                st_global_v4_u32(out_base + grouped * Int64(self.n) + Int64(n0) + Int64(ch) * Int64(16),
                                 v0, v1, v2, v3)
        sf_base = Int64(out_sf.toint())
        for it in cutlass.range_constexpr(_ceil(self.tile_m * g_per_row, self.threads)):
            gi = tidx + Int32(it * self.threads)
            row = gi // Int32(g_per_row)
            g = gi % Int32(g_per_row)
            if row < live and row < Int32(self.tile_m) and (
                    const_expr(self.n % self.tile_n == 0) or n0 + g * Int32(32) < Int32(self.n)):
                grouped = first + Int64(row)
                st_global_u8(sf_base + grouped * Int64(self.n // 32) + Int64(n0 // Int32(32)) + Int64(g),
                             Uint8(ld_shared_u8(ring_sf + row * Int32(g_per_row) + g)))

    @cute.kernel
    def kernel(self, act: cute.Pointer, act_sf: cute.Pointer, weight: cute.Pointer,
               weight_sf: cute.Pointer, meta, pair_indices, out: cute.Pointer,
               out_sf: cute.Pointer, Storage: cutlass.Constexpr):
        block_col = Int32(cute.arch.block_idx()[0])
        rel_tile = Int32(cute.arch.block_idx()[1])
        storage = cutlass.memory.SmemAllocator().allocate(Storage)
        t_lo = Int32(0) if const_expr(self.bucket_lo == 0) else meta[self.bucket_lo - 1]
        t_hi = meta[self.bucket_hi - 1]
        if rel_tile < t_hi - t_lo:
            tile = t_lo + rel_tile
            code = meta[META_HEAD + 3 * EXPERTS + tile]
            expert, chunk = code & Int32(65535), code >> Int32(16)
            rem = meta[META_HEAD + expert] - chunk * Int32(CHUNK_ROWS)
            live = cutlass.min(rem, Int32(CHUNK_ROWS))
            tidx = Int32(cute.arch.thread_idx()[0])
            warp_id = tidx // Int32(32)
            lane = tidx % Int32(32)
            warp_m = warp_id // Int32(self.warp_n_cnt)
            warp_n = warp_id % Int32(self.warp_n_cnt)
            first = Int64(meta[META_HEAD + EXPERTS + expert]) + Int64(chunk) * Int64(CHUNK_ROWS)
            n0 = block_col * Int32(self.tile_n)
            live_cols = Int32(self.tile_n)
            if const_expr(self.n % self.tile_n != 0):
                live_cols = cutlass.min(Int32(self.tile_n), Int32(self.n) - n0)
            ring = shared_ptr_to_u32(storage.ring.data_ptr())
            sfb_slab = shared_ptr_to_u32(storage.sfb_slab.data_ptr()) if const_expr(self.preload_up_sfb) else Int32(0)
            pair_smem = shared_ptr_to_u32(storage.pairs.data_ptr()) if const_expr(not self.up) else Int32(0)
            out_policy = create_l2_evict_first_policy() if const_expr(not self.up) else Uint64(0)
            l2_policy = weight_stream_policy(Int32(rem <= Int32(CHUNK_ROWS)))

            iters_a = _ceil(self.tile_m * self.a_chunks, self.threads)
            a_src = cute.make_rmem_tensor((iters_a,), Int64)
            act_base = Int64(act.toint())
            for q_i in cutlass.range_constexpr(iters_a):
                idx = tidx + Int32(q_i * self.threads)
                row = idx // Int32(self.a_chunks)
                piece = idx % Int32(self.a_chunks)
                a_src[q_i] = Int64(-1)
                if row < live and row < Int32(self.tile_m):
                    at = first + Int64(row)
                    if const_expr(self.up):
                        at = Int64(pair_indices[at]) // Int64(TOPK)
                    a_src[q_i] = act_base + at * Int64(self.k) + Int64(piece) * Int64(16)
            as_src = Int64(-1)
            if tidx < live and tidx < Int32(self.tile_m):
                at = first + Int64(tidx)
                if const_expr(self.up):
                    at = Int64(pair_indices[at]) // Int64(TOPK)
                as_src = Int64(act_sf.toint()) + at * Int64(self.k_groups)
            if const_expr(not self.up):
                if tidx < live and tidx < Int32(self.tile_m):
                    self._store_pair_target(pair_smem, tidx, Int32(pair_indices[first + Int64(tidx)]), out)

            w_row0 = Int64(expert) * Int64(self.n) + Int64(n0)
            w_base = Int64(weight.toint()) + w_row0 * Int64(self.k // 2)
            ws_base = Int64(weight_sf.toint()) + w_row0 * Int64(self.k_groups)
            ws_aligned = Int32(1)
            if const_expr((not self.up) and self.k_groups % self.s_bytes == 0 and self.s_bytes >= 4):
                ws_aligned = Int32((Int32(ws_base) & Int32(self.s_bytes - 1)) == Int32(0))

            if const_expr(self.preload_up_sfb):
                n16 = (self.tile_n * self.k_groups) // 16
                live16 = (live_cols * Int32(self.k_groups)) // Int32(16)
                for sq in cutlass.range_constexpr(_ceil(n16, self.threads)):
                    s_idx = tidx + Int32(sq * self.threads)
                    if s_idx < live16:
                        cp_async4_shared_global_pred_l2hint(
                            sfb_slab + s_idx * Int32(16), ws_base + Int64(s_idx) * Int64(16),
                            Int32(1), l2_policy)
                    elif s_idx < Int32(n16):
                        st_shared_v4_u32(sfb_slab + s_idx * Int32(16), Uint32(0), Uint32(0), Uint32(0), Uint32(0))

            for pre in cutlass.range_constexpr(self.stages - 1):
                if const_expr(pre < self.blocks):
                    self._load_stage(Int32(pre), ring, a_src, as_src, w_base, ws_base,
                                     live_cols, ws_aligned, l2_policy, tidx)
                else:
                    cute.arch.cp_async_commit_group()

            warp_active = (warp_m * Int32(self.warp_rows) < live) & (
                warp_n * Int32(self.warp_cols) < live_cols)
            q = lane // Int32(4)
            c = lane % Int32(4)
            mat = lane // Int32(8)
            mrow = lane % Int32(8)
            acc = cute.make_rmem_tensor((self.frags,), Float32)
            for v in cutlass.range(self.frags, unroll_full=True):
                acc[v] = Float32(0.0)

            for block in cutlass.range(self.blocks, unroll=1):
                cute.arch.cp_async_wait_group(self.stages - 2)
                cute.arch.sync_threads()
                if block + Int32(self.stages - 1) < Int32(self.blocks):
                    self._load_stage(block + Int32(self.stages - 1), ring, a_src, as_src,
                                     w_base, ws_base, live_cols, ws_aligned, l2_policy, tidx)
                else:
                    cute.arch.cp_async_commit_group()
                if warp_active:
                    stage = ring + (block % Int32(self.stages)) * Int32(self.stage_bytes)
                    self._mma_stage(block, stage, Int32(0), sfb_slab, acc, warp_m, warp_n, q, c, mat, mrow)

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            if const_expr(self.up):
                self._epilogue_up_a8(ring, acc, out, out_sf, first, n0, live, warp_active,
                                     warp_m, warp_n, q, c, tidx)
            else:
                self._epilogue(ring, pair_smem, acc, out, out_sf, first, n0,
                               live, warp_active, warp_m, warp_n, q, c, lane, tidx, out_policy)


class ExpertProjectionA8:
    """A8 regimes over the A4 prep buckets (1..16, 17..96, 97..128, 129..192 rows)."""

    def __init__(self, k, n, up, writer, *, row_addresses: bool = False):
        self.k, self.n, self.up, self.writer = k, n, up, writer
        self.wide_min_pairs = 96
        if up:
            if n < 64 or n % 32:
                raise ValueError("A8 up projection needs a 32-multiple slice of at least 64")
            # The MXFP8 up epilogue stores plain (the down projection reads it back at once), so no evict_out.
            common = dict(k=k, n=n, up=True, writer=writer, use_l2_evict=True, preload_up_sfb=True, evict_out=False)
            self.sparse = _TiledMxfp4A8Projection(
                tile_m=16, tile_n=64, k_block=256, stages=3, bucket_lo=0, bucket_hi=1,
                warp_m_cnt=1, warp_n_cnt=2, **common)
            self.mid = _TiledMxfp4A8Projection(
                tile_m=96, tile_n=64, k_block=256, stages=2, bucket_lo=1, bucket_hi=2,
                warp_m_cnt=3, warp_n_cnt=2, **common)
            self.wide = _TiledMxfp4A8Projection(
                tile_m=192, tile_n=64, k_block=128, stages=2, bucket_lo=2, bucket_hi=4,
                warp_m_cnt=6, warp_n_cnt=2, **common)
        else:
            common = dict(k=k, n=n, up=False, writer=writer, evict_out=True, row_addresses=row_addresses)
            self.sparse = _TiledMxfp4A8Projection(
                tile_m=16, tile_n=128, k_block=256, stages=3, bucket_lo=0, bucket_hi=1,
                warp_m_cnt=1, warp_n_cnt=4, use_l2_evict=False, **common)
            self.mid = _TiledMxfp4A8Projection(
                tile_m=96, tile_n=64, k_block=256, stages=2, bucket_lo=1, bucket_hi=2,
                warp_m_cnt=3, warp_n_cnt=2, use_l2_evict=(k % 256 == 0), **common)
            self.wide = _TiledMxfp4A8Projection(
                tile_m=192, tile_n=64, k_block=128, stages=2, bucket_lo=2, bucket_hi=4,
                warp_m_cnt=6, warp_n_cnt=2, use_l2_evict=(k % 128 == 0), **common)

    @cute.jit
    def __call__(self, act, act_sf, weight, weight_sf, meta, pair_indices,
                 out, out_sf, tiles, pairs, stream):
        self.sparse(act, act_sf, weight, weight_sf, meta, pair_indices, out, out_sf, tiles, stream)
        if pairs > Int32(16):
            self.mid(act, act_sf, weight, weight_sf, meta, pair_indices, out, out_sf, tiles, stream)
        if pairs > Int32(self.wide_min_pairs):
            self.wide(act, act_sf, weight, weight_sf, meta, pair_indices, out, out_sf, tiles, stream)


class ErgoMxfp4A8Partials(ErgoMxfp4Partials):
    def __init__(self, width, input_format, format, max_rows, *, row_addresses: bool = False):
        self.width, self.input_format = width, input_format
        self.max_rows = max_rows
        self.row_addresses = bool(row_addresses)
        self.writer = PartialWriter(HIDDEN, format)
        self.prep = _ErgoPrep(max_tiles=_tiles(max_rows * TOPK))
        self.up = ExpertProjectionA8(HIDDEN, width, True, self.writer)
        self.down = ExpertProjectionA8(width, HIDDEN, False, self.writer, row_addresses=self.row_addresses)

    @cute.jit
    def _input_a8(self, x: cute.Pointer, row: Int64, rows: Int32, col: Int64, packed: cute.Pointer,
                  scales: cute.Pointer, region: Int64):
        """One thread: 4 columns of one MXFP8 input row (8 lanes per K32 group)."""
        dst = Int64(packed.toint()) + region * Int64(HIDDEN) + col
        sf_dst = Int64(scales.toint()) + region * Int64(HIDDEN // 32) + col // Int64(32)
        if const_expr(self.input_format == "fp8"):
            word = Uint32(0)
            code = Uint32(127)
            if row >= Int64(0) and row < Int64(rows):
                if const_expr(self.row_addresses):
                    at = _ld_global_nc_i64(Int64(x.toint()) + row * Int64(8))
                else:
                    at = Int64(x.toint()) + row * Int64(HIDDEN + HIDDEN // 32)
                word = ld_global_nc_u32(at + col)
                code = Uint32(ld_global_nc_u8(at + Int64(HIDDEN) + col // Int64(32)))
            st_global_u32(dst, word)
            if col % Int64(32) == Int64(0):
                st_global_u8(sf_dst, Uint8(code))
        else:
            values = cute.make_rmem_tensor((4,), Float32)
            values.fill(0)
            if row >= Int64(0) and row < Int64(rows):
                if const_expr(self.row_addresses):
                    at = _ld_global_nc_i64(Int64(x.toint()) + row * Int64(8))
                    w0, w1 = ld_global_nc_v2_u32(at + col * Int64(2))
                else:
                    w0, w1 = ld_global_nc_v2_u32(Int64(x.toint()) + (row * Int64(HIDDEN) + col) * Int64(2))
                values[0] = _bf16_lo(w0)
                values[1] = _bf16_hi(w0)
                values[2] = _bf16_lo(w1)
                values[3] = _bf16_hi(w1)
            amax = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                amax = cutlass.max(amax, cute.math.abs(values[j]))
            for bit in cutlass.range_constexpr(3):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << bit, mask=0xFFFFFFFF))
            # mxfp8_rows wire rule: UE8M0 pow2_ceil(max(amax, 1e-4) * (1/448)).
            scale, code = pow2_ceil_ue8m0(cutlass.max(amax, Float32(WIRE_AMAX_FLOOR)) * Float32(1.0 / E4M3_MAX))
            lo = _cvt_f32x2_to_e4m3x2(div_rn_f32(values[0], scale), div_rn_f32(values[1], scale))
            hi = _cvt_f32x2_to_e4m3x2(div_rn_f32(values[2], scale), div_rn_f32(values[3], scale))
            st_global_u32(dst, lo | (hi << Uint32(16)))
            if col % Int64(32) == Int64(0):
                st_global_u8(sf_dst, Uint8(code))

    @cute.kernel
    def quantize_input(self, x: cute.Pointer, row_map, packed: cute.Pointer, scales: cute.Pointer, rows: Int32):
        group_tile, region, _ = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        col = Int64(group_tile) * Int64(512) + Int64(thread) * Int64(4)
        self._input_a8(x, Int64(row_map[region]), rows, col, packed, scales, Int64(region))

    @cute.jit
    def _planes(self, scratch: cute.Pointer, region_rows: Int32):
        pairs = region_rows * Int32(TOPK)
        groups = cutlass.min(pairs, Int32(EXPERTS))
        meta_tiles = groups + (pairs - groups) // Int32(TILE_ROWS)
        at = Int64(scratch.toint())
        meta = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
        at += _aligned(Int64(META_HEAD + 3 * EXPERTS) * Int64(4) + Int64(meta_tiles) * Int64(4))
        compact = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
        at += _aligned(Int64(pairs) * Int64(4))
        indices = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
        at += _aligned(Int64(pairs) * Int64(4))
        packed = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
        at += _aligned(Int64(region_rows) * Int64(HIDDEN))
        scales = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
        at += _aligned(Int64(region_rows) * Int64(HIDDEN // 32))
        act = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
        at += _aligned(Int64(pairs) * Int64(self.width))
        act_sf = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
        return meta, compact, indices, packed, scales, act, act_sf

    @cute.jit
    def __call__(self, x: cute.Pointer, ids: cute.Pointer, up: cute.Pointer, up_scale: cute.Pointer,
                 down: cute.Pointer, down_scale: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_rows):
            pairs = region_rows * Int32(TOPK)
            groups = cutlass.min(pairs, Int32(EXPERTS))
            chunk_tiles = groups + (pairs - groups) // Int32(CHUNK_ROWS)
            meta, compact, indices, packed, scales, act, act_sf = self._planes(scratch, region_rows)
            self.prep(ids, row_map, meta, indices, compact, region_rows, rows, stream)
            self.compact_ids(_view(compact), _view(meta), out, pairs).launch(
                grid=(cutlass.min(pairs, Int32(192)), 1, 1), block=(128, 1, 1), stream=stream)
            self.quantize_input(x, _view(row_map), packed, scales, rows).launch(
                grid=(HIDDEN // 512, region_rows, 1), block=(128, 1, 1), stream=stream)
            self.up(packed, scales, up, up_scale, meta, indices, act, act_sf, chunk_tiles, pairs, stream)
            self.down(act, act_sf, down, down_scale, meta, indices, out, act_sf, chunk_tiles, pairs, stream)


class _ErgoMxfp4A8PartialsLive(ErgoMxfp4A8Partials, _ErgoMxfp4PartialsLive):
    def __init__(self, width, input_format, format, max_rows):
        ErgoMxfp4A8Partials.__init__(self, width, input_format, format, max_rows)
        self.prep_live = _ErgoPrepLive(max_tiles=_tiles(max_rows * TOPK))

    @cute.kernel
    def quantize_input_live(self, x: cute.Pointer, row_map, packed: cute.Pointer, scales: cute.Pointer,
                            region_rows: Int32, rows: Int32, live_rows_ptr: cute.Pointer):
        group_tile, region, _ = cute.arch.block_idx()
        eff_region = load_live_rows(region_rows, live_rows_ptr)
        if Int32(region) >= eff_region:
            exit_thread()
        eff_rows = load_live_rows(rows, live_rows_ptr)
        thread = Int32(cute.arch.thread_idx()[0])
        col = Int64(group_tile) * Int64(512) + Int64(thread) * Int64(4)
        self._input_a8(x, Int64(row_map[region]), eff_rows, col, packed, scales, Int64(region))

    @cute.jit
    def __call__(self, x: cute.Pointer, ids: cute.Pointer, up: cute.Pointer, up_scale: cute.Pointer,
                 down: cute.Pointer, down_scale: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_rows):
            pairs = region_rows * Int32(TOPK)
            groups = cutlass.min(pairs, Int32(EXPERTS))
            chunk_tiles = groups + (pairs - groups) // Int32(CHUNK_ROWS)
            meta, compact, indices, packed, scales, act, act_sf = self._planes(scratch, region_rows)
            self.prep_live(ids, row_map, meta, indices, compact, live_rows_ptr, region_rows, rows, stream)
            self.compact_ids_live(_view(compact), _view(meta), out, region_rows, live_rows_ptr).launch(
                grid=(cutlass.min(pairs, Int32(192)), 1, 1), block=(128, 1, 1), stream=stream)
            self.quantize_input_live(x, _view(row_map), packed, scales, region_rows, rows, live_rows_ptr).launch(
                grid=(HIDDEN // 512, region_rows, 1), block=(128, 1, 1), stream=stream)
            self.up(packed, scales, up, up_scale, meta, indices, act, act_sf, chunk_tiles, pairs, stream)
            self.down(act, act_sf, down, down_scale, meta, indices, out, act_sf, chunk_tiles, pairs, stream)


def compile_ergo_mxfp4_a8_partials_aot(*, slice_width, input_format, format, max_rows=4096,
                                       live_rows: bool = False, row_addresses: bool = False):
    """Compile the A8 Ergo MXFP4 routed-expert partials program.

    When row_addresses is True (max_rows up to 8192):
    - `x` is an 8-byte-aligned int64[rows] device table of per-row input pointers, aligned to
      8 B for bf16 (v2_u32 loads) or 4 B for fp8 (u32 loads).
    - `out` is an 8-byte-aligned int64[region_rows] device table of 16-byte-aligned output
      region-row pointers (each covering TOPK * row_bytes). Every entry in [0, region_rows)
      must be valid even for row_map holes, because compact_ids zeroes all TOPK routes there.
    """
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    if not isinstance(row_addresses, bool):
        raise ValueError("row_addresses must be a bool")
    if live_rows and row_addresses:
        raise ValueError("Ergo A8 partials do not combine live_rows with row_addresses")
    if not 64 <= slice_width <= 4096 or slice_width % 32:
        raise ValueError("Ergo A8 intermediate slice must be whole K32 blocks in 64..4096")
    row_cap = SEGMENT_MAX_ROWS if row_addresses else MAX_ROWS
    if not 1 <= max_rows <= row_cap or input_format not in ("bf16", "fp8"):
        raise ValueError(f"Ergo A8 partials require capacity 1..{row_cap} and BF16 or FP8 K32 input")
    if format not in PARTIAL_FORMATS:
        # The A4 tiled epilogue it reuses stores each tile as it finishes, before the row maximum is known.
        raise ValueError(f"Ergo A8 partials write bf16, nvfp4, fp8 or i8 records, not {format}")
    width = slice_width
    launch = (_ErgoMxfp4A8PartialsLive(width, input_format, format, max_rows) if live_rows
              else ErgoMxfp4A8Partials(width, input_format, format, max_rows, row_addresses=row_addresses))
    record = HIDDEN if format == "bf16" else launch.writer.stride
    x_operand = (Operand("x", torch.int64, "[rows]", align=8) if row_addresses
                 else Operand("x", torch.bfloat16 if input_format == "bf16" else torch.uint8,
                              "[rows,8192]" if input_format == "bf16" else "[rows,8448]"))
    out_operand = (Operand("out", torch.int64, "[region_rows]", "out", align=8) if row_addresses
                   else Operand("out", torch.bfloat16 if format == "bf16" else torch.uint8,
                                f"[region_rows,8,{record}]", "out"))
    return compile_program(launch,
        name=f"ergo_mxfp4_a8_{input_format}_w{width}_partials_{format}" + ("_segments" if row_addresses else ""),
        operands=with_live_rows((x_operand,
                  Operand("ids", torch.int32, "[rows,8]", align=4),
                  Operand("up", torch.uint8, f"[256,{width},4096]"),
                  Operand("up_scale", torch.uint8, f"[256,{width},256]"),
                  Operand("down", torch.uint8, f"[256,8192,{width//2}]"),
                  Operand("down_scale", torch.uint8, f"[256,8192,{width//32}]", align=1),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  out_operand,
                  Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch")), live_rows),
        scalars=(Scalar("region_rows"), Scalar("rows")),
        key=("a8", width, input_format, format, max_rows)
            + (("live_rows",) if live_rows else ())
            + (("row_addresses",) if row_addresses else ()),
        geometry=dict(hidden=HIDDEN, intermediate=4096, slice=width, experts=EXPERTS, top_k=TOPK,
                      max_rows=max_rows, weights="mxfp4", activations="a8", activation="relu2",
                      input_format=input_format, partial_format=format, row_bytes=launch.writer.stride,
                      **({"live_rows": True} if live_rows else {}),
                      **({"row_addresses": True} if row_addresses else {})),
        scratch={"scratch": lambda rows: ergo_mxfp4_a8_scratch_bytes(rows, width)})
