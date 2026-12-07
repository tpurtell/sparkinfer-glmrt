"""Muse-specific score rounding on MiMo's allocation-free online GQA structure.

Both routes use one query token per CTA: a row's key tiles and reduction order
cannot depend on how prefill units were split. Shared MiMo code stays untouched.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    atomic_add_shared_i32, ld_shared_f32, ld_shared_i32, ld_shared_v2_u32, ld_shared_v4_u32, pack_f32x2_to_bfloat2,
    shared_ptr_to_u32, st_global_u32, st_global_v2_f32, st_shared_f32, st_shared_i32, st_shared_v4_u32,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS, GQA_BMS_FORMATS, GQA_INT_FORMATS,
    decode_packed_int_group_scale_f16_bias, integer_bms_channels, integer_page_layout,
    integer_record_layout, load_staged_sealkv_i4_scale, stage_int_head_meta_async,
    stage_sealkv_i4_head_async,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS, KV_INT_LAYOUT_VERSION, is_bms_fmt,
    shfl_idx_f32, u4x8_asym_f16_1024_fma_to_bf16x2x4,
    u8x8_asym_f16_1024_fma_to_bf16x2x4,
)
from b12x.attention.paged._selected_forward import _cp_async_load_128b_zfill
from ._fp8_weights import _e4m3x8_scaled_bf16

from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._gqa_warp_verify import (
    LOG2_E, finalize_scale_m0_warp, finalize_scale_warp, ld_shared_i64_off, load_q_regs_slice,
    online_softmax_pack_m0_n64_sp, online_softmax_pack_warp, online_softmax_pack_warp_n64_sp,
    pv_bf16_rs_swiz_warp, pv_bf16_sp_m0_swiz_warp_slice, pv_bf16_sp_swiz_warp_n64_slice,
    qk_bf16_swiz_warp, st_shared_i64_off,
)
from ._mimo_kernels import (
    MAX_SPLITS, MimoGqaAttention, MimoRingCommit, MimoRowSplitMerge, _ceil,
    _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg, row_split_count,
)
from ._inkling2_kernels import _cp_async_load_32b_zfill
from .pointwise import _mul


class MuseGqaAttention(MimoGqaAttention):
    MUSE_ATTN_MAX_LIVE_CTAS = 2048

    def __init__(self, *, scaled_records=False, **kwargs):
        super().__init__(**kwargs)
        self.scaled_records = bool(scaled_records)
        if self.scaled_records:
            self.record_bytes = self.kv_heads * 136
            self.page_stride_bytes = self.page_rows * self.record_bytes
        if self.head != 64 or self.v_head != 64:
            raise ValueError("MuseGqaAttention fast warp-verify kernel requires head_dim == 64")

    def key(self) -> tuple:
        """Cache key identifying the Muse warp-verify program."""
        return super().key() + (self.scaled_records, "muse_warp_verify_v2")

    @cute.jit
    def _launch(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
                page_table: cute.Pointer, ring_slots: cute.Pointer, seq_first: cute.Pointer,
                sinks: cute.Pointer, out: cute.Pointer, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(
            live_rows_ptr is not None
            and self.per_row_splits
            and self.kv_heads * self.split_cap > self.MUSE_ATTN_MAX_LIVE_CTAS
        ):
            raise ValueError(
                f"live split-K Muse attention requires kv_heads * max_splits <= "
                f"{self.MUSE_ATTN_MAX_LIVE_CTAS}, got {self.kv_heads} * {self.split_cap} = "
                f"{self.kv_heads * self.split_cap}"
            )
        if rows > Int32(0):
            grid_splits = splits if cutlass.const_expr(self.per_row_splits) else Int32(1)
            if cutlass.const_expr(self.per_row_splits and self.paged):
                if table_stride > Int32(0):
                    cap_s = (table_stride * Int32(self.page_rows) + Int32(self.split_chunk - 1)) // Int32(self.split_chunk)
                    cap_s = cutlass.select_(cap_s < Int32(1), Int32(1), cap_s)
                    grid_splits = cutlass.select_(splits < cap_s, splits, cap_s)
            splits_arg = Int32(self.split_cap) if cutlass.const_expr(self.per_row_splits) else splits
            is_fast_occ: cutlass.Constexpr = (self.int_layout is None)
            if cutlass.const_expr(live_rows_ptr is None):
                k = self.verify_kernel(
                    q, cache, kv_step, positions, page_table, ring_slots, seq_first,
                    out, partial_out, partial_lse, rows, table_stride, splits_arg,
                )
                if cutlass.const_expr(is_fast_occ):
                    k.launch(grid=(rows, self.kv_heads, grid_splits), block=(128, 1, 1), min_blocks_per_mp=3, stream=stream)
                else:
                    k.launch(grid=(rows, self.kv_heads, grid_splits), block=(128, 1, 1), stream=stream)
            elif cutlass.const_expr(self.per_row_splits):
                if grid_splits > Int32(0):
                    grid_splits = Int32(
                        cutlass.select_(grid_splits > Int32(self.split_cap), Int32(self.split_cap), grid_splits)
                    )
                    per_row_ctas = Int32(self.kv_heads) * grid_splits
                    max_row_ctas = Int32(self.MUSE_ATTN_MAX_LIVE_CTAS) // per_row_ctas
                    if max_row_ctas > Int32(1):
                        if (max_row_ctas & Int32(1)) == Int32(0):
                            max_row_ctas = max_row_ctas - Int32(1)
                    grid_rows = Int32(cutlass.select_(rows < max_row_ctas, rows, max_row_ctas))
                    k = self.verify_kernel(
                        q, cache, kv_step, positions, page_table, ring_slots, seq_first,
                        out, partial_out, partial_lse, rows, table_stride, splits_arg,
                        live_rows_ptr,
                    )
                    if cutlass.const_expr(is_fast_occ):
                        k.launch(grid=(grid_rows, self.kv_heads, grid_splits), block=(128, 1, 1), min_blocks_per_mp=3, stream=stream)
                    else:
                        k.launch(grid=(grid_rows, self.kv_heads, grid_splits), block=(128, 1, 1), stream=stream)
            else:
                k = self.verify_kernel(
                    q, cache, kv_step, positions, page_table, ring_slots, seq_first,
                    out, partial_out, partial_lse, rows, table_stride, splits_arg,
                    live_rows_ptr,
                )
                if cutlass.const_expr(is_fast_occ):
                    k.launch(grid=(rows, self.kv_heads, grid_splits), block=(128, 1, 1), min_blocks_per_mp=3, stream=stream)
                else:
                    k.launch(grid=(rows, self.kv_heads, grid_splits), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, ring_slots: cute.Pointer, seq_first: cute.Pointer,
                 sinks: cute.Pointer, out: cute.Pointer, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self._launch(q, cache, kv_step, positions, page_table, ring_slots, seq_first,
                     sinks, out, partial_out, partial_lse, rows, table_stride, splits, stream)

    @cute.jit
    def _muse_pair_mod_ok(
        self,
        r: Int64,
        p_cur: Int64,
        p_prev: Int64,
        pm_cur: Int32,
        pm_prev: Int32,
        first_t: cute.Tensor,
        ring_t: cute.Tensor,
        splits: Int32,
        max_chunk_tokens: cutlass.Constexpr,
    ) -> Int32:
        """Purely scalar position, alignment, SWA ring/lo_tile, and split-count check without extra modulos."""
        can = Int32(0)
        aligned_ok = (
            Int32(0)
            if cutlass.const_expr(max_chunk_tokens <= 1)
            else (
                ((p_cur & Int64(max_chunk_tokens - 1)) != Int64(0))
                if cutlass.const_expr((max_chunk_tokens & (max_chunk_tokens - 1)) == 0)
                else ((p_cur % Int64(max_chunk_tokens)) != Int64(0))
            )
        )
        if (p_prev >= Int64(0)) & (p_cur == p_prev + Int64(1)) & aligned_ok:
            ok = Int32(1)
            if cutlass.const_expr(not self.paged):
                if Int32(first_t[r]) != Int32(first_t[r - Int64(1)]):
                    ok = Int32(0)
                else:
                    ring_match = Int32(0)
                    if cutlass.const_expr((max_chunk_tokens & (max_chunk_tokens - 1)) == 0 and (self.ring_rows % max_chunk_tokens) == 0):
                        # Since max_chunk_tokens divides ring_rows and p_cur % max_chunk_tokens != 0, p_cur % ring_rows != 0.
                        if Int64(ring_t[r]) == Int64(ring_t[r - Int64(1)]) + Int64(1):
                            ring_match = Int32(1)
                    else:
                        rb_cur = Int64(ring_t[r]) - Int64(pm_cur)
                        rb_prev = Int64(ring_t[r - Int64(1)]) - Int64(pm_prev)
                        if rb_cur == rb_prev:
                            ring_match = Int32(1)
                    if ring_match == Int32(0):
                        ok = Int32(0)
                    else:
                        lo_c = p_cur - Int64(self.window - 1)
                        if (lo_c > Int64(0)) & ((lo_c & Int64(63)) == Int64(0)):
                            ok = Int32(0)
            if ok != Int32(0):
                if cutlass.const_expr(self.per_row_splits):
                    if row_split_count(p_cur, splits, self.split_chunk, self.window) == row_split_count(
                        p_prev, splits, self.split_chunk, self.window
                    ):
                        can = Int32(1)
                else:
                    can = Int32(1)
        return can

    @cute.jit
    def _issue_bf16_stage(
        self,
        tile: Int32,
        buf: Int32,
        k0_mod: Int32,
        kv_head: Int32,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        pt_t: cute.Tensor,
        s_k_base: Int32,
        s_v_base: Int32,
        s_ctx_base: Int32,
        thread: Int32,
    ):
        """Asynchronously stage one 64x64 BF16 K+V tile directly into Swizzle<3,3,3> SMEM."""
        half = thread & Int32(1)
        tok = thread >> Int32(1)
        fallback = Int64(cache.toint())
        hi_max = ld_shared_i64_off(s_ctx_base, 0)
        lo_tile = ld_shared_i64_off(s_ctx_base, 16)
        k0 = lo_tile + Int64(tile) * Int64(64)
        kp = k0 + Int64(tok)
        rec_addr = fallback
        valid = Int32(0)
        if cutlass.const_expr(self.paged):
            table_base = ld_shared_i64_off(s_ctx_base, 8)
            page = Int64(pt_t[table_base + Int64(tile)])
            if (page >= Int64(0)) & (kp <= hi_max):
                valid = Int32(1)
                rec_addr = Int64(cache.toint()) + (page * Int64(64) + Int64(tok)) * Int64(self.record_bytes)
        else:
            lo_0 = ld_shared_i64_off(s_ctx_base, 8)
            if (kp >= lo_0) & (kp <= hi_max):
                valid = Int32(1)
                seq_start = ld_shared_i64_off(s_ctx_base, 32)
                if kp >= seq_start:
                    step_first = ld_shared_i64_off(s_ctx_base, 40)
                    rec_addr = Int64(kv_step.toint()) + (step_first + kp - seq_start) * Int64(self.record_bytes)
                else:
                    rm = k0_mod + tok
                    km = cutlass.select_(rm >= Int32(self.ring_rows), rm - Int32(self.ring_rows), rm)
                    ring_base = ld_shared_i64_off(s_ctx_base, 48)
                    rec_addr = Int64(cache.toint()) + (ring_base + Int64(km)) * Int64(self.record_bytes)
        src_bytes = cutlass.select_(valid != Int32(0), Int32(16), Int32(0))
        k_off = Int64(kv_head) * Int64(128) + Int64(half * 64)
        v_off = Int64(self.kv_heads * 128) + k_off
        sk_row = s_k_base + buf * Int32(8192) + tok * Int32(128)
        sv_row = s_v_base + buf * Int32(8192) + tok * Int32(128)
        row_swiz = tok & Int32(7)
        for j in cutlass.range_constexpr(4):
            c_idx = half * Int32(4) + Int32(j)
            swiz_c = (c_idx ^ row_swiz) * Int32(16)
            _cp_async_load_128b_zfill(
                sk_row + swiz_c,
                cutlass.select_(valid != Int32(0), rec_addr + k_off + Int64(j * 16), fallback),
                src_bytes,
            )
            _cp_async_load_128b_zfill(
                sv_row + swiz_c,
                cutlass.select_(valid != Int32(0), rec_addr + v_off + Int64(j * 16), fallback),
                src_bytes,
            )

    @cute.jit
    def _stage_quant_k_meta_v_cpasync(
        self,
        tile: Int32,
        k0_mod: Int32,
        kv_head: Int32,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        pt_t: cute.Tensor,
        s_k_raw_base: Int32,
        s_v_raw_base: Int32,
        s_meta_base: Int32,
        s_ctx_base: Int32,
        thread: Int32,
        in_place_k: cutlass.Constexpr = False,
        s_hdr_k_base: Int32 = Int32(0),
        s_hdr_v_base: Int32 = Int32(0),
    ):
        """Stage unaliased ``K_raw``, ``V_raw``, ``s_meta``, and BMS block headers in one ``cp.async`` group."""
        fallback = Int64(cache.toint())
        hi_max = ld_shared_i64_off(s_ctx_base, 0)
        lo_tile = ld_shared_i64_off(s_ctx_base, 16)
        k0 = lo_tile + Int64(tile) * Int64(64)
        page_rec_base = Int64(0)
        lo_0 = Int64(0)
        if cutlass.const_expr(self.paged):
            table_base = ld_shared_i64_off(s_ctx_base, 8)
            page = Int64(pt_t[table_base + Int64(tile)])
            page_rec_base = cutlass.select_(
                page >= Int64(0),
                Int64(cache.toint()) + page * Int64(self.page_stride_bytes),
                Int64(-1),
            )
        else:
            lo_0 = ld_shared_i64_off(s_ctx_base, 8)

        if cutlass.const_expr(self.scaled_records):
            k_bytes_per_row: cutlass.Constexpr = 64
            v_bytes_per_row: cutlass.Constexpr = 64
            k_pay_off: cutlass.Constexpr = 0
            v_pay_off: cutlass.Constexpr = self.kv_heads * 64
            k_head_stride: cutlass.Constexpr = 64
            v_head_stride: cutlass.Constexpr = 64
        else:
            L = self.int_layout
            k_bytes_per_row = L.k_head_payload_bytes
            v_bytes_per_row = L.v_head_payload_bytes
            k_pay_off = L.k_payload_offset
            v_pay_off = L.v_payload_offset
            k_head_stride = L.k_head_payload_bytes
            v_head_stride = L.v_head_payload_bytes

        k_chunks_row: cutlass.Constexpr = k_bytes_per_row // 16
        v_chunks_row: cutlass.Constexpr = v_bytes_per_row // 16
        k_pay_base = Int64(k_pay_off) + Int64(kv_head * k_head_stride)
        v_pay_base = Int64(v_pay_off) + Int64(kv_head * v_head_stride)

        if cutlass.const_expr(k_chunks_row == 4 and v_chunks_row == 4):
            seq_start = Int64(0)
            step_first = Int64(0)
            ring_base = Int64(0)
            if cutlass.const_expr(not self.paged):
                seq_start = ld_shared_i64_off(s_ctx_base, 32)
                step_first = ld_shared_i64_off(s_ctx_base, 40)
                ring_base = ld_shared_i64_off(s_ctx_base, 48)
            stripe = thread & Int32(3)
            m_is_v = stripe & Int32(1)
            do_meta_half = stripe >> Int32(1)
            st_off = Int64(stripe * 16)
            for half_it in cutlass.range_constexpr(2):
                linear = thread + Int32(half_it * 128)
                tok = (thread >> Int32(2)) + Int32(half_it * 32)
                kp = k0 + Int64(tok)
                rec = Int64(-1)
                if cutlass.const_expr(self.paged):
                    if (page_rec_base >= Int64(0)) & (kp <= hi_max):
                        rec = page_rec_base + Int64(tok) * Int64(self.record_bytes)
                else:
                    if (kp >= lo_0) & (kp <= hi_max):
                        if kp >= seq_start:
                            rec = Int64(kv_step.toint()) + (step_first + kp - seq_start) * Int64(self.record_bytes)
                        else:
                            rm_m = k0_mod + tok
                            km_m = cutlass.select_(rm_m >= Int32(self.ring_rows), rm_m - Int32(self.ring_rows), rm_m)
                            rec = Int64(cache.toint()) + (ring_base + Int64(km_m)) * Int64(self.record_bytes)
                v_ok = rec >= Int64(0)
                safe_r = cutlass.select_(v_ok, rec, fallback)
                fill_b = cutlass.select_(v_ok, Int32(16), Int32(0))
                k_dst = (
                    s_k_raw_base + tok * Int32(128) + (tok & Int32(1)) * Int32(64) + stripe * Int32(16)
                    if cutlass.const_expr(in_place_k)
                    else s_k_raw_base + linear * Int32(16)
                )
                _cp_async_load_128b_zfill(
                    k_dst,
                    cutlass.select_(v_ok, rec + k_pay_base + st_off, fallback),
                    fill_b,
                )
                _cp_async_load_128b_zfill(
                    s_v_raw_base + linear * Int32(16),
                    cutlass.select_(v_ok, rec + v_pay_base + st_off, fallback),
                    fill_b,
                )
                if do_meta_half == Int32(half_it):
                    m_slot = s_meta_base + tok * Int32(16) + m_is_v * Int32(8)
                    if cutlass.const_expr(self.scaled_records):
                        s_off = Int64(self.kv_heads * 128) + Int64(m_is_v) * Int64(self.kv_heads * 4) + Int64(kv_head * 4)
                        _cp_async_load_32b_zfill(
                            m_slot,
                            cutlass.select_(v_ok, safe_r + s_off, fallback),
                            cutlass.select_(v_ok, Int32(4), Int32(0)),
                        )
                    else:
                        sc_off = Int32(L.k_scales_offset + kv_head * (2 * L.k_groups_per_head)) + m_is_v * Int32(
                            L.v_scales_offset - L.k_scales_offset + kv_head * (2 * (L.v_groups_per_head - L.k_groups_per_head))
                        )
                        zp_off = Int32(L.k_zps_offset + kv_head * L.k_zp_bytes_per_head) + m_is_v * Int32(
                            L.v_zps_offset - L.k_zps_offset + kv_head * (L.v_zp_bytes_per_head - L.k_zp_bytes_per_head)
                        )
                        src_b = cutlass.select_(v_ok, Int32(4), Int32(0))
                        _cp_async_load_32b_zfill(m_slot, (safe_r + Int64(sc_off)) & ~Int64(3), src_b)
                        _cp_async_load_32b_zfill(m_slot + Int32(4), (safe_r + Int64(zp_off)) & ~Int64(3), src_b)
        else:
            seq_start = ld_shared_i64_off(s_ctx_base, 32) if cutlass.const_expr(not self.paged) else Int64(0)
            step_first = ld_shared_i64_off(s_ctx_base, 40) if cutlass.const_expr(not self.paged) else Int64(0)
            ring_base = ld_shared_i64_off(s_ctx_base, 48) if cutlass.const_expr(not self.paged) else Int64(0)
            for it in cutlass.range_constexpr(_ceil(64 * k_chunks_row, 128)):
                linear = thread + Int32(it * 128)
                tok = linear // Int32(k_chunks_row)
                stripe = linear % Int32(k_chunks_row)
                kp = k0 + Int64(tok)
                rec = Int64(-1)
                if cutlass.const_expr(self.paged):
                    if (page_rec_base >= Int64(0)) & (kp <= hi_max):
                        rec = page_rec_base + Int64(tok) * Int64(self.record_bytes)
                else:
                    if (kp >= lo_0) & (kp <= hi_max):
                        if kp >= seq_start:
                            rec = Int64(kv_step.toint()) + (step_first + kp - seq_start) * Int64(self.record_bytes)
                        else:
                            rk_m = k0_mod + tok
                            kk_m = cutlass.select_(rk_m >= Int32(self.ring_rows), rk_m - Int32(self.ring_rows), rk_m)
                            rec = Int64(cache.toint()) + (ring_base + Int64(kk_m)) * Int64(self.record_bytes)
                valid = rec >= Int64(0)
                _cp_async_load_128b_zfill(
                    s_k_raw_base + linear * Int32(16),
                    cutlass.select_(valid, rec + k_pay_base + Int64(stripe * 16), fallback),
                    cutlass.select_(valid, Int32(16), Int32(0)),
                )

            m_tok = thread & Int32(63)
            m_is_v = thread >> Int32(6)
            m_kp = k0 + Int64(m_tok)
            m_rec = Int64(-1)
            if cutlass.const_expr(self.paged):
                if (page_rec_base >= Int64(0)) & (m_kp <= hi_max):
                    m_rec = page_rec_base + Int64(m_tok) * Int64(self.record_bytes)
            else:
                if (m_kp >= lo_0) & (m_kp <= hi_max):
                    if m_kp >= seq_start:
                        m_rec = Int64(kv_step.toint()) + (step_first + m_kp - seq_start) * Int64(self.record_bytes)
                    else:
                        rm_m = k0_mod + m_tok
                        km_m = cutlass.select_(rm_m >= Int32(self.ring_rows), rm_m - Int32(self.ring_rows), rm_m)
                        m_rec = Int64(cache.toint()) + (ring_base + Int64(km_m)) * Int64(self.record_bytes)
            m_slot = s_meta_base + m_tok * Int32(16) + m_is_v * Int32(8)
            if m_is_v == Int32(0):
                stage_int_head_meta_async(m_rec, fallback, kv_head, m_slot, self.int_layout, True, meta_bytes=8)
            else:
                stage_int_head_meta_async(m_rec, fallback, kv_head, m_slot, self.int_layout, False, meta_bytes=8)

            for it in cutlass.range_constexpr(_ceil(64 * v_chunks_row, 128)):
                linear = thread + Int32(it * 128)
                tok = linear // Int32(v_chunks_row)
                stripe = linear % Int32(v_chunks_row)
                kp = k0 + Int64(tok)
                rec = Int64(-1)
                if cutlass.const_expr(self.paged):
                    if (page_rec_base >= Int64(0)) & (kp <= hi_max):
                        rec = page_rec_base + Int64(tok) * Int64(self.record_bytes)
                else:
                    if (kp >= lo_0) & (kp <= hi_max):
                        if kp >= seq_start:
                            rec = Int64(kv_step.toint()) + (step_first + kp - seq_start) * Int64(self.record_bytes)
                        else:
                            rv_m = k0_mod + tok
                            kv_m = cutlass.select_(rv_m >= Int32(self.ring_rows), rv_m - Int32(self.ring_rows), rv_m)
                            rec = Int64(cache.toint()) + (ring_base + Int64(kv_m)) * Int64(self.record_bytes)
                valid = rec >= Int64(0)
                _cp_async_load_128b_zfill(
                    s_v_raw_base + linear * Int32(16),
                    cutlass.select_(valid, rec + v_pay_base + Int64(stripe * 16), fallback),
                    cutlass.select_(valid, Int32(16), Int32(0)),
                )
        if cutlass.const_expr(self.is_bms):
            blk = thread >> Int32(5)
            h_lane = thread & Int32(31)
            blk_valid = (page_rec_base >= Int64(0)) & ((k0 + Int64(blk * 16)) <= hi_max)
            hdr_base = (
                page_rec_base
                + Int64(self.page_layout.headers_offset)
                + Int64(blk) * Int64(self.hdr_layout.header_bytes)
            )
            if cutlass.const_expr(self.k_is_bms):
                k_hdr_ptr = cutlass.select_(
                    blk_valid, hdr_base + Int64(self.hdr_layout.k_header_offset), Int64(-1)
                )
                slot_k = s_hdr_k_base + blk * Int32(48)
                stage_sealkv_i4_head_async(
                    k_hdr_ptr, fallback, kv_head, slot_k, slot_k + Int32(32),
                    self.hdr_layout.k_plane, h_lane,
                )
            if cutlass.const_expr(self.v_is_bms):
                v_hdr_ptr = cutlass.select_(
                    blk_valid, hdr_base + Int64(self.hdr_layout.v_header_offset), Int64(-1)
                )
                slot_v = s_hdr_v_base + blk * Int32(48)
                stage_sealkv_i4_head_async(
                    v_hdr_ptr, fallback, kv_head, slot_v, slot_v + Int32(32),
                    self.hdr_layout.v_plane, h_lane,
                )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _widen_quant_plane(
        self,
        kv_head: Int32,
        s_raw_base: Int32,
        s_dst_base: Int32,
        s_meta_base: Int32,
        thread: Int32,
        is_k: cutlass.Constexpr,
        in_place_k: cutlass.Constexpr = False,
        s_hdr_base: Int32 = Int32(0),
    ):
        """Widen raw quantized K or V into Swizzle<3,3,3> BF16 using quad/pair warp meta sharing."""
        meta_off: cutlass.Constexpr = 0 if is_k else 8
        is_fp8: cutlass.Constexpr = self.scaled_records
        is_i8: cutlass.Constexpr = (not is_fp8) and (
            (self.int_layout.k_fmt == "i8") if is_k else (self.int_layout.v_fmt == "i8")
        )
        if cutlass.const_expr(is_fp8):
            sub = thread & Int32(3)
            quad_base = thread & Int32(28)
            tok0 = thread >> Int32(2)
            tok1 = tok0 + Int32(32)
            s_m = Float32(0.0)
            if sub < Int32(2):
                tok_m = cutlass.select_(sub == Int32(0), tok0, tok1)
                s_m = ld_shared_f32(s_meta_base + tok_m * Int32(16) + Int32(meta_off))
            s0 = shfl_idx_f32(s_m, quad_base)
            s1 = shfl_idx_f32(s_m, quad_base + Int32(1))
            for it in cutlass.range_constexpr(2):
                linear = thread + Int32(it * 128)
                tok = tok0 if cutlass.const_expr(it == 0) else tok1
                sc = s0 if cutlass.const_expr(it == 0) else s1
                vec16 = linear & Int32(3)
                c0 = (vec16 * Int32(2)) ^ (tok & Int32(7))
                c1 = (vec16 * Int32(2) + Int32(1)) ^ (tok & Int32(7))
                dst_row = s_dst_base + tok * Int32(128)
                src_addr = s_raw_base + linear * Int32(16)
                a, b, c, d = ld_shared_v4_u32(src_addr)
                w0, w1, w2, w3 = _e4m3x8_scaled_bf16(a, b, sc)
                st_shared_v4_u32(dst_row + c0 * Int32(16), w0, w1, w2, w3)
                w4, w5, w6, w7 = _e4m3x8_scaled_bf16(c, d, sc)
                st_shared_v4_u32(dst_row + c1 * Int32(16), w4, w5, w6, w7)
        elif cutlass.const_expr(is_i8 and in_place_k and is_k):
            sub = thread & Int32(3)
            quad_base = thread & Int32(28)
            tok0 = thread >> Int32(2)
            tok1 = tok0 + Int32(32)
            s_m = Float32(0.0)
            b_m = Float32(0.0)
            if sub < Int32(2):
                tok_m = cutlass.select_(sub == Int32(0), tok0, tok1)
                sw, zw = ld_shared_v2_u32(s_meta_base + tok_m * Int32(16) + Int32(meta_off))
                s_m, b_m = decode_packed_int_group_scale_f16_bias(sw, zw, kv_head, Int32(0), self.int_layout, is_k)
            sc0 = shfl_idx_f32(s_m, quad_base)
            bs0 = shfl_idx_f32(b_m, quad_base)
            sc1 = shfl_idx_f32(s_m, quad_base + Int32(1))
            bs1 = shfl_idx_f32(b_m, quad_base + Int32(1))
            row0_s = s_dst_base + tok0 * Int32(128)
            row1_s = s_dst_base + tok1 * Int32(128)
            a0, b0, c0, d0 = ld_shared_v4_u32(row0_s + (tok0 & Int32(1)) * Int32(64) + sub * Int32(16))
            a1, b1, c1, d1 = ld_shared_v4_u32(row1_s + (tok1 & Int32(1)) * Int32(64) + sub * Int32(16))
            cute.arch.sync_warp()
            c0_0 = (sub * Int32(2)) ^ (tok0 & Int32(7))
            c0_1 = (sub * Int32(2) + Int32(1)) ^ (tok0 & Int32(7))
            w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a0, b0, sc0, bs0)
            st_shared_v4_u32(row0_s + c0_0 * Int32(16), w0, w1, w2, w3)
            w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c0, d0, sc0, bs0)
            st_shared_v4_u32(row0_s + c0_1 * Int32(16), w4, w5, w6, w7)
            c1_0 = (sub * Int32(2)) ^ (tok1 & Int32(7))
            c1_1 = (sub * Int32(2) + Int32(1)) ^ (tok1 & Int32(7))
            x0, x1, x2, x3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a1, b1, sc1, bs1)
            st_shared_v4_u32(row1_s + c1_0 * Int32(16), x0, x1, x2, x3)
            x4, x5, x6, x7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c1, d1, sc1, bs1)
            st_shared_v4_u32(row1_s + c1_1 * Int32(16), x4, x5, x6, x7)
        elif cutlass.const_expr(is_i8):
            sub = thread & Int32(3)
            quad_base = thread & Int32(28)
            for it in cutlass.range(Int32(2), unroll=1):
                linear = thread + it * Int32(128)
                tok = linear >> Int32(2)
                s_m = Float32(0.0)
                b_m = Float32(0.0)
                if sub == Int32(0):
                    sw, zw = ld_shared_v2_u32(s_meta_base + tok * Int32(16) + Int32(meta_off))
                    s_m, b_m = decode_packed_int_group_scale_f16_bias(sw, zw, kv_head, Int32(0), self.int_layout, is_k)
                sc = shfl_idx_f32(s_m, quad_base)
                bs = shfl_idx_f32(b_m, quad_base)
                vec16 = linear & Int32(3)
                c0 = (vec16 * Int32(2)) ^ (tok & Int32(7))
                c1 = (vec16 * Int32(2) + Int32(1)) ^ (tok & Int32(7))
                dst_row = s_dst_base + tok * Int32(128)
                a, b, c, d = ld_shared_v4_u32(s_raw_base + linear * Int32(16))
                w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a, b, sc, bs)
                st_shared_v4_u32(dst_row + c0 * Int32(16), w0, w1, w2, w3)
                w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c, d, sc, bs)
                st_shared_v4_u32(dst_row + c1 * Int32(16), w4, w5, w6, w7)
        else:
            plane_is_bms: cutlass.Constexpr = self.k_is_bms if is_k else self.v_is_bms
            tok = thread >> Int32(1)
            half = thread & Int32(1)
            pair_base = thread & Int32(30)
            s_m = Float32(0.0)
            b_m = Float32(0.0)
            if half == Int32(0):
                sw, zw = ld_shared_v2_u32(s_meta_base + tok * Int32(16) + Int32(meta_off))
                s_m, b_m = decode_packed_int_group_scale_f16_bias(sw, zw, kv_head, Int32(0), self.int_layout, is_k)
            sc = shfl_idx_f32(s_m, pair_base)
            bs = shfl_idx_f32(b_m, pair_base)
            src_addr = s_raw_base + thread * Int32(16)
            row_swiz = tok & Int32(7)
            dst_row = s_dst_base + tok * Int32(128)
            a, b, c, d = ld_shared_v4_u32(src_addr)
            if cutlass.const_expr(plane_is_bms):
                hdr_plane = self.hdr_layout.k_plane if is_k else self.hdr_layout.v_plane
                hdr_slot = s_hdr_base + (tok >> Int32(4)) * Int32(48)
                mu_sc = load_staged_sealkv_i4_scale(hdr_slot + Int32(32), kv_head, hdr_plane)
                m0, m1, m2, m3 = ld_shared_v4_u32(hdr_slot + half * Int32(16))
                w0, w1, w2, w3 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(a, sc, bs, m0, mu_sc)
                st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(0)) ^ row_swiz) * Int32(16), w0, w1, w2, w3)
                w4, w5, w6, w7 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(b, sc, bs, m1, mu_sc)
                st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(1)) ^ row_swiz) * Int32(16), w4, w5, w6, w7)
                u0, u1, u2, u3 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(c, sc, bs, m2, mu_sc)
                st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(2)) ^ row_swiz) * Int32(16), u0, u1, u2, u3)
                u4, u5, u6, u7 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(d, sc, bs, m3, mu_sc)
                st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(3)) ^ row_swiz) * Int32(16), u4, u5, u6, u7)
            else:
                w0, w1, w2, w3 = u4x8_asym_f16_1024_fma_to_bf16x2x4(a, sc, bs)
                st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(0)) ^ row_swiz) * Int32(16), w0, w1, w2, w3)
                w4, w5, w6, w7 = u4x8_asym_f16_1024_fma_to_bf16x2x4(b, sc, bs)
                st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(1)) ^ row_swiz) * Int32(16), w4, w5, w6, w7)
                u0, u1, u2, u3 = u4x8_asym_f16_1024_fma_to_bf16x2x4(c, sc, bs)
                st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(2)) ^ row_swiz) * Int32(16), u0, u1, u2, u3)
                u4, u5, u6, u7 = u4x8_asym_f16_1024_fma_to_bf16x2x4(d, sc, bs)
                st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(3)) ^ row_swiz) * Int32(16), u4, u5, u6, u7)

    @cute.jit
    def _widen_quant_plane_v_workers(
        self,
        kv_head: Int32,
        s_raw_base: Int32,
        s_dst_base: Int32,
        s_meta_base: Int32,
        w_tid: Int32,
        w_stride: cutlass.Constexpr = 96,
        iters: cutlass.Constexpr = 3,
        s_hdr_v_base: Int32 = Int32(0),
    ):
        """Widen raw quantized V using V-worker warps (96 or 64 threads) concurrently with QK."""
        is_fp8: cutlass.Constexpr = self.scaled_records
        is_i8: cutlass.Constexpr = (not is_fp8) and (self.int_layout.v_fmt == "i8")
        if cutlass.const_expr(is_fp8 or is_i8):
            sub = w_tid & Int32(3)
            quad_base = w_tid & Int32(28)
            if cutlass.const_expr(is_fp8):
                for it in cutlass.range_constexpr(iters):
                    linear = w_tid + Int32(it * w_stride)
                    if cutlass.const_expr((it + 1) * w_stride <= 256) or (linear < Int32(256)):
                        tok = linear >> Int32(2)
                        vec16 = linear & Int32(3)
                        s_m = Float32(0.0)
                        if sub == Int32(0):
                            s_m = ld_shared_f32(s_meta_base + tok * Int32(16) + Int32(8))
                        sc = shfl_idx_f32(s_m, quad_base)
                        a, b, c, d = ld_shared_v4_u32(s_raw_base + linear * Int32(16))
                        c0 = (vec16 * Int32(2)) ^ (tok & Int32(7))
                        c1 = (vec16 * Int32(2) + Int32(1)) ^ (tok & Int32(7))
                        dst_row = s_dst_base + tok * Int32(128)
                        w0, w1, w2, w3 = _e4m3x8_scaled_bf16(a, b, sc)
                        st_shared_v4_u32(dst_row + c0 * Int32(16), w0, w1, w2, w3)
                        w4, w5, w6, w7 = _e4m3x8_scaled_bf16(c, d, sc)
                        st_shared_v4_u32(dst_row + c1 * Int32(16), w4, w5, w6, w7)
            else:
                for it in cutlass.range(Int32(iters), unroll=1):
                    linear = w_tid + it * Int32(w_stride)
                    if linear < Int32(256):
                        tok = linear >> Int32(2)
                        vec16 = linear & Int32(3)
                        s_m = Float32(0.0)
                        b_m = Float32(0.0)
                        if sub == Int32(0):
                            sw, zw = ld_shared_v2_u32(s_meta_base + tok * Int32(16) + Int32(8))
                            s_m, b_m = decode_packed_int_group_scale_f16_bias(
                                sw, zw, kv_head, Int32(0), self.int_layout, False
                            )
                        sc = shfl_idx_f32(s_m, quad_base)
                        bs = shfl_idx_f32(b_m, quad_base)
                        a, b, c, d = ld_shared_v4_u32(s_raw_base + linear * Int32(16))
                        c0 = (vec16 * Int32(2)) ^ (tok & Int32(7))
                        c1 = (vec16 * Int32(2) + Int32(1)) ^ (tok & Int32(7))
                        dst_row = s_dst_base + tok * Int32(128)
                        w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a, b, sc, bs)
                        st_shared_v4_u32(dst_row + c0 * Int32(16), w0, w1, w2, w3)
                        w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c, d, sc, bs)
                        st_shared_v4_u32(dst_row + c1 * Int32(16), w4, w5, w6, w7)
        else:
            half = w_tid & Int32(1)
            pair_base = w_tid & Int32(30)
            for it in cutlass.range_constexpr(2):
                linear = w_tid + Int32(it * w_stride)
                if cutlass.const_expr((it + 1) * w_stride <= 128) or (linear < Int32(128)):
                    tok = linear >> Int32(1)
                    s_m = Float32(0.0)
                    b_m = Float32(0.0)
                    if half == Int32(0):
                        sw, zw = ld_shared_v2_u32(s_meta_base + tok * Int32(16) + Int32(8))
                        s_m, b_m = decode_packed_int_group_scale_f16_bias(
                            sw, zw, kv_head, Int32(0), self.int_layout, False
                        )
                    sc = shfl_idx_f32(s_m, pair_base)
                    bs = shfl_idx_f32(b_m, pair_base)
                    a, b, c, d = ld_shared_v4_u32(s_raw_base + linear * Int32(16))
                    row_swiz = tok & Int32(7)
                    dst_row = s_dst_base + tok * Int32(128)
                    if cutlass.const_expr(self.v_is_bms):
                        hdr_slot = s_hdr_v_base + (tok >> Int32(4)) * Int32(48)
                        mu_sc = load_staged_sealkv_i4_scale(
                            hdr_slot + Int32(32), kv_head, self.hdr_layout.v_plane
                        )
                        m0, m1, m2, m3 = ld_shared_v4_u32(hdr_slot + half * Int32(16))
                        w0, w1, w2, w3 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(a, sc, bs, m0, mu_sc)
                        st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(0)) ^ row_swiz) * Int32(16), w0, w1, w2, w3)
                        w4, w5, w6, w7 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(b, sc, bs, m1, mu_sc)
                        st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(1)) ^ row_swiz) * Int32(16), w4, w5, w6, w7)
                        u0, u1, u2, u3 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(c, sc, bs, m2, mu_sc)
                        st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(2)) ^ row_swiz) * Int32(16), u0, u1, u2, u3)
                        u4, u5, u6, u7 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(d, sc, bs, m3, mu_sc)
                        st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(3)) ^ row_swiz) * Int32(16), u4, u5, u6, u7)
                    else:
                        w0, w1, w2, w3 = u4x8_asym_f16_1024_fma_to_bf16x2x4(a, sc, bs)
                        st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(0)) ^ row_swiz) * Int32(16), w0, w1, w2, w3)
                        w4, w5, w6, w7 = u4x8_asym_f16_1024_fma_to_bf16x2x4(b, sc, bs)
                        st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(1)) ^ row_swiz) * Int32(16), w4, w5, w6, w7)
                        u0, u1, u2, u3 = u4x8_asym_f16_1024_fma_to_bf16x2x4(c, sc, bs)
                        st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(2)) ^ row_swiz) * Int32(16), u0, u1, u2, u3)
                        u4, u5, u6, u7 = u4x8_asym_f16_1024_fma_to_bf16x2x4(d, sc, bs)
                        st_shared_v4_u32(dst_row + ((half * Int32(4) + Int32(3)) ^ row_swiz) * Int32(16), u4, u5, u6, u7)

    @cute.jit
    def _muse_qk_m0_score_mask(
        self,
        r_q0: cute.Tensor,
        r_q1: cute.Tensor,
        r_q2: cute.Tensor,
        r_q3: cute.Tensor,
        acc_s: cute.Tensor,
        s_k_cur_base: Int32,
        s_ctx_base: Int32,
        cur_tile: Int32,
        lane: Int32,
    ):
        """Compute single-row (``m0`` only) Muse D=64 QK scores, round at BF16 boundary, and apply causal/SWA mask."""
        b_row = lane & Int32(7)
        b_chunk = lane >> Int32(3)
        qk_bf16_swiz_warp(r_q0, r_q1, r_q2, r_q3, acc_s, s_k_cur_base, b_row, b_chunk, 64)
        group_id = lane >> Int32(2)
        tid_in_group = lane & Int32(3)
        valid0 = Int32(group_id < Int32(self.group)) if cutlass.const_expr(self.group < 8) else Int32(1)
        p_self = ld_shared_i64_off(s_ctx_base, 24)
        lo_tile = ld_shared_i64_off(s_ctx_base, 16)
        k0 = lo_tile + Int64(cur_tile) * Int64(64)
        klim0 = cutlass.select_(
            valid0 == Int32(0),
            Int32(-1),
            cutlass.select_(
                p_self >= k0 + Int64(63),
                Int32(63),
                cutlass.select_(p_self >= k0, Int32(p_self - k0), Int32(-1)),
            ),
        )
        kmin0 = Int32(0)
        if cutlass.const_expr(self.window > 0):
            kmin_raw = Int32(ld_shared_i64_off(s_ctx_base, 56)) - cur_tile * Int32(64)
            kmin0 = cutlass.select_(kmin_raw > Int32(0), kmin_raw, Int32(0))
        for nt in cutlass.range_constexpr(8):
            acc_s[nt * 4 + 0] = _bf16(_mul(_bf16(acc_s[nt * 4 + 0]), Float32(0.125)))
            acc_s[nt * 4 + 1] = _bf16(_mul(_bf16(acc_s[nt * 4 + 1]), Float32(0.125)))
        if cutlass.const_expr(self.window > 0):
            if (valid0 == Int32(0)) | (klim0 < Int32(63)) | (kmin0 > Int32(0)):
                for nt in cutlass.range_constexpr(8):
                    c0 = Int32(nt * 8) + tid_in_group * Int32(2)
                    c1 = c0 + Int32(1)
                    acc_s[nt * 4 + 0] = cutlass.select_((c0 > klim0) | (c0 < kmin0), -Float32.inf, acc_s[nt * 4 + 0])
                    acc_s[nt * 4 + 1] = cutlass.select_((c1 > klim0) | (c1 < kmin0), -Float32.inf, acc_s[nt * 4 + 1])
        else:
            if (valid0 == Int32(0)) | (klim0 < Int32(63)):
                for nt in cutlass.range_constexpr(8):
                    c0 = Int32(nt * 8) + tid_in_group * Int32(2)
                    c1 = c0 + Int32(1)
                    acc_s[nt * 4 + 0] = cutlass.select_(c0 > klim0, -Float32.inf, acc_s[nt * 4 + 0])
                    acc_s[nt * 4 + 1] = cutlass.select_(c1 > klim0, -Float32.inf, acc_s[nt * 4 + 1])

    @cute.jit
    def _muse_qk_score_mask(
        self,
        r_q0: cute.Tensor,
        r_q1: cute.Tensor,
        r_q2: cute.Tensor,
        r_q3: cute.Tensor,
        acc_s: cute.Tensor,
        s_k_cur_base: Int32,
        s_ctx_base: Int32,
        cur_tile: Int32,
        thread: Int32,
        ctx_meta_off: cutlass.Constexpr,
    ):
        """Compute Muse D=64 QK scores, round at BF16 boundary, and apply causal/SWA mask."""
        lane = thread & Int32(31)
        b_row = lane & Int32(7)
        b_chunk = lane >> Int32(3)
        qk_bf16_swiz_warp(r_q0, r_q1, r_q2, r_q3, acc_s, s_k_cur_base, b_row, b_chunk, 64)
        warp_id = thread >> Int32(5)
        group_id = lane >> Int32(2)
        tid_in_group = lane & Int32(3)
        m0 = warp_id * Int32(16) + group_id
        m1 = m0 + Int32(8)
        t_local0 = (warp_id * Int32(2)) if cutlass.const_expr(self.group == 8) else (m0 // Int32(self.group))
        t_local1 = (t_local0 + Int32(1)) if cutlass.const_expr(self.group == 8) else (m1 // Int32(self.group))
        chunk_tokens = ld_shared_i32(s_ctx_base + Int32(ctx_meta_off))
        valid0 = Int32(t_local0 < chunk_tokens)
        valid1 = Int32(t_local1 < chunk_tokens)
        p_self = ld_shared_i64_off(s_ctx_base, 24)
        lo_tile = ld_shared_i64_off(s_ctx_base, 16)
        rel_hi = p_self - (lo_tile + Int64(cur_tile) * Int64(64))
        rh_clamp = cutlass.select_(
            rel_hi >= Int64(63), Int64(63), cutlass.select_(rel_hi < Int64(-8), Int64(-8), rel_hi)
        )
        rh32 = Int32(rh_clamp)
        r0 = rh32 + t_local0
        r1 = rh32 + t_local1
        klim0 = cutlass.select_(
            valid0 == Int32(0),
            Int32(-1),
            cutlass.select_(r0 >= Int32(63), Int32(63), cutlass.select_(r0 >= Int32(0), r0, Int32(-1))),
        )
        klim1 = cutlass.select_(
            valid1 == Int32(0),
            Int32(-1),
            cutlass.select_(r1 >= Int32(63), Int32(63), cutlass.select_(r1 >= Int32(0), r1, Int32(-1))),
        )
        kmin0 = Int32(0)
        kmin1 = Int32(0)
        if cutlass.const_expr(self.window > 0):
            kmin_base = Int32(ld_shared_i64_off(s_ctx_base, 56)) - cur_tile * Int32(64)
            d0 = kmin_base + t_local0
            d1 = kmin_base + t_local1
            kmin0 = cutlass.select_(d0 > Int32(0), d0, Int32(0))
            kmin1 = cutlass.select_(d1 > Int32(0), d1, Int32(0))
        for nt in cutlass.range_constexpr(8):
            acc_s[nt * 4 + 0] = _bf16(_mul(_bf16(acc_s[nt * 4 + 0]), Float32(0.125)))
            acc_s[nt * 4 + 1] = _bf16(_mul(_bf16(acc_s[nt * 4 + 1]), Float32(0.125)))
            acc_s[nt * 4 + 2] = _bf16(_mul(_bf16(acc_s[nt * 4 + 2]), Float32(0.125)))
            acc_s[nt * 4 + 3] = _bf16(_mul(_bf16(acc_s[nt * 4 + 3]), Float32(0.125)))
        if cutlass.const_expr(self.window > 0):
            if (valid0 == Int32(0)) | (klim0 < Int32(63)) | (kmin0 > Int32(0)):
                for nt in cutlass.range_constexpr(8):
                    c0 = Int32(nt * 8) + tid_in_group * Int32(2)
                    c1 = c0 + Int32(1)
                    acc_s[nt * 4 + 0] = cutlass.select_((c0 > klim0) | (c0 < kmin0), -Float32.inf, acc_s[nt * 4 + 0])
                    acc_s[nt * 4 + 1] = cutlass.select_((c1 > klim0) | (c1 < kmin0), -Float32.inf, acc_s[nt * 4 + 1])
            if (valid1 == Int32(0)) | (klim1 < Int32(63)) | (kmin1 > Int32(0)):
                for nt in cutlass.range_constexpr(8):
                    c0 = Int32(nt * 8) + tid_in_group * Int32(2)
                    c1 = c0 + Int32(1)
                    acc_s[nt * 4 + 2] = cutlass.select_((c0 > klim1) | (c0 < kmin1), -Float32.inf, acc_s[nt * 4 + 2])
                    acc_s[nt * 4 + 3] = cutlass.select_((c1 > klim1) | (c1 < kmin1), -Float32.inf, acc_s[nt * 4 + 3])
        else:
            if (valid0 == Int32(0)) | (klim0 < Int32(63)):
                for nt in cutlass.range_constexpr(8):
                    c0 = Int32(nt * 8) + tid_in_group * Int32(2)
                    c1 = c0 + Int32(1)
                    acc_s[nt * 4 + 0] = cutlass.select_(c0 > klim0, -Float32.inf, acc_s[nt * 4 + 0])
                    acc_s[nt * 4 + 1] = cutlass.select_(c1 > klim0, -Float32.inf, acc_s[nt * 4 + 1])
            if (valid1 == Int32(0)) | (klim1 < Int32(63)):
                for nt in cutlass.range_constexpr(8):
                    c0 = Int32(nt * 8) + tid_in_group * Int32(2)
                    c1 = c0 + Int32(1)
                    acc_s[nt * 4 + 2] = cutlass.select_(c0 > klim1, -Float32.inf, acc_s[nt * 4 + 2])
                    acc_s[nt * 4 + 3] = cutlass.select_(c1 > klim1, -Float32.inf, acc_s[nt * 4 + 3])

    @cute.jit
    def _muse_m0_path(
        self,
        q: cute.Pointer,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        pt_t: cute.Tensor,
        out: cute.Pointer,
        partial_out: cute.Pointer,
        partial_lse: cute.Pointer,
        r_q0: cute.Tensor,
        r_q1: cute.Tensor,
        r_q2: cute.Tensor,
        r_q3: cute.Tensor,
        acc_o: cute.Tensor,
        kv_head: Int32,
        cur_k0_mod_in: Int32,
        step_mod: Int32,
        row_splits: Int32,
        my_tiles: Int32,
        splits: Int32,
        smem_base: Int32,
        s_ctx_base: Int32,
        thread: Int32,
        warp_id_q: Int32,
        lane: Int32,
        group_q: Int32,
        tid_q: Int32,
        is_bf16: cutlass.Constexpr,
        in_place_k_swiz: cutlass.Constexpr,
        OFF_K: cutlass.Constexpr,
        OFF_V: cutlass.Constexpr,
        OFF_K_RAW: cutlass.Constexpr,
        OFF_V_RAW: cutlass.Constexpr,
        OFF_META: cutlass.Constexpr,
        OFF_HDR_K: cutlass.Constexpr,
        OFF_HDR_V: cutlass.Constexpr,
        OFF_EP_INV: cutlass.Constexpr,
        OFF_P_1: cutlass.Constexpr,
        OFF_ALPHA_1: cutlass.Constexpr,
        CTX_META_OFF: cutlass.Constexpr,
        use_smem_work: cutlass.Constexpr = False,
        s_work_base: Int32 = Int32(0),
    ):
        """Fast 128-thread split-D PV path for single-token launches (``chunk_tokens == 1``)."""
        cur_k0_mod = cur_k0_mod_in
        m0_max = Float32(-Float32.inf)
        l0_sum = Float32(0.0)
        for i in cutlass.range_constexpr(4):
            acc_o[i] = Float32(0.0)
        v_row_1 = lane & Int32(15)
        v_row_lo_1 = lane & Int32(7)
        v_chunk_1 = lane >> Int32(4)
        q_row_idx = (
            Int64(ld_shared_i32(s_work_base))
            if cutlass.const_expr(use_smem_work)
            else Int64(cute.arch.block_idx()[0])
        )
        if my_tiles > Int32(0):
            cur_tile = Int32(cute.arch.block_idx()[2])
            if cutlass.const_expr(is_bf16):
                self._issue_bf16_stage(
                    cur_tile, Int32(0), cur_k0_mod, kv_head, cache, kv_step, pt_t,
                    smem_base + Int32(OFF_K), smem_base + Int32(OFF_V), s_ctx_base, thread,
                )
                cute.arch.cp_async_commit_group()
                if warp_id_q == Int32(0):
                    h0_q = kv_head * Int32(self.group) + group_q
                    v0_q = Int32(group_q < Int32(self.group)) if cutlass.const_expr(self.group < 8) else Int32(1)
                    load_q_regs_slice(
                        Int64(q.toint()), q_row_idx, Int32(0), Int32(0),
                        h0_q, Int32(0), v0_q, Int32(0), tid_q,
                        r_q0, r_q1, r_q2, r_q3, self.heads, 64, 64, 0,
                    )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                for local_idx in cutlass.range(my_tiles, unroll=1):
                    buf = local_idx & Int32(1)
                    next_tile = cur_tile + row_splits
                    has_next = (local_idx + Int32(1)) < my_tiles
                    if has_next:
                        next_k0_mod = cur_k0_mod + step_mod
                        if cutlass.const_expr(not self.paged):
                            next_k0_mod = cutlass.select_(
                                next_k0_mod >= Int32(self.ring_rows),
                                next_k0_mod - Int32(self.ring_rows),
                                next_k0_mod,
                            )
                        cur_k0_mod = next_k0_mod
                        self._issue_bf16_stage(
                            next_tile, Int32(1) - buf, next_k0_mod, kv_head, cache, kv_step, pt_t,
                            smem_base + Int32(OFF_K), smem_base + Int32(OFF_V), s_ctx_base, thread,
                        )
                        cute.arch.cp_async_commit_group()

                    s_k_cur = smem_base + Int32(OFF_K) + buf * Int32(8192)
                    if warp_id_q == Int32(0):
                        acc_s_1 = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
                        self._muse_qk_m0_score_mask(
                            r_q0, r_q1, r_q2, r_q3, acc_s_1, s_k_cur, s_ctx_base, cur_tile, lane
                        )
                        cute.arch.sync_warp()
                        m0_max, l0_sum = online_softmax_pack_m0_n64_sp(
                            acc_s_1, s_k_cur, s_k_cur + Int32(1024), lane,
                            m0_max, l0_sum, Float32(LOG2_E),
                        )
                    cute.arch.sync_threads()

                    if local_idx > Int32(0):
                        a0 = ld_shared_f32(s_k_cur + Int32(1024) + group_q * Int32(4))
                        if cute.arch.vote_any_sync(a0 != Float32(1.0)):
                            for i in cutlass.range_constexpr(4):
                                acc_o[i] = acc_o[i] * a0
                    pv_bf16_sp_m0_swiz_warp_slice(
                        s_k_cur, acc_o, smem_base + Int32(OFF_V) + buf * Int32(8192),
                        lane, v_row_1, v_row_lo_1, v_chunk_1, warp_id_q, 64, 1,
                    )
                    cur_tile = next_tile
                    if has_next:
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
            else:
                self._stage_quant_k_meta_v_cpasync(
                    cur_tile, cur_k0_mod, kv_head, cache, kv_step, pt_t,
                    smem_base + Int32(OFF_K_RAW), smem_base + Int32(OFF_V_RAW),
                    smem_base + Int32(OFF_META), s_ctx_base, thread, in_place_k=in_place_k_swiz,
                    s_hdr_k_base=smem_base + Int32(OFF_HDR_K),
                    s_hdr_v_base=smem_base + Int32(OFF_HDR_V),
                )
                if warp_id_q == Int32(0):
                    h0_q = kv_head * Int32(self.group) + group_q
                    v0_q = Int32(group_q < Int32(self.group)) if cutlass.const_expr(self.group < 8) else Int32(1)
                    load_q_regs_slice(
                        Int64(q.toint()), q_row_idx, Int32(0), Int32(0),
                        h0_q, Int32(0), v0_q, Int32(0), tid_q,
                        r_q0, r_q1, r_q2, r_q3, self.heads, 64, 64, 0,
                    )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                s_k_cur = smem_base + Int32(OFF_K)
                s_v_cur = smem_base + Int32(OFF_V)
                s_p_cur = smem_base + Int32(OFF_P_1)
                s_alpha_cur = smem_base + Int32(OFF_ALPHA_1)
                for local_idx in cutlass.range(my_tiles, unroll=1):
                    self._widen_quant_plane(
                        kv_head, smem_base + Int32(OFF_K_RAW), s_k_cur,
                        smem_base + Int32(OFF_META), thread, True, in_place_k=in_place_k_swiz,
                        s_hdr_base=smem_base + Int32(OFF_HDR_K),
                    )
                    cute.arch.sync_threads()

                    next_tile = cur_tile + row_splits
                    has_next = (local_idx + Int32(1)) < my_tiles
                    if warp_id_q == Int32(0):
                        acc_s_1 = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
                        self._muse_qk_m0_score_mask(
                            r_q0, r_q1, r_q2, r_q3, acc_s_1, s_k_cur, s_ctx_base, cur_tile, lane
                        )
                        m0_max, l0_sum = online_softmax_pack_m0_n64_sp(
                            acc_s_1, s_p_cur, s_alpha_cur, lane,
                            m0_max, l0_sum, Float32(LOG2_E),
                        )
                    else:
                        self._widen_quant_plane_v_workers(
                            kv_head, smem_base + Int32(OFF_V_RAW), s_v_cur,
                            smem_base + Int32(OFF_META), thread - Int32(32), 96, 3,
                            s_hdr_v_base=smem_base + Int32(OFF_HDR_V),
                        )
                    cute.arch.sync_threads()

                    if has_next:
                        next_k0_mod = cur_k0_mod + step_mod
                        if cutlass.const_expr(not self.paged):
                            next_k0_mod = cutlass.select_(
                                next_k0_mod >= Int32(self.ring_rows),
                                next_k0_mod - Int32(self.ring_rows),
                                next_k0_mod,
                            )
                        cur_k0_mod = next_k0_mod
                        self._stage_quant_k_meta_v_cpasync(
                            next_tile, next_k0_mod, kv_head, cache, kv_step, pt_t,
                            smem_base + Int32(OFF_K_RAW), smem_base + Int32(OFF_V_RAW),
                            smem_base + Int32(OFF_META), s_ctx_base, thread, in_place_k=in_place_k_swiz,
                            s_hdr_k_base=smem_base + Int32(OFF_HDR_K),
                            s_hdr_v_base=smem_base + Int32(OFF_HDR_V),
                        )

                    if local_idx > Int32(0):
                        a0 = ld_shared_f32(s_alpha_cur + group_q * Int32(4))
                        if cute.arch.vote_any_sync(a0 != Float32(1.0)):
                            for i in cutlass.range_constexpr(4):
                                acc_o[i] = acc_o[i] * a0
                    pv_bf16_sp_m0_swiz_warp_slice(
                        s_p_cur, acc_o, s_v_cur, lane, v_row_1, v_row_lo_1, v_chunk_1, warp_id_q, 64, 1
                    )
                    cur_tile = next_tile
                    if has_next:
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()

        ep_row0 = (
            Int64(ld_shared_i32(s_work_base))
            if cutlass.const_expr(use_smem_work)
            else Int64(cute.arch.block_idx()[0])
        )
        ep_split = Int32(cute.arch.block_idx()[2])
        ep_splits = ld_shared_i32(s_ctx_base + Int32(CTX_META_OFF + 4))
        ep_v0 = Int32(group_q < Int32(self.group)) if cutlass.const_expr(self.group < 8) else Int32(1)
        ep_h0 = kv_head * Int32(self.group) + group_q
        s_ep_inv = smem_base + Int32(OFF_EP_INV)
        if warp_id_q == Int32(0):
            inv0 = Float32(0.0)
            lse0 = -Float32.inf
            if my_tiles > Int32(0):
                inv0, lse0 = finalize_scale_m0_warp(
                    m0_max, l0_sum, ep_v0, Float32(0.0), False
                )
            if tid_q == Int32(0):
                st_shared_f32(s_ep_inv + group_q * Int32(4), inv0)
                if cutlass.const_expr(not self.direct) and (ep_v0 != Int32(0)):
                    lse_t = cute.make_tensor(partial_lse, cute.make_layout((Int64(1) << Int64(40),)))
                    row_s0 = ep_row0 * Int64(splits) + Int64(ep_split)
                    lse_t[row_s0 * Int64(self.heads) + Int64(ep_h0)] = lse0
        cute.arch.sync_threads()
        if ep_v0 != Int32(0):
            inv0 = ld_shared_f32(s_ep_inv + group_q * Int32(4))
            is_final_bf16 = Int32(1) if cutlass.const_expr(self.direct) else (
                cutlass.select_(ep_splits == Int32(1), Int32(1), Int32(0))
                if cutlass.const_expr(self.per_row_splits)
                else Int32(0)
            )
            col_off = Int64(warp_id_q * Int32(16)) + Int64(tid_q * Int32(2))
            if is_final_bf16 != Int32(0):
                ob0 = Int64(out.toint()) + ((ep_row0 * Int64(self.heads) + Int64(ep_h0)) * Int64(64) + col_off) * Int64(2)
                for nt in cutlass.range_constexpr(2):
                    st_global_u32(
                        ob0 + Int64(nt * 16),
                        pack_f32x2_to_bfloat2(acc_o[nt * 2 + 0] * inv0, acc_o[nt * 2 + 1] * inv0),
                    )
            else:
                row_s0 = ep_row0 * Int64(splits) + Int64(ep_split)
                pb0 = Int64(partial_out.toint()) + ((row_s0 * Int64(self.heads) + Int64(ep_h0)) * Int64(64) + col_off) * Int64(4)
                for nt in cutlass.range_constexpr(2):
                    st_global_v2_f32(
                        pb0 + Int64(nt * 32), acc_o[nt * 2 + 0] * inv0, acc_o[nt * 2 + 1] * inv0
                    )

    @cute.jit
    def _verify_work_item(
        self,
        q: cute.Pointer,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        pos_t: cute.Tensor,
        pt_t: cute.Tensor,
        first_t: cute.Tensor,
        ring_t: cute.Tensor,
        out: cute.Pointer,
        partial_out: cute.Pointer,
        partial_lse: cute.Pointer,
        table_stride: Int32,
        splits: Int32,
        row0: Int64,
        kv_head: Int32,
        split: Int32,
        p_self: Int64,
        row_splits: Int32,
        live_rows: Int32,
        thread: Int32,
        smem_base: Int32,
        s_work_base: Int32,
        max_chunk_tokens: cutlass.Constexpr,
        is_bf16: cutlass.Constexpr,
        in_place_k_swiz: cutlass.Constexpr,
        small_quant_sp: cutlass.Constexpr,
        OFF_K: cutlass.Constexpr,
        OFF_V: cutlass.Constexpr,
        OFF_K_RAW: cutlass.Constexpr,
        OFF_V_RAW: cutlass.Constexpr,
        OFF_META: cutlass.Constexpr,
        OFF_HDR_K: cutlass.Constexpr,
        OFF_HDR_V: cutlass.Constexpr,
        OFF_CTX: cutlass.Constexpr,
        CTX_META_OFF: cutlass.Constexpr,
        OFF_FLAG: cutlass.Constexpr,
        OFF_EP_INV: cutlass.Constexpr,
        OFF_P_1: cutlass.Constexpr,
        OFF_ALPHA_1: cutlass.Constexpr,
        use_smem_work: cutlass.Constexpr,
    ):
        ring_fast_mod: cutlass.Constexpr = (
            (max_chunk_tokens > 1)
            and ((max_chunk_tokens & (max_chunk_tokens - 1)) == 0)
            and ((self.ring_rows % max_chunk_tokens) == 0)
        )
        pm_self = Int32(0)
        if cutlass.const_expr((not self.paged) and (max_chunk_tokens > 1) and (not ring_fast_mod)):
            if p_self >= Int64(0):
                pm_self = Int32(p_self % Int64(self.ring_rows))

        non_leader = Int32(0)
        if cutlass.const_expr(max_chunk_tokens > 1):
            is_aligned = (
                ((p_self & Int64(max_chunk_tokens - 1)) != Int64(0))
                if cutlass.const_expr((max_chunk_tokens & (max_chunk_tokens - 1)) == 0)
                else ((p_self % Int64(max_chunk_tokens)) != Int64(0))
            )
            if (row0 > Int64(0)) & is_aligned:
                p_prev = Int64(pos_t[row0 - Int64(1)])
                pm_prev = cutlass.select_(pm_self > Int32(0), pm_self - Int32(1), Int32(self.ring_rows - 1))
                non_leader = self._muse_pair_mod_ok(
                    row0, p_self, p_prev, pm_self, pm_prev, first_t, ring_t, splits, max_chunk_tokens
                )
                if cutlass.const_expr(self.paged):
                    if (non_leader != Int32(0)) & (table_stride != Int32(0)):
                        base_prev = (row0 - Int64(1)) * Int64(table_stride)
                        base_cur = row0 * Int64(table_stride)
                        num_pages = Int32(p_self // Int64(self.page_rows)) + Int32(1)
                        num_pages_prev = Int32(p_prev // Int64(self.page_rows)) + Int32(1)
                        if (pt_t[base_prev] != pt_t[base_cur]) | (
                            pt_t[base_prev + Int64(num_pages_prev - Int32(1))]
                            != pt_t[base_cur + Int64(num_pages - Int32(1))]
                        ):
                            non_leader = Int32(0)
                        else:
                            if thread == Int32(0):
                                st_shared_i32(smem_base + Int32(OFF_FLAG), Int32(0))
                            cute.arch.sync_threads()
                            mismatch = Int32(0)
                            for it in cutlass.range((num_pages + Int32(127)) // Int32(128), unroll=1):
                                p_idx = Int32(it * 128) + thread
                                if p_idx < num_pages:
                                    if pt_t[base_prev + Int64(p_idx)] != pt_t[base_cur + Int64(p_idx)]:
                                        mismatch = Int32(1)
                            if mismatch != Int32(0):
                                atomic_add_shared_i32(smem_base + Int32(OFF_FLAG), Int32(1))
                            cute.arch.sync_threads()
                            non_leader = cutlass.select_(
                                ld_shared_i32(smem_base + Int32(OFF_FLAG)) == Int32(0), Int32(1), Int32(0))
                            # The leader-candidate phase may reuse this
                            # flag; wait for every warp's read.
                            cute.arch.sync_threads()

        if non_leader == Int32(0):
            if cutlass.const_expr((not self.paged) and ((max_chunk_tokens <= 1) or ring_fast_mod)):
                if p_self >= Int64(0):
                    pm_self = Int32(p_self % Int64(self.ring_rows))
            chunk_tokens = Int32(1)
            if cutlass.const_expr(max_chunk_tokens > 1):
                rem_chunk = (
                    (Int64(max_chunk_tokens) - (p_self & Int64(max_chunk_tokens - 1)))
                    if cutlass.const_expr((max_chunk_tokens & (max_chunk_tokens - 1)) == 0)
                    else (Int64(max_chunk_tokens) - (p_self % Int64(max_chunk_tokens)))
                )
                rem_rows = Int64(live_rows) - row0
                max_cand = Int32(cutlass.select_(rem_chunk < rem_rows, rem_chunk, rem_rows))
                if p_self < Int64(0):
                    max_cand = Int32(1)
                scalar_cand = Int32(1)
                sc_keep = Int32(1)
                pm_p = pm_self
                p_p = p_self
                for off in cutlass.range(Int32(1), max_cand, unroll=1):
                    if sc_keep != Int32(0):
                        r_c = row0 + Int64(off)
                        p_c = Int64(pos_t[r_c])
                        pm_c = Int32(0)
                        if cutlass.const_expr((not self.paged) and (not ring_fast_mod)):
                            pm_c = pm_p + Int32(1)
                            if pm_c >= Int32(self.ring_rows):
                                pm_c = pm_c - Int32(self.ring_rows)
                        if (
                            self._muse_pair_mod_ok(
                                r_c, p_c, p_p, pm_c, pm_p, first_t, ring_t, splits, max_chunk_tokens
                            )
                            != Int32(0)
                        ):
                            scalar_cand = off + Int32(1)
                            pm_p = pm_c
                            p_p = p_c
                        else:
                            sc_keep = Int32(0)

                chunk_tokens = scalar_cand
                if cutlass.const_expr(self.paged):
                    if (scalar_cand > Int32(1)) & (table_stride != Int32(0)):
                        if thread < Int32(8):
                            st_shared_i32(smem_base + Int32(OFF_FLAG) + thread * Int32(4), Int32(0))
                        cute.arch.sync_threads()
                        max_p = Int32(pos_t[row0 + Int64(scalar_cand - Int32(1))] // Int64(self.page_rows)) + Int32(1)
                        base0 = row0 * Int64(table_stride)
                        mismatches = Int32(0)
                        for it in cutlass.range((max_p + Int32(127)) // Int32(128), unroll=1):
                            p_idx = Int32(it * 128) + thread
                            if p_idx < max_p:
                                p_ref = pt_t[base0 + Int64(p_idx)]
                                for off in cutlass.range(Int32(1), scalar_cand, unroll=1):
                                    if p_idx <= Int32(pos_t[row0 + Int64(off)] // Int64(self.page_rows)):
                                        if pt_t[(row0 + Int64(off)) * Int64(table_stride) + Int64(p_idx)] != p_ref:
                                            mismatches = mismatches | (Int32(1) << off)
                        # Reduce locally before atomic publication; fully
                        # matching tables perform no atomic updates.
                        if mismatches != Int32(0):
                            for off in cutlass.range(Int32(1), scalar_cand, unroll=1):
                                if (mismatches & (Int32(1) << off)) != Int32(0):
                                    atomic_add_shared_i32(smem_base + Int32(OFF_FLAG) + off * Int32(4), Int32(1))
                        cute.arch.sync_threads()
                        chunk_tokens = Int32(1)
                        pt_keep = Int32(1)
                        for off in cutlass.range(Int32(1), scalar_cand, unroll=1):
                            if pt_keep != Int32(0):
                                if ld_shared_i32(smem_base + Int32(OFF_FLAG) + off * Int32(4)) == Int32(0):
                                    chunk_tokens = off + Int32(1)
                                else:
                                    pt_keep = Int32(0)

            s_ctx_base = smem_base + Int32(OFF_CTX)
            hi_max_p = cutlass.select_(p_self >= Int64(0), p_self + Int64(chunk_tokens - Int32(1)), Int64(-1))
            lo_tile_p = Int64(0)
            cur_k0_mod = Int32(0)
            step_mod = Int32(0)
            if cutlass.const_expr(self.paged):
                if thread == Int32(0):
                    st_shared_i64_off(s_ctx_base, 0, hi_max_p)
                    st_shared_i64_off(s_ctx_base, 8, row0 * Int64(table_stride))
                    st_shared_i64_off(s_ctx_base, 16, Int64(0))
                    st_shared_i64_off(s_ctx_base, 24, p_self)
                    st_shared_i32(s_ctx_base + Int32(32), chunk_tokens)
                    st_shared_i32(s_ctx_base + Int32(36), row_splits)
            else:
                lo_0_p = Int64(0)
                if p_self >= Int64(0):
                    lo_0_p = p_self - Int64(self.window - 1)
                    if lo_0_p < Int64(0):
                        lo_0_p = Int64(0)
                    lo_tile_p = (lo_0_p // Int64(64)) * Int64(64)
                step_first_p = Int64(first_t[row0])
                seq_start_p = p_self if step_first_p == row0 else Int64(pos_t[step_first_p])
                kmin_base_p = cutlass.select_(
                    p_self >= Int64(self.window - 1),
                    lo_0_p - lo_tile_p,
                    cutlass.select_(p_self >= Int64(0), p_self - Int64(self.window - 1), Int64(0)),
                )
                if thread == Int32(0):
                    st_shared_i64_off(s_ctx_base, 0, hi_max_p)
                    st_shared_i64_off(s_ctx_base, 8, lo_0_p)
                    st_shared_i64_off(s_ctx_base, 16, lo_tile_p)
                    st_shared_i64_off(s_ctx_base, 24, p_self)
                    st_shared_i64_off(s_ctx_base, 32, seq_start_p)
                    st_shared_i64_off(s_ctx_base, 40, step_first_p)
                    st_shared_i64_off(s_ctx_base, 48, Int64(ring_t[row0]) - Int64(pm_self))
                    st_shared_i64_off(s_ctx_base, 56, kmin_base_p)
                    st_shared_i32(s_ctx_base + Int32(64), chunk_tokens)
                    st_shared_i32(s_ctx_base + Int32(68), row_splits)
                lo_tile_mod_p = Int32(0)
                if lo_tile_p > Int64(0):
                    if cutlass.const_expr((self.window > 0) and (self.window + 63 <= self.ring_rows)):
                        dm = pm_self - Int32(p_self - lo_tile_p)
                        lo_tile_mod_p = cutlass.select_(dm < Int32(0), dm + Int32(self.ring_rows), dm)
                    else:
                        lo_tile_mod_p = Int32(lo_tile_p % Int64(self.ring_rows))
                if row_splits == Int32(1):
                    cur_k0_mod = lo_tile_mod_p
                    step_mod = Int32(64)
                else:
                    split_mod = (split * Int32(64)) % Int32(self.ring_rows)
                    cm = lo_tile_mod_p + split_mod
                    cur_k0_mod = cutlass.select_(cm >= Int32(self.ring_rows), cm - Int32(self.ring_rows), cm)
                    step_mod = (row_splits * Int32(64)) % Int32(self.ring_rows)

            tile_count = Int32(0)
            if p_self >= Int64(0):
                tile_count = Int32((hi_max_p - lo_tile_p + Int64(64)) // Int64(64))
            my_tiles = (tile_count - split + row_splits - Int32(1)) // row_splits
            cute.arch.sync_threads()

            warp_id_q = thread >> Int32(5)
            lane = thread & Int32(31)
            group_q = lane >> Int32(2)
            tid_q = lane & Int32(3)

            r_q0 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            r_q1 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            r_q2 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            r_q3 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)

            acc_o_cap: cutlass.Constexpr = (
                4 if (max_chunk_tokens == 1 and self.group <= 8) else (8 if small_quant_sp else 32)
            )
            acc_o = cute.make_rmem_tensor(cute.make_layout((acc_o_cap,)), Float32)

            if cutlass.const_expr((max_chunk_tokens == 1) and (self.group <= 8)):
                self._muse_m0_path(
                    q, cache, kv_step, pt_t, out, partial_out, partial_lse,
                    r_q0, r_q1, r_q2, r_q3, acc_o, kv_head, cur_k0_mod, step_mod,
                    row_splits, my_tiles, splits, smem_base, s_ctx_base, thread, warp_id_q, lane, group_q, tid_q,
                    is_bf16, in_place_k_swiz, OFF_K, OFF_V, OFF_K_RAW, OFF_V_RAW, OFF_META, OFF_HDR_K, OFF_HDR_V,
                    OFF_EP_INV, OFF_P_1, OFF_ALPHA_1, CTX_META_OFF,
                    use_smem_work=use_smem_work, s_work_base=s_work_base,
                )
            elif (chunk_tokens == Int32(1)) & cutlass.const_expr(self.group <= 8):
                self._muse_m0_path(
                    q, cache, kv_step, pt_t, out, partial_out, partial_lse,
                    r_q0, r_q1, r_q2, r_q3, acc_o, kv_head, cur_k0_mod, step_mod,
                    row_splits, my_tiles, splits, smem_base, s_ctx_base, thread, warp_id_q, lane, group_q, tid_q,
                    is_bf16, in_place_k_swiz, OFF_K, OFF_V, OFF_K_RAW, OFF_V_RAW, OFF_META, OFF_HDR_K, OFF_HDR_V,
                    OFF_EP_INV, OFF_P_1, OFF_ALPHA_1, CTX_META_OFF,
                    use_smem_work=use_smem_work, s_work_base=s_work_base,
                )
            elif cutlass.const_expr(small_quant_sp):
                m0_max = Float32(-Float32.inf)
                m1_max = Float32(-Float32.inf)
                l0_sum = Float32(0.0)
                l1_sum = Float32(0.0)
                v_row_s = lane & Int32(15)
                v_row_lo_s = lane & Int32(7)
                v_chunk_s = lane >> Int32(4)
                qk_active = Int32(warp_id_q == Int32(0))
                v_tid = thread - Int32(32)
                for i in cutlass.range_constexpr(8):
                    acc_o[i] = Float32(0.0)
                q_row_idx = (
                    Int64(ld_shared_i32(s_work_base))
                    if cutlass.const_expr(use_smem_work)
                    else Int64(cute.arch.block_idx()[0])
                )
                qm0 = group_q
                qm1 = group_q + Int32(8)
                q_tl0 = Int32(0) if cutlass.const_expr(self.group == 8) else (qm0 // Int32(self.group))
                q_tl1 = Int32(1) if cutlass.const_expr(self.group == 8) else (qm1 // Int32(self.group))
                q_h0 = (kv_head * Int32(8) + group_q) if cutlass.const_expr(self.group == 8) else (kv_head * Int32(self.group) + (qm0 % Int32(self.group)))
                q_h1 = q_h0 if cutlass.const_expr(self.group == 8) else (kv_head * Int32(self.group) + (qm1 % Int32(self.group)))
                q_v0 = Int32(q_tl0 < chunk_tokens)
                q_v1 = Int32(q_tl1 < chunk_tokens)

                if my_tiles > Int32(0):
                    cur_tile = Int32(cute.arch.block_idx()[2])
                    self._stage_quant_k_meta_v_cpasync(
                        cur_tile, cur_k0_mod, kv_head, cache, kv_step, pt_t,
                        smem_base + Int32(OFF_K_RAW), smem_base + Int32(OFF_V_RAW),
                        smem_base + Int32(OFF_META), s_ctx_base, thread,
                        s_hdr_k_base=smem_base + Int32(OFF_HDR_K),
                        s_hdr_v_base=smem_base + Int32(OFF_HDR_V),
                    )
                    if qk_active != Int32(0):
                        load_q_regs_slice(
                            Int64(q.toint()), q_row_idx, q_tl0, q_tl1, q_h0, q_h1, q_v0, q_v1,
                            tid_q, r_q0, r_q1, r_q2, r_q3, self.heads, 64, 64, 0,
                        )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    s_k_cur = smem_base + Int32(OFF_K)
                    s_v_cur = smem_base + Int32(OFF_V)
                    s_p_cur = smem_base + Int32(OFF_P_1)
                    s_alpha_cur = smem_base + Int32(OFF_ALPHA_1)
                    for local_idx in cutlass.range(my_tiles, unroll=1):
                        self._widen_quant_plane(
                            kv_head, smem_base + Int32(OFF_K_RAW), s_k_cur,
                            smem_base + Int32(OFF_META), thread, True,
                            s_hdr_base=smem_base + Int32(OFF_HDR_K),
                        )
                        cute.arch.sync_threads()

                        next_tile = cur_tile + row_splits
                        has_next = (local_idx + Int32(1)) < my_tiles
                        if qk_active != Int32(0):
                            acc_s = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
                            self._muse_qk_score_mask(
                                r_q0, r_q1, r_q2, r_q3, acc_s, s_k_cur,
                                s_ctx_base, cur_tile, thread, CTX_META_OFF,
                            )
                            m0_max, m1_max, l0_sum, l1_sum = online_softmax_pack_warp_n64_sp(
                                acc_s, s_p_cur, s_alpha_cur, lane,
                                m0_max, m1_max, l0_sum, l1_sum, Float32(LOG2_E),
                            )
                        else:
                            self._widen_quant_plane_v_workers(
                                kv_head, smem_base + Int32(OFF_V_RAW), s_v_cur,
                                smem_base + Int32(OFF_META), v_tid, 96, 3,
                                s_hdr_v_base=smem_base + Int32(OFF_HDR_V),
                            )
                        cute.arch.sync_threads()

                        if has_next:
                            next_k0_mod = cur_k0_mod + step_mod
                            if cutlass.const_expr(not self.paged):
                                next_k0_mod = cutlass.select_(
                                    next_k0_mod >= Int32(self.ring_rows),
                                    next_k0_mod - Int32(self.ring_rows),
                                    next_k0_mod,
                                )
                            cur_k0_mod = next_k0_mod
                            self._stage_quant_k_meta_v_cpasync(
                                next_tile, next_k0_mod, kv_head, cache, kv_step, pt_t,
                                smem_base + Int32(OFF_K_RAW), smem_base + Int32(OFF_V_RAW),
                                smem_base + Int32(OFF_META), s_ctx_base, thread,
                                s_hdr_k_base=smem_base + Int32(OFF_HDR_K),
                                s_hdr_v_base=smem_base + Int32(OFF_HDR_V),
                            )

                        if local_idx > Int32(0):
                            a0 = ld_shared_f32(s_alpha_cur + group_q * Int32(4))
                            if cute.arch.vote_any_sync(a0 != Float32(1.0)):
                                for nt in cutlass.range_constexpr(2):
                                    acc_o[nt * 4 + 0] = acc_o[nt * 4 + 0] * a0
                                    acc_o[nt * 4 + 1] = acc_o[nt * 4 + 1] * a0
                            a1 = ld_shared_f32(s_alpha_cur + (group_q + Int32(8)) * Int32(4))
                            if cute.arch.vote_any_sync(a1 != Float32(1.0)):
                                for nt in cutlass.range_constexpr(2):
                                    acc_o[nt * 4 + 2] = acc_o[nt * 4 + 2] * a1
                                    acc_o[nt * 4 + 3] = acc_o[nt * 4 + 3] * a1
                        pv_bf16_sp_swiz_warp_n64_slice(
                            s_p_cur, acc_o, s_v_cur, lane, v_row_s, v_row_lo_s, v_chunk_s, warp_id_q, 64, 1,
                        )
                        cur_tile = next_tile
                        if has_next:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()

                ep_row0 = (
                    Int64(ld_shared_i32(s_work_base))
                    if cutlass.const_expr(use_smem_work)
                    else Int64(cute.arch.block_idx()[0])
                )
                ep_split = Int32(cute.arch.block_idx()[2])
                ep_splits = ld_shared_i32(s_ctx_base + Int32(CTX_META_OFF + 4))
                s_ep_inv = smem_base + Int32(OFF_EP_INV)
                if qk_active != Int32(0):
                    inv0 = Float32(0.0)
                    inv1 = Float32(0.0)
                    lse0 = -Float32.inf
                    lse1 = -Float32.inf
                    if my_tiles > Int32(0):
                        inv0, inv1, lse0, lse1 = finalize_scale_warp(
                            m0_max, m1_max, l0_sum, l1_sum, q_v0, q_v1, Float32(0.0), Float32(0.0), False
                        )
                    if tid_q == Int32(0):
                        st_shared_f32(s_ep_inv + qm0 * Int32(4), inv0)
                        st_shared_f32(s_ep_inv + qm1 * Int32(4), inv1)
                        if cutlass.const_expr(not self.direct):
                            lse_t = cute.make_tensor(partial_lse, cute.make_layout((Int64(1) << Int64(40),)))
                            if q_v0 != Int32(0):
                                row_s0 = (ep_row0 + Int64(q_tl0)) * Int64(splits) + Int64(ep_split)
                                lse_t[row_s0 * Int64(self.heads) + Int64(q_h0)] = lse0
                            if q_v1 != Int32(0):
                                row_s1 = (ep_row0 + Int64(q_tl1)) * Int64(splits) + Int64(ep_split)
                                lse_t[row_s1 * Int64(self.heads) + Int64(q_h1)] = lse1
                cute.arch.sync_threads()

                inv0 = ld_shared_f32(s_ep_inv + qm0 * Int32(4))
                inv1 = ld_shared_f32(s_ep_inv + qm1 * Int32(4))
                is_final_bf16 = Int32(1) if cutlass.const_expr(self.direct) else (
                    cutlass.select_(ep_splits == Int32(1), Int32(1), Int32(0))
                    if cutlass.const_expr(self.per_row_splits)
                    else Int32(0)
                )
                col_off = Int64(warp_id_q * Int32(16)) + Int64(tid_q * Int32(2))
                if is_final_bf16 != Int32(0):
                    out_ptr = Int64(out.toint())
                    if q_v0 != Int32(0):
                        ob0 = out_ptr + (((ep_row0 + Int64(q_tl0)) * Int64(self.heads) + Int64(q_h0)) * Int64(64) + col_off) * Int64(2)
                        for nt in cutlass.range_constexpr(2):
                            st_global_u32(
                                ob0 + Int64(nt * 16),
                                pack_f32x2_to_bfloat2(acc_o[nt * 4 + 0] * inv0, acc_o[nt * 4 + 1] * inv0),
                            )
                    if q_v1 != Int32(0):
                        ob1 = out_ptr + (((ep_row0 + Int64(q_tl1)) * Int64(self.heads) + Int64(q_h1)) * Int64(64) + col_off) * Int64(2)
                        for nt in cutlass.range_constexpr(2):
                            st_global_u32(
                                ob1 + Int64(nt * 16),
                                pack_f32x2_to_bfloat2(acc_o[nt * 4 + 2] * inv1, acc_o[nt * 4 + 3] * inv1),
                            )
                else:
                    po_ptr = Int64(partial_out.toint())
                    if q_v0 != Int32(0):
                        row_s0 = (ep_row0 + Int64(q_tl0)) * Int64(splits) + Int64(ep_split)
                        pb0 = po_ptr + ((row_s0 * Int64(self.heads) + Int64(q_h0)) * Int64(64) + col_off) * Int64(4)
                        for nt in cutlass.range_constexpr(2):
                            st_global_v2_f32(
                                pb0 + Int64(nt * 32), acc_o[nt * 4 + 0] * inv0, acc_o[nt * 4 + 1] * inv0
                            )
                    if q_v1 != Int32(0):
                        row_s1 = (ep_row0 + Int64(q_tl1)) * Int64(splits) + Int64(ep_split)
                        pb1 = po_ptr + ((row_s1 * Int64(self.heads) + Int64(q_h1)) * Int64(64) + col_off) * Int64(4)
                        for nt in cutlass.range_constexpr(2):
                            st_global_v2_f32(
                                pb1 + Int64(nt * 32), acc_o[nt * 4 + 2] * inv1, acc_o[nt * 4 + 3] * inv1
                            )
            else:
                if cutlass.const_expr(is_bf16 or (not small_quant_sp)):
                    m0_max = Float32(-Float32.inf)
                    m1_max = Float32(-Float32.inf)
                    l0_sum = Float32(0.0)
                    l1_sum = Float32(0.0)
                    warp_active = Int32((warp_id_q * Int32(16)) < (chunk_tokens * Int32(self.group)))

                    if my_tiles > Int32(0):
                        cur_tile = Int32(cute.arch.block_idx()[2])
                        if cutlass.const_expr(is_bf16):
                            self._issue_bf16_stage(
                                cur_tile,
                                Int32(0),
                                cur_k0_mod,
                                kv_head,
                                cache,
                                kv_step,
                                pt_t,
                                smem_base + Int32(OFF_K),
                                smem_base + Int32(OFF_V),
                                s_ctx_base,
                                thread,
                            )
                            cute.arch.cp_async_commit_group()
                            if warp_active != Int32(0):
                                m0_q = warp_id_q * Int32(16) + group_q
                                m1_q = m0_q + Int32(8)
                                tl0_q = (warp_id_q * Int32(2)) if cutlass.const_expr(self.group == 8) else (m0_q // Int32(self.group))
                                tl1_q = (tl0_q + Int32(1)) if cutlass.const_expr(self.group == 8) else (m1_q // Int32(self.group))
                                h0_q = kv_head * Int32(8) + group_q if cutlass.const_expr(self.group == 8) else kv_head * Int32(self.group) + (m0_q % Int32(self.group))
                                h1_q = h0_q if cutlass.const_expr(self.group == 8) else kv_head * Int32(self.group) + (m1_q % Int32(self.group))
                                load_q_regs_slice(
                                    Int64(q.toint()),
                                    (
                                        Int64(ld_shared_i32(s_work_base))
                                        if cutlass.const_expr(use_smem_work)
                                        else Int64(cute.arch.block_idx()[0])
                                    ),
                                    tl0_q,
                                    tl1_q,
                                    h0_q,
                                    h1_q,
                                    Int32(tl0_q < chunk_tokens),
                                    Int32(tl1_q < chunk_tokens),
                                    tid_q,
                                    r_q0,
                                    r_q1,
                                    r_q2,
                                    r_q3,
                                    self.heads,
                                    64,
                                    64,
                                    0,
                                )
                            acc_o.fill(0.0)
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()

                            for local_idx in cutlass.range(my_tiles, unroll=1):
                                buf = local_idx & Int32(1)
                                has_next = (local_idx + Int32(1)) < my_tiles
                                if has_next:
                                    next_k0_mod = cur_k0_mod + step_mod
                                    if cutlass.const_expr(not self.paged):
                                        next_k0_mod = cutlass.select_(
                                            next_k0_mod >= Int32(self.ring_rows),
                                            next_k0_mod - Int32(self.ring_rows),
                                            next_k0_mod,
                                        )
                                    cur_k0_mod = next_k0_mod
                                    self._issue_bf16_stage(
                                        cur_tile + row_splits,
                                        Int32(1) - buf,
                                        next_k0_mod,
                                        kv_head,
                                        cache,
                                        kv_step,
                                        pt_t,
                                        smem_base + Int32(OFF_K),
                                        smem_base + Int32(OFF_V),
                                        s_ctx_base,
                                        thread,
                                    )
                                    cute.arch.cp_async_commit_group()

                                if warp_active != Int32(0):
                                    acc_s = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
                                    self._muse_qk_score_mask(
                                        r_q0, r_q1, r_q2, r_q3, acc_s,
                                        smem_base + Int32(OFF_K) + buf * Int32(8192),
                                        s_ctx_base, cur_tile, thread, CTX_META_OFF,
                                    )
                                    p_u32 = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
                                    m0_max, m1_max, l0_sum, l1_sum = online_softmax_pack_warp(
                                        acc_s, acc_o, p_u32, m0_max, m1_max, l0_sum, l1_sum, Float32(LOG2_E), 8
                                    )
                                    pv_bf16_rs_swiz_warp(
                                        p_u32, acc_o, smem_base + Int32(OFF_V) + buf * Int32(8192),
                                        lane & Int32(15), lane & Int32(7), lane >> Int32(4), 64, prefetch_v=False,
                                    )
                                    if m0_max == -Float32.inf:
                                        for nt in cutlass.range_constexpr(8):
                                            acc_o[nt * 4 + 0] = Float32(0.0)
                                            acc_o[nt * 4 + 1] = Float32(0.0)
                                    if m1_max == -Float32.inf:
                                        for nt in cutlass.range_constexpr(8):
                                            acc_o[nt * 4 + 2] = Float32(0.0)
                                            acc_o[nt * 4 + 3] = Float32(0.0)

                                if has_next:
                                    cur_tile = cur_tile + row_splits
                                    cute.arch.cp_async_wait_group(0)
                                    cute.arch.sync_threads()
                        else:
                            self._stage_quant_k_meta_v_cpasync(
                                cur_tile, cur_k0_mod, kv_head, cache, kv_step, pt_t,
                                smem_base + Int32(OFF_K_RAW), smem_base + Int32(OFF_V_RAW), smem_base + Int32(OFF_META),
                                s_ctx_base, thread,
                                s_hdr_k_base=smem_base + Int32(OFF_HDR_K),
                                s_hdr_v_base=smem_base + Int32(OFF_HDR_V),
                            )
                            if warp_active != Int32(0):
                                m0_q = warp_id_q * Int32(16) + group_q
                                m1_q = m0_q + Int32(8)
                                tl0_q = (warp_id_q * Int32(2)) if cutlass.const_expr(self.group == 8) else (m0_q // Int32(self.group))
                                tl1_q = (tl0_q + Int32(1)) if cutlass.const_expr(self.group == 8) else (m1_q // Int32(self.group))
                                h0_q = kv_head * Int32(8) + group_q if cutlass.const_expr(self.group == 8) else kv_head * Int32(self.group) + (m0_q % Int32(self.group))
                                h1_q = h0_q if cutlass.const_expr(self.group == 8) else kv_head * Int32(self.group) + (m1_q % Int32(self.group))
                                load_q_regs_slice(
                                    Int64(q.toint()),
                                    (
                                        Int64(ld_shared_i32(s_work_base))
                                        if cutlass.const_expr(use_smem_work)
                                        else Int64(cute.arch.block_idx()[0])
                                    ),
                                    tl0_q,
                                    tl1_q,
                                    h0_q,
                                    h1_q,
                                    Int32(tl0_q < chunk_tokens),
                                    Int32(tl1_q < chunk_tokens),
                                    tid_q,
                                    r_q0,
                                    r_q1,
                                    r_q2,
                                    r_q3,
                                    self.heads,
                                    64,
                                    64,
                                    0,
                                )
                            acc_o.fill(0.0)
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()

                            for local_idx in cutlass.range(my_tiles, unroll=1):
                                self._widen_quant_plane(
                                    kv_head, smem_base + Int32(OFF_K_RAW), smem_base + Int32(OFF_K),
                                    smem_base + Int32(OFF_META), thread, True,
                                    s_hdr_base=smem_base + Int32(OFF_HDR_K),
                                )
                                self._widen_quant_plane(
                                    kv_head, smem_base + Int32(OFF_V_RAW), smem_base + Int32(OFF_V),
                                    smem_base + Int32(OFF_META), thread, False,
                                    s_hdr_base=smem_base + Int32(OFF_HDR_V),
                                )
                                cute.arch.sync_threads()

                                has_next = (local_idx + Int32(1)) < my_tiles
                                if has_next:
                                    next_k0_mod = cur_k0_mod + step_mod
                                    if cutlass.const_expr(not self.paged):
                                        next_k0_mod = cutlass.select_(
                                            next_k0_mod >= Int32(self.ring_rows),
                                            next_k0_mod - Int32(self.ring_rows),
                                            next_k0_mod,
                                        )
                                    cur_k0_mod = next_k0_mod
                                    self._stage_quant_k_meta_v_cpasync(
                                        cur_tile + row_splits, next_k0_mod, kv_head, cache, kv_step, pt_t,
                                        smem_base + Int32(OFF_K_RAW), smem_base + Int32(OFF_V_RAW),
                                        smem_base + Int32(OFF_META), s_ctx_base, thread,
                                        s_hdr_k_base=smem_base + Int32(OFF_HDR_K),
                                        s_hdr_v_base=smem_base + Int32(OFF_HDR_V),
                                    )

                                if warp_active != Int32(0):
                                    acc_s = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
                                    self._muse_qk_score_mask(
                                        r_q0, r_q1, r_q2, r_q3, acc_s, smem_base + Int32(OFF_K),
                                        s_ctx_base, cur_tile, thread, CTX_META_OFF,
                                    )
                                    p_u32 = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
                                    m0_max, m1_max, l0_sum, l1_sum = online_softmax_pack_warp(
                                        acc_s, acc_o, p_u32, m0_max, m1_max, l0_sum, l1_sum, Float32(LOG2_E), 8
                                    )
                                    pv_bf16_rs_swiz_warp(
                                        p_u32, acc_o, smem_base + Int32(OFF_V),
                                        lane & Int32(15), lane & Int32(7), lane >> Int32(4), 64, prefetch_v=False,
                                    )
                                    if m0_max == -Float32.inf:
                                        for nt in cutlass.range_constexpr(8):
                                            acc_o[nt * 4 + 0] = Float32(0.0)
                                            acc_o[nt * 4 + 1] = Float32(0.0)
                                    if m1_max == -Float32.inf:
                                        for nt in cutlass.range_constexpr(8):
                                            acc_o[nt * 4 + 2] = Float32(0.0)
                                            acc_o[nt * 4 + 3] = Float32(0.0)

                                if has_next:
                                    cur_tile = cur_tile + row_splits
                                    cute.arch.cp_async_wait_group(0)
                                    cute.arch.sync_threads()
                    else:
                        acc_o.fill(0.0)

                    if warp_active != Int32(0):
                        ep_row0 = (
                            Int64(ld_shared_i32(s_work_base))
                            if cutlass.const_expr(use_smem_work)
                            else Int64(cute.arch.block_idx()[0])
                        )
                        ep_split = Int32(cute.arch.block_idx()[2])
                        ep_chunk = ld_shared_i32(s_ctx_base + Int32(CTX_META_OFF))
                        ep_splits = ld_shared_i32(s_ctx_base + Int32(CTX_META_OFF + 4))
                        ep_m0 = warp_id_q * Int32(16) + group_q
                        ep_m1 = ep_m0 + Int32(8)
                        ep_tl0 = (warp_id_q * Int32(2)) if cutlass.const_expr(self.group == 8) else (ep_m0 // Int32(self.group))
                        ep_tl1 = (ep_tl0 + Int32(1)) if cutlass.const_expr(self.group == 8) else (ep_m1 // Int32(self.group))
                        ep_h0 = kv_head * Int32(8) + group_q if cutlass.const_expr(self.group == 8) else kv_head * Int32(self.group) + (ep_m0 % Int32(self.group))
                        ep_h1 = ep_h0 if cutlass.const_expr(self.group == 8) else kv_head * Int32(self.group) + (ep_m1 % Int32(self.group))
                        ep_v0 = Int32(ep_tl0 < ep_chunk)
                        ep_v1 = Int32(ep_tl1 < ep_chunk)
                        is_final_bf16 = Int32(1) if cutlass.const_expr(self.direct) else (
                            cutlass.select_(ep_splits == Int32(1), Int32(1), Int32(0))
                            if cutlass.const_expr(self.per_row_splits)
                            else Int32(0)
                        )
                        inv0 = Float32(0.0)
                        inv1 = Float32(0.0)
                        lse0 = -Float32.inf
                        lse1 = -Float32.inf
                        if my_tiles > Int32(0):
                            inv0, inv1, lse0, lse1 = finalize_scale_warp(
                                m0_max, m1_max, l0_sum, l1_sum, ep_v0, ep_v1, Float32(0.0), Float32(0.0), False
                            )
                        if cutlass.const_expr(not self.direct) and (tid_q == Int32(0)):
                            lse_t = cute.make_tensor(partial_lse, cute.make_layout((Int64(1) << Int64(40),)))
                            if ep_v0 != Int32(0):
                                row_s0 = (ep_row0 + Int64(ep_tl0)) * Int64(splits) + Int64(ep_split)
                                lse_t[row_s0 * Int64(self.heads) + Int64(ep_h0)] = lse0
                            if ep_v1 != Int32(0):
                                row_s1 = (ep_row0 + Int64(ep_tl1)) * Int64(splits) + Int64(ep_split)
                                lse_t[row_s1 * Int64(self.heads) + Int64(ep_h1)] = lse1
                        col_off = Int64(tid_q * Int32(2))
                        if is_final_bf16 != Int32(0):
                            out_ptr = Int64(out.toint())
                            if ep_v0 != Int32(0):
                                ob0 = out_ptr + (((ep_row0 + Int64(ep_tl0)) * Int64(self.heads) + Int64(ep_h0)) * Int64(64) + col_off) * Int64(2)
                                for nt in cutlass.range_constexpr(8):
                                    st_global_u32(
                                        ob0 + Int64(nt * 16),
                                        pack_f32x2_to_bfloat2(acc_o[nt * 4 + 0] * inv0, acc_o[nt * 4 + 1] * inv0),
                                    )
                            if ep_v1 != Int32(0):
                                ob1 = out_ptr + (((ep_row0 + Int64(ep_tl1)) * Int64(self.heads) + Int64(ep_h1)) * Int64(64) + col_off) * Int64(2)
                                for nt in cutlass.range_constexpr(8):
                                    st_global_u32(
                                        ob1 + Int64(nt * 16),
                                        pack_f32x2_to_bfloat2(acc_o[nt * 4 + 2] * inv1, acc_o[nt * 4 + 3] * inv1),
                                    )
                        else:
                            po_ptr = Int64(partial_out.toint())
                            if ep_v0 != Int32(0):
                                row_s0 = (ep_row0 + Int64(ep_tl0)) * Int64(splits) + Int64(ep_split)
                                pb0 = po_ptr + ((row_s0 * Int64(self.heads) + Int64(ep_h0)) * Int64(64) + col_off) * Int64(4)
                                for nt in cutlass.range_constexpr(8):
                                    st_global_v2_f32(
                                        pb0 + Int64(nt * 32), acc_o[nt * 4 + 0] * inv0, acc_o[nt * 4 + 1] * inv0
                                    )
                            if ep_v1 != Int32(0):
                                row_s1 = (ep_row0 + Int64(ep_tl1)) * Int64(splits) + Int64(ep_split)
                                pb1 = po_ptr + ((row_s1 * Int64(self.heads) + Int64(ep_h1)) * Int64(64) + col_off) * Int64(4)
                                for nt in cutlass.range_constexpr(8):
                                    st_global_v2_f32(
                                        pb1 + Int64(nt * 32), acc_o[nt * 4 + 2] * inv1, acc_o[nt * 4 + 3] * inv1
                                    )

    @cute.kernel
    def verify_kernel(
        self,
        q: cute.Pointer,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        ring_slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        partial_out: cute.Pointer,
        partial_lse: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        splits: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Fused Muse D=64 decode/verify kernel with per-row splits and M-burst coalescing."""
        small_swa: cutlass.Constexpr = (
            (not self.per_row_splits) and (self.window > 0) and (self.window <= 1024) and (self.group <= 8)
        )
        max_chunk_tokens: cutlass.Constexpr = (
            1 if small_swa else (8 if self.group <= 8 else (64 // self.group))
        )
        is_bf16: cutlass.Constexpr = (not self.scaled_records) and (self.int_layout is None)
        in_place_k_swiz: cutlass.Constexpr = (
            (max_chunk_tokens == 1)
            and (self.group <= 8)
            and (not self.scaled_records)
            and (self.int_layout is not None)
            and (self.int_layout.k_fmt == "i8")
        )
        k_raw_bytes: cutlass.Constexpr = (
            0
            if in_place_k_swiz
            else (
                4096
                if (self.scaled_records or (self.int_layout is not None and self.int_layout.k_fmt == "i8"))
                else 2048
            )
        )
        v_raw_bytes: cutlass.Constexpr = (
            4096 if (self.scaled_records or (self.int_layout is not None and self.int_layout.v_fmt == "i8")) else 2048
        )
        small_quant_sp: cutlass.Constexpr = (
            (not is_bf16) and (max_chunk_tokens > 1) and ((max_chunk_tokens * self.group) <= 16)
        )
        OFF_K: cutlass.Constexpr = 0
        OFF_V: cutlass.Constexpr = 16384 if is_bf16 else 8192
        OFF_K_RAW: cutlass.Constexpr = OFF_K if in_place_k_swiz else 16384
        OFF_V_RAW: cutlass.Constexpr = 16384 if in_place_k_swiz else (OFF_K_RAW + k_raw_bytes)
        OFF_META: cutlass.Constexpr = 0 if is_bf16 else (OFF_V_RAW + v_raw_bytes)
        hdr_k_bytes: cutlass.Constexpr = 192 if self.k_is_bms else 0
        hdr_v_bytes: cutlass.Constexpr = 192 if self.v_is_bms else 0
        OFF_HDR_K: cutlass.Constexpr = 0 if is_bf16 else (OFF_META + 1024)
        OFF_HDR_V: cutlass.Constexpr = OFF_HDR_K + hdr_k_bytes
        OFF_CTX: cutlass.Constexpr = 32768 if is_bf16 else (OFF_HDR_V + hdr_v_bytes)
        CTX_META_OFF: cutlass.Constexpr = 32 if self.paged else 64
        OFF_FLAG: cutlass.Constexpr = OFF_CTX + (40 if self.paged else 72)
        OFF_EP_INV: cutlass.Constexpr = OFF_FLAG + 32
        ep_inv_bytes: cutlass.Constexpr = 64
        sp_bytes: cutlass.Constexpr = 2048 if small_quant_sp else 1024
        alpha_bytes: cutlass.Constexpr = 64
        OFF_P_1: cutlass.Constexpr = 0 if is_bf16 else (_ceil(OFF_EP_INV + ep_inv_bytes, 128) * 128)
        OFF_ALPHA_1: cutlass.Constexpr = 0 if is_bf16 else (OFF_P_1 + sp_bytes)
        SMEM_BYTES_BASE: cutlass.Constexpr = (OFF_EP_INV + 64) if is_bf16 else (OFF_ALPHA_1 + alpha_bytes)

        if cutlass.const_expr(live_rows_ptr is None or (not self.per_row_splits)):
            block, kv_head_idx, split_idx = cute.arch.block_idx()
            live_rows = rows
            if cutlass.const_expr(live_rows_ptr is not None):
                live_rows = load_live_rows(rows, live_rows_ptr)
                if Int32(block) >= live_rows:
                    exit_thread()
            thread = Int32(cute.arch.thread_idx()[0])
            kv_head = Int32(kv_head_idx)
            row0 = Int64(block)
            split = Int32(split_idx)

            pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
            pt_t = cute.make_tensor(page_table, cute.make_layout((Int64(1) << Int64(50),)))
            first_t = cute.make_tensor(seq_first, cute.make_layout((Int64(rows),)))
            ring_t = cute.make_tensor(ring_slots, cute.make_layout((Int64(rows),)))

            p_self = Int64(pos_t[row0])
            row_splits = Int32(1)
            if cutlass.const_expr(self.per_row_splits):
                row_splits = row_split_count(
                    cutlass.select_(p_self >= Int64(0), p_self, Int64(0)),
                    splits,
                    self.split_chunk,
                    self.window,
                )

            if split < row_splits:
                allocator = cutlass.utils.SmemAllocator()
                smem_u8 = allocator.allocate_tensor(
                    element_type=cutlass.Uint8, layout=cute.make_layout((SMEM_BYTES_BASE,)), byte_alignment=128
                )
                smem_base = shared_ptr_to_u32(smem_u8.iterator)
                self._verify_work_item(
                    q, cache, kv_step, pos_t, pt_t, first_t, ring_t,
                    out, partial_out, partial_lse, table_stride, splits,
                    row0, kv_head, split, p_self, row_splits, live_rows, thread, smem_base, Int32(0),
                    max_chunk_tokens, is_bf16, in_place_k_swiz, small_quant_sp,
                    OFF_K, OFF_V, OFF_K_RAW, OFF_V_RAW, OFF_META, OFF_HDR_K, OFF_HDR_V, OFF_CTX, CTX_META_OFF,
                    OFF_FLAG, OFF_EP_INV, OFF_P_1, OFF_ALPHA_1, False,
                )
        else:
            block, kv_head_idx, split_idx = cute.arch.block_idx()
            live_rows_init = load_live_rows(rows, live_rows_ptr)
            if Int32(block) >= live_rows_init:
                exit_thread()
            thread = Int32(cute.arch.thread_idx()[0])
            OFF_WORK: cutlass.Constexpr = _ceil(SMEM_BYTES_BASE, 16) * 16
            SMEM_BYTES: cutlass.Constexpr = OFF_WORK + 16
            allocator = cutlass.utils.SmemAllocator()
            smem_u8 = allocator.allocate_tensor(
                element_type=cutlass.Uint8, layout=cute.make_layout((SMEM_BYTES,)), byte_alignment=128
            )
            smem_base = shared_ptr_to_u32(smem_u8.iterator)
            s_work_base = smem_base + Int32(OFF_WORK)
            if thread == Int32(0):
                st_shared_i32(s_work_base, Int32(block))
                st_shared_i32(s_work_base + Int32(4), live_rows_init)
            cute.arch.sync_threads()
            while ld_shared_i32(s_work_base) < ld_shared_i32(s_work_base + Int32(4)):
                row0 = Int64(ld_shared_i32(s_work_base))
                live_rows = ld_shared_i32(s_work_base + Int32(4))
                kv_head = Int32(cute.arch.block_idx()[1])
                split = Int32(cute.arch.block_idx()[2])
                pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
                pt_t = cute.make_tensor(page_table, cute.make_layout((Int64(1) << Int64(50),)))
                first_t = cute.make_tensor(seq_first, cute.make_layout((Int64(rows),)))
                ring_t = cute.make_tensor(ring_slots, cute.make_layout((Int64(rows),)))
                p_self = Int64(pos_t[row0])
                row_splits = Int32(1)
                if cutlass.const_expr(self.per_row_splits):
                    row_splits = row_split_count(
                        cutlass.select_(p_self >= Int64(0), p_self, Int64(0)),
                        splits,
                        self.split_chunk,
                        self.window,
                    )
                if split < row_splits:
                    self._verify_work_item(
                        q, cache, kv_step, pos_t, pt_t, first_t, ring_t,
                        out, partial_out, partial_lse, table_stride, splits,
                        row0, kv_head, split, p_self, row_splits, live_rows, thread, smem_base, s_work_base,
                        max_chunk_tokens, is_bf16, in_place_k_swiz, small_quant_sp,
                        OFF_K, OFF_V, OFF_K_RAW, OFF_V_RAW, OFF_META, OFF_HDR_K, OFF_HDR_V, OFF_CTX, CTX_META_OFF,
                        OFF_FLAG, OFF_EP_INV, OFF_P_1, OFF_ALPHA_1, True,
                    )
                cute.arch.sync_threads()
                if thread == Int32(0):
                    cur_live = ld_shared_i32(s_work_base + Int32(4))
                    next_row64 = Int64(ld_shared_i32(s_work_base)) + Int64(cute.arch.grid_dim()[0])
                    st_shared_i32(
                        s_work_base,
                        cutlass.select_(next_row64 < Int64(cur_live), Int32(next_row64), cur_live),
                    )
                cute.arch.sync_threads()


def _align(value):
    return (int(value) + 1023) // 1024 * 1024


class FullAttention:
    def __init__(self, heads, kv_heads, kv_cache="bf16", max_splits=1, split_chunk=0):
        # Scaling is performed before the softmax, including its BF16 boundary.
        self.heads, self.max_splits = heads, int(max_splits)
        per_row = self.max_splits > 1
        self.attn = MuseGqaAttention(heads=heads, kv_heads=kv_heads, tokens=1, window=0,
            paged=True, sink=False, direct=not per_row, softmax_scale=1.0, head=64, v_head=64,
            scaled_records=kv_cache == "fp8", kv_int=kv_cache if kv_cache in GQA_ALL_INT_FORMATS else None,
            per_row_splits=per_row, split_chunk=split_chunk if per_row else 0,
            split_cap=self.max_splits if per_row else 0)
        self.merge = (MimoRowSplitMerge(heads=heads, v_head=64, split_chunk=split_chunk, split_cap=self.max_splits)
                      if per_row else None)

    @cute.jit
    def run(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
            out: cute.Pointer, scratch: cute.Pointer, rows: Int32, table_stride: Int32, splits: Int32,
            stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.merge is not None):
            # The split count is each row's own (row_split_count); the cap is a compile constant.
            # ``splits`` is the grid depth: outside 1..max_splits it means the cap.
            depth = splits
            if (depth < Int32(1)) | (depth > Int32(self.max_splits)):
                depth = Int32(self.max_splits)
            # Scratch: FP32 partials [rows, max_splits, heads, 64], then LSE [rows, max_splits, heads].
            base = Int64(scratch.toint())
            size = Int64(rows) * Int64(self.max_splits * self.heads * 64 * 4)
            partial = cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16)
            lse = cute.make_ptr(Float32, base + (size + Int64(1023)) // Int64(1024) * Int64(1024),
                                cute.AddressSpace.gmem, assumed_align=16)
            self.attn._launch(q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q, out,
                              partial, lse, rows, table_stride, depth, stream, live_rows_ptr=live_rows_ptr)
            self.merge._launch(partial, lse, positions, out, rows, depth, stream, live_rows_ptr=live_rows_ptr)
        else:
            f32 = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
            self.attn._launch(q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q, out,
                              f32, f32, rows, table_stride, Int32(1), stream, live_rows_ptr=live_rows_ptr)


class FullPrefill(FullAttention):
    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, table_stride: Int32, stream: cuda.CUstream):
        self.run(q, kv_cache, positions, page_table, out, scratch, rows, table_stride, Int32(1), stream)


class FullDecode(FullAttention):
    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, table_stride: Int32, splits: Int32,
                 stream: cuda.CUstream):
        # A row's reduction order comes from its own position only. Under row splits ``splits``
        # is the grid depth: at least the largest row split count in the launch (0: the cap).
        self.run(q, kv_cache, positions, page_table, out, scratch, rows, table_stride, splits, stream)


class _FullDecodeLive:
    def __init__(self, inner: FullDecode):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self.inner.run(q, kv_cache, positions, page_table, out, scratch, rows, table_stride, splits, stream,
                       live_rows_ptr=live_rows_ptr)


class SwaAttention:
    def __init__(self, heads, kv_heads, ring_rows, window, kv_cache="bf16", max_splits=1, split_chunk=0):
        self.heads, self.max_splits = heads, int(max_splits)
        per_row = self.max_splits > 1
        self.attn = MuseGqaAttention(heads=heads, kv_heads=kv_heads, tokens=1, window=window,
            paged=False, sink=False, direct=not per_row, softmax_scale=1.0, ring_rows=ring_rows,
            head=64, v_head=64, scaled_records=kv_cache == "fp8", kv_int=kv_cache if kv_cache in GQA_INT_FORMATS else None,
            per_row_splits=per_row, split_chunk=split_chunk if per_row else 0,
            split_cap=self.max_splits if per_row else 0)
        self.merge = (MimoRowSplitMerge(heads=heads, v_head=64, split_chunk=split_chunk,
                                        split_cap=self.max_splits, window=window)
                      if per_row else None)

    @cute.jit
    def _launch(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                ring_slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.merge is not None):
            base = Int64(scratch.toint())
            size = Int64(rows) * Int64(self.max_splits * self.heads * 64 * 4)
            partial = cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16)
            lse = cute.make_ptr(Float32, base + (size + Int64(1023)) // Int64(1024) * Int64(1024),
                                cute.AddressSpace.gmem, assumed_align=16)
            self.attn._launch(q, ring, kv_step, positions, seq_first, ring_slots, seq_first, q, out,
                              partial, lse, rows, Int32(0), Int32(self.max_splits), stream,
                              live_rows_ptr=live_rows_ptr)
            self.merge._launch(partial, lse, positions, out, rows, Int32(self.max_splits), stream,
                               live_rows_ptr=live_rows_ptr)
        else:
            f32 = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
            self.attn._launch(q, ring, kv_step, positions, seq_first, ring_slots, seq_first, q, out,
                              f32, f32, rows, Int32(0), Int32(1), stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(q, kv_step, ring, positions, ring_slots, seq_first, out, scratch, rows, stream)


class _SwaAttentionLive:
    def __init__(self, inner: SwaAttention):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(q, kv_step, ring, positions, ring_slots, seq_first, out, scratch, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _SwaCommitLive:
    def __init__(self, inner: MimoRingCommit):
        self.inner = inner

    @cute.jit
    def __call__(self, kv_step: cute.Pointer, ring: cute.Pointer, ring_slots: cute.Pointer,
                 seq_first: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(kv_step, ring, ring_slots, seq_first, rows, stream, live_rows_ptr=live_rows_ptr)


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


def _check(heads, max_rows):
    if heads not in (64, 128) or max_rows <= 0:
        raise ValueError("Muse requires heads 64/128 and positive max_rows")
    return heads // 8


def _record_bytes(kv_heads, kind, kv_cache):
    if kv_cache == "bf16":
        return kv_heads * 256
    if kv_cache == "fp8":
        return kv_heads * 136
    if kv_cache in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_cache!r} (+RHT_128) is not supported for Muse head_dim=64"
        )
    if kv_cache not in GQA_ALL_INT_FORMATS:
        raise ValueError(
            f"Muse does not support integer KV format {kv_cache!r}; supported: {GQA_ALL_INT_FORMATS}"
        )
    return integer_record_layout(kv_heads, 64, 64, kv_cache, swa=kind == "swa").record_bytes


def _page_stride_bytes(kv_heads, kind, kv_cache):
    if kv_cache in GQA_BMS_FORMATS:
        return integer_page_layout(
            kv_heads, 64, 64, kv_cache, page_rows=KV_BMS_SEAL_ROWS, swa=kind == "swa"
        ).page_stride_bytes
    return KV_BMS_SEAL_ROWS * _record_bytes(kv_heads, kind, kv_cache)


def _integer_geometry(kv_heads, kind, kv_cache):
    if kv_cache in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_cache!r} (+RHT_128) is not supported for Muse head_dim=64"
        )
    if kv_cache not in GQA_ALL_INT_FORMATS:
        return {}
    layout = integer_record_layout(kv_heads, 64, 64, kv_cache, swa=kind == "swa")
    out = dict(kv_layout_version=KV_INT_LAYOUT_VERSION, kv_group=64,
               k_format=layout.k_fmt, v_format=layout.v_fmt)
    if kv_cache in GQA_BMS_FORMATS:
        page_layout = integer_page_layout(
            kv_heads, 64, 64, kv_cache, page_rows=KV_BMS_SEAL_ROWS, swa=False
        )
        channels = integer_bms_channels(layout)
        out.update(
            bms_version=KV_BMS_PAGE_VERSION,
            kv_bms_page_version=KV_BMS_PAGE_VERSION,
            page_rows=KV_BMS_SEAL_ROWS,
            header_bytes=page_layout.header_bytes,
            page_stride_bytes=page_layout.page_stride_bytes,
            staging_channels=channels,
            staging_row_bytes=channels * 2,
        )
    return out


def attention_scratch_bytes(heads=128, rows=1, max_splits=1):
    """Scratch of ``rows`` rows: nothing is read at one split; else FP32 partials and LSE."""
    if int(max_splits) <= 1:
        return 1024
    rows = max(int(rows), 1)
    return _align(rows * max_splits * heads * 64 * 4) + _align(rows * max_splits * heads * 4)


def compile_attention_aot(*, heads=128, kind, route, max_rows=4096, ring_rows=6144,
                          kv_heads=None, window=2048, kv_cache="bf16", max_splits=1, split_chunk=0,
                          live_rows: bool = False):
    """``max_splits > 1`` (decode route only) splits each row's key scan across CTAs.

    A row with ``keys`` visible keys uses ``clamp(ceil(keys / split_chunk), 1,
    max_splits)`` splits, from its own position alone; one-split rows keep the
    single ordered scan bit for bit. Prefill keeps the single scan.
    """
    _validate_live_rows(live_rows)
    if kv_heads is None:
        kv_heads = _check(heads, max_rows)
    elif heads <= 0 or kv_heads <= 0 or heads % kv_heads or max_rows <= 0:
        raise ValueError("Muse attention fixture requires positive divisible head counts")
    if kind not in ("full", "swa") or route not in ("prefill", "decode"):
        raise ValueError("Muse attention requires full/swa and prefill/decode")
    if live_rows and route != "decode":
        raise ValueError("live_rows is supported only for decode muse_attention programs")
    if window <= 0 or ring_rows < window or ring_rows % 64:
        raise ValueError("Muse ring capacity must be page-aligned and at least the positive window")
    max_splits, split_chunk = int(max_splits), int(split_chunk)
    if not 1 <= max_splits <= MAX_SPLITS or (max_splits > 1 and (route != "decode" or split_chunk <= 0)):
        raise ValueError(f"Muse row splits require the decode route, 1..{MAX_SPLITS} splits and a positive chunk")
    if kind == "swa" and max_splits > 1:
        # A window holds at most ceil(window / chunk) splits: no CTA is launched beyond that.
        max_splits = min(max_splits, (window + split_chunk - 1) // split_chunk)
    if max_splits == 1:
        split_chunk = 0
    if live_rows and max_splits > 1 and kv_heads * max_splits > MuseGqaAttention.MUSE_ATTN_MAX_LIVE_CTAS:
        raise ValueError(
            f"live split-K Muse attention requires kv_heads * max_splits <= "
            f"{MuseGqaAttention.MUSE_ATTN_MAX_LIVE_CTAS}, got {kv_heads} * {max_splits} = "
            f"{kv_heads * max_splits}"
        )
    record_bytes = _record_bytes(kv_heads, kind, kv_cache)
    is_bms = kv_cache in GQA_BMS_FORMATS
    if kind == "swa" and is_bms:
        raise ValueError(
            f"Muse SWA attention does not support BMS KV format {kv_cache!r}; "
            "BMS is supported on full-attention layers only"
        )
    dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
    q = Operand("q", torch.bfloat16, f"[rows,{heads},64]")
    positions = Operand("positions", torch.int64, "[rows]", align=8)
    out = Operand("out", torch.bfloat16, f"[rows,{heads},64]", "out")
    scratch = Operand("scratch", torch.uint8, "[attention_scratch_bytes]" if max_splits > 1 else "[1024]",
                      "scratch")
    record = record_bytes // 2 if kv_cache == "bf16" else record_bytes
    if kind == "full":
        inner = (FullDecode if route == "decode" else FullPrefill)(heads, kv_heads, kv_cache, max_splits,
                                                                   split_chunk)
        launch = _FullDecodeLive(inner) if live_rows else inner
        kv_shape = (
            f"[pages,{_page_stride_bytes(kv_heads, kind, kv_cache)}]"
            if is_bms
            else f"[pages*64,{record}]"
        )
        operands = with_live_rows((q, Operand("kv_cache", dtype, kv_shape, "inout"),
                    positions, Operand("page_table", torch.int32, "[rows|1,table_stride]", align=4), out, scratch),
                    live_rows)
        scalars = (Scalar("rows"), Scalar("table_stride"))
        if route == "decode":
            scalars += (Scalar("splits"),)
    else:
        inner = SwaAttention(heads, kv_heads, ring_rows, window, kv_cache, max_splits, split_chunk)
        launch = _SwaAttentionLive(inner) if live_rows else inner
        operands = with_live_rows((q, Operand("kv_step", dtype, f"[rows,{record}]"),
                    Operand("ring", dtype, f"[rings*{ring_rows},{record}]", "inout"), positions,
                    Operand("ring_slots", torch.int64, "[rows]", align=8),
                    Operand("seq_first", torch.int32, "[rows]", align=4), out, scratch),
                    live_rows)
        scalars = (Scalar("rows"),)
    return compile_program(launch, name=f"muse_attention_{kind}", operands=operands, scalars=scalars,
        key=(heads, kv_heads, kind, route, max_rows, ring_rows, window, kv_cache) + (
            (max_splits, split_chunk, inner.attn.key(), inner.merge.key())
            if max_splits > 1
            else (inner.attn.key(),)
        ) + (("live_rows",) if live_rows else ()),
        geometry=dict(heads=heads, kv_heads=kv_heads, head_dim=64, kind=kind, route=route,
                      max_rows=max_rows, ring_rows=ring_rows, window=window if kind == "swa" else 0,
                      max_splits=max_splits, split_chunk=split_chunk, per_row_splits=max_splits > 1,
                      rows_per_cta=1, kv_cache=kv_cache,
                      record_bytes=record_bytes, **_integer_geometry(kv_heads, kind, kv_cache),
                      **({"live_rows": True} if live_rows else {})),
        scratch={"scratch": lambda rows: attention_scratch_bytes(heads, rows, max_splits)})


def compile_swa_commit_aot(*, heads=128, max_rows=4096, ring_rows=6144, kv_cache="bf16",
                           live_rows: bool = False):
    _validate_live_rows(live_rows)
    kv_heads = _check(heads, max_rows)
    record_bytes = _record_bytes(kv_heads, "swa", kv_cache)
    dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
    record = record_bytes // 2 if kv_cache == "bf16" else record_bytes
    inner = MimoRingCommit(record=kv_heads * 128, ring_rows=ring_rows, record_bytes=record_bytes)
    launch = _SwaCommitLive(inner) if live_rows else inner
    return compile_program(launch,
        name="muse_swa_commit", operands=with_live_rows((
            Operand("kv_step", dtype, f"[rows,{record}]"),
            Operand("ring", dtype, f"[rings*{ring_rows},{record}]", "inout"),
            Operand("ring_slots", torch.int64, "[rows]", align=8),
            Operand("seq_first", torch.int32, "[rows]", align=4)), live_rows),
        scalars=(Scalar("rows"),), key=(heads, ring_rows, max_rows, kv_cache) + (("live_rows",) if live_rows else ()),
        geometry=dict(heads=heads, kv_heads=kv_heads, ring_rows=ring_rows, max_rows=max_rows,
                      kv_cache=kv_cache, record_bytes=record_bytes,
                      **_integer_geometry(kv_heads, "swa", kv_cache),
                      **({"live_rows": True} if live_rows else {})))
