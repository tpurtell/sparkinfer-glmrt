"""Muse-specific score rounding on MiMo's allocation-free online GQA structure.

Both routes use one query token per CTA: a row's key tiles and reduction order
cannot depend on how prefill units were split. The decode route can split a
long row's key scan across CTAs (``max_splits``, ``split_chunk``): the split
count comes from the row's own position, so it is the same for a decode step
and for any row of a verify burst.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    ld_shared_f32, ld_shared_v2_u32, ld_shared_v4_u32, pack_f32x2_to_bfloat2,
    shared_ptr_to_u32, st_global_f32, st_global_u32, st_global_v2_f32, st_shared_v4_u32,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_INT_FORMATS, decode_packed_int_group_scale_f16_bias, integer_record_layout,
    stage_int_head_meta_async,
)
from b12x.attention._shared.kv_int_quant import (
    KV_INT_LAYOUT_VERSION, u4x8_asym_f16_1024_fma_to_bf16x2x4,
    u8x8_asym_f16_1024_fma_to_bf16x2x4,
)
from b12x.attention.paged._selected_forward import _cp_async_load_128b_zfill
from ._fp8_weights import _e4m3x8_scaled_bf16

from b12x.attention._shared.contiguous import layout_utils
from b12x.attention._shared.contiguous.forward import warp_mma_gemm
from b12x.attention._shared.contiguous.softmax import Softmax
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16
from ._gqa_warp_verify import (
    LOG2_E, finalize_scale_warp, load_q_regs_slice, online_softmax_pack_warp,
    pv_bf16_rs_swiz_warp, qk_bf16_swiz_warp,
)
from ._mimo_kernels import (
    MAX_SPLITS, MimoGqaAttention, MimoRingCommit, MimoRowSplitMerge, _ceil, row_split_count,
)
from ._inkling2_kernels import _cp_async_load_32b_zfill
from .pointwise import _mul


class MuseGqaAttention(MimoGqaAttention):
    def __init__(self, *, scaled_records=False, **kwargs):
        super().__init__(**kwargs)
        self.scaled_records = bool(scaled_records)
        if self.scaled_records:
            self.record_bytes = self.kv_heads * 136
        if self.head != 64 or self.v_head != 64:
            raise ValueError("MuseGqaAttention fast warp-verify kernel requires head_dim == 64")

    def key(self) -> tuple:
        return super().key() + (self.scaled_records, "muse_warp_verify_v7")

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, ring_slots: cute.Pointer, seq_first: cute.Pointer,
                 sinks: cute.Pointer, out: cute.Pointer, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        if cutlass.const_expr(self.window > 0):
            # Sliding-window layers keep the tiled single-row kernel: a window is a few
            # dozen tiles, where its all-warp PV and overlapped V widening win at Q=1.
            self._launch_tiled(q, cache, kv_step, positions, page_table, ring_slots, seq_first, sinks, out,
                               partial_out, partial_lse, rows, table_stride, splits, stream)
        elif rows > Int32(0):
            if cutlass.const_expr(self.per_row_splits):
                self.verify_kernel(
                    q, cache, kv_step, positions, page_table, ring_slots, seq_first, out, partial_out, partial_lse,
                    rows, table_stride, splits,
                ).launch(grid=(rows, self.kv_heads, splits), block=(128, 1, 1), stream=stream)
            else:
                self.verify_kernel(
                    q, cache, kv_step, positions, page_table, ring_slots, seq_first, out, partial_out, partial_lse,
                    rows, table_stride, Int32(1),
                ).launch(grid=(rows, self.kv_heads, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def _load_scaled(self, key_addr, kv_head, cache, s_k, s_v, s_p, thread):
        k_stage = cute.make_ptr(Uint32, Int64(s_k.iterator.toint()), cute.AddressSpace.smem, assumed_align=16)
        v_stage = cute.make_ptr(Uint32, Int64(s_v.iterator.toint()), cute.AddressSpace.smem, assumed_align=16)
        scales = cute.make_ptr(Uint32, Int64(s_p.iterator.toint()), cute.AddressSpace.smem, assumed_align=16)
        # One 16-byte copy per K/V stripe; each 4-scale load is shared by
        # four vector loaders instead of repeating scalar global descales.
        for plane in cutlass.range_constexpr(2):
            for it in cutlass.range_constexpr(self.tile_n * 4 // self.threads):
                linear = thread + Int32(it * self.threads)
                token, stripe = linear // Int32(4), linear % Int32(4)
                base = Int64(key_addr[Int32(0), token])
                valid = base >= Int64(0)
                source = cutlass.select_(valid,
                    base + Int64(plane * self.kv_heads * 64) + Int64(kv_head) * Int64(64)
                    + Int64(stripe * 16), Int64(cache.toint()))
                stage = k_stage if plane == 0 else v_stage
                destination = linear * Int32(4)
                _cp_async_load_128b_zfill(shared_ptr_to_u32(stage + destination), source,
                    cutlass.select_(valid, Int32(16), Int32(0)))
            if thread < Int32(self.tile_n):
                base = Int64(key_addr[Int32(0), thread])
                valid = base >= Int64(0)
                source = cutlass.select_(valid,
                    base + Int64(self.kv_heads * 128 + plane * self.kv_heads * 4)
                    + Int64((kv_head // Int32(4)) * Int32(16)), Int64(cache.toint()))
                destination = Int32(plane * self.tile_n * 4) + thread * Int32(4)
                _cp_async_load_128b_zfill(shared_ptr_to_u32(scales + destination), source,
                    cutlass.select_(valid, Int32(16), Int32(0)))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        iterations = self.tile_n * 4 // self.threads
        words = cute.make_rmem_tensor(cute.make_layout((2 * iterations, 4)), Uint32)
        descales = cute.make_rmem_tensor(cute.make_layout((2 * iterations,)), Float32)
        for plane in cutlass.range_constexpr(2):
            for it in cutlass.range_constexpr(iterations):
                linear = thread + Int32(it * self.threads)
                token = linear // Int32(4)
                stage = k_stage if plane == 0 else v_stage
                a, b, c, d = ld_shared_v4_u32(shared_ptr_to_u32(stage + linear * Int32(4)))
                index = plane * iterations + it
                words[index, 0], words[index, 1], words[index, 2], words[index, 3] = a, b, c, d
                scale_at = Int32(plane * self.tile_n * 4) + token * Int32(4) + kv_head % Int32(4)
                descales[index] = ld_shared_f32(shared_ptr_to_u32(scales + scale_at))
        # Payload staging aliases K/V's first half; every raw read must finish
        # before widening writes the swizzled BF16 destination over that storage.
        cute.arch.sync_threads()
        for plane in cutlass.range_constexpr(2):
            for it in cutlass.range_constexpr(iterations):
                linear = thread + Int32(it * self.threads)
                token, stripe = linear // Int32(4), linear % Int32(4)
                index = plane * iterations + it
                tile = s_k if plane == 0 else s_v
                for half in cutlass.range_constexpr(2):
                    x0, x1, x2, x3 = _e4m3x8_scaled_bf16(
                        words[index, half * 2], words[index, half * 2 + 1], descales[index])
                    destination = shared_ptr_to_u32(tile.iterator + cute.crd2idx(
                        (token, stripe * Int32(16) + Int32(half * 8)), tile.layout))
                    st_shared_v4_u32(destination, x0, x1, x2, x3)

    @cute.jit
    def _round_qk_scores(self, s_mn: cute.Tensor):
        """Materialize BF16 QK score and 0.125-scale rounding parity for Muse."""
        for m in cutlass.range_constexpr(cute.size(s_mn.shape[0])):
            for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                # Eager QK matmul and scaling each materialize a BF16 tensor.
                s_mn[m, n] = _bf16(_mul(_bf16(s_mn[m, n]), Float32(0.125)))

    @cute.jit
    def _tile(self, tile: Int32, next_tile: Int32, has_next, buf: Int32, lo: Int64, hi: Int64, row0: Int64,
              kv_head: Int32, cache: cute.Pointer,
              kv_step: cute.Pointer, page_table: cute.Pointer, table_base: Int64, seq_start: Int64,
              step_first: Int64, ring_base: Int64, token_pos: cute.Tensor, key_addr: cute.Tensor,
              key_pos: cute.Tensor, s_k: cute.Tensor, s_v: cute.Tensor, s_p: cute.Tensor, s_scale: cute.Tensor,
              thread: Int32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, r_q: cute.Tensor,
              r_k: cute.Tensor, r_p: cute.Tensor, r_v: cute.Tensor, c_q: cute.TiledCopy, c_k: cute.TiledCopy,
              c_p: cute.TiledCopy, c_v: cute.TiledCopy, cs_q: cute.Tensor, cs_k: cute.Tensor, cs_p: cute.Tensor,
              cs_v: cute.Tensor, acc_o: cute.Tensor, softmax: Softmax, raw: cute.Tensor, raw_s: cute.Tensor,
              is_first: cutlass.Constexpr):
        self._resolve(tile, Int32(0), lo, hi, cache, kv_step, page_table, table_base, seq_start, step_first,
                      ring_base, key_addr, key_pos, thread)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.scaled_records):
            # K/V and P are not read by MMA until this ingress completes.
            self._load_scaled(key_addr, kv_head, cache, s_k, s_v, s_p, thread)
        else:
            self._load_bf16(key_addr, kv_head, cache, s_k, s_v)
        cute.arch.sync_threads()
        if thread < Int32(self.qk_warps * 32):
            acc_s = cute.make_rmem_tensor(
                tiled_mma_qk.get_slice(thread).partition_shape_C((self.tile_m, self.tile_n)), Float32)
            acc_s.fill(0.0)
            warp_mma_gemm(tiled_mma_qk, acc_s, r_q, r_k, cs_q, cs_k, c_q, c_k, A_in_regs=not is_first)
            s_mn = layout_utils.reshape_acc_to_mn(acc_s)
            coords = layout_utils.reshape_acc_to_mn(
                tiled_mma_qk.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n))))
            for m in cutlass.range_constexpr(cute.size(s_mn.shape[0])):
                t_local = coords[m, 0][0] // Int32(self.group)
                p = Int64(-1)
                if t_local < Int32(self.tokens):
                    p = Int64(token_pos[t_local])
                for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                    # Eager QK matmul and scaling each materialize a BF16 tensor.
                    s_mn[m, n] = _bf16(_mul(_bf16(s_mn[m, n]), Float32(0.125)))
                    kp = Int64(key_pos[buf, coords[m, n][1]])
                    masked = (p < Int64(0)) | (kp < Int64(0)) | (kp > p)
                    if cutlass.const_expr(self.window > 0):
                        masked = masked | (kp <= p - Int64(self.window))
                    if masked:
                        s_mn[m, n] = -Float32.inf
            row_scale = softmax.online_softmax(acc_s, is_first=is_first, check_inf=True)
            for m in cutlass.range_constexpr(cute.size(s_mn.shape[0])):
                for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                    c = coords[m, n]
                    s_p[c[0], c[1]] = BFloat16(s_mn[m, n])
                if coords[m, 0][1] == Int32(0):
                    s_scale[coords[m, 0][0]] = row_scale[m]
        cute.arch.sync_threads()
        o_mn = layout_utils.reshape_acc_to_mn(acc_o)
        o_coords = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.v_head))))
        if cutlass.const_expr(not is_first):
            for m in cutlass.range_constexpr(cute.size(o_mn.shape[0])):
                scale = Float32(s_scale[o_coords[m, 0][0]])
                o_mn[m, None].store(o_mn[m, None].load() * scale)
        warp_mma_gemm(tiled_mma_pv, acc_o, r_p, r_v, cs_p, cs_v, c_p, c_v)
        cute.arch.sync_threads()

    @cute.jit
    def _pair_mergeable(
        self,
        r: Int64,
        pos_t: cute.Tensor,
        pt_t: cute.Tensor,
        first_t: cute.Tensor,
        ring_t: cute.Tensor,
        table_stride: Int32,
        thread: Int32,
        s_flag: cute.Tensor,
        splits: Int32,
    ) -> Int32:
        """Purely local symmetry check: returns 1 iff row ``r`` coalesces with ``r - 1``.

        Rows coalesce only inside one 8-aligned position block and, under per_row_splits,
        only when their own split counts agree.
        """
        can = Int32(0)
        if r > Int64(0):
            p_cur = Int64(pos_t[r])
            p_prev = Int64(pos_t[r - Int64(1)])
            same_splits = Int32(1)
            if cutlass.const_expr(self.per_row_splits):
                if (row_split_count(p_cur, splits, self.split_chunk, self.window)
                        != row_split_count(p_prev, splits, self.split_chunk, self.window)):
                    same_splits = Int32(0)
            if ((p_cur >= Int64(0)) & (p_cur == p_prev + Int64(1)) & ((p_cur & Int64(7)) != Int64(0))
                    & (same_splits != Int32(0))):
                if cutlass.const_expr(self.paged):
                    can = Int32(1)
                else:
                    if Int32(first_t[r]) == Int32(first_t[r - Int64(1)]):
                        rb_cur = Int64(ring_t[r]) - (p_cur % Int64(self.ring_rows))
                        rb_prev = Int64(ring_t[r - Int64(1)]) - (p_prev % Int64(self.ring_rows))
                        if rb_cur == rb_prev:
                            can = Int32(1)
        if cutlass.const_expr(self.paged):
            if (table_stride != Int32(0)) & (can != Int32(0)):
                if thread == Int32(0):
                    s_flag[0] = Int32(1)
                cute.arch.sync_threads()
                num_pages = Int32(pos_t[r] // Int64(self.page_rows)) + Int32(1)
                base_prev = (r - Int64(1)) * Int64(table_stride)
                base_cur = r * Int64(table_stride)
                for it in cutlass.range((num_pages + Int32(127)) // Int32(128), unroll=1):
                    p_idx = Int32(it * 128) + thread
                    if p_idx < num_pages:
                        if pt_t[base_prev + Int64(p_idx)] != pt_t[base_cur + Int64(p_idx)]:
                            s_flag[0] = Int32(0)
                cute.arch.sync_threads()
                can = Int32(s_flag[0])
                # Ensure all warps finish reading s_flag[0] before the next _pair_mergeable call resets it.
                cute.arch.sync_threads()
        return can

    @cute.jit
    def _issue_bf16_stage(
        self,
        tile: Int32,
        buf: Int32,
        lo_0: Int64,
        lo_tile: Int64,
        hi_max: Int64,
        kv_head: Int32,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        pt_t: cute.Tensor,
        table_base: Int64,
        seq_start: Int64,
        step_first: Int64,
        ring_base: Int64,
        s_k_base: Int32,
        s_v_base: Int32,
        thread: Int32,
    ):
        """Asynchronously stage one 64x64 BF16 K+V tile directly into Swizzle<3,3,3> SMEM."""
        half = thread & Int32(1)
        tok = thread >> Int32(1)
        fallback = Int64(cache.toint())
        k0 = lo_tile + Int64(tile) * Int64(64)
        kp = k0 + Int64(tok)
        rec_addr = fallback
        valid = Int32(0)
        if cutlass.const_expr(self.paged):
            page = Int64(pt_t[table_base + Int64(tile)])
            if (page >= Int64(0)) & (kp <= hi_max):
                valid = Int32(1)
                rec_addr = Int64(cache.toint()) + (page * Int64(64) + Int64(tok)) * Int64(self.record_bytes)
        else:
            if (kp >= lo_0) & (kp <= hi_max):
                valid = Int32(1)
                if kp >= seq_start:
                    rec_addr = Int64(kv_step.toint()) + (step_first + kp - seq_start) * Int64(self.record_bytes)
                else:
                    rec_addr = Int64(cache.toint()) + (ring_base + (kp % Int64(self.ring_rows))) * Int64(self.record_bytes)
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
        lo_0: Int64,
        lo_tile: Int64,
        hi_max: Int64,
        kv_head: Int32,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        pt_t: cute.Tensor,
        table_base: Int64,
        seq_start: Int64,
        step_first: Int64,
        ring_base: Int64,
        s_k_raw_base: Int32,
        s_v_raw_base: Int32,
        s_meta_base: Int32,
        thread: Int32,
    ):
        """Stage `K_raw`, `V_raw`, and `s_meta` in a single ``cp.async`` commit group."""
        fallback = Int64(cache.toint())
        k0 = lo_tile + Int64(tile) * Int64(64)
        page_rec_base = Int64(0)
        k0_mod = Int64(0)
        if cutlass.const_expr(self.paged):
            page = Int64(pt_t[table_base + Int64(tile)])
            page_rec_base = cutlass.select_(
                page >= Int64(0),
                Int64(cache.toint()) + page * Int64(64) * Int64(self.record_bytes),
                Int64(-1),
            )
        else:
            k0_mod = k0 % Int64(self.ring_rows)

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
            tok0 = thread >> Int32(2)
            tok1 = tok0 + Int32(32)
            stripe = thread & Int32(3)
            kp0 = k0 + Int64(tok0)
            kp1 = k0 + Int64(tok1)
            rec0 = Int64(-1)
            rec1 = Int64(-1)
            if cutlass.const_expr(self.paged):
                if page_rec_base >= Int64(0):
                    if kp0 <= hi_max:
                        rec0 = page_rec_base + Int64(tok0) * Int64(self.record_bytes)
                    if kp1 <= hi_max:
                        rec1 = page_rec_base + Int64(tok1) * Int64(self.record_bytes)
            else:
                if (kp0 >= lo_0) & (kp0 <= hi_max):
                    if kp0 >= seq_start:
                        rec0 = Int64(kv_step.toint()) + (step_first + kp0 - seq_start) * Int64(self.record_bytes)
                    else:
                        r0_m = k0_mod + Int64(tok0)
                        k0_m = cutlass.select_(r0_m >= Int64(self.ring_rows), r0_m - Int64(self.ring_rows), r0_m)
                        rec0 = Int64(cache.toint()) + (ring_base + k0_m) * Int64(self.record_bytes)
                if (kp1 >= lo_0) & (kp1 <= hi_max):
                    if kp1 >= seq_start:
                        rec1 = Int64(kv_step.toint()) + (step_first + kp1 - seq_start) * Int64(self.record_bytes)
                    else:
                        r1_m = k0_mod + Int64(tok1)
                        k1_m = cutlass.select_(r1_m >= Int64(self.ring_rows), r1_m - Int64(self.ring_rows), r1_m)
                        rec1 = Int64(cache.toint()) + (ring_base + k1_m) * Int64(self.record_bytes)
            v0 = rec0 >= Int64(0)
            v1 = rec1 >= Int64(0)
            st_off = Int64(stripe * 16)
            _cp_async_load_128b_zfill(
                s_k_raw_base + thread * Int32(16),
                cutlass.select_(v0, rec0 + k_pay_base + st_off, fallback),
                cutlass.select_(v0, Int32(16), Int32(0)),
            )
            _cp_async_load_128b_zfill(
                s_k_raw_base + (thread + Int32(128)) * Int32(16),
                cutlass.select_(v1, rec1 + k_pay_base + st_off, fallback),
                cutlass.select_(v1, Int32(16), Int32(0)),
            )
            # Reuse rec0/rec1 for metadata: sub 0/1 -> tok0 K/V meta, sub 2/3 -> tok1 K/V meta.
            m_tok = cutlass.select_(stripe < Int32(2), tok0, tok1)
            m_rec = cutlass.select_(stripe < Int32(2), rec0, rec1)
            m_is_v = stripe & Int32(1)
            m_slot = s_meta_base + m_tok * Int32(16) + m_is_v * Int32(8)
            if cutlass.const_expr(self.scaled_records):
                m_valid = m_rec >= Int64(0)
                s_off = Int64(self.kv_heads * 128) + Int64(m_is_v) * Int64(self.kv_heads * 4) + Int64(kv_head * 4)
                _cp_async_load_32b_zfill(
                    m_slot,
                    cutlass.select_(m_valid, m_rec + s_off, fallback),
                    cutlass.select_(m_valid, Int32(4), Int32(0)),
                )
            else:
                if m_is_v == Int32(0):
                    stage_int_head_meta_async(m_rec, fallback, kv_head, m_slot, self.int_layout, True, meta_bytes=8)
                else:
                    stage_int_head_meta_async(m_rec, fallback, kv_head, m_slot, self.int_layout, False, meta_bytes=8)
            _cp_async_load_128b_zfill(
                s_v_raw_base + thread * Int32(16),
                cutlass.select_(v0, rec0 + v_pay_base + st_off, fallback),
                cutlass.select_(v0, Int32(16), Int32(0)),
            )
            _cp_async_load_128b_zfill(
                s_v_raw_base + (thread + Int32(128)) * Int32(16),
                cutlass.select_(v1, rec1 + v_pay_base + st_off, fallback),
                cutlass.select_(v1, Int32(16), Int32(0)),
            )
            cute.arch.cp_async_commit_group()
        else:
            # Stage Group 1: K payload + K/V metadata.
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
                            rk_m = k0_mod + Int64(tok)
                            kk_m = cutlass.select_(rk_m >= Int64(self.ring_rows), rk_m - Int64(self.ring_rows), rk_m)
                            rec = Int64(cache.toint()) + (ring_base + kk_m) * Int64(self.record_bytes)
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
                        rm_m = k0_mod + Int64(m_tok)
                        km_m = cutlass.select_(rm_m >= Int64(self.ring_rows), rm_m - Int64(self.ring_rows), rm_m)
                        m_rec = Int64(cache.toint()) + (ring_base + km_m) * Int64(self.record_bytes)
            m_slot = s_meta_base + m_tok * Int32(16) + m_is_v * Int32(8)
            if m_is_v == Int32(0):
                stage_int_head_meta_async(m_rec, fallback, kv_head, m_slot, self.int_layout, True, meta_bytes=8)
            else:
                stage_int_head_meta_async(m_rec, fallback, kv_head, m_slot, self.int_layout, False, meta_bytes=8)

            # Stage V payload in the same commit group.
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
                            rv_m = k0_mod + Int64(tok)
                            kv_m = cutlass.select_(rv_m >= Int64(self.ring_rows), rv_m - Int64(self.ring_rows), rv_m)
                            rec = Int64(cache.toint()) + (ring_base + kv_m) * Int64(self.record_bytes)
                valid = rec >= Int64(0)
                _cp_async_load_128b_zfill(
                    s_v_raw_base + linear * Int32(16),
                    cutlass.select_(valid, rec + v_pay_base + Int64(stripe * 16), fallback),
                    cutlass.select_(valid, Int32(16), Int32(0)),
                )
            cute.arch.cp_async_commit_group()

    @cute.jit
    def _widen_quant_k(
        self,
        kv_head: Int32,
        s_k_raw_base: Int32,
        s_k_base: Int32,
        s_meta_base: Int32,
        thread: Int32,
    ):
        """Widen SMEM-staged raw K into Swizzle<3,3,3> BF16 ``sK``."""
        for it in cutlass.range_constexpr(2):
            linear = thread + Int32(it * 128)
            tok = linear >> Int32(2)
            vec16 = linear & Int32(3)
            c0 = (vec16 * Int32(2)) ^ (tok & Int32(7))
            c1 = (vec16 * Int32(2) + Int32(1)) ^ (tok & Int32(7))
            dst_row = s_k_base + tok * Int32(128)
            meta_k = s_meta_base + tok * Int32(16)
            if cutlass.const_expr(self.scaled_records):
                a, b, c, d = ld_shared_v4_u32(s_k_raw_base + linear * Int32(16))
                ks = ld_shared_f32(meta_k)
                w0, w1, w2, w3 = _e4m3x8_scaled_bf16(a, b, ks)
                w4, w5, w6, w7 = _e4m3x8_scaled_bf16(c, d, ks)
            else:
                L = self.int_layout
                sw, zw = ld_shared_v2_u32(meta_k)
                ks, kb = decode_packed_int_group_scale_f16_bias(sw, zw, kv_head, Int32(0), L, True)
                if cutlass.const_expr(L.k_fmt == "i8"):
                    a, b, c, d = ld_shared_v4_u32(s_k_raw_base + linear * Int32(16))
                    w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a, b, ks, kb)
                    w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c, d, ks, kb)
                else:
                    a, b = ld_shared_v2_u32(s_k_raw_base + linear * Int32(8))
                    w0, w1, w2, w3 = u4x8_asym_f16_1024_fma_to_bf16x2x4(a, ks, kb)
                    w4, w5, w6, w7 = u4x8_asym_f16_1024_fma_to_bf16x2x4(b, ks, kb)
            st_shared_v4_u32(dst_row + c0 * Int32(16), w0, w1, w2, w3)
            st_shared_v4_u32(dst_row + c1 * Int32(16), w4, w5, w6, w7)

    @cute.jit
    def _widen_quant_v(
        self,
        kv_head: Int32,
        s_v_raw_base: Int32,
        s_v_base: Int32,
        s_meta_base: Int32,
        w_tid: Int32,
        stride_threads: Int32,
        iters: cutlass.Constexpr,
        check_bounds: cutlass.Constexpr = True,
    ):
        """Widen SMEM-staged raw V into Swizzle<3,3,3> BF16 ``sV``."""
        for it in cutlass.range_constexpr(iters):
            linear = w_tid + Int32(it) * stride_threads
            if (not cutlass.const_expr(check_bounds)) or (linear < Int32(256)):
                tok = linear >> Int32(2)
                vec16 = linear & Int32(3)
                c0 = (vec16 * Int32(2)) ^ (tok & Int32(7))
                c1 = (vec16 * Int32(2) + Int32(1)) ^ (tok & Int32(7))
                dst_row = s_v_base + tok * Int32(128)
                meta_v = s_meta_base + tok * Int32(16) + Int32(8)
                if cutlass.const_expr(self.scaled_records):
                    a, b, c, d = ld_shared_v4_u32(s_v_raw_base + linear * Int32(16))
                    vs = ld_shared_f32(meta_v)
                    w0, w1, w2, w3 = _e4m3x8_scaled_bf16(a, b, vs)
                    w4, w5, w6, w7 = _e4m3x8_scaled_bf16(c, d, vs)
                else:
                    L = self.int_layout
                    sw, zw = ld_shared_v2_u32(meta_v)
                    vs, vb = decode_packed_int_group_scale_f16_bias(sw, zw, kv_head, Int32(0), L, False)
                    if cutlass.const_expr(L.v_fmt == "i8"):
                        a, b, c, d = ld_shared_v4_u32(s_v_raw_base + linear * Int32(16))
                        w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a, b, vs, vb)
                        w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c, d, vs, vb)
                    else:
                        a, b = ld_shared_v2_u32(s_v_raw_base + linear * Int32(8))
                        w0, w1, w2, w3 = u4x8_asym_f16_1024_fma_to_bf16x2x4(a, vs, vb)
                        w4, w5, w6, w7 = u4x8_asym_f16_1024_fma_to_bf16x2x4(b, vs, vb)
                st_shared_v4_u32(dst_row + c0 * Int32(16), w0, w1, w2, w3)
                st_shared_v4_u32(dst_row + c1 * Int32(16), w4, w5, w6, w7)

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
        depth: Int32,
    ):
        # The grid depth only bounds the launched split CTAs; counts and the partial layout
        # use the compile-time cap.
        splits = depth
        if cutlass.const_expr(self.per_row_splits):
            splits = Int32(self.split_cap)
        block, kv_head_idx, split_idx = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        kv_head = Int32(kv_head_idx)
        split = Int32(split_idx)
        row0 = Int64(block)

        is_bf16: cutlass.Constexpr = (not self.scaled_records) and (self.int_layout is None)
        allocator = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(is_bf16):
            s_k = allocator.allocate_tensor(
                element_type=BFloat16, layout=cute.make_layout((2 * 64 * 64,)), byte_alignment=128
            )
            s_v = allocator.allocate_tensor(
                element_type=BFloat16, layout=cute.make_layout((2 * 64 * 64,)), byte_alignment=128
            )
            s_k_raw = s_k
            s_v_raw = s_v
            s_meta = s_k
        else:
            s_k = allocator.allocate_tensor(
                element_type=BFloat16, layout=cute.make_layout((64 * 64,)), byte_alignment=128
            )
            s_v = allocator.allocate_tensor(
                element_type=BFloat16, layout=cute.make_layout((64 * 64,)), byte_alignment=128
            )
            s_k_raw = allocator.allocate_tensor(
                element_type=cutlass.Uint8, layout=cute.make_layout((64 * 64,)), byte_alignment=128
            )
            s_v_raw = allocator.allocate_tensor(
                element_type=cutlass.Uint8, layout=cute.make_layout((64 * 64,)), byte_alignment=128
            )
            s_meta = allocator.allocate_tensor(
                element_type=cutlass.Uint8, layout=cute.make_layout((64 * 16,)), byte_alignment=16
            )
        s_flag = allocator.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((4,)), byte_alignment=16
        )

        pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
        pt_t = cute.make_tensor(page_table, cute.make_layout((Int64(1) << Int64(50),)))
        first_t = cute.make_tensor(seq_first, cute.make_layout((Int64(rows),)))
        ring_t = cute.make_tensor(ring_slots, cute.make_layout((Int64(rows),)))

        # Split CTAs past the row's own count leave before any chunk discovery.
        row_splits = Int32(1)
        if cutlass.const_expr(self.per_row_splits):
            row_splits = row_split_count(Int64(pos_t[row0]), splits, self.split_chunk, self.window)
        non_leader = Int32(1)
        if split < row_splits:
            non_leader = self._pair_mergeable(
                row0, pos_t, pt_t, first_t, ring_t, table_stride, thread, s_flag, splits)
        if non_leader == Int32(0):
            p_self = Int64(pos_t[row0])
            rem_chunk = Int64(8) - (p_self & Int64(7))
            rem_rows = Int64(rows) - row0
            max_cand = Int32(cutlass.select_(rem_chunk < rem_rows, rem_chunk, rem_rows))
            chunk_tokens = Int32(1)
            keep_going = Int32(1)
            for off in cutlass.range(Int32(1), max_cand, unroll=1):
                if keep_going != Int32(0):
                    if (
                        self._pair_mergeable(
                            row0 + Int64(off), pos_t, pt_t, first_t, ring_t, table_stride, thread, s_flag, splits
                        )
                        != Int32(0)
                    ):
                        chunk_tokens = off + Int32(1)
                    else:
                        keep_going = Int32(0)

            hi_max = p_self + Int64(chunk_tokens - Int32(1))
            lo_0 = Int64(0)
            lo_tile = Int64(0)
            table_base = Int64(0)
            seq_start = Int64(0)
            step_first = Int64(0)
            ring_base = Int64(0)
            if cutlass.const_expr(self.paged):
                table_base = row0 * Int64(table_stride)
            else:
                lo_0 = p_self - Int64(self.window - 1)
                if lo_0 < Int64(0):
                    lo_0 = Int64(0)
                lo_tile = (lo_0 // Int64(64)) * Int64(64)
                step_first = Int64(first_t[row0])
                seq_start = Int64(pos_t[step_first])
                ring_base = Int64(ring_t[row0]) - (p_self % Int64(self.ring_rows))

            tile_count = Int32((hi_max - lo_tile + Int64(64)) // Int64(64))
            # A key tile belongs to split (absolute tile index % row_splits): the assignment is
            # the same whichever row leads the chunk and wherever its window starts.
            first_abs = Int32((lo_tile // Int64(64)) % Int64(row_splits))
            tile_first = (split - first_abs + row_splits) % row_splits
            my_tiles = (tile_count - tile_first + row_splits - Int32(1)) // row_splits

            warp_id = thread >> Int32(5)
            lane = thread & Int32(31)
            group_id = lane >> Int32(2)
            tid_in_group = lane & Int32(3)
            b_row = lane & Int32(7)
            b_chunk = lane >> Int32(3)
            v_row = lane & Int32(15)
            v_row_lo = lane & Int32(7)
            v_chunk = lane >> Int32(4)

            m0 = warp_id * Int32(16) + group_id
            m1 = m0 + Int32(8)
            t_local0 = m0 // Int32(self.group)
            t_local1 = m1 // Int32(self.group)
            head0 = kv_head * Int32(self.group) + (m0 % Int32(self.group))
            head1 = kv_head * Int32(self.group) + (m1 % Int32(self.group))
            valid0 = Int32(t_local0 < chunk_tokens)
            valid1 = Int32(t_local1 < chunk_tokens)
            warp_active = Int32(warp_id * Int32(16 // self.group) < chunk_tokens)

            pos0 = cutlass.select_(valid0 != Int32(0), p_self + Int64(t_local0), Int64(-1))
            pos1 = cutlass.select_(valid1 != Int32(0), p_self + Int64(t_local1), Int64(-1))

            r_q0 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            r_q1 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            r_q2 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            r_q3 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            if warp_active != Int32(0):
                load_q_regs_slice(
                    Int64(q.toint()),
                    row0,
                    t_local0,
                    t_local1,
                    head0,
                    head1,
                    valid0,
                    valid1,
                    tid_in_group,
                    r_q0,
                    r_q1,
                    r_q2,
                    r_q3,
                    self.heads,
                    64,
                    64,
                    0,
                )

            acc_o = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
            acc_o.fill(0.0)
            m0_max = Float32(-Float32.inf)
            m1_max = Float32(-Float32.inf)
            l0_sum = Float32(0.0)
            l1_sum = Float32(0.0)

            s_k_base = shared_ptr_to_u32(s_k.iterator)
            s_v_base = shared_ptr_to_u32(s_v.iterator)
            s_k_raw_base = shared_ptr_to_u32(s_k_raw.iterator)
            s_v_raw_base = shared_ptr_to_u32(s_v_raw.iterator)
            s_meta_base = shared_ptr_to_u32(s_meta.iterator)

            if my_tiles > Int32(0):
                if cutlass.const_expr(is_bf16):
                    self._issue_bf16_stage(
                        tile_first,
                        Int32(0),
                        lo_0,
                        lo_tile,
                        hi_max,
                        kv_head,
                        cache,
                        kv_step,
                        pt_t,
                        table_base,
                        seq_start,
                        step_first,
                        ring_base,
                        s_k_base,
                        s_v_base,
                        thread,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    for local in cutlass.range(my_tiles, unroll=1):
                        tile = tile_first + local * row_splits
                        buf = local & Int32(1)
                        next_tile = tile + row_splits
                        has_next = (local + Int32(1)) < my_tiles
                        if has_next:
                            self._issue_bf16_stage(
                                next_tile,
                                Int32(1) - buf,
                                lo_0,
                                lo_tile,
                                hi_max,
                                kv_head,
                                cache,
                                kv_step,
                                pt_t,
                                table_base,
                                seq_start,
                                step_first,
                                ring_base,
                                s_k_base,
                                s_v_base,
                                thread,
                            )
                            cute.arch.cp_async_commit_group()

                        if warp_active != Int32(0):
                            acc_s = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
                            p_u32 = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
                            qk_bf16_swiz_warp(
                                r_q0, r_q1, r_q2, r_q3, acc_s, s_k_base + buf * Int32(8192), b_row, b_chunk, 64
                            )
                            k0 = lo_tile + Int64(tile) * Int64(64)
                            lo0 = Int64(0)
                            lo1 = Int64(0)
                            if cutlass.const_expr(self.window > 0):
                                lo0 = cutlass.select_(
                                    pos0 - Int64(self.window - 1) > Int64(0),
                                    pos0 - Int64(self.window - 1),
                                    Int64(0),
                                )
                                lo1 = cutlass.select_(
                                    pos1 - Int64(self.window - 1) > Int64(0),
                                    pos1 - Int64(self.window - 1),
                                    Int64(0),
                                )
                            for nt in cutlass.range_constexpr(8):
                                kc0 = k0 + Int64(nt * 8) + Int64(tid_in_group * Int32(2))
                                kc1 = kc0 + Int64(1)
                                s0 = _bf16(_mul(_bf16(acc_s[nt * 4 + 0]), Float32(0.125)))
                                s1 = _bf16(_mul(_bf16(acc_s[nt * 4 + 1]), Float32(0.125)))
                                s2 = _bf16(_mul(_bf16(acc_s[nt * 4 + 2]), Float32(0.125)))
                                s3 = _bf16(_mul(_bf16(acc_s[nt * 4 + 3]), Float32(0.125)))
                                m_row0_bad0 = (valid0 == Int32(0)) | (kc0 > pos0) | (kc0 < lo0)
                                m_row0_bad1 = (valid0 == Int32(0)) | (kc1 > pos0) | (kc1 < lo0)
                                m_row1_bad0 = (valid1 == Int32(0)) | (kc0 > pos1) | (kc0 < lo1)
                                m_row1_bad1 = (valid1 == Int32(0)) | (kc1 > pos1) | (kc1 < lo1)
                                acc_s[nt * 4 + 0] = cutlass.select_(m_row0_bad0, -Float32.inf, s0)
                                acc_s[nt * 4 + 1] = cutlass.select_(m_row0_bad1, -Float32.inf, s1)
                                acc_s[nt * 4 + 2] = cutlass.select_(m_row1_bad0, -Float32.inf, s2)
                                acc_s[nt * 4 + 3] = cutlass.select_(m_row1_bad1, -Float32.inf, s3)

                            m0_max, m1_max, l0_sum, l1_sum = online_softmax_pack_warp(
                                acc_s, acc_o, p_u32, m0_max, m1_max, l0_sum, l1_sum, Float32(LOG2_E), 8
                            )
                            pv_bf16_rs_swiz_warp(
                                p_u32, acc_o, s_v_base + buf * Int32(8192), v_row, v_row_lo, v_chunk, 64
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
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                else:
                    self._stage_quant_k_meta_v_cpasync(
                        tile_first,
                        lo_0,
                        lo_tile,
                        hi_max,
                        kv_head,
                        cache,
                        kv_step,
                        pt_t,
                        table_base,
                        seq_start,
                        step_first,
                        ring_base,
                        s_k_raw_base,
                        s_v_raw_base,
                        s_meta_base,
                        thread,
                    )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    for local in cutlass.range(my_tiles, unroll=1):
                        tile = tile_first + local * row_splits
                        self._widen_quant_k(kv_head, s_k_raw_base, s_k_base, s_meta_base, thread)
                        self._widen_quant_v(
                            kv_head,
                            s_v_raw_base,
                            s_v_base,
                            s_meta_base,
                            thread,
                            Int32(128),
                            2,
                            check_bounds=False,
                        )
                        cute.arch.sync_threads()

                        next_tile = tile + row_splits
                        has_next = (local + Int32(1)) < my_tiles
                        if has_next:
                            self._stage_quant_k_meta_v_cpasync(
                                next_tile,
                                lo_0,
                                lo_tile,
                                hi_max,
                                kv_head,
                                cache,
                                kv_step,
                                pt_t,
                                table_base,
                                seq_start,
                                step_first,
                                ring_base,
                                s_k_raw_base,
                                s_v_raw_base,
                                s_meta_base,
                                thread,
                            )

                        if warp_active != Int32(0):
                            acc_s = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
                            p_u32 = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
                            qk_bf16_swiz_warp(r_q0, r_q1, r_q2, r_q3, acc_s, s_k_base, b_row, b_chunk, 64)
                            k0 = lo_tile + Int64(tile) * Int64(64)
                            lo0 = Int64(0)
                            lo1 = Int64(0)
                            if cutlass.const_expr(self.window > 0):
                                lo0 = cutlass.select_(
                                    pos0 - Int64(self.window - 1) > Int64(0),
                                    pos0 - Int64(self.window - 1),
                                    Int64(0),
                                )
                                lo1 = cutlass.select_(
                                    pos1 - Int64(self.window - 1) > Int64(0),
                                    pos1 - Int64(self.window - 1),
                                    Int64(0),
                                )
                            for nt in cutlass.range_constexpr(8):
                                kc0 = k0 + Int64(nt * 8) + Int64(tid_in_group * Int32(2))
                                kc1 = kc0 + Int64(1)
                                s0 = _bf16(_mul(_bf16(acc_s[nt * 4 + 0]), Float32(0.125)))
                                s1 = _bf16(_mul(_bf16(acc_s[nt * 4 + 1]), Float32(0.125)))
                                s2 = _bf16(_mul(_bf16(acc_s[nt * 4 + 2]), Float32(0.125)))
                                s3 = _bf16(_mul(_bf16(acc_s[nt * 4 + 3]), Float32(0.125)))
                                m_row0_bad0 = (valid0 == Int32(0)) | (kc0 > pos0) | (kc0 < lo0)
                                m_row0_bad1 = (valid0 == Int32(0)) | (kc1 > pos0) | (kc1 < lo0)
                                m_row1_bad0 = (valid1 == Int32(0)) | (kc0 > pos1) | (kc0 < lo1)
                                m_row1_bad1 = (valid1 == Int32(0)) | (kc1 > pos1) | (kc1 < lo1)
                                acc_s[nt * 4 + 0] = cutlass.select_(m_row0_bad0, -Float32.inf, s0)
                                acc_s[nt * 4 + 1] = cutlass.select_(m_row0_bad1, -Float32.inf, s1)
                                acc_s[nt * 4 + 2] = cutlass.select_(m_row1_bad0, -Float32.inf, s2)
                                acc_s[nt * 4 + 3] = cutlass.select_(m_row1_bad1, -Float32.inf, s3)

                            m0_max, m1_max, l0_sum, l1_sum = online_softmax_pack_warp(
                                acc_s, acc_o, p_u32, m0_max, m1_max, l0_sum, l1_sum, Float32(LOG2_E), 8
                            )
                            pv_bf16_rs_swiz_warp(p_u32, acc_o, s_v_base, v_row, v_row_lo, v_chunk, 64)
                            if m0_max == -Float32.inf:
                                for nt in cutlass.range_constexpr(8):
                                    acc_o[nt * 4 + 0] = Float32(0.0)
                                    acc_o[nt * 4 + 1] = Float32(0.0)
                            if m1_max == -Float32.inf:
                                for nt in cutlass.range_constexpr(8):
                                    acc_o[nt * 4 + 2] = Float32(0.0)
                                    acc_o[nt * 4 + 3] = Float32(0.0)

                        if has_next:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()

            if warp_active != Int32(0):
                inv0, inv1, lse0, lse1 = finalize_scale_warp(
                    m0_max, m1_max, l0_sum, l1_sum, valid0, valid1, Float32(0.0), Float32(0.0), False
                )
                col_off = Int64(tid_in_group * Int32(2))
                # A one-split row is final: BF16 output, the single ordered scan. A split row
                # leaves its normalized FP32 partial and LSE for MimoRowSplitMerge.
                final = Int32(1)
                if cutlass.const_expr(self.per_row_splits):
                    final = cutlass.select_(row_splits == Int32(1), Int32(1), Int32(0))
                if final != Int32(0):
                    out_ptr = Int64(out.toint())
                    if valid0 != Int32(0):
                        row_base0 = (
                            out_ptr
                            + (((row0 + Int64(t_local0)) * Int64(self.heads) + Int64(head0)) * Int64(64) + col_off)
                            * Int64(2)
                        )
                        for nt in cutlass.range_constexpr(8):
                            word0 = pack_f32x2_to_bfloat2(acc_o[nt * 4 + 0] * inv0, acc_o[nt * 4 + 1] * inv0)
                            st_global_u32(row_base0 + Int64(nt * 16), word0)
                    if valid1 != Int32(0):
                        row_base1 = (
                            out_ptr
                            + (((row0 + Int64(t_local1)) * Int64(self.heads) + Int64(head1)) * Int64(64) + col_off)
                            * Int64(2)
                        )
                        for nt in cutlass.range_constexpr(8):
                            word1 = pack_f32x2_to_bfloat2(acc_o[nt * 4 + 2] * inv1, acc_o[nt * 4 + 3] * inv1)
                            st_global_u32(row_base1 + Int64(nt * 16), word1)
                if cutlass.const_expr(self.per_row_splits):
                    po_ptr = Int64(partial_out.toint())
                    lse_ptr = Int64(partial_lse.toint())
                    if (final == Int32(0)) & (valid0 != Int32(0)):
                        slot0 = ((row0 + Int64(t_local0)) * Int64(splits) + Int64(split)) * Int64(self.heads) \
                            + Int64(head0)
                        for nt in cutlass.range_constexpr(8):
                            st_global_v2_f32(po_ptr + (slot0 * Int64(64) + col_off) * Int64(4) + Int64(nt * 32),
                                             acc_o[nt * 4 + 0] * inv0, acc_o[nt * 4 + 1] * inv0)
                        if tid_in_group == Int32(0):
                            st_global_f32(lse_ptr + slot0 * Int64(4), lse0)
                    if (final == Int32(0)) & (valid1 != Int32(0)):
                        slot1 = ((row0 + Int64(t_local1)) * Int64(splits) + Int64(split)) * Int64(self.heads) \
                            + Int64(head1)
                        for nt in cutlass.range_constexpr(8):
                            st_global_v2_f32(po_ptr + (slot1 * Int64(64) + col_off) * Int64(4) + Int64(nt * 32),
                                             acc_o[nt * 4 + 2] * inv1, acc_o[nt * 4 + 3] * inv1)
                        if tid_in_group == Int32(0):
                            st_global_f32(lse_ptr + slot1 * Int64(4), lse1)


def _align(value):
    return (int(value) + 1023) // 1024 * 1024


class FullAttention:
    def __init__(self, heads, kv_heads, kv_cache="bf16", max_splits=1, split_chunk=0):
        # Scaling is performed before the softmax, including its BF16 boundary.
        self.heads, self.max_splits = heads, int(max_splits)
        per_row = self.max_splits > 1
        self.attn = MuseGqaAttention(heads=heads, kv_heads=kv_heads, tokens=1, window=0,
            paged=True, sink=False, direct=not per_row, softmax_scale=1.0, head=64, v_head=64,
            scaled_records=kv_cache == "fp8", kv_int=kv_cache if kv_cache in GQA_INT_FORMATS else None,
            per_row_splits=per_row, split_chunk=split_chunk if per_row else 0,
            split_cap=self.max_splits if per_row else 0)
        self.merge = (MimoRowSplitMerge(heads=heads, v_head=64, split_chunk=split_chunk, split_cap=self.max_splits)
                      if per_row else None)

    @cute.jit
    def run(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
            out: cute.Pointer, scratch: cute.Pointer, rows: Int32, table_stride: Int32, splits: Int32,
            stream: cuda.CUstream):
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
            self.attn(q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q, out,
                      partial, lse, rows, table_stride, depth, stream)
            self.merge(partial, lse, positions, out, rows, depth, stream)
        else:
            f32 = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
            self.attn(q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q, out,
                      f32, f32, rows, table_stride, Int32(1), stream)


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
                                        split_cap=self.max_splits, window=window) if per_row else None)

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        if cutlass.const_expr(self.merge is not None):
            base = Int64(scratch.toint())
            size = Int64(rows) * Int64(self.max_splits * self.heads * 64 * 4)
            partial = cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16)
            lse = cute.make_ptr(Float32, base + (size + Int64(1023)) // Int64(1024) * Int64(1024),
                                cute.AddressSpace.gmem, assumed_align=16)
            self.attn(q, ring, kv_step, positions, seq_first, ring_slots, seq_first, q, out,
                      partial, lse, rows, Int32(0), Int32(self.max_splits), stream)
            self.merge(partial, lse, positions, out, rows, Int32(self.max_splits), stream)
        else:
            f32 = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
            self.attn(q, ring, kv_step, positions, seq_first, ring_slots, seq_first, q, out,
                      f32, f32, rows, Int32(0), Int32(1), stream)


def _check(heads, max_rows):
    if heads not in (64, 128) or max_rows <= 0:
        raise ValueError("Muse requires heads 64/128 and positive max_rows")
    return heads // 8


def _record_bytes(kv_heads, kind, kv_cache):
    if kv_cache == "bf16":
        return kv_heads * 256
    if kv_cache == "fp8":
        return kv_heads * 136
    return integer_record_layout(kv_heads, 64, 64, kv_cache, swa=kind == "swa").record_bytes


def _integer_geometry(kv_heads, kind, kv_cache):
    if kv_cache not in GQA_INT_FORMATS:
        return {}
    layout = integer_record_layout(kv_heads, 64, 64, kv_cache, swa=kind == "swa")
    return dict(kv_layout_version=KV_INT_LAYOUT_VERSION, kv_group=64,
                k_format=layout.k_fmt, v_format=layout.v_fmt)


def attention_scratch_bytes(heads=128, rows=1, max_splits=1):
    """Scratch of ``rows`` rows: nothing is read at one split; else FP32 partials and LSE."""
    if int(max_splits) <= 1:
        return 1024
    rows = max(int(rows), 1)
    return _align(rows * max_splits * heads * 64 * 4) + _align(rows * max_splits * heads * 4)


def compile_attention_aot(*, heads=128, kind, route, max_rows=4096, ring_rows=6144,
                          kv_heads=None, window=2048, kv_cache="bf16", max_splits=1, split_chunk=0):
    """``max_splits > 1`` (decode route only) splits each row's key scan across CTAs.

    A row with ``keys`` visible keys uses ``clamp(ceil(keys / split_chunk), 1,
    max_splits)`` splits, from its own position alone; one-split rows keep the
    single ordered scan bit for bit. Prefill keeps the single scan.
    """
    if kv_heads is None:
        kv_heads = _check(heads, max_rows)
    elif heads <= 0 or kv_heads <= 0 or heads % kv_heads or max_rows <= 0:
        raise ValueError("Muse attention fixture requires positive divisible head counts")
    if kind not in ("full", "swa") or route not in ("prefill", "decode"):
        raise ValueError("Muse attention requires full/swa and prefill/decode")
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
    record_bytes = _record_bytes(kv_heads, kind, kv_cache)
    dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
    q = Operand("q", torch.bfloat16, f"[rows,{heads},64]")
    positions = Operand("positions", torch.int64, "[rows]", align=8)
    out = Operand("out", torch.bfloat16, f"[rows,{heads},64]", "out")
    scratch = Operand("scratch", torch.uint8, "[attention_scratch_bytes]" if max_splits > 1 else "[1024]",
                      "scratch")
    record = record_bytes // 2 if kv_cache == "bf16" else record_bytes
    if kind == "full":
        launch = (FullDecode if route == "decode" else FullPrefill)(heads, kv_heads, kv_cache, max_splits,
                                                                    split_chunk)
        operands = (q, Operand("kv_cache", dtype, f"[pages*64,{record}]", "inout"),
                    positions, Operand("page_table", torch.int32, "[rows|1,table_stride]", align=4), out, scratch)
        scalars = (Scalar("rows"), Scalar("table_stride"))
        if route == "decode":
            scalars += (Scalar("splits"),)
    else:
        launch = SwaAttention(heads, kv_heads, ring_rows, window, kv_cache, max_splits, split_chunk)
        operands = (q, Operand("kv_step", dtype, f"[rows,{record}]"),
                    Operand("ring", dtype, f"[rings*{ring_rows},{record}]", "inout"), positions,
                    Operand("ring_slots", torch.int64, "[rows]", align=8),
                    Operand("seq_first", torch.int32, "[rows]", align=4), out, scratch)
        scalars = (Scalar("rows"),)
    return compile_program(launch, name=f"muse_attention_{kind}", operands=operands, scalars=scalars,
        key=(heads, kv_heads, kind, route, max_rows, ring_rows, window, kv_cache) + (
            (max_splits, split_chunk, launch.attn.key(), launch.merge.key()) if max_splits > 1 else ()),
        geometry=dict(heads=heads, kv_heads=kv_heads, head_dim=64, kind=kind, route=route,
                      max_rows=max_rows, ring_rows=ring_rows, window=window if kind == "swa" else 0,
                      max_splits=max_splits, split_chunk=split_chunk, per_row_splits=max_splits > 1,
                      rows_per_cta=1, kv_cache=kv_cache,
                      record_bytes=record_bytes, **_integer_geometry(kv_heads, kind, kv_cache)),
        scratch={"scratch": lambda rows: attention_scratch_bytes(heads, rows, max_splits)})


def compile_swa_commit_aot(*, heads=128, max_rows=4096, ring_rows=6144, kv_cache="bf16"):
    kv_heads = _check(heads, max_rows)
    record_bytes = _record_bytes(kv_heads, "swa", kv_cache)
    dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
    record = record_bytes // 2 if kv_cache == "bf16" else record_bytes
    return compile_program(MimoRingCommit(record=kv_heads * 128, ring_rows=ring_rows,
                                         record_bytes=record_bytes),
        name="muse_swa_commit", operands=(
            Operand("kv_step", dtype, f"[rows,{record}]"),
            Operand("ring", dtype, f"[rings*{ring_rows},{record}]", "inout"),
            Operand("ring_slots", torch.int64, "[rows]", align=8),
            Operand("seq_first", torch.int32, "[rows]", align=4)),
        scalars=(Scalar("rows"),), key=(heads, ring_rows, max_rows, kv_cache),
        geometry=dict(heads=heads, kv_heads=kv_heads, ring_rows=ring_rows, max_rows=max_rows,
                      kv_cache=kv_cache, record_bytes=record_bytes,
                      **_integer_geometry(kv_heads, "swa", kv_cache)))
