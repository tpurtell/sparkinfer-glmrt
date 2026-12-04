"""Wide-prefill K8/K6 BF16 kernels with 4-stage WS pipeline and 2D L2 swizzle.

Covers both large-tile ``BM=128, BN=128`` (1 CTA/SM, 4 stages via L1-bypass
``cp.async.cg`` with partial reg carry ``_P128_SC_M_START=2`` when ``splits > 1``)
and occupancy-filling ``BM=64, BN=64`` (2 CTAs/SM, 4 stages, zero SMEM
accumulator spill) for narrow-N, last-wave tail decomposition, and rows in
65..129. Preserves exact K128 block-scale accumulation and ascending K1024
split ``add.rn.f32`` order for bitwise parity with stock ``multiply``.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    _f16x2_to_bf16x2,
    packed_dequant_trellis_mul1_to_half2x4,
    packed_dequant_trellis_stream_to_half2x4,
    shared_ptr_to_u32,
)
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from ._native import (
    _WS_A_STAGE_BYTES,
    _WS_CONSUMER_THREADS,
    _WS_PRODUCER_THREADS,
    _cp_async4_x2_commit,
    _cp_async4_x4_commit,
    _cp_async_wait_n,
    _dequant_k8_words_to_half2x4,
    _fence_mbar_init,
    _k6_align_shfl,
    _k8_shfl_prev_pure,
    _ld_global_nc_u32_offset,
    _ld_global_nc_v2_u32_offset,
    _ld_ring_v4_u32_offset,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait_ticks,
    _st_global_cs_v2_f32_offset,
    _st_global_v2_f32_offset,
    _st_shared_v4_u32_offset,
    add_rn_f32,
    bf16_mma_m16n8k16_f32,
    ld_shared_v2_f32_offset,
    ldmatrix_m8n8x4_b16_offset,
    st_shared_v2_f32_offset,
)

_P128_STAGES = 4
_P128_STAGE_BYTES = _WS_A_STAGE_BYTES + 8192  # 8192 (A) + 8192 (B) = 16384 B
_P128_BAR_OFF = _P128_STAGES * _P128_STAGE_BYTES  # 65536 B
_P128_SC_OFF = _P128_BAR_OFF + 128  # 65664 B
_P128_SC_M_START = 2  # 2 * 16384 = 32768 B carry -> 98432 B <= 101376 B
_P128_PRODUCER_REGS = 72
_P128_CONSUMER_REGS = 216

_P64_STAGES = 4
_P64_A_STAGE_BYTES = 4096  # 64 x 32 BF16
_P64_B_STAGE_BYTES = 4096  # 32 x 64 BF16
_P64_STAGE_BYTES = _P64_A_STAGE_BYTES + _P64_B_STAGE_BYTES  # 8192 B
_P64_BAR_OFF = _P64_STAGES * _P64_STAGE_BYTES  # 32768 B
_P64_SMEM_BYTES = _P64_BAR_OFF + 128  # 32896 B (2 CTAs/SM -> 65792 B)
_P64_PRODUCER_THREADS = 128
_P64_CONSUMER_THREADS = 128
_P64_PRODUCER_REGS = 96
_P64_CONSUMER_REGS = 160


@cute.jit
def _load_trellis_words(ptr: Int64, offset: cutlass.Constexpr, bits: cutlass.Constexpr):
    if cutlass.const_expr(bits == 6):
        return _ld_global_nc_u32_offset(ptr, offset), _ld_global_nc_u32_offset(ptr, offset + 4)
    return _ld_global_nc_v2_u32_offset(ptr, offset)


@cute.jit
def _dequant_bf16_tile(
    u0: Uint32, u1: Uint32, prev_lane: Int32, shift: Int32,
    bits: cutlass.Constexpr, mul1: cutlass.Constexpr,
):
    if cutlass.const_expr(bits == 6):
        lo, hi = _k6_align_shfl(u0, u1, prev_lane, shift)
        if cutlass.const_expr(mul1):
            b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(lo, hi, 6)
        else:
            b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(lo, hi, 6)
    else:
        z0 = _k8_shfl_prev_pure(u1, prev_lane)
        b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(z0, u0, u1, mul1)
    return (
        _f16x2_to_bf16x2(b0),
        _f16x2_to_bf16x2(b1),
        _f16x2_to_bf16x2(b2),
        _f16x2_to_bf16x2(b3),
    )


@cute.jit
def _swizzle_m_nb(task: Int32, m_tiles: Int32, n_tiles: Int32, group_m: Int32):
    """Serpentine M-grouped L2 swizzle mapping 1D task -> (m_block, nb)."""
    g_size = group_m * n_tiles
    g_idx = task // g_size
    g_m_base = g_idx * group_m
    rem = task - g_m_base * n_tiles
    tile_m = min(group_m, m_tiles - g_m_base)
    nb_raw = rem // tile_m
    nb = (n_tiles - Int32(1) - nb_raw) if (g_idx & Int32(1)) != Int32(0) else nb_raw
    m_block = g_m_base + (rem - nb_raw * tile_m)
    return m_block, nb


@cute.jit
def _swizzle_tile(task: Int32, m_tiles: Int32, n_tiles: Int32, swizzle_cfg: Int32):
    """Signed swizzle: >0 is M-grouped serpentine, <0 is N-grouped serpentine."""
    m_block = Int32(0)
    nb = Int32(0)
    if swizzle_cfg > Int32(0):
        m_block, nb = _swizzle_m_nb(task, m_tiles, n_tiles, swizzle_cfg)
    else:
        nb, m_block = _swizzle_m_nb(task, n_tiles, m_tiles, Int32(0) - swizzle_cfg)
    return m_block, nb


@cute.jit
def _p64_task_tile(
    task: Int32, m64: Int32, n64: Int32, group_m: Int32,
    prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
):
    """Map linear task -> (m_block_64, nb64) for full grid or post-prefix tail."""
    m_block = Int32(0)
    nb64 = Int32(0)
    if prefix_128 <= Int32(0):
        m_block, nb64 = _swizzle_m_nb(task, m64, n64, group_m)
    else:
        n128 = n64 >> Int32(1)
        rem_q = (m_main * n128 - prefix_128) * Int32(4)
        if task < rem_q:
            orig_t = prefix_128 + (task >> Int32(2))
            m128_b, n128_b = _swizzle_tile(orig_t, m_main, n128, swizzle_128)
            m_block = m128_b * Int32(2) + ((task >> Int32(1)) & Int32(1))
            nb64 = n128_b * Int32(2) + (task & Int32(1))
        else:
            t_rem = task - rem_q
            m_block = m_main * Int32(2) + (t_rem // n64)
            nb64 = t_rem % n64
    return m_block, nb64


class WidePrefillK8K6:
    """Warp-specialized K8/K6 BF16 prefill kernels (128x128 4-stage + 64x64 2-CTA/SM)."""

    def __init__(self, native):
        self.k = native.k
        self.n = native.n
        self.bits = native.bits
        self.mul1 = native.mul1
        self.input_units = native.input_units
        self.splits = native.splits
        self.rotations = native.rotations
        self.max_rows = native.max_rows

    def _p128_storage(self):
        sc_bytes = (4 - _P128_SC_M_START) * 16384 if self.splits > 1 else 0
        total_bytes = _P128_SC_OFF + sc_bytes if self.splits > 1 else _P128_BAR_OFF + 128

        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, total_bytes], 1024],
        }
        return cute.struct(Storage)

    def _p64_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _P64_SMEM_BYTES], 1024],
        }
        return cute.struct(Storage)

    @cute.jit
    def _produce_128_tile(
        self, m_block: Int32, nb: Int32, x_addr: Int64, payload_ptr: Int64,
        rows: Int32, pw: Int32, lane: Int32, r_p: Int32, c_p: Int32,
        smem_a_base: Int32, prod_b_base: Int32, bar_full: Int32, bar_empty: Int32,
        step_k128: Int32, started: Int32,
    ):
        m_row0 = m_block * Int32(128) + r_p
        row_step32 = Int64(32 * self.k * 2)
        x0 = x_addr + (m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(8)).to(Int64)) * Int64(2)
        x1 = x0 + row_step32
        x2 = x1 + row_step32
        x3 = x2 + row_step32
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
        sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
        tile_bytes = 32 * self.bits
        kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
        base_unit_tile = (
            nb * Int32(64)
            if cutlass.const_expr(self.input_units)
            else nb * Int32(self.k // 16 * 8)
        )
        lane_byte = lane * Int32(8)
        if cutlass.const_expr(self.bits == 6):
            lane_byte = ((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))) * Int32(4)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        p0 = payload_ptr + (base_unit_tile + pw * Int32(2)).to(Int64) * Int64(tile_bytes) + lane_byte.to(Int64)
        prev_lane = (lane + Int32(31)) & Int32(31)
        raw_u0 = cute.make_rmem_tensor(4, Uint32)
        raw_u1 = cute.make_rmem_tensor(4, Uint32)
        cur_u0 = cute.make_rmem_tensor(4, Uint32)
        cur_u1 = cute.make_rmem_tensor(4, Uint32)
        for t in cutlass.range_constexpr(4):
            dk, j = t // 2, t % 2
            u0, u1 = _load_trellis_words(p0, (dk * 8 + j) * tile_bytes, self.bits)
            raw_u0[t], raw_u1[t] = u0, u1
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            prod_parity = (step_k128 & Int32(1)) ^ Int32(1)
            for sub in cutlass.range_constexpr(4):
                s_off = sub * _P128_STAGE_BYTES
                for t in cutlass.range_constexpr(4):
                    cur_u0[t], cur_u1[t] = raw_u0[t], raw_u1[t]
                if cutlass.const_expr(sub < 3):
                    for t in cutlass.range_constexpr(4):
                        dk, j = t // 2, t % 2
                        u0, u1 = _load_trellis_words(p0, ((2 * (sub + 1) + dk) * 8 + j) * tile_bytes, self.bits)
                        raw_u0[t], raw_u1[t] = u0, u1
                else:
                    p0 = p0 + kb_byte_stride
                    if kb + Int32(1) < num_kb:
                        for t in cutlass.range_constexpr(4):
                            dk, j = t // 2, t % 2
                            u0, u1 = _load_trellis_words(p0, (dk * 8 + j) * tile_bytes, self.bits)
                            raw_u0[t], raw_u1[t] = u0, u1
                _mbar_wait_ticks(bar_empty + Int32(sub * 8), prod_parity)
                _cp_async4_x4_commit(smem_a_base, s_off, x0, x1, x2, x3, sub * 64, sz0, sz1, sz2, sz3)
                for dk in cutlass.range_constexpr(2):
                    for j in cutlass.range_constexpr(2):
                        t = 2 * dk + j
                        b0, b1, b2, b3 = _dequant_bf16_tile(cur_u0[t], cur_u1[t], prev_lane, shift, self.bits, self.mul1)
                        _st_shared_v4_u32_offset(prod_b_base, s_off + dk * 4096 + j * 512, b0, b1, b2, b3)
                prev_bar = Int32(((sub - 1) & 3) * 8)
                if cutlass.const_expr(sub == 0):
                    if started > Int32(0):
                        _cp_async_wait_n(1)
                        _mbar_arrive(bar_full + prev_bar)
                    started = Int32(1)
                else:
                    _cp_async_wait_n(1)
                    _mbar_arrive(bar_full + prev_bar)
            x0 = x0 + Int64(256)
            x1 = x1 + Int64(256)
            x2 = x2 + Int64(256)
            x3 = x3 + Int64(256)
            step_k128 += Int32(1)
        return step_k128, started

    @cute.jit
    def _mma_128_half_j(
        self, acc: cute.Tensor, a_frag: cute.Tensor,
        b0: Uint32, b1: Uint32, b2: Uint32, b3: Uint32,
        j: cutlass.Constexpr,
        load_next_a: cutlass.Constexpr, a_next_base: Int32, a_next_off: cutlass.Constexpr,
    ):
        n0, n1 = 2 * j, 2 * j + 1
        for m_local in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, n0, 0], acc[m_local, n0, 1], acc[m_local, n0, 2], acc[m_local, n0, 3],
                a0, a1, a2, a3, b0, b1,
            )
            acc[m_local, n0, 0], acc[m_local, n0, 1], acc[m_local, n0, 2], acc[m_local, n0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, n1, 0], acc[m_local, n1, 1], acc[m_local, n1, 2], acc[m_local, n1, 3],
                a0, a1, a2, a3, b2, b3,
            )
            acc[m_local, n1, 0], acc[m_local, n1, 1], acc[m_local, n1, 2], acc[m_local, n1, 3] = d0, d1, d2, d3
            if cutlass.const_expr(load_next_a):
                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_next_base, a_next_off + m_local * 1024)
                a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = na0, na1, na2, na3

    @cute.jit
    def _mma_128_last_j1_scaled(
        self, total: cute.Tensor, acc: cute.Tensor, a_frag: cute.Tensor,
        b0: Uint32, b1: Uint32, b2: Uint32, b3: Uint32, scale: Float32,
    ):
        for m_local in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3],
                a0, a1, a2, a3, b0, b1,
            )
            acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3] = d0, d1, d2, d3
            # Overlap completed n=0,1 K128 scale accumulation with n=2,3 HMMAs.
            for n in cutlass.range_constexpr(2):
                for v in cutlass.range_constexpr(4):
                    total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 3, 0], acc[m_local, 3, 1], acc[m_local, 3, 2], acc[m_local, 3, 3],
                a0, a1, a2, a3, b2, b3,
            )
            acc[m_local, 3, 0], acc[m_local, 3, 1], acc[m_local, 3, 2], acc[m_local, 3, 3] = d0, d1, d2, d3

    @cute.jit
    def _consume_128_tile(
        self, total: cute.Tensor, out_lo: cute.Tensor, task: Int32,
        m_tiles_lim: Int32, swizzle_cfg: Int32,
        scales: cute.Tensor, output: cute.Tensor, rows: Int32, ring: Int32,
        cons_a_base0: Int32, cons_a_base1: Int32, cons_b_base: Int32,
        step_k128: Int32,
    ) -> Int32:
        a_frag = cute.make_rmem_tensor((4, 4), Uint32)
        acc = cute.make_rmem_tensor((4, 4, 4), Float32)
        num_kb = Int32(self.k // 128)
        bar_full = ring + Int32(_P128_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128_STAGES)
        _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
        for m_local in cutlass.range_constexpr(4):
            a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
            )
        bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base, 0)
        for split in cutlass.range(self.splits, unroll=1):
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < num_kb:
                    scale = _side_value(scales.iterator.toint(), kb)
                    acc.fill(Float32(0.0))
                    cons_parity = step_k128 & Int32(1)
                    for sub in cutlass.range_constexpr(4):
                        s_off = sub * _P128_STAGE_BYTES
                        bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base, s_off + 512)
                        self._mma_128_half_j(acc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base1, 0)
                        bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base, s_off + 4096)
                        self._mma_128_half_j(acc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, True, cons_a_base1, s_off)
                        if cutlass.const_expr(sub < 3):
                            ns_off = (sub + 1) * _P128_STAGE_BYTES
                            _mbar_wait_ticks(bar_full + Int32((sub + 1) * 8), cons_parity)
                            bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base, s_off + 4608)
                            self._mma_128_half_j(acc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base0, 0)
                            bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base, ns_off)
                            self._mma_128_half_j(acc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, True, cons_a_base0, ns_off)
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                        else:
                            bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base, s_off + 4608)
                            self._mma_128_half_j(acc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base0, 0)
                            self._mma_128_last_j1_scaled(total, acc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, scale)
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                            step_k128 += Int32(1)
                            if kb + Int32(1) < num_kb:
                                _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
                                for m_local in cutlass.range_constexpr(4):
                                    a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                                        ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
                                    )
                                bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base, 0)
                            for m_local in cutlass.range_constexpr(4):
                                for n_rel in cutlass.range_constexpr(2):
                                    n = 2 + n_rel
                                    for v in cutlass.range_constexpr(4):
                                        total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            if cutlass.const_expr(self.splits > 1):
                cons_sc_base = ring + Int32(_P128_SC_OFF) + Int32(cute.arch.thread_idx()[0]) * Int32(8)
                if split == Int32(0):
                    for m_local in cutlass.range_constexpr(_P128_SC_M_START):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(Float32(0.0), total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128_SC_M_START):
                        m_idx = _P128_SC_M_START + sc_idx
                        for n in cutlass.range_constexpr(4):
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 0]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 2]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 3]),
                            )
                elif split < Int32(self.splits - 1):
                    for m_local in cutlass.range_constexpr(_P128_SC_M_START):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(out_lo[m_local, n, v], total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128_SC_M_START):
                        m_idx = _P128_SC_M_START + sc_idx
                        sc_frag = cute.make_rmem_tensor((4, 4), Float32)
                        for n in cutlass.range_constexpr(4):
                            sc_frag[n, 0], sc_frag[n, 1] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 8 + n * 2) * 2048)
                            sc_frag[n, 2], sc_frag[n, 3] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048)
                        for n in cutlass.range_constexpr(4):
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2) * 2048,
                                add_rn_f32(sc_frag[n, 0], total[m_idx, n, 0]),
                                add_rn_f32(sc_frag[n, 1], total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048,
                                add_rn_f32(sc_frag[n, 2], total[m_idx, n, 2]),
                                add_rn_f32(sc_frag[n, 3], total[m_idx, n, 3]),
                            )
                else:
                    for m_local in cutlass.range_constexpr(_P128_SC_M_START):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(out_lo[m_local, n, v], total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128_SC_M_START):
                        m_idx = _P128_SC_M_START + sc_idx
                        sc_frag = cute.make_rmem_tensor((4, 4), Float32)
                        for n in cutlass.range_constexpr(4):
                            sc_frag[n, 0], sc_frag[n, 1] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 8 + n * 2) * 2048)
                            sc_frag[n, 2], sc_frag[n, 3] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048)
                        for n in cutlass.range_constexpr(4):
                            total[m_idx, n, 0] = add_rn_f32(sc_frag[n, 0], total[m_idx, n, 0])
                            total[m_idx, n, 1] = add_rn_f32(sc_frag[n, 1], total[m_idx, n, 1])
                            total[m_idx, n, 2] = add_rn_f32(sc_frag[n, 2], total[m_idx, n, 2])
                            total[m_idx, n, 3] = add_rn_f32(sc_frag[n, 3], total[m_idx, n, 3])
        m_block, nb = _swizzle_tile(task, m_tiles_lim, Int32(self.n // 128), swizzle_cfg)
        output_ptr = output.iterator.toint()
        tid_out = Int32(cute.arch.thread_idx()[0])
        lane_out = tid_out & Int32(31)
        cw_out = tid_out >> Int32(5)
        row_base = m_block * Int32(128) + (cw_out >> Int32(2)) * Int32(64) + (lane_out >> Int32(2))
        col_base = nb * Int32(128) + (cw_out & Int32(3)) * Int32(32) + (lane_out & Int32(3)) * Int32(2)
        out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
        for m_local in cutlass.range_constexpr(4):
            row0 = row_base + Int32(m_local * 16)
            row1 = row0 + Int32(8)
            if cutlass.const_expr(self.splits <= 1):
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(r0_addr, n * 32, add_rn_f32(Float32(0.0), total[m_local, n, 0]), add_rn_f32(Float32(0.0), total[m_local, n, 1]))
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(r1_addr, n * 32, add_rn_f32(Float32(0.0), total[m_local, n, 2]), add_rn_f32(Float32(0.0), total[m_local, n, 3]))
            elif cutlass.const_expr(m_local < _P128_SC_M_START):
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(r0_addr, n * 32, out_lo[m_local, n, 0], out_lo[m_local, n, 1])
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(r1_addr, n * 32, out_lo[m_local, n, 2], out_lo[m_local, n, 3])
            else:
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(r0_addr, n * 32, total[m_local, n, 0], total[m_local, n, 1])
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(r1_addr, n * 32, total[m_local, n, 2], total[m_local, n, 3])
        return step_k128

    @cute.kernel
    def prefill_128_swizzled(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        output: cute.Tensor, rows: Int32, rotation_id: Int32,
        swizzle_cfg: Int32, m_tiles_lim: Int32, task_limit: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p128_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_P128_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P128_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_P128_PRODUCER_REGS)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_WS_A_STAGE_BYTES) + pw * Int32(1024) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            n_tiles = Int32(self.n // 128)
            step = Int32(cute.arch.grid_dim()[0])
            p_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            started = Int32(0)
            while p_task < task_limit:
                m_block, nb = _swizzle_tile(p_task, m_tiles_lim, n_tiles, swizzle_cfg)
                step_k128, started = self._produce_128_tile(
                    m_block, nb, x_addr, payload_ptr, rows, pw, lane, r_p, c_p,
                    smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                p_task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(_P128_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            cons_b_base = ring + Int32(_WS_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            total = cute.make_rmem_tensor((4, 4, 4), Float32)
            out_lo = cute.make_rmem_tensor((_P128_SC_M_START if self.splits > 1 else 1, 4, 4), Float32)
            c_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            while c_task < task_limit:
                step_k128 = self._consume_128_tile(
                    total, out_lo, c_task, m_tiles_lim, swizzle_cfg,
                    scales, output, rows, ring, cons_a_base0, cons_a_base1, cons_b_base,
                    step_k128,
                )
                c_task += Int32(cute.arch.grid_dim()[0])

    @cute.jit
    def _produce_64_tile(
        self, m_block: Int32, nb64: Int32, split_begin: Int32, split_count: Int32,
        x_addr: Int64, payload_ptr: Int64, rows: Int32, pw: Int32, lane: Int32,
        r_p: Int32, c_p: Int32, smem_a_base: Int32, prod_b_base: Int32,
        bar_full: Int32, bar_empty: Int32, step_k128: Int32, started: Int32,
    ):
        m_row0 = m_block * Int32(64) + r_p
        kb_start = split_begin * Int32(8)
        kb_end = min(Int32(self.k // 128), (split_begin + split_count) * Int32(8))
        kb_count = kb_end - kb_start
        x0 = x_addr + (m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(8)).to(Int64)) * Int64(2) + kb_start.to(Int64) * Int64(256)
        x1 = x0 + Int64(32 * self.k * 2)
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        tile_bytes = 32 * self.bits
        kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
        nb128 = nb64 >> Int32(1)
        half_n = nb64 & Int32(1)
        unit_stride = 64 if self.input_units else (self.k // 16 * 8)
        lane_byte = lane * Int32(8)
        if cutlass.const_expr(self.bits == 6):
            lane_byte = ((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))) * Int32(4)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        p0 = (
            payload_ptr
            + (nb128.to(Int64) * Int64(unit_stride) + (half_n * Int32(4) + pw).to(Int64)) * Int64(tile_bytes)
            + kb_start.to(Int64) * kb_byte_stride
            + lane_byte.to(Int64)
        )
        prev_lane = (lane + Int32(31)) & Int32(31)
        raw0_u0 = cute.make_rmem_tensor(2, Uint32)
        raw0_u1 = cute.make_rmem_tensor(2, Uint32)
        raw1_u0 = cute.make_rmem_tensor(2, Uint32)
        raw1_u1 = cute.make_rmem_tensor(2, Uint32)
        cur_u0 = cute.make_rmem_tensor(2, Uint32)
        cur_u1 = cute.make_rmem_tensor(2, Uint32)
        for dk in cutlass.range_constexpr(2):
            u0, u1 = _load_trellis_words(p0, (dk * 8) * tile_bytes, self.bits)
            raw0_u0[dk], raw0_u1[dk] = u0, u1
            v0, v1 = _load_trellis_words(p0, ((2 + dk) * 8) * tile_bytes, self.bits)
            raw1_u0[dk], raw1_u1[dk] = v0, v1
        for kb_rel in cutlass.range(kb_count, unroll=4):
            kb = kb_start + kb_rel
            prod_parity = (step_k128 & Int32(1)) ^ Int32(1)
            for sub in cutlass.range_constexpr(4):
                s_off = sub * _P64_STAGE_BYTES
                for dk in cutlass.range_constexpr(2):
                    cur_u0[dk], cur_u1[dk] = raw0_u0[dk], raw0_u1[dk]
                    raw0_u0[dk], raw0_u1[dk] = raw1_u0[dk], raw1_u1[dk]
                if cutlass.const_expr(sub < 2):
                    for dk in cutlass.range_constexpr(2):
                        u0, u1 = _load_trellis_words(p0, ((2 * (sub + 2) + dk) * 8) * tile_bytes, self.bits)
                        raw1_u0[dk], raw1_u1[dk] = u0, u1
                elif cutlass.const_expr(sub == 2):
                    p0 = p0 + kb_byte_stride
                    if kb + Int32(1) < kb_end:
                        for dk in cutlass.range_constexpr(2):
                            u0, u1 = _load_trellis_words(p0, (dk * 8) * tile_bytes, self.bits)
                            raw1_u0[dk], raw1_u1[dk] = u0, u1
                else:
                    if kb + Int32(1) < kb_end:
                        for dk in cutlass.range_constexpr(2):
                            u0, u1 = _load_trellis_words(p0, ((2 + dk) * 8) * tile_bytes, self.bits)
                            raw1_u0[dk], raw1_u1[dk] = u0, u1
                _mbar_wait_ticks(bar_empty + Int32(sub * 8), prod_parity)
                _cp_async4_x2_commit(smem_a_base, s_off, x0, x1, sub * 64, sz0, sz1)
                for dk in cutlass.range_constexpr(2):
                    b0, b1, b2, b3 = _dequant_bf16_tile(cur_u0[dk], cur_u1[dk], prev_lane, shift, self.bits, self.mul1)
                    _st_shared_v4_u32_offset(prod_b_base, s_off + dk * 2048, b0, b1, b2, b3)
                prev_bar = Int32(((sub - 1) & 3) * 8)
                if cutlass.const_expr(sub == 0):
                    if started > Int32(0):
                        _cp_async_wait_n(1)
                        _mbar_arrive(bar_full + prev_bar)
                    started = Int32(1)
                else:
                    _cp_async_wait_n(1)
                    _mbar_arrive(bar_full + prev_bar)
            x0 = x0 + Int64(256)
            x1 = x1 + Int64(256)
            step_k128 += Int32(1)
        return step_k128, started

    @cute.jit
    def _mma_64_dk_step(
        self, acc: cute.Tensor, a_frag: cute.Tensor, b_frag: cute.Tensor,
        load_next_a: cutlass.Constexpr, a_next_base: Int32, a_next_off: int,
    ):
        for m_local in cutlass.range_constexpr(2):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            for j in cutlass.range_constexpr(2):
                n0, n1 = 2 * j, 2 * j + 1
                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                    acc[m_local, n0, 0], acc[m_local, n0, 1], acc[m_local, n0, 2], acc[m_local, n0, 3],
                    a0, a1, a2, a3, b_frag[j, 0], b_frag[j, 1],
                )
                acc[m_local, n0, 0], acc[m_local, n0, 1], acc[m_local, n0, 2], acc[m_local, n0, 3] = d0, d1, d2, d3
                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                    acc[m_local, n1, 0], acc[m_local, n1, 1], acc[m_local, n1, 2], acc[m_local, n1, 3],
                    a0, a1, a2, a3, b_frag[j, 2], b_frag[j, 3],
                )
                acc[m_local, n1, 0], acc[m_local, n1, 1], acc[m_local, n1, 2], acc[m_local, n1, 3] = d0, d1, d2, d3
            if cutlass.const_expr(load_next_a):
                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_next_base, a_next_off + m_local * 1024)
                a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = na0, na1, na2, na3

    @cute.jit
    def _consume_64_tile(
        self, total: cute.Tensor, grand: cute.Tensor, tid: Int32, m_block: Int32, nb64: Int32,
        split_begin: Int32, split_count: Int32, to_partial: cutlass.Constexpr,
        scales_ptr: Int64, dst_ptr: Int64, rows: Int32,
        cons_a_base0: Int32, cons_a_base1: Int32, cons_b_base: Int32,
        bar_full: Int32, bar_empty: Int32, step_k128: Int32,
    ) -> Int32:
        a_frag = cute.make_rmem_tensor((2, 4), Uint32)
        b0 = cute.make_rmem_tensor((2, 4), Uint32)
        b1 = cute.make_rmem_tensor((2, 4), Uint32)
        acc = cute.make_rmem_tensor((2, 4, 4), Float32)
        num_kb_total = Int32(self.k // 128)
        kb_end = min(num_kb_total, (split_begin + split_count) * Int32(8))
        if cutlass.const_expr(not to_partial):
            grand.fill(Float32(0.0))
        _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
        for m_local in cutlass.range_constexpr(2):
            a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
            )
        b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base, 0)
        b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base, 512)
        for s_rel in cutlass.range(split_count, unroll=1):
            split = split_begin + s_rel
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < kb_end:
                    scale = _side_value(scales_ptr, kb)
                    acc.fill(Float32(0.0))
                    cons_parity = step_k128 & Int32(1)
                    for sub in cutlass.range_constexpr(4):
                        s_off = sub * _P64_STAGE_BYTES
                        b1[0, 0], b1[0, 1], b1[0, 2], b1[0, 3] = _ld_ring_v4_u32_offset(cons_b_base, s_off + 2048)
                        b1[1, 0], b1[1, 1], b1[1, 2], b1[1, 3] = _ld_ring_v4_u32_offset(cons_b_base, s_off + 2560)
                        self._mma_64_dk_step(acc, a_frag, b0, True, cons_a_base1, s_off)
                        if cutlass.const_expr(sub < 3):
                            ns_off = (sub + 1) * _P64_STAGE_BYTES
                            _mbar_wait_ticks(bar_full + Int32((sub + 1) * 8), cons_parity)
                            b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base, ns_off)
                            b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base, ns_off + 512)
                            self._mma_64_dk_step(acc, a_frag, b1, True, cons_a_base0, ns_off)
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                        else:
                            self._mma_64_dk_step(acc, a_frag, b1, False, cons_a_base0, 0)
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                            step_k128 += Int32(1)
                            if kb + Int32(1) < kb_end:
                                _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
                                b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base, 0)
                                b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base, 512)
                                for m_local in cutlass.range_constexpr(2):
                                    a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                                        ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
                                    )
                            for m_local in cutlass.range_constexpr(2):
                                for n in cutlass.range_constexpr(4):
                                    for v in cutlass.range_constexpr(4):
                                        total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            if cutlass.const_expr(not to_partial):
                for m_local in cutlass.range_constexpr(2):
                    for n in cutlass.range_constexpr(4):
                        for v in cutlass.range_constexpr(4):
                            grand[m_local, n, v] = add_rn_f32(grand[m_local, n, v], total[m_local, n, v])
        lane_out = tid & Int32(31)
        cw_out = tid >> Int32(5)
        row_base = m_block * Int32(64) + (cw_out >> Int32(1)) * Int32(32) + (lane_out >> Int32(2))
        col_base = nb64 * Int32(64) + (cw_out & Int32(1)) * Int32(32) + (lane_out & Int32(3)) * Int32(2)
        if cutlass.const_expr(to_partial):
            row_stride_elems = Int64(self.splits * self.n)
            split_off_bytes = Int64((split_begin.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4))
            for m_local in cutlass.range_constexpr(2):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if row0 < rows:
                    r0_addr = dst_ptr + row0.to(Int64) * row_stride_elems * Int64(4) + split_off_bytes
                    for n in cutlass.range_constexpr(4):
                        _st_global_v2_f32_offset(r0_addr, n * 32, total[m_local, n, 0], total[m_local, n, 1])
                if row1 < rows:
                    r1_addr = dst_ptr + row1.to(Int64) * row_stride_elems * Int64(4) + split_off_bytes
                    for n in cutlass.range_constexpr(4):
                        _st_global_v2_f32_offset(r1_addr, n * 32, total[m_local, n, 2], total[m_local, n, 3])
        else:
            out_col_base = dst_ptr + col_base.to(Int64) * Int64(4)
            for m_local in cutlass.range_constexpr(2):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(r0_addr, n * 32, grand[m_local, n, 0], grand[m_local, n, 1])
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(r1_addr, n * 32, grand[m_local, n, 2], grand[m_local, n, 3])
        return step_k128

    @cute.kernel
    def prefill_64_swizzled(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        output: cute.Tensor, rows: Int32, rotation_id: Int32,
        group_m: Int32, prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p64_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_P64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P64_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P64_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_P64_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_P64_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        m_tiles = (rows + Int32(63)) // Int32(64)
        n64_tiles = Int32(self.n // 64)
        n128_tiles = Int32(self.n // 128)
        total_tasks = (
            (m_main * n128_tiles - prefix_128) * Int32(4) + (m_tiles - m_main * Int32(2)) * n64_tiles
            if prefix_128 > Int32(0)
            else m_tiles * n64_tiles
        )
        step_k128 = Int32(0)
        if tid >= Int32(_P64_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_P64_PRODUCER_REGS)
            ptid = tid - Int32(_P64_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_P64_A_STAGE_BYTES) + pw * Int32(512) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            started = Int32(0)
            while task < total_tasks:
                m_block, nb64 = _p64_task_tile(
                    task, m_tiles, n64_tiles, group_m, prefix_128, m_main, swizzle_128,
                )
                step_k128, started = self._produce_64_tile(
                    m_block, nb64, Int32(0), Int32(self.splits), x_addr, payload_ptr, rows,
                    pw, lane, r_p, c_p, smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(_P64_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(1)
            n_warp = cw & Int32(1)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(2048) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            cons_b_base = ring + Int32(_P64_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            scales_ptr = scales.iterator.toint()
            output_ptr = output.iterator.toint()
            total = cute.make_rmem_tensor((2, 4, 4), Float32)
            grand = cute.make_rmem_tensor((2, 4, 4), Float32)
            while task < total_tasks:
                m_block, nb64 = _p64_task_tile(
                    task, m_tiles, n64_tiles, group_m, prefix_128, m_main, swizzle_128,
                )
                step_k128 = self._consume_64_tile(
                    total, grand, tid, m_block, nb64, Int32(0), Int32(self.splits), False,
                    scales_ptr, output_ptr, rows,
                    cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty, step_k128,
                )
                task += step

    @cute.kernel
    def prefill_64_splitk(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, rows: Int32, rotation_id: Int32, group_m: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p64_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_P64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P64_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P64_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_P64_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_P64_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        m_tiles = (rows + Int32(63)) // Int32(64)
        n64_tiles = Int32(self.n // 64)
        tile_count = m_tiles * n64_tiles
        total_tasks = tile_count * Int32(self.splits)
        step_k128 = Int32(0)
        if tid >= Int32(_P64_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_P64_PRODUCER_REGS)
            ptid = tid - Int32(_P64_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_P64_A_STAGE_BYTES) + pw * Int32(512) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            started = Int32(0)
            while task < total_tasks:
                split_idx = task // tile_count
                tile_id = task - split_idx * tile_count
                m_block, nb64 = _swizzle_m_nb(tile_id, m_tiles, n64_tiles, group_m)
                step_k128, started = self._produce_64_tile(
                    m_block, nb64, split_idx, Int32(1), x_addr, payload_ptr, rows,
                    pw, lane, r_p, c_p, smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(_P64_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(1)
            n_warp = cw & Int32(1)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(2048) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            cons_b_base = ring + Int32(_P64_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            scales_ptr = scales.iterator.toint()
            partial_ptr = partial.iterator.toint()
            total = cute.make_rmem_tensor((2, 4, 4), Float32)
            grand = cute.make_rmem_tensor((1, 1, 1), Float32)
            while task < total_tasks:
                split_idx = task // tile_count
                tile_id = task - split_idx * tile_count
                m_block, nb64 = _swizzle_m_nb(tile_id, m_tiles, n64_tiles, group_m)
                step_k128 = self._consume_64_tile(
                    total, grand, tid, m_block, nb64, split_idx, Int32(1), True,
                    scales_ptr, partial_ptr, rows,
                    cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty, step_k128,
                )
                task += step
