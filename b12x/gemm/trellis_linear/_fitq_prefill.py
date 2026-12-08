"""FITQ-specialized BF16 prefill kernels (128x64 narrow-N & tail wave balancing).

Isolated in its own module so ``WidePrefillK8K6`` (used by MCG/MUL1) keeps
100% byte-identical compiled objects and cubins on SM120 and SM121.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    f16x2_to_f32x2,
    ld_global_nc_u32,
    shared_ptr_to_u32,
    u32_as_f32,
)
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from ._fitq import (
    FITQ_OUTPUT_UNIT_BITS,
    FITQ_PLAIN8,
    fitq_cf_to_bf16x2x4_hoisted_i2f,
    fitq_lane_decode_consts,
    fitq_plain8_to_bf16x2x4,
)
from ._native import (
    _WS_CONSUMER_THREADS,
    _WS_PRODUCER_THREADS,
    _cp_async4_zfill_offset,
    _cp_async_commit,
    _cp_async_wait_n,
    _fence_mbar_init,
    _ld_global_nc_u32_offset,
    _ld_global_nc_v2_u32_offset,
    _ld_ring_v4_u32_offset,
    _ldmatrix_m8n8x4_b16_offset,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait,
    _st_global_cs_v2_f32_offset,
    _st_shared_v4_u32_offset,
    _swizzle_tile,
    add_rn_f32,
    bf16_mma_m16n8k16_f32,
    ld_global_v2_f32,
)
from ._prefill_wide import (
    _P64_A_STAGE_BYTES,
    _P64_BAR_OFF,
    _P64_CONSUMER_REGS,
    _P64_CONSUMER_THREADS,
    _P64_PRODUCER_REGS,
    _P64_PRODUCER_THREADS,
    _P64_STAGES,
    _p64_task_tile,
)

_P128X64_STAGES = 4
_P128X64_A_STAGE_BYTES = 128 * 64 * 2  # 16384 B
_P128X64_B_STAGE_BYTES = 16 * 512  # 8192 B (4 k16_in_64 x 4 N16 x 512 B)
_P128X64_STAGE_BYTES = _P128X64_A_STAGE_BYTES + _P128X64_B_STAGE_BYTES  # 24576 B
_P128X64_BAR_OFF = _P128X64_STAGES * _P128X64_STAGE_BYTES  # 98304 B
_P128X64_SMEM_BYTES = _P128X64_BAR_OFF + 128  # 98432 B <= 101376 B
_P128X64_PRODUCER_REGS = 104
_P128X64_CONSUMER_REGS = 192


@cute.jit
def _fitq_lane_byte(lane: Int32, bits: cutlass.Constexpr):
    if cutlass.const_expr(bits == 4):
        return (lane & Int32(30)) * Int32(4), Int64(0)
    if cutlass.const_expr(bits == 6):
        return (lane >> Int32(1)) * Int32(12), (Int32(1) + (lane & Int32(1))).to(Int64) * Int64(4)
    return lane * Int32(8), Int64(0)


@cute.jit
def _fitq_load_words(ptr: Int64, ptr_f: Int64, offset: cutlass.Constexpr, bits: cutlass.Constexpr):
    if cutlass.const_expr(bits == 4 or bits == 8):
        return _ld_global_nc_v2_u32_offset(ptr, offset)
    return _ld_global_nc_u32_offset(ptr, offset), _ld_global_nc_u32_offset(ptr_f, offset)


@cute.jit
def _fitq_dequant_bf16(
    u0: Uint32, u1: Uint32, prev_lane: Int32,
    k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
    sh0: Int32, sh1: Int32, fsh: Int32,
    fitq: cutlass.Constexpr,
):
    if cutlass.const_expr(fitq == FITQ_PLAIN8):
        return fitq_plain8_to_bf16x2x4(u0, u1)
    return fitq_cf_to_bf16x2x4_hoisted_i2f(u0, u1, prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, fitq)


@cute.jit
def _p128x64_task_tile(
    task: Int32, m_tiles: Int32, n_tiles: Int32,
    prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
    band_major: cutlass.Constexpr,
):
    """Map linear task -> (m0, nb64) for full 128x64 grid or post-128x128 prefix tail."""
    m0 = Int32(0)
    nb64 = Int32(0)
    if prefix_128 <= Int32(0):
        if cutlass.const_expr(band_major):
            m0 = (task % m_tiles) * Int32(128)
            nb64 = task // m_tiles
        else:
            m0 = (task // n_tiles) * Int32(128)
            nb64 = task % n_tiles
    else:
        n128 = n_tiles >> Int32(1)
        rem_h = (m_main * n128 - prefix_128) * Int32(2)
        if task < rem_h:
            orig_t = prefix_128 + (task >> Int32(1))
            m_block, n128_b = _swizzle_tile(orig_t, m_main, n128, swizzle_128)
            m0 = m_block * Int32(128)
            nb64 = n128_b * Int32(2) + (task & Int32(1))
        else:
            m0 = m_main * Int32(128)
            nb64 = task - rem_h
    return m0, nb64


class FitqPrefill128x64:
    """Warp-specialized FITQ BM=128, BN=64, BK=64 BF16 prefill kernel with fused row scales."""

    def __init__(self, native):
        self.k = native.k
        self.n = native.n
        self.bits = native.bits
        self.fitq = native.fitq
        self.row_scale_offset = self.k * self.n * self.bits // 8
        self.output_unit_bits = FITQ_OUTPUT_UNIT_BITS[self.fitq]
        self.input_units = native.input_units
        self.splits = native.splits

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _P128X64_SMEM_BYTES], 1024],
        }
        return cute.struct(Storage)

    @cute.jit
    def _produce_tile(
        self, p_tid: Int32, base: Int32, x_ptr: Int64, payload_ptr: Int64,
        rows: Int32, m0: Int32, nb64: Int32, stage_cnt: Int32,
    ) -> Int32:
        w_tile_bytes = 512
        a_stage_bytes = _P128X64_A_STAGE_BYTES
        stage_bytes = _P128X64_STAGE_BYTES
        bar_full = base + Int32(_P128X64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128X64_STAGES)
        lane = p_tid & Int32(31)
        pw = p_tid >> Int32(5)
        r0 = p_tid >> Int32(3)
        c = p_tid & Int32(7)
        sa_lane_off = r0 * Int32(128) + ((c ^ (r0 & Int32(7))) << Int32(4))
        sw_pw_off = Int32(a_stage_bytes) + pw * Int32(w_tile_bytes) + lane * Int32(16)
        nb128 = nb64 >> Int32(1)
        n16_in_128 = (nb64 & Int32(1)) * Int32(4) + pw
        tile_bytes = 32 * self.bits
        k16_stride = 8 * tile_bytes
        tile_init = nb128 * Int32(64 if self.input_units else (self.k // 16 * 8)) + n16_in_128
        kb_w_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
        # A uniform lookahead avoids predicating both load groups in a narrow
        # projection. On the last iteration the pointers stay on the last K128.
        narrow_plain = cutlass.const_expr(self.bits == 8 and self.n <= 1536)
        lane_byte, fine_delta = _fitq_lane_byte(lane, self.bits)
        prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        p0 = payload_ptr + tile_init.to(Int64) * Int64(tile_bytes) + lane_byte.to(Int64)
        p0_f = p0 + fine_delta
        rem_rows = rows - (m0 + r0)
        x_cur = x_ptr + (m0 + r0).to(Int64) * Int64(self.k * 2) + (c * Int32(8)).to(Int64) * Int64(2)
        w_s0 = cute.make_rmem_tensor((4, 2), Uint32)
        w_s1 = cute.make_rmem_tensor((4, 2), Uint32)
        for k16_in_64 in cutlass.range_constexpr(4):
            u0, u1 = _fitq_load_words(p0, p0_f, k16_in_64 * k16_stride, self.bits)
            v0, v1 = _fitq_load_words(p0, p0_f, (4 + k16_in_64) * k16_stride, self.bits)
            w_s0[k16_in_64, 0], w_s0[k16_in_64, 1] = u0, u1
            w_s1[k16_in_64, 0], w_s1[k16_in_64, 1] = v0, v1
        sa_base0 = base + sa_lane_off
        sw_base0 = base + sw_pw_off
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            pair_idx = stage_cnt & Int32(1)
            phase = ((stage_cnt >> Int32(1)) & Int32(1)) ^ Int32(1)
            pair_bytes = pair_idx * Int32(2 * stage_bytes)
            pair_bar = pair_idx * Int32(16)
            sa_pair = sa_base0 + pair_bytes
            sw_pair = sw_base0 + pair_bytes
            bf_pair = bar_full + pair_bar
            be_pair = bar_empty + pair_bar
            prev_pair_bf = bar_full + (pair_idx ^ Int32(1)) * Int32(16) + Int32(8)
            _mbar_wait(be_pair, phase)
            for i in cutlass.range_constexpr(8):
                _cp_async4_zfill_offset(
                    sa_pair, i * 2048,
                    x_cur, i * 32 * self.k, rem_rows, i * 16,
                )
            _cp_async_commit()
            for k16_in_64 in cutlass.range_constexpr(4):
                b0, b1, b2, b3 = _fitq_dequant_bf16(
                    w_s0[k16_in_64, 0], w_s0[k16_in_64, 1],
                    prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, self.fitq,
                )
                _st_shared_v4_u32_offset(sw_pair, k16_in_64 * 4 * w_tile_bytes, b0, b1, b2, b3)
            if stage_cnt > Int32(0):
                _cp_async_wait_n(1)
                _mbar_arrive(prev_pair_bf)
            has_next = kb + Int32(1) < num_kb
            if has_next:
                p0 = p0 + kb_w_stride
                if cutlass.const_expr(self.bits == 6):
                    p0_f = p0_f + kb_w_stride
            if narrow_plain or has_next:
                for k16_in_64 in cutlass.range_constexpr(4):
                    u0, u1 = _fitq_load_words(p0, p0_f, k16_in_64 * k16_stride, self.bits)
                    w_s0[k16_in_64, 0], w_s0[k16_in_64, 1] = u0, u1

            _mbar_wait(be_pair + Int32(8), phase)
            for i in cutlass.range_constexpr(8):
                _cp_async4_zfill_offset(
                    sa_pair, stage_bytes + i * 2048,
                    x_cur, 128 + i * 32 * self.k, rem_rows, i * 16,
                )
            _cp_async_commit()
            x_cur = x_cur + Int64(256)
            for k16_in_64 in cutlass.range_constexpr(4):
                b0, b1, b2, b3 = _fitq_dequant_bf16(
                    w_s1[k16_in_64, 0], w_s1[k16_in_64, 1],
                    prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, self.fitq,
                )
                _st_shared_v4_u32_offset(
                    sw_pair, stage_bytes + k16_in_64 * 4 * w_tile_bytes, b0, b1, b2, b3,
                )
            _cp_async_wait_n(1)
            _mbar_arrive(bf_pair)
            if narrow_plain or has_next:
                for k16_in_64 in cutlass.range_constexpr(4):
                    v0, v1 = _fitq_load_words(p0, p0_f, (4 + k16_in_64) * k16_stride, self.bits)
                    w_s1[k16_in_64, 0], w_s1[k16_in_64, 1] = v0, v1
            stage_cnt = stage_cnt + Int32(1)
        return stage_cnt

    @cute.jit
    def _consume_tile(
        self, tid: Int32, base: Int32, scales_ptr: Int64, payload_ptr: Int64,
        output_ptr: Int64, rows: Int32, m0: Int32, nb64: Int32, stage_cnt: Int32,
    ) -> Int32:
        w_tile_bytes = 512
        a_stage_bytes = _P128X64_A_STAGE_BYTES
        stage_bytes = _P128X64_STAGE_BYTES
        bar_full = base + Int32(_P128X64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128X64_STAGES)
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        cw_m = cw >> Int32(1)
        cw_n = cw & Int32(1)
        l7 = lane & Int32(7)
        l15 = lane & Int32(15)
        l_sh4 = lane >> Int32(4)
        a_lane_off = (cw_m * Int32(32) + l15) * Int32(128) + ((l_sh4 ^ l7) << Int32(4))
        sw0 = base + Int32(a_stage_bytes) + cw_n * Int32(2 * w_tile_bytes) + lane * Int32(16)
        grand_total = cute.make_rmem_tensor((8, 4), Float32)
        grand_total.fill(Float32(0.0))
        num_kb = Int32(self.k // 128)
        for split in cutlass.range(self.splits, unroll=1):
            split_total = cute.make_rmem_tensor((8, 4), Float32)
            split_total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < num_kb:
                    scale = _side_value(scales_ptr, kb)
                    acc = cute.make_rmem_tensor((8, 4), Float32)
                    acc.fill(Float32(0.0))
                    pair_idx = stage_cnt & Int32(1)
                    phase = (stage_cnt >> Int32(1)) & Int32(1)
                    pair_bytes = pair_idx * Int32(2 * stage_bytes)
                    pair_bar = pair_idx * Int32(16)
                    pair_base = base + pair_bytes
                    sw_pair = sw0 + pair_bytes
                    bf_pair = bar_full + pair_bar
                    be_pair = bar_empty + pair_bar
                    for s in cutlass.range_constexpr(2):
                        s_off = s * stage_bytes
                        _mbar_wait(bf_pair + Int32(8 * s), phase)
                        for k16_in_64 in cutlass.range_constexpr(4):
                            a_addr = pair_base + (a_lane_off ^ Int32(k16_in_64 * 32))
                            a0_0, a1_0, a2_0, a3_0 = _ldmatrix_m8n8x4_b16_offset(a_addr, s_off)
                            a0_1, a1_1, a2_1, a3_1 = _ldmatrix_m8n8x4_b16_offset(a_addr, s_off + 2048)
                            for n_local in cutlass.range_constexpr(2):
                                w_off = s_off + (k16_in_64 * 4 + n_local) * w_tile_bytes
                                b0, b1, b2, b3 = _ld_ring_v4_u32_offset(sw_pair, w_off)
                                i0 = 2 * n_local
                                i1 = 2 * n_local + 1
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    acc[i0, 0], acc[i0, 1], acc[i0, 2], acc[i0, 3],
                                    a0_0, a1_0, a2_0, a3_0, b0, b1,
                                )
                                acc[i0, 0], acc[i0, 1], acc[i0, 2], acc[i0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    acc[i1, 0], acc[i1, 1], acc[i1, 2], acc[i1, 3],
                                    a0_0, a1_0, a2_0, a3_0, b2, b3,
                                )
                                acc[i1, 0], acc[i1, 1], acc[i1, 2], acc[i1, 3] = d0, d1, d2, d3
                                j0 = 4 + 2 * n_local
                                j1 = 4 + 2 * n_local + 1
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    acc[j0, 0], acc[j0, 1], acc[j0, 2], acc[j0, 3],
                                    a0_1, a1_1, a2_1, a3_1, b0, b1,
                                )
                                acc[j0, 0], acc[j0, 1], acc[j0, 2], acc[j0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    acc[j1, 0], acc[j1, 1], acc[j1, 2], acc[j1, 3],
                                    a0_1, a1_1, a2_1, a3_1, b2, b3,
                                )
                                acc[j1, 0], acc[j1, 1], acc[j1, 2], acc[j1, 3] = d0, d1, d2, d3
                        _mbar_arrive(be_pair + Int32(8 * s))
                    for n8 in cutlass.range_constexpr(8):
                        for v in cutlass.range_constexpr(4):
                            split_total[n8, v] = split_total[n8, v] + acc[n8, v] * scale
                    stage_cnt = stage_cnt + Int32(1)
            for n8 in cutlass.range_constexpr(8):
                for v in cutlass.range_constexpr(4):
                    grand_total[n8, v] = add_rn_f32(grand_total[n8, v], split_total[n8, v])
        col_base = nb64 * Int32(64) + cw_n * Int32(32) + (lane & Int32(3)) * Int32(2)
        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        sc = cute.make_rmem_tensor((4, 2), Float32)
        for n8 in cutlass.range_constexpr(4):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(srow_ptr + (col_base + Int32(n8 * 8)).to(Int64) * Int64(2))
            )
            if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                sc[n8, 0], sc[n8, 1] = rs0, rs1
            else:
                sc[n8, 0], sc[n8, 1] = rs0 * unit, rs1 * unit
        for m_sub in cutlass.range_constexpr(2):
            row0 = m0 + cw_m * Int32(32) + Int32(m_sub * 16) + (lane >> Int32(2))
            row1 = row0 + Int32(8)
            if row0 < rows:
                addr0 = output_ptr + (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                for n8 in cutlass.range_constexpr(4):
                    idx = m_sub * 4 + n8
                    _st_global_cs_v2_f32_offset(
                        addr0, n8 * 32,
                        grand_total[idx, 0] * sc[n8, 0],
                        grand_total[idx, 1] * sc[n8, 1],
                    )
            if row1 < rows:
                addr1 = output_ptr + (row1.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                for n8 in cutlass.range_constexpr(4):
                    idx = m_sub * 4 + n8
                    _st_global_cs_v2_f32_offset(
                        addr1, n8 * 32,
                        grand_total[idx, 2] * sc[n8, 0],
                        grand_total[idx, 3] * sc[n8, 1],
                    )
        return stage_cnt

    @cute.kernel
    def prefill_128x64_swizzled(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        output: cute.Tensor, rows: Int32, rotation_id: Int32,
        prefix_128: Int32, m_main: Int32, swizzle_128: Int32, total_tiles: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        base = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = base + Int32(_P128X64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128X64_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P128X64_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        n_tiles = Int32(self.n // 64)
        m_tiles = (rows + Int32(127)) // Int32(128)
        band_major = self.k * self.n * self.bits > 256 * 1024 * 1024 * 8
        x_ptr = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        scales_ptr = scales.iterator.toint()
        output_ptr = output.iterator.toint()
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_P128X64_PRODUCER_REGS)
            p_tid = tid - Int32(_WS_CONSUMER_THREADS)
            stage_cnt = Int32(0)
            while task < total_tiles:
                m0, nb64 = _p128x64_task_tile(
                    task, m_tiles, n_tiles, prefix_128, m_main, swizzle_128, band_major,
                )
                stage_cnt = self._produce_tile(
                    p_tid, base, x_ptr, payload_ptr, rows, m0, nb64, stage_cnt,
                )
                task += step
            if stage_cnt > Int32(0):
                _cp_async_wait_n(0)
                last_pair = (stage_cnt - Int32(1)) & Int32(1)
                _mbar_arrive(bar_full + last_pair * Int32(16) + Int32(8))
        else:
            cute.arch.warpgroup_reg_alloc(_P128X64_CONSUMER_REGS)
            stage_cnt = Int32(0)
            while task < total_tiles:
                m0, nb64 = _p128x64_task_tile(
                    task, m_tiles, n_tiles, prefix_128, m_main, swizzle_128, band_major,
                )
                stage_cnt = self._consume_tile(
                    tid, base, scales_ptr, payload_ptr, output_ptr, rows, m0, nb64, stage_cnt,
                )
                task += step


class FitqPrefillSplitKTail:
    """Bit-exact 64x64 split-K tail + fused-srow tile reduce for FITQ prefill waves.

    Eliminates narrow-tail wave cliffs (e.g. 192 tiles on 188 SMs -> 188 full 128x128
    tiles + 16 split-K 64x64 tail tiles) while staying 100% bit-identical to decode
    rows <= 64 and leaving ``WidePrefillK8K6`` / MCG / MUL1 cubins untouched.
    """

    def __init__(self, native, wide):
        self.k = native.k
        self.n = native.n
        self.bits = native.bits
        self.fitq = native.fitq
        self.splits = native.splits
        self.row_scale_offset = self.k * self.n * self.bits // 8
        self.output_unit_bits = FITQ_OUTPUT_UNIT_BITS[self.fitq]
        self.wide = wide

    @cute.kernel
    def prefill_64_splitk_tail(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, rows: Int32, rotation_id: Int32,
        prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self.wide._p64_storage())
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
        tile_count = (m_main * n128_tiles - prefix_128) * Int32(4) + (m_tiles - m_main * Int32(2)) * n64_tiles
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
                m_block, nb64 = _p64_task_tile(
                    tile_id, m_tiles, n64_tiles, Int32(1), prefix_128, m_main, swizzle_128,
                )
                step_k128, started = self.wide._produce_64_tile(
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
                m_block, nb64 = _p64_task_tile(
                    tile_id, m_tiles, n64_tiles, Int32(1), prefix_128, m_main, swizzle_128,
                )
                step_k128 = self.wide._consume_64_tile(
                    total, grand, tid, m_block, nb64, split_idx, Int32(1), True,
                    scales_ptr, partial_ptr, rows,
                    cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty, step_k128,
                )
                task += step

    @cute.kernel
    def reduce_64_splitk_tail(
        self, partial: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
    ):
        """Reduce only the tail 64x64 tiles in ascending split order with fused fitq_srow."""
        tid = Int32(cute.arch.thread_idx()[0])
        tile_id = Int32(cute.arch.block_idx()[0])
        m_tiles = (rows + Int32(63)) // Int32(64)
        n64_tiles = Int32(self.n // 64)
        m_block, nb64 = _p64_task_tile(
            tile_id, m_tiles, n64_tiles, Int32(1), prefix_128, m_main, swizzle_128,
        )
        # 256 threads cover 64 rows x 32 float2 pairs: each thread handles 8 rows x 1 float2 pair.
        col_pair = tid & Int32(31)
        row_grp = tid >> Int32(5)
        col = nb64 * Int32(64) + col_pair * Int32(2)
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        rs0, rs1 = f16x2_to_f32x2(ld_global_nc_u32(srow_ptr + col.to(Int64) * Int64(2)))
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        sc0 = rs0 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs0 * unit
        sc1 = rs1 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs1 * unit
        partial_ptr = partial.iterator.toint()
        output_ptr = output.iterator.toint()
        row_stride_p = Int64(self.splits * self.n * 4)
        split_stride_p = Int64(self.n * 4)
        col_off = col.to(Int64) * Int64(4)
        for r_step in cutlass.range_constexpr(8):
            row = m_block * Int32(64) + row_grp + Int32(r_step * 8)
            if row < rows:
                p_row = partial_ptr + row.to(Int64) * row_stride_p + col_off
                a0, a1 = ld_global_v2_f32(p_row)
                acc0 = add_rn_f32(Float32(0.0), a0)
                acc1 = add_rn_f32(Float32(0.0), a1)
                for s in cutlass.range_constexpr(1, self.splits):
                    v0, v1 = ld_global_v2_f32(p_row + Int64(s) * split_stride_p)
                    acc0 = add_rn_f32(acc0, v0)
                    acc1 = add_rn_f32(acc1, v1)
                _st_global_cs_v2_f32_offset(
                    output_ptr + row.to(Int64) * split_stride_p + col_off, 0,
                    acc0 * sc0, acc1 * sc1,
                )

