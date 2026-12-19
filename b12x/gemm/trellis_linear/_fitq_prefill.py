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
    shared_ptr_to_u32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from ._fitq_srow import load_srow_pair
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
    _P128X96_BAR_OFF,
    _P128X96_SC_M_START,
    _P128X96_SC_OFF,
    _P128X96_STAGE_BYTES,
    _P128X96_STAGES,
    _P64_A_STAGE_BYTES,
    _P64_BAR_OFF,
    _P64_CONSUMER_REGS,
    _P64_CONSUMER_THREADS,
    _P64_PRODUCER_REGS,
    _P64_PRODUCER_THREADS,
    _P64_STAGES,
    _p64_task_tile,
)
from ._native import (
    _WS_A_STAGE_BYTES,
    _cp_async4_x4_commit,
    _ld_ring_v2_u32_offset,
    _mbar_wait_ticks,
    _swizzle_m_nb,
    ld_shared_v2_f32_offset,
    ldmatrix_m8n8x4_b16_offset,
    st_shared_v2_f32_offset,
)

_P128X64_STAGES = 4
_P128X64_A_STAGE_BYTES = 128 * 64 * 2  # 16384 B
_P128X64_B_STAGE_BYTES = 16 * 512  # 8192 B (4 k16_in_64 x 4 N16 x 512 B)
_P128X64_STAGE_BYTES = _P128X64_A_STAGE_BYTES + _P128X64_B_STAGE_BYTES  # 24576 B
_P128X64_BAR_OFF = _P128X64_STAGES * _P128X64_STAGE_BYTES  # 98304 B
_P128X64_SMEM_BYTES = _P128X64_BAR_OFF + 128  # 98432 B <= 101376 B
_P128X64_PRODUCER_REGS = 104
_P128X64_CONSUMER_REGS = 192
# [4 x (A + B)][full + empty mbarriers][pad]; the epilogue writes global memory only (#589).
check_mbarriers_clear_of_data(
    "FITQ prefill P128x64",
    [("full+empty", _P128X64_BAR_OFF, _P128X64_BAR_OFF + 16 * _P128X64_STAGES)],
    [("stage ring", 0, _P128X64_STAGES * _P128X64_STAGE_BYTES)], total=_P128X64_SMEM_BYTES,
)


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
        self.fitq_srow_bytes = native.fitq_srow_bytes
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
            if kb + Int32(1) < num_kb:
                p0 = p0 + kb_w_stride
                if cutlass.const_expr(self.bits == 6):
                    p0_f = p0_f + kb_w_stride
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
            for k16_in_64 in cutlass.range_constexpr(4):
                v0, v1 = _fitq_load_words(p0, p0_f, (4 + k16_in_64) * k16_stride, self.bits)
                w_s1[k16_in_64, 0], w_s1[k16_in_64, 1] = v0, v1
            stage_cnt = stage_cnt + Int32(1)
        return stage_cnt

    @cute.jit
    def _consume_tile(
        self, tid: Int32, base: Int32, scales_ptr: Int64, payload_t: cute.Tensor,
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
        srow_ptr = payload_t.iterator.toint() + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        sc = cute.make_rmem_tensor((4, 2), Float32)
        for n8 in cutlass.range_constexpr(4):
            rs0, rs1 = load_srow_pair(srow_ptr, (col_base + Int32(n8 * 8)), self.fitq_srow_bytes)
            sc[n8, 0], sc[n8, 1] = (
                (rs0, rs1) if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else (rs0 * unit, rs1 * unit)
            )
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
                    tid, base, scales_ptr, payload, output_ptr, rows, m0, nb64, stage_cnt,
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
        self.fitq_srow_bytes = native.fitq_srow_bytes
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
        rs0, rs1 = load_srow_pair(srow_ptr, col, self.fitq_srow_bytes)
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


class FitqPrefill128x96Full:
    """General FITQ BM=128, BN=96, BK=32 BF16 prefill kernel for any N % 128 == 0.

    Supports both full-grid single-wave launches (e.g. N=4096 m=512 -> 172 CTAs on
    188 SMs, N=1024 m=2048 -> 176 CTAs on 188 SMs, N=1024 m=512 -> 44 CTAs on 48 SMs)
    and full-row post-128x128 tails (e.g. SM121 N=4096 m=512/2048 -> 43 CTAs on 48 SMs).
    Isolated in ``_fitq_prefill.py`` so ``WidePrefillK8K6`` / MCG / MUL1 cubins remain
    100% byte-identical.
    """

    def __init__(self, native):
        self.k = native.k
        self.n = native.n
        self.bits = native.bits
        self.fitq = native.fitq
        self.splits = native.splits
        self.input_units = native.input_units
        self.fitq_srow_bytes = native.fitq_srow_bytes
        self.row_scale_offset = self.k * self.n * self.bits // 8
        self.output_unit_bits = FITQ_OUTPUT_UNIT_BITS[self.fitq]
        self.n96 = (self.n + 95) // 96

    def _storage(self):
        sc_bytes = (4 - _P128X96_SC_M_START) * 12288 if self.splits > 1 else 0
        total_bytes = _P128X96_SC_OFF + sc_bytes if self.splits > 1 else _P128X96_BAR_OFF + 128

        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, total_bytes], 1024],
        }
        return cute.struct(Storage)

    @cute.jit
    def _produce_tile(
        self, m0: Int32, col0: Int32, x_addr: Int64, payload_ptr: Int64,
        rows: Int32, dk_w: Int32, c_base: Int32, lane: Int32, r_p: Int32, c_p: Int32,
        smem_a_base: Int32, prod_b_base: Int32, bar_full: Int32, bar_empty: Int32,
        step_k128: Int32, started: Int32,
    ):
        m_row0 = m0 + r_p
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
        unit_stride = 64 if self.input_units else (self.k // 16 * 8)
        lane_byte, fine_delta = _fitq_lane_byte(lane, self.bits)
        prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        max_col16 = Int32(self.n // 16 - 1)
        col16_0 = min((col0 >> Int32(4)) + c_base, max_col16)
        col16_1 = min((col0 >> Int32(4)) + c_base + Int32(1), max_col16)
        col16_2 = min((col0 >> Int32(4)) + c_base + Int32(2), max_col16)
        dk_off = dk_w * Int32(8)
        p0 = payload_ptr + ((col16_0 >> Int32(3)).to(Int64) * Int64(unit_stride) + ((col16_0 & Int32(7)) + dk_off).to(Int64)) * Int64(tile_bytes) + lane_byte.to(Int64)
        p1 = payload_ptr + ((col16_1 >> Int32(3)).to(Int64) * Int64(unit_stride) + ((col16_1 & Int32(7)) + dk_off).to(Int64)) * Int64(tile_bytes) + lane_byte.to(Int64)
        p2 = payload_ptr + ((col16_2 >> Int32(3)).to(Int64) * Int64(unit_stride) + ((col16_2 & Int32(7)) + dk_off).to(Int64)) * Int64(tile_bytes) + lane_byte.to(Int64)
        p0_f = p0 + fine_delta
        p1_f = p1 + fine_delta
        p2_f = p2 + fine_delta
        raw_u0 = cute.make_rmem_tensor(3, Uint32)
        raw_u1 = cute.make_rmem_tensor(3, Uint32)
        cur_u0 = cute.make_rmem_tensor(3, Uint32)
        cur_u1 = cute.make_rmem_tensor(3, Uint32)
        raw_u0[0], raw_u1[0] = _fitq_load_words(p0, p0_f, 0, self.bits)
        raw_u0[1], raw_u1[1] = _fitq_load_words(p1, p1_f, 0, self.bits)
        raw_u0[2], raw_u1[2] = _fitq_load_words(p2, p2_f, 0, self.bits)
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            prod_parity = (step_k128 & Int32(1)) ^ Int32(1)
            for sub in cutlass.range_constexpr(4):
                s_off = sub * _P128X96_STAGE_BYTES
                for t in cutlass.range_constexpr(3):
                    cur_u0[t], cur_u1[t] = raw_u0[t], raw_u1[t]
                if cutlass.const_expr(sub < 3):
                    next_off = (2 * (sub + 1) * 8) * tile_bytes
                    raw_u0[0], raw_u1[0] = _fitq_load_words(p0, p0_f, next_off, self.bits)
                    raw_u0[1], raw_u1[1] = _fitq_load_words(p1, p1_f, next_off, self.bits)
                    raw_u0[2], raw_u1[2] = _fitq_load_words(p2, p2_f, next_off, self.bits)
                else:
                    if kb + Int32(1) < num_kb:
                        p0 = p0 + kb_byte_stride
                        p1 = p1 + kb_byte_stride
                        p2 = p2 + kb_byte_stride
                        if cutlass.const_expr(self.bits == 6):
                            p0_f = p0_f + kb_byte_stride
                            p1_f = p1_f + kb_byte_stride
                            p2_f = p2_f + kb_byte_stride
                        raw_u0[0], raw_u1[0] = _fitq_load_words(p0, p0_f, 0, self.bits)
                        raw_u0[1], raw_u1[1] = _fitq_load_words(p1, p1_f, 0, self.bits)
                        raw_u0[2], raw_u1[2] = _fitq_load_words(p2, p2_f, 0, self.bits)
                _mbar_wait_ticks(bar_empty + Int32(sub * 8), prod_parity)
                _cp_async4_x4_commit(smem_a_base, s_off, x0, x1, x2, x3, sub * 64, sz0, sz1, sz2, sz3)
                for t in cutlass.range_constexpr(3):
                    b0, b1, b2, b3 = _fitq_dequant_bf16(
                        cur_u0[t], cur_u1[t], prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, self.fitq,
                    )
                    _st_shared_v4_u32_offset(prod_b_base, s_off + t * 512, b0, b1, b2, b3)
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
    def _mma_dk(
        self, acc: cute.Tensor, a_frag: cute.Tensor,
        b0_0: Uint32, b1_0: Uint32, b0_1: Uint32, b1_1: Uint32, b0_2: Uint32, b1_2: Uint32,
        load_next_a: cutlass.Constexpr, a_next_base: Int32, a_next_off: cutlass.Constexpr,
    ):
        for m_local in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3],
                a0, a1, a2, a3, b0_0, b1_0,
            )
            acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3],
                a0, a1, a2, a3, b0_1, b1_1,
            )
            acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3],
                a0, a1, a2, a3, b0_2, b1_2,
            )
            acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3] = d0, d1, d2, d3
            if cutlass.const_expr(load_next_a):
                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_next_base, a_next_off + m_local * 1024)
                a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = na0, na1, na2, na3

    @cute.jit
    def _mma_last_scaled(
        self, total: cute.Tensor, acc: cute.Tensor, a_frag: cute.Tensor,
        b0_0: Uint32, b1_0: Uint32, b0_1: Uint32, b1_1: Uint32, b0_2: Uint32, b1_2: Uint32,
        scale: Float32,
    ):
        for m_local in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3],
                a0, a1, a2, a3, b0_0, b1_0,
            )
            acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3],
                a0, a1, a2, a3, b0_1, b1_1,
            )
            acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3] = d0, d1, d2, d3
            for n in cutlass.range_constexpr(2):
                for v in cutlass.range_constexpr(4):
                    total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3],
                a0, a1, a2, a3, b0_2, b1_2,
            )
            acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3] = d0, d1, d2, d3

    @cute.jit
    def _consume_tile(
        self, total: cute.Tensor, out_lo: cute.Tensor, task: Int32,
        m_start: Int32, m_rows_128: Int32, group_m: Int32,
        scales: cute.Tensor, payload_t: cute.Tensor, output: cute.Tensor,
        rows: Int32, ring: Int32, cons_a_base0: Int32, cons_a_base1: Int32,
        cons_b0: Int32, cons_b1: Int32, cons_b2: Int32, step_k128: Int32,
    ) -> Int32:
        a_frag = cute.make_rmem_tensor((4, 4), Uint32)
        acc = cute.make_rmem_tensor((4, 3, 4), Float32)
        num_kb = Int32(self.k // 128)
        bar_full = ring + Int32(_P128X96_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128X96_STAGES)
        _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
        for m_local in cutlass.range_constexpr(4):
            a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
            )
        b0_0, b1_0 = _ld_ring_v2_u32_offset(cons_b0, 0)
        b0_1, b1_1 = _ld_ring_v2_u32_offset(cons_b1, 0)
        b0_2, b1_2 = _ld_ring_v2_u32_offset(cons_b2, 0)
        for split in cutlass.range(self.splits, unroll=1):
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < num_kb:
                    scale = _side_value(scales.iterator.toint(), kb)
                    acc.fill(Float32(0.0))
                    cons_parity = step_k128 & Int32(1)
                    for sub in cutlass.range_constexpr(4):
                        s_off = sub * _P128X96_STAGE_BYTES
                        nb0_0, nb1_0 = _ld_ring_v2_u32_offset(cons_b0, s_off + 3072)
                        nb0_1, nb1_1 = _ld_ring_v2_u32_offset(cons_b1, s_off + 3072)
                        nb0_2, nb1_2 = _ld_ring_v2_u32_offset(cons_b2, s_off + 3072)
                        self._mma_dk(
                            acc, a_frag, b0_0, b1_0, b0_1, b1_1, b0_2, b1_2,
                            True, cons_a_base1, s_off,
                        )
                        if cutlass.const_expr(sub < 3):
                            ns_off = (sub + 1) * _P128X96_STAGE_BYTES
                            _mbar_wait_ticks(bar_full + Int32((sub + 1) * 8), cons_parity)
                            b0_0, b1_0 = _ld_ring_v2_u32_offset(cons_b0, ns_off)
                            b0_1, b1_1 = _ld_ring_v2_u32_offset(cons_b1, ns_off)
                            b0_2, b1_2 = _ld_ring_v2_u32_offset(cons_b2, ns_off)
                            self._mma_dk(
                                acc, a_frag, nb0_0, nb1_0, nb0_1, nb1_1, nb0_2, nb1_2,
                                True, cons_a_base0, ns_off,
                            )
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                        else:
                            self._mma_last_scaled(
                                total, acc, a_frag, nb0_0, nb1_0, nb0_1, nb1_1, nb0_2, nb1_2, scale,
                            )
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                            step_k128 += Int32(1)
                            if kb + Int32(1) < num_kb:
                                _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
                                for m_local in cutlass.range_constexpr(4):
                                    a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                                        ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
                                    )
                                b0_0, b1_0 = _ld_ring_v2_u32_offset(cons_b0, 0)
                                b0_1, b1_1 = _ld_ring_v2_u32_offset(cons_b1, 0)
                                b0_2, b1_2 = _ld_ring_v2_u32_offset(cons_b2, 0)
                            for m_local in cutlass.range_constexpr(4):
                                for v in cutlass.range_constexpr(4):
                                    total[m_local, 2, v] = total[m_local, 2, v] + acc[m_local, 2, v] * scale
            if cutlass.const_expr(self.splits > 1):
                cons_sc_base = ring + Int32(_P128X96_SC_OFF) + Int32(cute.arch.thread_idx()[0]) * Int32(8)
                if split == Int32(0):
                    for m_local in cutlass.range_constexpr(_P128X96_SC_M_START):
                        for n in cutlass.range_constexpr(3):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(Float32(0.0), total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128X96_SC_M_START):
                        m_idx = _P128X96_SC_M_START + sc_idx
                        for n in cutlass.range_constexpr(3):
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 6 + n * 2) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 0]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 6 + n * 2 + 1) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 2]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 3]),
                            )
                elif split < Int32(self.splits - 1):
                    for m_local in cutlass.range_constexpr(_P128X96_SC_M_START):
                        for n in cutlass.range_constexpr(3):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(out_lo[m_local, n, v], total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128X96_SC_M_START):
                        m_idx = _P128X96_SC_M_START + sc_idx
                        sc_frag = cute.make_rmem_tensor((3, 4), Float32)
                        for n in cutlass.range_constexpr(3):
                            sc_frag[n, 0], sc_frag[n, 1] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 6 + n * 2) * 2048)
                            sc_frag[n, 2], sc_frag[n, 3] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 6 + n * 2 + 1) * 2048)
                        for n in cutlass.range_constexpr(3):
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 6 + n * 2) * 2048,
                                add_rn_f32(sc_frag[n, 0], total[m_idx, n, 0]),
                                add_rn_f32(sc_frag[n, 1], total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 6 + n * 2 + 1) * 2048,
                                add_rn_f32(sc_frag[n, 2], total[m_idx, n, 2]),
                                add_rn_f32(sc_frag[n, 3], total[m_idx, n, 3]),
                            )
                else:
                    for m_local in cutlass.range_constexpr(_P128X96_SC_M_START):
                        for n in cutlass.range_constexpr(3):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(out_lo[m_local, n, v], total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128X96_SC_M_START):
                        m_idx = _P128X96_SC_M_START + sc_idx
                        sc_frag = cute.make_rmem_tensor((3, 4), Float32)
                        for n in cutlass.range_constexpr(3):
                            sc_frag[n, 0], sc_frag[n, 1] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 6 + n * 2) * 2048)
                            sc_frag[n, 2], sc_frag[n, 3] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 6 + n * 2 + 1) * 2048)
                        for n in cutlass.range_constexpr(3):
                            total[m_idx, n, 0] = add_rn_f32(sc_frag[n, 0], total[m_idx, n, 0])
                            total[m_idx, n, 1] = add_rn_f32(sc_frag[n, 1], total[m_idx, n, 1])
                            total[m_idx, n, 2] = add_rn_f32(sc_frag[n, 2], total[m_idx, n, 2])
                            total[m_idx, n, 3] = add_rn_f32(sc_frag[n, 3], total[m_idx, n, 3])
        m_b, nb96 = _swizzle_m_nb(task, m_rows_128, Int32(self.n96), group_m)
        m0 = (m_start + m_b) * Int32(128)
        col0 = nb96 * Int32(96)
        output_ptr = output.iterator.toint()
        tid_out = Int32(cute.arch.thread_idx()[0])
        lane_out = tid_out & Int32(31)
        cw_out = tid_out >> Int32(5)
        row_base = m0 + (cw_out >> Int32(2)) * Int32(64) + (lane_out >> Int32(2))
        col_base = col0 + (cw_out & Int32(3)) * Int32(24) + (lane_out & Int32(3)) * Int32(2)
        out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
        srow_ptr = payload_t.iterator.toint() + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        sc = cute.make_rmem_tensor((3, 2), Float32)
        for n in cutlass.range_constexpr(3):
            c_n = col_base + Int32(n * 8)
            if cutlass.const_expr(self.n % 96 != 0):
                if c_n < Int32(self.n):
                    rs0, rs1 = load_srow_pair(srow_ptr, c_n, self.fitq_srow_bytes)
                    sc[n, 0], sc[n, 1] = (
                        (rs0, rs1) if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else (rs0 * unit, rs1 * unit)
                    )
                else:
                    sc[n, 0], sc[n, 1] = Float32(1.0), Float32(1.0)
            else:
                rs0, rs1 = load_srow_pair(srow_ptr, c_n, self.fitq_srow_bytes)
                sc[n, 0], sc[n, 1] = (
                    (rs0, rs1) if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else (rs0 * unit, rs1 * unit)
                )
        for m_local in cutlass.range_constexpr(4):
            row0 = row_base + Int32(m_local * 16)
            row1 = row0 + Int32(8)
            if row0 < rows:
                r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                for n in cutlass.range_constexpr(3):
                    if cutlass.const_expr(self.splits <= 1):
                        v0, v1 = add_rn_f32(Float32(0.0), total[m_local, n, 0]), add_rn_f32(Float32(0.0), total[m_local, n, 1])
                    elif cutlass.const_expr(m_local < _P128X96_SC_M_START):
                        v0, v1 = out_lo[m_local, n, 0], out_lo[m_local, n, 1]
                    else:
                        v0, v1 = total[m_local, n, 0], total[m_local, n, 1]
                    v0, v1 = v0 * sc[n, 0], v1 * sc[n, 1]
                    if cutlass.const_expr(self.n % 96 != 0):
                        if col_base + Int32(n * 8) < Int32(self.n):
                            _st_global_cs_v2_f32_offset(r0_addr, n * 32, v0, v1)
                    else:
                        _st_global_cs_v2_f32_offset(r0_addr, n * 32, v0, v1)
            if row1 < rows:
                r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                for n in cutlass.range_constexpr(3):
                    if cutlass.const_expr(self.splits <= 1):
                        v2, v3 = add_rn_f32(Float32(0.0), total[m_local, n, 2]), add_rn_f32(Float32(0.0), total[m_local, n, 3])
                    elif cutlass.const_expr(m_local < _P128X96_SC_M_START):
                        v2, v3 = out_lo[m_local, n, 2], out_lo[m_local, n, 3]
                    else:
                        v2, v3 = total[m_local, n, 2], total[m_local, n, 3]
                    v2, v3 = v2 * sc[n, 0], v3 * sc[n, 1]
                    if cutlass.const_expr(self.n % 96 != 0):
                        if col_base + Int32(n * 8) < Int32(self.n):
                            _st_global_cs_v2_f32_offset(r1_addr, n * 32, v2, v3)
                    else:
                        _st_global_cs_v2_f32_offset(r1_addr, n * 32, v2, v3)
        return step_k128

    @cute.kernel
    def prefill_128x96_full(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        output: cute.Tensor, rows: Int32, rotation_id: Int32,
        m_start: Int32, m_rows_128: Int32, group_m: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_P128X96_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128X96_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P128X96_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        total_tasks = m_rows_128 * Int32(self.n96)
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(88)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            dk_w = pw >> Int32(1)
            c_base = (pw & Int32(1)) * Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_WS_A_STAGE_BYTES) + dk_w * Int32(3072) + c_base * Int32(512) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            step = Int32(cute.arch.grid_dim()[0])
            p_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            started = Int32(0)
            while p_task < total_tasks:
                m_b, nb96 = _swizzle_m_nb(p_task, m_rows_128, Int32(self.n96), group_m)
                m0 = (m_start + m_b) * Int32(128)
                col0 = nb96 * Int32(96)
                step_k128, started = self._produce_tile(
                    m0, col0, x_addr, payload_ptr, rows, dk_w, c_base, lane, r_p, c_p,
                    smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                p_task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(208)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            n8_0 = n_warp * Int32(3)
            n8_1 = n8_0 + Int32(1)
            n8_2 = n8_0 + Int32(2)
            cons_b0 = ring + Int32(_WS_A_STAGE_BYTES) + (n8_0 >> Int32(1)) * Int32(512) + lane * Int32(16) + (n8_0 & Int32(1)) * Int32(8)
            cons_b1 = ring + Int32(_WS_A_STAGE_BYTES) + (n8_1 >> Int32(1)) * Int32(512) + lane * Int32(16) + (n8_1 & Int32(1)) * Int32(8)
            cons_b2 = ring + Int32(_WS_A_STAGE_BYTES) + (n8_2 >> Int32(1)) * Int32(512) + lane * Int32(16) + (n8_2 & Int32(1)) * Int32(8)
            total = cute.make_rmem_tensor((4, 3, 4), Float32)
            out_lo = cute.make_rmem_tensor((_P128X96_SC_M_START if self.splits > 1 else 1, 3, 4), Float32)
            step = Int32(cute.arch.grid_dim()[0])
            c_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            while c_task < total_tasks:
                step_k128 = self._consume_tile(
                    total, out_lo, c_task, m_start, m_rows_128, group_m,
                    scales, payload, output, rows, ring, cons_a_base0, cons_a_base1,
                    cons_b0, cons_b1, cons_b2, step_k128,
                )
                c_task += step

