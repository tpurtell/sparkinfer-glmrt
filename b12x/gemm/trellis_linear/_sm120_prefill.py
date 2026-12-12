"""SM120-specialized bit-exact 64x64 split-K tail + tile reduce for BF16 wide prefill.

Strictly gated on SM120 (``cc == (12, 0)``) so ``_prefill_wide.py`` and ``_fitq_prefill.py``
remain untouched and SM121 cubins stay 100% SHA256 byte-identical.

Brings bit-exact 64x64 split-K tail + tile reduce to MCG and MUL1 on SM120, eliminating
11-33% wave-tail cliffs on 188 SMs (e.g. ``wide_6k12k m=256/1024`` and ``wide_6k m=1024``).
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

from ._fitq import FITQ_OUTPUT_UNIT_BITS, FITQ_PLAIN8
from ._native import (
    _cp_async_wait_n,
    _fence_mbar_init,
    _mbar_arrive,
    _mbar_init,
    _st_global_cs_v2_f32_offset,
    add_rn_f32,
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


class Sm120PrefillSplitKTail:
    """Bit-exact 64x64 split-K tail + tile reduce for SM120 MCG/MUL1 and FITQ prefill waves."""

    def __init__(self, native, wide):
        self.k = native.k
        self.n = native.n
        self.bits = native.bits
        self.fitq = native.fitq
        self.splits = native.splits
        self.row_scale_offset = self.k * self.n * self.bits // 8
        self.output_unit_bits = FITQ_OUTPUT_UNIT_BITS[self.fitq] if self.fitq is not None else 0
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
        """Reduce only tail 64x64 tiles in ascending split order (with optional FITQ srow)."""
        tid = Int32(cute.arch.thread_idx()[0])
        tile_id = Int32(cute.arch.block_idx()[0])
        m_tiles = (rows + Int32(63)) // Int32(64)
        n64_tiles = Int32(self.n // 64)
        m_block, nb64 = _p64_task_tile(
            tile_id, m_tiles, n64_tiles, Int32(1), prefix_128, m_main, swizzle_128,
        )
        col_pair = tid & Int32(31)
        row_grp = tid >> Int32(5)
        col = nb64 * Int32(64) + col_pair * Int32(2)
        if cutlass.const_expr(self.fitq is not None):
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
                if cutlass.const_expr(self.fitq is not None):
                    acc0, acc1 = acc0 * sc0, acc1 * sc1
                _st_global_cs_v2_f32_offset(
                    output_ptr + row.to(Int64) * split_stride_p + col_off, 0,
                    acc0, acc1,
                )
