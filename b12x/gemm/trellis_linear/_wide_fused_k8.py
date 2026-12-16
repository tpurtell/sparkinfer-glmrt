"""Pre-rotated shared-ingress K8 trellis decode + fused split-K/H128 egress.

Lives in a standalone module so existing ``_fused_k8.py`` 128-wide AOT programs
remain 100% SHA-256 byte-identical on SM120 and SM121 (Gate 3).

Consumes an already-rotated BF16 buffer ``rotated[rows, K]`` produced once per
equal-sign sharing group (by ``WideInput``, ``WideDualInput``, or ``WideNormInput``)
and runs the exact bitwise-identical K8 multiply + fused split-K/H128 egress of
:class:`FusedK8TrellisDecode`, with full ``live_rows_ptr`` support for bucketed
decode/verify CUDA graphs.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    f16x2_to_f32x2,
    ld_global_nc_u32,
    ld_shared_u32,
    shared_ptr_to_u32,
    st_global_v2_f32,
    u32_as_f32,
    weight_stream_policy,
)
from b12x._lib.live_rows import load_live_rows
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd._live_rows import with_live_rows
from b12x.integration.cuteafd.pointwise import _mul
from b12x.integration.cuteafd.trellis_linear import ABI_VERSION, CTAS_PER_SM, FUSED_SCALARS

from ._fitq import FITQ_BITS, FITQ_PLAIN8
from ._fused_k8 import FUSED_DECODE_MAX_ROWS, FusedK8TrellisDecode


def fused_prerot_scratch_bytes(rows: int, k: int, n: int) -> int:
    """Partial workspace only: ``partial[rows, splits, N]`` F32 (no redundant rotated tail)."""
    splits = (k + 1023) // 1024
    return rows * splits * n * 4


class FusedK8PrerotDecode(FusedK8TrellisDecode):
    """K8 decode + fused split-K/H128 egress reading a shared pre-rotated BF16 buffer."""

    @cute.kernel
    def multiply_prerot_n16_m16(
        self,
        rotated: cute.Tensor,
        payload: cute.Tensor,
        dst: cute.Tensor,
        rows: Int32,
        b_sub: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Tiled N16-per-CTA K8 decode reading shared L2-hot rotated BF16 directly."""
        from ._native import (
            _decode_k8_words_shfl,
            _ld_l2_v2_off_pf,
            fma_rn_f32,
            ld_global_nc_u32_offset,
            ld_shared_v2_f32_offset,
            st_shared_v2_f32_offset,
        )

        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp

        blocks_per_sub = 8 // b_sub
        phase_a_slots = 8 - blocks_per_sub if b_sub > 1 else 0
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_f32_storage(phase_a_slots * 256))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        rot_ptr = rotated.iterator.toint()
        w_base = payload.iterator.toint() + lane.to(Int64) * Int64(8)
        prev_lane = (lane + Int32(31)) & Int32(31)

        live_rows = load_live_rows(rows, live_rows_ptr)
        n_tiles = self.n // 16
        base_tiles = Int32(n_tiles * self.splits)
        m_groups = (live_rows + Int32(15)) // Int32(16)
        total_tiles = m_groups * base_tiles
        lane_r = lane >> Int32(2)
        k_lane_off = ((lane & Int32(3)) * Int32(2)).to(Int64)

        while task < total_tiles:
            group = task // base_tiles
            tile = task % base_tiles
            policy = weight_stream_policy((group + Int32(1) == m_groups).to(Int32))

            row0 = group * Int32(16) + lane_r
            row1 = row0 + Int32(8)
            r0c = min(row0, live_rows - Int32(1))
            r1c = min(row1, live_rows - Int32(1))
            x0_row = rot_ptr + (r0c.to(Int64) * Int64(self.k) + k_lane_off) * Int64(2)
            x1_row = rot_ptr + (r1c.to(Int64) * Int64(self.k) + k_lane_off) * Int64(2)

            if cutlass.const_expr(self.input_units):
                n16_global = tile % Int32(n_tiles)
                split = tile // Int32(n_tiles)
            else:
                split = tile % Int32(self.splits)
                n16_global = tile // Int32(self.splits)

            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = Int32(sub * blocks_per_sub) + b_local
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    x1_kb = x1_row + kb.to(Int64) * Int64(256)
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
                    w_kb = w_base + tile_kb.to(Int64) * Int64(256)

                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        u0, u1 = _ld_l2_v2_off_pf(w_kb, k16 * 2048, policy)
                        u0_buf[k16], u1_buf[k16] = u0, u1

                    acc = cute.make_rmem_tensor((2, 4), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                        a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                        a1 = ld_global_nc_u32_offset(x1_kb, k16 * 32)
                        a3 = ld_global_nc_u32_offset(x1_kb, k16 * 32 + 16)
                        b0, b1, b2, b3 = _decode_k8_words_shfl(
                            u0_buf[k16], u1_buf[k16], prev_lane, False, self.codec, True
                        )
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                            a0, a1, a2, a3, b0, b1,
                        )
                        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                            a0, a1, a2, a3, b2, b3,
                        )
                        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = d0, d1, d2, d3

                    if sub == Int32(0):
                        for n in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(4):
                                total[n, v] = fma_rn_f32(acc[n, v], Float32(1.0), total[n, v])
                    else:
                        b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                        slot_addr = smem_lane + b_rem_dyn * Int32(1024)
                        for n in cutlass.range_constexpr(2):
                            st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])
                            st_shared_v2_f32_offset(slot_addr, n * 256 + 512, acc[n, 2], acc[n, 3])

            if cutlass.const_expr(b_sub > 1):
                cute.arch.sync_threads()
                if sub == Int32(0):
                    for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                        kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                        if cutlass.const_expr(self.k % 1024 == 0):
                            for n in cutlass.range_constexpr(2):
                                t0, t1 = ld_shared_v2_f32_offset(smem_lane, b_rem * 1024 + n * 256)
                                t2, t3 = ld_shared_v2_f32_offset(smem_lane, b_rem * 1024 + n * 256 + 512)
                                total[n, 0] = fma_rn_f32(t0, Float32(1.0), total[n, 0])
                                total[n, 1] = fma_rn_f32(t1, Float32(1.0), total[n, 1])
                                total[n, 2] = fma_rn_f32(t2, Float32(1.0), total[n, 2])
                                total[n, 3] = fma_rn_f32(t3, Float32(1.0), total[n, 3])
                        else:
                            if kb_rem < Int32(self.k // 128):
                                for n in cutlass.range_constexpr(2):
                                    t0, t1 = ld_shared_v2_f32_offset(smem_lane, b_rem * 1024 + n * 256)
                                    t2, t3 = ld_shared_v2_f32_offset(smem_lane, b_rem * 1024 + n * 256 + 512)
                                    total[n, 0] = fma_rn_f32(t0, Float32(1.0), total[n, 0])
                                    total[n, 1] = fma_rn_f32(t1, Float32(1.0), total[n, 1])
                                    total[n, 2] = fma_rn_f32(t2, Float32(1.0), total[n, 2])
                                    total[n, 3] = fma_rn_f32(t3, Float32(1.0), total[n, 3])

            if sub == Int32(0):
                col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
                p_off = (
                    (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                    + col_base.to(Int64)
                ) * Int64(4)
                p_addr = dst.iterator.toint() + p_off
                if cutlass.const_expr(self.fitq_direct_raw_f32):
                    srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
                    unit = u32_as_f32(Uint32(self.output_unit_bits))
                    s0_0, s1_0 = f16x2_to_f32x2(ld_global_nc_u32(srow_ptr + col_base.to(Int64) * Int64(2)))
                    s0_1, s1_1 = f16x2_to_f32x2(ld_global_nc_u32(srow_ptr + (col_base + Int32(8)).to(Int64) * Int64(2)))
                    s0_0, s1_0 = s0_0 * unit, s1_0 * unit
                    s0_1, s1_1 = s0_1 * unit, s1_1 * unit
                    if row0 < live_rows:
                        st_global_v2_f32(p_addr, _mul(Float32(0.0) + total[0, 0], s0_0), _mul(Float32(0.0) + total[0, 1], s1_0))
                        st_global_v2_f32(p_addr + Int64(32), _mul(Float32(0.0) + total[1, 0], s0_1), _mul(Float32(0.0) + total[1, 1], s1_1))
                    if row1 < live_rows:
                        p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                        st_global_v2_f32(p_addr1, _mul(Float32(0.0) + total[0, 2], s0_0), _mul(Float32(0.0) + total[0, 3], s1_0))
                        st_global_v2_f32(p_addr1 + Int64(32), _mul(Float32(0.0) + total[1, 2], s0_1), _mul(Float32(0.0) + total[1, 3], s1_1))
                else:
                    if row0 < live_rows:
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
                    if row1 < live_rows:
                        p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(p_addr1 + Int64(n * 32), total[n, 2], total[n, 3])
            if task + step < total_tiles:
                cute.arch.sync_threads()
            task += step

    @cute.kernel
    def multiply_prerot_smem(
        self,
        rotated: cute.Tensor,
        payload: cute.Tensor,
        dst: cute.Tensor,
        rows: Int32,
        active: cutlass.Constexpr,
        n16_per_warp: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """High-occupancy SMEM-staged K8 decode reading shared L2-hot rotated BF16 directly."""
        from ._native import (
            _decode_k8_words_shfl,
            _ld_l2_v2_off_pf,
            fma_rn_f32,
        )

        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)

        live_rows = load_live_rows(rows, live_rows_ptr)
        gate_mb = live_rows_ptr is not None
        M = 16 * active
        M_PAD = M + 1
        load_iters = 2 * active
        guarantee_iters = 2 * (active - 1) if (active < 4 and live_rows_ptr is None) else 0
        n_cta = 64 * n16_per_warp
        n_tiles = self.n // n_cta
        base_tiles = Int32(n_tiles * self.splits)
        if cutlass.const_expr(active < 4):
            total_tiles = base_tiles
            if cutlass.const_expr(live_rows_ptr is not None):
                if live_rows <= Int32(0):
                    total_tiles = Int32(0)
        else:
            total_tiles = ((live_rows + Int32(M - 1)) // Int32(M)) * base_tiles

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._a_storage(M))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)

        rot_ptr = rotated.iterator.toint()
        w_base = payload.iterator.toint() + lane.to(Int64) * Int64(8)
        prev_lane = (lane + Int32(31)) & Int32(31)
        lane_r = lane >> Int32(2)

        prefetch_k16 = 8 if active <= 2 else 4

        while task < total_tiles:
            group = Int32(0) if cutlass.const_expr(active < 4) else task // base_tiles
            tile = task if cutlass.const_expr(active < 4) else task % base_tiles
            last_reader = Int32(1)
            if cutlass.const_expr(active == 4):
                last_reader = (group + Int32(1) == (live_rows + Int32(M - 1)) // Int32(M)).to(Int32)
            policy = weight_stream_policy(last_reader)

            if cutlass.const_expr(self.input_units):
                tile_n = tile % Int32(n_tiles)
                split = tile // Int32(n_tiles)
            else:
                split = tile % Int32(self.splits)
                tile_n = tile // Int32(self.splits)

            n16_base = tile_n * Int32(4 * n16_per_warp) + warp * Int32(n16_per_warp)
            nb = n16_base >> Int32(3)
            n16_sub = n16_base & Int32(7)
            row_group_base = Int32(0) if cutlass.const_expr(active < 4) else group * Int32(M)
            live_mb = (
                cute.arch.make_warp_uniform((live_rows - row_group_base + Int32(15)) // Int32(16))
                if cutlass.const_expr(gate_mb)
                else Int32(active)
            )

            total = cute.make_rmem_tensor((active, 2 * n16_per_warp, 4), Float32)
            total.fill(Float32(0.0))

            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
                    w_kb = w_base + tile_kb.to(Int64) * Int64(256)

                    k_col = kb * Int32(128) + c * Int32(8)
                    if cutlass.const_expr(n16_per_warp == 1):
                        u0_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
                        u1_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
                        for ki in cutlass.range_constexpr(prefetch_k16):
                            u0, u1 = _ld_l2_v2_off_pf(w_kb, ki * 2048, policy)
                            u0_buf[ki], u1_buf[ki] = u0, u1
                        self._stage_smem_a(
                            rot_ptr, sx_store, row_group_base, r_grp, k_col,
                            live_rows, live_mb, load_iters, guarantee_iters, gate_mb,
                        )
                        cute.arch.sync_threads()

                        acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                        acc.fill(Float32(0.0))
                        for ko in cutlass.range_constexpr(8 // prefetch_k16):
                            k_base = ko * prefetch_k16
                            if cutlass.const_expr(ko > 0):
                                for ki in cutlass.range_constexpr(prefetch_k16):
                                    u0, u1 = _ld_l2_v2_off_pf(w_kb, (k_base + ki) * 2048, policy)
                                    u0_buf[ki], u1_buf[ki] = u0, u1
                            for ki in cutlass.range_constexpr(prefetch_k16):
                                k16 = k_base + ki
                                b0, b1, b2, b3 = _decode_k8_words_shfl(
                                    u0_buf[ki], u1_buf[ki], prev_lane, False, self.codec, True
                                )
                                for mb in cutlass.range_constexpr(active):
                                    if cutlass.const_expr(mb == 0 or not gate_mb):
                                        a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                        a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                        a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                        a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1,
                                        )
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3,
                                        )
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                                    else:
                                        if Int32(mb) < live_mb:
                                            a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                            a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                            a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                            a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                                a0, a1, a2, a3, b0, b1,
                                            )
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                                a0, a1, a2, a3, b2, b3,
                                            )
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                        for mb in cutlass.range_constexpr(active):
                            if cutlass.const_expr(mb == 0 or not gate_mb):
                                for n in cutlass.range_constexpr(2):
                                    for v in cutlass.range_constexpr(4):
                                        total[mb, n, v] = fma_rn_f32(acc[mb, n, v], Float32(1.0), total[mb, n, v])
                            else:
                                if Int32(mb) < live_mb:
                                    for n in cutlass.range_constexpr(2):
                                        for v in cutlass.range_constexpr(4):
                                            total[mb, n, v] = fma_rn_f32(acc[mb, n, v], Float32(1.0), total[mb, n, v])
                    else:
                        self._stage_smem_a(
                            rot_ptr, sx_store, row_group_base, r_grp, k_col,
                            live_rows, live_mb, load_iters, guarantee_iters, gate_mb,
                        )
                        cute.arch.sync_threads()

                        if cutlass.const_expr(active <= 2):
                            if cutlass.const_expr(active == 2 and gate_mb):
                                if live_mb > Int32(1):
                                    acc = cute.make_rmem_tensor((2, 4, 4), Float32)
                                    acc.fill(Float32(0.0))
                                    u0_buf = cute.make_rmem_tensor((8, 2), Uint32)
                                    u1_buf = cute.make_rmem_tensor((8, 2), Uint32)
                                    for k16 in cutlass.range_constexpr(8):
                                        for ni in cutlass.range_constexpr(2):
                                            u0, u1 = _ld_l2_v2_off_pf(w_kb, (k16 * 8 + ni) * 256, policy)
                                            u0_buf[k16, ni], u1_buf[k16, ni] = u0, u1
                                    for k16 in cutlass.range_constexpr(8):
                                        a = cute.make_rmem_tensor((2, 4), Uint32)
                                        for mb in cutlass.range_constexpr(2):
                                            a[mb, 0] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                            a[mb, 1] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                            a[mb, 2] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                            a[mb, 3] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                        for ni in cutlass.range_constexpr(2):
                                            b0, b1, b2, b3 = _decode_k8_words_shfl(
                                                u0_buf[k16, ni], u1_buf[k16, ni], prev_lane, False, self.codec, True
                                            )
                                            for mb in cutlass.range_constexpr(2):
                                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                    acc[mb, 2 * ni, 0], acc[mb, 2 * ni, 1],
                                                    acc[mb, 2 * ni, 2], acc[mb, 2 * ni, 3],
                                                    a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b0, b1,
                                                )
                                                acc[mb, 2 * ni, 0], acc[mb, 2 * ni, 1] = d0, d1
                                                acc[mb, 2 * ni, 2], acc[mb, 2 * ni, 3] = d2, d3
                                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                    acc[mb, 2 * ni + 1, 0], acc[mb, 2 * ni + 1, 1],
                                                    acc[mb, 2 * ni + 1, 2], acc[mb, 2 * ni + 1, 3],
                                                    a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b2, b3,
                                                )
                                                acc[mb, 2 * ni + 1, 0], acc[mb, 2 * ni + 1, 1] = d0, d1
                                                acc[mb, 2 * ni + 1, 2], acc[mb, 2 * ni + 1, 3] = d2, d3
                                    for mb in cutlass.range_constexpr(2):
                                        for n in cutlass.range_constexpr(4):
                                            for v in cutlass.range_constexpr(4):
                                                total[mb, n, v] = fma_rn_f32(acc[mb, n, v], Float32(1.0), total[mb, n, v])
                                else:
                                    acc1 = cute.make_rmem_tensor((4, 4), Float32)
                                    acc1.fill(Float32(0.0))
                                    u0_buf1 = cute.make_rmem_tensor((8, 2), Uint32)
                                    u1_buf1 = cute.make_rmem_tensor((8, 2), Uint32)
                                    for k16 in cutlass.range_constexpr(8):
                                        for ni in cutlass.range_constexpr(2):
                                            u0, u1 = _ld_l2_v2_off_pf(w_kb, (k16 * 8 + ni) * 256, policy)
                                            u0_buf1[k16, ni], u1_buf1[k16, ni] = u0, u1
                                    for k16 in cutlass.range_constexpr(8):
                                        a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD) * 16))
                                        a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + 8) * 16))
                                        a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD) * 16))
                                        a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + 8) * 16))
                                        for ni in cutlass.range_constexpr(2):
                                            b0, b1, b2, b3 = _decode_k8_words_shfl(
                                                u0_buf1[k16, ni], u1_buf1[k16, ni], prev_lane, False, self.codec, True
                                            )
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc1[2 * ni, 0], acc1[2 * ni, 1],
                                                acc1[2 * ni, 2], acc1[2 * ni, 3],
                                                a0, a1, a2, a3, b0, b1,
                                            )
                                            acc1[2 * ni, 0], acc1[2 * ni, 1] = d0, d1
                                            acc1[2 * ni, 2], acc1[2 * ni, 3] = d2, d3
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc1[2 * ni + 1, 0], acc1[2 * ni + 1, 1],
                                                acc1[2 * ni + 1, 2], acc1[2 * ni + 1, 3],
                                                a0, a1, a2, a3, b2, b3,
                                            )
                                            acc1[2 * ni + 1, 0], acc1[2 * ni + 1, 1] = d0, d1
                                            acc1[2 * ni + 1, 2], acc1[2 * ni + 1, 3] = d2, d3
                                    for n in cutlass.range_constexpr(4):
                                        for v in cutlass.range_constexpr(4):
                                            total[0, n, v] = fma_rn_f32(acc1[n, v], Float32(1.0), total[0, n, v])
                            else:
                                acc = cute.make_rmem_tensor((active, 4, 4), Float32)
                                acc.fill(Float32(0.0))
                                u0_buf = cute.make_rmem_tensor((8, 2), Uint32)
                                u1_buf = cute.make_rmem_tensor((8, 2), Uint32)
                                for k16 in cutlass.range_constexpr(8):
                                    for ni in cutlass.range_constexpr(2):
                                        u0, u1 = _ld_l2_v2_off_pf(w_kb, (k16 * 8 + ni) * 256, policy)
                                        u0_buf[k16, ni], u1_buf[k16, ni] = u0, u1
                                for k16 in cutlass.range_constexpr(8):
                                    a = cute.make_rmem_tensor((active, 4), Uint32)
                                    for mb in cutlass.range_constexpr(active):
                                        a[mb, 0] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                        a[mb, 1] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                        a[mb, 2] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                        a[mb, 3] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                    for ni in cutlass.range_constexpr(2):
                                        b0, b1, b2, b3 = _decode_k8_words_shfl(
                                            u0_buf[k16, ni], u1_buf[k16, ni], prev_lane, False, self.codec, True
                                        )
                                        for mb in cutlass.range_constexpr(active):
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 2 * ni, 0], acc[mb, 2 * ni, 1],
                                                acc[mb, 2 * ni, 2], acc[mb, 2 * ni, 3],
                                                a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b0, b1,
                                            )
                                            acc[mb, 2 * ni, 0], acc[mb, 2 * ni, 1] = d0, d1
                                            acc[mb, 2 * ni, 2], acc[mb, 2 * ni, 3] = d2, d3
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 2 * ni + 1, 0], acc[mb, 2 * ni + 1, 1],
                                                acc[mb, 2 * ni + 1, 2], acc[mb, 2 * ni + 1, 3],
                                                a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b2, b3,
                                            )
                                            acc[mb, 2 * ni + 1, 0], acc[mb, 2 * ni + 1, 1] = d0, d1
                                            acc[mb, 2 * ni + 1, 2], acc[mb, 2 * ni + 1, 3] = d2, d3
                                for mb in cutlass.range_constexpr(active):
                                    for n in cutlass.range_constexpr(4):
                                        for v in cutlass.range_constexpr(4):
                                            total[mb, n, v] = fma_rn_f32(acc[mb, n, v], Float32(1.0), total[mb, n, v])
                        else:
                            for ni in cutlass.range_constexpr(2):
                                acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                                acc.fill(Float32(0.0))
                                for ko in cutlass.range(2, unroll=1):
                                    sx_k = sx_read + ko * Int32(8 * M_PAD * 16)
                                    w_ko = w_kb + (ko * Int32(32) + Int32(ni)).to(Int64) * Int64(256)
                                    u0_buf = cute.make_rmem_tensor((4,), Uint32)
                                    u1_buf = cute.make_rmem_tensor((4,), Uint32)
                                    for ki in cutlass.range_constexpr(4):
                                        u0, u1 = _ld_l2_v2_off_pf(w_ko, ki * 2048, policy)
                                        u0_buf[ki], u1_buf[ki] = u0, u1
                                    for ki in cutlass.range_constexpr(4):
                                        b0, b1, b2, b3 = _decode_k8_words_shfl(
                                            u0_buf[ki], u1_buf[ki], prev_lane, False, self.codec, True
                                        )
                                        for mb in cutlass.range_constexpr(active):
                                            if cutlass.const_expr(mb == 0 or not gate_mb):
                                                a0 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16) * 16))
                                                a1 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16 + 8) * 16))
                                                a2 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16) * 16))
                                                a3 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16 + 8) * 16))
                                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                    acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                                    a0, a1, a2, a3, b0, b1,
                                                )
                                                acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                    acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                                    a0, a1, a2, a3, b2, b3,
                                                )
                                                acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                                            else:
                                                if Int32(mb) < live_mb:
                                                    a0 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16) * 16))
                                                    a1 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16 + 8) * 16))
                                                    a2 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16) * 16))
                                                    a3 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16 + 8) * 16))
                                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                                        a0, a1, a2, a3, b0, b1,
                                                    )
                                                    acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                                        a0, a1, a2, a3, b2, b3,
                                                    )
                                                    acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                                for mb in cutlass.range_constexpr(active):
                                    if cutlass.const_expr(mb == 0 or not gate_mb):
                                        for v in cutlass.range_constexpr(4):
                                            total[mb, 2 * ni, v] = fma_rn_f32(acc[mb, 0, v], Float32(1.0), total[mb, 2 * ni, v])
                                            total[mb, 2 * ni + 1, v] = fma_rn_f32(acc[mb, 1, v], Float32(1.0), total[mb, 2 * ni + 1, v])
                                    else:
                                        if Int32(mb) < live_mb:
                                            for v in cutlass.range_constexpr(4):
                                                total[mb, 2 * ni, v] = fma_rn_f32(acc[mb, 0, v], Float32(1.0), total[mb, 2 * ni, v])
                                                total[mb, 2 * ni + 1, v] = fma_rn_f32(acc[mb, 1, v], Float32(1.0), total[mb, 2 * ni + 1, v])
                    cute.arch.sync_threads()

            col_base = n16_base * Int32(16) + (lane & Int32(3)) * Int32(2)
            p_base = dst.iterator.toint()
            if cutlass.const_expr(self.fitq_direct_raw_f32):
                srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
                unit = u32_as_f32(Uint32(self.output_unit_bits))
                sc = cute.make_rmem_tensor((2 * n16_per_warp, 2), Float32)
                for n in cutlass.range_constexpr(2 * n16_per_warp):
                    rs0, rs1 = f16x2_to_f32x2(
                        ld_global_nc_u32(srow_ptr + (col_base + Int32(n * 8)).to(Int64) * Int64(2))
                    )
                    sc[n, 0], sc[n, 1] = rs0 * unit, rs1 * unit
                for mb in cutlass.range_constexpr(active):
                    if cutlass.const_expr(mb == 0 or not gate_mb):
                        row0 = row_group_base + lane_r + Int32(mb * 16)
                        row1 = row0 + Int32(8)
                        p_off = (
                            (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                            + col_base.to(Int64)
                        ) * Int64(4)
                        p_addr = p_base + p_off
                        if row0 < live_rows:
                            for n in cutlass.range_constexpr(2 * n16_per_warp):
                                st_global_v2_f32(
                                    p_addr + Int64(n * 32),
                                    _mul(Float32(0.0) + total[mb, n, 0], sc[n, 0]),
                                    _mul(Float32(0.0) + total[mb, n, 1], sc[n, 1]),
                                )
                        if row1 < live_rows:
                            p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                            for n in cutlass.range_constexpr(2 * n16_per_warp):
                                st_global_v2_f32(
                                    p_addr1 + Int64(n * 32),
                                    _mul(Float32(0.0) + total[mb, n, 2], sc[n, 0]),
                                    _mul(Float32(0.0) + total[mb, n, 3], sc[n, 1]),
                                )
                    else:
                        if Int32(mb) < live_mb:
                            row0 = row_group_base + lane_r + Int32(mb * 16)
                            row1 = row0 + Int32(8)
                            p_off = (
                                (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                                + col_base.to(Int64)
                            ) * Int64(4)
                            p_addr = p_base + p_off
                            if row0 < live_rows:
                                for n in cutlass.range_constexpr(2 * n16_per_warp):
                                    st_global_v2_f32(
                                        p_addr + Int64(n * 32),
                                        _mul(Float32(0.0) + total[mb, n, 0], sc[n, 0]),
                                        _mul(Float32(0.0) + total[mb, n, 1], sc[n, 1]),
                                    )
                            if row1 < live_rows:
                                p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                                for n in cutlass.range_constexpr(2 * n16_per_warp):
                                    st_global_v2_f32(
                                        p_addr1 + Int64(n * 32),
                                        _mul(Float32(0.0) + total[mb, n, 2], sc[n, 0]),
                                        _mul(Float32(0.0) + total[mb, n, 3], sc[n, 1]),
                                    )
            else:
                for mb in cutlass.range_constexpr(active):
                    if cutlass.const_expr(mb == 0 or not gate_mb):
                        row0 = row_group_base + lane_r + Int32(mb * 16)
                        row1 = row0 + Int32(8)
                        p_off = (
                            (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                            + col_base.to(Int64)
                        ) * Int64(4)
                        p_addr = p_base + p_off
                        if row0 < live_rows:
                            for n in cutlass.range_constexpr(2 * n16_per_warp):
                                st_global_v2_f32(p_addr + Int64(n * 32), total[mb, n, 0], total[mb, n, 1])
                        if row1 < live_rows:
                            p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                            for n in cutlass.range_constexpr(2 * n16_per_warp):
                                st_global_v2_f32(p_addr1 + Int64(n * 32), total[mb, n, 2], total[mb, n, 3])
                    else:
                        if Int32(mb) < live_mb:
                            row0 = row_group_base + lane_r + Int32(mb * 16)
                            row1 = row0 + Int32(8)
                            p_off = (
                                (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                                + col_base.to(Int64)
                            ) * Int64(4)
                            p_addr = p_base + p_off
                            if row0 < live_rows:
                                for n in cutlass.range_constexpr(2 * n16_per_warp):
                                    st_global_v2_f32(p_addr + Int64(n * 32), total[mb, n, 0], total[mb, n, 1])
                            if row1 < live_rows:
                                p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                                for n in cutlass.range_constexpr(2 * n16_per_warp):
                                    st_global_v2_f32(p_addr1 + Int64(n * 32), total[mb, n, 2], total[mb, n, 3])
            task += step

    @cute.jit
    def _launch_prerot_smem(
        self,
        rotated: cute.Tensor,
        payload: cute.Tensor,
        dst: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        active: cutlass.Constexpr,
        n16_per_warp: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        n_tiles = self.n // (64 * n16_per_warp)
        base_tiles = Int32(n_tiles * self.splits)
        M = 16 * active
        tiles = base_tiles if cutlass.const_expr(active < 4) else ((rows + Int32(M - 1)) // Int32(M)) * base_tiles
        self.multiply_prerot_smem(
            rotated, payload, dst, rows, active, n16_per_warp, live_rows_ptr
        ).launch(
            grid=(min(tiles, cta_limit), 1, 1),
            block=(128, 1, 1),
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.jit
    def call_prerot(
        self,
        rotated: cute.Tensor,
        payload: cute.Tensor,
        svh: cute.Tensor,
        scratch: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            dst = output if cutlass.const_expr(self.direct_raw_f32 or self.fitq_direct_raw_f32) else scratch
            n16_mid = 2 if self.use_smem128_mid else 1
            if cutlass.const_expr(self.use_n16_all):
                n_split_tiles = (self.n // 16) * self.splits
                tiles = ((rows + Int32(15)) // Int32(16)) * Int32(n_split_tiles)
                self.multiply_prerot_n16_m16(rotated, payload, dst, rows, self.n16_b_sub, live_rows_ptr).launch(
                    grid=(min(tiles, cta_limit), 1, 1),
                    block=(32 * self.n16_b_sub, 1, 1),
                    min_blocks_per_mp=2,
                    stream=stream,
                )
            elif rows <= Int32(16):
                if cutlass.const_expr(self.use_n16_low):
                    tiles = Int32((self.n // 16) * self.splits)
                    self.multiply_prerot_n16_m16(rotated, payload, dst, rows, self.n16_b_sub, live_rows_ptr).launch(
                        grid=(min(tiles, cta_limit), 1, 1),
                        block=(32 * self.n16_b_sub, 1, 1),
                        min_blocks_per_mp=2,
                        stream=stream,
                    )
                else:
                    self._launch_prerot_smem(rotated, payload, dst, rows, cta_limit, stream, 1, n16_mid, live_rows_ptr)
            elif rows <= Int32(32):
                self._launch_prerot_smem(rotated, payload, dst, rows, cta_limit, stream, 2, n16_mid, live_rows_ptr)
            elif rows <= Int32(48):
                n16_hi = 2 if self.is_vocab_head else 1
                if cutlass.const_expr(self.use_m48):
                    self._launch_prerot_smem(rotated, payload, dst, rows, cta_limit, stream, 3, n16_hi, live_rows_ptr)
                else:
                    self._launch_prerot_smem(rotated, payload, dst, rows, cta_limit, stream, 4, 1, live_rows_ptr)
            else:
                n16_hi = 2 if self.is_vocab_head else 1
                self._launch_prerot_smem(rotated, payload, dst, rows, cta_limit, stream, 4, n16_hi, live_rows_ptr)
            if cutlass.const_expr(self.fitq is not None):
                if cutlass.const_expr(not self.fitq_direct_raw_f32):
                    self._launch_reduce(scratch, svh, output, rows, cta_limit, stream, live_rows_ptr, payload)
            elif cutlass.const_expr(not self.direct_raw_f32):
                self._launch_reduce(scratch, svh, output, rows, cta_limit, stream, live_rows_ptr)


class _FusedPrerotPointers:
    def __init__(self, g: dict):
        self.core = FusedK8PrerotDecode(g)

    @cute.jit
    def __call__(
        self, rotated: cute.Pointer, payload: cute.Pointer, svh: cute.Pointer,
        scratch: cute.Pointer, output: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core.call_prerot(
            cute.make_tensor(rotated, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream,
        )


class _FusedPrerotPointersLive:
    def __init__(self, g: dict):
        self.core = FusedK8PrerotDecode(g)

    @cute.jit
    def __call__(
        self, rotated: cute.Pointer, payload: cute.Pointer, svh: cute.Pointer,
        scratch: cute.Pointer, output: cute.Pointer, live_rows_ptr: cute.Pointer,
        rows: cutlass.Int32, cta_limit: cutlass.Int32, stream: cuda.CUstream,
    ):
        layout = cute.make_layout(1, stride=1)
        self.core.call_prerot(
            cute.make_tensor(rotated, layout),
            cute.make_tensor(payload, layout),
            cute.make_tensor(svh, layout),
            cute.make_tensor(scratch, layout),
            cute.make_tensor(output, layout),
            rows, cta_limit, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_trellis_linear_fused_prerot_aot(
    *, input_features: int, output_features: int, bits: int = 8, codebook: str = FITQ_PLAIN8,
    sharded_side: int = 1, max_rows: int = 64, input_dtype: str = "bf16",
    output_dtype: str = "bf16", live_rows: bool = False,
):
    """Compile pre-rotated K8 decode + fused split-K/H128 egress (supports shared wide ingress & live graphs)."""
    if max_rows > FUSED_DECODE_MAX_ROWS:
        raise ValueError(f"fused prerot K8 decode supports max_rows <= {FUSED_DECODE_MAX_ROWS}")
    if bits != 8 or codebook not in ("mcg", "mul1", FITQ_PLAIN8) or sharded_side not in (1, 2):
        raise ValueError("fused prerot K8 decode requires K8, mcg/mul1/fitq_plain8, side 1/2")
    if input_dtype != "bf16" or output_dtype not in ("bf16", "f32"):
        raise ValueError("fused prerot K8 decode requires bf16 input and bf16/f32 output")
    splits = (input_features + 1023) // 1024
    g = dict(
        abi_version=ABI_VERSION,
        fused_prerot=True,
        input_features=int(input_features),
        output_features=int(output_features),
        bits=int(bits),
        codebook=str(codebook),
        sharded_side=int(sharded_side),
        max_rows=int(max_rows),
        split_k_blocks=8,
        splits=splits,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        ctas_per_sm=CTAS_PER_SM,
    )
    k, n = g["input_features"], g["output_features"]
    scratch_bytes_cap = fused_prerot_scratch_bytes(max_rows, k, n)
    payload_bytes = k * n * bits // 8 + (2 * n if codebook in FITQ_BITS else 0)
    out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32
    operands = with_live_rows((
        Operand("rotated", torch.bfloat16, f"[rows,{k}]"),
        Operand("payload", torch.uint8, f"[{payload_bytes}]"),
        Operand("svh", torch.float16, f"[{n}]"),
        Operand("scratch", torch.uint8, f"[{scratch_bytes_cap}]", "scratch"),
        Operand("output", out_dt, f"[rows,{n}]", "out"),
    ), live_rows)
    pointers = _FusedPrerotPointersLive(g) if live_rows else _FusedPrerotPointers(g)
    return compile_program(
        pointers, name="trellis_linear_fused_prerot", operands=operands,
        scalars=tuple(Scalar(name) for name in FUSED_SCALARS),
        key=tuple(g.values()) + (("live_rows",) if live_rows else ()), version=1,
        geometry={**g, "exact_row_cap": pointers.core.exact_row_cap,
                  "decode_route_thresholds": [],
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: fused_prerot_scratch_bytes(rows, k, n)},
        doc=__doc__,
    )
