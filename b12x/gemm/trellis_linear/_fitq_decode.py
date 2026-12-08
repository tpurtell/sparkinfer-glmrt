"""Dedicated high-throughput MC-FITQ decode kernels (``fitq_t4``, ``fitq_t6``, ``fitq_plain8``).

Provides cliff-free decode across ``rows = 1..64`` (exact and ``live_rows``; BF16 and FP16
inputs) with:
- Hoisted per-lane split-trellis decode constants and direct-to-BF16x2 / FP16x2 primitives.
- 64-bit coalesced ``(coarse, fine)`` loads for ``fitq_t4`` / ``fitq_plain8`` and
  2-load + 1-shuffle loads for ``fitq_t6`` with 8-tile K128 weight prefetch.
- In-CTA split-K fusion on narrow/low-M shapes and SMEM-staged N64 on medium/wide shapes.
- Fused FP16 ``fitq_srow`` row-scale multiplication at final store / split-K reduction,
  eliminating the standalone ``scale_rows`` kernel launch completely.

Bitwise contract:
Preserves exact K128 ``fma_rn_f32(acc, scale, total)`` and ascending K1024 split-sum order
followed by ``val * (fp32(srow[col]) * unit)``, producing bit-identical FP32 outputs to
the unfused ``FitqTrellisLinear`` path across all row counts, live-row buckets, and CTA limits.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    f16_mma_m16n8k16_f32,
    f16x2_to_f32x2,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_u32,
    shared_ptr_to_u32,
    st_global_v2_f32,
    st_global_v4_f32,
    st_shared_v4_u32,
    u32_as_f32,
    weight_stream_policy,
)
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from ._fitq import (
    FITQ_OUTPUT_UNIT_BITS,
    FITQ_PLAIN8,
    FITQ_T4,
    fitq_cf_to_bf16x2x4_hoisted,
    fitq_cf_to_half2x4_hoisted,
    fitq_lane_decode_consts,
    fitq_plain8_to_bf16x2x4,
    fitq_plain8_to_half2x4,
)


@dsl_user_op
def _ld_l2_u32_off_pf(
    addr: Int64, offset: cutlass.Constexpr, policy: Uint64, *, loc=None, ip=None
) -> Uint32:
    """32-bit L1-bypass global load with constant byte offset, L2 policy, and 256B prefetch."""
    off = int(offset)
    addr_op = f"[$1 + {off}]" if off else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(policy).ir_value(loc=loc, ip=ip)],
            f"ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 $0, {addr_op}, $2;",
            "=r,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _fitq_route_for_shape(k: int, n: int, splits: int, bits: int):
    """Per-bucket route specs for (M8, M16, M32, M48, M64).

    Each entry is:
      ("opt", fuse: bool, b_sub: int) - N16-per-CTA direct-L1 kernel
      ("smem4",)                      - SMEM-staged A, 4 warps x N16 (N64), split-K
    """
    if splits == 1:
        return (("opt", True, 4),) * 5
    if splits == 2:
        if n <= 1536:
            return (
                ("opt", True, 4),
                ("opt", True, 4),
                ("opt", True, 2),
                ("opt", False, 2),
                ("opt", False, 2),
            )
        if n <= 8192:
            return (
                ("opt", True, 2),
                ("opt", True, 2),
                ("opt", True, 2),
                ("smem4",),
                ("smem4",),
            )
        return (("opt", True, 2), ("smem4",), ("smem4",), ("smem4",), ("smem4",))
    if splits == 4:
        if n <= 1536:
            return (
                ("opt", True, 4),
                ("opt", True, 4),
                ("opt", False, 4),
                ("opt", False, 4),
                ("opt", False, 4),
            )
        return (("opt", True, 2), ("smem4",), ("smem4",), ("smem4",), ("smem4",))
    if splits <= 8:
        if n // 16 >= 128:
            return (("opt", True, 1), ("smem4",), ("smem4",), ("smem4",), ("smem4",))
        return (("opt", False, 2), ("smem4",), ("smem4",), ("smem4",), ("smem4",))
    return (("opt", False, 1), ("smem4",), ("smem4",), ("smem4",), ("smem4",))


class FitqDecode:
    """Dedicated MC-FITQ decode kernels (rows 1..64) with fused FP16 row-scale epilogue."""

    def __init__(self, g):
        self.k = int(g["input_features"])
        self.n = int(g["output_features"])
        self.bits = int(g["bits"])
        self.fitq = str(g["codebook"])
        self.input_bf16 = g.get("input_dtype", "f16") == "bf16"
        self.splits = int(g["splits"])
        self.input_units = int(g["sharded_side"]) == 2
        self.tile_bytes = 32 * self.bits
        self.k16_byte_stride = 8 * self.tile_bytes
        self.row_scale_offset = self.k * self.n * self.bits // 8
        self.output_unit_bits = FITQ_OUTPUT_UNIT_BITS[self.fitq]
        self.routes = _fitq_route_for_shape(self.k, self.n, self.splits, self.bits)

    def _smem_storage(self, num_f32: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "smem": cute.struct.Align[cute.struct.MemRange[Float32, max(16, num_f32)], 16],
        }
        return cute.struct(Storage)

    def _a_storage(self, m_rows: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "x": cute.struct.Align[cute.struct.MemRange[Uint32, 16 * (m_rows + 1) * 4], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _lane_w_bases(self, payload_ptr: Int64, lane: Int32):
        if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
            b = payload_ptr + lane.to(Int64) * Int64(8)
            return b, b
        if cutlass.const_expr(self.fitq == FITQ_T4):
            b = payload_ptr + (lane & Int32(30)).to(Int64) * Int64(4)
            return b, b
        b = payload_ptr + ((lane >> Int32(1)) * Int32(12)).to(Int64)
        bf = b + (Int32(1) + (lane & Int32(1))).to(Int64) * Int64(4)
        return b, bf

    @cute.jit
    def _load_tile_words(
        self, w_kb: Int64, w_kb_f: Int64, byte_off: cutlass.Constexpr, policy: Uint64
    ):
        from ._native import _ld_l2_v2_off_pf

        if cutlass.const_expr(self.fitq == FITQ_T4 or self.fitq == FITQ_PLAIN8):
            return _ld_l2_v2_off_pf(w_kb, byte_off, policy)
        return (
            _ld_l2_u32_off_pf(w_kb, byte_off, policy),
            _ld_l2_u32_off_pf(w_kb_f, byte_off, policy),
        )

    @cute.jit
    def _decode_words(
        self,
        u0: Uint32,
        u1: Uint32,
        prev_lane: Int32,
        k0_0: Uint32,
        k1_0: Uint32,
        k0_1: Uint32,
        k1_1: Uint32,
        sh0: Int32,
        sh1: Int32,
        fsh: Int32,
    ):
        if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
            if cutlass.const_expr(self.input_bf16):
                return fitq_plain8_to_bf16x2x4(u0, u1)
            return fitq_plain8_to_half2x4(u0, u1)
        if cutlass.const_expr(self.input_bf16):
            return fitq_cf_to_bf16x2x4_hoisted(
                u0, u1, prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, self.fitq
            )
        return fitq_cf_to_half2x4_hoisted(
            u0, u1, prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, self.fitq
        )

    @cute.jit
    def _mma(
        self,
        d0: Float32, d1: Float32, d2: Float32, d3: Float32,
        a0: Uint32, a1: Uint32, a2: Uint32, a3: Uint32,
        b0: Uint32, b1: Uint32,
    ):
        if cutlass.const_expr(self.input_bf16):
            return bf16_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)
        return f16_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)

    @cute.kernel
    def multiply_smem64(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        partial: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
        active: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """SMEM-staged A kernel: 4 warps x N16 (N64/CTA) with hoisted FITQ decode."""
        from ._native import _kernel_rows, fma_rn_f32

        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)

        M = 16 * active
        M_PAD = M + 1
        load_iters = 2 * active
        guarantee_iters = 2 * (active - 1) if live_rows_ptr is None else 0
        prefetch_k16 = 8 if active <= 2 else 4

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._a_storage(M))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)

        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane)
        prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        policy = weight_stream_policy(Int32(1))

        n_tiles = self.n // 64
        tiles = Int32(n_tiles * self.splits)
        lane_r = lane >> Int32(2)

        if rows > Int32(0):
            while task < tiles:
                if cutlass.const_expr(self.input_units):
                    tile_n = task % Int32(n_tiles)
                    split = task // Int32(n_tiles)
                else:
                    split = task % Int32(self.splits)
                    tile_n = task // Int32(self.splits)

                n16_global = tile_n * Int32(4) + warp
                nb = n16_global >> Int32(3)
                n16_sub = n16_global & Int32(7)

                total = cute.make_rmem_tensor((active, 2, 4), Float32)
                total.fill(Float32(0.0))

                for block in cutlass.range(8, unroll=1):
                    kb = split * Int32(8) + block
                    if kb < Int32(self.k // 128):
                        tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
                        if cutlass.const_expr(self.input_units):
                            tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
                        kb_off = tile_kb.to(Int64) * Int64(self.tile_bytes)
                        w_kb = w_base + kb_off
                        w_kb_f = w_base_f + kb_off

                        # Prefetch weights BEFORE staging A + sync_threads to hide DRAM latency.
                        u0_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
                        u1_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
                        for ki in cutlass.range_constexpr(prefetch_k16):
                            u0, u1 = self._load_tile_words(w_kb, w_kb_f, ki * self.k16_byte_stride, policy)
                            u0_buf[ki], u1_buf[ki] = u0, u1

                        k_col = kb * Int32(128) + c * Int32(8)
                        for s in cutlass.range_constexpr(load_iters):
                            row = r_grp + Int32(s * 8)
                            v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if cutlass.const_expr(s < guarantee_iters):
                                v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                    x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                                )
                            else:
                                if row < rows:
                                    v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                        x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                                    )
                            st_shared_v4_u32(sx_store + Int32(s * 8 * 16), v0, v1, v2, v3)
                        cute.arch.sync_threads()

                        acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                        acc.fill(Float32(0.0))
                        for ko in cutlass.range_constexpr(8 // prefetch_k16):
                            k_base = ko * prefetch_k16
                            if cutlass.const_expr(ko > 0):
                                for ki in cutlass.range_constexpr(prefetch_k16):
                                    u0, u1 = self._load_tile_words(
                                        w_kb, w_kb_f, (k_base + ki) * self.k16_byte_stride, policy
                                    )
                                    u0_buf[ki], u1_buf[ki] = u0, u1
                            for ki in cutlass.range_constexpr(prefetch_k16):
                                k16 = k_base + ki
                                b0, b1, b2, b3 = self._decode_words(
                                    u0_buf[ki], u1_buf[ki], prev_lane,
                                    k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                )
                                for mb in cutlass.range_constexpr(active):
                                    a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                    a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                    a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                    a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                    d0, d1, d2, d3 = self._mma(
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                        a0, a1, a2, a3, b0, b1,
                                    )
                                    acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = self._mma(
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                        a0, a1, a2, a3, b2, b3,
                                    )
                                    acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                        scale = _side_value(scales.iterator.toint(), kb)
                        for mb in cutlass.range_constexpr(active):
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, n, v] = fma_rn_f32(acc[mb, n, v], scale, total[mb, n, v])
                        cute.arch.sync_threads()

                col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
                if cutlass.const_expr(self.splits == 1):
                    o_base = output.iterator.toint()
                    srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                    unit = u32_as_f32(Uint32(self.output_unit_bits))
                    sc = cute.make_rmem_tensor((2, 2), Float32)
                    for n in cutlass.range_constexpr(2):
                        rs0, rs1 = f16x2_to_f32x2(
                            ld_global_nc_u32(srow_ptr + (col_base + Int32(n * 8)).to(Int64) * Int64(2))
                        )
                        sc[n, 0], sc[n, 1] = (
                            (rs0, rs1) if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else (rs0 * unit, rs1 * unit)
                        )
                    for mb in cutlass.range_constexpr(active):
                        row0 = lane_r + Int32(mb * 16)
                        row1 = row0 + Int32(8)
                        o_off = (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                        o_addr = o_base + o_off
                        if row0 < rows:
                            for n in cutlass.range_constexpr(2):
                                st_global_v2_f32(
                                    o_addr + Int64(n * 32),
                                    (Float32(0.0) + total[mb, n, 0]) * sc[n, 0],
                                    (Float32(0.0) + total[mb, n, 1]) * sc[n, 1],
                                )
                        if row1 < rows:
                            o_addr1 = o_addr + Int64(8 * self.n * 4)
                            for n in cutlass.range_constexpr(2):
                                st_global_v2_f32(
                                    o_addr1 + Int64(n * 32),
                                    (Float32(0.0) + total[mb, n, 2]) * sc[n, 0],
                                    (Float32(0.0) + total[mb, n, 3]) * sc[n, 1],
                                )
                else:
                    p_base = partial.iterator.toint()
                    for mb in cutlass.range_constexpr(active):
                        row0 = lane_r + Int32(mb * 16)
                        row1 = row0 + Int32(8)
                        p_off = (
                            (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                            + col_base.to(Int64)
                        ) * Int64(4)
                        p_addr = p_base + p_off
                        if row0 < rows:
                            for n in cutlass.range_constexpr(2):
                                st_global_v2_f32(p_addr + Int64(n * 32), total[mb, n, 0], total[mb, n, 1])
                        if row1 < rows:
                            p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                            for n in cutlass.range_constexpr(2):
                                st_global_v2_f32(p_addr1 + Int64(n * 32), total[mb, n, 2], total[mb, n, 3])
                task += step

    @cute.kernel
    def multiply_narrow(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        partial: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
        fuse_splits: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """N16-per-CTA direct-L1 decode for rows <= 8 with optional in-CTA split-K + srow fusion."""
        from ._native import (
            _kernel_rows,
            fma_rn_f32,
            ld_global_nc_u32_offset,
            ld_shared_v2_f32_offset,
            st_shared_v2_f32_offset,
        )

        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        split_local = warp // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else warp

        blocks_per_sub = 8 // b_sub
        n_groups = self.splits if fuse_splits else 1
        phase_a_slots = n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0
        phase_b_slots = (self.splits - 1) if (fuse_splits and self.splits > 1) else 0
        total_f32 = (phase_a_slots + phase_b_slots) * 128
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage(total_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane)
        prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        policy = weight_stream_policy(Int32(1))

        row0 = lane >> Int32(2)
        n_tiles = self.n // 16
        tiles = Int32(n_tiles) if cutlass.const_expr(fuse_splits) else Int32(n_tiles * self.splits)

        if rows > Int32(0):
            r0c = min(row0, rows - Int32(1))
            x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)

            while task < tiles:
                if cutlass.const_expr(fuse_splits):
                    n16_global = task
                    split = split_local
                else:
                    if cutlass.const_expr(self.input_units):
                        n16_global = task % Int32(n_tiles)
                        split = task // Int32(n_tiles)
                    else:
                        split = task % Int32(self.splits)
                        n16_global = task // Int32(self.splits)

                nb = n16_global >> Int32(3)
                n16_sub = n16_global & Int32(7)

                total = cute.make_rmem_tensor((2, 2), Float32)
                total.fill(Float32(0.0))

                for b_local in cutlass.range(blocks_per_sub, unroll=1):
                    block = Int32(sub * blocks_per_sub) + b_local
                    kb = split * Int32(8) + block
                    if kb < Int32(self.k // 128):
                        acc = cute.make_rmem_tensor((2, 2), Float32)
                        acc.fill(Float32(0.0))
                        x0_kb = x0_row + kb.to(Int64) * Int64(256)
                        tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
                        if cutlass.const_expr(self.input_units):
                            tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
                        kb_off = tile_kb.to(Int64) * Int64(self.tile_bytes)
                        w_kb = w_base + kb_off
                        w_kb_f = w_base_f + kb_off

                        u0_buf = cute.make_rmem_tensor((8,), Uint32)
                        u1_buf = cute.make_rmem_tensor((8,), Uint32)
                        for k16 in cutlass.range_constexpr(8):
                            u0, u1 = self._load_tile_words(w_kb, w_kb_f, k16 * self.k16_byte_stride, policy)
                            u0_buf[k16], u1_buf[k16] = u0, u1
                        for k16 in cutlass.range_constexpr(8):
                            a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                            a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            b0, b1, b2, b3 = self._decode_words(
                                u0_buf[k16], u1_buf[k16], prev_lane,
                                k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                            )
                            d0, d1, _, _ = self._mma(
                                acc[0, 0], acc[0, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                            acc[0, 0], acc[0, 1] = d0, d1
                            d0, d1, _, _ = self._mma(
                                acc[1, 0], acc[1, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b2, b3,
                            )
                            acc[1, 0], acc[1, 1] = d0, d1

                        if cutlass.const_expr(b_sub == 1):
                            scale = _side_value(scales.iterator.toint(), kb)
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(2):
                                    total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                        else:
                            if sub == Int32(0):
                                scale = _side_value(scales.iterator.toint(), kb)
                                for n in cutlass.range_constexpr(2):
                                    for v in cutlass.range_constexpr(2):
                                        total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                            else:
                                b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                                slot_addr = smem_lane + (
                                    split_local * Int32(8 - blocks_per_sub) + b_rem_dyn
                                ) * Int32(512)
                                for n in cutlass.range_constexpr(2):
                                    st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])

                if cutlass.const_expr(b_sub > 1):
                    cute.arch.sync_threads()
                    if sub == Int32(0):
                        group_base = smem_lane + split_local * Int32((8 - blocks_per_sub) * 512)
                        for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                            kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                            if cutlass.const_expr(self.k % 1024 == 0):
                                scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                for n in cutlass.range_constexpr(2):
                                    t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 512 + n * 256)
                                    total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                    total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                            else:
                                if kb_rem < Int32(self.k // 128):
                                    scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                    for n in cutlass.range_constexpr(2):
                                        t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 512 + n * 256)
                                        total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                        total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])

                col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
                if cutlass.const_expr(not fuse_splits):
                    if sub == Int32(0) and row0 < rows:
                        p_off = (
                            (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                            + col_base.to(Int64)
                        ) * Int64(4)
                        p_addr = partial.iterator.toint() + p_off
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
                elif cutlass.const_expr(self.splits == 1):
                    if sub == Int32(0) and row0 < rows:
                        o_off = (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                        o_addr = output.iterator.toint() + o_off
                        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                        unit = u32_as_f32(Uint32(self.output_unit_bits))
                        for n in cutlass.range_constexpr(2):
                            rs0, rs1 = f16x2_to_f32x2(
                                ld_global_nc_u32(srow_ptr + (col_base + Int32(n * 8)).to(Int64) * Int64(2))
                            )
                            sc0 = rs0 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs0 * unit
                            sc1 = rs1 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs1 * unit
                            st_global_v2_f32(
                                o_addr + Int64(n * 32),
                                (Float32(0.0) + total[n, 0]) * sc0,
                                (Float32(0.0) + total[n, 1]) * sc1,
                            )
                else:
                    if sub == Int32(0) and split_local > Int32(0):
                        pb_addr = smem_lane + Int32(phase_a_slots * 512) + (split_local - Int32(1)) * Int32(512)
                        for n in cutlass.range_constexpr(2):
                            st_shared_v2_f32_offset(pb_addr, n * 256, total[n, 0], total[n, 1])
                    cute.arch.sync_threads()
                    if sub == Int32(0) and split_local == Int32(0) and row0 < rows:
                        pb_base = smem_lane + Int32(phase_a_slots * 512)
                        o_off = (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                        o_addr = output.iterator.toint() + o_off
                        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                        unit = u32_as_f32(Uint32(self.output_unit_bits))
                        for n in cutlass.range_constexpr(2):
                            s0 = Float32(0.0) + total[n, 0]
                            s1 = Float32(0.0) + total[n, 1]
                            for sp in cutlass.range_constexpr(self.splits - 1):
                                p0, p1 = ld_shared_v2_f32_offset(pb_base, sp * 512 + n * 256)
                                s0 = s0 + p0
                                s1 = s1 + p1
                            rs0, rs1 = f16x2_to_f32x2(
                                ld_global_nc_u32(srow_ptr + (col_base + Int32(n * 8)).to(Int64) * Int64(2))
                            )
                            sc0 = rs0 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs0 * unit
                            sc1 = rs1 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs1 * unit
                            st_global_v2_f32(o_addr + Int64(n * 32), s0 * sc0, s1 * sc1)

                if task + step < tiles:
                    cute.arch.sync_threads()
                task += step

    @cute.kernel
    def multiply_wide(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        partial: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
        active: cutlass.Constexpr,
        fuse_splits: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """N16-per-CTA direct-L1 decode for narrow shapes at M=9..64 with fused srow."""
        from ._native import (
            _kernel_rows,
            fma_rn_f32,
            ld_global_nc_u32_offset,
            ld_shared_v2_f32_offset,
            st_shared_v2_f32_offset,
        )

        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        split_local = warp // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else warp

        blocks_per_sub = 8 // b_sub
        n_groups = self.splits if fuse_splits else 1
        phase_a_slots = n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0
        phase_b_slots = (self.splits - 1) if (fuse_splits and self.splits > 1) else 0
        slot_bytes = active * 1024
        total_f32 = (phase_a_slots + phase_b_slots) * active * 256
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage(total_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane)
        prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        policy = weight_stream_policy(Int32(1))

        lane_r = lane >> Int32(2)
        lane_k_bytes = ((lane & Int32(3)) * Int32(2)).to(Int64) * Int64(2)
        row_bytes = Int64(self.k * 2)
        prefetch_k16 = 8 if active <= 2 else 4
        n_tiles = self.n // 16
        tiles = Int32(n_tiles) if cutlass.const_expr(fuse_splits) else Int32(n_tiles * self.splits)

        if rows > Int32(0):
            # Clamp every M-block row safely when live_rows_ptr can supply rows < 16 * (active - 1).
            x_base = x + lane_r.to(Int64) * row_bytes + lane_k_bytes
            r0_last = min(Int32((active - 1) * 16) + lane_r, rows - Int32(1))
            r1_last = min(Int32((active - 1) * 16 + 8) + lane_r, rows - Int32(1))
            x_last0 = x + r0_last.to(Int64) * row_bytes + lane_k_bytes
            x_last1 = x + r1_last.to(Int64) * row_bytes + lane_k_bytes

            while task < tiles:
                if cutlass.const_expr(fuse_splits):
                    n16_global = task
                    split = split_local
                else:
                    if cutlass.const_expr(self.input_units):
                        n16_global = task % Int32(n_tiles)
                        split = task // Int32(n_tiles)
                    else:
                        split = task % Int32(self.splits)
                        n16_global = task // Int32(self.splits)

                nb = n16_global >> Int32(3)
                n16_sub = n16_global & Int32(7)

                total = cute.make_rmem_tensor((active, 2, 4), Float32)
                total.fill(Float32(0.0))

                for b_local in cutlass.range(blocks_per_sub, unroll=1):
                    block = Int32(sub * blocks_per_sub) + b_local
                    kb = split * Int32(8) + block
                    if kb < Int32(self.k // 128):
                        acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                        acc.fill(Float32(0.0))
                        kb_bytes = kb.to(Int64) * Int64(256)
                        x_base_kb = x_base + kb_bytes
                        x_last0_kb = x_last0 + kb_bytes
                        x_last1_kb = x_last1 + kb_bytes
                        tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
                        if cutlass.const_expr(self.input_units):
                            tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
                        kb_off = tile_kb.to(Int64) * Int64(self.tile_bytes)
                        w_kb = w_base + kb_off
                        w_kb_f = w_base_f + kb_off

                        for ko in cutlass.range_constexpr(8 // prefetch_k16):
                            k_base = ko * prefetch_k16
                            u0_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
                            u1_buf = cute.make_rmem_tensor((prefetch_k16,), Uint32)
                            for ki in cutlass.range_constexpr(prefetch_k16):
                                u0, u1 = self._load_tile_words(
                                    w_kb, w_kb_f, (k_base + ki) * self.k16_byte_stride, policy
                                )
                                u0_buf[ki], u1_buf[ki] = u0, u1

                            for ki in cutlass.range_constexpr(prefetch_k16):
                                k_off = (k_base + ki) * 32
                                b0, b1, b2, b3 = self._decode_words(
                                    u0_buf[ki], u1_buf[ki], prev_lane,
                                    k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                )
                                for mb in cutlass.range_constexpr(active):
                                    if cutlass.const_expr(mb == active - 1):
                                        p0 = x_last0_kb
                                        p1 = x_last1_kb
                                    elif cutlass.const_expr(live_rows_ptr is None):
                                        p0 = x_base_kb + Int64(mb * 16 * self.k * 2)
                                        p1 = x_base_kb + Int64((mb * 16 + 8) * self.k * 2)
                                    else:
                                        r0m = min(Int32(mb * 16) + lane_r, rows - Int32(1))
                                        r1m = min(Int32(mb * 16 + 8) + lane_r, rows - Int32(1))
                                        p0 = x + r0m.to(Int64) * row_bytes + lane_k_bytes + kb_bytes
                                        p1 = x + r1m.to(Int64) * row_bytes + lane_k_bytes + kb_bytes
                                    a0 = ld_global_nc_u32_offset(p0, k_off)
                                    a2 = ld_global_nc_u32_offset(p0, k_off + 16)
                                    a1 = ld_global_nc_u32_offset(p1, k_off)
                                    a3 = ld_global_nc_u32_offset(p1, k_off + 16)
                                    d0, d1, d2, d3 = self._mma(
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                        a0, a1, a2, a3, b0, b1,
                                    )
                                    acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = self._mma(
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                        a0, a1, a2, a3, b2, b3,
                                    )
                                    acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3

                        if cutlass.const_expr(b_sub == 1):
                            scale = _side_value(scales.iterator.toint(), kb)
                            for mb in cutlass.range_constexpr(active):
                                for n in cutlass.range_constexpr(2):
                                    for v in cutlass.range_constexpr(4):
                                        total[mb, n, v] = fma_rn_f32(acc[mb, n, v], scale, total[mb, n, v])
                        else:
                            if sub == Int32(0):
                                scale = _side_value(scales.iterator.toint(), kb)
                                for mb in cutlass.range_constexpr(active):
                                    for n in cutlass.range_constexpr(2):
                                        for v in cutlass.range_constexpr(4):
                                            total[mb, n, v] = fma_rn_f32(acc[mb, n, v], scale, total[mb, n, v])
                            else:
                                b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                                slot_addr = smem_lane + (
                                    split_local * Int32(8 - blocks_per_sub) + b_rem_dyn
                                ) * Int32(slot_bytes)
                                for mb in cutlass.range_constexpr(active):
                                    for n in cutlass.range_constexpr(2):
                                        st_shared_v2_f32_offset(
                                            slot_addr, mb * 1024 + n * 256, acc[mb, n, 0], acc[mb, n, 1]
                                        )
                                        st_shared_v2_f32_offset(
                                            slot_addr, mb * 1024 + n * 256 + 512, acc[mb, n, 2], acc[mb, n, 3]
                                        )

                if cutlass.const_expr(b_sub > 1):
                    cute.arch.sync_threads()
                    if sub == Int32(0):
                        group_base = smem_lane + split_local * Int32((8 - blocks_per_sub) * slot_bytes)
                        for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                            kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                            if cutlass.const_expr(self.k % 1024 == 0):
                                scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                for mb in cutlass.range_constexpr(active):
                                    for n in cutlass.range_constexpr(2):
                                        off = b_rem * slot_bytes + mb * 1024 + n * 256
                                        t0, t1 = ld_shared_v2_f32_offset(group_base, off)
                                        t2, t3 = ld_shared_v2_f32_offset(group_base, off + 512)
                                        total[mb, n, 0] = fma_rn_f32(t0, scale_rem, total[mb, n, 0])
                                        total[mb, n, 1] = fma_rn_f32(t1, scale_rem, total[mb, n, 1])
                                        total[mb, n, 2] = fma_rn_f32(t2, scale_rem, total[mb, n, 2])
                                        total[mb, n, 3] = fma_rn_f32(t3, scale_rem, total[mb, n, 3])
                            else:
                                if kb_rem < Int32(self.k // 128):
                                    scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                    for mb in cutlass.range_constexpr(active):
                                        for n in cutlass.range_constexpr(2):
                                            off = b_rem * slot_bytes + mb * 1024 + n * 256
                                            t0, t1 = ld_shared_v2_f32_offset(group_base, off)
                                            t2, t3 = ld_shared_v2_f32_offset(group_base, off + 512)
                                            total[mb, n, 0] = fma_rn_f32(t0, scale_rem, total[mb, n, 0])
                                            total[mb, n, 1] = fma_rn_f32(t1, scale_rem, total[mb, n, 1])
                                            total[mb, n, 2] = fma_rn_f32(t2, scale_rem, total[mb, n, 2])
                                            total[mb, n, 3] = fma_rn_f32(t3, scale_rem, total[mb, n, 3])

                col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
                if cutlass.const_expr(not fuse_splits):
                    if sub == Int32(0):
                        p_base = partial.iterator.toint()
                        for mb in cutlass.range_constexpr(active):
                            row0 = lane_r + Int32(mb * 16)
                            row1 = row0 + Int32(8)
                            p_off = (
                                (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                                + col_base.to(Int64)
                            ) * Int64(4)
                            p_addr = p_base + p_off
                            if row0 < rows:
                                for n in cutlass.range_constexpr(2):
                                    st_global_v2_f32(p_addr + Int64(n * 32), total[mb, n, 0], total[mb, n, 1])
                            if row1 < rows:
                                p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                                for n in cutlass.range_constexpr(2):
                                    st_global_v2_f32(p_addr1 + Int64(n * 32), total[mb, n, 2], total[mb, n, 3])
                elif cutlass.const_expr(self.splits == 1):
                    if sub == Int32(0):
                        o_base = output.iterator.toint()
                        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                        unit = u32_as_f32(Uint32(self.output_unit_bits))
                        sc = cute.make_rmem_tensor((2, 2), Float32)
                        for n in cutlass.range_constexpr(2):
                            rs0, rs1 = f16x2_to_f32x2(
                                ld_global_nc_u32(srow_ptr + (col_base + Int32(n * 8)).to(Int64) * Int64(2))
                            )
                            sc[n, 0], sc[n, 1] = (
                                (rs0, rs1) if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else (rs0 * unit, rs1 * unit)
                            )
                        for mb in cutlass.range_constexpr(active):
                            row0 = lane_r + Int32(mb * 16)
                            row1 = row0 + Int32(8)
                            o_off = (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                            o_addr = o_base + o_off
                            if row0 < rows:
                                for n in cutlass.range_constexpr(2):
                                    st_global_v2_f32(
                                        o_addr + Int64(n * 32),
                                        (Float32(0.0) + total[mb, n, 0]) * sc[n, 0],
                                        (Float32(0.0) + total[mb, n, 1]) * sc[n, 1],
                                    )
                            if row1 < rows:
                                o_addr1 = o_addr + Int64(8 * self.n * 4)
                                for n in cutlass.range_constexpr(2):
                                    st_global_v2_f32(
                                        o_addr1 + Int64(n * 32),
                                        (Float32(0.0) + total[mb, n, 2]) * sc[n, 0],
                                        (Float32(0.0) + total[mb, n, 3]) * sc[n, 1],
                                    )
                else:
                    if sub == Int32(0) and split_local > Int32(0):
                        pb_addr = smem_lane + Int32(phase_a_slots * slot_bytes) + (
                            split_local - Int32(1)
                        ) * Int32(slot_bytes)
                        for mb in cutlass.range_constexpr(active):
                            for n in cutlass.range_constexpr(2):
                                st_shared_v2_f32_offset(
                                    pb_addr, mb * 1024 + n * 256, total[mb, n, 0], total[mb, n, 1]
                                )
                                st_shared_v2_f32_offset(
                                    pb_addr, mb * 1024 + n * 256 + 512, total[mb, n, 2], total[mb, n, 3]
                                )
                    cute.arch.sync_threads()
                    if sub == Int32(0) and split_local == Int32(0):
                        pb_base = smem_lane + Int32(phase_a_slots * slot_bytes)
                        o_base = output.iterator.toint()
                        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                        unit = u32_as_f32(Uint32(self.output_unit_bits))
                        sc = cute.make_rmem_tensor((2, 2), Float32)
                        for n in cutlass.range_constexpr(2):
                            rs0, rs1 = f16x2_to_f32x2(
                                ld_global_nc_u32(srow_ptr + (col_base + Int32(n * 8)).to(Int64) * Int64(2))
                            )
                            sc[n, 0], sc[n, 1] = (
                                (rs0, rs1) if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else (rs0 * unit, rs1 * unit)
                            )
                        for mb in cutlass.range_constexpr(active):
                            row0 = lane_r + Int32(mb * 16)
                            row1 = row0 + Int32(8)
                            o_off = (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                            o_addr = o_base + o_off
                            if row0 < rows:
                                for n in cutlass.range_constexpr(2):
                                    s0 = Float32(0.0) + total[mb, n, 0]
                                    s1 = Float32(0.0) + total[mb, n, 1]
                                    for sp in cutlass.range_constexpr(self.splits - 1):
                                        p0, p1 = ld_shared_v2_f32_offset(
                                            pb_base, sp * slot_bytes + mb * 1024 + n * 256
                                        )
                                        s0 = s0 + p0
                                        s1 = s1 + p1
                                    st_global_v2_f32(o_addr + Int64(n * 32), s0 * sc[n, 0], s1 * sc[n, 1])
                            if row1 < rows:
                                o_addr1 = o_addr + Int64(8 * self.n * 4)
                                for n in cutlass.range_constexpr(2):
                                    s2 = Float32(0.0) + total[mb, n, 2]
                                    s3 = Float32(0.0) + total[mb, n, 3]
                                    for sp in cutlass.range_constexpr(self.splits - 1):
                                        p2, p3 = ld_shared_v2_f32_offset(
                                            pb_base, sp * slot_bytes + mb * 1024 + n * 256 + 512
                                        )
                                        s2 = s2 + p2
                                        s3 = s3 + p3
                                    st_global_v2_f32(o_addr1 + Int64(n * 32), s2 * sc[n, 0], s3 * sc[n, 1])

                if task + step < tiles:
                    cute.arch.sync_threads()
                task += step

    @cute.kernel
    def reduce_128(
        self,
        partial: cute.Tensor,
        payload: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """One warp per 128 output columns: exact ascending split sum + vectorized FITQ srow."""
        from ._native import _kernel_rows

        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        n_blocks = Int32(self.n // 128)
        p_ptr = partial.iterator.toint()
        o_ptr = output.iterator.toint()
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        while task < rows * n_blocks:
            row = task // n_blocks
            col = (task % n_blocks) * Int32(128) + Int32(tid) * Int32(4)
            t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
            for split in cutlass.range_constexpr(self.splits):
                v0, v1, v2, v3 = ld_global_nc_v4_u32(row_base + Int64(split * self.n * 4))
                t0 = t0 + u32_as_f32(v0)
                t1 = t1 + u32_as_f32(v1)
                t2 = t2 + u32_as_f32(v2)
                t3 = t3 + u32_as_f32(v3)
            sr01, sr23 = ld_global_nc_v2_u32(srow_ptr + col.to(Int64) * Int64(2))
            rs0, rs1 = f16x2_to_f32x2(sr01)
            rs2, rs3 = f16x2_to_f32x2(sr23)
            out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
            if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                st_global_v4_f32(out_addr, t0 * rs0, t1 * rs1, t2 * rs2, t3 * rs3)
            else:
                st_global_v4_f32(
                    out_addr,
                    t0 * (rs0 * unit),
                    t1 * (rs1 * unit),
                    t2 * (rs2 * unit),
                    t3 * (rs3 * unit),
                )
            task += step

    @cute.kernel
    def reduce_512(
        self,
        partial: cute.Tensor,
        payload: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Four warps per 512 output columns: exact ascending split sum + vectorized FITQ srow."""
        from ._native import _kernel_rows

        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        n_blocks = Int32(self.n // 512)
        p_ptr = partial.iterator.toint()
        o_ptr = output.iterator.toint()
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        while task < rows * n_blocks:
            row = task // n_blocks
            col = (task % n_blocks) * Int32(512) + Int32(tid) * Int32(4)
            t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
            for split in cutlass.range_constexpr(self.splits):
                v0, v1, v2, v3 = ld_global_nc_v4_u32(row_base + Int64(split * self.n * 4))
                t0 = t0 + u32_as_f32(v0)
                t1 = t1 + u32_as_f32(v1)
                t2 = t2 + u32_as_f32(v2)
                t3 = t3 + u32_as_f32(v3)
            sr01, sr23 = ld_global_nc_v2_u32(srow_ptr + col.to(Int64) * Int64(2))
            rs0, rs1 = f16x2_to_f32x2(sr01)
            rs2, rs3 = f16x2_to_f32x2(sr23)
            out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
            if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                st_global_v4_f32(out_addr, t0 * rs0, t1 * rs1, t2 * rs2, t3 * rs3)
            else:
                st_global_v4_f32(
                    out_addr,
                    t0 * (rs0 * unit),
                    t1 * (rs1 * unit),
                    t2 * (rs2 * unit),
                    t3 * (rs3 * unit),
                )
            task += step

    @cute.jit
    def launch_reduce(
        self,
        partial: cute.Tensor,
        payload: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        blocks_128 = rows * Int32(self.n // 128)
        if cutlass.const_expr(self.n % 512 == 0):
            if blocks_128 <= cta_limit:
                self.reduce_128(partial, payload, output, rows, live_rows_ptr).launch(
                    grid=(blocks_128, 1, 1), block=(32, 1, 1), stream=stream
                )
            else:
                blocks_512 = rows * Int32(self.n // 512)
                self.reduce_512(partial, payload, output, rows, live_rows_ptr).launch(
                    grid=(min(blocks_512, cta_limit), 1, 1), block=(128, 1, 1), stream=stream
                )
        else:
            self.reduce_128(partial, payload, output, rows, live_rows_ptr).launch(
                grid=(min(blocks_128, cta_limit), 1, 1), block=(32, 1, 1), stream=stream
            )

    @cute.jit
    def _launch_bucket(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        partial: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        active: cutlass.Constexpr,
        route: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(route[0] == "smem4"):
            tiles = Int32((self.n // 64) * self.splits)
            min_bmp = 2
            self.multiply_smem64(
                inputs, payload, scales, partial, output, rows, rotation_id, active, live_rows_ptr
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(128, 1, 1),
                min_blocks_per_mp=min_bmp,
                stream=stream,
            )
            if cutlass.const_expr(self.splits > 1):
                self.launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)
        elif cutlass.const_expr(route[0] == "opt"):
            fuse, b_sub = route[1], route[2]
            n_tiles = self.n // 16
            tiles = Int32(n_tiles) if cutlass.const_expr(fuse) else Int32(n_tiles * self.splits)
            warps = (self.splits if fuse else 1) * b_sub
            if cutlass.const_expr(active == 0):
                min_bmp = 2 if warps <= 4 else 1
                self.multiply_narrow(
                    inputs, payload, scales, partial, output, rows, rotation_id, fuse, b_sub, live_rows_ptr
                ).launch(
                    grid=(min(tiles, cta_limit), 1, 1),
                    block=(32 * warps, 1, 1),
                    min_blocks_per_mp=min_bmp,
                    stream=stream,
                )
            else:
                blocks_per_sub = 8 // b_sub
                n_groups = self.splits if fuse else 1
                smem_slots = (n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0) + (
                    (self.splits - 1) if (fuse and self.splits > 1) else 0
                )
                smem_bytes = smem_slots * active * 1024
                min_bmp = 2 if (warps <= 4 and smem_bytes <= 32 * 1024) else 1
                self.multiply_wide(
                    inputs, payload, scales, partial, output, rows, rotation_id, active, fuse, b_sub, live_rows_ptr
                ).launch(
                    grid=(min(tiles, cta_limit), 1, 1),
                    block=(32 * warps, 1, 1),
                    min_blocks_per_mp=min_bmp,
                    stream=stream,
                )
            if cutlass.const_expr((not fuse) and self.splits > 1):
                self.launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        partial: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(self.splits == 2 and self.n >= 8192 and self.routes[0] == self.routes[1]):
            if rows <= Int32(16):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    1, self.routes[1], live_rows_ptr,
                )
            elif rows <= Int32(32):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    2, self.routes[2], live_rows_ptr,
                )
            elif rows <= Int32(48):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    3, self.routes[3], live_rows_ptr,
                )
            else:
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    4, self.routes[4], live_rows_ptr,
                )
        else:
            if rows <= Int32(8):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    0, self.routes[0], live_rows_ptr,
                )
            elif rows <= Int32(16):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    1, self.routes[1], live_rows_ptr,
                )
            elif rows <= Int32(32):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    2, self.routes[2], live_rows_ptr,
                )
            elif rows <= Int32(48):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    3, self.routes[3], live_rows_ptr,
                )
            else:
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    4, self.routes[4], live_rows_ptr,
                )
