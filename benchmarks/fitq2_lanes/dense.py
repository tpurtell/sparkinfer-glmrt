"""Dense A16 decode GEMV microkernels: today's ``FitqDecode`` hot loops with only the feed swapped (#1036).

``multiply_narrow`` (rows 1..8: direct activation loads, in-CTA fused split-K) and ``multiply_smem64`` (rows 16..64:
SMEM-staged activations, N64 per CTA, partial + reduce) are copied from ``b12x/gemm/trellis_linear/_fitq_decode.py``
line for line. Variant hooks, nothing else:

- weight words: :func:`frag.lane_word_offsets` per variant (same ``ld.global.nc.L2::cache_hint`` loads, same 8-tile
  K128 prefetch);
- decode: :func:`frag.lane_fragments` (``mc`` = today's primitive);
- activations (``c`` only): one 8-byte load of inputs ``4c..4c+3`` per row (``narrow``), or two ``ld.shared.v2``
  per M16 block in place of four ``ld.shared.u32`` (``smem64``; the SMEM row pad is a variant knob);
- epilogue (``c`` only): outputs ``4c..4c+3`` per lane, one 16-byte store per row.

The reduce kernels, the route table and the launch geometry are inherited unchanged.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_u32,
    ld_shared_v2_u32,
    shared_ptr_to_u32,
    st_global_v2_f32,
    st_global_v4_f32,
    st_shared_v4_u32,
    u32_as_f32,
    weight_stream_policy,
)
from b12x.gemm.trellis_linear._fitq import FITQ_PLAIN8
from b12x.gemm.trellis_linear._fitq_decode import FitqDecode, _ld_l2_u32_off_pf
from b12x.gemm.trellis_linear._fitq_srow import load_srow_pair, load_srow_quad
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from . import frag

DENSE_BITS = {"fq4": 4, "fq6": 6, "plain8": 8}


@dsl_user_op
def _ld_l2_v4_off(base_ptr: Int64, offset: int, policy, *, loc=None, ip=None):
    """16-byte ``ld.global.nc`` with the weight-stream L2 policy (the ``c_il`` fq4 lane load)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Int64(policy).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.L2::cache_hint.v4.u32 {{$0, $1, $2, $3}}, [$4 + {int(offset)}], $5;",
        "=r,=r,=r,=r,l,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


class LaneDecode(FitqDecode):
    """``FitqDecode`` with a pluggable lane feed (``variant`` in ``frag.VARIANTS``)."""

    def __init__(self, k: int, n: int, kind: str, variant: str, *, smem_pad: int = 1):
        if kind not in DENSE_BITS:
            raise ValueError(f"dense decode runs fq4, fq6 and plain8, not {kind}")
        splits = max(1, k // 1024)
        super().__init__({
            "input_features": k, "output_features": n, "bits": DENSE_BITS[kind],
            "codebook": frag.MC_KIND[kind], "input_dtype": "bf16", "splits": splits, "sharded_side": 1,
            "fitq_srow_bytes": 4,
        })
        self.kind = kind
        self.variant = variant
        self.is_c = variant in ("c", "c_il")  # option C activations and epilogue
        self.smem_pad = smem_pad
        self.n_words = frag.lane_word_count(variant, kind)

    def bucket(self, rows: int):
        """(active, route) the inherited ``__call__`` would pick for ``rows`` (splits != 2 or N < 8192 path)."""
        if rows <= 8:
            return 0, self.routes[0]
        index = 1 if rows <= 16 else 2 if rows <= 32 else 3 if rows <= 48 else 4
        return index, self.routes[index]

    # --------------------------------------------------------------------------------------------- feed hooks
    def _lane_bases(self, payload_ptr: Int64, lane: Int32):
        return [payload_ptr + off.to(Int64) for off, _ in frag.lane_word_offsets(self.variant, self.kind, lane)]

    def _load_words(self, bases, byte_off: cutlass.Constexpr, policy):
        from b12x.gemm.trellis_linear._native import _ld_l2_v2_off_pf

        words = []
        for base, n in zip(bases, frag.lane_word_widths(self.variant, self.kind)):
            if cutlass.const_expr(n == 4):
                words += list(_ld_l2_v4_off(base, byte_off, policy))
            elif cutlass.const_expr(n == 2):
                w0, w1 = _ld_l2_v2_off_pf(base, byte_off, policy)
                words += [w0, w1]
            else:
                words.append(_ld_l2_u32_off_pf(base, byte_off, policy))
        return words

    # ---------------------------------------------------------------------------------- copied hot loops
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
        from b12x.gemm.trellis_linear._native import _kernel_rows, fma_rn_f32

        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)

        M = 16 * active
        M_PAD = M + (self.smem_pad if self.is_c else 1)
        load_iters = 2 * active
        guarantee_iters = 2 * (active - 1) if live_rows_ptr is None else 0
        prefetch_k16 = 8 if active <= 2 else 4

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._a_storage(M_PAD - 1))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)
        lg, lc = lane >> Int32(2), lane & Int32(3)
        sx_read_c = sx + ((lc >> Int32(1)) * Int32(M_PAD) + lg) * Int32(16) + (lc & Int32(1)) * Int32(8)

        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_bases = self._lane_bases(payload_ptr, lane)
        consts = frag.lane_consts(self.variant, self.kind, lane)
        policy = weight_stream_policy(Int32(1))

        n_tiles = self.n // 64
        tiles = Int32(n_tiles * self.splits)
        lane_r = lane >> Int32(2)

        if rows > Int32(0):
            while task < tiles:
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
                        kb_off = tile_kb.to(Int64) * Int64(self.tile_bytes)
                        w_kb = [b + kb_off for b in w_bases]

                        u_buf = cute.make_rmem_tensor((prefetch_k16, self.n_words), Uint32)
                        for ki in cutlass.range_constexpr(prefetch_k16):
                            ws = self._load_words(w_kb, ki * self.k16_byte_stride, policy)
                            for wi in cutlass.range_constexpr(self.n_words):
                                u_buf[ki, wi] = ws[wi]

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
                                    ws = self._load_words(w_kb, (k_base + ki) * self.k16_byte_stride, policy)
                                    for wi in cutlass.range_constexpr(self.n_words):
                                        u_buf[ki, wi] = ws[wi]
                            for ki in cutlass.range_constexpr(prefetch_k16):
                                k16 = k_base + ki
                                ws = [u_buf[ki, wi] for wi in range(self.n_words)]
                                b0, b1, b2, b3 = frag.lane_fragments(self.variant, self.kind, ws, consts, "bf16")
                                for mb in cutlass.range_constexpr(active):
                                    if cutlass.const_expr(self.is_c):
                                        a0, a2 = ld_shared_v2_u32(
                                            sx_read_c + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                        a1, a3 = ld_shared_v2_u32(
                                            sx_read_c + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                    else:
                                        a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                        a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                        a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                        a3 = ld_shared_u32(
                                            sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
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

                p_base = partial.iterator.toint()
                if cutlass.const_expr(self.is_c):
                    col_c = n16_global * Int32(16) + lc * Int32(4)
                    for mb in cutlass.range_constexpr(active):
                        row0 = lane_r + Int32(mb * 16)
                        row1 = row0 + Int32(8)
                        p_off = ((row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                                 + col_c.to(Int64)) * Int64(4)
                        p_addr = p_base + p_off
                        if row0 < rows:
                            st_global_v4_f32(p_addr, total[mb, 0, 0], total[mb, 1, 0], total[mb, 0, 1],
                                             total[mb, 1, 1])
                        if row1 < rows:
                            st_global_v4_f32(p_addr + Int64(8 * self.splits * self.n * 4), total[mb, 0, 2],
                                             total[mb, 1, 2], total[mb, 0, 3], total[mb, 1, 3])
                else:
                    col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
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
        """N16-per-CTA direct-L1 decode for rows <= 8 with in-CTA split-K + srow fusion (fused routes only)."""
        from b12x.gemm.trellis_linear._native import (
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
        n_groups = self.splits
        phase_a_slots = n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0
        phase_b_slots = self.splits - 1
        total_f32 = (phase_a_slots + phase_b_slots) * 128
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage(total_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_bases = self._lane_bases(payload_ptr, lane)
        consts = frag.lane_consts(self.variant, self.kind, lane)
        policy = weight_stream_policy(Int32(1))

        row0 = lane >> Int32(2)
        lc = lane & Int32(3)
        n_tiles = self.n // 16
        tiles = Int32(n_tiles)

        if rows > Int32(0):
            r0c = min(row0, rows - Int32(1))
            a_col = lc * Int32(4) if cutlass.const_expr(self.is_c) else lc * Int32(2)
            x0_row = x + (r0c.to(Int64) * Int64(self.k) + a_col.to(Int64)) * Int64(2)

            while task < tiles:
                n16_global = task
                split = split_local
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
                        kb_off = tile_kb.to(Int64) * Int64(self.tile_bytes)
                        w_kb = [b + kb_off for b in w_bases]

                        u_buf = cute.make_rmem_tensor((8, self.n_words), Uint32)
                        for k16 in cutlass.range_constexpr(8):
                            ws = self._load_words(w_kb, k16 * self.k16_byte_stride, policy)
                            for wi in cutlass.range_constexpr(self.n_words):
                                u_buf[k16, wi] = ws[wi]
                        for k16 in cutlass.range_constexpr(8):
                            if cutlass.const_expr(self.is_c):
                                a0, a2 = ld_global_nc_v2_u32(x0_kb + Int64(k16 * 32))
                            else:
                                a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                                a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            ws = [u_buf[k16, wi] for wi in range(self.n_words)]
                            b0, b1, b2, b3 = frag.lane_fragments(self.variant, self.kind, ws, consts, "bf16")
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
                            scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                            for n in cutlass.range_constexpr(2):
                                t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 512 + n * 256)
                                total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])

                if sub == Int32(0) and split_local > Int32(0):
                    pb_addr = smem_lane + Int32(phase_a_slots * 512) + (split_local - Int32(1)) * Int32(512)
                    for n in cutlass.range_constexpr(2):
                        st_shared_v2_f32_offset(pb_addr, n * 256, total[n, 0], total[n, 1])
                cute.arch.sync_threads()
                if sub == Int32(0) and split_local == Int32(0) and row0 < rows:
                    pb_base = smem_lane + Int32(phase_a_slots * 512)
                    srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                    unit = u32_as_f32(Uint32(self.output_unit_bits))
                    sums = cute.make_rmem_tensor((2, 2), Float32)
                    for n in cutlass.range_constexpr(2):
                        s0 = Float32(0.0) + total[n, 0]
                        s1 = Float32(0.0) + total[n, 1]
                        for sp in cutlass.range_constexpr(self.splits - 1):
                            p0, p1 = ld_shared_v2_f32_offset(pb_base, sp * 512 + n * 256)
                            s0 = s0 + p0
                            s1 = s1 + p1
                        sums[n, 0], sums[n, 1] = s0, s1
                    if cutlass.const_expr(self.is_c):
                        col = n16_global * Int32(16) + lc * Int32(4)
                        o_addr = output.iterator.toint() + (row0.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
                        rs = load_srow_quad(srow_ptr, col, self.fitq_srow_bytes)
                        if cutlass.const_expr(self.fitq != FITQ_PLAIN8):
                            rs = [r * unit for r in rs]
                        st_global_v4_f32(o_addr, sums[0, 0] * rs[0], sums[1, 0] * rs[1], sums[0, 1] * rs[2],
                                         sums[1, 1] * rs[3])
                    else:
                        col_base = n16_global * Int32(16) + lc * Int32(2)
                        o_addr = output.iterator.toint() + (
                            row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                        for n in cutlass.range_constexpr(2):
                            rs0, rs1 = load_srow_pair(srow_ptr, (col_base + Int32(n * 8)), self.fitq_srow_bytes)
                            sc0 = rs0 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs0 * unit
                            sc1 = rs1 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs1 * unit
                            st_global_v2_f32(o_addr + Int64(n * 32), sums[n, 0] * sc0, sums[n, 1] * sc1)

                if task + step < tiles:
                    cute.arch.sync_threads()
                task += step

    @cute.jit
    def run(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        partial: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        active: cutlass.Constexpr,
        route: cutlass.Constexpr,
    ):
        """One bucket, as ``_launch_bucket`` launches it (narrow routes must be fused)."""
        if cutlass.const_expr(route[0] == "opt" and (active != 0 or not route[1])):
            raise ValueError(f"route {route} at active {active} is not part of the microbench")
        self._launch_bucket(inputs, payload, scales, partial, output, rows, Int32(0), cta_limit, stream,
                            active, route, None)
