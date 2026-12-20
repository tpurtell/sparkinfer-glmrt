"""Fused H128 ingress + K8 trellis decode + fused split-K/H128 egress kernels.

Eliminates standalone ``trellis_output`` launches, intermediate F32
``accumulator`` traffic, and ``input_block_scales`` setup/reads around
``NativeTrellisLinear`` K8 decode across all shared EXL3 families
(Hy4, Hy4-flash, GLM, GLM-flash, Kimi, Muse, ML4, Step-5, Inkling 2) for live
decode/verify rows ``1..=129`` (``TRELLIS_PARTIAL_ROWS``).

Execution pipeline inside one unified AOT program:
1. ``ingress_bf16`` (25 regs, zero ``input_block_scales``): vectorized
   ``BF16(H128(F32(x) * F32(suh)))`` written once into the tail of the caller's
   ``scratch`` buffer so every GEMM CTA reads L2-hot rotated BF16 with zero
   per-CTA H128 recomputation.
2. K8 decode multiply (zero ``input_block_scales`` loads):
   - Narrow/medium shapes (``(N/64)*splits <= 256`` at ``R <= 16``, and
     ``(N/64)*splits <= 96`` across all ``R = 1..129``): tiled N16-per-CTA K8
     decode with 4-way K128 parallelism (128 threads/CTA), keeping all SMs
     saturated even on narrow ``kv_a``/``rel``/``shared_down_tp2`` projections
     with zero ``R=8->12`` or ``R=16->24`` route cliffs.
   - Wide shapes: high-occupancy SMEM-staged N64/N128 K8 decode
     (M16/M32/[M48 for >=768 tiles]/M64), with split-ni N128 on vocabulary
     heads (``N > 65536``) to halve CTA count at M48/M64.
3. ``reduce_fused_egress`` (40 regs): ascending split-K F32 reduction fused
   directly with output ``BF16/F32(H128(acc) * F32(svh))`` in the same warp
   (or raw F32 when ``output_dtype == "raw_f32"`` for TP2 K-split side=2
   reduction prior to a single egress). Zero ``accumulator`` global write/read
   and zero standalone ``trellis_output`` launch.

``fitq_plain8`` decodes the integer codes ``u - 128`` (see ``_fitq``) and the
egress multiplies the reduced sum by ``fl32(fp32(srow) * unit)`` before the
output H128 (and before the raw F32 store), as the unfused ``scale_rows`` does.
Its native ``srow`` follows the tiles in ``payload`` (offset ``K * N``), and the
egress always runs, also for ``splits == 1`` raw F32.
FITQ 2.0 (#1030 option C): the plain8 tiles are staged in lane order (the lane
still reads its 8 bytes at ``8 * lane``); the ingress writes the rotated rows in
the A16 producer order (each 16-wide chunk in m16n8k16 logical k order, as
``trellis_input(fitq2_order=True)``, which a ``prerotated`` program reads); a
lane's accumulators are physical outputs ``4c .. 4c+3`` of each n16 tile
(n-half ``h`` column ``j`` = output ``2j + h``), stored as one quad.
MCG/MUL1 keep their natural order and column mapping.

Bitwise contract:
Every route ``1..=129`` preserves identical ``_mul`` + ``_w4a8_had128_quad`` +
``bf16_mma_m16n8k16_f32`` + ascending K128 ``fma_rn_f32(acc, 1.0, total)`` +
ascending split-K sum order, producing outputs 100% bit-identical across live
rows and bit-identical to the unfused 3-program chain.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils

from b12x._lib.live_rows import load_live_rows
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    f16x2_to_f32x2,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_f32,
    st_shared_v4_u32,
    u32_as_f32,
    weight_stream_policy,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad

from ._fitq_srow import load_srow_quad
from ._fitq import FITQ_BITS, FITQ_OUTPUT_UNIT_BITS, is_fitq


FUSED_DECODE_MAX_ROWS = 129


def fused_scratch_bytes(rows: int, k: int, n: int, *, prerotated: bool = False) -> int:
    """Single scratch extent: partial[rows, splits, N] F32 + rotated[rows, K] BF16, without the latter when another
    program rotated the rows."""
    splits = (k + 1023) // 1024
    # N % 128 == 0 => partial_bytes is a multiple of 512 B (16-byte aligned).
    return rows * splits * n * 4 + (0 if prerotated else rows * k * 2)


@dsl_user_op
def _pack_f32x2_to_bf16x2_rn(x0: Float32, x1: Float32, *, loc=None, ip=None) -> Uint32:
    """Round two F32 values to packed BF16x2 (RNE, matching scalar .to(BFloat16))."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x0).ir_value(loc=loc, ip=ip), Float32(x1).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class FusedK8TrellisDecode:
    """Fused H128-ingress + K8 decode + split-K/H128-egress engine (rows 1..=129)."""

    def __init__(self, g: dict):
        self.k = int(g["input_features"])
        self.n = int(g["output_features"])
        self.bits = int(g["bits"])
        self.mul1 = g["codebook"] == "mul1"
        # K8 decode selector: the fitq id, else the mul1 flag.
        self.fitq = g["codebook"] if is_fitq(g["codebook"]) else None
        self.codec = self.fitq or self.mul1
        if self.fitq is not None:
            if FITQ_BITS[self.fitq] != self.bits:
                raise ValueError(f"fused K8 decode has no {self.fitq} route")
            self.fitq_srow_bytes = g.get("fitq_srow_bytes", 2)
            self.row_scale_offset = self.k * self.n * self.bits // 8
            self.output_unit_bits = FITQ_OUTPUT_UNIT_BITS[self.fitq]
        # Epilogue columns per lane and n16 tile: FITQ 2.0 stores outputs 4c .. 4c+3, MCG/MUL1 2c, 2c+1 (+8).
        self.lane_cols = 4 if self.fitq is not None else 2
        self.input_units = int(g["sharded_side"]) == 2
        self.max_rows = int(g["max_rows"])
        self.splits = int(g["splits"])
        # Rows another program rotated (for every matrix that reads them): no ingress, the decode reads ``x``.
        self.prerotated = bool(g.get("prerotated_input", False))
        self.output_dtype = str(g["output_dtype"])
        self.raw_f32 = self.output_dtype == "raw_f32"
        # Keep direct_raw_f32 False for FITQ (CPU contract); use fitq_direct_raw_f32
        # to fuse row-scale multiplication into the splits==1 raw_f32 GEMM store.
        self.direct_raw_f32 = self.raw_f32 and self.splits == 1 and self.fitq is None
        self.fitq_direct_raw_f32 = self.raw_f32 and self.splits == 1 and self.fitq is not None
        self.out_bf16 = self.output_dtype == "bf16"
        self.n_tiles_64 = self.n // 64
        self.n_tiles_128 = self.n // 128

        # Narrow/medium shapes ((N/64)*splits <= 256): tiled N16-per-CTA with
        # b_sub=4 (128 threads/CTA) saturates all SMs at R <= 16 with zero R=8->12 cliff.
        self.use_n16_low = (self.n_tiles_64 * self.splits) <= 256
        # Very narrow shapes ((N/64)*splits <= 96, e.g. glmf_kv_a, hy4_kv_a_padded,
        # mla_kv_a_padded, step5_kv_tp2, inkling_rel_tp2, hy4_shared_down_tp2) keep
        # tiled N16-per-CTA across all R=1..129 to saturate all SMs and eliminate
        # R=16->24 cliffs.
        self.use_n16_all = (self.n_tiles_64 * self.splits) <= 96
        self.n16_b_sub = 4

        # N128-per-CTA (4 warps x N32) halves SMEM-A traffic for wide shapes at M16/M32
        # when N128*splits >= 384; M64 uses N64 (REG<=156) for body shapes and N128
        # split-ni for vocabulary heads (N > 65536) to halve CTA count.
        self.use_smem128_mid = (self.n_tiles_128 * self.splits) >= 384
        self.use_m48 = (self.n_tiles_64 * self.splits) >= 768
        self.is_vocab_head = self.n > 65536

    @property
    def exact_row_cap(self) -> int:
        return self.max_rows

    def _smem_f32_storage(self, num_f32: int):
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

    @cute.kernel
    def ingress_bf16(
        self,
        x: cute.Tensor,
        suh: cute.Tensor,
        scratch: cute.Tensor,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Vectorized H128(F32(x) * F32(suh)) -> BF16 into scratch tail (no block_scales)."""
        tid, _, _ = cute.arch.thread_idx()
        block_idx, _, _ = cute.arch.block_idx()
        grid_dim, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(block_idx) * Int32(4) + warp
        step = Int32(grid_dim) * Int32(4)

        k_blocks = Int32(self.k // 128)
        live_rows = load_live_rows(rows, live_rows_ptr)
        total_tasks = live_rows * k_blocks
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        rot_ptr = scratch.iterator.toint() + rows.to(Int64) * Int64(self.splits * self.n * 4)

        while task < total_tasks:
            row = task // k_blocks
            kb = task % k_blocks
            col = kb * Int32(128) + lane * Int32(4)
            row_off = (row.to(Int64) * Int64(self.k) + col.to(Int64)) * Int64(2)
            x01, x23 = ld_global_nc_v2_u32(x_ptr + row_off)
            sh01, sh23 = ld_global_nc_v2_u32(suh_ptr + col.to(Int64) * Int64(2))
            s0, s1 = f16x2_to_f32x2(sh01)
            s2, s3 = f16x2_to_f32x2(sh23)
            v0 = _mul(_bf16_lo(x01), s0)
            v1 = _mul(_bf16_hi(x01), s1)
            v2 = _mul(_bf16_lo(x23), s2)
            v3 = _mul(_bf16_hi(x23), s3)
            h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
            if cutlass.const_expr(self.fitq is not None):
                # FITQ 2.0 A16 producer order: inputs (4c, 4c+1) at chunk positions (2c, 2c+1), (4c+2, 4c+3) at
                # (8+2c, 9+2c), c = lane & 3.
                lo = rot_ptr + row_off - ((lane & Int32(3)) * Int32(4)).to(Int64)
                st_global_u32(lo, _pack_f32x2_to_bf16x2_rn(h0, h1))
                st_global_u32(lo + Int64(16), _pack_f32x2_to_bf16x2_rn(h2, h3))
            else:
                st_global_v2_u32(
                    rot_ptr + row_off,
                    _pack_f32x2_to_bf16x2_rn(h0, h1),
                    _pack_f32x2_to_bf16x2_rn(h2, h3),
                )
            task += step

    @cute.kernel
    def multiply_rot_n16_m16(
        self,
        payload: cute.Tensor,
        scratch: cute.Tensor,
        dst: cute.Tensor,
        rows: Int32,
        b_sub: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Tiled N16-per-CTA K8 decode (16-row groups) reading L2-hot rotated BF16 from scratch tail."""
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

        rot_ptr = scratch.iterator.toint()
        if cutlass.const_expr(not self.prerotated):
            rot_ptr = rot_ptr + rows.to(Int64) * Int64(self.splits * self.n * 4)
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
                # FITQ 2.0: the lane's outputs 4c .. 4c+3 (one quad per row); MCG/MUL1: pairs 2c, 2c+1 (+8).
                col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(self.lane_cols)
                p_off = (
                    (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                    + col_base.to(Int64)
                ) * Int64(4)
                p_addr = dst.iterator.toint() + p_off
                if cutlass.const_expr(self.fitq_direct_raw_f32):
                    srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
                    unit = u32_as_f32(Uint32(self.output_unit_bits))
                    s0, s1, s2, s3 = load_srow_quad(srow_ptr, col_base, self.fitq_srow_bytes)
                    s0, s1, s2, s3 = s0 * unit, s1 * unit, s2 * unit, s3 * unit
                    if row0 < live_rows:
                        st_global_v4_f32(
                            p_addr,
                            _mul(Float32(0.0) + total[0, 0], s0), _mul(Float32(0.0) + total[1, 0], s1),
                            _mul(Float32(0.0) + total[0, 1], s2), _mul(Float32(0.0) + total[1, 1], s3),
                        )
                    if row1 < live_rows:
                        st_global_v4_f32(
                            p_addr + Int64(8 * self.splits * self.n * 4),
                            _mul(Float32(0.0) + total[0, 2], s0), _mul(Float32(0.0) + total[1, 2], s1),
                            _mul(Float32(0.0) + total[0, 3], s2), _mul(Float32(0.0) + total[1, 3], s3),
                        )
                elif cutlass.const_expr(self.fitq is not None):
                    if row0 < live_rows:
                        st_global_v4_f32(p_addr, total[0, 0], total[1, 0], total[0, 1], total[1, 1])
                    if row1 < live_rows:
                        st_global_v4_f32(p_addr + Int64(8 * self.splits * self.n * 4),
                                         total[0, 2], total[1, 2], total[0, 3], total[1, 3])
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

    @cute.jit
    def _stage_smem_a(
        self,
        rot_ptr: Int64,
        sx_store: Int32,
        row_group_base: Int32,
        r_grp: Int32,
        k_col: Int32,
        live_rows: Int32,
        live_mb: Int32,
        load_iters: cutlass.Constexpr,
        guarantee_iters: cutlass.Constexpr,
        gate_mb: cutlass.Constexpr,
    ):
        for s in cutlass.range_constexpr(load_iters):
            if cutlass.const_expr(s < 2 or not gate_mb):
                row = row_group_base + r_grp + Int32(s * 8)
                v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if cutlass.const_expr(s < guarantee_iters):
                    v0, v1, v2, v3 = ld_global_nc_v4_u32(
                        rot_ptr + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                    )
                else:
                    if row < live_rows:
                        v0, v1, v2, v3 = ld_global_nc_v4_u32(
                            rot_ptr + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                        )
                st_shared_v4_u32(sx_store + Int32(s * 8 * 16), v0, v1, v2, v3)
            else:
                if Int32(s // 2) < live_mb:
                    row = row_group_base + r_grp + Int32(s * 8)
                    v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if row < live_rows:
                        v0, v1, v2, v3 = ld_global_nc_v4_u32(
                            rot_ptr + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                        )
                    st_shared_v4_u32(sx_store + Int32(s * 8 * 16), v0, v1, v2, v3)

    def _store_fitq_quad(self, addr, total, sc, mb, ni, v0):
        """FITQ 2.0 quad of n16 tile ``ni``, row half ``v0`` (0: row g, 2: row g+8): outputs ``4c .. 4c+3`` =
        ``(h0 v0, h1 v0, h0 v0+1, h1 v0+1)``, times the row scales in the direct raw F32 store."""
        t = (total[mb, 2 * ni, v0], total[mb, 2 * ni + 1, v0], total[mb, 2 * ni, v0 + 1], total[mb, 2 * ni + 1, v0 + 1])
        if self.fitq_direct_raw_f32:
            t = tuple(_mul(Float32(0.0) + t[i], sc[ni, i]) for i in range(4))
        st_global_v4_f32(addr, *t)

    @cute.kernel
    def multiply_rot_smem(
        self,
        payload: cute.Tensor,
        scratch: cute.Tensor,
        dst: cute.Tensor,
        rows: Int32,
        active: cutlass.Constexpr,
        n16_per_warp: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """High-occupancy SMEM-staged K8 decode reading L2-hot rotated BF16 from scratch tail."""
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

        rot_ptr = scratch.iterator.toint()
        if cutlass.const_expr(not self.prerotated):
            rot_ptr = rot_ptr + rows.to(Int64) * Int64(self.splits * self.n * 4)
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
                                # Hoist u0/u1 prefetch and acc inside each branch so nothing
                                # except total/w_kb/sx_read crosses the branch, keeping REG<=128.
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

            col_base = n16_base * Int32(16) + (lane & Int32(3)) * Int32(self.lane_cols)
            p_base = dst.iterator.toint()
            if cutlass.const_expr(self.fitq is not None):
                # FITQ 2.0: n16 tile ni (accumulators 2ni + h) -> outputs (n16_base + ni) * 16 + 4c .. +3, one quad.
                sc = None
                if cutlass.const_expr(self.fitq_direct_raw_f32):
                    sc = cute.make_rmem_tensor((n16_per_warp, 4), Float32)
                    srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
                    unit = u32_as_f32(Uint32(self.output_unit_bits))
                    for ni in cutlass.range_constexpr(n16_per_warp):
                        rs0, rs1, rs2, rs3 = load_srow_quad(srow_ptr, (col_base + Int32(ni * 16)), self.fitq_srow_bytes)
                        sc[ni, 0], sc[ni, 1], sc[ni, 2], sc[ni, 3] = rs0 * unit, rs1 * unit, rs2 * unit, rs3 * unit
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
                            for ni in cutlass.range_constexpr(n16_per_warp):
                                self._store_fitq_quad(p_addr + Int64(ni * 64), total, sc, mb, ni, 0)
                        if row1 < live_rows:
                            p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                            for ni in cutlass.range_constexpr(n16_per_warp):
                                self._store_fitq_quad(p_addr1 + Int64(ni * 64), total, sc, mb, ni, 2)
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
                                for ni in cutlass.range_constexpr(n16_per_warp):
                                    self._store_fitq_quad(p_addr + Int64(ni * 64), total, sc, mb, ni, 0)
                            if row1 < live_rows:
                                p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                                for ni in cutlass.range_constexpr(n16_per_warp):
                                    self._store_fitq_quad(p_addr1 + Int64(ni * 64), total, sc, mb, ni, 2)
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

    @cute.kernel
    def reduce_fused_egress(
        self,
        scratch: cute.Tensor,
        svh: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
        payload: cute.Tensor | None = None,
    ):
        """Ascending split-K F32 sum fused with output H128 * svh -> BF16/F32 (or raw F32).

        FITQ: ``payload`` carries the native row scales after the tiles.
        """
        tid, _, _ = cute.arch.thread_idx()
        block_idx, _, _ = cute.arch.block_idx()
        grid_dim, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(block_idx) * Int32(4) + warp
        step = Int32(grid_dim) * Int32(4)

        n_blocks = Int32(self.n // 128)
        live_rows = load_live_rows(rows, live_rows_ptr)
        total_tasks = live_rows * n_blocks
        p_ptr = scratch.iterator.toint()
        svh_ptr = svh.iterator.toint()
        o_ptr = output.iterator.toint()

        while task < total_tasks:
            row = task // n_blocks
            nb = task % n_blocks
            col = nb * Int32(128) + lane * Int32(4)
            t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
            for split in cutlass.range_constexpr(self.splits):
                v0, v1, v2, v3 = ld_global_nc_v4_u32(row_base + Int64(split * self.n * 4))
                t0 = t0 + u32_as_f32(v0)
                t1 = t1 + u32_as_f32(v1)
                t2 = t2 + u32_as_f32(v2)
                t3 = t3 + u32_as_f32(v3)
            if cutlass.const_expr(self.fitq is not None):
                srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
                rs0, rs1, rs2, rs3 = load_srow_quad(srow_ptr, col, self.fitq_srow_bytes)
                unit = u32_as_f32(Uint32(self.output_unit_bits))
                t0 = _mul(t0, rs0 * unit)
                t1 = _mul(t1, rs1 * unit)
                t2 = _mul(t2, rs2 * unit)
                t3 = _mul(t3, rs3 * unit)
            if cutlass.const_expr(self.raw_f32):
                out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
                st_global_v4_f32(out_addr, t0, t1, t2, t3)
            else:
                h0, h1, h2, h3 = _w4a8_had128_quad(t0, t1, t2, t3, lane)
                sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col.to(Int64) * Int64(2))
                s0, s1 = f16x2_to_f32x2(sv01)
                s2, s3 = f16x2_to_f32x2(sv23)
                h0, h1, h2, h3 = h0 * s0, h1 * s1, h2 * s2, h3 * s3
                if cutlass.const_expr(self.out_bf16):
                    out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(2)
                    st_global_v2_u32(
                        out_addr,
                        _pack_f32x2_to_bf16x2_rn(h0, h1),
                        _pack_f32x2_to_bf16x2_rn(h2, h3),
                    )
                else:
                    out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
                    st_global_v4_f32(out_addr, h0, h1, h2, h3)
            task += step

    @cute.jit
    def _launch_ingress(
        self,
        x: cute.Tensor,
        suh: cute.Tensor,
        scratch: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        total_tasks = rows * Int32(self.k // 128)
        self.ingress_bf16(x, suh, scratch, rows, live_rows_ptr).launch(
            grid=(min((total_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _launch_rot_smem(
        self,
        payload: cute.Tensor,
        scratch: cute.Tensor,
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
        self.multiply_rot_smem(
            payload, scratch, dst, rows, active, n16_per_warp, live_rows_ptr
        ).launch(
            grid=(min(tiles, cta_limit), 1, 1),
            block=(128, 1, 1),
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.jit
    def _launch_reduce(
        self,
        scratch: cute.Tensor,
        svh: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        payload: cute.Tensor | None = None,
    ):
        total_tasks = rows * Int32(self.n // 128)
        if cutlass.const_expr(self.fitq is None):
            self.reduce_fused_egress(scratch, svh, output, rows, live_rows_ptr).launch(
                grid=(min((total_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )
        else:
            self.reduce_fused_egress(scratch, svh, output, rows, live_rows_ptr, payload).launch(
                grid=(min((total_tasks + Int32(3)) // Int32(4), cta_limit), 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        payload: cute.Tensor,
        suh: cute.Tensor,
        svh: cute.Tensor,
        scratch: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            if cutlass.const_expr(self.prerotated):
                self._decode(x, payload, svh, scratch, output, rows, cta_limit, stream, live_rows_ptr)
            else:
                self._launch_ingress(x, suh, scratch, rows, cta_limit, stream, live_rows_ptr)
                self._decode(scratch, payload, svh, scratch, output, rows, cta_limit, stream, live_rows_ptr)

    @cute.jit
    def _decode(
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
        """The K8 decode and egress launches. ``rotated`` holds the rows the decode kernels read: ``scratch``, behind
        its partials, or with ``prerotated`` the rows of another program from their first byte."""
        dst = output if cutlass.const_expr(self.direct_raw_f32 or self.fitq_direct_raw_f32) else scratch
        n16_mid = 2 if self.use_smem128_mid else 1
        if cutlass.const_expr(self.use_n16_all):
            tiles = ((rows + Int32(15)) // Int32(16)) * Int32((self.n // 16) * self.splits)
            self.multiply_rot_n16_m16(payload, rotated, dst, rows, self.n16_b_sub, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(32 * self.n16_b_sub, 1, 1),
                min_blocks_per_mp=2,
                stream=stream,
            )
        elif rows <= Int32(16):
            if cutlass.const_expr(self.use_n16_low):
                tiles = Int32((self.n // 16) * self.splits)
                self.multiply_rot_n16_m16(payload, rotated, dst, rows, self.n16_b_sub, live_rows_ptr).launch(
                    grid=(min(tiles, cta_limit), 1, 1),
                    block=(32 * self.n16_b_sub, 1, 1),
                    min_blocks_per_mp=2,
                    stream=stream,
                )
            else:
                self._launch_rot_smem(payload, rotated, dst, rows, cta_limit, stream, 1, n16_mid, live_rows_ptr)
        elif rows <= Int32(32):
            self._launch_rot_smem(payload, rotated, dst, rows, cta_limit, stream, 2, n16_mid, live_rows_ptr)
        elif rows <= Int32(48):
            n16_hi = 2 if self.is_vocab_head else 1
            if cutlass.const_expr(self.use_m48):
                self._launch_rot_smem(payload, rotated, dst, rows, cta_limit, stream, 3, n16_hi, live_rows_ptr)
            else:
                self._launch_rot_smem(payload, rotated, dst, rows, cta_limit, stream, 4, 1, live_rows_ptr)
        else:
            n16_hi = 2 if self.is_vocab_head else 1
            self._launch_rot_smem(payload, rotated, dst, rows, cta_limit, stream, 4, n16_hi, live_rows_ptr)
        if cutlass.const_expr(self.fitq is not None):
            if cutlass.const_expr(not self.fitq_direct_raw_f32):
                self._launch_reduce(scratch, svh, output, rows, cta_limit, stream, live_rows_ptr, payload)
        elif cutlass.const_expr(not self.direct_raw_f32):
            self._launch_reduce(scratch, svh, output, rows, cta_limit, stream, live_rows_ptr)
