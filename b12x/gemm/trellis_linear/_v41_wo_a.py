"""Fused SM120 8-slice DeepSeek V4.1 ``wo_a`` (inverse RoPE + 8x 4096->1024 MUL1) decode engine.

100% CuTe DSL (zero Triton compute kernels). Self-contained module leaving all
frozen-base SM120 & SM121 programs 100% byte-identical.

Replaces the 41-launch base chain with:
- **``rows <= 16`` (1 launch)**: Inline non-mutating inverse RoPE + ``suh[g]`` + H128
  overlapped with coalesced weight prefetch (K5 1-SHFL v1, K4 32-lane, K3 12-lane v2)
  + direct single-FFMA MUL1->BF16 + BF16 MMA + lock-free deterministic binary-tree
  split-K reduction (``((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7))``) + fused output H128 +
  ``svh[g]`` + direct scatter (512 CTAs = 1 wave at 3 CTAs/SM).
- **``17 <= rows <= 64`` (2 launches, 100% bit-identical to 1-launch!)**:
  Launch 1 runs 8-warp/CTA ``wo_a_ingress_small`` ONCE per ``(row, slice_g, kb)``;
  Launch 2 runs **TMA-B warp-specialized ``decode_rot_m64_tma_s4``** (64 rows/CTA,
  2 CTAs/SM -> 256 CTAs = 1 single wave on 188 SMs, ZERO SHFLs via SMEM-direct
  ``mul1_words_to_bf16x2x4``, 1x DRAM weight reads, 8.39 MiB L2-resident ``partial``,
  exact same canonical 8-split binary reduction tree!).
- 100% Gate 2 bitwise invariance across ``rows = 1..64`` AND any ``cta_limit >= 1``.
- Strict 64-bit ``Int64`` pool-offset addressing and zero spills (``STACK=0, LOCAL=0, LDL/STL=0``).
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
    cp_async_bulk_g2s_mbar,
    f16x2_to_f32x2,
    ld_global_nc_v2_u32,
    ld_shared_u32,
    shared_ptr_to_u32,
    weight_stream_policy,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import _mbar_arrive_expect_tx
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad

from ._native import (
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait_ticks,
    add_rn_f32,
    ldmatrix_m8n8x4_b16_offset,
)
from ._sm120_a8 import _cp_async4_x4_nocommit
from ._v41_mul1_decode import (
    atom_global_acq_rel_add_u32,
    bar_sync_named,
    f32x2_to_bf16x2_rn,
    fence_acq_rel_gpu,
    inv_rope_suh_h128_quad_bf16,
    ld_global_cg_v4_f32,
    ld_global_nc_i64,
    ld_shared_u32_offset,
    mul1_gmem_decode_bf16,
    mul1_gmem_lane_params,
    mul1_gmem_load_tile,
    mul1_smem_lane_geom,
    mul1_smem_load_words,
    mul1_words_to_bf16x2x4,
    st_global_cg_v2_f32,
    st_global_cs_v2_u32,
    st_global_release_u32,
    st_shared_u32,
    st_shared_v2_u32,
)

# Conflict-free SMEM row stride for inline [16, 128] BF16 (68 u32 = 272 B)
_WO_A_SX_ROW_BYTES = 272
_WO_A_SLICES = 8
_WO_A_SLICE_K = 4096
_WO_A_SLICE_N = 1024
_WO_A_FULL_K = _WO_A_SLICES * _WO_A_SLICE_K  # 32768
_WO_A_FULL_N = _WO_A_SLICES * _WO_A_SLICE_N  # 8192
_WO_A_N128_TILES = _WO_A_FULL_N // 128       # 64 (8 slices x 8 N128/slice)
_WO_A_KB_TOTAL = _WO_A_SLICE_K // 128        # 32

# TMA-B 64x128 S4 layout (2 CTAs/SM, 128 prod + 128 cons = 256 threads, 3 K64 stages)
_TMA_S4_STAGES = 3
_TMA_S4_A_BYTES = 64 * 64 * 2  # 8192 B
_TMA_S4_PROD_THREADS = 128
_TMA_S4_CONS_THREADS = 128
_TMA_S4_PROD_REGS = 32
_TMA_S4_CONS_REGS = 224


def _tma_s4_layout(bits: int) -> tuple[int, int, int, int, int]:
    half_bytes = 32 * (32 * bits)  # 3072 / 4096 / 5120 B
    stage_bytes = _TMA_S4_A_BYTES + half_bytes
    bar_off = _TMA_S4_STAGES * stage_bytes
    flag_off = bar_off + 128
    smem_bytes = flag_off + 16
    return half_bytes, stage_bytes, bar_off, flag_off, smem_bytes


for _b in (3, 4, 5):
    _, _sb, _bo, _fo, _sm = _tma_s4_layout(_b)
    assert _sm <= 50688, f"wo_a TMA S4 K{_b} smem {_sm} > 50688 (2 CTAs/SM)"
    check_mbarriers_clear_of_data(
        f"V41 wo_a TMA S4 K{_b}",
        [("bars", _bo, _bo + 24 * _TMA_S4_STAGES)],
        [("ring", 0, _TMA_S4_STAGES * _sb), ("flag", _fo, _fo + 16)],
        total=_sm,
    )


class V41WoADecode:
    """Fused 8-slice ``wo_a`` decode (``rows = 1..64``) for MUL1 K3/K4/K5."""

    def __init__(self, bits: int, splits: int = 8):
        if bits not in (3, 4, 5):
            raise ValueError(f"V41WoADecode supports bits in (3, 4, 5), got {bits}")
        if splits != 8:
            raise ValueError(f"V41WoADecode v4 uses canonical 8-split binary tree, got splits={splits}")
        self.bits = int(bits)
        self.splits = 8
        self.kb_per_split = 4
        self.tile_bytes = 32 * self.bits
        self.k16_byte_stride = 8 * self.tile_bytes
        self.kb_byte_stride = 64 * self.tile_bytes
        self.unit_byte_stride = (_WO_A_SLICE_K // 16 * 8) * self.tile_bytes
        self.needs_u1 = self.bits in (3, 5)
        (
            self.half_bytes,
            self.tma_stage_bytes,
            self.tma_bar_off,
            self.tma_flag_off,
            self.tma_smem_bytes,
        ) = _tma_s4_layout(self.bits)

    def _smem_storage_inline(self, max_m: int):
        nbytes = max_m * _WO_A_SX_ROW_BYTES + 16

        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, nbytes], 128],
        }
        return cute.struct(Storage)

    def _smem_storage_tma(self):
        nbytes = self.tma_smem_bytes

        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, nbytes], 1024],
        }
        return cute.struct(Storage)

    # ------------------------------------------------------------------ #
    # Path 1: 1-Launch Inline inv-RoPE + suh + H128 Decode (m <= 16, S=8)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def decode_m16(
        self,
        x_p: cute.Pointer,
        freq_p: cute.Pointer,
        payload_ptrs_p: cute.Pointer,
        suh_ptrs_p: cute.Pointer,
        svh_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        partial_p: cute.Pointer,
        counter_p: cute.Pointer,
        rows: Int32,
    ):
        max_m = 16
        total_tasks = Int32(_WO_A_N128_TILES * 8)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage_inline(max_m))
        sx_base = shared_ptr_to_u32(storage.buf.data_ptr())

        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        cw = tid >> Int32(5)
        lane = tid & Int32(31)

        x_ptr = Int64(x_p.toint())
        freq_ptr = Int64(freq_p.toint())
        payload_ptrs = Int64(payload_ptrs_p.toint())
        suh_ptrs = Int64(suh_ptrs_p.toint())

        policy = weight_stream_policy(Int32(1))
        off0, pred, p0, p1, prev_lane, shift, flags = mul1_gmem_lane_params(lane, self.bits)

        sx_r0 = sx_base + (lane >> Int32(2)) * Int32(_WO_A_SX_ROW_BYTES) + (lane & Int32(3)) * Int32(4)
        sx_w_lane = sx_base + lane * Int32(8)

        while task < total_tasks:
            tile_id = task >> Int32(3)
            split_s = task & Int32(7)
            slice_g = tile_id >> Int32(3)
            nb = tile_id & Int32(7)

            payload_g = ld_global_nc_i64(payload_ptrs + slice_g.to(Int64) * Int64(8))
            suh_g = ld_global_nc_i64(suh_ptrs + slice_g.to(Int64) * Int64(8))

            kb_start = split_s * Int32(4)
            w_kb = (
                payload_g
                + nb.to(Int64) * Int64(self.unit_byte_stride)
                + kb_start.to(Int64) * Int64(self.kb_byte_stride)
                + cw.to(Int64) * Int64(self.tile_bytes)
                + off0.to(Int64)
            )

            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0.0))

            for kb_local in cutlass.range(4, unroll=1):
                kb = kb_start + kb_local

                # 1. Inline non-mutating inverse RoPE + suh[g] + H128 -> conflict-free SMEM sx.
                for rp in cutlass.range_constexpr(2):
                    r_idx = cw + Int32(rp * 8)
                    bf01 = Uint32(0)
                    bf23 = Uint32(0)
                    if r_idx < rows:
                        x_row = x_ptr + r_idx.to(Int64) * Int64(_WO_A_FULL_K * 2)
                        f_row = freq_ptr + r_idx.to(Int64) * Int64(64 * 4)
                        bf01, bf23 = inv_rope_suh_h128_quad_bf16(
                            x_row, f_row, suh_g, slice_g, kb, lane,
                        )
                    st_shared_v2_u32(sx_w_lane + r_idx * Int32(_WO_A_SX_ROW_BYTES), bf01, bf23)

                # 2. 4-tile ring-buffered prefetch before sync_threads() (0 spills at 3 CTAs/SM!)
                u0_buf = cute.make_rmem_tensor((4,), Uint32)
                if cutlass.const_expr(self.needs_u1):
                    u1_buf = cute.make_rmem_tensor((4,), Uint32)
                for k16 in cutlass.range_constexpr(4):
                    u0, u1 = mul1_gmem_load_tile(
                        w_kb, k16 * self.k16_byte_stride, policy, pred, self.bits,
                    )
                    u0_buf[k16] = u0
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf[k16] = u1

                cute.arch.sync_threads()

                # 3. Direct single-FFMA MUL1->BF16 decode + overlapped k16+4 prefetch + BF16 MMA.
                for k16 in cutlass.range_constexpr(8):
                    slot_k = k16 & 3
                    u1_val = u1_buf[slot_k] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                    b0, b1, b2, b3 = mul1_gmem_decode_bf16(
                        u0_buf[slot_k], u1_val, p0, p1, prev_lane, shift, flags, self.bits,
                    )
                    if cutlass.const_expr(k16 < 4):
                        nu0, nu1 = mul1_gmem_load_tile(
                            w_kb, (k16 + 4) * self.k16_byte_stride, policy, pred, self.bits,
                        )
                        u0_buf[slot_k] = nu0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[slot_k] = nu1
                    a0 = ld_shared_u32_offset(sx_r0, k16 * 32)
                    a2 = ld_shared_u32_offset(sx_r0, k16 * 32 + 16)
                    a1 = ld_shared_u32_offset(sx_r0, 8 * _WO_A_SX_ROW_BYTES + k16 * 32)
                    a3 = ld_shared_u32_offset(sx_r0, 8 * _WO_A_SX_ROW_BYTES + k16 * 32 + 16)
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        total[0, 0], total[0, 1], total[0, 2], total[0, 3],
                        a0, a1, a2, a3, b0, b1,
                    )
                    total[0, 0], total[0, 1], total[0, 2], total[0, 3] = d0, d1, d2, d3
                    e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                        total[1, 0], total[1, 1], total[1, 2], total[1, 3],
                        a0, a1, a2, a3, b2, b3,
                    )
                    total[1, 0], total[1, 1], total[1, 2], total[1, 3] = e0, e1, e2, e3

                w_kb = w_kb + Int64(self.kb_byte_stride)
                if kb_local < Int32(3):
                    cute.arch.sync_threads()

            # Store split partial to L2 (cg)
            flag_smem = sx_base + Int32(max_m * _WO_A_SX_ROW_BYTES)
            row_in_m16 = lane >> Int32(2)
            col_n0 = cw * Int32(16) + (lane & Int32(3)) * Int32(2)
            col_n1 = col_n0 + Int32(8)
            partial_ptr = Int64(partial_p.toint())
            counter_ptr = Int64(counter_p.toint())
            svh_ptrs = Int64(svh_ptrs_p.toint())
            out_ptr = Int64(out_p.toint())
            p_base = (
                partial_ptr
                + ((tile_id.to(Int64) * Int64(8) + split_s.to(Int64)) * rows.to(Int64)) * Int64(512)
            )
            if row_in_m16 < rows:
                p_r0 = p_base + row_in_m16.to(Int64) * Int64(512)
                st_global_cg_v2_f32(p_r0 + col_n0.to(Int64) * Int64(4), total[0, 0], total[0, 1])
                st_global_cg_v2_f32(p_r0 + col_n1.to(Int64) * Int64(4), total[1, 0], total[1, 1])
            r1 = row_in_m16 + Int32(8)
            if r1 < rows:
                p_r1 = p_base + r1.to(Int64) * Int64(512)
                st_global_cg_v2_f32(p_r1 + col_n0.to(Int64) * Int64(4), total[0, 2], total[0, 3])
                st_global_cg_v2_f32(p_r1 + col_n1.to(Int64) * Int64(4), total[1, 2], total[1, 3])

            cute.arch.sync_threads()
            if tid == Int32(0):
                fence_acq_rel_gpu()
                c_addr = counter_ptr + tile_id.to(Int64) * Int64(4)
                old = atom_global_acq_rel_add_u32(c_addr, Uint32(1))
                is_last = (old == Uint32(7)).to(Int32)
                if is_last != Int32(0):
                    st_global_release_u32(c_addr, Uint32(0))
                st_shared_u32(flag_smem, Uint32(is_last))
            cute.arch.sync_threads()

            if ld_shared_u32(flag_smem) != Uint32(0):
                svh_g = ld_global_nc_i64(svh_ptrs + slice_g.to(Int64) * Int64(8))
                sv_col = nb * Int32(128) + lane * Int32(4)
                sv01, sv23 = ld_global_nc_v2_u32(svh_g + sv_col.to(Int64) * Int64(2))
                sv0, sv1 = f16x2_to_f32x2(sv01)
                sv2, sv3 = f16x2_to_f32x2(sv23)

                out_col = slice_g * Int32(_WO_A_SLICE_N) + sv_col
                split_stride_b = rows.to(Int64) * Int64(512)
                tile_p_base = (
                    partial_ptr
                    + tile_id.to(Int64) * Int64(8) * split_stride_b
                    + (lane * Int32(4)).to(Int64) * Int64(4)
                )

                # Canonical binary tree: ((s0+s1)+(s2+s3)) + ((s4+s5)+(s6+s7))
                for rp in cutlass.range_constexpr(2):
                    r_idx = cw + Int32(rp * 8)
                    if r_idx < rows:
                        pr = tile_p_base + r_idx.to(Int64) * Int64(512)
                        s0_0, s0_1, s0_2, s0_3 = ld_global_cg_v4_f32(pr)
                        s1_0, s1_1, s1_2, s1_3 = ld_global_cg_v4_f32(pr + split_stride_b)
                        p0_0 = add_rn_f32(s0_0, s1_0)
                        p0_1 = add_rn_f32(s0_1, s1_1)
                        p0_2 = add_rn_f32(s0_2, s1_2)
                        p0_3 = add_rn_f32(s0_3, s1_3)

                        s2_0, s2_1, s2_2, s2_3 = ld_global_cg_v4_f32(pr + Int64(2) * split_stride_b)
                        s3_0, s3_1, s3_2, s3_3 = ld_global_cg_v4_f32(pr + Int64(3) * split_stride_b)
                        q03_0 = add_rn_f32(p0_0, add_rn_f32(s2_0, s3_0))
                        q03_1 = add_rn_f32(p0_1, add_rn_f32(s2_1, s3_1))
                        q03_2 = add_rn_f32(p0_2, add_rn_f32(s2_2, s3_2))
                        q03_3 = add_rn_f32(p0_3, add_rn_f32(s2_3, s3_3))

                        s4_0, s4_1, s4_2, s4_3 = ld_global_cg_v4_f32(pr + Int64(4) * split_stride_b)
                        s5_0, s5_1, s5_2, s5_3 = ld_global_cg_v4_f32(pr + Int64(5) * split_stride_b)
                        p2_0 = add_rn_f32(s4_0, s5_0)
                        p2_1 = add_rn_f32(s4_1, s5_1)
                        p2_2 = add_rn_f32(s4_2, s5_2)
                        p2_3 = add_rn_f32(s4_3, s5_3)

                        s6_0, s6_1, s6_2, s6_3 = ld_global_cg_v4_f32(pr + Int64(6) * split_stride_b)
                        s7_0, s7_1, s7_2, s7_3 = ld_global_cg_v4_f32(pr + Int64(7) * split_stride_b)
                        q47_0 = add_rn_f32(p2_0, add_rn_f32(s6_0, s7_0))
                        q47_1 = add_rn_f32(p2_1, add_rn_f32(s6_1, s7_1))
                        q47_2 = add_rn_f32(p2_2, add_rn_f32(s6_2, s7_2))
                        q47_3 = add_rn_f32(p2_3, add_rn_f32(s6_3, s7_3))

                        h0, h1, h2, h3 = _w4a8_had128_quad(
                            add_rn_f32(q03_0, q47_0), add_rn_f32(q03_1, q47_1),
                            add_rn_f32(q03_2, q47_2), add_rn_f32(q03_3, q47_3), lane,
                        )
                        o01 = f32x2_to_bf16x2_rn(_mul(h0, sv0), _mul(h1, sv1))
                        o23 = f32x2_to_bf16x2_rn(_mul(h2, sv2), _mul(h3, sv3))
                        st_global_cs_v2_u32(
                            out_ptr + (r_idx.to(Int64) * Int64(_WO_A_FULL_N) + out_col.to(Int64)) * Int64(2),
                            o01, o23,
                        )

            if task + step < total_tasks:
                cute.arch.sync_threads()
            task += step

    # ------------------------------------------------------------------ #
    # Path 2: TMA-B Warp-Specialized 64x128 S4 Decode (17 <= m <= 64)
    #         256 CTAs = 1 wave at 2 CTAs/SM, 0 SHFLs, 1x weights,
    #         8.39 MiB L2 partial, 100% bit-exact binary tree!
    # ------------------------------------------------------------------ #

    @cute.kernel
    def decode_rot_m64_tma_s4(
        self,
        rot_p: cute.Pointer,
        payload_ptrs_p: cute.Pointer,
        svh_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        partial_p: cute.Pointer,
        counter_p: cute.Pointer,
        rows: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage_tma())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(self.tma_bar_off)
        bar_b_full = bar_a_full + Int32(8 * _TMA_S4_STAGES)
        bar_empty = bar_b_full + Int32(8 * _TMA_S4_STAGES)
        flag_smem = ring + Int32(self.tma_flag_off)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_TMA_S4_STAGES):
                _mbar_init(bar_a_full + Int32(8 * s), Int32(_TMA_S4_PROD_THREADS))
                _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_TMA_S4_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        total_tasks = Int32(_WO_A_N128_TILES * 4)  # 256 CTAs = 1 wave at 2 CTAs/SM!
        rows_i64 = rows.to(Int64)

        if tid >= Int32(_TMA_S4_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_TMA_S4_PROD_REGS)
            rot_ptr = Int64(rot_p.toint())
            payload_ptrs = Int64(payload_ptrs_p.toint())
            ptid = tid - Int32(_TMA_S4_CONS_THREADS)
            r_p = ptid >> Int32(3)   # 0..15
            c_p = ptid & Int32(7)    # 0..7
            smem_a_local = ring + r_p * Int32(128) + (c_p ^ (r_p & Int32(7))) * Int32(16)
            row_bytes = Int64(4096 * 2)
            r16_b = row_bytes * Int64(16)
            r32_b = row_bytes * Int64(32)
            r48_b = row_bytes * Int64(48)
            sz0 = (r_p < rows).to(Int32) * Int32(16)
            sz1 = ((r_p + Int32(16)) < rows).to(Int32) * Int32(16)
            sz2 = ((r_p + Int32(32)) < rows).to(Int32) * Int32(16)
            sz3 = ((r_p + Int32(48)) < rows).to(Int32) * Int32(16)

            p_task = Int32(cute.arch.block_idx()[0])
            p_step = Int32(0)
            while p_task < total_tasks:
                tile_id = p_task >> Int32(2)
                pair_p = p_task & Int32(3)
                slice_g = tile_id >> Int32(3)
                nb = tile_id & Int32(7)
                kb_start = pair_p * Int32(8)

                payload_g = ld_global_nc_i64(payload_ptrs + slice_g.to(Int64) * Int64(8))
                rot_slice = rot_ptr + slice_g.to(Int64) * rows_i64 * row_bytes
                x_base = (
                    rot_slice
                    + r_p.to(Int64) * row_bytes
                    + (kb_start.to(Int64) * Int64(256))
                    + (c_p * Int32(16)).to(Int64)
                )
                w_base = (
                    payload_g
                    + nb.to(Int64) * Int64(self.unit_byte_stride)
                    + kb_start.to(Int64) * Int64(self.kb_byte_stride)
                )

                for kb_loc in cutlass.range(8, unroll=1):
                    for sub in cutlass.range_constexpr(2):
                        slot = p_step % Int32(_TMA_S4_STAGES)
                        par = ((p_step // Int32(_TMA_S4_STAGES)) & Int32(1)) ^ Int32(1)
                        _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                        s_off = slot * Int32(self.tma_stage_bytes)

                        if ptid == Int32(0):
                            bar_b = bar_b_full + slot * Int32(8)
                            _mbar_arrive_expect_tx(bar_b, Int32(self.half_bytes))
                            cp_async_bulk_g2s_mbar(
                                ring + s_off + Int32(_TMA_S4_A_BYTES),
                                w_base + Int64(sub * self.half_bytes),
                                Int32(self.half_bytes),
                                bar_b,
                            )
                        _cp_async4_x4_nocommit(
                            smem_a_local + s_off, 0,
                            x_base, x_base + r16_b, x_base + r32_b, x_base + r48_b,
                            sub * 128, sz0, sz1, sz2, sz3,
                        )
                        _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                        p_step += Int32(1)
                    x_base = x_base + Int64(256)
                    w_base = w_base + Int64(self.kb_byte_stride)
                p_task += step
        else:
            cute.arch.warpgroup_reg_alloc(_TMA_S4_CONS_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)  # 0..3 -> owns 2x N16 = N32 columns
            lrow = lane & Int32(15)
            lhalf = lane >> Int32(4)
            cons_a_k0 = lrow * Int32(128) + (lhalf ^ (lrow & Int32(7))) * Int32(16)
            cons_a_k1 = cons_a_k0 ^ Int32(32)
            cons_a_k2 = cons_a_k0 ^ Int32(64)
            cons_a_k3 = cons_a_k0 ^ Int32(96)
            t_off0 = (cw * Int32(2)) * Int32(self.tile_bytes)
            i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)

            pair_acc = cute.make_rmem_tensor((4, 4, 4), Float32)
            cur = cute.make_rmem_tensor((4, 4, 4), Float32)

            c_task = Int32(cute.arch.block_idx()[0])
            c_step = Int32(0)
            while c_task < total_tasks:
                tile_id = c_task >> Int32(2)
                pair_p = c_task & Int32(3)
                slice_g = tile_id >> Int32(3)
                nb = tile_id & Int32(7)

                # Two canonical 4-kb splits (s_{2p} and s_{2p+1}) summed via exact add_rn_f32!
                for sub_s in cutlass.range(2, unroll=1):
                    cur.fill(Float32(0.0))
                    for kb_in_s in cutlass.range(4, unroll=1):
                        for sub in cutlass.range_constexpr(2):
                            slot = c_step % Int32(_TMA_S4_STAGES)
                            par = (c_step // Int32(_TMA_S4_STAGES)) & Int32(1)
                            _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                            _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

                            a_base = ring + slot * Int32(self.tma_stage_bytes)
                            bc = a_base + Int32(_TMA_S4_A_BYTES) + t_off0
                            ap0 = a_base + cons_a_k0
                            ap1 = a_base + cons_a_k1
                            ap2 = a_base + cons_a_k2
                            ap3 = a_base + cons_a_k3

                            # Software-pipelined k16=0..3: decode next k16 weights inside mb=1,2!
                            w0_lo, w0_mid, w0_hi = mul1_smem_load_words(bc, i_lo_b, i_mid_b, i_hi_b, self.bits)
                            b0, b1, b2, b3 = mul1_words_to_bf16x2x4(w0_lo, w0_mid, w0_hi, s2, self.bits)
                            w1_lo, w1_mid, w1_hi = mul1_smem_load_words(
                                bc + Int32(self.tile_bytes), i_lo_b, i_mid_b, i_hi_b, self.bits
                            )
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, 0)
                            c0, c1, c2, c3 = mul1_words_to_bf16x2x4(w1_lo, w1_mid, w1_hi, s2, self.bits)

                            for k16 in cutlass.range_constexpr(4):
                                cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (
                                    ap1 if cutlass.const_expr(k16 == 1) else (
                                        ap2 if cutlass.const_expr(k16 == 2) else ap3
                                    )
                                )
                                nxt_ap = ap1 if cutlass.const_expr(k16 == 0) else (
                                    ap2 if cutlass.const_expr(k16 == 1) else ap3
                                )
                                nb0 = nb1 = nb2 = nb3 = Uint32(0)
                                nc0 = nc1 = nc2 = nc3 = Uint32(0)

                                for mb in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(mb < 3):
                                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cur_ap, (mb + 1) * 2048)
                                    elif cutlass.const_expr(k16 < 3):
                                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(nxt_ap, 0)
                                    if cutlass.const_expr(k16 == 3 and mb == 2):
                                        _mbar_arrive(bar_empty + slot * Int32(8))

                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                        cur[mb, 0, 0], cur[mb, 0, 1], cur[mb, 0, 2], cur[mb, 0, 3],
                                        a0, a1, a2, a3, b0, b1,
                                    )
                                    cur[mb, 0, 0], cur[mb, 0, 1], cur[mb, 0, 2], cur[mb, 0, 3] = d0, d1, d2, d3
                                    e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                        cur[mb, 1, 0], cur[mb, 1, 1], cur[mb, 1, 2], cur[mb, 1, 3],
                                        a0, a1, a2, a3, b2, b3,
                                    )
                                    cur[mb, 1, 0], cur[mb, 1, 1], cur[mb, 1, 2], cur[mb, 1, 3] = e0, e1, e2, e3
                                    f0, f1, f2, f3 = bf16_mma_m16n8k16_f32(
                                        cur[mb, 2, 0], cur[mb, 2, 1], cur[mb, 2, 2], cur[mb, 2, 3],
                                        a0, a1, a2, a3, c0, c1,
                                    )
                                    cur[mb, 2, 0], cur[mb, 2, 1], cur[mb, 2, 2], cur[mb, 2, 3] = f0, f1, f2, f3
                                    g0, g1, g2, g3 = bf16_mma_m16n8k16_f32(
                                        cur[mb, 3, 0], cur[mb, 3, 1], cur[mb, 3, 2], cur[mb, 3, 3],
                                        a0, a1, a2, a3, c2, c3,
                                    )
                                    cur[mb, 3, 0], cur[mb, 3, 1], cur[mb, 3, 2], cur[mb, 3, 3] = g0, g1, g2, g3

                                    if cutlass.const_expr(k16 < 3 and mb == 1):
                                        nw0_lo, nw0_mid, nw0_hi = mul1_smem_load_words(
                                            bc + Int32((k16 + 1) * self.k16_byte_stride),
                                            i_lo_b, i_mid_b, i_hi_b, self.bits,
                                        )
                                        nb0, nb1, nb2, nb3 = mul1_words_to_bf16x2x4(
                                            nw0_lo, nw0_mid, nw0_hi, s2, self.bits
                                        )
                                    elif cutlass.const_expr(k16 < 3 and mb == 2):
                                        nw1_lo, nw1_mid, nw1_hi = mul1_smem_load_words(
                                            bc + Int32((k16 + 1) * self.k16_byte_stride + self.tile_bytes),
                                            i_lo_b, i_mid_b, i_hi_b, self.bits,
                                        )
                                        nc0, nc1, nc2, nc3 = mul1_words_to_bf16x2x4(
                                            nw1_lo, nw1_mid, nw1_hi, s2, self.bits
                                        )
                                    if cutlass.const_expr(mb < 3 or k16 < 3):
                                        a0, a1, a2, a3 = na0, na1, na2, na3
                                if cutlass.const_expr(k16 < 3):
                                    b0, b1, b2, b3 = nb0, nb1, nb2, nb3
                                    c0, c1, c2, c3 = nc0, nc1, nc2, nc3

                            c_step += Int32(1)

                    if sub_s == Int32(0):
                        for mb in cutlass.range_constexpr(4):
                            for ni in cutlass.range_constexpr(4):
                                for ri in cutlass.range_constexpr(4):
                                    pair_acc[mb, ni, ri] = cur[mb, ni, ri]
                    else:
                        for mb in cutlass.range_constexpr(4):
                            for ni in cutlass.range_constexpr(4):
                                for ri in cutlass.range_constexpr(4):
                                    pair_acc[mb, ni, ri] = add_rn_f32(pair_acc[mb, ni, ri], cur[mb, ni, ri])

                # Store pair partial p0..p3 into L2 (8.39 MiB total across all 64 tiles x 4 pairs x 64 rows!)
                svh_ptrs = Int64(svh_ptrs_p.toint())
                out_ptr = Int64(out_p.toint())
                partial_ptr = Int64(partial_p.toint())
                counter_ptr = Int64(counter_p.toint())
                row_lane = lane >> Int32(2)
                col_n0_b = (cw * Int32(32) + (lane & Int32(3)) * Int32(2)) * Int32(4)
                split_stride_b = rows_i64 * Int64(512)
                p_base = partial_ptr + (tile_id.to(Int64) * Int64(4) + pair_p.to(Int64)) * split_stride_b
                for mb in cutlass.range_constexpr(4):
                    r0 = Int32(mb * 16) + row_lane
                    r1 = r0 + Int32(8)
                    if r0 < rows:
                        p_r0 = p_base + r0.to(Int64) * Int64(512) + col_n0_b.to(Int64)
                        st_global_cg_v2_f32(p_r0, pair_acc[mb, 0, 0], pair_acc[mb, 0, 1])
                        st_global_cg_v2_f32(p_r0 + Int64(32), pair_acc[mb, 1, 0], pair_acc[mb, 1, 1])
                        st_global_cg_v2_f32(p_r0 + Int64(64), pair_acc[mb, 2, 0], pair_acc[mb, 2, 1])
                        st_global_cg_v2_f32(p_r0 + Int64(96), pair_acc[mb, 3, 0], pair_acc[mb, 3, 1])
                    if r1 < rows:
                        p_r1 = p_base + r1.to(Int64) * Int64(512) + col_n0_b.to(Int64)
                        st_global_cg_v2_f32(p_r1, pair_acc[mb, 0, 2], pair_acc[mb, 0, 3])
                        st_global_cg_v2_f32(p_r1 + Int64(32), pair_acc[mb, 1, 2], pair_acc[mb, 1, 3])
                        st_global_cg_v2_f32(p_r1 + Int64(64), pair_acc[mb, 2, 2], pair_acc[mb, 2, 3])
                        st_global_cg_v2_f32(p_r1 + Int64(96), pair_acc[mb, 3, 2], pair_acc[mb, 3, 3])

                bar_sync_named(1, _TMA_S4_CONS_THREADS)
                if tid == Int32(0):
                    fence_acq_rel_gpu()
                    c_addr = counter_ptr + tile_id.to(Int64) * Int64(4)
                    old = atom_global_acq_rel_add_u32(c_addr, Uint32(1))
                    is_last = (old == Uint32(3)).to(Int32)
                    if is_last != Int32(0):
                        st_global_release_u32(c_addr, Uint32(0))
                    st_shared_u32(flag_smem, Uint32(is_last))
                bar_sync_named(1, _TMA_S4_CONS_THREADS)

                if ld_shared_u32(flag_smem) != Uint32(0):
                    svh_g = ld_global_nc_i64(svh_ptrs + slice_g.to(Int64) * Int64(8))
                    sv_col = nb * Int32(128) + lane * Int32(4)
                    sv01, sv23 = ld_global_nc_v2_u32(svh_g + sv_col.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)

                    out_col = slice_g * Int32(_WO_A_SLICE_N) + sv_col
                    tile_p_base = (
                        partial_ptr
                        + tile_id.to(Int64) * Int64(4) * split_stride_b
                        + (lane * Int32(16)).to(Int64)
                    )
                    for rp in cutlass.range(16, unroll=1):
                        r_idx = cw + rp * Int32(4)
                        if r_idx < rows:
                            pr = tile_p_base + r_idx.to(Int64) * Int64(512)
                            p0_0, p0_1, p0_2, p0_3 = ld_global_cg_v4_f32(pr)
                            p1_0, p1_1, p1_2, p1_3 = ld_global_cg_v4_f32(pr + split_stride_b)
                            p2_0, p2_1, p2_2, p2_3 = ld_global_cg_v4_f32(pr + Int64(2) * split_stride_b)
                            p3_0, p3_1, p3_2, p3_3 = ld_global_cg_v4_f32(pr + Int64(3) * split_stride_b)
                            q03_0 = add_rn_f32(p0_0, p1_0)
                            q03_1 = add_rn_f32(p0_1, p1_1)
                            q03_2 = add_rn_f32(p0_2, p1_2)
                            q03_3 = add_rn_f32(p0_3, p1_3)
                            q47_0 = add_rn_f32(p2_0, p3_0)
                            q47_1 = add_rn_f32(p2_1, p3_1)
                            q47_2 = add_rn_f32(p2_2, p3_2)
                            q47_3 = add_rn_f32(p2_3, p3_3)
                            h0, h1, h2, h3 = _w4a8_had128_quad(
                                add_rn_f32(q03_0, q47_0), add_rn_f32(q03_1, q47_1),
                                add_rn_f32(q03_2, q47_2), add_rn_f32(q03_3, q47_3), lane,
                            )
                            o01 = f32x2_to_bf16x2_rn(_mul(h0, sv0), _mul(h1, sv1))
                            o23 = f32x2_to_bf16x2_rn(_mul(h2, sv2), _mul(h3, sv3))
                            st_global_cs_v2_u32(
                                out_ptr + (r_idx.to(Int64) * Int64(_WO_A_FULL_N) + out_col.to(Int64)) * Int64(2),
                                o01, o23,
                            )
                bar_sync_named(1, _TMA_S4_CONS_THREADS)
                c_task += step

    @cute.kernel
    def wo_a_ingress_small(
        self, x_p: cute.Pointer, freq_p: cute.Pointer, suh_ptrs_p: cute.Pointer,
        rot_p: cute.Pointer, rows: Int32,
    ):
        """High-occupancy 8-warp/CTA inline inverse RoPE + suh[g] + H128 -> rot[8, rows, 4096]."""
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        x_ptr = Int64(x_p.toint())
        freq_ptr = Int64(freq_p.toint())
        suh_ptrs = Int64(suh_ptrs_p.toint())
        rot_ptr = Int64(rot_p.toint())
        rows_i64 = rows.to(Int64)
        total_tasks = rows * Int32(32)

        while task < total_tasks:
            chunk = task & Int32(31)
            row = task >> Int32(5)
            slice_g = chunk >> Int32(2)
            kb = (chunk & Int32(3)) * Int32(8) + warp

            suh_g = ld_global_nc_i64(suh_ptrs + slice_g.to(Int64) * Int64(8))
            x_row = x_ptr + row.to(Int64) * Int64(32768 * 2)
            f_row = freq_ptr + row.to(Int64) * Int64(64 * 4)
            bf01, bf23 = inv_rope_suh_h128_quad_bf16(x_row, f_row, suh_g, slice_g, kb, lane)

            col_in_slice = kb * Int32(128) + lane * Int32(4)
            dst_off = (
                (slice_g.to(Int64) * rows_i64 + row.to(Int64)) * Int64(4096) + col_in_slice.to(Int64)
            ) * Int64(2)
            st_global_cs_v2_u32(rot_ptr + dst_off, bf01, bf23)
            task += step

    @cute.jit
    def __call__(
        self,
        x_p: cute.Pointer,
        freq_p: cute.Pointer,
        payload_ptrs_p: cute.Pointer,
        suh_ptrs_p: cute.Pointer,
        svh_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        rot_p: cute.Pointer,
        partial_p: cute.Pointer,
        counter_p: cute.Pointer,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            if rows <= Int32(16):
                grid_x = min(Int32(_WO_A_N128_TILES * 8), cta_limit)
                if grid_x < Int32(1):
                    grid_x = Int32(1)
                self.decode_m16(
                    x_p, freq_p, payload_ptrs_p, suh_ptrs_p, svh_ptrs_p,
                    out_p, partial_p, counter_p, rows,
                ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), min_blocks_per_mp=3, stream=stream)
            else:
                ing_grid = min(rows * Int32(32), cta_limit)
                if ing_grid < Int32(1):
                    ing_grid = Int32(1)
                self.wo_a_ingress_small(x_p, freq_p, suh_ptrs_p, rot_p, rows).launch(
                    grid=(ing_grid, 1, 1), block=(256, 1, 1), stream=stream,
                )
                rot_grid = min(Int32(_WO_A_N128_TILES * 4), cta_limit)
                if rot_grid < Int32(1):
                    rot_grid = Int32(1)
                self.decode_rot_m64_tma_s4(
                    rot_p, payload_ptrs_p, svh_ptrs_p, out_p, partial_p, counter_p, rows,
                ).launch(grid=(rot_grid, 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)


def compile_v41_wo_a_decode_aot(bits: int, splits: int = 8):
    """Compile fused 8-slice ``wo_a`` decode AOT program for MUL1 K=3, 4, or 5."""
    return compile_program(
        V41WoADecode(bits=bits, splits=splits),
        name=f"v41_wo_a_decode_k{bits}_s{splits}",
        operands=(
            Operand("x", torch.bfloat16, "[rows,32768]"),
            Operand("frequencies", torch.float32, "[rows,64]"),
            Operand("payload_ptrs", torch.int64, "[8]", align=8),
            Operand("suh_ptrs", torch.int64, "[8]", align=8),
            Operand("svh_ptrs", torch.int64, "[8]", align=8),
            Operand("output", torch.bfloat16, "[rows,8192]", "out"),
            Operand("rot", torch.bfloat16, "[8,rows,4096]", "scratch"),
            Operand("partial", torch.float32, "[64,4,64,128]", "scratch"),
            Operand("counter", torch.int32, "[64]", "scratch", align=4),
        ),
        scalars=(Scalar("rows"), Scalar("cta_limit")),
        key=("v41_wo_a_decode_v4", int(bits), int(splits)),
        geometry={"bits": int(bits), "splits": int(splits), "slices": 8, "slice_k": 4096, "slice_n": 1024},
        version=4,
    )
