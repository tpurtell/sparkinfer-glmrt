"""Fused SM120 8-slice DeepSeek V4.1 ``wo_a`` (inverse RoPE + 8x 4096->1024 MUL1) decode engine (R2 Pass 3).

100% CuTe DSL (zero Triton compute kernels). Self-contained module leaving all
frozen-base SM120 & SM121 programs 100% byte-identical.

Replaces the 41-launch base chain across ``rows = 1..128`` (covering all decode
graph buckets ``1, 4, 8, 16, 32, 48, 64, 96, 128``) with 100% bit-exact Gate 2
invariance and strict row isolation (stale/NaN tail rows ``n..B`` never affect live rows):

- **``rows <= 16`` (1 launch): ``decode_m16_fast``**
  - 512 CTAs (64 N128 tiles x 8 canonical splits), 256 threads/CTA, ``<= 80`` regs
    (``min_blocks_per_mp=3`` -> 564 slots = **1 SINGLE WAVE** on 188 SMs!).
  - **Cycle-1 DRAM weight prefetch** issued BEFORE inline non-mutating inverse RoPE + ``suh[g]``
    + H128 so idle warps ``cw >= rows`` start DRAM loads on Cycle 5!
  - **Zero-barrier K-loop** + **cross-``kb`` weight prefetch** + **2-slot ping-pong ``sx[2]``**
    + **pre-decode SMEM A loads** (hides ``LDS`` behind MUL1 decode ALU) + ``rows <= 8`` half-skip.
- **``17 <= rows <= 128`` (2 launches total for ALL ``17..128``, 100% bit-identical to 1-launch!)**:
  - Launch 1: ``wo_a_ingress_fast`` — 8-warp/CTA column-first row-walking inverse RoPE + ``suh[g]``
    + H128 with hoisted ``suh``/``do_rope`` and **L2 write-back ``st.global.wb``** (keeps 4-8 MiB
    ``rot`` 100% L2-resident!).
  - Launch 2: **``decode_rot_m64_tma_s4_ws``** — ``BM=64, BN=128``, ``m_tiles = ceil(rows/64)``,
    ``total_tasks = m_tiles * 64 * 4`` (**256 CTAs at ``m=17..64`` = 1 SINGLE WAVE** at
    ``min_blocks_per_mp=2`` with 128 prod @ 40 regs + 128 cons @ 216 regs = ``32,768 == 256*128``!),
    reads 20 MiB weights from DRAM **EXACTLY ONCE**, 3-stage warp-specialized TMA-B + predicated
    ``cp.async`` A (40.1 KiB SMEM <= 50.7 KiB), L2-shared ``m_block``-inner task order, register-level
    canonical pair reduction (``8.39 MiB`` L2 partials — HALF of S8!), and exact canonical 8-split
    binary reduction tree!
- Strict 64-bit ``Int64`` pool-offset addressing and zero spills (``STACK=0, LOCAL=0, LDL/STL=0``).
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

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
    _mbar_init,
    _mbar_wait_ticks,
    add_rn_f32,
    ldmatrix_m8n8x4_b16_offset,
)
from ._v41_mul1_decode import (
    atom_global_acq_rel_add_u32,
    bar_sync_named,
    f32x2_to_bf16x2_rn,
    fence_acq_rel_gpu,
    inv_rope_suh_h128_quad_bf16,
    inv_rope_suh_h128_quad_bf16_hoisted,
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
    st_global_wb_v2_u32,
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

# Path 1: 1-launch zero-barrier ping-pong LDG decode (m <= 16, 256 threads, 3 CTAs/SM)
_M16_SX_SLOT_BYTES = 16 * _WO_A_SX_ROW_BYTES  # 4352 B (16B aligned)
_M16_SMEM_BYTES = 2 * _M16_SX_SLOT_BYTES + 16  # 8720 B (<< 33792 B!)

# Path 2: 1-wave 256-CTA warp-specialized TMA-B 64x128 S4 decode (17 <= m <= 128, 2 CTAs/SM!)
# CTA pool at min_blocks_per_mp=2, block=256 is 256 * 128 = 32,768 regs:
#   128 prod @ 32 regs + 128 cons @ 224 regs = 4,096 + 28,672 = 32,768 == 256 * 128!
_M64_STAGES = 3
_M64_A_BYTES = 64 * 64 * 2  # 8192 B
_M64_PROD_THREADS = 128
_M64_CONS_THREADS = 128
_M64_PROD_REGS = 32
_M64_CONS_REGS = 224

assert _M64_PROD_THREADS * _M64_PROD_REGS + _M64_CONS_THREADS * _M64_CONS_REGS <= 256 * 128


def _m64_tma_layout(bits: int) -> tuple[int, int, int, int, int]:
    half_bytes = 32 * (32 * bits)  # 3072 / 4096 / 5120 B
    stage_bytes = _M64_A_BYTES + half_bytes
    bar_off = ((_M64_STAGES * stage_bytes + 127) // 128) * 128
    flag_off = bar_off + 96
    smem_bytes = flag_off + 16
    return half_bytes, stage_bytes, bar_off, flag_off, smem_bytes


for _b in (3, 4, 5):
    _hb64, _sb64, _bo64, _fo64, _sm64 = _m64_tma_layout(_b)
    assert _sm64 <= 50688, f"wo_a M64 TMA K{_b} smem {_sm64} > 50688 (2 CTAs/SM)"
    check_mbarriers_clear_of_data(
        f"V41 wo_a M64 TMA S4 K{_b}",
        [("bars", _bo64, _bo64 + 24 * _M64_STAGES)],
        [("ring", 0, _M64_STAGES * _sb64), ("flag", _fo64, _fo64 + 16)],
        total=_sm64,
    )


@dsl_user_op
def _mbar_arrive_release_tma(addr: Int32, *, loc=None, ip=None):
    """Order prior generic-proxy SMEM reads before producer TMA refills on ``bar_empty``."""
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "fence.proxy.async.shared::cta;\n\tmbarrier.arrive.shared::cta.b64 _, [$0];",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async4_x4_m64_nocommit(
    smem_base: Int32,
    x0: Int64,
    x1: Int64,
    x2: Int64,
    x3: Int64,
    gmem_off: cutlass.Constexpr,
    sz0: Int32,
    sz1: Int32,
    sz2: Int32,
    sz3: Int32,
    *,
    loc=None,
    ip=None,
):
    """4 predicated 16B cp.async copies separated by 2048B (16 rows of 64 BF16) for BM=64."""
    go = int(gmem_off)
    llvm.inline_asm(
        None,
        [
            Int32(smem_base).ir_value(loc=loc, ip=ip),
            Int64(x0).ir_value(loc=loc, ip=ip),
            Int64(x1).ir_value(loc=loc, ip=ip),
            Int64(x2).ir_value(loc=loc, ip=ip),
            Int64(x3).ir_value(loc=loc, ip=ip),
            Int32(sz0).ir_value(loc=loc, ip=ip),
            Int32(sz1).ir_value(loc=loc, ip=ip),
            Int32(sz2).ir_value(loc=loc, ip=ip),
            Int32(sz3).ir_value(loc=loc, ip=ip),
        ],
        f"cp.async.cg.shared.global.L2::128B [$0], [$1 + {go}], 16, $5;\n"
        f"cp.async.cg.shared.global.L2::128B [$0 + 2048], [$2 + {go}], 16, $6;\n"
        f"cp.async.cg.shared.global.L2::128B [$0 + 4096], [$3 + {go}], 16, $7;\n"
        f"cp.async.cg.shared.global.L2::128B [$0 + 6144], [$4 + {go}], 16, $8;",
        "r,l,l,l,l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class V41WoADecode:
    """Fused 8-slice ``wo_a`` decode (``rows = 1..128``) for MUL1 K3/K4/K5."""

    def __init__(self, bits: int, splits: int = 8):
        if bits not in (3, 4, 5):
            raise ValueError(f"V41WoADecode supports bits in (3, 4, 5), got {bits}")
        if splits != 8:
            raise ValueError(f"V41WoADecode v6 uses canonical 8-split binary tree, got splits={splits}")
        self.bits = int(bits)
        self.splits = 8
        self.tile_bytes = 32 * self.bits
        self.k16_byte_stride = 8 * self.tile_bytes
        self.kb_byte_stride = 64 * self.tile_bytes
        self.unit_byte_stride = (_WO_A_SLICE_K // 16 * 8) * self.tile_bytes
        self.needs_u1 = self.bits in (3, 5)
        (
            self.half_bytes,
            self.m64_stage_bytes,
            self.m64_bar_off,
            self.m64_flag_off,
            self.m64_smem_bytes,
        ) = _m64_tma_layout(self.bits)

    def _storage_bytes(self, nbytes: int, align: int = 1024):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, nbytes], align],
        }
        return cute.struct(Storage)

    # ------------------------------------------------------------------ #
    # Path 1: 1-Launch Cycle-1-Prefetched Ping-Pong LDG Decode (m <= 16)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def decode_m16_fast(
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
        total_tasks = Int32(_WO_A_N128_TILES * 8)  # 512 CTAs = 1 wave at 3 CTAs/SM

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(_M16_SMEM_BYTES, align=128))
        sx_base = shared_ptr_to_u32(storage.buf.data_ptr())
        flag_smem = sx_base + Int32(2 * _M16_SX_SLOT_BYTES)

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

            # Cycle 1: issue kb_local=0 k16=0..3 weight loads BEFORE inv-RoPE!
            u0_buf = cute.make_rmem_tensor((4,), Uint32)
            if cutlass.const_expr(self.needs_u1):
                u1_buf = cute.make_rmem_tensor((4,), Uint32)
            for k16 in cutlass.range_constexpr(4):
                u0, u1 = mul1_gmem_load_tile(w_kb, k16 * self.k16_byte_stride, policy, pred, self.bits)
                u0_buf[k16] = u0
                if cutlass.const_expr(self.needs_u1):
                    u1_buf[k16] = u1

            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0.0))

            for kb_local in cutlass.range(4, unroll=1):
                kb = kb_start + kb_local
                sx_cur = sx_base + (kb_local & Int32(1)) * Int32(_M16_SX_SLOT_BYTES)
                sx_w = sx_cur + lane * Int32(8)

                # Overlapped inline non-mutating inverse RoPE + suh[g] + H128 -> ping-pong sx[kb&1]
                bf01 = Uint32(0)
                bf23 = Uint32(0)
                if cw < rows:
                    x_row = x_ptr + cw.to(Int64) * Int64(_WO_A_FULL_K * 2)
                    f_row = freq_ptr + cw.to(Int64) * Int64(64 * 4)
                    bf01, bf23 = inv_rope_suh_h128_quad_bf16(x_row, f_row, suh_g, slice_g, kb, lane)
                st_shared_v2_u32(sx_w + cw * Int32(_WO_A_SX_ROW_BYTES), bf01, bf23)

                if rows > Int32(8):
                    r_hi = cw + Int32(8)
                    hb01 = Uint32(0)
                    hb23 = Uint32(0)
                    if r_hi < rows:
                        x_row2 = x_ptr + r_hi.to(Int64) * Int64(_WO_A_FULL_K * 2)
                        f_row2 = freq_ptr + r_hi.to(Int64) * Int64(64 * 4)
                        hb01, hb23 = inv_rope_suh_h128_quad_bf16(x_row2, f_row2, suh_g, slice_g, kb, lane)
                    st_shared_v2_u32(sx_w + r_hi * Int32(_WO_A_SX_ROW_BYTES), hb01, hb23)

                cute.arch.sync_threads()

                sx_r0 = sx_cur + (lane >> Int32(2)) * Int32(_WO_A_SX_ROW_BYTES) + (lane & Int32(3)) * Int32(4)

                # Direct single-FFMA MUL1->BF16 decode + cross-kb weight prefetch + pre-decode LDS + BF16 MMA
                for k16 in cutlass.range_constexpr(8):
                    a0 = ld_shared_u32_offset(sx_r0, k16 * 32)
                    a2 = ld_shared_u32_offset(sx_r0, k16 * 32 + 16)
                    a1 = Uint32(0)
                    a3 = Uint32(0)
                    if rows > Int32(8):
                        a1 = ld_shared_u32_offset(sx_r0, 8 * _WO_A_SX_ROW_BYTES + k16 * 32)
                        a3 = ld_shared_u32_offset(sx_r0, 8 * _WO_A_SX_ROW_BYTES + k16 * 32 + 16)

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
                    else:
                        if kb_local < Int32(3):
                            nu0, nu1 = mul1_gmem_load_tile(
                                w_kb, self.kb_byte_stride + slot_k * self.k16_byte_stride, policy, pred, self.bits,
                            )
                            u0_buf[slot_k] = nu0
                            if cutlass.const_expr(self.needs_u1):
                                u1_buf[slot_k] = nu1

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

            # Store split partial to L2 (cg)
            row_in_m16 = lane >> Int32(2)
            col_n0 = cw * Int32(16) + (lane & Int32(3)) * Int32(2)
            col_n1 = col_n0 + Int32(8)
            partial_ptr = Int64(partial_p.toint())
            counter_ptr = Int64(counter_p.toint())
            svh_ptrs = Int64(svh_ptrs_p.toint())
            out_ptr = Int64(out_p.toint())
            split_stride_b = rows.to(Int64) * Int64(512)
            p_base = partial_ptr + (tile_id.to(Int64) * Int64(8) + split_s.to(Int64)) * split_stride_b
            if row_in_m16 < rows:
                p_r0 = p_base + row_in_m16.to(Int64) * Int64(512)
                st_global_cg_v2_f32(p_r0 + col_n0.to(Int64) * Int64(4), total[0, 0], total[0, 1])
                st_global_cg_v2_f32(p_r0 + col_n1.to(Int64) * Int64(4), total[1, 0], total[1, 1])
            if rows > Int32(8):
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
                tile_p_base = (
                    partial_ptr
                    + tile_id.to(Int64) * Int64(8) * split_stride_b
                    + (lane * Int32(16)).to(Int64)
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
    # Path 2: 1-Wave 256-CTA Warp-Specialized TMA-B 64x128 S4 (17..128)
    #         256 threads (128 prod @ 40 + 128 cons @ 216 = 256*128 regs),
    #         2 CTAs/SM -> 376 slots = 1 SINGLE WAVE at m=17..64!
    #         Reads 20 MiB weights ONCE, half partials (8.39 MiB), 0 K-barriers!
    # ------------------------------------------------------------------ #

    @cute.kernel
    def decode_rot_m64_tma_s4_ws(
        self,
        rot_p: cute.Pointer,
        payload_ptrs_p: cute.Pointer,
        svh_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        partial_p: cute.Pointer,
        counter_p: cute.Pointer,
        rows: Int32,
        m_tiles: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.m64_smem_bytes, align=1024))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(self.m64_bar_off)
        bar_b_full = bar_a_full + Int32(8 * _M64_STAGES)
        bar_empty = bar_b_full + Int32(8 * _M64_STAGES)
        flag_smem = ring + Int32(self.m64_flag_off)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_M64_STAGES):
                _mbar_init(bar_a_full + Int32(8 * s), Int32(_M64_PROD_THREADS))
                _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_M64_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        total_tasks = m_tiles * Int32(_WO_A_N128_TILES * 4)  # 256 (m<=64), 512 (m<=128)
        rows_i64 = rows.to(Int64)

        if tid >= Int32(_M64_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_M64_PROD_REGS)
            rot_ptr = Int64(rot_p.toint())
            payload_ptrs = Int64(payload_ptrs_p.toint())
            ptid = tid - Int32(_M64_CONS_THREADS)
            r_p = ptid >> Int32(3)   # 0..15
            c_p = ptid & Int32(7)    # 0..7
            smem_a_local = ring + r_p * Int32(128) + (c_p ^ (r_p & Int32(7))) * Int32(16)
            row_bytes = Int64(4096 * 2)
            r16_b = row_bytes * Int64(16)
            r32_b = row_bytes * Int64(32)
            r48_b = row_bytes * Int64(48)

            m_shift = (m_tiles == Int32(2)).to(Int32)
            m_mask = m_tiles - Int32(1)
            p_task = Int32(cute.arch.block_idx()[0])
            p_step = Int32(0)
            while p_task < total_tasks:
                base = p_task >> m_shift
                m_block = p_task & m_mask
                tile_id = base >> Int32(2)
                pair_p = base & Int32(3)
                slice_g = tile_id >> Int32(3)
                nb = tile_id & Int32(7)
                kb_start = pair_p * Int32(8)

                m_row0 = m_block * Int32(64) + r_p
                sz0 = (m_row0 < rows).to(Int32) * Int32(16)
                sz1 = ((m_row0 + Int32(16)) < rows).to(Int32) * Int32(16)
                sz2 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
                sz3 = ((m_row0 + Int32(48)) < rows).to(Int32) * Int32(16)

                payload_g = ld_global_nc_i64(payload_ptrs + slice_g.to(Int64) * Int64(8))
                rot_slice = rot_ptr + slice_g.to(Int64) * rows_i64 * row_bytes
                x_base = (
                    rot_slice
                    + m_row0.to(Int64) * row_bytes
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
                        slot = p_step % Int32(_M64_STAGES)
                        par = ((p_step // Int32(_M64_STAGES)) & Int32(1)) ^ Int32(1)
                        _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                        s_off = slot * Int32(self.m64_stage_bytes)

                        if ptid == Int32(0):
                            bar_b = bar_b_full + slot * Int32(8)
                            _mbar_arrive_expect_tx(bar_b, Int32(self.half_bytes))
                            cp_async_bulk_g2s_mbar(
                                ring + s_off + Int32(_M64_A_BYTES),
                                w_base + Int64(sub * self.half_bytes),
                                Int32(self.half_bytes),
                                bar_b,
                            )
                        _cp_async4_x4_m64_nocommit(
                            smem_a_local + s_off,
                            x_base, x_base + r16_b, x_base + r32_b, x_base + r48_b,
                            sub * 128, sz0, sz1, sz2, sz3,
                        )
                        _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                        p_step += Int32(1)
                    x_base = x_base + Int64(256)
                    w_base = w_base + Int64(self.kb_byte_stride)
                p_task += step
        else:
            cute.arch.warpgroup_reg_alloc(_M64_CONS_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)  # 0..3 -> owns 2x N16 = N32 columns
            lrow = lane & Int32(15)
            lhalf = lane >> Int32(4)
            cons_a_k0 = lrow * Int32(128) + (lhalf ^ (lrow & Int32(7))) * Int32(16)
            t_off0 = (cw * Int32(2)) * Int32(self.tile_bytes)
            i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)

            pair_acc = cute.make_rmem_tensor((4, 4, 4), Float32)
            cur = cute.make_rmem_tensor((4, 4, 4), Float32)

            m_shift = (m_tiles == Int32(2)).to(Int32)
            m_mask = m_tiles - Int32(1)
            c_task = Int32(cute.arch.block_idx()[0])
            c_step = Int32(0)
            while c_task < total_tasks:
                base = c_task >> m_shift
                m_block = c_task & m_mask
                tile_id = base >> Int32(2)
                pair_p = base & Int32(3)
                slice_g = tile_id >> Int32(3)
                nb = tile_id & Int32(7)

                # Two canonical 4-kb splits (s_{2p}, s_{2p+1}) summed in registers via exact add_rn_f32
                # (bar_empty arrives before next stage's bar_b_full wait so TMA-B never stalls producer!)
                for sub_s in cutlass.range(2, unroll=1):
                    cur.fill(Float32(0.0))
                    for st in cutlass.range(8, unroll=1):
                        slot = c_step % Int32(_M64_STAGES)
                        par = (c_step // Int32(_M64_STAGES)) & Int32(1)
                        _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                        _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

                        a_base = ring + slot * Int32(self.m64_stage_bytes)
                        bc = a_base + Int32(_M64_A_BYTES) + t_off0
                        ap0 = a_base + cons_a_k0

                        w0_lo, w0_mid, w0_hi = mul1_smem_load_words(bc, i_lo_b, i_mid_b, i_hi_b, self.bits)
                        b0, b1, b2, b3 = mul1_words_to_bf16x2x4(w0_lo, w0_mid, w0_hi, s2, self.bits)
                        w1_lo, w1_mid, w1_hi = mul1_smem_load_words(
                            bc + Int32(self.tile_bytes), i_lo_b, i_mid_b, i_hi_b, self.bits
                        )
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, 0)
                        c0, c1, c2, c3 = mul1_words_to_bf16x2x4(w1_lo, w1_mid, w1_hi, s2, self.bits)

                        for k16 in cutlass.range_constexpr(4):
                            cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (ap0 ^ Int32(k16 * 32))
                            nxt_ap = ap0 ^ Int32((k16 + 1) * 32) if cutlass.const_expr(k16 < 3) else ap0
                            nb0 = nb1 = nb2 = nb3 = Uint32(0)
                            nc0 = nc1 = nc2 = nc3 = Uint32(0)

                            for mb in cutlass.range_constexpr(4):
                                if cutlass.const_expr(mb < 3):
                                    na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cur_ap, (mb + 1) * 2048)
                                elif cutlass.const_expr(k16 < 3):
                                    na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(nxt_ap, 0)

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
                                if cutlass.const_expr(k16 == 3 and mb == 3):
                                    _mbar_arrive_release_tma(bar_empty + slot * Int32(8))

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

                # Single 8.39 MiB L2 write of pair partial p0..p3 (16.78 MiB at m=128)!
                svh_ptrs = Int64(svh_ptrs_p.toint())
                out_ptr = Int64(out_p.toint())
                partial_ptr = Int64(partial_p.toint())
                counter_ptr = Int64(counter_p.toint())
                row_lane = lane >> Int32(2)
                col_n0_b = (cw * Int32(32) + (lane & Int32(3)) * Int32(2)) * Int32(4)
                m_tile_id = m_block * Int32(_WO_A_N128_TILES) + tile_id
                row_m0 = m_block * Int32(64)
                pair_stride_b = Int64(64 * 512)  # 32768 B per (m_tile, pair)
                p_base = partial_ptr + (m_tile_id.to(Int64) * Int64(4) + pair_p.to(Int64)) * pair_stride_b
                for mb in cutlass.range_constexpr(4):
                    r0_loc = Int32(mb * 16) + row_lane
                    r1_loc = r0_loc + Int32(8)
                    if row_m0 + r0_loc < rows:
                        p_r0 = p_base + r0_loc.to(Int64) * Int64(512) + col_n0_b.to(Int64)
                        st_global_cg_v2_f32(p_r0, pair_acc[mb, 0, 0], pair_acc[mb, 0, 1])
                        st_global_cg_v2_f32(p_r0 + Int64(32), pair_acc[mb, 1, 0], pair_acc[mb, 1, 1])
                        st_global_cg_v2_f32(p_r0 + Int64(64), pair_acc[mb, 2, 0], pair_acc[mb, 2, 1])
                        st_global_cg_v2_f32(p_r0 + Int64(96), pair_acc[mb, 3, 0], pair_acc[mb, 3, 1])
                    if row_m0 + r1_loc < rows:
                        p_r1 = p_base + r1_loc.to(Int64) * Int64(512) + col_n0_b.to(Int64)
                        st_global_cg_v2_f32(p_r1, pair_acc[mb, 0, 2], pair_acc[mb, 0, 3])
                        st_global_cg_v2_f32(p_r1 + Int64(32), pair_acc[mb, 1, 2], pair_acc[mb, 1, 3])
                        st_global_cg_v2_f32(p_r1 + Int64(64), pair_acc[mb, 2, 2], pair_acc[mb, 2, 3])
                        st_global_cg_v2_f32(p_r1 + Int64(96), pair_acc[mb, 3, 2], pair_acc[mb, 3, 3])

                bar_sync_named(1, _M64_CONS_THREADS)
                if tid == Int32(0):
                    fence_acq_rel_gpu()
                    c_addr = counter_ptr + m_tile_id.to(Int64) * Int64(4)
                    old = atom_global_acq_rel_add_u32(c_addr, Uint32(1))
                    is_last = (old == Uint32(3)).to(Int32)
                    if is_last != Int32(0):
                        st_global_release_u32(c_addr, Uint32(0))
                    st_shared_u32(flag_smem, Uint32(is_last))
                bar_sync_named(1, _M64_CONS_THREADS)

                if ld_shared_u32(flag_smem) != Uint32(0):
                    svh_g = ld_global_nc_i64(svh_ptrs + slice_g.to(Int64) * Int64(8))
                    sv_col = nb * Int32(128) + lane * Int32(4)
                    sv01, sv23 = ld_global_nc_v2_u32(svh_g + sv_col.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)

                    out_col = slice_g * Int32(_WO_A_SLICE_N) + sv_col
                    tile_p_base = (
                        partial_ptr
                        + m_tile_id.to(Int64) * Int64(4) * pair_stride_b
                        + (lane * Int32(16)).to(Int64)
                    )
                    for rp in cutlass.range(16, unroll=1):
                        r_loc = cw + rp * Int32(4)
                        g_row = row_m0 + r_loc
                        if g_row < rows:
                            pr = tile_p_base + r_loc.to(Int64) * Int64(512)
                            p0_0, p0_1, p0_2, p0_3 = ld_global_cg_v4_f32(pr)
                            p1_0, p1_1, p1_2, p1_3 = ld_global_cg_v4_f32(pr + pair_stride_b)
                            p2_0, p2_1, p2_2, p2_3 = ld_global_cg_v4_f32(pr + Int64(2) * pair_stride_b)
                            p3_0, p3_1, p3_2, p3_3 = ld_global_cg_v4_f32(pr + Int64(3) * pair_stride_b)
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
                                out_ptr + (g_row.to(Int64) * Int64(_WO_A_FULL_N) + out_col.to(Int64)) * Int64(2),
                                o01, o23,
                            )
                bar_sync_named(1, _M64_CONS_THREADS)
                c_task += step

    @cute.kernel
    def wo_a_ingress_fast(
        self,
        x_p: cute.Pointer,
        freq_p: cute.Pointer,
        suh_ptrs_p: cute.Pointer,
        rot_p: cute.Pointer,
        rows: Int32,
        row_workers: Int32,
    ):
        """Column-first row-walking inverse RoPE + suh + H128 -> L2-hot rot[8, rows, 4096]."""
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
        total_tasks = row_workers * Int32(32)
        f_col_off = ((lane - Int32(16)) * Int32(16)).to(Int64)

        while task < total_tasks:
            chunk = task & Int32(31)
            worker = task >> Int32(5)
            slice_g = chunk >> Int32(2)
            kb = (chunk & Int32(3)) * Int32(8) + warp
            col_in_slice = kb * Int32(128) + lane * Int32(4)
            col_in_x = slice_g * Int32(4096) + col_in_slice

            suh_g = ld_global_nc_i64(suh_ptrs + slice_g.to(Int64) * Int64(8))
            s01, s23 = ld_global_nc_v2_u32(suh_g + col_in_slice.to(Int64) * Int64(2))
            sh0, sh1 = f16x2_to_f32x2(s01)
            sh2, sh3 = f16x2_to_f32x2(s23)
            do_rope = (((kb & Int32(3)) == Int32(3)) and (lane >= Int32(16))).to(Int32)

            per = rows // row_workers
            rem = rows - per * row_workers
            r_start = worker * per + min(worker, rem)
            r_cnt = per + (worker < rem).to(Int32)

            x_addr = x_ptr + (r_start.to(Int64) * Int64(32768) + col_in_x.to(Int64)) * Int64(2)
            f_addr = freq_ptr + r_start.to(Int64) * Int64(64 * 4) + f_col_off
            dst_addr = rot_ptr + (
                (slice_g.to(Int64) * rows_i64 + r_start.to(Int64)) * Int64(4096) + col_in_slice.to(Int64)
            ) * Int64(2)

            i = Int32(0)
            while i < r_cnt:
                bf01, bf23 = inv_rope_suh_h128_quad_bf16_hoisted(
                    x_addr, f_addr, sh0, sh1, sh2, sh3, do_rope, lane
                )
                st_global_wb_v2_u32(dst_addr, bf01, bf23)
                x_addr = x_addr + Int64(32768 * 2)
                f_addr = f_addr + Int64(64 * 4)
                dst_addr = dst_addr + Int64(4096 * 2)
                i += Int32(1)
            task += step

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        frequencies: cute.Pointer,
        payload_ptrs: cute.Pointer,
        suh_ptrs: cute.Pointer,
        svh_ptrs: cute.Pointer,
        output: cute.Pointer,
        rot: cute.Pointer,
        partial: cute.Pointer,
        counter: cute.Pointer,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            if rows <= Int32(16):
                grid_x = min(Int32(_WO_A_N128_TILES * 8), cta_limit)
                if grid_x < Int32(1):
                    grid_x = Int32(1)
                self.decode_m16_fast(
                    x, frequencies, payload_ptrs, suh_ptrs, svh_ptrs,
                    output, partial, counter, rows,
                ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), min_blocks_per_mp=3, stream=stream)
            else:
                row_workers = max(Int32(1), min(rows, cta_limit // Int32(32)))
                ing_grid = min(row_workers * Int32(32), cta_limit)
                if ing_grid < Int32(1):
                    ing_grid = Int32(1)
                self.wo_a_ingress_fast(x, frequencies, suh_ptrs, rot, rows, row_workers).launch(
                    grid=(ing_grid, 1, 1), block=(256, 1, 1), stream=stream,
                )
                m_tiles = (rows + Int32(63)) >> Int32(6)
                rot_grid = min(m_tiles * Int32(_WO_A_N128_TILES * 4), cta_limit)
                if rot_grid < Int32(1):
                    rot_grid = Int32(1)
                self.decode_rot_m64_tma_s4_ws(
                    rot, payload_ptrs, svh_ptrs, output, partial, counter,
                    rows, m_tiles,
                ).launch(grid=(rot_grid, 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)


def compile_v41_wo_a_decode_aot(bits: int, splits: int = 8):
    """Compile fused 8-slice ``wo_a`` decode AOT program for MUL1 K=3, 4, or 5 (rows 1..128)."""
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
            Operand("partial", torch.float32, "[ceil(rows/64),64,4,64,128]", "scratch"),
            Operand("counter", torch.int32, "[128]", "scratch", align=4),
        ),
        scalars=(Scalar("rows"), Scalar("cta_limit")),
        key=("v41_wo_a_decode_v7", int(bits), int(splits)),
        geometry={"bits": int(bits), "splits": int(splits), "slices": 8, "slice_k": 4096, "slice_n": 1024},
        version=7,
    )
