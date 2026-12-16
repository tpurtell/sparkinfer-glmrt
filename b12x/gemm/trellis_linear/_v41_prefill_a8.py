"""SM120 TMA-B warp-specialized A8 (INT8 IMMA ``m16n8k32``) fused-epilogue prefill engine.

100% CuTe DSL (zero Triton compute kernels). Self-contained module leaving all
frozen-base SM120 & SM121 programs 100% SHA-256 byte-identical.

Architecture (v2):
- **Launch 1 (8-Warp/CTA Fused H128 + Per-K128 INT8 Quantization, streaming ``st.cs``)**:
  - ``V41H128QuantA8`` (runtime-K, 1D-flattened 8-warp/CTA, covers all 25 dense shapes):
    ``H128(F32(x) * F32(suh))`` -> streaming ``st.global.cs.u32`` IMMA INT8 ``aq`` + L2-warm ``asc``.
  - ``V41WoAQuantA8`` (8-warp/CTA for C1 8-slice ``wo_a`` prefill):
    non-mutating inline inverse RoPE + ``suh[g]`` + ``H128`` -> streaming ``aq`` + ``asc``.
- **Launch 2 (TMA-B INT8 IMMA + 2-Slot Ping-Pong Fused H128 + ``svh`` + Wave-Tail Split-K)**:
  - **``prefill_128x128``** (1 CTA/SM, ``1 M-warp x 8 N-warps``, **5 K64 stages** +
    **2-slot ping-pong 17.4 KiB epilogue SMEM** <= 91.8 KiB for ALL K=3, 4, 5, 6 — cutting
    epilogue barriers from 16 -> 8 with zero trailing barrier, plus spread decode at ``mb=1,4``!).
  - **``prefill_128x128_splitk``** (1 CTA/SM, lock-free self-resetting wave-tail split-K):
    shatters straggler waves (``0 < tail <= sms // 2``) into 1 single full-SM wave with
    direct register-level H128 + ``svh`` reduction and zero extra reduce kernel launch!
  - **``prefill_64x128``** (2 CTAs/SM, ``1 M-warp x 4 N-warps``, **4 K64 stages**,
    software-pipelined ``ks=0/1`` decode) for small-m cases and ``v41_head[_tp2]`` ``m=2752`` tails.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    f16x2_to_f32x2,
    ld_global_nc_v2_u32,
    ld_shared_f32,
    ld_shared_u32,
    shared_ptr_to_u32,
    st_global_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import _mbar_arrive_expect_tx
from b12x.moe._shared.kernels.w4a16.ws_a8 import (
    A8_MAGIC_BITS,
    a8_rescale,
    f32x4_to_s8x4,
    imma_m16n8k32_s8,
    prmt_b32,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad

from ._fitq_a8 import _fmax_abs_f32, _fmax_f32
from ._native import (
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait_ticks,
    _swizzle_tile,
    ldmatrix_m8n8x4_b16_offset,
    st_shared_v2_f32_offset,
)
from ._sm120_a8 import _cp_async4_b4_nocommit, _cp_async4_x4_nocommit
from ._v41_mul1_decode import (
    atom_global_acq_rel_add_u32,
    bar_sync_named,
    bf16x2_to_f32x2,
    f32x2_to_bf16x2_rn,
    fence_acq_rel_gpu,
    inv_rope_suh_h128_quad_f32,
    ld_global_cg_v4_f32,
    ld_global_nc_i64,
    ld_shared_v4_f32,
    mul1_smem_lane_geom,
    mul1_smem_load_words,
    mul1_words_to_s8x4x2,
    st_global_cg_v2_f32,
    st_global_cs_u32,
    st_global_cs_v2_u32,
    st_global_cs_v4_f32,
    st_global_release_u32,
    st_shared_u32,
)

_INV_127_X_32 = 1.0 / (127.0 * 32.0)

# Conflict-free FP32 epilogue row stride (544 B)
_EPI_ROW_BYTES = 136 * 4
_EPI_SLOT16_BYTES = 16 * _EPI_ROW_BYTES  # 8704 B

# 128x128 TMA-B A8 (1 CTA/SM, 128 prod + 256 cons = 384 threads, 5 K64 stages + 2-slot ping-pong epi!)
_A8_P128_STAGES = 5
_A8_P128_A_BYTES = 128 * 64       # 8192 B
_A8_P128_ASC_BYTES = 128 * 4      # 512 B (128B aligned)
_A8_P128_B_IN_STAGE = _A8_P128_A_BYTES + _A8_P128_ASC_BYTES  # 8704 B
_A8_P128_EPI_BYTES = 2 * _EPI_SLOT16_BYTES  # 17408 B (2 ping-pong slots -> 8 barriers, 0 trailing!)
_A8_P128_PROD_THREADS = 128
_A8_P128_CONS_THREADS = 256
_A8_P128_PROD_REGS = 40
_A8_P128_CONS_REGS = 232

# 64x128 TMA-B A8 (2 CTAs/SM, 128 prod + 128 cons = 256 threads, 4 K64 stages)
_A8_P64_STAGES = 4
_A8_P64_A_BYTES = 64 * 64         # 4096 B
_A8_P64_ASC_BYTES = 64 * 4        # 256 B (256B aligned)
_A8_P64_B_IN_STAGE = _A8_P64_A_BYTES + _A8_P64_ASC_BYTES  # 4352 B
_A8_P64_EPI_BYTES = 8 * _EPI_ROW_BYTES  # 4352 B
_A8_P64_PROD_THREADS = 128
_A8_P64_CONS_THREADS = 128
_A8_P64_PROD_REGS = 40
_A8_P64_CONS_REGS = 216


def _a8_p128_layout(bits: int) -> tuple[int, int, int, int, int]:
    half_bytes = 32 * (32 * bits)  # 3072 / 4096 / 5120 / 6144 B
    stage_bytes = _A8_P128_B_IN_STAGE + half_bytes
    bar_off = _A8_P128_STAGES * stage_bytes
    epi_off = bar_off + 128
    smem_bytes = epi_off + _A8_P128_EPI_BYTES
    return half_bytes, stage_bytes, bar_off, epi_off, smem_bytes


def _a8_p64_layout(bits: int) -> tuple[int, int, int, int, int]:
    half_bytes = 32 * (32 * bits)
    stage_bytes = _A8_P64_B_IN_STAGE + half_bytes
    bar_off = _A8_P64_STAGES * stage_bytes
    epi_off = bar_off + 128
    smem_bytes = epi_off + _A8_P64_EPI_BYTES
    return half_bytes, stage_bytes, bar_off, epi_off, smem_bytes


for _b in (3, 4, 5, 6):
    _, _sb128, _bo128, _eo128, _sm128 = _a8_p128_layout(_b)
    assert _sm128 <= 101376, f"A8 128x128 K{_b} smem {_sm128} > 101376"
    check_mbarriers_clear_of_data(
        f"V41 A8 TMA 128x128 K{_b}",
        [("bars", _bo128, _bo128 + 24 * _A8_P128_STAGES)],
        [("ring", 0, _A8_P128_STAGES * _sb128), ("epi", _eo128, _eo128 + _A8_P128_EPI_BYTES)],
        total=_sm128,
    )
    _, _sb64, _bo64, _eo64, _sm64 = _a8_p64_layout(_b)
    assert _sm64 <= 50688, f"A8 64x128 K{_b} smem {_sm64} > 50688 (2 CTAs/SM)"
    check_mbarriers_clear_of_data(
        f"V41 A8 TMA 64x128 K{_b}",
        [("bars", _bo64, _bo64 + 24 * _A8_P64_STAGES)],
        [("ring", 0, _A8_P64_STAGES * _sb64), ("epi", _eo64, _eo64 + _A8_P64_EPI_BYTES)],
        total=_sm64,
    )


@dsl_user_op
def _cp_async4_x2_nocommit(
    smem_base: Int32, smem_off: cutlass.Constexpr,
    x0: Int64, x1: Int64, gmem_off: cutlass.Constexpr,
    sz0: Int32, sz1: Int32, *, loc=None, ip=None,
):
    """Issue 2 predicated 16B ``cp.async.cg.L2::128B`` copies for mbarrier-tracked arrival."""
    s0 = int(smem_off)
    go = int(gmem_off)
    llvm.inline_asm(
        None,
        [
            Int32(smem_base).ir_value(loc=loc, ip=ip),
            Int64(x0).ir_value(loc=loc, ip=ip),
            Int64(x1).ir_value(loc=loc, ip=ip),
            Int32(sz0).ir_value(loc=loc, ip=ip),
            Int32(sz1).ir_value(loc=loc, ip=ip),
        ],
        f"cp.async.cg.shared.global.L2::128B [$0 + {s0}], [$1 + {go}], 16, $3;\n"
        f"cp.async.cg.shared.global.L2::128B [$0 + {s0 + 2048}], [$2 + {go}], 16, $4;",
        "r,l,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# 1. Launch 1 8-Warp/CTA Streaming Fused H128 + Per-K128 INT8 Quantizers
# ---------------------------------------------------------------------------

class V41H128QuantA8:
    """Runtime-K 8-warp/CTA 1D-flattened ``H128(x * suh) -> streaming IMMA INT8 aq + asc``."""

    @cute.kernel
    def kernel(
        self, x_p: cute.Pointer, suh_p: cute.Pointer, aq_p: cute.Pointer,
        asc_p: cute.Pointer, rows: Int32, k: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))

        x_ptr = Int64(x_p.toint())
        suh_ptr = Int64(suh_p.toint())
        aq_ptr = Int64(aq_p.toint())
        asc_ptr = Int64(asc_p.toint())
        k_i64 = k.to(Int64)
        rows_i64 = rows.to(Int64)
        num_kb = k >> Int32(7)
        total_warps = rows * num_kb
        total_tasks = (total_warps + Int32(7)) >> Int32(3)

        while task < total_tasks:
            gw = task * Int32(8) + warp
            if gw < total_warps:
                row = gw // num_kb
                kb = gw - row * num_kb
                col = kb * Int32(128) + lane * Int32(4)
                col_b2 = col.to(Int64) * Int64(2)
                x_row = x_ptr + row.to(Int64) * k_i64 * Int64(2)
                aq_row = aq_ptr + row.to(Int64) * k_i64
                x01, x23 = ld_global_nc_v2_u32(x_row + col_b2)
                s01, s23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                f0, f1 = bf16x2_to_f32x2(x01)
                f2, f3 = bf16x2_to_f32x2(x23)
                s0, s1 = f16x2_to_f32x2(s01)
                s2, s3 = f16x2_to_f32x2(s23)
                h0, h1, h2, h3 = _w4a8_had128_quad(
                    _mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3), lane,
                )

                amax = _fmax_abs_f32(Float32(0.0), h0)
                amax = _fmax_abs_f32(amax, h1)
                amax = _fmax_abs_f32(amax, h2)
                amax = _fmax_abs_f32(amax, h3)
                for si in cutlass.range_constexpr(5):
                    amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
                inv = Float32(0.0)
                if amax > Float32(0.0):
                    inv = Float32(127.0) / amax
                natural = f32x4_to_s8x4(h0, h1, h2, h3, inv)

                lo_w = cute.arch.shuffle_sync(natural, src_lane)
                hi_w = cute.arch.shuffle_sync(natural, src_lane + Int32(2))
                packed = prmt_b32(lo_w, hi_w, 0x5410)
                if odd != Int32(0):
                    packed = prmt_b32(lo_w, hi_w, 0x7632)
                st_global_cs_u32(aq_row + col.to(Int64), packed)

                if lane == Int32(0):
                    st_global_f32(
                        asc_ptr + (kb.to(Int64) * rows_i64 + row.to(Int64)) * Int64(4),
                        amax * Float32(_INV_127_X_32),
                    )
            task += step

    @cute.jit
    def __call__(
        self, x_p: cute.Pointer, suh_p: cute.Pointer, aq_p: cute.Pointer,
        asc_p: cute.Pointer, rows: Int32, k: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            total_warps = rows * (k >> Int32(7))
            total = (total_warps + Int32(7)) >> Int32(3)
            grid_x = min(total, cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(x_p, suh_p, aq_p, asc_p, rows, k).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream,
            )


class V41WoAQuantA8:
    """8-warp/CTA non-mutating inverse RoPE + 8-slice ``suh[g]`` + ``H128 -> streaming INT8 aq + asc``."""

    @cute.kernel
    def kernel(
        self, x_p: cute.Pointer, freq_p: cute.Pointer, suh_ptrs_p: cute.Pointer,
        aq_p: cute.Pointer, asc_p: cute.Pointer, rows: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)   # 0..7 -> 2 full 512-dim heads (8 K128 blocks) per CTA
        lane = tid & Int32(31)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))

        x_ptr = Int64(x_p.toint())
        freq_ptr = Int64(freq_p.toint())
        suh_ptrs = Int64(suh_ptrs_p.toint())
        aq_ptr = Int64(aq_p.toint())
        asc_ptr = Int64(asc_p.toint())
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
            h0, h1, h2, h3 = inv_rope_suh_h128_quad_f32(x_row, f_row, suh_g, slice_g, kb, lane)

            amax = _fmax_abs_f32(Float32(0.0), h0)
            amax = _fmax_abs_f32(amax, h1)
            amax = _fmax_abs_f32(amax, h2)
            amax = _fmax_abs_f32(amax, h3)
            for si in cutlass.range_constexpr(5):
                amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
            inv = Float32(0.0)
            if amax > Float32(0.0):
                inv = Float32(127.0) / amax
            natural = f32x4_to_s8x4(h0, h1, h2, h3, inv)

            lo_w = cute.arch.shuffle_sync(natural, src_lane)
            hi_w = cute.arch.shuffle_sync(natural, src_lane + Int32(2))
            packed = prmt_b32(lo_w, hi_w, 0x5410)
            if odd != Int32(0):
                packed = prmt_b32(lo_w, hi_w, 0x7632)

            col_in_slice = kb * Int32(128) + lane * Int32(4)
            aq_off = (slice_g.to(Int64) * rows_i64 + row.to(Int64)) * Int64(4096) + col_in_slice.to(Int64)
            st_global_cs_u32(aq_ptr + aq_off, packed)

            if lane == Int32(0):
                asc_off = ((slice_g.to(Int64) * Int64(32) + kb.to(Int64)) * rows_i64 + row.to(Int64)) * Int64(4)
                st_global_f32(asc_ptr + asc_off, amax * Float32(_INV_127_X_32))
            task += step

    @cute.jit
    def __call__(
        self, x_p: cute.Pointer, freq_p: cute.Pointer, suh_ptrs_p: cute.Pointer,
        aq_p: cute.Pointer, asc_p: cute.Pointer, rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            total = rows * Int32(32)
            grid_x = min(total, cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(x_p, freq_p, suh_ptrs_p, aq_p, asc_p, rows).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream,
            )


# ---------------------------------------------------------------------------
# 2. Launch 2 TMA-B A8 INT8 IMMA GEMM + 2-Slot Ping-Pong H128 + Split-K
# ---------------------------------------------------------------------------

class V41PrefillA8:
    """SM120 TMA-B A8 INT8 IMMA prefill (``128x128``, ``128x128_splitk``, ``64x128``)."""

    def __init__(self, bits: int, side: int, out_f32: bool, wo_a_mode: bool = False):
        if bits not in (3, 4, 5, 6):
            raise ValueError(f"Unsupported MUL1 bits={bits}")
        if side not in (1, 2):
            raise ValueError(f"Unsupported side={side}")
        self.bits = int(bits)
        self.side = int(side)
        self.input_units = self.side == 2
        self.out_f32 = bool(out_f32)
        self.wo_a_mode = bool(wo_a_mode)
        self.tile_bytes = 32 * self.bits
        self.k16_stride = 8 * self.tile_bytes
        (
            self.half_bytes,
            self.p128_stage,
            self.bar128_off,
            self.epi128_off,
            self.smem128_bytes,
        ) = _a8_p128_layout(self.bits)
        self.smem128_sk_bytes = self.epi128_off + 16
        (
            _,
            self.p64_stage,
            self.bar64_off,
            self.epi64_off,
            self.smem64_bytes,
        ) = _a8_p64_layout(self.bits)

    def _storage_bytes(self, nbytes: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, nbytes], 1024],
        }
        return cute.struct(Storage)

    # ------------------------------------------------------------------ #
    # Shared helpers: TMA-B A8 128x128 producer & consumer K-range loops
    # ------------------------------------------------------------------ #

    @cute.jit
    def _p128_producer_tile(
        self,
        ring: Int32,
        bar_a_full: Int32,
        bar_b_full: Int32,
        bar_empty: Int32,
        smem_a_local: Int32,
        ptid: Int32,
        aq_ptr: Int64,
        asc_ptr: Int64,
        w_root_ptr: Int64,
        k_i64: Int64,
        r32_b: Int64,
        r64_b: Int64,
        r96_b: Int64,
        unit_byte_stride: Int64,
        kb_byte_stride: Int64,
        rows: Int32,
        rows_i64: Int64,
        r_max: Int32,
        m_start: Int32,
        m_block: Int32,
        nb_glob: Int32,
        r_p: Int32,
        c_p: Int32,
        kb_lo: Int32,
        kb_hi: Int32,
        p_step: Int32,
    ) -> Int32:
        m_row0 = m_start + m_block * Int32(128) + r_p
        if cutlass.const_expr(self.wo_a_mode):
            slice_g = nb_glob >> Int32(3)
            nb_in = nb_glob & Int32(7)
            payload_ptr = ld_global_nc_i64(w_root_ptr + slice_g.to(Int64) * Int64(8))
            aq_slice = aq_ptr + slice_g.to(Int64) * rows_i64 * Int64(4096)
            asc_slice = asc_ptr + slice_g.to(Int64) * Int64(32) * rows_i64 * Int64(4)
        else:
            nb_in = nb_glob
            payload_ptr = w_root_ptr
            aq_slice = aq_ptr
            asc_slice = asc_ptr

        x0 = (
            aq_slice
            + m_row0.to(Int64) * k_i64
            + (kb_lo.to(Int64) * Int64(128))
            + (c_p * Int32(16)).to(Int64)
        )
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
        sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
        asc_row = min(m_start + m_block * Int32(128) + ptid, r_max)
        w_base = payload_ptr + nb_in.to(Int64) * unit_byte_stride + kb_lo.to(Int64) * kb_byte_stride

        kb = kb_lo
        while kb < kb_hi:
            for sub in cutlass.range_constexpr(2):
                slot = p_step % Int32(_A8_P128_STAGES)
                par = ((p_step // Int32(_A8_P128_STAGES)) & Int32(1)) ^ Int32(1)
                _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                s_off = slot * Int32(self.p128_stage)

                if ptid == Int32(0):
                    bar_b = bar_b_full + slot * Int32(8)
                    _mbar_arrive_expect_tx(bar_b, Int32(self.half_bytes))
                    cp_async_bulk_g2s_mbar(
                        ring + s_off + Int32(_A8_P128_B_IN_STAGE),
                        w_base + Int64(sub * self.half_bytes),
                        Int32(self.half_bytes),
                        bar_b,
                    )

                _cp_async4_x4_nocommit(
                    smem_a_local + s_off, 0,
                    x0, x0 + r32_b, x0 + r64_b, x0 + r96_b,
                    sub * 64, sz0, sz1, sz2, sz3,
                )
                if cutlass.const_expr(sub == 1):
                    _cp_async4_b4_nocommit(
                        ring + s_off + Int32(_A8_P128_A_BYTES) + ptid * Int32(4),
                        asc_slice + (kb.to(Int64) * rows_i64 + asc_row.to(Int64)) * Int64(4),
                    )
                _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                p_step += Int32(1)

            x0 = x0 + Int64(128)
            w_base = w_base + kb_byte_stride
            kb += Int32(1)
        return p_step

    @cute.jit
    def _p128_consumer_kloop(
        self,
        total: cute.Tensor,
        iacc: cute.Tensor,
        ring: Int32,
        bar_a_full: Int32,
        bar_b_full: Int32,
        bar_empty: Int32,
        cons_a_off0: Int32,
        cons_a_off1: Int32,
        row_lane: Int32,
        t_off: Int32,
        i_lo_b: Int32,
        i_mid_b: Int32,
        i_hi_b: Int32,
        s2: Int32,
        kb_lo: Int32,
        kb_hi: Int32,
        c_step: Int32,
    ) -> Int32:
        magic = Uint32(A8_MAGIC_BITS)
        total.fill(Float32(0.0))
        kb = kb_lo
        while kb < kb_hi:
            for sub in cutlass.range_constexpr(2):
                slot = c_step % Int32(_A8_P128_STAGES)
                par = (c_step // Int32(_A8_P128_STAGES)) & Int32(1)
                _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

                a_base = ring + slot * Int32(self.p128_stage)
                bc = a_base + Int32(_A8_P128_B_IN_STAGE) + t_off
                a_ptr0 = a_base + cons_a_off0
                a_ptr1 = a_base + cons_a_off1
                asc_smem = a_base + Int32(_A8_P128_A_BYTES)

                w0_lo, w0_mid, w0_hi = mul1_smem_load_words(bc, i_lo_b, i_mid_b, i_hi_b, self.bits)
                w1_lo, w1_mid, w1_hi = mul1_smem_load_words(
                    bc + Int32(self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                )
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(a_ptr0, 0)
                b0_q0, b1_q0 = mul1_words_to_s8x4x2(w0_lo, w0_mid, w0_hi, s2, self.bits)
                b0_q1, b1_q1 = mul1_words_to_s8x4x2(w1_lo, w1_mid, w1_hi, s2, self.bits)
                w2_lo, w2_mid, w2_hi = mul1_smem_load_words(
                    bc + Int32(2 * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                )
                w3_lo, w3_mid, w3_hi = mul1_smem_load_words(
                    bc + Int32(3 * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                )

                # ks = 0: spread ks=1 decode to mb=1 and mb=4 for continuous IMMA/ALU dual-issue!
                nb0_q0 = nb1_q0 = nb0_q1 = nb1_q1 = Uint32(0)
                for mb in cutlass.range_constexpr(8):
                    if cutlass.const_expr(mb < 7):
                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_ptr0, (mb + 1) * 1024)
                    else:
                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_ptr1, 0)
                    if cutlass.const_expr(sub == 0):
                        d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b0_q0, b0_q1)
                        e0, e1, e2, e3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b1_q0, b1_q1)
                    else:
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3],
                            a0, a1, a2, a3, b0_q0, b0_q1,
                        )
                        e0, e1, e2, e3 = imma_m16n8k32_s8(
                            iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3],
                            a0, a1, a2, a3, b1_q0, b1_q1,
                        )
                    iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3] = d0, d1, d2, d3
                    iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3] = e0, e1, e2, e3
                    if cutlass.const_expr(mb == 1):
                        nb0_q0, nb1_q0 = mul1_words_to_s8x4x2(w2_lo, w2_mid, w2_hi, s2, self.bits)
                    elif cutlass.const_expr(mb == 4):
                        nb0_q1, nb1_q1 = mul1_words_to_s8x4x2(w3_lo, w3_mid, w3_hi, s2, self.bits)
                    a0, a1, a2, a3 = na0, na1, na2, na3

                # ks = 1: rescale on sub=1 + early bar_empty on mb=6
                s0 = s1 = Float32(0.0)
                if cutlass.const_expr(sub == 1):
                    s0 = ld_shared_f32(asc_smem + row_lane * Int32(4))
                    s1 = ld_shared_f32(asc_smem + (Int32(8) + row_lane) * Int32(4))
                for mb in cutlass.range_constexpr(8):
                    ns0 = ns1 = Float32(0.0)
                    if cutlass.const_expr(mb < 7):
                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_ptr1, (mb + 1) * 1024)
                        if cutlass.const_expr(sub == 1):
                            ns0 = ld_shared_f32(asc_smem + (Int32((mb + 1) * 16) + row_lane) * Int32(4))
                            ns1 = ld_shared_f32(asc_smem + (Int32((mb + 1) * 16 + 8) + row_lane) * Int32(4))
                        if cutlass.const_expr(mb == 6):
                            _mbar_arrive(bar_empty + slot * Int32(8))
                    d0, d1, d2, d3 = imma_m16n8k32_s8(
                        iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3],
                        a0, a1, a2, a3, nb0_q0, nb0_q1,
                    )
                    e0, e1, e2, e3 = imma_m16n8k32_s8(
                        iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3],
                        a0, a1, a2, a3, nb1_q0, nb1_q1,
                    )
                    if cutlass.const_expr(sub == 0):
                        iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3] = d0, d1, d2, d3
                        iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3] = e0, e1, e2, e3
                    else:
                        total[mb, 0, 0] = a8_rescale(total[mb, 0, 0], d0, s0)
                        total[mb, 0, 1] = a8_rescale(total[mb, 0, 1], d1, s0)
                        total[mb, 0, 2] = a8_rescale(total[mb, 0, 2], d2, s1)
                        total[mb, 0, 3] = a8_rescale(total[mb, 0, 3], d3, s1)
                        total[mb, 1, 0] = a8_rescale(total[mb, 1, 0], e0, s0)
                        total[mb, 1, 1] = a8_rescale(total[mb, 1, 1], e1, s0)
                        total[mb, 1, 2] = a8_rescale(total[mb, 1, 2], e2, s1)
                        total[mb, 1, 3] = a8_rescale(total[mb, 1, 3], e3, s1)
                    if cutlass.const_expr(mb < 7):
                        a0, a1, a2, a3 = na0, na1, na2, na3
                        if cutlass.const_expr(sub == 1):
                            s0, s1 = ns0, ns1

                c_step += Int32(1)
            kb += Int32(1)
        return c_step

    # ------------------------------------------------------------------ #
    # Kernel 1: BM=128, BN=128 TMA-B A8 (full waves, 2-slot ping-pong epi)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def prefill_128x128(
        self,
        aq_p: cute.Pointer,
        asc_p: cute.Pointer,
        payload_or_ptrs_p: cute.Pointer,
        svh_or_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        m_start: Int32,
        m_tiles: Int32,
        swizzle_cfg: Int32,
        task_start: Int32,
        task_end: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem128_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(self.bar128_off)
        bar_b_full = bar_a_full + Int32(8 * _A8_P128_STAGES)
        bar_empty = bar_b_full + Int32(8 * _A8_P128_STAGES)
        epi_base = ring + Int32(self.epi128_off)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_A8_P128_STAGES):
                _mbar_init(bar_a_full + Int32(8 * s), Int32(_A8_P128_PROD_THREADS))
                _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_A8_P128_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
        num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))

        if tid >= Int32(_A8_P128_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A8_P128_PROD_REGS)
            aq_ptr = Int64(aq_p.toint())
            asc_ptr = Int64(asc_p.toint())
            w_root_ptr = Int64(payload_or_ptrs_p.toint())
            ptid = tid - Int32(_A8_P128_CONS_THREADS)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_local = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)

            if cutlass.const_expr(self.wo_a_mode):
                k_i64 = Int64(4096)
                unit_byte_stride = Int64((4096 // 16 * 8) * self.tile_bytes)
                kb_byte_stride = Int64(64 * self.tile_bytes)
            else:
                k_i64 = k.to(Int64)
                if cutlass.const_expr(self.input_units):
                    unit_byte_stride = Int64(64 * self.tile_bytes)
                    kb_byte_stride = (n >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                else:
                    unit_byte_stride = (k >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                    kb_byte_stride = Int64(64 * self.tile_bytes)

            r32_b = k_i64 * Int64(32)
            r64_b = k_i64 * Int64(64)
            r96_b = k_i64 * Int64(96)
            rows_i64 = rows.to(Int64)
            r_max = max(Int32(0), rows - Int32(1))

            p_task = task_start + Int32(cute.arch.block_idx()[0])
            p_step = Int32(0)
            while p_task < task_end:
                m_block, nb_glob = _swizzle_tile(p_task, m_tiles, n128, swizzle_cfg)
                p_step = self._p128_producer_tile(
                    ring, bar_a_full, bar_b_full, bar_empty, smem_a_local, ptid,
                    aq_ptr, asc_ptr, w_root_ptr, k_i64, r32_b, r64_b, r96_b,
                    unit_byte_stride, kb_byte_stride, rows, rows_i64, r_max,
                    m_start, m_block, nb_glob, r_p, c_p, Int32(0), num_kb, p_step,
                )
                p_task += step
        else:
            cute.arch.warpgroup_reg_alloc(_A8_P128_CONS_REGS)
            svh_root_ptr = Int64(svh_or_ptrs_p.toint())
            out_ptr = Int64(out_p.toint())
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            lrow = lane & Int32(15)
            lchunk = lane >> Int32(4)
            row_lane = lane >> Int32(2)
            col_pair = (lane & Int32(3)) * Int32(2)
            cons_a_off0 = lrow * Int32(64) + (lchunk ^ ((lrow >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_off1 = cons_a_off0 ^ Int32(32)
            t_off = cw * Int32(self.tile_bytes)
            i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)
            epi_w_r0 = epi_base + row_lane * Int32(_EPI_ROW_BYTES) + (cw * Int32(16) + col_pair) * Int32(4)
            n_out_i64 = Int64(8192) if cutlass.const_expr(self.wo_a_mode) else n.to(Int64)

            total = cute.make_rmem_tensor((8, 2, 4), Float32)
            iacc = cute.make_rmem_tensor((8, 2, 4), Uint32)

            c_task = task_start + Int32(cute.arch.block_idx()[0])
            c_step = Int32(0)
            while c_task < task_end:
                m_block, nb_glob = _swizzle_tile(c_task, m_tiles, n128, swizzle_cfg)
                c_step = self._p128_consumer_kloop(
                    total, iacc, ring, bar_a_full, bar_b_full, bar_empty,
                    cons_a_off0, cons_a_off1, row_lane, t_off,
                    i_lo_b, i_mid_b, i_hi_b, s2, Int32(0), num_kb, c_step,
                )

                if cutlass.const_expr(self.wo_a_mode):
                    slice_g = nb_glob >> Int32(3)
                    nb_in = nb_glob & Int32(7)
                    svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
                    sv_col = nb_in * Int32(128) + lane * Int32(4)
                    out_col = slice_g * Int32(1024) + sv_col
                else:
                    svh_ptr = svh_root_ptr
                    sv_col = nb_glob * Int32(128) + lane * Int32(4)
                    out_col = sv_col

                sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
                sv0, sv1 = f16x2_to_f32x2(sv01)
                sv2, sv3 = f16x2_to_f32x2(sv23)

                # 2-slot ping-pong epilogue: ONLY 8 barriers (1 per mb, 0 trailing!)
                row_m0 = m_start + m_block * Int32(128)
                for mb in cutlass.range_constexpr(8):
                    e_off = (mb & 1) * _EPI_SLOT16_BYTES
                    ew = epi_w_r0 + Int32(e_off)
                    eb = epi_base + Int32(e_off)
                    st_shared_v2_f32_offset(ew, 0, total[mb, 0, 0], total[mb, 0, 1])
                    st_shared_v2_f32_offset(ew, 32, total[mb, 1, 0], total[mb, 1, 1])
                    st_shared_v2_f32_offset(ew, 8 * _EPI_ROW_BYTES, total[mb, 0, 2], total[mb, 0, 3])
                    st_shared_v2_f32_offset(ew, 8 * _EPI_ROW_BYTES + 32, total[mb, 1, 2], total[mb, 1, 3])
                    bar_sync_named(1, _A8_P128_CONS_THREADS)

                    for rh in cutlass.range_constexpr(2):
                        r_loc = cw + Int32(rh * 8)
                        g_row = row_m0 + Int32(mb * 16) + r_loc
                        if g_row < rows:
                            v0, v1, v2, v3 = ld_shared_v4_f32(
                                eb + r_loc * Int32(_EPI_ROW_BYTES) + lane * Int32(16)
                            )
                            h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
                            y0, y1 = _mul(h0, sv0), _mul(h1, sv1)
                            y2, y3 = _mul(h2, sv2), _mul(h3, sv3)
                            if cutlass.const_expr(self.out_f32):
                                st_global_cs_v4_f32(
                                    out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                    y0, y1, y2, y3,
                                )
                            else:
                                st_global_cs_v2_u32(
                                    out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(2),
                                    f32x2_to_bf16x2_rn(y0, y1),
                                    f32x2_to_bf16x2_rn(y2, y3),
                                )

                c_task += step

    # ------------------------------------------------------------------ #
    # Kernel 2: BM=128, BN=128 Lock-Free Wave-Tail Split-K TMA-B A8
    # ------------------------------------------------------------------ #

    @cute.kernel
    def prefill_128x128_splitk(
        self,
        aq_p: cute.Pointer,
        asc_p: cute.Pointer,
        payload_or_ptrs_p: cute.Pointer,
        svh_or_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        partial_p: cute.Pointer,
        counter_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        m_start: Int32,
        m_tiles: Int32,
        swizzle_cfg: Int32,
        task_start: Int32,
        tail_tasks: Int32,
        splits: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem128_sk_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(self.bar128_off)
        bar_b_full = bar_a_full + Int32(8 * _A8_P128_STAGES)
        bar_empty = bar_b_full + Int32(8 * _A8_P128_STAGES)
        flag_smem = ring + Int32(self.epi128_off)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_A8_P128_STAGES):
                _mbar_init(bar_a_full + Int32(8 * s), Int32(_A8_P128_PROD_THREADS))
                _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_A8_P128_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
        num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
        total_sp = tail_tasks * splits

        if tid >= Int32(_A8_P128_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A8_P128_PROD_REGS)
            aq_ptr = Int64(aq_p.toint())
            asc_ptr = Int64(asc_p.toint())
            w_root_ptr = Int64(payload_or_ptrs_p.toint())
            ptid = tid - Int32(_A8_P128_CONS_THREADS)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_local = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)

            if cutlass.const_expr(self.wo_a_mode):
                k_i64 = Int64(4096)
                unit_byte_stride = Int64((4096 // 16 * 8) * self.tile_bytes)
                kb_byte_stride = Int64(64 * self.tile_bytes)
            else:
                k_i64 = k.to(Int64)
                if cutlass.const_expr(self.input_units):
                    unit_byte_stride = Int64(64 * self.tile_bytes)
                    kb_byte_stride = (n >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                else:
                    unit_byte_stride = (k >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                    kb_byte_stride = Int64(64 * self.tile_bytes)

            r32_b = k_i64 * Int64(32)
            r64_b = k_i64 * Int64(64)
            r96_b = k_i64 * Int64(96)
            rows_i64 = rows.to(Int64)
            r_max = max(Int32(0), rows - Int32(1))

            p_sp = Int32(cute.arch.block_idx()[0])
            p_step = Int32(0)
            while p_sp < total_sp:
                local_tile = p_sp // splits
                split_s = p_sp - local_tile * splits
                m_block, nb_glob = _swizzle_tile(task_start + local_tile, m_tiles, n128, swizzle_cfg)
                kb_lo = (split_s * num_kb) // splits
                kb_hi = ((split_s + Int32(1)) * num_kb) // splits
                p_step = self._p128_producer_tile(
                    ring, bar_a_full, bar_b_full, bar_empty, smem_a_local, ptid,
                    aq_ptr, asc_ptr, w_root_ptr, k_i64, r32_b, r64_b, r96_b,
                    unit_byte_stride, kb_byte_stride, rows, rows_i64, r_max,
                    m_start, m_block, nb_glob, r_p, c_p, kb_lo, kb_hi, p_step,
                )
                p_sp += step
        else:
            cute.arch.warpgroup_reg_alloc(_A8_P128_CONS_REGS)
            svh_root_ptr = Int64(svh_or_ptrs_p.toint())
            out_ptr = Int64(out_p.toint())
            partial_ptr = Int64(partial_p.toint())
            counter_ptr = Int64(counter_p.toint())
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            lrow = lane & Int32(15)
            lchunk = lane >> Int32(4)
            row_lane = lane >> Int32(2)
            col_pair = (lane & Int32(3)) * Int32(2)
            cons_a_off0 = lrow * Int32(64) + (lchunk ^ ((lrow >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_off1 = cons_a_off0 ^ Int32(32)
            t_off = cw * Int32(self.tile_bytes)
            i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)
            n_out_i64 = Int64(8192) if cutlass.const_expr(self.wo_a_mode) else n.to(Int64)
            col_n0_b = (cw * Int32(16) + col_pair) * Int32(4)
            col_n1_b = col_n0_b + Int32(32)

            total = cute.make_rmem_tensor((8, 2, 4), Float32)
            iacc = cute.make_rmem_tensor((8, 2, 4), Uint32)

            c_sp = Int32(cute.arch.block_idx()[0])
            c_step = Int32(0)
            while c_sp < total_sp:
                local_tile = c_sp // splits
                split_s = c_sp - local_tile * splits
                m_block, nb_glob = _swizzle_tile(task_start + local_tile, m_tiles, n128, swizzle_cfg)
                kb_lo = (split_s * num_kb) // splits
                kb_hi = ((split_s + Int32(1)) * num_kb) // splits

                c_step = self._p128_consumer_kloop(
                    total, iacc, ring, bar_a_full, bar_b_full, bar_empty,
                    cons_a_off0, cons_a_off1, row_lane, t_off,
                    i_lo_b, i_mid_b, i_hi_b, s2, kb_lo, kb_hi, c_step,
                )

                row_m0 = m_start + m_block * Int32(128)
                p_slot = partial_ptr + (local_tile * splits + split_s).to(Int64) * Int64(65536)
                for mb in cutlass.range_constexpr(8):
                    r0_loc = Int32(mb * 16) + row_lane
                    r1_loc = r0_loc + Int32(8)
                    p_r0 = p_slot + r0_loc.to(Int64) * Int64(512)
                    st_global_cg_v2_f32(p_r0 + col_n0_b.to(Int64), total[mb, 0, 0], total[mb, 0, 1])
                    st_global_cg_v2_f32(p_r0 + col_n1_b.to(Int64), total[mb, 1, 0], total[mb, 1, 1])
                    p_r1 = p_slot + r1_loc.to(Int64) * Int64(512)
                    st_global_cg_v2_f32(p_r1 + col_n0_b.to(Int64), total[mb, 0, 2], total[mb, 0, 3])
                    st_global_cg_v2_f32(p_r1 + col_n1_b.to(Int64), total[mb, 1, 2], total[mb, 1, 3])

                bar_sync_named(1, _A8_P128_CONS_THREADS)
                if tid == Int32(0):
                    fence_acq_rel_gpu()
                    c_addr = counter_ptr + local_tile.to(Int64) * Int64(4)
                    old = atom_global_acq_rel_add_u32(c_addr, Uint32(1))
                    is_last = (old == (splits - Int32(1)).to(Uint32)).to(Int32)
                    if is_last != Int32(0):
                        st_global_release_u32(c_addr, Uint32(0))
                    st_shared_u32(flag_smem, Uint32(is_last))
                bar_sync_named(1, _A8_P128_CONS_THREADS)

                if ld_shared_u32(flag_smem) != Uint32(0):
                    if cutlass.const_expr(self.wo_a_mode):
                        slice_g = nb_glob >> Int32(3)
                        nb_in = nb_glob & Int32(7)
                        svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
                        sv_col = nb_in * Int32(128) + lane * Int32(4)
                        out_col = slice_g * Int32(1024) + sv_col
                    else:
                        svh_ptr = svh_root_ptr
                        sv_col = nb_glob * Int32(128) + lane * Int32(4)
                        out_col = sv_col

                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)

                    tile_p_base = (
                        partial_ptr
                        + (local_tile * splits).to(Int64) * Int64(65536)
                        + (lane * Int32(16)).to(Int64)
                    )
                    for r_iter in cutlass.range(16, unroll=1):
                        r_loc = r_iter * Int32(8) + cw
                        g_row = row_m0 + r_loc
                        if g_row < rows:
                            pr = tile_p_base + r_loc.to(Int64) * Int64(512)
                            acc0, acc1, acc2, acc3 = ld_global_cg_v4_f32(pr)
                            s_idx = Int32(1)
                            while s_idx < splits:
                                v0, v1, v2, v3 = ld_global_cg_v4_f32(pr + s_idx.to(Int64) * Int64(65536))
                                acc0 = acc0 + v0
                                acc1 = acc1 + v1
                                acc2 = acc2 + v2
                                acc3 = acc3 + v3
                                s_idx += Int32(1)
                            h0, h1, h2, h3 = _w4a8_had128_quad(acc0, acc1, acc2, acc3, lane)
                            y0, y1 = _mul(h0, sv0), _mul(h1, sv1)
                            y2, y3 = _mul(h2, sv2), _mul(h3, sv3)
                            if cutlass.const_expr(self.out_f32):
                                st_global_cs_v4_f32(
                                    out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                    y0, y1, y2, y3,
                                )
                            else:
                                st_global_cs_v2_u32(
                                    out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(2),
                                    f32x2_to_bf16x2_rn(y0, y1),
                                    f32x2_to_bf16x2_rn(y2, y3),
                                )
                bar_sync_named(1, _A8_P128_CONS_THREADS)
                c_sp += step

    # ------------------------------------------------------------------ #
    # Kernel 3: BM=64, BN=128 TMA-B A8 (2 CTAs/SM, 4 stages, pipelined)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def prefill_64x128(
        self,
        aq_p: cute.Pointer,
        asc_p: cute.Pointer,
        payload_or_ptrs_p: cute.Pointer,
        svh_or_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        m_start: Int32,
        m_tiles: Int32,
        swizzle_cfg: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem64_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(self.bar64_off)
        bar_b_full = bar_a_full + Int32(8 * _A8_P64_STAGES)
        bar_empty = bar_b_full + Int32(8 * _A8_P64_STAGES)
        epi_base = ring + Int32(self.epi64_off)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_A8_P64_STAGES):
                _mbar_init(bar_a_full + Int32(8 * s), Int32(_A8_P64_PROD_THREADS))
                _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_A8_P64_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
        num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
        task_limit = m_tiles * n128

        if tid >= Int32(_A8_P64_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A8_P64_PROD_REGS)
            aq_ptr = Int64(aq_p.toint())
            asc_ptr = Int64(asc_p.toint())
            w_root_ptr = Int64(payload_or_ptrs_p.toint())
            ptid = tid - Int32(_A8_P64_CONS_THREADS)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_local = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)

            if cutlass.const_expr(self.wo_a_mode):
                k_i64 = Int64(4096)
                unit_byte_stride = Int64((4096 // 16 * 8) * self.tile_bytes)
                kb_byte_stride = Int64(64 * self.tile_bytes)
            else:
                k_i64 = k.to(Int64)
                if cutlass.const_expr(self.input_units):
                    unit_byte_stride = Int64(64 * self.tile_bytes)
                    kb_byte_stride = (n >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                else:
                    unit_byte_stride = (k >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                    kb_byte_stride = Int64(64 * self.tile_bytes)

            r32_b = k_i64 * Int64(32)
            rows_i64 = rows.to(Int64)
            r_max = max(Int32(0), rows - Int32(1))

            p_task = Int32(cute.arch.block_idx()[0])
            p_step = Int32(0)
            while p_task < task_limit:
                m_block, nb_glob = _swizzle_tile(p_task, m_tiles, n128, swizzle_cfg)
                m_row0 = m_start + m_block * Int32(64) + r_p

                if cutlass.const_expr(self.wo_a_mode):
                    slice_g = nb_glob >> Int32(3)
                    nb_in = nb_glob & Int32(7)
                    payload_ptr = ld_global_nc_i64(w_root_ptr + slice_g.to(Int64) * Int64(8))
                    aq_slice = aq_ptr + slice_g.to(Int64) * rows_i64 * Int64(4096)
                    asc_slice = asc_ptr + slice_g.to(Int64) * Int64(32) * rows_i64 * Int64(4)
                else:
                    nb_in = nb_glob
                    payload_ptr = w_root_ptr
                    aq_slice = aq_ptr
                    asc_slice = asc_ptr

                x0 = aq_slice + m_row0.to(Int64) * k_i64 + (c_p * Int32(16)).to(Int64)
                sz0 = (m_row0 < rows).to(Int32) * Int32(16)
                sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
                asc_row = min(m_start + m_block * Int32(64) + ptid, r_max)
                w_base = payload_ptr + nb_in.to(Int64) * unit_byte_stride

                kb = Int32(0)
                while kb < num_kb:
                    for sub in cutlass.range_constexpr(2):
                        slot = p_step % Int32(_A8_P64_STAGES)
                        par = ((p_step // Int32(_A8_P64_STAGES)) & Int32(1)) ^ Int32(1)
                        _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                        s_off = slot * Int32(self.p64_stage)

                        if ptid == Int32(0):
                            bar_b = bar_b_full + slot * Int32(8)
                            _mbar_arrive_expect_tx(bar_b, Int32(self.half_bytes))
                            cp_async_bulk_g2s_mbar(
                                ring + s_off + Int32(_A8_P64_B_IN_STAGE),
                                w_base + Int64(sub * self.half_bytes),
                                Int32(self.half_bytes),
                                bar_b,
                            )

                        _cp_async4_x2_nocommit(
                            smem_a_local + s_off, 0,
                            x0, x0 + r32_b, sub * 64, sz0, sz1,
                        )
                        if cutlass.const_expr(sub == 1):
                            if ptid < Int32(64):
                                _cp_async4_b4_nocommit(
                                    ring + s_off + Int32(_A8_P64_A_BYTES) + ptid * Int32(4),
                                    asc_slice + (kb.to(Int64) * rows_i64 + asc_row.to(Int64)) * Int64(4),
                                )
                        _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                        p_step += Int32(1)

                    x0 = x0 + Int64(128)
                    w_base = w_base + kb_byte_stride
                    kb += Int32(1)
                p_task += step
        else:
            cute.arch.warpgroup_reg_alloc(_A8_P64_CONS_REGS)
            svh_root_ptr = Int64(svh_or_ptrs_p.toint())
            out_ptr = Int64(out_p.toint())
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            lrow = lane & Int32(15)
            lchunk = lane >> Int32(4)
            row_lane = lane >> Int32(2)
            col_pair = (lane & Int32(3)) * Int32(2)
            cons_a_off0 = lrow * Int32(64) + (lchunk ^ ((lrow >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_off1 = cons_a_off0 ^ Int32(32)
            t_off0 = (cw * Int32(2)) * Int32(self.tile_bytes)
            i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)
            epi_w_r0 = epi_base + row_lane * Int32(_EPI_ROW_BYTES) + (cw * Int32(32) + col_pair) * Int32(4)
            n_out_i64 = Int64(8192) if cutlass.const_expr(self.wo_a_mode) else n.to(Int64)

            total = cute.make_rmem_tensor((4, 4, 4), Float32)
            iacc = cute.make_rmem_tensor((4, 4, 4), Uint32)
            magic = Uint32(A8_MAGIC_BITS)

            c_task = Int32(cute.arch.block_idx()[0])
            c_step = Int32(0)
            while c_task < task_limit:
                m_block, nb_glob = _swizzle_tile(c_task, m_tiles, n128, swizzle_cfg)
                total.fill(Float32(0.0))

                kb = Int32(0)
                while kb < num_kb:
                    for sub in cutlass.range_constexpr(2):
                        slot = c_step % Int32(_A8_P64_STAGES)
                        par = (c_step // Int32(_A8_P64_STAGES)) & Int32(1)
                        _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                        _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

                        a_base = ring + slot * Int32(self.p64_stage)
                        bc = a_base + Int32(_A8_P64_B_IN_STAGE) + t_off0
                        a_ptr0 = a_base + cons_a_off0
                        a_ptr1 = a_base + cons_a_off1
                        asc_smem = a_base + Int32(_A8_P64_A_BYTES)

                        # Software-pipelined ks=0 -> ks=1 decode overlap!
                        w00_lo, w00_mid, w00_hi = mul1_smem_load_words(bc, i_lo_b, i_mid_b, i_hi_b, self.bits)
                        b0_q0, b1_q0 = mul1_words_to_s8x4x2(w00_lo, w00_mid, w00_hi, s2, self.bits)
                        w01_lo, w01_mid, w01_hi = mul1_smem_load_words(
                            bc + Int32(self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                        )
                        b0_q1, b1_q1 = mul1_words_to_s8x4x2(w01_lo, w01_mid, w01_hi, s2, self.bits)
                        w10_lo, w10_mid, w10_hi = mul1_smem_load_words(
                            bc + Int32(self.tile_bytes), i_lo_b, i_mid_b, i_hi_b, self.bits
                        )
                        b2_q0, b3_q0 = mul1_words_to_s8x4x2(w10_lo, w10_mid, w10_hi, s2, self.bits)
                        w11_lo, w11_mid, w11_hi = mul1_smem_load_words(
                            bc + Int32(self.k16_stride + self.tile_bytes), i_lo_b, i_mid_b, i_hi_b, self.bits
                        )
                        b2_q1, b3_q1 = mul1_words_to_s8x4x2(w11_lo, w11_mid, w11_hi, s2, self.bits)

                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(a_ptr0, 0)
                        nb0_q0 = nb1_q0 = nb0_q1 = nb1_q1 = Uint32(0)
                        nb2_q0 = nb3_q0 = nb2_q1 = nb3_q1 = Uint32(0)

                        # ks = 0: overlap ks=1 load & decode across mb=0..3!
                        for mb in cutlass.range_constexpr(4):
                            if cutlass.const_expr(mb < 3):
                                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_ptr0, (mb + 1) * 1024)
                            else:
                                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_ptr1, 0)

                            if cutlass.const_expr(sub == 0):
                                d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b0_q0, b0_q1)
                                e0, e1, e2, e3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b1_q0, b1_q1)
                                f0, f1, f2, f3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b2_q0, b2_q1)
                                g0, g1, g2, g3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b3_q0, b3_q1)
                            else:
                                d0, d1, d2, d3 = imma_m16n8k32_s8(
                                    iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3],
                                    a0, a1, a2, a3, b0_q0, b0_q1,
                                )
                                e0, e1, e2, e3 = imma_m16n8k32_s8(
                                    iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3],
                                    a0, a1, a2, a3, b1_q0, b1_q1,
                                )
                                f0, f1, f2, f3 = imma_m16n8k32_s8(
                                    iacc[mb, 2, 0], iacc[mb, 2, 1], iacc[mb, 2, 2], iacc[mb, 2, 3],
                                    a0, a1, a2, a3, b2_q0, b2_q1,
                                )
                                g0, g1, g2, g3 = imma_m16n8k32_s8(
                                    iacc[mb, 3, 0], iacc[mb, 3, 1], iacc[mb, 3, 2], iacc[mb, 3, 3],
                                    a0, a1, a2, a3, b3_q0, b3_q1,
                                )
                            iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3] = d0, d1, d2, d3
                            iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3] = e0, e1, e2, e3
                            iacc[mb, 2, 0], iacc[mb, 2, 1], iacc[mb, 2, 2], iacc[mb, 2, 3] = f0, f1, f2, f3
                            iacc[mb, 3, 0], iacc[mb, 3, 1], iacc[mb, 3, 2], iacc[mb, 3, 3] = g0, g1, g2, g3

                            if cutlass.const_expr(mb == 0):
                                w_lo, w_mid, w_hi = mul1_smem_load_words(
                                    bc + Int32(2 * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                                )
                                nb0_q0, nb1_q0 = mul1_words_to_s8x4x2(w_lo, w_mid, w_hi, s2, self.bits)
                            elif cutlass.const_expr(mb == 1):
                                w_lo, w_mid, w_hi = mul1_smem_load_words(
                                    bc + Int32(3 * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                                )
                                nb0_q1, nb1_q1 = mul1_words_to_s8x4x2(w_lo, w_mid, w_hi, s2, self.bits)
                            elif cutlass.const_expr(mb == 2):
                                w_lo, w_mid, w_hi = mul1_smem_load_words(
                                    bc + Int32(2 * self.k16_stride + self.tile_bytes), i_lo_b, i_mid_b, i_hi_b, self.bits
                                )
                                nb2_q0, nb3_q0 = mul1_words_to_s8x4x2(w_lo, w_mid, w_hi, s2, self.bits)
                            else:
                                w_lo, w_mid, w_hi = mul1_smem_load_words(
                                    bc + Int32(3 * self.k16_stride + self.tile_bytes), i_lo_b, i_mid_b, i_hi_b, self.bits
                                )
                                nb2_q1, nb3_q1 = mul1_words_to_s8x4x2(w_lo, w_mid, w_hi, s2, self.bits)
                            a0, a1, a2, a3 = na0, na1, na2, na3

                        # ks = 1: rescale on sub=1 + early bar_empty on mb=2
                        s0 = s1 = Float32(0.0)
                        if cutlass.const_expr(sub == 1):
                            s0 = ld_shared_f32(asc_smem + row_lane * Int32(4))
                            s1 = ld_shared_f32(asc_smem + (Int32(8) + row_lane) * Int32(4))
                        for mb in cutlass.range_constexpr(4):
                            ns0 = ns1 = Float32(0.0)
                            if cutlass.const_expr(mb < 3):
                                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_ptr1, (mb + 1) * 1024)
                                if cutlass.const_expr(sub == 1):
                                    ns0 = ld_shared_f32(asc_smem + (Int32((mb + 1) * 16) + row_lane) * Int32(4))
                                    ns1 = ld_shared_f32(asc_smem + (Int32((mb + 1) * 16 + 8) + row_lane) * Int32(4))
                                if cutlass.const_expr(mb == 2):
                                    _mbar_arrive(bar_empty + slot * Int32(8))
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3],
                                a0, a1, a2, a3, nb0_q0, nb0_q1,
                            )
                            e0, e1, e2, e3 = imma_m16n8k32_s8(
                                iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3],
                                a0, a1, a2, a3, nb1_q0, nb1_q1,
                            )
                            f0, f1, f2, f3 = imma_m16n8k32_s8(
                                iacc[mb, 2, 0], iacc[mb, 2, 1], iacc[mb, 2, 2], iacc[mb, 2, 3],
                                a0, a1, a2, a3, nb2_q0, nb2_q1,
                            )
                            g0, g1, g2, g3 = imma_m16n8k32_s8(
                                iacc[mb, 3, 0], iacc[mb, 3, 1], iacc[mb, 3, 2], iacc[mb, 3, 3],
                                a0, a1, a2, a3, nb3_q0, nb3_q1,
                            )
                            if cutlass.const_expr(sub == 0):
                                iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3] = d0, d1, d2, d3
                                iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3] = e0, e1, e2, e3
                                iacc[mb, 2, 0], iacc[mb, 2, 1], iacc[mb, 2, 2], iacc[mb, 2, 3] = f0, f1, f2, f3
                                iacc[mb, 3, 0], iacc[mb, 3, 1], iacc[mb, 3, 2], iacc[mb, 3, 3] = g0, g1, g2, g3
                            else:
                                total[mb, 0, 0] = a8_rescale(total[mb, 0, 0], d0, s0)
                                total[mb, 0, 1] = a8_rescale(total[mb, 0, 1], d1, s0)
                                total[mb, 0, 2] = a8_rescale(total[mb, 0, 2], d2, s1)
                                total[mb, 0, 3] = a8_rescale(total[mb, 0, 3], d3, s1)
                                total[mb, 1, 0] = a8_rescale(total[mb, 1, 0], e0, s0)
                                total[mb, 1, 1] = a8_rescale(total[mb, 1, 1], e1, s0)
                                total[mb, 1, 2] = a8_rescale(total[mb, 1, 2], e2, s1)
                                total[mb, 1, 3] = a8_rescale(total[mb, 1, 3], e3, s1)
                                total[mb, 2, 0] = a8_rescale(total[mb, 2, 0], f0, s0)
                                total[mb, 2, 1] = a8_rescale(total[mb, 2, 1], f1, s0)
                                total[mb, 2, 2] = a8_rescale(total[mb, 2, 2], f2, s1)
                                total[mb, 2, 3] = a8_rescale(total[mb, 2, 3], f3, s1)
                                total[mb, 3, 0] = a8_rescale(total[mb, 3, 0], g0, s0)
                                total[mb, 3, 1] = a8_rescale(total[mb, 3, 1], g1, s0)
                                total[mb, 3, 2] = a8_rescale(total[mb, 3, 2], g2, s1)
                                total[mb, 3, 3] = a8_rescale(total[mb, 3, 3], g3, s1)
                            if cutlass.const_expr(mb < 3):
                                a0, a1, a2, a3 = na0, na1, na2, na3
                                if cutlass.const_expr(sub == 1):
                                    s0, s1 = ns0, ns1

                        c_step += Int32(1)
                    kb += Int32(1)

                if cutlass.const_expr(self.wo_a_mode):
                    slice_g = nb_glob >> Int32(3)
                    nb_in = nb_glob & Int32(7)
                    svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
                    sv_col = nb_in * Int32(128) + lane * Int32(4)
                    out_col = slice_g * Int32(1024) + sv_col
                else:
                    svh_ptr = svh_root_ptr
                    sv_col = nb_glob * Int32(128) + lane * Int32(4)
                    out_col = sv_col

                sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
                sv0, sv1 = f16x2_to_f32x2(sv01)
                sv2, sv3 = f16x2_to_f32x2(sv23)

                row_m0 = m_start + m_block * Int32(64)
                for mb in cutlass.range_constexpr(4):
                    for half_row in cutlass.range_constexpr(2):
                        if cutlass.const_expr(half_row == 0):
                            st_shared_v2_f32_offset(epi_w_r0, 0, total[mb, 0, 0], total[mb, 0, 1])
                            st_shared_v2_f32_offset(epi_w_r0, 32, total[mb, 1, 0], total[mb, 1, 1])
                            st_shared_v2_f32_offset(epi_w_r0, 64, total[mb, 2, 0], total[mb, 2, 1])
                            st_shared_v2_f32_offset(epi_w_r0, 96, total[mb, 3, 0], total[mb, 3, 1])
                        else:
                            st_shared_v2_f32_offset(epi_w_r0, 0, total[mb, 0, 2], total[mb, 0, 3])
                            st_shared_v2_f32_offset(epi_w_r0, 32, total[mb, 1, 2], total[mb, 1, 3])
                            st_shared_v2_f32_offset(epi_w_r0, 64, total[mb, 2, 2], total[mb, 2, 3])
                            st_shared_v2_f32_offset(epi_w_r0, 96, total[mb, 3, 2], total[mb, 3, 3])
                        bar_sync_named(1, _A8_P64_CONS_THREADS)

                        for rh in cutlass.range_constexpr(2):
                            r_loc = cw + Int32(rh * 4)
                            g_row = row_m0 + Int32(mb * 16 + half_row * 8) + r_loc
                            if g_row < rows:
                                v0, v1, v2, v3 = ld_shared_v4_f32(
                                    epi_base + r_loc * Int32(_EPI_ROW_BYTES) + lane * Int32(16)
                                )
                                h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
                                y0, y1 = _mul(h0, sv0), _mul(h1, sv1)
                                y2, y3 = _mul(h2, sv2), _mul(h3, sv3)
                                if cutlass.const_expr(self.out_f32):
                                    st_global_cs_v4_f32(
                                        out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                        y0, y1, y2, y3,
                                    )
                                else:
                                    st_global_cs_v2_u32(
                                        out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(2),
                                        f32x2_to_bf16x2_rn(y0, y1),
                                        f32x2_to_bf16x2_rn(y2, y3),
                                    )
                        bar_sync_named(1, _A8_P64_CONS_THREADS)

                c_task += step

    @cute.jit
    def __call__(
        self,
        aq_p: cute.Pointer,
        asc_p: cute.Pointer,
        payload_or_ptrs_p: cute.Pointer,
        svh_or_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        partial_p: cute.Pointer,
        counter_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        sms: Int32,
        cta_limit: Int32,
        use_64x128: Int32,
        swizzle_cfg: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            if use_64x128 != Int32(0):
                m64 = (rows + Int32(63)) >> Int32(6)
                grid_x = min(m64 * n128, min(sms * Int32(2), cta_limit))
                if grid_x < Int32(1):
                    grid_x = Int32(1)
                self.prefill_64x128(
                    aq_p, asc_p, payload_or_ptrs_p, svh_or_ptrs_p, out_p,
                    rows, k, n, Int32(0), m64, swizzle_cfg,
                ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)
            else:
                m_full = rows >> Int32(7)
                rem = rows - m_full * Int32(128)
                if rem > Int32(0) and rem <= Int32(64) and m_full > Int32(0) and n128 >= sms * Int32(2):
                    total_main = m_full * n128
                    grid_x = min(total_main, min(sms, cta_limit))
                    if grid_x < Int32(1):
                        grid_x = Int32(1)
                    self.prefill_128x128(
                        aq_p, asc_p, payload_or_ptrs_p, svh_or_ptrs_p, out_p,
                        rows, k, n, Int32(0), m_full, swizzle_cfg, Int32(0), total_main,
                    ).launch(grid=(grid_x, 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream)
                    grid_t = min(n128, min(sms * Int32(2), cta_limit))
                    if grid_t < Int32(1):
                        grid_t = Int32(1)
                    self.prefill_64x128(
                        aq_p, asc_p, payload_or_ptrs_p, svh_or_ptrs_p, out_p,
                        rows, k, n, m_full * Int32(128), Int32(1), Int32(1),
                    ).launch(grid=(grid_t, 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)
                else:
                    m128 = (rows + Int32(127)) >> Int32(7)
                    total_tasks = m128 * n128
                    full_waves = total_tasks // sms
                    tail = total_tasks - full_waves * sms
                    main_end = full_waves * sms
                    if tail > Int32(0) and tail * Int32(2) <= sms and num_kb >= Int32(8):
                        if main_end > Int32(0):
                            grid_m = min(sms, cta_limit)
                            if grid_m < Int32(1):
                                grid_m = Int32(1)
                            self.prefill_128x128(
                                aq_p, asc_p, payload_or_ptrs_p, svh_or_ptrs_p, out_p,
                                rows, k, n, Int32(0), m128, swizzle_cfg, Int32(0), main_end,
                            ).launch(grid=(grid_m, 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream)
                        splits = min(sms // tail, min(num_kb, Int32(16)))
                        grid_s = min(tail * splits, cta_limit)
                        if grid_s < Int32(1):
                            grid_s = Int32(1)
                        self.prefill_128x128_splitk(
                            aq_p, asc_p, payload_or_ptrs_p, svh_or_ptrs_p, out_p,
                            partial_p, counter_p,
                            rows, k, n, Int32(0), m128, swizzle_cfg, main_end, tail, splits,
                        ).launch(grid=(grid_s, 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream)
                    else:
                        grid_x = min(total_tasks, min(sms, cta_limit))
                        if grid_x < Int32(1):
                            grid_x = Int32(1)
                        self.prefill_128x128(
                            aq_p, asc_p, payload_or_ptrs_p, svh_or_ptrs_p, out_p,
                            rows, k, n, Int32(0), m128, swizzle_cfg, Int32(0), total_tasks,
                        ).launch(grid=(grid_x, 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream)


def compile_v41_h128_quant_a8_aot():
    return compile_program(
        V41H128QuantA8(),
        name="v41_h128_quant_a8",
        operands=(
            Operand("x", torch.bfloat16, "[rows,K]"),
            Operand("suh", torch.float16, "[K]"),
            Operand("aq", torch.int8, "[rows,K]", "out"),
            Operand("asc", torch.float32, "[K/128,rows]", "out", align=4),
        ),
        scalars=(Scalar("rows"), Scalar("k"), Scalar("cta_limit")),
        key=("v41_h128_quant_a8_v2",),
        version=2,
    )


def compile_v41_wo_a_quant_a8_aot():
    return compile_program(
        V41WoAQuantA8(),
        name="v41_wo_a_quant_a8",
        operands=(
            Operand("x", torch.bfloat16, "[rows,32768]"),
            Operand("frequencies", torch.float32, "[rows,64]"),
            Operand("suh_ptrs", torch.int64, "[8]", align=8),
            Operand("aq", torch.int8, "[8,rows,4096]", "out"),
            Operand("asc", torch.float32, "[8,32,rows]", "out", align=4),
        ),
        scalars=(Scalar("rows"), Scalar("cta_limit")),
        key=("v41_wo_a_quant_a8_v2",),
        version=2,
    )


def compile_v41_prefill_a8_aot(bits: int, side: int, out_f32: bool, wo_a_mode: bool = False):
    out_dt = torch.float32 if out_f32 else torch.bfloat16
    mode_tag = "wo_a" if wo_a_mode else f"s{side}_{'f32' if out_f32 else 'bf16'}"
    w_op = (
        Operand("payload_ptrs", torch.int64, "[8]", align=8)
        if wo_a_mode
        else Operand("payload", torch.uint8, "[bytes]")
    )
    svh_op = (
        Operand("svh_ptrs", torch.int64, "[8]", align=8)
        if wo_a_mode
        else Operand("svh", torch.float16, "[N]")
    )
    return compile_program(
        V41PrefillA8(bits=bits, side=side, out_f32=out_f32, wo_a_mode=wo_a_mode),
        name=f"v41_prefill_a8_k{bits}_{mode_tag}",
        operands=(
            Operand("aq", torch.int8, "[rows,K]"),
            Operand("asc", torch.float32, "[K/128,rows]", align=4),
            w_op,
            svh_op,
            Operand("output", out_dt, "[rows,N]", "out"),
            Operand("partial", torch.float32, "[sms,128,128]", "scratch"),
            Operand("counter", torch.int32, "[sms]", "scratch", align=4),
        ),
        scalars=(
            Scalar("rows"),
            Scalar("k"),
            Scalar("n"),
            Scalar("sms"),
            Scalar("cta_limit"),
            Scalar("use_64x128"),
            Scalar("swizzle_cfg"),
        ),
        key=("v41_prefill_a8_v4", int(bits), int(side), bool(out_f32), bool(wo_a_mode)),
        geometry={"bits": int(bits), "side": int(side), "out_f32": bool(out_f32), "wo_a_mode": bool(wo_a_mode)},
        version=4,
    )
