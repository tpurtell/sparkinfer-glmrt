"""SM120 TMA-B warp-specialized A8 (INT8 IMMA ``m16n8k32``) prefill engine (R2).

100% CuTe DSL (zero Triton compute kernels). Self-contained module leaving all
frozen-base SM120 & SM121 programs 100% SHA-256 byte-identical.

Round 2 Architecture (v5):
- **Launch 1 (Column-First Row-Walking L2-Hot Quantizers, ``st.global.wb``)**:
  - ``V41H128QuantA8`` (runtime-K, covers all 25 dense shapes): hoists ``suh`` outside
    the row loop, writes L2-hot ``aq`` via ``st.global.wb.u32``, and writes ``asc[kb, row]``
    contiguously along rows.
  - ``V41WoAQuantA8`` (M-chunked C1 8-slice ``wo_a`` prefill): hoists ``suh_g``,
    ``sh0..sh3``, and ``do_rope`` into L2-hot ``aq_chunk[8, cur_rows, 4096]`` (16-24 MiB!).
- **Launch 2 (Single-Launch Hybrid DP + Stream-K TMA-B IMMA + 1-HFMA2 + Zero-Bubble)**:
  - **``prefill_256x128_sk``** (`tile_mode=0`): ``BM=256, BN=128, BK=128`` (2 stages +
    1-slot epilogue <= 101.0 KiB for ALL K3/K4/K5/K6!), ``1 M-warp x 8 N-warps``,
    **per-``mb`` 8-reg ``iacc``** (eliminating 120 live INT32 acc regs so ``total[16,2,4]``
    fits with 0 spills!), **2x fewer B-dequant ops & 2x fewer TMA-B weight bytes**,
    **single-HFMA2** ``mul1_words_to_s8x4x2`` (lower RMSE vs true MUL1 than 2-HFMA2!),
    **zero stage-boundary bubble** (all 8 next-stage B tiles decoded inside ``mb=1,3..15``!),
    single ``a8_rescale`` per K128, predicated zero-fill ``asc`` (immune to stale/NaN tail
    rows), and lock-free self-resetting Stream-K!
  - **``prefill_128x128_sk``** (`tile_mode=1`): ``BM=128, BN=128, BK=128`` (3 stages),
    same 8-reg ``iacc`` + zero-bubble cross-stage decode + single-launch hybrid DP + Stream-K.
  - **``prefill_64x128``** (`tile_mode=2`): ``BM=64, BN=128, BK=64`` (2 CTAs/SM, 4 stages)
    for small ``rows < 128``.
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
    _mbar_init,
    _mbar_wait_ticks,
    _swizzle_tile,
    ldmatrix_m8n8x4_b16_offset,
    st_shared_v2_f32_offset,
)
from ._sm120_a8 import _cp_async4_x4_nocommit
from ._v41_mul1_decode import (
    atom_global_acq_rel_add_u32,
    bar_sync_named,
    bf16x2_to_f32x2,
    cp_async4_b4_pred_nocommit,
    f32x2_to_bf16x2_rn,
    fence_acq_rel_gpu,
    inv_rope_suh_h128_quad_f32_hoisted,
    ld_global_cg_v4_f32,
    ld_global_nc_i64,
    ld_shared_v4_f32,
    mul1_smem_lane_geom,
    mul1_smem_load_words,
    mul1_words_to_s8x4x2,
    st_global_cg_v2_f32,
    st_global_cs_v2_u32,
    st_global_cs_v4_f32,
    st_global_release_u32,
    st_global_wb_u32,
    st_shared_u32,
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


_INV_127_X_32 = 1.0 / (127.0 * 32.0)

_EPI_ROW_BYTES = 136 * 4                  # 544 B
_EPI_SLOT16_BYTES = 16 * _EPI_ROW_BYTES   # 8704 B

# 192x128x128 Warp-Specialized TMA-B A8 (1 CTA/SM, 128 prod @ 40 regs + 256 cons @ 232 regs = 64,512 == 384*168 regs!)
_A8_P192_STAGES = 2
_A8_P192_A_HALF = 192 * 64                # 12288 B (K0..63 or K64..127)
_A8_P192_A_BYTES = 2 * _A8_P192_A_HALF    # 24576 B (192x128 INT8)
_A8_P192_ASC_BYTES = 192 * 4              # 768 B (192 F32 scales)
_A8_P192_B_IN_STAGE = _A8_P192_A_BYTES + _A8_P192_ASC_BYTES  # 25344 B
_A8_P192_PROD_THREADS = 128
_A8_P192_CONS_THREADS = 256
_A8_P192_PROD_REGS = 40
_A8_P192_CONS_REGS = 232

# 128x128x128 TMA-B A8 (1 CTA/SM, 128 prod @ 40 regs + 256 cons @ 232 regs = 64,512 == 384*168 regs!)
_A8_P128_STAGES = 3
_A8_P128_A_HALF = 128 * 64                # 8192 B
_A8_P128_A_BYTES = 2 * _A8_P128_A_HALF    # 16384 B
_A8_P128_ASC_BYTES = 128 * 4              # 512 B
_A8_P128_B_IN_STAGE = _A8_P128_A_BYTES + _A8_P128_ASC_BYTES  # 16896 B
_A8_P128_PROD_THREADS = 128
_A8_P128_CONS_THREADS = 256
_A8_P128_PROD_REGS = 40
_A8_P128_CONS_REGS = 232

assert _A8_P192_PROD_THREADS * _A8_P192_PROD_REGS + _A8_P192_CONS_THREADS * _A8_P192_CONS_REGS <= 384 * 168
assert _A8_P128_PROD_THREADS * _A8_P128_PROD_REGS + _A8_P128_CONS_THREADS * _A8_P128_CONS_REGS <= 384 * 168

# 64x128x64 TMA-B A8 (2 CTAs/SM, 128 prod + 128 cons = 256 threads, 4 K64 stages)
_A8_P64_STAGES = 4
_A8_P64_A_BYTES = 64 * 64                 # 4096 B
_A8_P64_ASC_BYTES = 64 * 4                # 256 B
_A8_P64_B_IN_STAGE = _A8_P64_A_BYTES + _A8_P64_ASC_BYTES  # 4352 B
_A8_P64_EPI_BYTES = 8 * _EPI_ROW_BYTES    # 4352 B
_A8_P64_PROD_THREADS = 128
_A8_P64_CONS_THREADS = 128
_A8_P64_PROD_REGS = 48
_A8_P64_CONS_REGS = 208


def _a8_p192_layout(bits: int) -> tuple[int, int, int, int, int, int]:
    full_b_bytes = 64 * (32 * bits)  # 6144 / 8192 / 10240 / 12288 / 16384 B (K128 x N128!)
    stage_bytes = _A8_P192_B_IN_STAGE + full_b_bytes
    bar_off = _A8_P192_STAGES * stage_bytes
    flag_off = bar_off + 96
    epi_off = bar_off + 128
    smem_bytes = epi_off + _EPI_SLOT16_BYTES
    assert smem_bytes <= 101376, f"A8 P192 SMEM overflow for K{bits}: {smem_bytes}"
    return full_b_bytes, stage_bytes, bar_off, flag_off, epi_off, smem_bytes


def _a8_p128_layout(bits: int) -> tuple[int, int, int, int, int, int, int]:
    stages = 2 if bits == 8 else _A8_P128_STAGES
    full_b_bytes = 64 * (32 * bits)
    stage_bytes = _A8_P128_B_IN_STAGE + full_b_bytes
    bar_off = stages * stage_bytes
    flag_off = bar_off + 96
    epi_off = bar_off + 128
    smem_bytes = epi_off + _EPI_SLOT16_BYTES
    return full_b_bytes, stage_bytes, bar_off, flag_off, epi_off, smem_bytes, stages


def _a8_p64_layout(bits: int) -> tuple[int, int, int, int, int, int]:
    stages = 3 if bits == 8 else _A8_P64_STAGES
    half_bytes = 32 * (32 * bits)
    stage_bytes = _A8_P64_B_IN_STAGE + half_bytes
    bar_off = stages * stage_bytes
    epi_off = bar_off + 128
    smem_bytes = epi_off + _A8_P64_EPI_BYTES
    return half_bytes, stage_bytes, bar_off, epi_off, smem_bytes, stages


for _b in (3, 4, 5, 6, 8):
    _, _sb192, _bo192, _fo192, _eo192, _sm192 = _a8_p192_layout(_b)
    assert _sm192 <= 101376, f"A8 192x128x128 K{_b} smem {_sm192} > 101376"
    check_mbarriers_clear_of_data(
        f"V41 A8 TMA 192x128x128 K{_b}",
        [("bars", _bo192, _bo192 + 24 * _A8_P192_STAGES)],
        [("ring", 0, _A8_P192_STAGES * _sb192), ("flag", _fo192, _fo192 + 32), ("epi", _eo192, _eo192 + _EPI_SLOT16_BYTES)],
        total=_sm192,
    )
    _, _sb128, _bo128, _fo128, _eo128, _sm128, _st128 = _a8_p128_layout(_b)
    assert _sm128 <= 101376, f"A8 128x128x128 K{_b} smem {_sm128} > 101376"
    check_mbarriers_clear_of_data(
        f"V41 A8 TMA 128x128x128 K{_b}",
        [("bars", _bo128, _bo128 + 24 * _st128)],
        [("ring", 0, _st128 * _sb128), ("flag", _fo128, _fo128 + 16), ("epi", _eo128, _eo128 + _EPI_SLOT16_BYTES)],
        total=_sm128,
    )
    _, _sb64, _bo64, _eo64, _sm64, _st64 = _a8_p64_layout(_b)
    assert _sm64 <= 50688, f"A8 64x128 K{_b} smem {_sm64} > 50688 (2 CTAs/SM)"
    check_mbarriers_clear_of_data(
        f"V41 A8 TMA 64x128 K{_b}",
        [("bars", _bo64, _bo64 + 24 * _st64)],
        [("ring", 0, _st64 * _sb64), ("epi", _eo64, _eo64 + _A8_P64_EPI_BYTES)],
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


@dsl_user_op
def _cp_async4_x2_stride_nocommit(
    smem_base: Int32, smem_off: cutlass.Constexpr, smem_step: cutlass.Constexpr,
    x0: Int64, x1: Int64, gmem_off: cutlass.Constexpr,
    sz0: Int32, sz1: Int32, *, loc=None, ip=None,
):
    """Issue 2 predicated 16B ``cp.async.cg.L2::128B`` copies with configurable SMEM step."""
    s0 = int(smem_off)
    ds = int(smem_step)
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
        f"cp.async.cg.shared.global.L2::128B [$0 + {s0 + ds}], [$2 + {go}], 16, $4;",
        "r,l,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# 1. Launch 1 Column-First Row-Walking L2-Hot Quantizers (st.global.wb!)
# ---------------------------------------------------------------------------

class V41H128QuantA8:
    """100%-warp-utilized hoisted-``suh`` row-walking ``H128(x * suh) -> L2-hot IMMA INT8 aq + asc``."""

    @cute.kernel
    def kernel(
        self, x_p: cute.Pointer, suh_p: cute.Pointer, aq_p: cute.Pointer,
        asc_p: cute.Pointer, rows: Int32, k: Int32, row_workers: Int32,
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
        x_row_b = k_i64 * Int64(2)
        rows_i64 = rows.to(Int64)
        num_kb = k >> Int32(7)
        total_warps = row_workers * num_kb
        total_tasks = (total_warps + Int32(7)) >> Int32(3)

        while task < total_tasks:
            wid = task * Int32(8) + warp
            if wid < total_warps:
                worker = wid // num_kb
                kb = wid - worker * num_kb
                col = kb * Int32(128) + lane * Int32(4)
                col_i64 = col.to(Int64)
                col_b2 = col_i64 * Int64(2)
                s01, s23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                s0, s1 = f16x2_to_f32x2(s01)
                s2, s3 = f16x2_to_f32x2(s23)

                per = rows // row_workers
                rem = rows - per * row_workers
                r_start = worker * per + min(worker, rem)
                r_cnt = per + (worker < rem).to(Int32)

                x_addr = x_ptr + r_start.to(Int64) * x_row_b + col_b2
                aq_addr = aq_ptr + r_start.to(Int64) * k_i64 + col_i64
                asc_addr = asc_ptr + (kb.to(Int64) * rows_i64 + r_start.to(Int64)) * Int64(4)

                i = Int32(0)
                while i < r_cnt:
                    x01, x23 = ld_global_nc_v2_u32(x_addr)
                    f0, f1 = bf16x2_to_f32x2(x01)
                    f2, f3 = bf16x2_to_f32x2(x23)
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
                    st_global_wb_u32(aq_addr, packed)
                    if lane == Int32(0):
                        st_global_f32(asc_addr, amax * Float32(_INV_127_X_32))

                    x_addr = x_addr + x_row_b
                    aq_addr = aq_addr + k_i64
                    asc_addr = asc_addr + Int64(4)
                    i += Int32(1)
            task += step

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, aq: cute.Pointer,
        asc: cute.Pointer, rows: Int32, k: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            num_kb = k >> Int32(7)
            row_workers = max(Int32(1), min(rows, (cta_limit * Int32(8)) // num_kb))
            total_tasks = (row_workers * num_kb + Int32(7)) >> Int32(3)
            grid_x = min(total_tasks, cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(x, suh, aq, asc, rows, k, row_workers).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream,
            )


class V41WoAQuantA8:
    """M-chunked column-first inverse RoPE + 8-slice ``suh[g]`` + ``H128 -> L2-hot INT8 aq_chunk``."""

    @cute.kernel
    def kernel(
        self, x_p: cute.Pointer, freq_p: cute.Pointer, suh_ptrs_p: cute.Pointer,
        aq_p: cute.Pointer, asc_p: cute.Pointer, m_off: Int32, cur_rows: Int32, row_workers: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))

        x_ptr = Int64(x_p.toint())
        freq_ptr = Int64(freq_p.toint())
        suh_ptrs = Int64(suh_ptrs_p.toint())
        aq_ptr = Int64(aq_p.toint())
        asc_ptr = Int64(asc_p.toint())
        cur_rows_i64 = cur_rows.to(Int64)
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

            per = cur_rows // row_workers
            rem = cur_rows - per * row_workers
            r_start = worker * per + min(worker, rem)
            r_cnt = per + (worker < rem).to(Int32)

            g_r0 = m_off + r_start
            x_addr = x_ptr + (g_r0.to(Int64) * Int64(32768) + col_in_x.to(Int64)) * Int64(2)
            f_addr = freq_ptr + g_r0.to(Int64) * Int64(64 * 4) + f_col_off
            aq_addr = aq_ptr + (slice_g.to(Int64) * cur_rows_i64 + r_start.to(Int64)) * Int64(4096) + col_in_slice.to(Int64)
            asc_addr = asc_ptr + ((slice_g.to(Int64) * Int64(32) + kb.to(Int64)) * cur_rows_i64 + r_start.to(Int64)) * Int64(4)

            i = Int32(0)
            while i < r_cnt:
                h0, h1, h2, h3 = inv_rope_suh_h128_quad_f32_hoisted(
                    x_addr, f_addr, sh0, sh1, sh2, sh3, do_rope, lane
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
                st_global_wb_u32(aq_addr, packed)
                if lane == Int32(0):
                    st_global_f32(asc_addr, amax * Float32(_INV_127_X_32))

                x_addr = x_addr + Int64(32768 * 2)
                f_addr = f_addr + Int64(64 * 4)
                aq_addr = aq_addr + Int64(4096)
                asc_addr = asc_addr + Int64(4)
                i += Int32(1)
            task += step

    @cute.jit
    def __call__(
        self, x: cute.Pointer, frequencies: cute.Pointer, suh_ptrs: cute.Pointer,
        aq: cute.Pointer, asc: cute.Pointer, m_off: Int32, cur_rows: Int32,
        cta_limit: Int32, stream: cuda.CUstream,
    ):
        if cur_rows > Int32(0):
            row_workers = max(Int32(1), min(cur_rows, cta_limit // Int32(32)))
            grid_x = min(row_workers * Int32(32), cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(x, frequencies, suh_ptrs, aq, asc, m_off, cur_rows, row_workers).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream,
            )


# ---------------------------------------------------------------------------
# 2. Launch 2 TMA-B A8 GEMM (256x128x128 SK, 128x128x128 SK, 64x128)
# ---------------------------------------------------------------------------

class V41PrefillA8:
    """SM120 TMA-B A8 INT8 IMMA prefill (``192x128_sk``, ``128x128_sk``, ``64x128``) with fused H128+svh or raw_f32."""

    def __init__(
        self,
        bits: int,
        side: int,
        out_f32: bool = False,
        wo_a_mode: bool = False,
        out_raw_f32: bool = False,
    ):
        if bits not in (3, 4, 5, 6, 8):
            raise ValueError(f"Unsupported MUL1 bits={bits}")
        if side not in (1, 2):
            raise ValueError(f"Unsupported side={side}")
        if wo_a_mode and out_raw_f32:
            raise ValueError("wo_a_mode does not support out_raw_f32")
        self.bits = int(bits)
        self.side = int(side)
        self.input_units = self.side == 2
        self.out_raw_f32 = bool(out_raw_f32)
        self.out_f32 = bool(out_f32) or self.out_raw_f32
        self.wo_a_mode = bool(wo_a_mode)
        self.has_p192 = (not self.wo_a_mode) and (self.bits >= 5)
        self.tile_bytes = 32 * self.bits
        self.k16_stride = 8 * self.tile_bytes
        (
            self.full192_b_bytes,
            self.p192_stage,
            self.bar192_off,
            self.flag192_off,
            self.epi192_off,
            self.smem192_bytes,
        ) = _a8_p192_layout(self.bits)
        (
            self.full_b_bytes,
            self.p128_stage,
            self.bar128_off,
            self.flag128_off,
            self.epi128_off,
            self.smem128_bytes,
            self.p128_stages,
        ) = _a8_p128_layout(self.bits)
        (
            self.half_bytes,
            self.p64_stage,
            self.bar64_off,
            self.epi64_off,
            self.smem64_bytes,
            self.p64_stages,
        ) = _a8_p64_layout(self.bits)

    def _storage_bytes(self, nbytes: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, nbytes], 1024],
        }
        return cute.struct(Storage)

    # ------------------------------------------------------------------ #
    # Warp-Specialized 384-thread (48/232 regs!) BM=192, BN=128, BK=128 A8
    # ------------------------------------------------------------------ #

    @cute.jit
    def _p192_producer_seg(
        self,
        ring: Int32,
        bar_a_full: Int32,
        bar_b_full: Int32,
        bar_empty: Int32,
        smem_a_local: Int32,
        ptid: Int32,
        aq_p: cute.Pointer,
        asc_p: cute.Pointer,
        w_root_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        m_block: Int32,
        nb_glob: Int32,
        r_p: Int32,
        c_p: Int32,
        kb_lo: Int32,
        kb_hi: Int32,
        p_step: Int32,
    ) -> Int32:
        aq_ptr = Int64(aq_p.toint())
        asc_ptr = Int64(asc_p.toint())
        w_root_ptr = Int64(w_root_p.toint())
        rows_i64 = rows.to(Int64)
        if cutlass.const_expr(self.wo_a_mode):
            k_i64 = Int64(4096)
            unit_byte_stride = Int64((4096 // 16 * 8) * self.tile_bytes)
            kb_byte_stride = Int64(64 * self.tile_bytes)
            slice_g = nb_glob >> Int32(3)
            nb_in = nb_glob & Int32(7)
            payload_ptr = ld_global_nc_i64(w_root_ptr + slice_g.to(Int64) * Int64(8))
            aq_slice = aq_ptr + slice_g.to(Int64) * rows_i64 * Int64(4096)
            asc_slice = asc_ptr + slice_g.to(Int64) * Int64(32) * rows_i64 * Int64(4)
        else:
            k_i64 = k.to(Int64)
            if cutlass.const_expr(self.input_units):
                unit_byte_stride = Int64(64 * self.tile_bytes)
                kb_byte_stride = (n >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
            else:
                unit_byte_stride = (k >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                kb_byte_stride = Int64(64 * self.tile_bytes)
            nb_in = nb_glob
            payload_ptr = w_root_ptr
            aq_slice = aq_ptr
            asc_slice = asc_ptr

        m_row0 = m_block * Int32(192) + r_p
        r32_b = k_i64 * Int64(32)
        x0 = (
            aq_slice
            + m_row0.to(Int64) * k_i64
            + kb_lo.to(Int64) * Int64(128)
            + (c_p * Int32(16)).to(Int64)
        )
        w_base = payload_ptr + nb_in.to(Int64) * unit_byte_stride + kb_lo.to(Int64) * kb_byte_stride
        asc_r0 = m_block * Int32(192) + ptid
        asc_r1 = asc_r0 + Int32(128)
        r_max = max(Int32(0), rows - Int32(1))

        kb = kb_lo
        while kb < kb_hi:
            slot = p_step & Int32(1)
            par = ((p_step >> Int32(1)) & Int32(1)) ^ Int32(1)
            _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
            s_off = slot * Int32(self.p192_stage)

            if ptid == Int32(0):
                bar_b = bar_b_full + slot * Int32(8)
                _mbar_arrive_expect_tx(bar_b, Int32(self.full192_b_bytes))
                cp_async_bulk_g2s_mbar(
                    ring + s_off + Int32(_A8_P192_B_IN_STAGE),
                    w_base,
                    Int32(self.full192_b_bytes),
                    bar_b,
                )

            xa = x0
            sz0 = (m_row0 < rows).to(Int32) * Int32(16)
            sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
            _cp_async4_x2_nocommit(smem_a_local + s_off, 0, xa, xa + r32_b, 0, sz0, sz1)
            _cp_async4_x2_nocommit(smem_a_local + s_off, _A8_P192_A_HALF, xa, xa + r32_b, 64, sz0, sz1)

            xa = xa + r32_b + r32_b
            sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
            sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
            _cp_async4_x2_nocommit(smem_a_local + s_off, 4096, xa, xa + r32_b, 0, sz2, sz3)
            _cp_async4_x2_nocommit(smem_a_local + s_off, _A8_P192_A_HALF + 4096, xa, xa + r32_b, 64, sz2, sz3)

            xa = xa + r32_b + r32_b
            sz4 = ((m_row0 + Int32(128)) < rows).to(Int32) * Int32(16)
            sz5 = ((m_row0 + Int32(160)) < rows).to(Int32) * Int32(16)
            _cp_async4_x2_nocommit(smem_a_local + s_off, 8192, xa, xa + r32_b, 0, sz4, sz5)
            _cp_async4_x2_nocommit(smem_a_local + s_off, _A8_P192_A_HALF + 8192, xa, xa + r32_b, 64, sz4, sz5)

            asc_kb = asc_slice + kb.to(Int64) * rows_i64 * Int64(4)
            cp_async4_b4_pred_nocommit(
                ring + s_off + Int32(_A8_P192_A_BYTES) + ptid * Int32(4),
                asc_kb + min(asc_r0, r_max).to(Int64) * Int64(4),
                (asc_r0 < rows).to(Int32) * Int32(4),
            )
            if ptid < Int32(64):
                cp_async4_b4_pred_nocommit(
                    ring + s_off + Int32(_A8_P192_A_BYTES + 512) + ptid * Int32(4),
                    asc_kb + min(asc_r1, r_max).to(Int64) * Int64(4),
                    (asc_r1 < rows).to(Int32) * Int32(4),
                )
            _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))

            p_step += Int32(1)
            x0 = x0 + Int64(128)
            w_base = w_base + kb_byte_stride
            kb += Int32(1)
        return p_step

    @cute.jit
    def _p192_consumer_seg(
        self,
        total: cute.Tensor,
        ring: Int32,
        kb_lo: Int32,
        kb_hi: Int32,
        c_step: Int32,
    ) -> Int32:
        magic = Uint32(A8_MAGIC_BITS)
        total.fill(Float32(0.0))

        tid_c = Int32(cute.arch.thread_idx()[0])
        lane = tid_c & Int32(31)
        b_cur = cute.make_rmem_tensor((8, 2), Uint32)
        b_nxt = cute.make_rmem_tensor((4 if cutlass.const_expr(self.bits == 8) else 8, 2), Uint32)

        sl0 = c_step & Int32(1)
        par0 = (c_step >> Int32(1)) & Int32(1)
        _mbar_wait_ticks(ring + Int32(self.bar192_off + 8 * _A8_P192_STAGES) + sl0 * Int32(8), par0)
        bc0 = ring + sl0 * Int32(self.p192_stage) + Int32(_A8_P192_B_IN_STAGE) + (tid_c >> Int32(5)) * Int32(self.tile_bytes)
        i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)
        for k16 in cutlass.range_constexpr(8):
            wl, wm, wh = mul1_smem_load_words(
                bc0 + Int32(k16 * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
            )
            b_cur[k16, 0], b_cur[k16, 1] = mul1_words_to_s8x4x2(wl, wm, wh, s2, self.bits)

        c_end = c_step + (kb_hi - kb_lo)
        while c_step < c_end:
            slot = c_step & Int32(1)
            par = (c_step >> Int32(1)) & Int32(1)
            _mbar_wait_ticks(ring + Int32(self.bar192_off) + slot * Int32(8), par)

            a_base = ring + slot * Int32(self.p192_stage)
            lrow = lane & Int32(15)
            lchunk = lane >> Int32(4)
            row_lane = lane >> Int32(2)
            ap0 = a_base + lrow * Int32(64) + (lchunk ^ ((lrow >> Int32(1)) & Int32(3))) * Int32(16)
            ap1 = ap0 ^ Int32(32)
            asc_smem = a_base + Int32(_A8_P192_A_BYTES)
            has_next = (c_step + Int32(1)) < c_end
            n_step = c_step + Int32(1)
            n_sl = n_step & Int32(1)
            bc_nxt = (
                ring + n_sl * Int32(self.p192_stage) + Int32(_A8_P192_B_IN_STAGE)
                + (Int32(cute.arch.thread_idx()[0]) >> Int32(5)) * Int32(self.tile_bytes)
            )

            for mb in cutlass.range_constexpr(12):
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, mb * 1024)
                d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b_cur[0, 0], b_cur[1, 0])
                e0, e1, e2, e3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b_cur[0, 1], b_cur[1, 1])

                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap1, mb * 1024)
                d0, d1, d2, d3 = imma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b_cur[2, 0], b_cur[3, 0])
                e0, e1, e2, e3 = imma_m16n8k32_s8(e0, e1, e2, e3, a0, a1, a2, a3, b_cur[2, 1], b_cur[3, 1])

                # Cross-stage zero-bubble B-decode: wait bar_b[n_sl] at mb==4 (256+ cyc after bar_empty!).
                if cutlass.const_expr(self.bits == 8):
                    # K=8 uses a 4-slice staging buffer (saves 8 live regs in 192x128_sk -> 0 spills):
                    # decode k16=0..3 at mb=4,6,8,10; at mb==11 retire b_cur[0..3] after use and decode k16=4..5,
                    # then retire b_cur[4..7] after use and decode k16=6..7 directly into b_cur[6..7].
                    if cutlass.const_expr(mb in (4, 6, 8, 10)):
                        if has_next:
                            if cutlass.const_expr(mb == 4):
                                n_par = (n_step >> Int32(1)) & Int32(1)
                                _mbar_wait_ticks(ring + Int32(self.bar192_off + 8 * _A8_P192_STAGES) + n_sl * Int32(8), n_par)
                            k_idx = (mb - 4) // 2
                            wl, wm, wh = mul1_smem_load_words(
                                bc_nxt + Int32(k_idx * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                            )
                            b_nxt[k_idx, 0], b_nxt[k_idx, 1] = mul1_words_to_s8x4x2(wl, wm, wh, s2, self.bits)
                    elif cutlass.const_expr(mb == 11):
                        if has_next:
                            for k_cp in cutlass.range_constexpr(4):
                                b_cur[k_cp, 0] = b_nxt[k_cp, 0]
                                b_cur[k_cp, 1] = b_nxt[k_cp, 1]
                            for k_off in cutlass.range_constexpr(2):
                                wl, wm, wh = mul1_smem_load_words(
                                    bc_nxt + Int32((4 + k_off) * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                                )
                                b_nxt[k_off, 0], b_nxt[k_off, 1] = mul1_words_to_s8x4x2(wl, wm, wh, s2, self.bits)
                else:
                    if cutlass.const_expr(mb >= 4):
                        if has_next:
                            if cutlass.const_expr(mb == 4):
                                n_par = (n_step >> Int32(1)) & Int32(1)
                                _mbar_wait_ticks(ring + Int32(self.bar192_off + 8 * _A8_P192_STAGES) + n_sl * Int32(8), n_par)
                            wl, wm, wh = mul1_smem_load_words(
                                bc_nxt + Int32((mb - 4) * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                            )
                            b_nxt[mb - 4, 0], b_nxt[mb - 4, 1] = mul1_words_to_s8x4x2(wl, wm, wh, s2, self.bits)

                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, mb * 1024 + _A8_P192_A_HALF)
                d0, d1, d2, d3 = imma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b_cur[4, 0], b_cur[5, 0])
                e0, e1, e2, e3 = imma_m16n8k32_s8(e0, e1, e2, e3, a0, a1, a2, a3, b_cur[4, 1], b_cur[5, 1])

                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap1, mb * 1024 + _A8_P192_A_HALF)
                s0 = ld_shared_f32(asc_smem + (Int32(mb * 16) + row_lane) * Int32(4))
                s1 = ld_shared_f32(asc_smem + (Int32(mb * 16 + 8) + row_lane) * Int32(4))

                d0, d1, d2, d3 = imma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b_cur[6, 0], b_cur[7, 0])
                e0, e1, e2, e3 = imma_m16n8k32_s8(e0, e1, e2, e3, a0, a1, a2, a3, b_cur[6, 1], b_cur[7, 1])

                if cutlass.const_expr(self.bits == 8 and mb == 11):
                    if has_next:
                        b_cur[4, 0] = b_nxt[0, 0]
                        b_cur[4, 1] = b_nxt[0, 1]
                        b_cur[5, 0] = b_nxt[1, 0]
                        b_cur[5, 1] = b_nxt[1, 1]
                        for k_hi in cutlass.range_constexpr(2):
                            wl, wm, wh = mul1_smem_load_words(
                                bc_nxt + Int32((6 + k_hi) * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                            )
                            b_cur[6 + k_hi, 0], b_cur[6 + k_hi, 1] = mul1_words_to_s8x4x2(wl, wm, wh, s2, self.bits)

                total[mb, 0, 0] = a8_rescale(total[mb, 0, 0], d0, s0)
                total[mb, 0, 1] = a8_rescale(total[mb, 0, 1], d1, s0)
                total[mb, 0, 2] = a8_rescale(total[mb, 0, 2], d2, s1)
                total[mb, 0, 3] = a8_rescale(total[mb, 0, 3], d3, s1)
                total[mb, 1, 0] = a8_rescale(total[mb, 1, 0], e0, s0)
                total[mb, 1, 1] = a8_rescale(total[mb, 1, 1], e1, s0)
                total[mb, 1, 2] = a8_rescale(total[mb, 1, 2], e2, s1)
                total[mb, 1, 3] = a8_rescale(total[mb, 1, 3], e3, s1)
                if cutlass.const_expr(mb == 11):
                    _mbar_arrive_release_tma(ring + Int32(self.bar192_off + 16 * _A8_P192_STAGES) + slot * Int32(8))

            if cutlass.const_expr(self.bits != 8):
                for k16 in cutlass.range_constexpr(8):
                    b_cur[k16, 0] = b_nxt[k16, 0]
                    b_cur[k16, 1] = b_nxt[k16, 1]
            c_step += Int32(1)
        return c_step

    @cute.jit
    def _p192_epilogue_direct(
        self,
        total: cute.Tensor,
        epi_base: Int32,
        svh_or_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        n_out_i64: Int64,
        rows: Int32,
        out_m_off: Int32,
        m_block: Int32,
        nb_glob: Int32,
        cw: Int32,
        lane: Int32,
    ):
        row_lane = lane >> Int32(2)
        col_pair = (lane & Int32(3)) * Int32(2)
        epi_w_r0 = epi_base + row_lane * Int32(_EPI_ROW_BYTES) + (cw * Int32(16) + col_pair) * Int32(4)
        out_ptr = Int64(out_p.toint())
        out_col = nb_glob * Int32(128) + lane * Int32(4)
        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
        if cutlass.const_expr(not self.out_raw_f32):
            svh_root_ptr = Int64(svh_or_ptrs_p.toint())
            if cutlass.const_expr(self.wo_a_mode):
                slice_g = nb_glob >> Int32(3)
                nb_in = nb_glob & Int32(7)
                svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
                sv_col = nb_in * Int32(128) + lane * Int32(4)
            else:
                svh_ptr = svh_root_ptr
                sv_col = out_col

            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
            sv0, sv1 = f16x2_to_f32x2(sv01)
            sv2, sv3 = f16x2_to_f32x2(sv23)

        row_m0 = m_block * Int32(192)
        for mb in cutlass.range_constexpr(12):
            st_shared_v2_f32_offset(epi_w_r0, 0, total[mb, 0, 0], total[mb, 0, 1])
            st_shared_v2_f32_offset(epi_w_r0, 32, total[mb, 1, 0], total[mb, 1, 1])
            st_shared_v2_f32_offset(epi_w_r0, 8 * _EPI_ROW_BYTES, total[mb, 0, 2], total[mb, 0, 3])
            st_shared_v2_f32_offset(epi_w_r0, 8 * _EPI_ROW_BYTES + 32, total[mb, 1, 2], total[mb, 1, 3])
            bar_sync_named(1, _A8_P192_CONS_THREADS)

            for rh in cutlass.range(2, unroll=1):
                r_loc = cw + rh * Int32(8)
                r_in = row_m0 + Int32(mb * 16) + r_loc
                if r_in < rows:
                    v0, v1, v2, v3 = ld_shared_v4_f32(
                        epi_base + r_loc * Int32(_EPI_ROW_BYTES) + lane * Int32(16)
                    )
                    g_row = out_m_off + r_in
                    if cutlass.const_expr(self.out_raw_f32):
                        st_global_cs_v4_f32(
                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                            v0, v1, v2, v3,
                        )
                    else:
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
            bar_sync_named(1, _A8_P192_CONS_THREADS)

    # ------------------------------------------------------------------ #
    # Kernel 1: BM=192, BN=128, BK=128 Single-Launch Hybrid DP + SK A8
    # ------------------------------------------------------------------ #

    @cute.kernel
    def prefill_192x128_sk(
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
        out_m_off: Int32,
        m_tiles: Int32,
        swizzle_cfg: Int32,
        dp_tiles: Int32,
        sk_tiles: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem192_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0):
            bar_a0 = ring + Int32(self.bar192_off)
            bar_b0 = bar_a0 + Int32(8 * _A8_P192_STAGES)
            bar_e0 = bar_b0 + Int32(8 * _A8_P192_STAGES)
            for s in cutlass.range_constexpr(_A8_P192_STAGES):
                _mbar_init(bar_a0 + Int32(8 * s), Int32(_A8_P192_PROD_THREADS))
                _mbar_init(bar_b0 + Int32(8 * s), Int32(1))
                _mbar_init(bar_e0 + Int32(8 * s), Int32(_A8_P192_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        if tid >= Int32(_A8_P192_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A8_P192_PROD_REGS)
            bar_a_full = ring + Int32(self.bar192_off)
            bar_b_full = bar_a_full + Int32(8 * _A8_P192_STAGES)
            bar_empty = bar_b_full + Int32(8 * _A8_P192_STAGES)
            bid = Int32(cute.arch.block_idx()[0])
            grid_n = Int32(cute.arch.grid_dim()[0])
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            sk_w = sk_tiles * num_kb
            n_ctas = min(grid_n, min(sk_w, sk_tiles * Int32(6)))
            s_it = Int32(0)
            e_it = Int32(0)
            if sk_tiles > Int32(0) and bid < n_ctas:
                s_it = (bid * sk_w) // n_ctas
                e_it = ((bid + Int32(1)) * sk_w) // n_ctas
            ptid = tid - Int32(_A8_P192_CONS_THREADS)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_local = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)

            p_step = Int32(0)
            p_task = bid
            cur = s_it
            while p_task < dp_tiles or cur < e_it:
                tile_id = Int32(0)
                kb_lo = Int32(0)
                kb_hi = Int32(0)
                if p_task < dp_tiles:
                    tile_id = p_task
                    kb_lo = Int32(0)
                    kb_hi = num_kb
                    p_task += grid_n
                else:
                    loc_t = cur // num_kb
                    t_lo = loc_t * num_kb
                    seg_e = min(e_it, t_lo + num_kb)
                    tile_id = dp_tiles + loc_t
                    kb_lo = cur - t_lo
                    kb_hi = seg_e - t_lo
                    cur = seg_e
                m_block, nb_glob = _swizzle_tile(tile_id, m_tiles, n128, swizzle_cfg)
                p_step = self._p192_producer_seg(
                    ring, bar_a_full, bar_b_full, bar_empty, smem_a_local, ptid,
                    aq_p, asc_p, payload_or_ptrs_p, rows, k, n,
                    m_block, nb_glob, r_p, c_p, kb_lo, kb_hi, p_step,
                )
        else:
            cute.arch.warpgroup_reg_alloc(_A8_P192_CONS_REGS)
            if Int32(cute.arch.thread_idx()[0]) == Int32(0):
                bid0 = Int32(cute.arch.block_idx()[0])
                grid_n0 = Int32(cute.arch.grid_dim()[0])
                num_kb0 = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
                sk_w0 = sk_tiles * num_kb0
                n_ctas0 = min(grid_n0, min(sk_w0, sk_tiles * Int32(6)))
                s_it0 = Int32(0)
                e_it0 = Int32(0)
                if sk_tiles > Int32(0) and bid0 < n_ctas0:
                    s_it0 = (bid0 * sk_w0) // n_ctas0
                    e_it0 = ((bid0 + Int32(1)) * sk_w0) // n_ctas0
                st_shared_u32(ring + Int32(self.flag192_off + 4), bid0.to(Uint32))    # c_task
                st_shared_u32(ring + Int32(self.flag192_off + 8), s_it0.to(Uint32))   # cur
                st_shared_u32(ring + Int32(self.flag192_off + 12), e_it0.to(Uint32))  # e_it
                st_shared_u32(ring + Int32(self.flag192_off + 16), Uint32(0))         # c_step
                st_shared_u32(ring + Int32(self.flag192_off + 24), Uint32(0))         # kb_lo
                st_shared_u32(ring + Int32(self.flag192_off + 28), Uint32(0))         # kb_hi
            bar_sync_named(1, _A8_P192_CONS_THREADS)

            total = cute.make_rmem_tensor((12, 2, 4), Float32)

            while (
                ld_shared_u32(ring + Int32(self.flag192_off + 4)).to(Int32) < dp_tiles
                or ld_shared_u32(ring + Int32(self.flag192_off + 8)).to(Int32) < ld_shared_u32(ring + Int32(self.flag192_off + 12)).to(Int32)
            ):
                # Thread 0 moves on only after every thread has read the loop condition: one that read it late, on the last
                # tile, would leave the loop and the others would wait for it at the next barrier forever.
                bar_sync_named(1, _A8_P192_CONS_THREADS)
                if Int32(cute.arch.thread_idx()[0]) == Int32(0):
                    # The steps of the segment before this one.
                    c_step0 = (
                        ld_shared_u32(ring + Int32(self.flag192_off + 16))
                        + ld_shared_u32(ring + Int32(self.flag192_off + 28))
                        - ld_shared_u32(ring + Int32(self.flag192_off + 24))
                    )
                    c_task0 = ld_shared_u32(ring + Int32(self.flag192_off + 4)).to(Int32)
                    cur0 = ld_shared_u32(ring + Int32(self.flag192_off + 8)).to(Int32)
                    e_it0 = ld_shared_u32(ring + Int32(self.flag192_off + 12)).to(Int32)
                    grid_n0 = Int32(cute.arch.grid_dim()[0])
                    num_kb0 = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
                    tile_id0 = Int32(0)
                    kb_lo0 = Int32(0)
                    kb_hi0 = Int32(0)
                    if c_task0 < dp_tiles:
                        tile_id0 = c_task0
                        kb_lo0 = Int32(0)
                        kb_hi0 = num_kb0
                        c_task0 = c_task0 + grid_n0
                    else:
                        loc_t0 = cur0 // num_kb0
                        t_lo0 = loc_t0 * num_kb0
                        seg_e0 = min(e_it0, t_lo0 + num_kb0)
                        tile_id0 = dp_tiles + loc_t0
                        kb_lo0 = cur0 - t_lo0
                        kb_hi0 = seg_e0 - t_lo0
                        cur0 = seg_e0
                    st_shared_u32(ring + Int32(self.flag192_off + 4), c_task0.to(Uint32))
                    st_shared_u32(ring + Int32(self.flag192_off + 8), cur0.to(Uint32))
                    st_shared_u32(ring + Int32(self.flag192_off + 16), c_step0)
                    st_shared_u32(ring + Int32(self.flag192_off + 20), tile_id0.to(Uint32))
                    st_shared_u32(ring + Int32(self.flag192_off + 24), kb_lo0.to(Uint32))
                    st_shared_u32(ring + Int32(self.flag192_off + 28), kb_hi0.to(Uint32))
                bar_sync_named(1, _A8_P192_CONS_THREADS)

                self._p192_consumer_seg(
                    total, ring,
                    ld_shared_u32(ring + Int32(self.flag192_off + 24)).to(Int32),
                    ld_shared_u32(ring + Int32(self.flag192_off + 28)).to(Int32),
                    ld_shared_u32(ring + Int32(self.flag192_off + 16)).to(Int32),
                )
                tid_e = Int32(cute.arch.thread_idx()[0])
                tile_id = ld_shared_u32(ring + Int32(self.flag192_off + 20)).to(Int32)
                kb_lo = ld_shared_u32(ring + Int32(self.flag192_off + 24)).to(Int32)
                kb_hi = ld_shared_u32(ring + Int32(self.flag192_off + 28)).to(Int32)
                n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
                num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
                m_block, nb_glob = _swizzle_tile(tile_id, m_tiles, n128, swizzle_cfg)
                lane = tid_e & Int32(31)
                cw = tid_e >> Int32(5)
                n_out_i64 = Int64(8192) if cutlass.const_expr(self.wo_a_mode) else n.to(Int64)

                if kb_lo == Int32(0) and kb_hi == num_kb:
                    self._p192_epilogue_direct(
                        total, ring + Int32(self.epi192_off), svh_or_ptrs_p, out_p, n_out_i64,
                        rows, out_m_off, m_block, nb_glob, cw, lane,
                    )
                else:
                    bid = Int32(cute.arch.block_idx()[0])
                    grid_n = Int32(cute.arch.grid_dim()[0])
                    sk_w = sk_tiles * num_kb
                    n_ctas = min(grid_n, min(sk_w, sk_tiles * Int32(6)))
                    flag_smem = ring + Int32(self.flag192_off)
                    row_lane = lane >> Int32(2)
                    col_pair = (lane & Int32(3)) * Int32(2)
                    partial_ptr = Int64(partial_p.toint())
                    my_slot = (n_ctas + bid) if kb_lo == Int32(0) else bid
                    p_slot = partial_ptr + my_slot.to(Int64) * Int64(98304)  # 192*128*4
                    col_n0_b = (cw * Int32(16) + col_pair) * Int32(4)
                    col_n1_b = col_n0_b + Int32(32)
                    for mb in cutlass.range_constexpr(12):
                        r0_loc = Int32(mb * 16) + row_lane
                        r1_loc = r0_loc + Int32(8)
                        p_r0 = p_slot + r0_loc.to(Int64) * Int64(512)
                        st_global_cg_v2_f32(p_r0 + col_n0_b.to(Int64), total[mb, 0, 0], total[mb, 0, 1])
                        st_global_cg_v2_f32(p_r0 + col_n1_b.to(Int64), total[mb, 1, 0], total[mb, 1, 1])
                        p_r1 = p_slot + r1_loc.to(Int64) * Int64(512)
                        st_global_cg_v2_f32(p_r1 + col_n0_b.to(Int64), total[mb, 0, 2], total[mb, 0, 3])
                        st_global_cg_v2_f32(p_r1 + col_n1_b.to(Int64), total[mb, 1, 2], total[mb, 1, 3])

                    counter_ptr = Int64(counter_p.toint())
                    loc_t = tile_id - dp_tiles
                    t_lo_i32 = loc_t * num_kb
                    t_hi_i32 = t_lo_i32 + num_kb
                    b_first = ((t_lo_i32 + Int32(1)) * n_ctas + sk_w - Int32(1)) // sk_w - Int32(1)
                    b_last = (t_hi_i32 * n_ctas - Int32(1)) // sk_w
                    n_contrib = b_last - b_first + Int32(1)

                    bar_sync_named(1, _A8_P192_CONS_THREADS)
                    if tid_e == Int32(0):
                        fence_acq_rel_gpu()
                        c_addr = counter_ptr + loc_t.to(Int64) * Int64(4)
                        old = atom_global_acq_rel_add_u32(c_addr, Uint32(1))
                        is_last = (old == (n_contrib - Int32(1)).to(Uint32)).to(Int32)
                        if is_last != Int32(0):
                            st_global_release_u32(c_addr, Uint32(0))
                        st_shared_u32(flag_smem, Uint32(is_last))
                    bar_sync_named(1, _A8_P192_CONS_THREADS)

                    if ld_shared_u32(flag_smem) != Uint32(0):
                        out_ptr = Int64(out_p.toint())
                        out_col = nb_glob * Int32(128) + lane * Int32(4)
                        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                        if cutlass.const_expr(not self.out_raw_f32):
                            svh_root_ptr = Int64(svh_or_ptrs_p.toint())
                            if cutlass.const_expr(self.wo_a_mode):
                                slice_g = nb_glob >> Int32(3)
                                nb_in = nb_glob & Int32(7)
                                svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
                                sv_col = nb_in * Int32(128) + lane * Int32(4)
                            else:
                                svh_ptr = svh_root_ptr
                                sv_col = out_col
                            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
                            sv0, sv1 = f16x2_to_f32x2(sv01)
                            sv2, sv3 = f16x2_to_f32x2(sv23)

                        row_m0 = m_block * Int32(192)
                        p_first_base = (
                            partial_ptr
                            + (n_ctas.to(Int64) + b_first.to(Int64)) * Int64(98304)
                            + (lane * Int32(16)).to(Int64)
                        )
                        p_rest_base = partial_ptr + (lane * Int32(16)).to(Int64)
                        for r_iter in cutlass.range(24, unroll=1):
                            r_loc = r_iter * Int32(8) + cw
                            r_in = row_m0 + r_loc
                            if r_in < rows:
                                r_off = r_loc.to(Int64) * Int64(512)
                                acc0, acc1, acc2, acc3 = ld_global_cg_v4_f32(p_first_base + r_off)
                                bc_idx = b_first + Int32(1)
                                while bc_idx <= b_last:
                                    v0, v1, v2, v3 = ld_global_cg_v4_f32(
                                        p_rest_base + bc_idx.to(Int64) * Int64(98304) + r_off
                                    )
                                    acc0 = acc0 + v0
                                    acc1 = acc1 + v1
                                    acc2 = acc2 + v2
                                    acc3 = acc3 + v3
                                    bc_idx += Int32(1)
                                g_row = out_m_off + r_in
                                if cutlass.const_expr(self.out_raw_f32):
                                    st_global_cs_v4_f32(
                                        out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                        acc0, acc1, acc2, acc3,
                                    )
                                else:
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
                    bar_sync_named(1, _A8_P192_CONS_THREADS)

    # ------------------------------------------------------------------ #
    # Shared helpers + Kernel 2: BM=128, BN=128, BK=128 Hybrid DP+SK A8
    # ------------------------------------------------------------------ #

    @cute.jit
    def _p128_producer_seg(
        self,
        ring: Int32,
        bar_a_full: Int32,
        bar_b_full: Int32,
        bar_empty: Int32,
        smem_a_local: Int32,
        ptid: Int32,
        aq_p: cute.Pointer,
        asc_p: cute.Pointer,
        w_root_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        m_block: Int32,
        nb_glob: Int32,
        r_p: Int32,
        c_p: Int32,
        kb_lo: Int32,
        kb_hi: Int32,
        p_step: Int32,
    ) -> Int32:
        aq_ptr = Int64(aq_p.toint())
        asc_ptr = Int64(asc_p.toint())
        w_root_ptr = Int64(w_root_p.toint())
        rows_i64 = rows.to(Int64)
        if cutlass.const_expr(self.wo_a_mode):
            k_i64 = Int64(4096)
            unit_byte_stride = Int64((4096 // 16 * 8) * self.tile_bytes)
            kb_byte_stride = Int64(64 * self.tile_bytes)
            slice_g = nb_glob >> Int32(3)
            nb_in = nb_glob & Int32(7)
            payload_ptr = ld_global_nc_i64(w_root_ptr + slice_g.to(Int64) * Int64(8))
            aq_slice = aq_ptr + slice_g.to(Int64) * rows_i64 * Int64(4096)
            asc_slice = asc_ptr + slice_g.to(Int64) * Int64(32) * rows_i64 * Int64(4)
        else:
            k_i64 = k.to(Int64)
            if cutlass.const_expr(self.input_units):
                unit_byte_stride = Int64(64 * self.tile_bytes)
                kb_byte_stride = (n >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
            else:
                unit_byte_stride = (k >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                kb_byte_stride = Int64(64 * self.tile_bytes)
            nb_in = nb_glob
            payload_ptr = w_root_ptr
            aq_slice = aq_ptr
            asc_slice = asc_ptr

        m_row0 = m_block * Int32(128) + r_p
        r32_b = k_i64 * Int64(32)
        x0 = (
            aq_slice
            + m_row0.to(Int64) * k_i64
            + (kb_lo.to(Int64) * Int64(128))
            + (c_p * Int32(16)).to(Int64)
        )
        w_base = payload_ptr + nb_in.to(Int64) * unit_byte_stride + kb_lo.to(Int64) * kb_byte_stride
        asc_r0 = m_block * Int32(128) + ptid
        r_max = max(Int32(0), rows - Int32(1))

        kb = kb_lo
        while kb < kb_hi:
            if cutlass.const_expr(self.p128_stages == 2):
                slot = p_step & Int32(1)
                par = ((p_step >> Int32(1)) & Int32(1)) ^ Int32(1)
            else:
                slot = p_step % Int32(self.p128_stages)
                par = ((p_step // Int32(self.p128_stages)) & Int32(1)) ^ Int32(1)
            _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
            s_off = slot * Int32(self.p128_stage)

            if ptid == Int32(0):
                bar_b = bar_b_full + slot * Int32(8)
                _mbar_arrive_expect_tx(bar_b, Int32(self.full_b_bytes))
                cp_async_bulk_g2s_mbar(
                    ring + s_off + Int32(_A8_P128_B_IN_STAGE),
                    w_base,
                    Int32(self.full_b_bytes),
                    bar_b,
                )

            xa1 = x0 + r32_b
            xa2 = xa1 + r32_b
            xa3 = xa2 + r32_b
            sz0 = (m_row0 < rows).to(Int32) * Int32(16)
            sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
            sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
            sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
            _cp_async4_x4_nocommit(smem_a_local + s_off, 0, x0, xa1, xa2, xa3, 0, sz0, sz1, sz2, sz3)
            _cp_async4_x4_nocommit(smem_a_local + s_off, 8192, x0, xa1, xa2, xa3, 64, sz0, sz1, sz2, sz3)
            cp_async4_b4_pred_nocommit(
                ring + s_off + Int32(_A8_P128_A_BYTES) + ptid * Int32(4),
                asc_slice + (kb.to(Int64) * rows_i64 + min(asc_r0, r_max).to(Int64)) * Int64(4),
                (asc_r0 < rows).to(Int32) * Int32(4),
            )
            _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))

            p_step += Int32(1)
            x0 = x0 + Int64(128)
            w_base = w_base + kb_byte_stride
            kb += Int32(1)
        return p_step

    @cute.jit
    def _p128_consumer_seg(
        self,
        total: cute.Tensor,
        ring: Int32,
        bar_a_full: Int32,
        bar_b_full: Int32,
        bar_empty: Int32,
        cons_a_off0: Int32,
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

        b_cur = cute.make_rmem_tensor((8, 2), Uint32)
        b_nxt = cute.make_rmem_tensor((8, 2), Uint32)

        if cutlass.const_expr(self.p128_stages == 2):
            sl0 = c_step & Int32(1)
            par0 = (c_step >> Int32(1)) & Int32(1)
        else:
            sl0 = c_step % Int32(self.p128_stages)
            par0 = (c_step // Int32(self.p128_stages)) & Int32(1)
        _mbar_wait_ticks(bar_b_full + sl0 * Int32(8), par0)
        bc0 = ring + sl0 * Int32(self.p128_stage) + Int32(_A8_P128_B_IN_STAGE) + t_off
        for k16 in cutlass.range_constexpr(8):
            wl, wm, wh = mul1_smem_load_words(
                bc0 + Int32(k16 * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
            )
            b_cur[k16, 0], b_cur[k16, 1] = mul1_words_to_s8x4x2(wl, wm, wh, s2, self.bits)

        kb = kb_lo
        while kb < kb_hi:
            if cutlass.const_expr(self.p128_stages == 2):
                slot = c_step & Int32(1)
                par = (c_step >> Int32(1)) & Int32(1)
            else:
                slot = c_step % Int32(self.p128_stages)
                par = (c_step // Int32(self.p128_stages)) & Int32(1)
            _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

            a_base = ring + slot * Int32(self.p128_stage)
            ap0 = a_base + cons_a_off0
            ap1 = ap0 ^ Int32(32)
            asc_smem = a_base + Int32(_A8_P128_A_BYTES)
            has_next = (kb + Int32(1)) < kb_hi
            n_step = c_step + Int32(1)
            if cutlass.const_expr(self.p128_stages == 2):
                n_sl = n_step & Int32(1)
            else:
                n_sl = n_step % Int32(self.p128_stages)
            bc_nxt = ring + n_sl * Int32(self.p128_stage) + Int32(_A8_P128_B_IN_STAGE) + t_off

            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, 0)
            s0 = ld_shared_f32(asc_smem + row_lane * Int32(4))
            s1 = ld_shared_f32(asc_smem + (Int32(8) + row_lane) * Int32(4))

            for mb in cutlass.range_constexpr(8):
                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(ap1, mb * 1024)
                d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b_cur[0, 0], b_cur[1, 0])
                e0, e1, e2, e3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b_cur[0, 1], b_cur[1, 1])

                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, mb * 1024 + _A8_P128_A_HALF)
                d0, d1, d2, d3 = imma_m16n8k32_s8(d0, d1, d2, d3, na0, na1, na2, na3, b_cur[2, 0], b_cur[3, 0])
                e0, e1, e2, e3 = imma_m16n8k32_s8(e0, e1, e2, e3, na0, na1, na2, na3, b_cur[2, 1], b_cur[3, 1])

                # Cross-stage zero-bubble B-decode: ring guarantees n_sl TMA-B is in flight.
                if has_next:
                    if cutlass.const_expr(mb == 0):
                        if cutlass.const_expr(self.p128_stages == 2):
                            n_par = (n_step >> Int32(1)) & Int32(1)
                        else:
                            n_par = (n_step // Int32(self.p128_stages)) & Int32(1)
                        _mbar_wait_ticks(bar_b_full + n_sl * Int32(8), n_par)
                    wl, wm, wh = mul1_smem_load_words(
                        bc_nxt + Int32(mb * self.k16_stride), i_lo_b, i_mid_b, i_hi_b, self.bits
                    )
                    b_nxt[mb, 0], b_nxt[mb, 1] = mul1_words_to_s8x4x2(wl, wm, wh, s2, self.bits)

                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(ap1, mb * 1024 + _A8_P128_A_HALF)
                d0, d1, d2, d3 = imma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b_cur[4, 0], b_cur[5, 0])
                e0, e1, e2, e3 = imma_m16n8k32_s8(e0, e1, e2, e3, a0, a1, a2, a3, b_cur[4, 1], b_cur[5, 1])

                ns0 = ns1 = Float32(0.0)
                if cutlass.const_expr(mb < 7):
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, (mb + 1) * 1024)
                    ns0 = ld_shared_f32(asc_smem + (Int32((mb + 1) * 16) + row_lane) * Int32(4))
                    ns1 = ld_shared_f32(asc_smem + (Int32((mb + 1) * 16 + 8) + row_lane) * Int32(4))

                d0, d1, d2, d3 = imma_m16n8k32_s8(d0, d1, d2, d3, na0, na1, na2, na3, b_cur[6, 0], b_cur[7, 0])
                e0, e1, e2, e3 = imma_m16n8k32_s8(e0, e1, e2, e3, na0, na1, na2, na3, b_cur[6, 1], b_cur[7, 1])

                total[mb, 0, 0] = a8_rescale(total[mb, 0, 0], d0, s0)
                total[mb, 0, 1] = a8_rescale(total[mb, 0, 1], d1, s0)
                total[mb, 0, 2] = a8_rescale(total[mb, 0, 2], d2, s1)
                total[mb, 0, 3] = a8_rescale(total[mb, 0, 3], d3, s1)
                total[mb, 1, 0] = a8_rescale(total[mb, 1, 0], e0, s0)
                total[mb, 1, 1] = a8_rescale(total[mb, 1, 1], e1, s0)
                total[mb, 1, 2] = a8_rescale(total[mb, 1, 2], e2, s1)
                total[mb, 1, 3] = a8_rescale(total[mb, 1, 3], e3, s1)

                if cutlass.const_expr(mb < 7):
                    s0, s1 = ns0, ns1
                else:
                    _mbar_arrive_release_tma(bar_empty + slot * Int32(8))

            for k16 in cutlass.range_constexpr(8):
                b_cur[k16, 0] = b_nxt[k16, 0]
                b_cur[k16, 1] = b_nxt[k16, 1]
            c_step += Int32(1)
            kb += Int32(1)
        return c_step

    @cute.jit
    def _p128_epilogue_direct(
        self,
        total: cute.Tensor,
        epi_base: Int32,
        epi_w_r0: Int32,
        svh_root_ptr: Int64,
        out_ptr: Int64,
        n_out_i64: Int64,
        rows: Int32,
        out_m_off: Int32,
        m_block: Int32,
        nb_glob: Int32,
        cw: Int32,
        lane: Int32,
    ):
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

        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
        if cutlass.const_expr(not self.out_raw_f32):
            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
            sv0, sv1 = f16x2_to_f32x2(sv01)
            sv2, sv3 = f16x2_to_f32x2(sv23)

        row_m0 = m_block * Int32(128)
        for mb in cutlass.range_constexpr(8):
            st_shared_v2_f32_offset(epi_w_r0, 0, total[mb, 0, 0], total[mb, 0, 1])
            st_shared_v2_f32_offset(epi_w_r0, 32, total[mb, 1, 0], total[mb, 1, 1])
            st_shared_v2_f32_offset(epi_w_r0, 8 * _EPI_ROW_BYTES, total[mb, 0, 2], total[mb, 0, 3])
            st_shared_v2_f32_offset(epi_w_r0, 8 * _EPI_ROW_BYTES + 32, total[mb, 1, 2], total[mb, 1, 3])
            bar_sync_named(1, _A8_P128_CONS_THREADS)

            for rh in cutlass.range(2, unroll=1):
                r_loc = cw + rh * Int32(8)
                r_in = row_m0 + Int32(mb * 16) + r_loc
                if r_in < rows:
                    v0, v1, v2, v3 = ld_shared_v4_f32(
                        epi_base + r_loc * Int32(_EPI_ROW_BYTES) + lane * Int32(16)
                    )
                    g_row = out_m_off + r_in
                    if cutlass.const_expr(self.out_raw_f32):
                        st_global_cs_v4_f32(
                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                            v0, v1, v2, v3,
                        )
                    else:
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
            bar_sync_named(1, _A8_P128_CONS_THREADS)

    @cute.kernel
    def prefill_128x128_sk(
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
        out_m_off: Int32,
        m_tiles: Int32,
        swizzle_cfg: Int32,
        dp_tiles: Int32,
        sk_tiles: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem128_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0):
            bar_a0 = ring + Int32(self.bar128_off)
            bar_b0 = bar_a0 + Int32(8 * self.p128_stages)
            bar_e0 = bar_b0 + Int32(8 * self.p128_stages)
            for s in cutlass.range_constexpr(self.p128_stages):
                _mbar_init(bar_a0 + Int32(8 * s), Int32(_A8_P128_PROD_THREADS))
                _mbar_init(bar_b0 + Int32(8 * s), Int32(1))
                _mbar_init(bar_e0 + Int32(8 * s), Int32(_A8_P128_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        if tid >= Int32(_A8_P128_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A8_P128_PROD_REGS)
            bar_a_full = ring + Int32(self.bar128_off)
            bar_b_full = bar_a_full + Int32(8 * self.p128_stages)
            bar_empty = bar_b_full + Int32(8 * self.p128_stages)
            bid = Int32(cute.arch.block_idx()[0])
            grid_n = Int32(cute.arch.grid_dim()[0])
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            sk_w = sk_tiles * num_kb
            n_ctas = min(grid_n, min(sk_w, sk_tiles * Int32(6)))
            s_it = Int32(0)
            e_it = Int32(0)
            if sk_tiles > Int32(0) and bid < n_ctas:
                s_it = (bid * sk_w) // n_ctas
                e_it = ((bid + Int32(1)) * sk_w) // n_ctas
            ptid = tid - Int32(_A8_P128_CONS_THREADS)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_local = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)

            p_step = Int32(0)
            p_task = bid
            cur = s_it
            while p_task < dp_tiles or cur < e_it:
                tile_id = Int32(0)
                kb_lo = Int32(0)
                kb_hi = Int32(0)
                if p_task < dp_tiles:
                    tile_id = p_task
                    kb_lo = Int32(0)
                    kb_hi = num_kb
                    p_task += grid_n
                else:
                    loc_t = cur // num_kb
                    t_lo = loc_t * num_kb
                    seg_e = min(e_it, t_lo + num_kb)
                    tile_id = dp_tiles + loc_t
                    kb_lo = cur - t_lo
                    kb_hi = seg_e - t_lo
                    cur = seg_e
                m_block, nb_glob = _swizzle_tile(tile_id, m_tiles, n128, swizzle_cfg)
                p_step = self._p128_producer_seg(
                    ring, bar_a_full, bar_b_full, bar_empty, smem_a_local, ptid,
                    aq_p, asc_p, payload_or_ptrs_p, rows, k, n,
                    m_block, nb_glob, r_p, c_p, kb_lo, kb_hi, p_step,
                )
        else:
            cute.arch.warpgroup_reg_alloc(_A8_P128_CONS_REGS)
            bar_a_full = ring + Int32(self.bar128_off)
            bar_b_full = bar_a_full + Int32(8 * self.p128_stages)
            bar_empty = bar_b_full + Int32(8 * self.p128_stages)
            flag_smem = ring + Int32(self.flag128_off)
            epi_base = ring + Int32(self.epi128_off)
            bid = Int32(cute.arch.block_idx()[0])
            grid_n = Int32(cute.arch.grid_dim()[0])
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            sk_w = sk_tiles * num_kb
            n_ctas = min(grid_n, min(sk_w, sk_tiles * Int32(6)))
            s_it = Int32(0)
            e_it = Int32(0)
            if sk_tiles > Int32(0) and bid < n_ctas:
                s_it = (bid * sk_w) // n_ctas
                e_it = ((bid + Int32(1)) * sk_w) // n_ctas
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            lrow = lane & Int32(15)
            lchunk = lane >> Int32(4)
            row_lane = lane >> Int32(2)
            cons_a_off0 = lrow * Int32(64) + (lchunk ^ ((lrow >> Int32(1)) & Int32(3))) * Int32(16)
            t_off = cw * Int32(self.tile_bytes)
            i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)

            total = cute.make_rmem_tensor((8, 2, 4), Float32)
            c_step = Int32(0)
            c_task = bid
            cur = s_it

            while c_task < dp_tiles or cur < e_it:
                tile_id = Int32(0)
                kb_lo = Int32(0)
                kb_hi = Int32(0)
                if c_task < dp_tiles:
                    tile_id = c_task
                    kb_lo = Int32(0)
                    kb_hi = num_kb
                    c_task += grid_n
                else:
                    loc_t = cur // num_kb
                    t_lo = loc_t * num_kb
                    seg_e = min(e_it, t_lo + num_kb)
                    tile_id = dp_tiles + loc_t
                    kb_lo = cur - t_lo
                    kb_hi = seg_e - t_lo
                    cur = seg_e

                c_step = self._p128_consumer_seg(
                    total, ring, bar_a_full, bar_b_full, bar_empty,
                    cons_a_off0, row_lane, t_off,
                    i_lo_b, i_mid_b, i_hi_b, s2, kb_lo, kb_hi, c_step,
                )

                m_block, nb_glob = _swizzle_tile(tile_id, m_tiles, n128, swizzle_cfg)
                svh_root_ptr = Int64(svh_or_ptrs_p.toint()) if cutlass.const_expr(not self.out_raw_f32) else Int64(0)
                out_ptr = Int64(out_p.toint())
                n_out_i64 = Int64(8192) if cutlass.const_expr(self.wo_a_mode) else n.to(Int64)
                col_pair = (lane & Int32(3)) * Int32(2)

                if kb_lo == Int32(0) and kb_hi == num_kb:
                    epi_w_r0 = epi_base + row_lane * Int32(_EPI_ROW_BYTES) + (cw * Int32(16) + col_pair) * Int32(4)
                    self._p128_epilogue_direct(
                        total, epi_base, epi_w_r0, svh_root_ptr, out_ptr, n_out_i64,
                        rows, out_m_off, m_block, nb_glob, cw, lane,
                    )
                else:
                    partial_ptr = Int64(partial_p.toint())
                    counter_ptr = Int64(counter_p.toint())
                    loc_t = tile_id - dp_tiles
                    t_lo_64 = loc_t.to(Int64) * num_kb.to(Int64)
                    t_hi_64 = t_lo_64 + num_kb.to(Int64)
                    n_ctas_64 = n_ctas.to(Int64)
                    sk_w_64 = sk_w.to(Int64)
                    b_first = (((t_lo_64 + Int64(1)) * n_ctas_64 + sk_w_64 - Int64(1)) // sk_w_64 - Int64(1)).to(Int32)
                    b_last = ((t_hi_64 * n_ctas_64 - Int64(1)) // sk_w_64).to(Int32)
                    n_contrib = b_last - b_first + Int32(1)
                    my_slot = (n_ctas + bid) if kb_lo == Int32(0) else bid
                    p_slot = partial_ptr + my_slot.to(Int64) * Int64(65536)
                    col_n0_b = (cw * Int32(16) + col_pair) * Int32(4)
                    col_n1_b = col_n0_b + Int32(32)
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
                        c_addr = counter_ptr + loc_t.to(Int64) * Int64(4)
                        old = atom_global_acq_rel_add_u32(c_addr, Uint32(1))
                        is_last = (old == (n_contrib - Int32(1)).to(Uint32)).to(Int32)
                        if is_last != Int32(0):
                            st_global_release_u32(c_addr, Uint32(0))
                        st_shared_u32(flag_smem, Uint32(is_last))
                    bar_sync_named(1, _A8_P128_CONS_THREADS)

                    if ld_shared_u32(flag_smem) != Uint32(0):
                        out_col = nb_glob * Int32(128) + lane * Int32(4)
                        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                        if cutlass.const_expr(not self.out_raw_f32):
                            if cutlass.const_expr(self.wo_a_mode):
                                slice_g = nb_glob >> Int32(3)
                                nb_in = nb_glob & Int32(7)
                                svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
                                sv_col = nb_in * Int32(128) + lane * Int32(4)
                            else:
                                svh_ptr = svh_root_ptr
                                sv_col = out_col
                            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
                            sv0, sv1 = f16x2_to_f32x2(sv01)
                            sv2, sv3 = f16x2_to_f32x2(sv23)

                        row_m0 = m_block * Int32(128)
                        p_first_base = (
                            partial_ptr
                            + (n_ctas_64 + b_first.to(Int64)) * Int64(65536)
                            + (lane * Int32(16)).to(Int64)
                        )
                        p_rest_base = partial_ptr + (lane * Int32(16)).to(Int64)
                        for r_iter in cutlass.range(16, unroll=1):
                            r_loc = r_iter * Int32(8) + cw
                            r_in = row_m0 + r_loc
                            if r_in < rows:
                                r_off = r_loc.to(Int64) * Int64(512)
                                acc0, acc1, acc2, acc3 = ld_global_cg_v4_f32(p_first_base + r_off)
                                bc_idx = b_first + Int32(1)
                                while bc_idx <= b_last:
                                    v0, v1, v2, v3 = ld_global_cg_v4_f32(
                                        p_rest_base + bc_idx.to(Int64) * Int64(65536) + r_off
                                    )
                                    acc0 = acc0 + v0
                                    acc1 = acc1 + v1
                                    acc2 = acc2 + v2
                                    acc3 = acc3 + v3
                                    bc_idx += Int32(1)
                                g_row = out_m_off + r_in
                                if cutlass.const_expr(self.out_raw_f32):
                                    st_global_cs_v4_f32(
                                        out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                        acc0, acc1, acc2, acc3,
                                    )
                                else:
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

    # ------------------------------------------------------------------ #
    # Kernel 3: BM=64, BN=128 TMA-B A8 (2 CTAs/SM, small rows < 128)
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
        out_m_off: Int32,
        m_tiles: Int32,
        swizzle_cfg: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem64_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(self.bar64_off)
        bar_b_full = bar_a_full + Int32(8 * self.p64_stages)
        bar_empty = bar_b_full + Int32(8 * self.p64_stages)
        epi_base = ring + Int32(self.epi64_off)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.p64_stages):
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
                m_row0 = m_block * Int32(64) + r_p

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
                asc_r0 = m_block * Int32(64) + ptid
                asc_sz = (asc_r0 < rows).to(Int32) * Int32(4)
                asc_c0 = min(asc_r0, r_max)
                w_base = payload_ptr + nb_in.to(Int64) * unit_byte_stride

                kb = Int32(0)
                while kb < num_kb:
                    for sub in cutlass.range_constexpr(2):
                        if cutlass.const_expr(self.p64_stages == 4):
                            slot = p_step & Int32(3)
                            par = ((p_step >> Int32(2)) & Int32(1)) ^ Int32(1)
                        else:
                            slot = p_step % Int32(self.p64_stages)
                            par = ((p_step // Int32(self.p64_stages)) & Int32(1)) ^ Int32(1)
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

                        _cp_async4_x2_nocommit(smem_a_local + s_off, 0, x0, x0 + r32_b, sub * 64, sz0, sz1)
                        if cutlass.const_expr(sub == 1):
                            if ptid < Int32(64):
                                cp_async4_b4_pred_nocommit(
                                    ring + s_off + Int32(_A8_P64_A_BYTES) + ptid * Int32(4),
                                    asc_slice + (kb.to(Int64) * rows_i64 + asc_c0.to(Int64)) * Int64(4),
                                    asc_sz,
                                )
                        _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                        p_step += Int32(1)

                    x0 = x0 + Int64(128)
                    w_base = w_base + kb_byte_stride
                    kb += Int32(1)
                p_task += step
        else:
            cute.arch.warpgroup_reg_alloc(_A8_P64_CONS_REGS)
            svh_root_ptr = Int64(svh_or_ptrs_p.toint()) if cutlass.const_expr(not self.out_raw_f32) else Int64(0)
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
                        if cutlass.const_expr(self.p64_stages == 4):
                            slot = c_step & Int32(3)
                            par = (c_step >> Int32(2)) & Int32(1)
                        else:
                            slot = c_step % Int32(self.p64_stages)
                            par = (c_step // Int32(self.p64_stages)) & Int32(1)
                        _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                        _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

                        a_base = ring + slot * Int32(self.p64_stage)
                        bc = a_base + Int32(_A8_P64_B_IN_STAGE) + t_off0
                        a_ptr0 = a_base + cons_a_off0
                        a_ptr1 = a_base + cons_a_off1
                        asc_smem = a_base + Int32(_A8_P64_A_BYTES)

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
                            else:
                                _mbar_arrive_release_tma(bar_empty + slot * Int32(8))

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

                sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                if cutlass.const_expr(not self.out_raw_f32):
                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)

                row_m0 = m_block * Int32(64)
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

                        for rh in cutlass.range(2, unroll=1):
                            r_loc = cw + rh * Int32(4)
                            r_in = row_m0 + Int32(mb * 16 + half_row * 8) + r_loc
                            if r_in < rows:
                                v0, v1, v2, v3 = ld_shared_v4_f32(
                                    epi_base + r_loc * Int32(_EPI_ROW_BYTES) + lane * Int32(16)
                                )
                                g_row = out_m_off + r_in
                                if cutlass.const_expr(self.out_raw_f32):
                                    st_global_cs_v4_f32(
                                        out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                        v0, v1, v2, v3,
                                    )
                                else:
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
    def run(
        self,
        aq: cute.Pointer,
        asc: cute.Pointer,
        payload: cute.Pointer,
        svh: cute.Pointer,
        output: cute.Pointer,
        partial: cute.Pointer,
        counter: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        sms: Int32,
        cta_limit: Int32,
        tile_mode: Int32,
        swizzle_cfg: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            eff_sms = min(sms, cta_limit)
            if eff_sms < Int32(1):
                eff_sms = Int32(1)

            if tile_mode == Int32(2):
                m64 = (rows + Int32(63)) >> Int32(6)
                grid_x = min(m64 * n128, min(sms * Int32(2), cta_limit))
                if grid_x < Int32(1):
                    grid_x = Int32(1)
                self.prefill_64x128(
                    aq, asc, payload, svh, output,
                    rows, k, n, out_m_off, m64, swizzle_cfg,
                ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)
            else:
                if cutlass.const_expr(self.has_p192):
                    m_tiles = (
                        (rows + Int32(191)) // Int32(192)
                        if tile_mode == Int32(0)
                        else (rows + Int32(127)) >> Int32(7)
                    )
                else:
                    m_tiles = (rows + Int32(127)) >> Int32(7)
                total_tiles = m_tiles * n128
                full_waves = total_tiles // eff_sms
                tail = total_tiles - full_waves * eff_sms
                dp_tiles = total_tiles
                sk_tiles = Int32(0)
                if tail > Int32(0) and num_kb >= Int32(2):
                    if full_waves == Int32(0):
                        if tail * Int32(4) < eff_sms * Int32(3):
                            dp_tiles = Int32(0)
                            sk_tiles = total_tiles
                    elif num_kb >= Int32(24):
                        if (
                            full_waves <= Int32(4)
                            and num_kb >= Int32(32)
                            and tail * Int32(4) < eff_sms * Int32(3)
                        ) or (tail * Int32(2) < eff_sms):
                            dp_tiles = full_waves * eff_sms
                            sk_tiles = tail

                grid_x = eff_sms
                if sk_tiles == Int32(0):
                    grid_x = min(total_tiles, eff_sms)
                else:
                    grid_x = min(eff_sms, min(sk_tiles * num_kb, sk_tiles * Int32(6)))
                    if dp_tiles > Int32(0):
                        grid_x = eff_sms
                if grid_x < Int32(1):
                    grid_x = Int32(1)

                if cutlass.const_expr(self.has_p192):
                    if tile_mode == Int32(0):
                        self.prefill_192x128_sk(
                            aq, asc, payload, svh, output, partial, counter,
                            rows, k, n, out_m_off, m_tiles, swizzle_cfg, dp_tiles, sk_tiles,
                        ).launch(grid=(grid_x, 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream)
                    else:
                        self.prefill_128x128_sk(
                            aq, asc, payload, svh, output, partial, counter,
                            rows, k, n, out_m_off, m_tiles, swizzle_cfg, dp_tiles, sk_tiles,
                        ).launch(grid=(grid_x, 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream)
                else:
                    self.prefill_128x128_sk(
                        aq, asc, payload, svh, output, partial, counter,
                        rows, k, n, out_m_off, m_tiles, swizzle_cfg, dp_tiles, sk_tiles,
                    ).launch(grid=(grid_x, 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def __call__(
        self,
        aq: cute.Pointer,
        asc: cute.Pointer,
        payload: cute.Pointer,
        svh: cute.Pointer,
        output: cute.Pointer,
        partial: cute.Pointer,
        counter: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        sms: Int32,
        cta_limit: Int32,
        tile_mode: Int32,
        swizzle_cfg: Int32,
        stream: cuda.CUstream,
    ):
        self.run(
            aq, asc, payload, svh, output, partial, counter, rows, k, n, out_m_off, sms, cta_limit, tile_mode, swizzle_cfg, stream,
        )


class V41PrefillA8Raw(V41PrefillA8):
    """Raw FP32 pre-egress A8 GEMM (skips output H128 and ``svh``; omits ``svh`` operand)."""

    def __init__(self, bits: int, side: int):
        super().__init__(
            bits=bits,
            side=side,
            out_f32=True,
            wo_a_mode=False,
            out_raw_f32=True,
        )

    @cute.jit
    def __call__(
        self,
        aq: cute.Pointer,
        asc: cute.Pointer,
        payload: cute.Pointer,
        output: cute.Pointer,
        partial: cute.Pointer,
        counter: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        sms: Int32,
        cta_limit: Int32,
        tile_mode: Int32,
        swizzle_cfg: Int32,
        stream: cuda.CUstream,
    ):
        self.run(
            aq, asc, payload, output, output, partial, counter, rows, k, n, out_m_off, sms, cta_limit, tile_mode, swizzle_cfg, stream,
        )


class V41WoAPrefillA8(V41PrefillA8):
    """The same GEMM over the eight slices of ``wo_a``: payloads and output scales come as pointer tables."""

    @cute.jit
    def __call__(
        self,
        aq: cute.Pointer,
        asc: cute.Pointer,
        payload_ptrs: cute.Pointer,
        svh_ptrs: cute.Pointer,
        output: cute.Pointer,
        partial: cute.Pointer,
        counter: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        sms: Int32,
        cta_limit: Int32,
        tile_mode: Int32,
        swizzle_cfg: Int32,
        stream: cuda.CUstream,
    ):
        self.run(
            aq, asc, payload_ptrs, svh_ptrs, output, partial, counter, rows, k, n, out_m_off, sms, cta_limit, tile_mode, swizzle_cfg, stream,
        )


def _validate_v41_h128_quant_a8_scalars(scalars) -> None:
    rows = int(scalars[0])
    k = int(scalars[1])
    if rows < 0:
        raise ValueError(f"v41_h128_quant_a8: rows must be >= 0, got {rows}")
    if k <= 0 or k % 128 != 0:
        raise ValueError(
            f"v41_h128_quant_a8: k must be a positive multiple of 128, got {k}"
        )


def _validate_v41_prefill_a8_scalars(scalars) -> None:
    rows = int(scalars[0])
    k = int(scalars[1])
    n = int(scalars[2])
    tile_mode = int(scalars[6])
    if rows < 0:
        raise ValueError(f"v41_prefill_a8: rows must be >= 0, got {rows}")
    if k <= 0 or k % 128 != 0:
        raise ValueError(
            f"v41_prefill_a8: k must be a positive multiple of 128, got {k}"
        )
    if n <= 0 or n % 128 != 0:
        raise ValueError(
            f"v41_prefill_a8: n must be a positive multiple of 128, got {n}"
        )
    if tile_mode not in (0, 1, 2):
        raise ValueError(
            f"v41_prefill_a8: unsupported tile_mode={tile_mode}; "
            "expected 0 (192x128), 1 (128x128), or 2 (64x128)"
        )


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
        key=("v41_h128_quant_a8_v3",),
        version=3,
        validate_scalars=_validate_v41_h128_quant_a8_scalars,
    )


def compile_v41_wo_a_quant_a8_aot():
    return compile_program(
        V41WoAQuantA8(),
        name="v41_wo_a_quant_a8",
        operands=(
            Operand("x", torch.bfloat16, "[rows,32768]"),
            Operand("frequencies", torch.float32, "[rows,64]"),
            Operand("suh_ptrs", torch.int64, "[8]", align=8),
            Operand("aq", torch.int8, "[8,cur_rows,4096]", "out"),
            Operand("asc", torch.float32, "[8,32,cur_rows]", "out", align=4),
        ),
        scalars=(Scalar("m_off"), Scalar("cur_rows"), Scalar("cta_limit")),
        key=("v41_wo_a_quant_a8_v3",),
        version=3,
    )


def compile_v41_prefill_a8_aot(
    bits: int,
    side: int,
    out_f32: bool = False,
    wo_a_mode: bool = False,
    out_raw_f32: bool = False,
):
    if out_raw_f32:
        if wo_a_mode:
            raise ValueError("wo_a_mode does not support out_raw_f32")
        return compile_program(
            V41PrefillA8Raw(bits=bits, side=side),
            name=f"v41_prefill_a8_k{bits}_s{side}_raw_f32",
            operands=(
                Operand("aq", torch.int8, "[rows,K]"),
                Operand("asc", torch.float32, "[K/128,rows]", align=4),
                Operand("payload", torch.uint8, "[bytes]"),
                Operand("output", torch.float32, "[rows,N]", "out"),
                Operand("partial", torch.float32, "[2*sms,256,128]", "scratch"),
                Operand("counter", torch.int32, "[sms]", "scratch", align=4),
            ),
            scalars=(
                Scalar("rows"),
                Scalar("k"),
                Scalar("n"),
                Scalar("out_m_off"),
                Scalar("sms"),
                Scalar("cta_limit"),
                Scalar("tile_mode"),
                Scalar("swizzle_cfg"),
            ),
            key=("v41_prefill_a8_v5", int(bits), int(side), True, False, "raw_f32"),
            geometry={
                "bits": int(bits),
                "side": int(side),
                "out_f32": True,
                "out_raw_f32": True,
                "output_dtype": "raw_f32",
                "wo_a_mode": False,
            },
            version=5,
            validate_scalars=_validate_v41_prefill_a8_scalars,
        )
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
        (V41WoAPrefillA8 if wo_a_mode else V41PrefillA8)(bits=bits, side=side, out_f32=out_f32, wo_a_mode=wo_a_mode),
        name=f"v41_prefill_a8_k{bits}_{mode_tag}",
        operands=(
            Operand("aq", torch.int8, "[rows,K]"),
            Operand("asc", torch.float32, "[K/128,rows]", align=4),
            w_op,
            svh_op,
            Operand("output", out_dt, "[rows,N]", "out"),
            Operand("partial", torch.float32, "[2*sms,256,128]", "scratch"),
            Operand("counter", torch.int32, "[sms]", "scratch", align=4),
        ),
        scalars=(
            Scalar("rows"),
            Scalar("k"),
            Scalar("n"),
            Scalar("out_m_off"),
            Scalar("sms"),
            Scalar("cta_limit"),
            Scalar("tile_mode"),
            Scalar("swizzle_cfg"),
        ),
        key=("v41_prefill_a8_v5", int(bits), int(side), bool(out_f32), bool(wo_a_mode)),
        geometry={"bits": int(bits), "side": int(side), "out_f32": bool(out_f32), "wo_a_mode": bool(wo_a_mode)},
        version=5,
        validate_scalars=_validate_v41_prefill_a8_scalars,
    )
