"""SM120-specialized TMA-B warp-specialized INT8 IMMA (A8) prefill engine for MC-FITQ.

100% CuTe DSL (zero Triton compute kernels). Strictly gated on SM120 (``cc == (12, 0)``)
so SM121 compiled objects and cubins remain 100% SHA256 byte-identical.

Architecture (Round 2 v2):
1. **``prefill_128x128_tma_a8`` (1 CTA/SM, ``1 M-warp x 8 N-warps`` = ``128 x 16`` per warp)**:
   - Producer thread 0 issues a single 1D TMA bulk copy (``cp_async_bulk_g2s_mbar``) per
     contiguous ``K64 x N128`` compressed FITQ half-unit (4/6/8 KiB for T4/T6/PLAIN8),
     while 4 producer warps issue truly asynchronous ``cp.async.cg.L2::128B`` for swizzled
     ``128 x 64`` INT8 ``A_q`` + ``128`` FP32 ``asc_kb`` scales completed via
     ``cp.async.mbarrier.arrive.noinc`` (zero ``cp.async.wait_group 0`` stalls, 5 stages deep!).
   - Each of the 8 consumer warps owns one disjoint ``N16`` column and all 8 ``M16`` blocks:
     **zero duplicate B decode across warps, zero warp shuffles, zero ``a_frag`` register array,
     and 2x fewer B decodes per IMMA** (each decoded ``16x16`` weight tile drives 8 M-blocks =
     16 IMMAs), keeping consumer regs ~164 <= 232 (``STK=0, LOC=0``).
   - **N-grouped L2 swizzle** (``sw = -8`` at ``m >= 2048``) keeps both ``A_q`` and active B
     columns L2-resident across all 188 SMs (1x DRAM weight pass instead of 8x).
   - **Wave-tail decomposition**: splits leftover ``128x128`` wave tails into ``64x128``
     (2 CTAs/SM, optional 2x/4x split-K) to eliminate partial-wave stragglers.
2. **``prefill_64x128_tma_a8`` + ``reduce_64x128_splitk`` (2 CTAs/SM, ``1 M-warp x 4 N-warps``)**:
   - Asynchronous 3-stage K64 TMA-B + 2-stage K128 A ring for underfilled ``m=256/1024`` shapes
     and ``128x128`` wave tails, reusing caller ``part_off`` (zero scratch size increase).
3. **High-occupancy SM120 quantizers**:
   - 2D ``(row, k_chunk)`` quantizers for ``fitq_t4`` / ``fitq_plain8`` and 8-warp/CTA
     quantizers for ``fitq_t6`` (both A8 and fused H128 A8).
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
    cp_async_bulk_g2s_mbar,
    f16x2_to_f32x2,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_shared_f32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import _mbar_arrive_expect_tx
from b12x.moe._shared.kernels.w4a16.ws_a8 import (
    A8_MAGIC_BITS,
    a8_rescale,
    f32x4_to_s8x4,
    imma_m16n8k32_s8,
    prmt_b32,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad

from ._fitq import (
    FITQ_OUTPUT_UNIT_BITS,
    FITQ_PLAIN8,
    FITQ_T4,
    fitq_lane_decode_consts,
    fitq_lane_words,
    fitq_plain8_to_s8x4x2,
    fitq_split_to_s8x4x2_hoisted,
)
from ._fitq_a8 import (
    _A8_SK_MAX_TILES,
    _bf16x2_to_f32x2,
    _dp4a_s8_ones,
    _fmax_abs_f32,
    _fmax_f32,
)
from ._native import (
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait_ticks,
    _st_global_cs_v2_f32_offset,
    _st_global_v2_f32_offset,
    _swizzle_tile,
    ld_global_v2_f32,
    ldmatrix_m8n8x4_b16_offset,
)


@dsl_user_op
def _cp_async4_b4_nocommit(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None):
    """Issue a single 4-byte async ``cp.async.ca`` copy tracked by mbarrier."""
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async4_x4_nocommit(
    smem_base: Int32, smem_off: cutlass.Constexpr,
    x0: Int64, x1: Int64, x2: Int64, x3: Int64,
    gmem_off: cutlass.Constexpr,
    sz0: Int32, sz1: Int32, sz2: Int32, sz3: Int32, *, loc=None, ip=None,
):
    """Issue 4 predicated 16B ``cp.async.cg.L2::128B`` copies for mbarrier-tracked async arrival."""
    s0 = int(smem_off)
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
        f"cp.async.cg.shared.global.L2::128B [$0 + {s0}], [$1 + {go}], 16, $5;\n"
        f"cp.async.cg.shared.global.L2::128B [$0 + {s0 + 2048}], [$2 + {go}], 16, $6;\n"
        f"cp.async.cg.shared.global.L2::128B [$0 + {s0 + 4096}], [$3 + {go}], 16, $7;\n"
        f"cp.async.cg.shared.global.L2::128B [$0 + {s0 + 6144}], [$4 + {go}], 16, $8;",
        "r,l,l,l,l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Shared memory layouts (verified clear of mbarrier ranges)
# ---------------------------------------------------------------------------

# 128x128 TMA-B (1 CTA/SM, 1 M-warp x 8 N-warps): 5 K64 stages
# Each K64 stage: [128x64 int8 A (8192 B)][128 f32 asc (512 B)][K64xN128 B (4096/6144/8192 B)]
_P128_STAGES = 5
_P128_A_DATA_BYTES = 128 * 64  # 8192 B
_P128_ASC_BYTES = 128 * 4      # 512 B (128-byte aligned -> B stays 128-byte aligned for TMA!)
_P128_B_IN_STAGE = _P128_A_DATA_BYTES + _P128_ASC_BYTES  # 8704 B
_P128_PROD_THREADS = 128
_P128_CONS_THREADS = 256
_P128_PROD_REGS = 40
_P128_CONS_REGS = 232

# 64x128 TMA-B (2 CTAs/SM, 1 M-warp x 4 N-warps): 2 K128 A stages + 3 K64 B stages
_TMA128_A_STAGES = 2
_TMA128_A_DATA_BYTES = 64 * 128  # 8192 B
_TMA128_A_STAGE_BYTES = _TMA128_A_DATA_BYTES + 256  # 8448 B
_TMA128_B_OFF = 17408  # >= 2 * 8448 = 16896, 1024B aligned
_TMA128_B_STAGES = 3
_TMA128_PROD_THREADS = 128
_TMA128_CONS_THREADS = 128
_TMA128_PROD_REGS = 40
_TMA128_CONS_REGS = 216


def _p128_a8_layout(bits: int) -> tuple[int, int, int, int]:
    """Return ``(half_bytes, stage_bytes, bar_off, smem_bytes)`` for 128x128 TMA-B A8."""
    half_bytes = 32 * (32 * bits)  # 4096 / 6144 / 8192 B
    stage_bytes = _P128_B_IN_STAGE + half_bytes  # 12800 / 14848 / 16896 B
    bar_off = _P128_STAGES * stage_bytes  # 64000 / 74240 / 84480 B
    smem_bytes = bar_off + 128  # <= 84608 B <= 99 KiB
    return half_bytes, stage_bytes, bar_off, smem_bytes


def _tma128_layout(bits: int) -> tuple[int, int, int, int]:
    """Return ``(half_bytes, b_stage_bytes, bar_off, smem_bytes)`` for 64x128 TMA-B (2 CTAs/SM)."""
    half_bytes = 32 * (32 * bits)
    b_stage_bytes = half_bytes
    bar_off = _TMA128_B_OFF + _TMA128_B_STAGES * b_stage_bytes
    smem_bytes = bar_off + 128
    return half_bytes, b_stage_bytes, bar_off, smem_bytes


for _b in (4, 6, 8):
    _, _sb128, _bo128, _sm128 = _p128_a8_layout(_b)
    check_mbarriers_clear_of_data(
        f"SM120 A8 TMA 128x128 K{_b}",
        [("bars", _bo128, _bo128 + 24 * _P128_STAGES)],
        [("ring", 0, _P128_STAGES * _sb128)],
        total=_sm128,
    )
    _, _bs64, _bo64, _sm64 = _tma128_layout(_b)
    check_mbarriers_clear_of_data(
        f"SM120 A8 TMA 64x128 K{_b}",
        [("bars", _bo64, _bo64 + 80)],
        [
            ("a_ring", 0, _TMA128_A_STAGES * _TMA128_A_STAGE_BYTES),
            ("b_ring", _TMA128_B_OFF, _TMA128_B_OFF + _TMA128_B_STAGES * _bs64),
        ],
        total=_sm64,
    )


class Sm120PrefillA8:
    """SM120-specialized TMA-B INT8 IMMA prefill engine for FITQ (t4 / t6 / plain8)."""

    def __init__(self, parent):
        self.parent = parent
        self.k = parent.k
        self.n = parent.n
        self.bits = parent.bits
        self.fitq = parent.fitq
        self.is_t6 = parent.is_t6
        self.input_units = parent.input_units
        self.max_rows = parent.max_rows
        self.sk_splits = parent.sk_splits
        self.row_scale_offset = parent.row_scale_offset
        self.output_unit_bits = parent.output_unit_bits
        self.aq_off = parent.aq_off
        self.asc_off = parent.asc_off
        self.bias_off = parent.bias_off
        self.part_off = parent.part_off
        self.tile_bytes = 32 * self.bits
        self.k16_stride = 8 * self.tile_bytes
        self.half_bytes, self.p128_stage, self.bar128p_off, self.smem128p_bytes = _p128_a8_layout(self.bits)
        _, self.b64_stage, self.bar64_off, self.smem64_bytes = _tma128_layout(self.bits)

    def _storage_bytes(self, nbytes: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, nbytes], 1024],
        }
        return cute.struct(Storage)

    def _quant_storage_16(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "bias": cute.struct.Align[cute.struct.MemRange[Float32, 16], 16],
        }
        return cute.struct(Storage)

    # ------------------------------------------------------------------ #
    # 1. High-occupancy SM120 quantizers (A8 & fused H128 A8)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def quantize_a8_k128_2d(
        self, inputs: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, rotation_id: Int32,
    ):
        """2D (row, k_chunk) quantizer for non-t6 (fitq_t4/plain8): saturates 188 SMs at m=256."""
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        hw = tid >> Int32(4)
        l16 = tid & Int32(15)
        odd = l16 & Int32(1)
        x_ptr = inputs[rotation_id]
        scales_ptr = scales.iterator.toint()
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        num_kb = Int32(self.k // 128)
        k_chunks = Int32((self.k // 128 + 7) // 8)
        total_tasks = rows * k_chunks

        while task < total_tasks:
            kc = task % k_chunks
            row = task // k_chunks
            kb = kc * Int32(8) + hw
            valid_kb = kb < num_kb
            x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
            aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
            f0 = f1 = f2 = f3 = f4 = f5 = f6 = f7 = Float32(0.0)
            if valid_kb:
                v0, v1, v2, v3 = ld_global_nc_v4_u32(
                    x_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64) * Int64(2)
                )
                f0, f1 = _bf16x2_to_f32x2(v0)
                f2, f3 = _bf16x2_to_f32x2(v1)
                f4, f5 = _bf16x2_to_f32x2(v2)
                f6, f7 = _bf16x2_to_f32x2(v3)
            amax = _fmax_abs_f32(Float32(0.0), f0)
            amax = _fmax_abs_f32(amax, f1)
            amax = _fmax_abs_f32(amax, f2)
            amax = _fmax_abs_f32(amax, f3)
            amax = _fmax_abs_f32(amax, f4)
            amax = _fmax_abs_f32(amax, f5)
            amax = _fmax_abs_f32(amax, f6)
            amax = _fmax_abs_f32(amax, f7)
            for si in cutlass.range_constexpr(4):
                amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
            inv = Float32(0.0)
            if amax > Float32(0.0):
                inv = Float32(127.0) / amax
            lo = f32x4_to_s8x4(f0, f1, f2, f3, inv)
            hi = f32x4_to_s8x4(f4, f5, f6, f7, inv)
            send = cutlass.select_(odd != Int32(0), lo, hi)
            recv = cute.arch.shuffle_sync_bfly(send, offset=1)
            p_a = cutlass.select_(odd != Int32(0), recv, lo)
            p_b = cutlass.select_(odd != Int32(0), hi, recv)
            w0 = prmt_b32(p_a, p_b, 0x5410)
            w1 = prmt_b32(p_a, p_b, 0x7632)
            if valid_kb:
                st_global_v2_u32(aq_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64), w0, w1)
                if l16 == Int32(0):
                    k_scale = _side_value(scales_ptr, kb)
                    a_scale = (amax * Float32(1.0 / 127.0)) * k_scale
                    st_global_f32(
                        asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                        a_scale,
                    )
            task += step

    @cute.kernel
    def quantize_a8_k128_t6_w8(
        self, inputs: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, rotation_id: Int32,
    ):
        """16-half-warp (256-thread) per-row quantizer for fitq_t6 (2x parallelism at m=256)."""
        tid = Int32(cute.arch.thread_idx()[0])
        row = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        hw = tid >> Int32(4)  # 0..15 (16 half-warps = 16 K128 blocks in parallel per row!)
        l16 = tid & Int32(15)
        odd = l16 & Int32(1)
        x_ptr = inputs[rotation_id]
        scales_ptr = scales.iterator.toint()
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        bias_ptr = sc_base + Int64(self.bias_off)
        num_kb = Int32(self.k // 128)
        num_kb_even = ((num_kb + Int32(1)) // Int32(2)) * Int32(2)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._quant_storage_16())
        sb = shared_ptr_to_u32(storage.bias.data_ptr())

        while row < rows:
            bias_acc = Float32(0.0)
            x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
            aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
            kb = hw
            while kb < num_kb_even:
                valid_kb = kb < num_kb
                f0 = f1 = f2 = f3 = f4 = f5 = f6 = f7 = Float32(0.0)
                if valid_kb:
                    v0, v1, v2, v3 = ld_global_nc_v4_u32(
                        x_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64) * Int64(2)
                    )
                    f0, f1 = _bf16x2_to_f32x2(v0)
                    f2, f3 = _bf16x2_to_f32x2(v1)
                    f4, f5 = _bf16x2_to_f32x2(v2)
                    f6, f7 = _bf16x2_to_f32x2(v3)
                amax = _fmax_abs_f32(Float32(0.0), f0)
                amax = _fmax_abs_f32(amax, f1)
                amax = _fmax_abs_f32(amax, f2)
                amax = _fmax_abs_f32(amax, f3)
                amax = _fmax_abs_f32(amax, f4)
                amax = _fmax_abs_f32(amax, f5)
                amax = _fmax_abs_f32(amax, f6)
                amax = _fmax_abs_f32(amax, f7)
                for si in cutlass.range_constexpr(4):
                    amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
                inv = Float32(0.0)
                if amax > Float32(0.0):
                    inv = Float32(127.0) / amax
                lo = f32x4_to_s8x4(f0, f1, f2, f3, inv)
                hi = f32x4_to_s8x4(f4, f5, f6, f7, inv)
                send = cutlass.select_(odd != Int32(0), lo, hi)
                recv = cute.arch.shuffle_sync_bfly(send, offset=1)
                p_a = cutlass.select_(odd != Int32(0), recv, lo)
                p_b = cutlass.select_(odd != Int32(0), hi, recv)
                w0 = prmt_b32(p_a, p_b, 0x5410)
                w1 = prmt_b32(p_a, p_b, 0x7632)
                s_sum = _dp4a_s8_ones(lo, _dp4a_s8_ones(hi, Int32(0)))
                for si in cutlass.range_constexpr(4):
                    s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
                if valid_kb:
                    st_global_v2_u32(aq_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64), w0, w1)
                    if l16 == Int32(0):
                        k_scale = _side_value(scales_ptr, kb)
                        a_scale = (amax * Float32(1.0 / 127.0)) * k_scale
                        st_global_f32(
                            asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                            a_scale * Float32(2.0),
                        )
                        bias_acc = bias_acc - Float32(s_sum) * a_scale
                kb += Int32(16)

            if l16 == Int32(0):
                st_shared_f32(sb + hw * Int32(4), bias_acc)
            cute.arch.sync_threads()
            if tid == Int32(0):
                tot_b = Float32(0.0)
                for i in cutlass.range_constexpr(16):
                    tot_b = tot_b + ld_shared_f32(sb + Int32(i * 4))
                st_global_f32(bias_ptr + row.to(Int64) * Int64(4), tot_b)
            if row + step < rows:
                cute.arch.sync_threads()
            row += step

    @cute.kernel
    def h128_quantize_a8_k128_2d(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor, rows: Int32,
    ):
        """2D (row, k_chunk) fused H128 quantizer for non-t6 (4 K128 blocks/CTA)."""
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        num_kb = Int32(self.k // 128)
        k_chunks = Int32((self.k // 128 + 3) // 4)
        total_tasks = rows * k_chunks

        while task < total_tasks:
            kc = task % k_chunks
            row = task // k_chunks
            kb = kc * Int32(4) + warp
            if kb < num_kb:
                x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
                aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
                col = kb * Int32(128) + lane * Int32(4)
                col_b2 = col.to(Int64) * Int64(2)
                x01, x23 = ld_global_nc_v2_u32(x_row + col_b2)
                s01, s23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                f0, f1 = _bf16x2_to_f32x2(x01)
                f2, f3 = _bf16x2_to_f32x2(x23)
                s0, s1 = f16x2_to_f32x2(s01)
                s2, s3 = f16x2_to_f32x2(s23)
                h0, h1, h2, h3 = _w4a8_had128_quad(f0 * s0, f1 * s1, f2 * s2, f3 * s3, lane)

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
                st_global_u32(aq_row + col.to(Int64), packed)

                if lane == Int32(0):
                    a_scale = amax * Float32(1.0 / 127.0)
                    st_global_f32(
                        asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                        a_scale,
                    )
            task += step

    @cute.kernel
    def h128_quantize_a8_k128_t6_w8(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor, rows: Int32,
    ):
        """8-warp/CTA fused H128 quantizer for fitq_t6."""
        tid = Int32(cute.arch.thread_idx()[0])
        row = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        bias_ptr = sc_base + Int64(self.bias_off)
        num_kb = Int32(self.k // 128)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._quant_storage_16())
        sb = shared_ptr_to_u32(storage.bias.data_ptr())

        while row < rows:
            bias_acc = Float32(0.0)
            x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
            aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
            kb = warp
            while kb < num_kb:
                col = kb * Int32(128) + lane * Int32(4)
                col_b2 = col.to(Int64) * Int64(2)
                x01, x23 = ld_global_nc_v2_u32(x_row + col_b2)
                s01, s23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                f0, f1 = _bf16x2_to_f32x2(x01)
                f2, f3 = _bf16x2_to_f32x2(x23)
                s0, s1 = f16x2_to_f32x2(s01)
                s2, s3 = f16x2_to_f32x2(s23)
                h0, h1, h2, h3 = _w4a8_had128_quad(f0 * s0, f1 * s1, f2 * s2, f3 * s3, lane)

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
                st_global_u32(aq_row + col.to(Int64), packed)

                s_sum = _dp4a_s8_ones(natural, Int32(0))
                for si in cutlass.range_constexpr(5):
                    s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
                if lane == Int32(0):
                    a_scale = amax * Float32(1.0 / 127.0)
                    st_global_f32(
                        asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                        a_scale * Float32(2.0),
                    )
                    bias_acc = bias_acc - Float32(s_sum) * a_scale
                kb += Int32(8)

            if lane == Int32(0):
                st_shared_f32(sb + warp * Int32(4), bias_acc)
            cute.arch.sync_threads()
            if tid == Int32(0):
                tot_b = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    tot_b = tot_b + ld_shared_f32(sb + Int32(i * 4))
                st_global_f32(bias_ptr + row.to(Int64) * Int64(4), tot_b)
            if row + step < rows:
                cute.arch.sync_threads()
            row += step

    # ------------------------------------------------------------------ #
    # 2. Shared consumer SMEM load + decode helpers (zero shuffles!)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _load_bc_pair(
        self, row_addr0: Int32, row_addr1: Int32, t_off: Int32,
        lane_b: Int32, ci_b: Int32, pi_b: Int32, fi_b: Int32,
    ):
        t0 = row_addr0 + t_off
        t1 = row_addr1 + t_off
        if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
            c0, f0 = ld_shared_v2_u32(t0 + lane_b)
            c1, f1 = ld_shared_v2_u32(t1 + lane_b)
            return Uint32(0), c0, f0, Uint32(0), c1, f1
        p0 = ld_shared_u32(t0 + pi_b)
        if cutlass.const_expr(self.fitq == FITQ_T4):
            c0, f0 = ld_shared_v2_u32(t0 + ci_b)
        else:
            c0 = ld_shared_u32(t0 + ci_b)
            f0 = ld_shared_u32(t0 + fi_b)
        p1 = ld_shared_u32(t1 + pi_b)
        if cutlass.const_expr(self.fitq == FITQ_T4):
            c1, f1 = ld_shared_v2_u32(t1 + ci_b)
        else:
            c1 = ld_shared_u32(t1 + ci_b)
            f1 = ld_shared_u32(t1 + fi_b)
        return p0, c0, f0, p1, c1, f1

    @cute.jit
    def _decode_s8_pair(
        self, p0: Uint32, c0: Uint32, f0: Uint32, p1: Uint32, c1: Uint32, f1: Uint32,
        fk0_0: Uint32, fk1_0: Uint32, fk0_1: Uint32, fk1_1: Uint32,
        fsh0: Int32, fsh1: Int32, ffsh: Int32,
    ):
        if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
            b0_q0, b1_q0 = fitq_plain8_to_s8x4x2(c0, f0)
            b0_q1, b1_q1 = fitq_plain8_to_s8x4x2(c1, f1)
            return b0_q0, b1_q0, b0_q1, b1_q1
        b0_q0, b1_q0 = fitq_split_to_s8x4x2_hoisted(
            c0, p0, f0, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, self.fitq
        )
        b0_q1, b1_q1 = fitq_split_to_s8x4x2_hoisted(
            c1, p1, f1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, self.fitq
        )
        return b0_q0, b1_q0, b0_q1, b1_q1

    # ------------------------------------------------------------------ #
    # 3. Kernel 1: BM=128, BN=128 TMA-B A8 (1 CTA/SM, 1x8 warps = 128x16/warp)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def prefill_128x128_tma_a8(
        self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, m_tiles: Int32, task_limit: Int32, swizzle_cfg: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem128p_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(self.bar128p_off)
        bar_b_full = bar_a_full + Int32(8 * _P128_STAGES)
        bar_empty = bar_b_full + Int32(8 * _P128_STAGES)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P128_STAGES):
                _mbar_init(bar_a_full + Int32(8 * s), Int32(_P128_PROD_THREADS))
                _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_P128_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        n128 = Int32(self.n // 128)
        num_kb = Int32(self.k // 128)
        if tid >= Int32(_P128_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_P128_PROD_REGS)
            sc_base = scratch.iterator.toint()
            aq_ptr = sc_base + Int64(self.aq_off)
            asc_ptr = sc_base + Int64(self.asc_off)
            payload_ptr = payload.iterator.toint()
            ptid = tid - Int32(_P128_CONS_THREADS)
            r_p = ptid >> Int32(2)  # 0..31
            c_p = ptid & Int32(3)   # 0..3
            smem_a_local = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            unit_byte_stride = (
                Int64(64 * self.tile_bytes)
                if cutlass.const_expr(self.input_units)
                else Int64((self.k // 16 * 8) * self.tile_bytes)
            )
            kb_byte_stride = (
                Int64((self.n // 16 * 8) * self.tile_bytes)
                if cutlass.const_expr(self.input_units)
                else Int64(64 * self.tile_bytes)
            )
            r_max = max(Int32(0), rows - Int32(1))
            p_task = Int32(cute.arch.block_idx()[0])
            p_step = Int32(0)
            while p_task < task_limit:
                m_block, nb128 = _swizzle_tile(p_task, m_tiles, n128, swizzle_cfg)
                m_row0 = m_block * Int32(128) + r_p
                x0 = aq_ptr + m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(16)).to(Int64)
                sz0 = (m_row0 < rows).to(Int32) * Int32(16)
                sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
                sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
                sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
                asc_row = min(m_block * Int32(128) + ptid, r_max)
                w_base = payload_ptr + nb128.to(Int64) * unit_byte_stride

                kb = Int32(0)
                while kb < num_kb:
                    for sub in cutlass.range_constexpr(2):
                        slot = p_step % Int32(_P128_STAGES)
                        par = ((p_step // Int32(_P128_STAGES)) & Int32(1)) ^ Int32(1)
                        _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                        s_off = slot * Int32(self.p128_stage)

                        if ptid == Int32(0):
                            bar_b = bar_b_full + slot * Int32(8)
                            _mbar_arrive_expect_tx(bar_b, Int32(self.half_bytes))
                            cp_async_bulk_g2s_mbar(
                                ring + s_off + Int32(_P128_B_IN_STAGE),
                                w_base + Int64(sub * self.half_bytes),
                                Int32(self.half_bytes),
                                bar_b,
                            )

                        _cp_async4_x4_nocommit(
                            smem_a_local + s_off, 0,
                            x0, x0 + Int64(32 * self.k), x0 + Int64(64 * self.k), x0 + Int64(96 * self.k),
                            sub * 64, sz0, sz1, sz2, sz3,
                        )
                        if cutlass.const_expr(sub == 1):
                            # Async stage asc_kb on sub=1 (tracked by same cp.async.mbarrier.arrive.noinc!).
                            _cp_async4_b4_nocommit(
                                ring + s_off + Int32(_P128_A_DATA_BYTES) + ptid * Int32(4),
                                asc_ptr + (kb.to(Int64) * rows.to(Int64) + asc_row.to(Int64)) * Int64(4),
                            )
                        _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                        p_step += Int32(1)

                    x0 = x0 + Int64(128)
                    w_base = w_base + kb_byte_stride
                    kb += Int32(1)
                p_task += step
        else:
            cute.arch.warpgroup_reg_alloc(_P128_CONS_REGS)
            sc_base = scratch.iterator.toint()
            bias_ptr = sc_base + Int64(self.bias_off)
            payload_ptr = payload.iterator.toint()
            output_ptr = output.iterator.toint()
            lane = tid & Int32(31)
            cw = tid >> Int32(5)  # 0..7 -> disjoint N16 column inside BN=128!
            lrow = lane & Int32(15)
            lchunk = lane >> Int32(4)
            row_lane = lane >> Int32(2)
            cons_a_off0 = lrow * Int32(64) + (lchunk ^ ((lrow >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_off1 = cons_a_off0 ^ Int32(32)
            t_off = cw * Int32(self.tile_bytes)
            lane_b = lane * Int32(8)
            if cutlass.const_expr(self.fitq != FITQ_PLAIN8):
                ci, pi, fi = fitq_lane_words(lane, self.fitq)
                ci_b, pi_b, fi_b = ci * Int32(4), pi * Int32(4), fi * Int32(4)
                _, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh = fitq_lane_decode_consts(lane)
            else:
                ci_b = pi_b = fi_b = Int32(0)
                fk0_0 = fk1_0 = fk0_1 = fk1_1 = Uint32(0)
                fsh0 = fsh1 = ffsh = Int32(0)

            total = cute.make_rmem_tensor((8, 2, 4), Float32)
            iacc = cute.make_rmem_tensor((8, 2, 4), Uint32)
            magic = Uint32(A8_MAGIC_BITS)

            c_task = Int32(cute.arch.block_idx()[0])
            c_step = Int32(0)
            while c_task < task_limit:
                m_block, nb128 = _swizzle_tile(c_task, m_tiles, n128, swizzle_cfg)
                total.fill(Float32(0.0))

                kb = Int32(0)
                while kb < num_kb:
                    for sub in cutlass.range_constexpr(2):
                        slot = c_step % Int32(_P128_STAGES)
                        par = (c_step // Int32(_P128_STAGES)) & Int32(1)
                        _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                        _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

                        a_base = ring + slot * Int32(self.p128_stage)
                        bc = a_base + Int32(_P128_B_IN_STAGE)
                        a_ptr0 = a_base + cons_a_off0
                        a_ptr1 = a_base + cons_a_off1
                        asc_smem = a_base + Int32(_P128_A_DATA_BYTES)

                        # Software-pipelined ks=0: preload B words + mb=0 A + ks=1 B words.
                        p0, c0, f0, p1, c1, f1 = self._load_bc_pair(
                            bc, bc + Int32(self.k16_stride), t_off, lane_b, ci_b, pi_b, fi_b
                        )
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(a_ptr0, 0)
                        b0_q0, b1_q0, b0_q1, b1_q1 = self._decode_s8_pair(
                            p0, c0, f0, p1, c1, f1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh
                        )
                        np0, nc0, nf0, np1, nc1, nf1 = self._load_bc_pair(
                            bc + Int32(2 * self.k16_stride), bc + Int32(3 * self.k16_stride),
                            t_off, lane_b, ci_b, pi_b, fi_b,
                        )

                        # ks = 0: double-buffered A ldmatrix + overlapped ks=1 B decode on mb=6,7!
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
                            if cutlass.const_expr(mb == 5):
                                if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                                    nb0_q0, nb1_q0 = fitq_plain8_to_s8x4x2(nc0, nf0)
                                else:
                                    nb0_q0, nb1_q0 = fitq_split_to_s8x4x2_hoisted(
                                        nc0, np0, nf0, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, self.fitq
                                    )
                            elif cutlass.const_expr(mb == 6):
                                if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                                    nb0_q1, nb1_q1 = fitq_plain8_to_s8x4x2(nc1, nf1)
                                else:
                                    nb0_q1, nb1_q1 = fitq_split_to_s8x4x2_hoisted(
                                        nc1, np1, nf1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, self.fitq
                                    )
                            a0, a1, a2, a3 = na0, na1, na2, na3

                        # ks = 1: double-buffered A ldmatrix + preloaded asc_smem + early bar_empty!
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
                                    # Last SMEM read from this stage just issued -> release slot early!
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

                # Epilogue: fused FITQ srow * unit + optional t6 row bias
                col_base = nb128 * Int32(128) + cw * Int32(16) + (lane & Int32(3)) * Int32(2)
                srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                unit = u32_as_f32(Uint32(self.output_unit_bits))
                rs00, rs01 = f16x2_to_f32x2(ld_global_nc_u32(srow_ptr + col_base.to(Int64) * Int64(2)))
                rs10, rs11 = f16x2_to_f32x2(ld_global_nc_u32(srow_ptr + (col_base + Int32(8)).to(Int64) * Int64(2)))
                sc00, sc01 = (rs00, rs01) if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else (rs00 * unit, rs01 * unit)
                sc10, sc11 = (rs10, rs11) if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else (rs10 * unit, rs11 * unit)

                row_base = m_block * Int32(128) + row_lane
                out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
                for mb in cutlass.range_constexpr(8):
                    row0 = row_base + Int32(mb * 16)
                    row1 = row0 + Int32(8)
                    if row0 < rows:
                        rb0 = ld_global_nc_f32(bias_ptr + row0.to(Int64) * Int64(4)) if cutlass.const_expr(self.is_t6) else Float32(0.0)
                        r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                        _st_global_cs_v2_f32_offset(r0_addr, 0, (total[mb, 0, 0] + rb0) * sc00, (total[mb, 0, 1] + rb0) * sc01)
                        _st_global_cs_v2_f32_offset(r0_addr, 32, (total[mb, 1, 0] + rb0) * sc10, (total[mb, 1, 1] + rb0) * sc11)
                    if row1 < rows:
                        rb1 = ld_global_nc_f32(bias_ptr + row1.to(Int64) * Int64(4)) if cutlass.const_expr(self.is_t6) else Float32(0.0)
                        r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                        _st_global_cs_v2_f32_offset(r1_addr, 0, (total[mb, 0, 2] + rb1) * sc00, (total[mb, 0, 3] + rb1) * sc01)
                        _st_global_cs_v2_f32_offset(r1_addr, 32, (total[mb, 1, 2] + rb1) * sc10, (total[mb, 1, 3] + rb1) * sc11)
                c_task += step

    # ------------------------------------------------------------------ #
    # 4. Kernel 2: BM=64, BN=128 TMA-B A8 (2 CTAs/SM, full / split-K / 128-tail)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _produce_64x128_tile(
        self, m_block: Int32, nb128: Int32, kb_lo: Int32, kb_hi: Int32,
        aq_ptr: Int64, asc_ptr: Int64, payload_ptr: Int64, rows: Int32,
        ptid: Int32, r_p: Int32, c_p: Int32, ring: Int32, smem_a_local: Int32,
        bar_a_full: Int32, bar_a_empty: Int32, bar_b_full: Int32, bar_b_empty: Int32,
        a_step: Int32, b_step: Int32,
    ):
        m_row0 = m_block * Int32(64) + r_p
        x0 = aq_ptr + m_row0.to(Int64) * Int64(self.k) + (kb_lo * Int32(128) + c_p * Int32(16)).to(Int64)
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(16)) < rows).to(Int32) * Int32(16)
        sz2 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        sz3 = ((m_row0 + Int32(48)) < rows).to(Int32) * Int32(16)
        asc_row = min(m_block * Int32(64) + ptid, max(Int32(0), rows - Int32(1)))

        unit_byte_stride = (
            Int64(64 * self.tile_bytes)
            if cutlass.const_expr(self.input_units)
            else Int64((self.k // 16 * 8) * self.tile_bytes)
        )
        kb_byte_stride = (
            Int64((self.n // 16 * 8) * self.tile_bytes)
            if cutlass.const_expr(self.input_units)
            else Int64(64 * self.tile_bytes)
        )
        w_base0 = payload_ptr + nb128.to(Int64) * unit_byte_stride + kb_lo.to(Int64) * kb_byte_stride

        kb = kb_lo
        while kb < kb_hi:
            # 1. TMA B sub=0
            b_slot0 = b_step % Int32(_TMA128_B_STAGES)
            b_par0 = ((b_step // Int32(_TMA128_B_STAGES)) & Int32(1)) ^ Int32(1)
            if ptid == Int32(0):
                _mbar_wait_ticks(bar_b_empty + b_slot0 * Int32(8), b_par0)
                bar0 = bar_b_full + b_slot0 * Int32(8)
                bc0 = ring + Int32(_TMA128_B_OFF) + b_slot0 * Int32(self.b64_stage)
                _mbar_arrive_expect_tx(bar0, Int32(self.half_bytes))
                cp_async_bulk_g2s_mbar(bc0, w_base0, Int32(self.half_bytes), bar0)
            b_step += Int32(1)

            # 2. Async cp.async A (zero wait_group 0!) + stage asc_kb
            a_slot = a_step % Int32(_TMA128_A_STAGES)
            a_par = ((a_step // Int32(_TMA128_A_STAGES)) & Int32(1)) ^ Int32(1)
            _mbar_wait_ticks(bar_a_empty + a_slot * Int32(8), a_par)
            a_off = a_slot * Int32(_TMA128_A_STAGE_BYTES)
            _cp_async4_x4_nocommit(
                smem_a_local + a_off, 0,
                x0, x0 + Int64(16 * self.k), x0 + Int64(32 * self.k), x0 + Int64(48 * self.k),
                0, sz0, sz1, sz2, sz3,
            )
            if ptid < Int32(64):
                _cp_async4_b4_nocommit(
                    ring + a_off + Int32(_TMA128_A_DATA_BYTES) + ptid * Int32(4),
                    asc_ptr + (kb.to(Int64) * rows.to(Int64) + asc_row.to(Int64)) * Int64(4),
                )
            _cp_async_mbar_arrive_noinc(bar_a_full + a_slot * Int32(8))
            a_step += Int32(1)

            # 3. TMA B sub=1
            b_slot1 = b_step % Int32(_TMA128_B_STAGES)
            b_par1 = ((b_step // Int32(_TMA128_B_STAGES)) & Int32(1)) ^ Int32(1)
            if ptid == Int32(0):
                _mbar_wait_ticks(bar_b_empty + b_slot1 * Int32(8), b_par1)
                bar1 = bar_b_full + b_slot1 * Int32(8)
                bc1 = ring + Int32(_TMA128_B_OFF) + b_slot1 * Int32(self.b64_stage)
                _mbar_arrive_expect_tx(bar1, Int32(self.half_bytes))
                cp_async_bulk_g2s_mbar(bc1, w_base0 + Int64(self.half_bytes), Int32(self.half_bytes), bar1)
            b_step += Int32(1)

            x0 = x0 + Int64(128)
            w_base0 = w_base0 + kb_byte_stride
            kb += Int32(1)
        return a_step, b_step

    @cute.jit
    def _consume_64x128_tile(
        self, total: cute.Tensor, tid: Int32, m_block: Int32, nb128: Int32,
        kb_lo: Int32, kb_hi: Int32, to_partial: cutlass.Constexpr,
        tile_id: Int32, split_idx: Int32, sk_count: Int32,
        bias_ptr: Int64, payload_ptr: Int64, dst_ptr: Int64, rows: Int32, ring: Int32,
        bar_a_full: Int32, bar_a_empty: Int32, bar_b_full: Int32, bar_b_empty: Int32,
        a_step: Int32, b_step: Int32,
    ):
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        row_lane = lane >> Int32(2)

        n16_0 = cw * Int32(2)
        t_off0 = n16_0 * Int32(self.tile_bytes)
        t_off1 = t_off0 + Int32(self.tile_bytes)
        lane_b = lane * Int32(8)
        if cutlass.const_expr(self.fitq != FITQ_PLAIN8):
            ci, pi, fi = fitq_lane_words(lane, self.fitq)
            ci_b, pi_b, fi_b = ci * Int32(4), pi * Int32(4), fi * Int32(4)
            _, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh = fitq_lane_decode_consts(lane)
        else:
            ci_b = pi_b = fi_b = Int32(0)
            fk0_0 = fk1_0 = fk0_1 = fk1_1 = Uint32(0)
            fsh0 = fsh1 = ffsh = Int32(0)

        iacc = cute.make_rmem_tensor((4, 4, 4), Uint32)
        s_rows = cute.make_rmem_tensor((4, 2), Float32)
        a_frag = cute.make_rmem_tensor((4, 4), Uint32)
        total.fill(Float32(0.0))
        magic = Uint32(A8_MAGIC_BITS)

        kb = kb_lo
        while kb < kb_hi:
            a_slot = a_step % Int32(_TMA128_A_STAGES)
            a_par = (a_step // Int32(_TMA128_A_STAGES)) & Int32(1)
            b_slot0 = b_step % Int32(_TMA128_B_STAGES)
            b_par0 = (b_step // Int32(_TMA128_B_STAGES)) & Int32(1)
            b_slot1 = (b_step + Int32(1)) % Int32(_TMA128_B_STAGES)
            b_par1 = ((b_step + Int32(1)) // Int32(_TMA128_B_STAGES)) & Int32(1)

            _mbar_wait_ticks(bar_b_full + b_slot0 * Int32(8), b_par0)
            _mbar_wait_ticks(bar_a_full + a_slot * Int32(8), a_par)

            a_base = ring + a_slot * Int32(_TMA128_A_STAGE_BYTES)
            bc0 = ring + Int32(_TMA128_B_OFF) + b_slot0 * Int32(self.b64_stage)
            bc1 = ring + Int32(_TMA128_B_OFF) + b_slot1 * Int32(self.b64_stage)

            asc_smem = a_base + Int32(_TMA128_A_DATA_BYTES)
            for mb in cutlass.range_constexpr(4):
                s_rows[mb, 0] = ld_shared_f32(asc_smem + (Int32(mb * 16) + row_lane) * Int32(4))
                s_rows[mb, 1] = ld_shared_f32(asc_smem + (Int32(mb * 16 + 8) + row_lane) * Int32(4))

            p0, c0, f0, p1, c1, f1 = self._load_bc_pair(
                bc0, bc0 + Int32(self.k16_stride), t_off0, lane_b, ci_b, pi_b, fi_b
            )
            for ks in cutlass.range_constexpr(4):
                q0 = 2 * ks
                q1 = 2 * ks + 1
                ra0 = (bc0 if cutlass.const_expr(q0 < 4) else bc1) + Int32((q0 % 4) * self.k16_stride)
                ra1 = (bc0 if cutlass.const_expr(q1 < 4) else bc1) + Int32((q1 % 4) * self.k16_stride)

                for mb in cutlass.range_constexpr(4):
                    row_s = Int32(16 * mb) + lrow
                    c_s = Int32(2 * ks) + lchunk
                    pos = (c_s ^ row_s) & Int32(7)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_base + row_s * Int32(128) + pos * Int32(16))
                    a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3] = a0, a1, a2, a3

                b0_q0, b1_q0, b0_q1, b1_q1 = self._decode_s8_pair(
                    p0, c0, f0, p1, c1, f1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh
                )
                np0, nc0, nf0, np1, nc1, nf1 = self._load_bc_pair(
                    ra0, ra1, t_off1, lane_b, ci_b, pi_b, fi_b
                )

                for mb in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3]
                    if cutlass.const_expr(ks == 0):
                        d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b0_q0, b0_q1)
                        iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b1_q0, b1_q1)
                        iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3] = d0, d1, d2, d3
                    else:
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3],
                            a0, a1, a2, a3, b0_q0, b0_q1,
                        )
                        iacc[mb, 0, 0], iacc[mb, 0, 1], iacc[mb, 0, 2], iacc[mb, 0, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3],
                            a0, a1, a2, a3, b1_q0, b1_q1,
                        )
                        iacc[mb, 1, 0], iacc[mb, 1, 1], iacc[mb, 1, 2], iacc[mb, 1, 3] = d0, d1, d2, d3

                if cutlass.const_expr(ks == 1):
                    _mbar_arrive(bar_b_empty + b_slot0 * Int32(8))
                    _mbar_wait_ticks(bar_b_full + b_slot1 * Int32(8), b_par1)

                b0_q0, b1_q0, b0_q1, b1_q1 = self._decode_s8_pair(
                    np0, nc0, nf0, np1, nc1, nf1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh
                )
                if cutlass.const_expr(ks < 3):
                    nq0 = 2 * (ks + 1)
                    nq1 = nq0 + 1
                    nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32((nq0 % 4) * self.k16_stride)
                    nra1 = (bc0 if cutlass.const_expr(nq1 < 4) else bc1) + Int32((nq1 % 4) * self.k16_stride)
                    p0, c0, f0, p1, c1, f1 = self._load_bc_pair(
                        nra0, nra1, t_off0, lane_b, ci_b, pi_b, fi_b
                    )

                for mb in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3]
                    if cutlass.const_expr(ks == 0):
                        d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b0_q0, b0_q1)
                        iacc[mb, 2, 0], iacc[mb, 2, 1], iacc[mb, 2, 2], iacc[mb, 2, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b1_q0, b1_q1)
                        iacc[mb, 3, 0], iacc[mb, 3, 1], iacc[mb, 3, 2], iacc[mb, 3, 3] = d0, d1, d2, d3
                    else:
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[mb, 2, 0], iacc[mb, 2, 1], iacc[mb, 2, 2], iacc[mb, 2, 3],
                            a0, a1, a2, a3, b0_q0, b0_q1,
                        )
                        iacc[mb, 2, 0], iacc[mb, 2, 1], iacc[mb, 2, 2], iacc[mb, 2, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[mb, 3, 0], iacc[mb, 3, 1], iacc[mb, 3, 2], iacc[mb, 3, 3],
                            a0, a1, a2, a3, b1_q0, b1_q1,
                        )
                        iacc[mb, 3, 0], iacc[mb, 3, 1], iacc[mb, 3, 2], iacc[mb, 3, 3] = d0, d1, d2, d3

                if cutlass.const_expr(ks == 3):
                    _mbar_arrive(bar_b_empty + b_slot1 * Int32(8))
                    _mbar_arrive(bar_a_empty + a_slot * Int32(8))
                    for mb in cutlass.range_constexpr(4):
                        s0, s1 = s_rows[mb, 0], s_rows[mb, 1]
                        for n in cutlass.range_constexpr(4):
                            total[mb, n, 0] = a8_rescale(total[mb, n, 0], iacc[mb, n, 0], s0)
                            total[mb, n, 1] = a8_rescale(total[mb, n, 1], iacc[mb, n, 1], s0)
                            total[mb, n, 2] = a8_rescale(total[mb, n, 2], iacc[mb, n, 2], s1)
                            total[mb, n, 3] = a8_rescale(total[mb, n, 3], iacc[mb, n, 3], s1)

            a_step += Int32(1)
            b_step += Int32(2)
            kb += Int32(1)

        if cutlass.const_expr(to_partial):
            slot_off = (tile_id * sk_count + split_idx).to(Int64) * Int64(64 * 128 * 4)
            col_in = cw * Int32(32) + (lane & Int32(3)) * Int32(2)
            p_base = dst_ptr + slot_off + col_in.to(Int64) * Int64(4)
            for mb in cutlass.range_constexpr(4):
                r0 = Int32(mb * 16) + row_lane
                r1 = r0 + Int32(8)
                p0_addr = p_base + r0.to(Int64) * Int64(128 * 4)
                p1_addr = p_base + r1.to(Int64) * Int64(128 * 4)
                for n in cutlass.range_constexpr(4):
                    _st_global_v2_f32_offset(p0_addr, n * 32, total[mb, n, 0], total[mb, n, 1])
                    _st_global_v2_f32_offset(p1_addr, n * 32, total[mb, n, 2], total[mb, n, 3])
        else:
            col_base = nb128 * Int32(128) + cw * Int32(32) + (lane & Int32(3)) * Int32(2)
            srow_ptr = payload_ptr + Int64(self.row_scale_offset)
            unit = u32_as_f32(Uint32(self.output_unit_bits))
            sc = cute.make_rmem_tensor((4, 2), Float32)
            for n in cutlass.range_constexpr(4):
                rs0, rs1 = f16x2_to_f32x2(
                    ld_global_nc_u32(srow_ptr + (col_base + Int32(n * 8)).to(Int64) * Int64(2))
                )
                sc[n, 0], sc[n, 1] = (
                    (rs0, rs1) if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else (rs0 * unit, rs1 * unit)
                )
            row_base = m_block * Int32(64) + row_lane
            out_col_base = dst_ptr + col_base.to(Int64) * Int64(4)
            for mb in cutlass.range_constexpr(4):
                row0 = row_base + Int32(mb * 16)
                row1 = row0 + Int32(8)
                if row0 < rows:
                    rb0 = ld_global_nc_f32(bias_ptr + row0.to(Int64) * Int64(4)) if cutlass.const_expr(self.is_t6) else Float32(0.0)
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(
                            r0_addr, n * 32,
                            (total[mb, n, 0] + rb0) * sc[n, 0],
                            (total[mb, n, 1] + rb0) * sc[n, 1],
                        )
                if row1 < rows:
                    rb1 = ld_global_nc_f32(bias_ptr + row1.to(Int64) * Int64(4)) if cutlass.const_expr(self.is_t6) else Float32(0.0)
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        _st_global_cs_v2_f32_offset(
                            r1_addr, n * 32,
                            (total[mb, n, 2] + rb1) * sc[n, 0],
                            (total[mb, n, 3] + rb1) * sc[n, 1],
                        )
        return a_step, b_step

    @cute.jit
    def _tail_64x128_coord(
        self, local_id: Int32, m64: Int32, m_main: Int32, n128: Int32,
        prefix_128: Int32, swizzle_cfg: Int32, tail_from_128: cutlass.Constexpr,
    ):
        """Map local_id -> (m_block_64, nb128) for direct grid or post-128x128 wave tail."""
        if cutlass.const_expr(not tail_from_128):
            return _swizzle_tile(local_id, m64, n128, swizzle_cfg)
        rem_full_64 = (m_main * n128 - prefix_128) * Int32(2)
        m_block = Int32(0)
        nb128 = Int32(0)
        if local_id < rem_full_64:
            t128 = prefix_128 + (local_id >> Int32(1))
            m128_b, nb128 = _swizzle_tile(t128, m_main, n128, swizzle_cfg)
            m_block = m128_b * Int32(2) + (local_id & Int32(1))
        else:
            t_rem = local_id - rem_full_64
            m_block = m_main * Int32(2) + (t_rem // n128)
            nb128 = t_rem % n128
        return m_block, nb128

    @cute.kernel
    def prefill_64x128_tma_a8(
        self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, m64: Int32, m_main: Int32, swizzle_cfg: Int32,
        prefix_128: Int32, tile_count: Int32, sk_count: Int32,
        to_partial: cutlass.Constexpr, tail_from_128: cutlass.Constexpr,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem64_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(self.bar64_off)
        bar_a_empty = bar_a_full + Int32(8 * _TMA128_A_STAGES)
        bar_b_full = bar_a_empty + Int32(8 * _TMA128_A_STAGES)
        bar_b_empty = bar_b_full + Int32(8 * _TMA128_B_STAGES)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_TMA128_A_STAGES):
                _mbar_init(bar_a_full + Int32(8 * s), Int32(_TMA128_PROD_THREADS))
                _mbar_init(bar_a_empty + Int32(8 * s), Int32(_TMA128_CONS_THREADS))
            for s in cutlass.range_constexpr(_TMA128_B_STAGES):
                _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_b_empty + Int32(8 * s), Int32(_TMA128_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        n128 = Int32(self.n // 128)
        num_kb = Int32(self.k // 128)
        total_tasks = tile_count * sk_count if cutlass.const_expr(to_partial) else tile_count

        if tid >= Int32(_TMA128_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_TMA128_PROD_REGS)
            sc_base = scratch.iterator.toint()
            aq_ptr = sc_base + Int64(self.aq_off)
            asc_ptr = sc_base + Int64(self.asc_off)
            payload_ptr = payload.iterator.toint()
            ptid = tid - Int32(_TMA128_CONS_THREADS)
            r_p = ptid >> Int32(3)
            c_p = ptid & Int32(7)
            smem_a_local = ring + r_p * Int32(128) + ((c_p ^ r_p) & Int32(7)) * Int32(16)
            p_task = Int32(cute.arch.block_idx()[0])
            p_a_step = Int32(0)
            p_b_step = Int32(0)
            while p_task < total_tasks:
                if cutlass.const_expr(to_partial):
                    split_idx = p_task // tile_count
                    local_id = p_task - split_idx * tile_count
                    kb_lo = (split_idx * num_kb) // sk_count
                    kb_hi = ((split_idx + Int32(1)) * num_kb) // sk_count
                else:
                    local_id = p_task
                    kb_lo = Int32(0)
                    kb_hi = num_kb
                m_block, nb128 = self._tail_64x128_coord(
                    local_id, m64, m_main, n128, prefix_128, swizzle_cfg, tail_from_128
                )
                p_a_step, p_b_step = self._produce_64x128_tile(
                    m_block, nb128, kb_lo, kb_hi,
                    aq_ptr, asc_ptr, payload_ptr, rows, ptid, r_p, c_p, ring, smem_a_local,
                    bar_a_full, bar_a_empty, bar_b_full, bar_b_empty, p_a_step, p_b_step,
                )
                p_task += step
        else:
            cute.arch.warpgroup_reg_alloc(_TMA128_CONS_REGS)
            sc_base = scratch.iterator.toint()
            bias_ptr = sc_base + Int64(self.bias_off)
            payload_ptr = payload.iterator.toint()
            dst_ptr = (sc_base + Int64(self.part_off)) if cutlass.const_expr(to_partial) else output.iterator.toint()
            total = cute.make_rmem_tensor((4, 4, 4), Float32)
            c_task = Int32(cute.arch.block_idx()[0])
            c_a_step = Int32(0)
            c_b_step = Int32(0)
            while c_task < total_tasks:
                if cutlass.const_expr(to_partial):
                    split_idx = c_task // tile_count
                    local_id = c_task - split_idx * tile_count
                    kb_lo = (split_idx * num_kb) // sk_count
                    kb_hi = ((split_idx + Int32(1)) * num_kb) // sk_count
                else:
                    split_idx = Int32(0)
                    local_id = c_task
                    kb_lo = Int32(0)
                    kb_hi = num_kb
                m_block, nb128 = self._tail_64x128_coord(
                    local_id, m64, m_main, n128, prefix_128, swizzle_cfg, tail_from_128
                )
                c_a_step, c_b_step = self._consume_64x128_tile(
                    total, tid, m_block, nb128, kb_lo, kb_hi, to_partial,
                    local_id, split_idx, sk_count,
                    bias_ptr, payload_ptr, dst_ptr, rows, ring,
                    bar_a_full, bar_a_empty, bar_b_full, bar_b_empty, c_a_step, c_b_step,
                )
                c_task += step

    @cute.kernel
    def reduce_64x128_splitk(
        self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, m64: Int32, m_main: Int32, swizzle_cfg: Int32,
        prefix_128: Int32, sk_count: Int32, tail_from_128: cutlass.Constexpr,
    ):
        """Reduce ``[local_id, sk_count, 64, 128]`` FP32 partials with fused FITQ srow + t6 bias."""
        tid = Int32(cute.arch.thread_idx()[0])
        local_id = Int32(cute.arch.block_idx()[0])
        n128 = Int32(self.n // 128)
        m_block, nb128 = self._tail_64x128_coord(
            local_id, m64, m_main, n128, prefix_128, swizzle_cfg, tail_from_128
        )
        col_pair = tid & Int32(63)
        row_grp = tid >> Int32(6)
        col = nb128 * Int32(128) + col_pair * Int32(2)
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        rs0, rs1 = f16x2_to_f32x2(ld_global_nc_u32(srow_ptr + col.to(Int64) * Int64(2)))
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        sc0 = rs0 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs0 * unit
        sc1 = rs1 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs1 * unit
        sc_base = scratch.iterator.toint()
        bias_ptr = sc_base + Int64(self.bias_off)
        part_base = sc_base + Int64(self.part_off) + (local_id * sk_count).to(Int64) * Int64(64 * 128 * 4)
        out_ptr = output.iterator.toint() + col.to(Int64) * Int64(4)

        for r_step in cutlass.range_constexpr(16):
            r_in = row_grp + Int32(r_step * 4)
            row = m_block * Int32(64) + r_in
            if row < rows:
                p_off = (r_in * Int32(128) + col_pair * Int32(2)).to(Int64) * Int64(4)
                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                s = Int32(0)
                while s < sk_count:
                    v0, v1 = ld_global_v2_f32(part_base + s.to(Int64) * Int64(64 * 128 * 4) + p_off)
                    acc0 = acc0 + v0
                    acc1 = acc1 + v1
                    s += Int32(1)
                rb = ld_global_nc_f32(bias_ptr + row.to(Int64) * Int64(4)) if cutlass.const_expr(self.is_t6) else Float32(0.0)
                _st_global_cs_v2_f32_offset(
                    out_ptr + row.to(Int64) * Int64(self.n * 4), 0,
                    (acc0 + rb) * sc0, (acc1 + rb) * sc1,
                )

    # ------------------------------------------------------------------ #
    # 5. SM120 dispatch (L2-optimal N-grouped swizzle + wave-tail split-K)
    # ------------------------------------------------------------------ #

    @cute.jit
    def launch_quantize(
        self, inputs: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        sms = max(Int32(1), cta_limit // Int32(4))
        if cutlass.const_expr(not self.is_t6):
            k_chunks = Int32((self.k // 128 + 7) // 8)
            total_tasks = rows * k_chunks
            self.quantize_a8_k128_2d(inputs, scales, scratch, rows, rotation_id).launch(
                grid=(min(total_tasks, sms * Int32(8)), 1, 1), block=(128, 1, 1), stream=stream,
            )
        elif cutlass.const_expr(self.k >= 6144):
            self.quantize_a8_k128_t6_w8(inputs, scales, scratch, rows, rotation_id).launch(
                grid=(min(rows, sms * Int32(8)), 1, 1), block=(256, 1, 1), stream=stream,
            )
        else:
            self.parent.quantize_a8_k128(inputs, scales, scratch, rows, rotation_id).launch(
                grid=(min(rows, sms * Int32(8)), 1, 1), block=(128, 1, 1), stream=stream,
            )

    @cute.jit
    def launch_h128_quantize(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        sms = max(Int32(1), cta_limit // Int32(4))
        if cutlass.const_expr(not self.is_t6):
            k_chunks = Int32((self.k // 128 + 3) // 4)
            total_tasks = rows * k_chunks
            self.h128_quantize_a8_k128_2d(x, suh, scratch, rows).launch(
                grid=(min(total_tasks, sms * Int32(8)), 1, 1), block=(128, 1, 1), stream=stream,
            )
        elif cutlass.const_expr(self.k >= 6144):
            self.h128_quantize_a8_k128_t6_w8(x, suh, scratch, rows).launch(
                grid=(min(rows, sms * Int32(8)), 1, 1), block=(256, 1, 1), stream=stream,
            )
        else:
            self.parent.h128_quantize_a8_k128(x, suh, scratch, rows).launch(
                grid=(min(rows, sms * Int32(8)), 1, 1), block=(128, 1, 1), stream=stream,
            )

    @cute.jit
    def _swizzle_128(self, m_tiles: Int32) -> Int32:
        """L2-optimal swizzle: N-grouped (-8) at large M keeps A_q + active B L2-resident (1x B DRAM pass!)."""
        cfg = min(m_tiles, Int32(8))
        if cutlass.const_expr(self.n >= 2048):
            if m_tiles >= Int32(16):
                cfg = Int32(0) - min(Int32(self.n // 128), Int32(8))
        return cfg

    @cute.jit
    def launch_gemm(
        self, payload: cute.Tensor, scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        sms = max(Int32(1), cta_limit // Int32(4))
        m128 = (rows + Int32(127)) // Int32(128)
        m_main = rows // Int32(128)
        m64 = (rows + Int32(63)) // Int32(64)
        n128 = Int32(self.n // 128)
        n64 = Int32(self.n // 64)
        tiles128 = m128 * n128
        tiles64 = m64 * n64
        tiles64_128 = m64 * n128
        gm64 = min(m64, Int32(8))
        max_tile_splits = (_A8_SK_MAX_TILES * self.sk_splits) // 2

        use_sk_full = Int32(0)
        if cutlass.const_expr(self.sk_splits > 1):
            if sms > Int32(64):
                if tiles128 < sms and tiles64 < sms and tiles64 <= Int32(_A8_SK_MAX_TILES):
                    use_sk_full = Int32(1)
            else:
                if tiles128 < sms and tiles64 <= min(sms, Int32(_A8_SK_MAX_TILES)):
                    use_sk_full = Int32(1)

        if use_sk_full > Int32(0):
            # Small/narrow underfilled shapes (qwen4_shared_gu m=256, qwen4_o m=256):
            # 64x64 4-stage split-K maximizes tile count & SM occupancy.
            self.parent.prefill_64_a8_splitk(
                scratch, payload, rows, gm64, Int32(0), Int32(0), Int32(1), tiles64,
            ).launch(
                grid=(min(tiles64 * Int32(self.sk_splits), min(sms * Int32(2), cta_limit)), 1, 1),
                block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
            )
            self.parent.reduce_a8_splitk(
                scratch, payload, output, rows, gm64, Int32(0), Int32(0), Int32(1),
            ).launch(
                grid=(tiles64, 1, 1), block=(256, 1, 1), stream=stream,
            )
        elif (
            cutlass.const_expr(self.k >= 8192 and self.n >= 4096 and self.sk_splits >= 2)
            and sms > Int32(64)
            and tiles128 < sms
            and tiles64_128 < sms
            and tiles64_128 <= Int32(max_tile_splits // 2)
        ):
            # Long-K medium-N m=256 (ergo_width, step_12k): 64x128 TMA-B with 2x split-K wins 1.03-1.26x!
            self.prefill_64x128_tma_a8(
                scratch, payload, output, rows, m64, m_main, gm64, Int32(0), tiles64_128, Int32(2), True, False,
            ).launch(
                grid=(min(tiles64_128 * Int32(2), min(sms * Int32(2), cta_limit)), 1, 1),
                block=(_TMA128_CONS_THREADS + _TMA128_PROD_THREADS, 1, 1),
                min_blocks_per_mp=2, stream=stream,
            )
            self.reduce_64x128_splitk(
                scratch, payload, output, rows, m64, m_main, gm64, Int32(0), Int32(2), False,
            ).launch(
                grid=(tiles64_128, 1, 1), block=(256, 1, 1), stream=stream,
            )
        elif tiles128 < sms and tiles64 <= sms * Int32(2):
            # Underfilled shapes fitting in one 2-CTA/SM 64x64 wave (qwen4_shared_gu m=1024, step5_tp2_o m=256).
            self.parent.prefill_64_a8(
                scratch, payload, output, rows, gm64, Int32(0), Int32(0), Int32(1), tiles64,
            ).launch(
                grid=(min(tiles64, min(sms * Int32(2), cta_limit)), 1, 1),
                block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
            )
        else:
            # Flagship software-pipelined 128x128 TMA-B (1x8 warps) + 64x64 wave-tail decomposition!
            full_tiles = m_main * n128
            prefix_128 = (full_tiles // sms) * sms
            rem_full = full_tiles - prefix_128
            m_tail64 = m64 - m_main * Int32(2)
            need_q = rem_full * Int32(4) + m_tail64 * n64

            tail_mode = Int32(0)  # 0=none, 1=64x64 direct, 2=64x64 split-K
            if (
                cutlass.const_expr(self.sk_splits > 1)
                and sms > Int32(64)
                and prefix_128 > Int32(0)
                and need_q > Int32(0)
                and need_q <= min(sms, Int32(_A8_SK_MAX_TILES))
            ):
                tail_mode = Int32(2)
            elif (
                prefix_128 > Int32(0)
                and need_q > Int32(0)
                and need_q <= sms * Int32(2)
                and rem_full * Int32(2) <= sms
            ):
                tail_mode = Int32(1)

            p128_mlim = m_main if tail_mode > Int32(0) else m128
            p128_tasks = prefix_128 if tail_mode > Int32(0) else tiles128
            sw128 = self._swizzle_128(p128_mlim)
            self.prefill_128x128_tma_a8(
                scratch, payload, output, rows, p128_mlim, p128_tasks, sw128,
            ).launch(
                grid=(min(p128_tasks, min(sms, cta_limit)), 1, 1),
                block=(_P128_CONS_THREADS + _P128_PROD_THREADS, 1, 1),
                min_blocks_per_mp=1, stream=stream,
            )
            if tail_mode == Int32(2):
                self.parent.prefill_64_a8_splitk(
                    scratch, payload, rows, Int32(1), prefix_128, m_main, sw128, need_q,
                ).launch(
                    grid=(min(need_q * Int32(self.sk_splits), min(sms * Int32(2), cta_limit)), 1, 1),
                    block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                )
                self.parent.reduce_a8_splitk(
                    scratch, payload, output, rows, Int32(1), prefix_128, m_main, sw128,
                ).launch(
                    grid=(need_q, 1, 1), block=(256, 1, 1), stream=stream,
                )
            elif tail_mode == Int32(1):
                self.parent.prefill_64_a8(
                    scratch, payload, output, rows, Int32(1), prefix_128, m_main, sw128, need_q,
                ).launch(
                    grid=(min(need_q, min(sms * Int32(2), cta_limit)), 1, 1),
                    block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                )
