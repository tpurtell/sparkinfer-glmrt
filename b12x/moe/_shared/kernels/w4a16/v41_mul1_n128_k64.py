"""Dedicated SM120 / SM121 persistent MUL1 K=2.5 & K=3 decode kernel: (tile_n=128, K64, 4wN x 1wK).

Structural advantages over (tile_n=64, K128, 2wN x 2wK):
1. Exact 128-byte DRAM/L2 cache-line alignment on every k16 B-row for BOTH
   K=2.5 (40 x 16B = 640B = 5 x 128B) and K=3 (48 x 16B = 768B = 6 x 128B),
   with 100% unpredicated Pass-0 loads and compile-time immediate +512B Pass-1
   (eliminating step4 64-bit register and 1 IADD.64 per slab).
2. Zero epilogue K-fold: all 4 warps own disjoint 32-column N-slices (16 cols
   in low-M bitwise-identical tile_n=64 mode) and store directly in parallel
   with ZERO sync_threads() in the epilogue and ZERO f0..f7 fold registers.
3. Half the A-slab SMEM (1024B g1 / 2048B g2), half the A L2 traffic, and
   single cp.async per thread even in g2 (16 rows x 64 FP16 = 128 x 16B).
4. Zero-HFMA2 algebraic MUL1 decode + 3-window SHF64 K2.5 / 2-window K3 +
   split steady-state / drain K-loop + branchless L2 cache policy + 1-warp
   low-M inline route pack + per-H128-block overlapped in-kernel topk_sum.
5. 100% bitwise-identical across m=1..64: both tile_n=128 (high-M) and
   tile_n=64 (low-M) accumulate along the exact same linear k16=0..K/16-1 order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Int32, Int64, Uint32, Uint64, dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics import (
    cp_async4_shared_global_pred,
    create_l2_evict_first_policy,
    create_l2_evict_unchanged_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v2_u32_l2hint,
    st_global_v4_u32,
    st_shared_f16_from_f32,
    st_shared_i32,
    st_shared_v4_u32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.moe._shared.trellis_codebooks import MUL1_K2P5_BITS, trellis_tile_u32

from .fitq_syav_topk_sum import compile_fitq_syav_topk_sum
from .fitq_ws_a8 import _st_global_v4_f32_l2hint
from .kernel import (
    _lane_bit_sign_f32,
    _ld_global_nc_i32_pred,
    _ld_global_nc_v2_u32_pred,
    _pack_f32x2_to_bf16x2_exact,
    _vote_ballot_u32,
)
from .mixed_trellis import _descriptor_bits
from .mixed_trellis_k4 import (
    _atomic_add_acq_rel_gpu_i32,
    _atomic_add_relaxed_gpu_i32,
    _cp_async4_l2hint,
    _cp_async4_pred_l2hint,
    _ld_global_acquire_gpu_i32,
    _ld_global_cg_v2_u32,
    _ld_global_nc_v2_u32_l2hint,
    _nanosleep,
    _st_global_relaxed_gpu_i32,
)
from .v41_mul1_decode import (
    V41Mul1DecodeBinding,
    V41Mul1DecodeBuffers,
    V41Mul1DecodeCompileResult,
    _ACT_EXIT,
    _ACT_FC1,
    _ACT_FC2,
    _ACT_ROT,
    _ACT_SUM,
    _MAX_ROUTE_BLOCKS,
    _ROUTE_SMEM_BYTES,
    _SC_ACT_READY,
    _SC_ROT_READY,
    _SC_TAG_MASK,
    _ST_ACT_READY,
    _ST_FC1_MASK,
    _ST_ROT_DONE,
    _ST_ROT_MASK,
    _ST_ROT_STEP,
    _alloc_64k,
    _atomic_add_shared_i32,
    _cp_async_wait_rem,
    _ctz_u32,
    _dequant_mul1_words,
    _had128_quad_branchless,
    _had128_quad_pair_branchless,
    _ld_global_cg_f32_pred,
    _ld_global_l1na_v2_u32_l2hint_pred,
    _ld_shared_f32,
    _match_any_sync_u32,
    _mul1_lane_geom,
    _popc_u32,
    _st_global_f32,
    _st_global_release_gpu_i32,
    _st_shared_f32,
)

# Extended workspace layout (supports per-H128-block overlapped in-kernel topk_sum).
_WS64_ROUTE_CLAIM = 0
_WS64_ROUTE_READY = 1
_WS64_CURSOR = 2
_WS64_EXIT_COUNT = 3
_WS64_FC2_BLK_DONE = 4  # 64 words [4..67] for up to 64 H128 blocks (H <= 8192).
_WS64_HEADER = 68
_WORKSPACE64_WORDS = _WS64_HEADER + _MAX_ROUTE_BLOCKS

_A_K64_SLAB_BYTES = 1024  # 8 rows x 64 FP16 = 1024 B.

_V41_N128_K64_CACHE: dict[tuple[object, ...], Any] = {}


def _b_k64_stage_bytes(tile_n: int, bits: int) -> int:
    return 4 * (tile_n // 16) * 4 * trellis_tile_u32(bits)


def _smem_layout_n128_k64(
    stages_t0: int,
    stages_t1: int,
    stages_low: int,
    block_m: int,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(a_off, a_off_g2, epi_off, zero16_off, ctrl_off, total_words)``."""
    b_ring_g1 = max(
        stages_t0 * _b_k64_stage_bytes(128, MUL1_K2P5_BITS),
        stages_t1 * _b_k64_stage_bytes(128, 3),
        stages_low * _b_k64_stage_bytes(64, 3),
    )
    a_off = ((b_ring_g1 + 127) // 128) * 128
    ba_g1 = a_off + max(stages_t0, stages_t1, stages_low) * _A_K64_SLAB_BYTES

    g2_st0 = min(stages_t0, 3)
    g2_st1 = min(stages_t1, 3)
    b_ring_g2 = max(
        g2_st0 * _b_k64_stage_bytes(128, MUL1_K2P5_BITS),
        g2_st1 * _b_k64_stage_bytes(128, 3),
    )
    a_off_g2 = ((b_ring_g2 + 127) // 128) * 128
    ba_g2 = (
        (a_off_g2 + max(g2_st0, g2_st1) * (2 * _A_K64_SLAB_BYTES))
        if block_m == 16
        else 0
    )

    # Disjoint 4-warp epilogue scratch: 4 warps x 8 rows x 40 FP16 x 2B = 2560 B.
    # Completely disjoint from B/A rings -> ZERO sync_threads() in epilogue!
    epi_off = ((max(ba_g1, ba_g2) + 127) // 128) * 128
    zero16_off = epi_off + 4 * 640
    ctrl_off = zero16_off + 16
    total_bytes = max(((ctrl_off + 80 + 15) // 16) * 16, _ROUTE_SMEM_BYTES)
    total_bytes = ((total_bytes + 127) // 128) * 128
    return a_off, a_off_g2, epi_off, zero16_off, ctrl_off, total_bytes // 4


@cute.jit
def _consume_slab_n128_k64_g1(
    bits: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    zero_hfma2: cutlass.Constexpr[bool],
    opt_extract: cutlass.Constexpr[bool],
    b_stage_base: Int32,
    a_rd_cur: Int32,
    a_xor_mask: Int32,
    w_n: Int32,
    g0_off: Int32,
    g1_off: Int32,
    s2: Int32,
    s2_a: Int32,
    s2_b: Int32,
    acc,
):
    """4-warp-across-N x 1-warp-across-K K64 slab consumer (1..8 rows)."""
    cta_n_blocks = tile_n // 16
    tile_bytes = 4 * trellis_tile_u32(bits)
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = b_stage_base + w_n * Int32(n_frags * tile_bytes)

    a0_cur, a1_cur = ldmatrix_m8n8x2_b16(a_rd_cur)
    aw_cur = []
    bw_cur = []
    for jj in cutlass.range_constexpr(n_frags):
        tb = b_warp_base + Int32(jj * tile_bytes)
        aw_cur.append(ld_shared_u32(tb + g0_off))
        bw_cur.append(ld_shared_u32(tb + g1_off))

    for kk in cutlass.range_constexpr(4):
        o0_0, o1_0, o2_0, o3_0 = _dequant_mul1_words(
            bits, aw_cur[0], bw_cur[0], s2, s2_a, s2_b, zero_hfma2, opt_extract
        )
        if cutlass.const_expr(kk + 1 < 4):
            nxt_a_addr = a_rd_cur ^ (Int32((kk + 1) * 32) & a_xor_mask)
            a0_nxt, a1_nxt = ldmatrix_m8n8x2_b16(nxt_a_addr)
            nxt_b_base = b_warp_base + Int32((kk + 1) * k16_bytes)
            aw_nxt = []
            bw_nxt = []
            for jj in cutlass.range_constexpr(n_frags):
                tb_n = nxt_b_base + Int32(jj * tile_bytes)
                aw_nxt.append(ld_shared_u32(tb_n + g0_off))
                bw_nxt.append(ld_shared_u32(tb_n + g1_off))

        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc[0][0], acc[1][0], acc[2][0], acc[3][0],
            o0_0, o2_0, o1_0, o3_0, a0_cur, a1_cur,
        )
        acc[0][0], acc[1][0], acc[2][0], acc[3][0] = d0, d1, d2, d3

        for jj in cutlass.range_constexpr(1, n_frags):
            o0, o1, o2, o3 = _dequant_mul1_words(
                bits, aw_cur[jj], bw_cur[jj], s2, s2_a, s2_b, zero_hfma2, opt_extract
            )
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                o0, o2, o1, o3, a0_cur, a1_cur,
            )
            acc[jj * 4 + 0][0] = d0
            acc[jj * 4 + 1][0] = d1
            acc[jj * 4 + 2][0] = d2
            acc[jj * 4 + 3][0] = d3

        if cutlass.const_expr(kk + 1 < 4):
            a0_cur, a1_cur = a0_nxt, a1_nxt
            aw_cur, bw_cur = aw_nxt, bw_nxt


@cute.jit
def _consume_slab_n128_k64_g2(
    bits: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    zero_hfma2: cutlass.Constexpr[bool],
    opt_extract: cutlass.Constexpr[bool],
    b_stage_base: Int32,
    a0_rd_cur: Int32,
    a1_rd_cur: Int32,
    a1_xor_mask: Int32,
    w_n: Int32,
    g0_off: Int32,
    g1_off: Int32,
    s2: Int32,
    s2_a: Int32,
    s2_b: Int32,
    acc0,
    acc1,
):
    """2-group register B-reuse K64 slab consumer (9..16 rows, 100% bitwise identical)."""
    cta_n_blocks = tile_n // 16
    tile_bytes = 4 * trellis_tile_u32(bits)
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = b_stage_base + w_n * Int32(n_frags * tile_bytes)

    g0_a0, g0_a1 = ldmatrix_m8n8x2_b16(a0_rd_cur)
    g1_a0, g1_a1 = ldmatrix_m8n8x2_b16(a1_rd_cur)
    aw_cur = []
    bw_cur = []
    for jj in cutlass.range_constexpr(n_frags):
        tb = b_warp_base + Int32(jj * tile_bytes)
        aw_cur.append(ld_shared_u32(tb + g0_off))
        bw_cur.append(ld_shared_u32(tb + g1_off))

    for kk in cutlass.range_constexpr(4):
        o0_0, o1_0, o2_0, o3_0 = _dequant_mul1_words(
            bits, aw_cur[0], bw_cur[0], s2, s2_a, s2_b, zero_hfma2, opt_extract
        )
        if cutlass.const_expr(kk + 1 < 4):
            nxt_a0 = a0_rd_cur ^ Int32((kk + 1) * 32)
            nxt_a1 = a1_rd_cur ^ (Int32((kk + 1) * 32) & a1_xor_mask)
            g0_a0_n, g0_a1_n = ldmatrix_m8n8x2_b16(nxt_a0)
            g1_a0_n, g1_a1_n = ldmatrix_m8n8x2_b16(nxt_a1)
            nxt_b_base = b_warp_base + Int32((kk + 1) * k16_bytes)
            aw_nxt = []
            bw_nxt = []
            for jj in cutlass.range_constexpr(n_frags):
                tb_n = nxt_b_base + Int32(jj * tile_bytes)
                aw_nxt.append(ld_shared_u32(tb_n + g0_off))
                bw_nxt.append(ld_shared_u32(tb_n + g1_off))

        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc0[0][0], acc0[1][0], acc0[2][0], acc0[3][0],
            o0_0, o2_0, o1_0, o3_0, g0_a0, g0_a1,
        )
        acc0[0][0], acc0[1][0], acc0[2][0], acc0[3][0] = d0, d1, d2, d3
        e0, e1, e2, e3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc1[0][0], acc1[1][0], acc1[2][0], acc1[3][0],
            o0_0, o2_0, o1_0, o3_0, g1_a0, g1_a1,
        )
        acc1[0][0], acc1[1][0], acc1[2][0], acc1[3][0] = e0, e1, e2, e3

        for jj in cutlass.range_constexpr(1, n_frags):
            o0, o1, o2, o3 = _dequant_mul1_words(
                bits, aw_cur[jj], bw_cur[jj], s2, s2_a, s2_b, zero_hfma2, opt_extract
            )
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc0[jj * 4 + 0][0], acc0[jj * 4 + 1][0],
                acc0[jj * 4 + 2][0], acc0[jj * 4 + 3][0],
                o0, o2, o1, o3, g0_a0, g0_a1,
            )
            acc0[jj * 4 + 0][0] = d0
            acc0[jj * 4 + 1][0] = d1
            acc0[jj * 4 + 2][0] = d2
            acc0[jj * 4 + 3][0] = d3
            e0, e1, e2, e3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc1[jj * 4 + 0][0], acc1[jj * 4 + 1][0],
                acc1[jj * 4 + 2][0], acc1[jj * 4 + 3][0],
                o0, o2, o1, o3, g1_a0, g1_a1,
            )
            acc1[jj * 4 + 0][0] = e0
            acc1[jj * 4 + 1][0] = e1
            acc1[jj * 4 + 2][0] = e2
            acc1[jj * 4 + 3][0] = e3

        if cutlass.const_expr(kk + 1 < 4):
            g0_a0, g0_a1 = g0_a0_n, g0_a1_n
            g1_a0, g1_a1 = g1_a0_n, g1_a1_n
            aw_cur, bw_cur = aw_nxt, bw_nxt


class V41Mul1N128K64Kernel:
    """Persistent (N=128, K=64, 4wN x 1wK) + low-M bitwise-identical (N=64, K=64) MUL1 decode."""

    KERNEL_VERSION = 1

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        descriptor_bits: int,
        output_dtype: str = "fp32",
        swiglu_limit: float = 10.0,
        block_m: int = 16,
        in_kernel_sum: bool = False,
        fc1_split_k: int = 1,
        stages_t0: int = 3,
        stages_t1: int = 3,
        stages_low: int = 0,
        ctas_per_sm: int = 4,
        rot_splits: int = 10,
        wait_nanosleep: int = 16,
        zero_hfma2: bool = True,
        opt_extract: bool = True,
        wave_c3_throttle: bool = True,
        low_m_n32_thresh: int = 0,
        low_m_n64_thresh: int = 10,
        fc2_low_m_n64_thresh: int = 10,
    ):
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.top_k = int(top_k)
        self.descriptor_bits = int(descriptor_bits)
        self.output_dtype = str(output_dtype)
        self.output_bf16 = self.output_dtype == "bf16"
        self.swiglu_limit = float(swiglu_limit)
        self.block_m = int(block_m)
        self.in_kernel_sum = bool(in_kernel_sum)
        self.fc1_split_k = int(fc1_split_k)
        self.fc1_tile_n = 128
        self.fc2_tile_n = 128
        self.stages_t0 = int(stages_t0)
        self.stages_t1 = int(stages_t1)
        self.stages_low = int(stages_low) if int(stages_low) > 0 else max(self.stages_t0, self.stages_t1)
        self.ctas_per_sm = int(ctas_per_sm)
        self.rot_splits = int(rot_splits)
        self.batch_blocks = 0
        self.wait_nanosleep = int(wait_nanosleep)
        self.zero_hfma2 = bool(zero_hfma2)
        self.opt_extract = bool(opt_extract)
        self.wave_c3_throttle = bool(wave_c3_throttle)
        self.low_m_n32_thresh = int(low_m_n32_thresh)
        self.low_m_n64_thresh = int(low_m_n64_thresh)
        self.fc2_low_m_n64_thresh = int(fc2_low_m_n64_thresh)

        assert self.hidden_size % 128 == 0
        assert self.intermediate_size % 128 == 0
        assert self.output_dtype in ("fp32", "bf16")
        assert self.block_m in (8, 16)
        assert self.fc1_split_k in (1, 2)
        assert (self.hidden_size // 128) % self.fc1_split_k == 0

        (
            self.a_off,
            self.a_off_g2,
            self.epi_off,
            self.zero16_off,
            self.ctrl_off,
            self.smem_words,
        ) = _smem_layout_n128_k64(self.stages_t0, self.stages_t1, self.stages_low, self.block_m)
        smem_bytes = self.smem_words * 4 + 1024
        max_fit = max(1, 102400 // smem_bytes)
        if self.ctas_per_sm > max_fit:
            self.ctas_per_sm = max_fit

    def cache_key(self) -> tuple[object, ...]:
        return (
            "v41_mul1_n128_k64",
            self.KERNEL_VERSION,
            self.hidden_size,
            self.intermediate_size,
            self.top_k,
            self.descriptor_bits,
            self.output_dtype,
            self.swiglu_limit,
            self.block_m,
            self.in_kernel_sum,
            self.fc1_split_k,
            self.stages_t0,
            self.stages_t1,
            self.stages_low,
            self.ctas_per_sm,
            self.rot_splits,
            self.wait_nanosleep,
            self.zero_hfma2,
            self.opt_extract,
            self.wave_c3_throttle,
            self.low_m_n32_thresh,
            self.low_m_n64_thresh,
            self.fc2_low_m_n64_thresh,
        )

    @cute.jit
    def _fetch_b_slab_k64(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_addr: Int64,
        warp_id: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
    ):
        cta_n_blocks = tile_n // 16
        chunks_per_k16 = cta_n_blocks * (trellis_tile_u32(bits) // 4)
        k16_bytes = chunks_per_k16 * 16
        dst0 = b_stage_base + warp_id * Int32(k16_bytes) + lane * Int32(16)
        if cutlass.const_expr(tile_n == 128):
            # Pass 0: 100% unpredicated (32 x 16B = 512B per k16 row).
            # Pass 1: exact tail (+512B compile-time immediate -> 0 step reg, 0 IADD.64!).
            _cp_async4_l2hint(dst0, b_slab_addr, b_l2_policy)
            rem = chunks_per_k16 - 32
            _cp_async4_pred_l2hint(
                dst0 + Int32(512),
                b_slab_addr + Int64(512),
                (lane < Int32(rem)).to(Int32),
                b_l2_policy,
            )
        else:
            # tile_n == 64: 20 (K2.5) or 24 (K3) chunks per k16 -> 1 single cp.async!
            _cp_async4_pred_l2hint(
                dst0,
                b_slab_addr,
                (lane < Int32(chunks_per_k16)).to(Int32),
                b_l2_policy,
            )

    @cute.jit
    def _epilogue_4warp_nofold(
        self,
        tile_n: cutlass.Constexpr[int],
        row_base: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc,
        global_scale_f32: cutlass.Float32,
        row_sum_base: Int64,
        output_n_tile: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        w_n: Int32,
        lane: Int32,
    ):
        """Zero-fold, zero-sync_threads 4-warp parallel epilogue."""
        row0 = (lane & Int32(3)) << Int32(1)
        row1 = row0 + Int32(1)
        col_lo0 = lane >> Int32(2)
        col_hi0 = col_lo0 + Int32(8)

        scale_eff = (
            cutlass.Float32(6.9296875) * global_scale_f32
            if cutlass.const_expr(self.zero_hfma2)
            else global_scale_f32
        )
        rb0 = cutlass.Float32(0.0)
        rb1 = cutlass.Float32(0.0)
        if cutlass.const_expr(self.zero_hfma2):
            kbias_gs = cutlass.Float32(-10.3828125) * global_scale_f32
            r_in = (
                lane >= Int32(row_base)
                and lane < valid_rows
                and lane < Int32(row_base + 8)
            ).to(Int32)
            rs_l = _ld_global_cg_f32_pred(
                row_sum_base + Int64(route_lane) * Int64(4), r_in
            )
            rb0 = cute.arch.shuffle_sync(rs_l, row0 + Int32(row_base)) * kbias_gs
            rb1 = cute.arch.shuffle_sync(rs_l, row1 + Int32(row_base)) * kbias_gs

        if cutlass.const_expr(tile_n == 128):
            half_out_base = smem_base + Int32(self.epi_off) + w_n * Int32(640)
            col_lo1 = col_lo0 + Int32(16)
            col_hi1 = col_lo0 + Int32(24)
            st_shared_f16_from_f32(
                half_out_base + (row0 * Int32(40) + col_lo0) * Int32(2),
                acc[0][0] * scale_eff + rb0,
            )
            st_shared_f16_from_f32(
                half_out_base + (row1 * Int32(40) + col_lo0) * Int32(2),
                acc[1][0] * scale_eff + rb1,
            )
            st_shared_f16_from_f32(
                half_out_base + (row0 * Int32(40) + col_hi0) * Int32(2),
                acc[2][0] * scale_eff + rb0,
            )
            st_shared_f16_from_f32(
                half_out_base + (row1 * Int32(40) + col_hi0) * Int32(2),
                acc[3][0] * scale_eff + rb1,
            )
            st_shared_f16_from_f32(
                half_out_base + (row0 * Int32(40) + col_lo1) * Int32(2),
                acc[4][0] * scale_eff + rb0,
            )
            st_shared_f16_from_f32(
                half_out_base + (row1 * Int32(40) + col_lo1) * Int32(2),
                acc[5][0] * scale_eff + rb1,
            )
            st_shared_f16_from_f32(
                half_out_base + (row0 * Int32(40) + col_hi1) * Int32(2),
                acc[6][0] * scale_eff + rb0,
            )
            st_shared_f16_from_f32(
                half_out_base + (row1 * Int32(40) + col_hi1) * Int32(2),
                acc[7][0] * scale_eff + rb1,
            )
            cute.arch.sync_warp()
            row = lane >> Int32(2)
            c8 = lane & Int32(3)
            route_idx = cute.arch.shuffle_sync(route_lane, row + Int32(row_base))
            if row + Int32(row_base) < valid_rows:
                q0, q1, q2, q3 = ld_shared_v4_u32(
                    half_out_base + row * Int32(80) + c8 * Int32(16)
                )
                out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                    output_n_tile * Int32(128) + w_n * Int32(32) + c8 * Int32(8)
                )
                st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
        else:
            half_out_base = smem_base + Int32(self.epi_off) + w_n * Int32(384)
            st_shared_f16_from_f32(
                half_out_base + (row0 * Int32(24) + col_lo0) * Int32(2),
                acc[0][0] * scale_eff + rb0,
            )
            st_shared_f16_from_f32(
                half_out_base + (row1 * Int32(24) + col_lo0) * Int32(2),
                acc[1][0] * scale_eff + rb1,
            )
            st_shared_f16_from_f32(
                half_out_base + (row0 * Int32(24) + col_hi0) * Int32(2),
                acc[2][0] * scale_eff + rb0,
            )
            st_shared_f16_from_f32(
                half_out_base + (row1 * Int32(24) + col_hi0) * Int32(2),
                acc[3][0] * scale_eff + rb1,
            )
            cute.arch.sync_warp()
            row = lane >> Int32(1)
            c8 = lane & Int32(1)
            route_idx = cute.arch.shuffle_sync(route_lane, row + Int32(row_base))
            if lane < Int32(16) and row + Int32(row_base) < valid_rows:
                q0, q1, q2, q3 = ld_shared_v4_u32(
                    half_out_base + row * Int32(48) + c8 * Int32(16)
                )
                out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                    output_n_tile * Int32(tile_n) + w_n * Int32(16) + c8 * Int32(8)
                )
                st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)

    @cute.jit
    def _run_gemm_k64_g1(
        self,
        tile_n: cutlass.Constexpr[int],
        bits: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
        row_sum_base: Int64,
        output_n_tile: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_id: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        g0_off, g1_off, s2, s2_a, s2_b = _mul1_lane_geom(bits, lane)
        cta_n_blocks = tile_n // 16
        n_frags = 2 if tile_n == 128 else 1
        b_stage_bytes = _b_k64_stage_bytes(tile_n, bits)
        pref = stages - 1
        b_slab_step_bytes = Int64(4) * b_k16_stride_u32 * Int64(4)

        chunks_per_k16 = cta_n_blocks * (trellis_tile_u32(bits) // 4)
        safe_lane = (
            lane
            if cutlass.const_expr(tile_n == 128)
            else cutlass.select_(lane < Int32(chunks_per_k16), lane, Int32(0))
        )
        b_base_addr = (
            b_tensor_base
            + (
                b_tile_base_u32
                + Int64(warp_id) * b_k16_stride_u32
                + Int64(safe_lane) * Int64(4)
            )
            * Int64(4)
        )

        a_base = smem_base + Int32(self.a_off)
        zero16_addr = smem_base + Int32(self.zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c_half = l16 >> Int32(3)

        a_rd_base0 = zero16_addr
        a_rd_mask = Int32(0)
        if r_ldm < valid_rows:
            a_rd_base0 = a_base + (((r_ldm << Int32(3)) + (c_half ^ r_ldm)) << Int32(4))
            a_rd_mask = Int32(-1)

        row_a = (tid >> Int32(3)) & Int32(7)
        c0_a = tid & Int32(7)
        route0 = cute.arch.shuffle_sync(route_lane, row_a)
        a_swz_off0 = ((row_a << Int32(3)) + (c0_a ^ row_a)) << Int32(4)
        a_valid0 = (tid < Int32(64) and row_a < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        in_flight = k_slabs
        if in_flight > Int32(pref):
            in_flight = Int32(pref)

        if wait_dep != Int32(0):
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab_k64(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        warp_id, lane, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            if cutlass.const_expr(not self.in_kernel_sum):
                if signal_pdl != Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()

            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    cp_async4_shared_global_pred(
                        a_base + Int32(p * _A_K64_SLAB_BYTES) + a_swz_off0,
                        a_row_base0 + Int64(p * 128),
                        a_valid0,
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if cutlass.const_expr(not self.in_kernel_sum):
                if signal_pdl != Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab_k64(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        warp_id, lane, b_l2_policy,
                    )
                    cp_async4_shared_global_pred(
                        a_base + Int32(p * _A_K64_SLAB_BYTES) + a_swz_off0,
                        a_row_base0 + Int64(p * 128),
                        a_valid0,
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        for idx in cutlass.range_constexpr(4 * n_frags):
            acc[idx].fill(0.0)

        b_ring_bytes = Int32(stages * b_stage_bytes)
        a_ring_bytes = Int32(stages * _A_K64_SLAB_BYTES)
        rd_b_off = Int32(0)
        wr_b_off = Int32(pref * b_stage_bytes)
        rd_a_off = Int32(0)
        wr_a_off = Int32(pref * _A_K64_SLAB_BYTES)
        b_next_addr = b_base_addr + Int64(pref) * b_slab_step_bytes
        a_next_addr = a_row_base0 + Int64(pref * 128)
        steady_end = k_slabs - Int32(pref)
        s = Int32(0)
        while s < steady_end:
            self._fetch_b_slab_k64(
                bits, tile_n, smem_base + wr_b_off, b_next_addr,
                warp_id, lane, b_l2_policy,
            )
            cp_async4_shared_global_pred(
                a_base + wr_a_off + a_swz_off0,
                a_next_addr,
                a_valid0,
            )
            cute.arch.cp_async_commit_group()
            b_next_addr += b_slab_step_bytes
            a_next_addr += Int64(128)
            wr_b_off += Int32(b_stage_bytes)
            if wr_b_off == b_ring_bytes:
                wr_b_off = Int32(0)
            wr_a_off += Int32(_A_K64_SLAB_BYTES)
            if wr_a_off == a_ring_bytes:
                wr_a_off = Int32(0)

            if cutlass.const_expr(tile_n != 32) or warp_id < Int32(2):
                _consume_slab_n128_k64_g1(
                    bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                    smem_base + rd_b_off,
                    a_rd_base0 + (rd_a_off & a_rd_mask),
                    a_rd_mask,
                    warp_id, g0_off, g1_off, s2, s2_a, s2_b, acc,
                )

            rd_b_off += Int32(b_stage_bytes)
            if rd_b_off == b_ring_bytes:
                rd_b_off = Int32(0)
            rd_a_off += Int32(_A_K64_SLAB_BYTES)
            if rd_a_off == a_ring_bytes:
                rd_a_off = Int32(0)
            cute.arch.cp_async_wait_group(pref - 1)
            cute.arch.sync_threads()
            s += Int32(1)

        while s < k_slabs:
            if cutlass.const_expr(tile_n != 32) or warp_id < Int32(2):
                _consume_slab_n128_k64_g1(
                    bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                    smem_base + rd_b_off,
                    a_rd_base0 + (rd_a_off & a_rd_mask),
                    a_rd_mask,
                    warp_id, g0_off, g1_off, s2, s2_a, s2_b, acc,
                )
            rd_b_off += Int32(b_stage_bytes)
            if rd_b_off == b_ring_bytes:
                rd_b_off = Int32(0)
            rd_a_off += Int32(_A_K64_SLAB_BYTES)
            if rd_a_off == a_ring_bytes:
                rd_a_off = Int32(0)
            if s + Int32(1) < k_slabs:
                _cp_async_wait_rem(k_slabs - Int32(2) - s, pref - 1)
                cute.arch.sync_threads()
            s += Int32(1)

        if cutlass.const_expr(tile_n != 32) or warp_id < Int32(2):
            self._epilogue_4warp_nofold(
                tile_n, 0, c_tensor_base, c_stride_elem, acc,
                global_scale_f32, row_sum_base, output_n_tile,
                route_lane, valid_rows, smem_base, warp_id, lane,
            )

    @cute.jit
    def _run_gemm_k64_g2(
        self,
        tile_n: cutlass.Constexpr[int],
        bits: cutlass.Constexpr[int],
        g2_stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
        row_sum_base: Int64,
        output_n_tile: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_id: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        g0_off, g1_off, s2, s2_a, s2_b = _mul1_lane_geom(bits, lane)
        cta_n_blocks = tile_n // 16
        n_frags = 2 if tile_n == 128 else 1
        b_stage_bytes = _b_k64_stage_bytes(tile_n, bits)
        a_g2_stride = 2 * _A_K64_SLAB_BYTES
        pref = g2_stages - 1
        b_slab_step_bytes = Int64(4) * b_k16_stride_u32 * Int64(4)

        b_base_addr = (
            b_tensor_base
            + (
                b_tile_base_u32
                + Int64(warp_id) * b_k16_stride_u32
                + Int64(lane) * Int64(4)
            )
            * Int64(4)
        )

        a_base = smem_base + Int32(self.a_off_g2)
        zero16_addr = smem_base + Int32(self.zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c_half = l16 >> Int32(3)
        swz0 = ((r_ldm << Int32(3)) + (c_half ^ r_ldm)) << Int32(4)

        a0_rd_base0 = a_base + swz0
        a1_rd_base0 = zero16_addr
        a1_rd_mask = Int32(0)
        if r_ldm + Int32(8) < valid_rows:
            a1_rd_base0 = a_base + Int32(_A_K64_SLAB_BYTES) + swz0
            a1_rd_mask = Int32(-1)

        # Single cp.async per thread loads all 16 rows x 64 FP16 = 128 x 16B!
        row_g2 = tid >> Int32(3)
        c0_a = tid & Int32(7)
        r_lo = row_g2 & Int32(7)
        r_hi = row_g2 >> Int32(3)
        route_g2 = cute.arch.shuffle_sync(route_lane, row_g2)
        a_swz_g2 = (((r_lo << Int32(3)) + (c0_a ^ r_lo)) << Int32(4)) + (r_hi << Int32(10))
        a_valid_g2 = (row_g2 < valid_rows).to(Int32)
        a_row_base_g2 = (
            a_tensor_base
            + Int64(route_g2) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        in_flight = k_slabs
        if in_flight > Int32(pref):
            in_flight = Int32(pref)

        if wait_dep != Int32(0):
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab_k64(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        warp_id, lane, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            if cutlass.const_expr(not self.in_kernel_sum):
                if signal_pdl != Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()

            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    cp_async4_shared_global_pred(
                        a_base + Int32(p * a_g2_stride) + a_swz_g2,
                        a_row_base_g2 + Int64(p * 128),
                        a_valid_g2,
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if cutlass.const_expr(not self.in_kernel_sum):
                if signal_pdl != Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab_k64(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        warp_id, lane, b_l2_policy,
                    )
                    cp_async4_shared_global_pred(
                        a_base + Int32(p * a_g2_stride) + a_swz_g2,
                        a_row_base_g2 + Int64(p * 128),
                        a_valid_g2,
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        acc0 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        acc1 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        for idx in cutlass.range_constexpr(4 * n_frags):
            acc0[idx].fill(0.0)
            acc1[idx].fill(0.0)

        b_ring_bytes = Int32(g2_stages * b_stage_bytes)
        a_ring_bytes = Int32(g2_stages * a_g2_stride)
        rd_b_off = Int32(0)
        wr_b_off = Int32(pref * b_stage_bytes)
        rd_a_off = Int32(0)
        wr_a_off = Int32(pref * a_g2_stride)
        b_next_addr = b_base_addr + Int64(pref) * b_slab_step_bytes
        a_next_addr = a_row_base_g2 + Int64(pref * 128)
        steady_end = k_slabs - Int32(pref)
        s = Int32(0)
        while s < steady_end:
            self._fetch_b_slab_k64(
                bits, tile_n, smem_base + wr_b_off, b_next_addr,
                warp_id, lane, b_l2_policy,
            )
            cp_async4_shared_global_pred(
                a_base + wr_a_off + a_swz_g2,
                a_next_addr,
                a_valid_g2,
            )
            cute.arch.cp_async_commit_group()
            b_next_addr += b_slab_step_bytes
            a_next_addr += Int64(128)
            wr_b_off += Int32(b_stage_bytes)
            if wr_b_off == b_ring_bytes:
                wr_b_off = Int32(0)
            wr_a_off += Int32(a_g2_stride)
            if wr_a_off == a_ring_bytes:
                wr_a_off = Int32(0)

            _consume_slab_n128_k64_g2(
                bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                smem_base + rd_b_off,
                a0_rd_base0 + rd_a_off,
                a1_rd_base0 + (rd_a_off & a1_rd_mask),
                a1_rd_mask,
                warp_id, g0_off, g1_off, s2, s2_a, s2_b, acc0, acc1,
            )

            rd_b_off += Int32(b_stage_bytes)
            if rd_b_off == b_ring_bytes:
                rd_b_off = Int32(0)
            rd_a_off += Int32(a_g2_stride)
            if rd_a_off == a_ring_bytes:
                rd_a_off = Int32(0)
            cute.arch.cp_async_wait_group(pref - 1)
            cute.arch.sync_threads()
            s += Int32(1)

        while s < k_slabs:
            _consume_slab_n128_k64_g2(
                bits, tile_n, n_frags, self.zero_hfma2, self.opt_extract,
                smem_base + rd_b_off,
                a0_rd_base0 + rd_a_off,
                a1_rd_base0 + (rd_a_off & a1_rd_mask),
                a1_rd_mask,
                warp_id, g0_off, g1_off, s2, s2_a, s2_b, acc0, acc1,
            )
            rd_b_off += Int32(b_stage_bytes)
            if rd_b_off == b_ring_bytes:
                rd_b_off = Int32(0)
            rd_a_off += Int32(a_g2_stride)
            if rd_a_off == a_ring_bytes:
                rd_a_off = Int32(0)
            if s + Int32(1) < k_slabs:
                _cp_async_wait_rem(k_slabs - Int32(2) - s, pref - 1)
                cute.arch.sync_threads()
            s += Int32(1)

        # Disjoint per-warp epilogue scratch: only sync_warp() between row0..7 and row8..15!
        self._epilogue_4warp_nofold(
            tile_n, 0, c_tensor_base, c_stride_elem, acc0,
            global_scale_f32, row_sum_base, output_n_tile,
            route_lane, valid_rows, smem_base, warp_id, lane,
        )
        cute.arch.sync_warp()
        self._epilogue_4warp_nofold(
            tile_n, 8, c_tensor_base, c_stride_elem, acc1,
            global_scale_f32, row_sum_base, output_n_tile,
            route_lane, valid_rows, smem_base, warp_id, lane,
        )

    @cute.jit
    def _run_fused_act_block(
        self,
        fc1_base: Int64,
        fc1_split_stride_bytes: Int64,
        activated_base: Int64,
        act_row_sum_base: Int64,
        intermediate_rotations: cute.Tensor,
        combined_expert: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        warp_id: Int32,
        lane: Int32,
    ):
        nblk = Int32(self.intermediate_size // 128)
        total_units = valid_rows * nblk
        isz = Int64(self.intermediate_size)
        exp_rot_base = Int64(combined_expert) * Int64(3 * self.intermediate_size)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        lim = cutlass.Float32(self.swiglu_limit)
        nlim = cutlass.Float32(-self.swiglu_limit)

        u = warp_id
        while u < total_units:
            r = u // nblk
            blk = u - r * nblk
            route = cute.arch.shuffle_sync(route_lane, r)
            col0 = blk * Int32(128) + lane * Int32(4)
            g_off = Int64(route) * Int64(2 * self.intermediate_size) + Int64(col0)
            u_off = g_off + isz
            s_off = exp_rot_base + Int64(col0)

            g_addr0 = fc1_base + g_off * Int64(2)
            u_addr0 = fc1_base + u_off * Int64(2)
            gp01, gp23 = _ld_global_cg_v2_u32(g_addr0)
            up01, up23 = _ld_global_cg_v2_u32(u_addr0)
            g0, g1 = f16x2_to_f32x2(gp01)
            g2, g3 = f16x2_to_f32x2(gp23)
            u0, u1 = f16x2_to_f32x2(up01)
            u2, u3 = f16x2_to_f32x2(up23)

            for ks in cutlass.range_constexpr(1, self.fc1_split_k):
                ks_off = Int64(ks) * fc1_split_stride_bytes
                gp01_k, gp23_k = _ld_global_cg_v2_u32(g_addr0 + ks_off)
                up01_k, up23_k = _ld_global_cg_v2_u32(u_addr0 + ks_off)
                gk0, gk1 = f16x2_to_f32x2(gp01_k)
                gk2, gk3 = f16x2_to_f32x2(gp23_k)
                uk0, uk1 = f16x2_to_f32x2(up01_k)
                uk2, uk3 = f16x2_to_f32x2(up23_k)
                g0 += gk0
                g1 += gk1
                g2 += gk2
                g3 += gk3
                u0 += uk0
                u1 += uk1
                u2 += uk2
                u3 += uk3

            svg01, svg23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off))
            svu01, svu23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz))
            sd01, sd23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz + isz))

            gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = _had128_quad_pair_branchless(
                g0, g1, g2, g3, u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4
            )
            svg0, svg1 = f16x2_to_f32x2(svg01)
            svg2, svg3 = f16x2_to_f32x2(svg23)
            svu0, svu1 = f16x2_to_f32x2(svu01)
            svu2, svu3 = f16x2_to_f32x2(svu23)
            sd0, sd1 = f16x2_to_f32x2(sd01)
            sd2, sd3 = f16x2_to_f32x2(sd23)

            ig0 = gh0 * svg0
            iu0 = uh0 * svu0
            if ig0 > lim:
                ig0 = lim
            if iu0 > lim:
                iu0 = lim
            if iu0 < nlim:
                iu0 = nlim
            ig1 = gh1 * svg1
            iu1 = uh1 * svu1
            if ig1 > lim:
                ig1 = lim
            if iu1 > lim:
                iu1 = lim
            if iu1 < nlim:
                iu1 = nlim
            ig2 = gh2 * svg2
            iu2 = uh2 * svu2
            if ig2 > lim:
                ig2 = lim
            if iu2 > lim:
                iu2 = lim
            if iu2 < nlim:
                iu2 = nlim
            ig3 = gh3 * svg3
            iu3 = uh3 * svu3
            if ig3 > lim:
                ig3 = lim
            if iu3 > lim:
                iu3 = lim
            if iu3 < nlim:
                iu3 = nlim

            a0 = (ig0 / (cutlass.Float32(1.0) + cute.math.exp(-ig0, fastmath=False))) * iu0 * sd0
            a1 = (ig1 / (cutlass.Float32(1.0) + cute.math.exp(-ig1, fastmath=False))) * iu1 * sd1
            a2 = (ig2 / (cutlass.Float32(1.0) + cute.math.exp(-ig2, fastmath=False))) * iu2 * sd2
            a3 = (ig3 / (cutlass.Float32(1.0) + cute.math.exp(-ig3, fastmath=False))) * iu3 * sd3
            o0, o1, o2, o3 = _had128_quad_branchless(a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4)
            p01 = pack_f32x2_to_f16x2(o0, o1)
            p23 = pack_f32x2_to_f16x2(o2, o3)
            out_off = Int64(route) * isz + Int64(col0)
            st_global_v2_u32(activated_base + out_off * Int64(2), p01, p23)
            if cutlass.const_expr(self.zero_hfma2):
                af0, af1 = f16x2_to_f32x2(p01)
                af2, af3 = f16x2_to_f32x2(p23)
                asum = (af0 + af1) + (af2 + af3)
                for d in cutlass.range_constexpr(5):
                    asum = asum + cute.arch.shuffle_sync_bfly(asum, offset=(1 << d))
                if lane == Int32(0):
                    _st_shared_f32(smem_base + u * Int32(4), asum)
            u += Int32(4)

        if cutlass.const_expr(self.zero_hfma2):
            cute.arch.sync_threads()
            r_idx = warp_id
            while r_idx < valid_rows:
                route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                vs = cutlass.Float32(0.0)
                if lane < nblk:
                    vs = _ld_shared_f32(smem_base + (r_idx * nblk + lane) * Int32(4))
                for d in cutlass.range_constexpr(5):
                    vs = vs + cute.arch.shuffle_sync_bfly(vs, offset=(1 << d))
                if lane == Int32(0):
                    _st_global_f32(act_row_sum_base + Int64(route_r) * Int64(4), vs)
                r_idx += Int32(4)

    @cute.jit
    def _run_inline_topk_sum_blk(
        self,
        fc2_base: Int64,
        output_base: Int64,
        topk_weights: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        down_svh: cute.Tensor,
        ws_blk_done_base: Int64,
        blk_done_target: Int32,
        sum_cta_idx: Int32,
        total_experts: Int32,
        route_num_experts: Int32,
        active_m: Int32,
        warp_id: Int32,
        lane: Int32,
        fc2_policy: Uint64,
    ):
        """Per-H128-block overlapped inline top-k sum (overlaps with FC2 tail!)."""
        nblk = Int32(self.hidden_size // 128)
        total_units = active_m * nblk
        unit = sum_cta_idx * Int32(4) + warp_id
        if unit < total_units:
            sg0 = _lane_bit_sign_f32(lane, Int32(1))
            sg1 = _lane_bit_sign_f32(lane, Int32(2))
            sg2 = _lane_bit_sign_f32(lane, Int32(4))
            sg3 = _lane_bit_sign_f32(lane, Int32(8))
            sg4 = _lane_bit_sign_f32(lane, Int32(16))

            token = unit // nblk
            blk = unit - token * nblk
            col0 = blk * Int32(128) + lane * Int32(4)
            my_valid = Int32(0)
            my_expert = Int32(0)
            my_weight = cutlass.Float32(0.0)
            if lane < Int32(self.top_k):
                row_l = Int64(token) * Int64(self.top_k) + Int64(lane)
                raw_e = raw_topk_ids[row_l].to(Int32)
                in_map = (raw_e >= Int32(0) and raw_e < route_num_experts).to(Int32)
                safe_raw = cutlass.select_(in_map != Int32(0), raw_e, Int32(0))
                ex = _ld_global_nc_i32_pred(
                    get_ptr_as_int64(global_to_combined, Int64(safe_raw)),
                    in_map,
                )
                if in_map == Int32(0):
                    ex = Int32(-1)
                if ex >= Int32(0) and ex < total_experts:
                    my_valid = Int32(1)
                    my_expert = ex
                    my_weight = topk_weights[row_l].to(cutlass.Float32)

            valid_mask = _vote_ballot_u32(my_valid)

            # Wait ONLY for THIS H128 block's FC2 tiles (overlaps with rest of FC2!).
            if lane == Int32(0):
                b_addr = ws_blk_done_base + Int64(blk) * Int64(4)
                done_v = _ld_global_acquire_gpu_i32(b_addr)
                while done_v < blk_done_target:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    done_v = _ld_global_acquire_gpu_i32(b_addr)
            cute.arch.sync_warp()

            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            acc2 = cutlass.Float32(0.0)
            acc3 = cutlass.Float32(0.0)
            base_row0 = Int64(token) * Int64(self.top_k * self.hidden_size) + Int64(col0)
            for r in cutlass.range_constexpr(self.top_k):
                v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
                ex_r = cute.arch.shuffle_sync(my_expert, Int32(r))
                w_r = cute.arch.shuffle_sync(my_weight, Int32(r))
                s_r = Int64(ex_r) * Int64(self.hidden_size) + Int64(col0)
                sp01_r, sp23_r = _ld_global_nc_v2_u32_pred(
                    get_ptr_as_int64(down_svh, s_r), v_r
                )
                row_r = base_row0 + Int64(r * self.hidden_size)
                p01_r, p23_r = _ld_global_l1na_v2_u32_l2hint_pred(
                    fc2_base + row_r * Int64(2), v_r, fc2_policy
                )
                v0, v1 = f16x2_to_f32x2(p01_r)
                v2, v3 = f16x2_to_f32x2(p23_r)
                h0, h1, h2, h3 = _had128_quad_branchless(
                    v0, v1, v2, v3, sg0, sg1, sg2, sg3, sg4
                )
                s0, s1 = f16x2_to_f32x2(sp01_r)
                s2, s3 = f16x2_to_f32x2(sp23_r)
                acc0 += h0 * s0 * w_r
                acc1 += h1 * s1 * w_r
                acc2 += h2 * s2 * w_r
                acc3 += h3 * s3 * w_r

            out_elem = Int64(token) * Int64(self.hidden_size) + Int64(col0)
            if cutlass.const_expr(self.output_bf16):
                st_global_v2_u32_l2hint(
                    output_base + out_elem * Int64(2),
                    _pack_f32x2_to_bf16x2_exact(acc0, acc1),
                    _pack_f32x2_to_bf16x2_exact(acc2, acc3),
                    fc2_policy,
                )
            else:
                _st_global_v4_f32_l2hint(
                    output_base + out_elem * Int64(4),
                    acc0, acc1, acc2, acc3,
                    fc2_policy,
                )

    @cute.jit
    def _inline_route_pack(
        self,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        ws_base: Int64,
        smem_base: Int32,
        tid: Int32,
        warp_id: Int32,
        lane: Int32,
        live_routes: Int32,
        route_num_experts: Int32,
        total_experts: Int32,
    ):
        bm_shift = 4 if self.block_m == 16 else 3
        bm_mask = self.block_m - 1

        done_fast = Int32(0)
        if live_routes <= Int32(32):
            fast_ok = Int32(0)
            if warp_id == Int32(0):
                ex_w = Int32(-1)
                if lane < live_routes:
                    raw_w = raw_topk_ids[lane].to(Int32)
                    if raw_w >= Int32(0) and raw_w < route_num_experts:
                        e_w = global_to_combined[raw_w].to(Int32)
                        if e_w >= Int32(0) and e_w < total_experts:
                            ex_w = e_w
                val_mask = _vote_ballot_u32((ex_w >= Int32(0)).to(Int32))
                eq_mask = _match_any_sync_u32(ex_w) & val_mask
                cnt_w = _popc_u32(eq_mask) if ex_w >= Int32(0) else Int32(0)
                too_big = _vote_ballot_u32((cnt_w > Int32(self.block_m)).to(Int32))
                if too_big == Uint32(0):
                    fast_ok = Int32(1)
                    lower_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                    rank_w = _popc_u32(eq_mask & lower_mask)
                    is_head = (ex_w >= Int32(0) and rank_w == Int32(0)).to(Int32)
                    head_mask = _vote_ballot_u32(is_head)
                    tot_blks = _popc_u32(head_mask)
                    has_g2_m = _vote_ballot_u32((cnt_w > Int32(8)).to(Int32))
                    has_g2_f = (has_g2_m != Uint32(0)).to(Int32)
                    my_blk_head = _popc_u32(head_mask & lower_mask)
                    head_lane = _ctz_u32(eq_mask) if ex_w >= Int32(0) else Int32(0)
                    my_blk = cute.arch.shuffle_sync(my_blk_head, head_lane)
                    if is_head != Int32(0):
                        block_expert_ids[my_blk] = ex_w | (cnt_w << Int32(16))
                    if ex_w >= Int32(0):
                        packed_route_indices[my_blk * Int32(self.block_m) + rank_w] = lane
                    if lane == Int32(0):
                        st_shared_i32(
                            smem_base + Int32(self.ctrl_off + 28),
                            (tot_blks + Int32(1)) | (has_g2_f << Int32(16)),
                        )
                if lane == Int32(0):
                    st_shared_i32(smem_base + Int32(self.ctrl_off + 24), fast_ok)
            cute.arch.sync_threads()
            done_fast = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 24))
            if done_fast != Int32(0):
                if tid == Int32(0):
                    _st_global_release_gpu_i32(
                        ws_base + Int64(_WS64_ROUTE_READY * 4),
                        ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 28)),
                    )

        if done_fast == Int32(0):
            i = tid
            while i < total_experts:
                st_shared_i32(smem_base + i * Int32(4), Int32(0))
                i += Int32(128)
            cute.arch.sync_threads()

            ex0 = Int32(-1)
            ex1 = Int32(-1)
            ex2 = Int32(-1)
            r0 = tid
            if r0 < live_routes:
                raw0 = raw_topk_ids[r0].to(Int32)
                if raw0 >= Int32(0) and raw0 < route_num_experts:
                    e0 = global_to_combined[raw0].to(Int32)
                    if e0 >= Int32(0) and e0 < total_experts:
                        ex0 = e0
                        _atomic_add_shared_i32(smem_base + e0 * Int32(4), Int32(1))
            r1 = tid + Int32(128)
            if r1 < live_routes:
                raw1 = raw_topk_ids[r1].to(Int32)
                if raw1 >= Int32(0) and raw1 < route_num_experts:
                    e1 = global_to_combined[raw1].to(Int32)
                    if e1 >= Int32(0) and e1 < total_experts:
                        ex1 = e1
                        _atomic_add_shared_i32(smem_base + e1 * Int32(4), Int32(1))
            r2 = tid + Int32(256)
            if r2 < live_routes:
                raw2 = raw_topk_ids[r2].to(Int32)
                if raw2 >= Int32(0) and raw2 < route_num_experts:
                    e2 = global_to_combined[raw2].to(Int32)
                    if e2 >= Int32(0) and e2 < total_experts:
                        ex2 = e2
                        _atomic_add_shared_i32(smem_base + e2 * Int32(4), Int32(1))
            cute.arch.sync_threads()

            per_t = (total_experts + Int32(127)) >> Int32(7)
            e_start = tid * per_t
            e_end = e_start + per_t
            if e_end > total_experts:
                e_end = total_experts

            my_blks = Int32(0)
            e = e_start
            while e < e_end:
                c = ld_shared_i32_relaxed(smem_base + e * Int32(4))
                if c > Int32(0):
                    my_blks += (c + Int32(bm_mask)) >> Int32(bm_shift)
                e += Int32(1)

            val = my_blks
            for d in cutlass.range_constexpr(5):
                st = 1 << d
                up = cute.arch.shuffle_sync_up(val, offset=st)
                if lane >= Int32(st):
                    val += up
            scan_base = smem_base + Int32(2048 * 4)
            if lane == Int32(31):
                st_shared_i32(scan_base + warp_id * Int32(4), val)
            cute.arch.sync_threads()

            w0 = ld_shared_i32_relaxed(scan_base + Int32(0))
            w1 = ld_shared_i32_relaxed(scan_base + Int32(4))
            w2 = ld_shared_i32_relaxed(scan_base + Int32(8))
            w3 = ld_shared_i32_relaxed(scan_base + Int32(12))
            warp_base = Int32(0)
            if warp_id == Int32(1):
                warp_base = w0
            elif warp_id == Int32(2):
                warp_base = w0 + w1
            elif warp_id == Int32(3):
                warp_base = w0 + w1 + w2
            run_blk = warp_base + val - my_blks
            total_blocks = w0 + w1 + w2 + w3

            local_has_g2 = Int32(0)
            e = e_start
            while e < e_end:
                c = ld_shared_i32_relaxed(smem_base + e * Int32(4))
                if c > Int32(0):
                    nb = (c + Int32(bm_mask)) >> Int32(bm_shift)
                    st_shared_i32(smem_base + e * Int32(4), run_blk << Int32(16))
                    b = Int32(0)
                    while b < nb:
                        rem = c - (b << Int32(bm_shift))
                        vr = Int32(self.block_m)
                        if rem < vr:
                            vr = rem
                        if vr > Int32(8):
                            local_has_g2 = Int32(1)
                        same_next = (b + Int32(1) < nb).to(Int32)
                        packed_meta = e | (vr << Int32(16)) | (same_next << Int32(30))
                        block_expert_ids[run_blk + b] = packed_meta
                        b += Int32(1)
                    run_blk += nb
                e += Int32(1)
            g2_w = (_vote_ballot_u32(local_has_g2) != Uint32(0)).to(Int32)
            if lane == Int32(0):
                st_shared_i32(scan_base + Int32(16) + warp_id * Int32(4), g2_w)
            cute.arch.sync_threads()

            if ex0 >= Int32(0):
                old0 = _atomic_add_shared_i32(smem_base + ex0 * Int32(4), Int32(1))
                rb0 = (old0 >> Int32(16)) + ((old0 & Int32(0xFFFF)) >> Int32(bm_shift))
                sl0 = old0 & Int32(bm_mask)
                packed_route_indices[rb0 * Int32(self.block_m) + sl0] = r0
            if ex1 >= Int32(0):
                old1 = _atomic_add_shared_i32(smem_base + ex1 * Int32(4), Int32(1))
                rb1 = (old1 >> Int32(16)) + ((old1 & Int32(0xFFFF)) >> Int32(bm_shift))
                sl1 = old1 & Int32(bm_mask)
                packed_route_indices[rb1 * Int32(self.block_m) + sl1] = r1
            if ex2 >= Int32(0):
                old2 = _atomic_add_shared_i32(smem_base + ex2 * Int32(4), Int32(1))
                rb2 = (old2 >> Int32(16)) + ((old2 & Int32(0xFFFF)) >> Int32(bm_shift))
                sl2 = old2 & Int32(bm_mask)
                packed_route_indices[rb2 * Int32(self.block_m) + sl2] = r2
            cute.arch.sync_threads()

            if tid == Int32(0):
                any_g2 = (
                    ld_shared_i32_relaxed(scan_base + Int32(16))
                    | ld_shared_i32_relaxed(scan_base + Int32(20))
                    | ld_shared_i32_relaxed(scan_base + Int32(24))
                    | ld_shared_i32_relaxed(scan_base + Int32(28))
                )
                _st_global_release_gpu_i32(
                    ws_base + Int64(_WS64_ROUTE_READY * 4),
                    (total_blocks + Int32(1)) | (any_g2 << Int32(16)),
                )

    @cute.kernel
    def persistent_kernel(
        self,
        rotation_input: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        t0_w13: cute.Tensor,
        t0_w2: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w13: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w13_global: cute.Tensor,
        t1_w2_global: cute.Tensor,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        output: cute.Tensor,
        blk_sums: cute.Tensor,
        topk_weights: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        down_svh: cute.Tensor,
        workspace: cute.Tensor,
        packed_route_indices: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        global_to_combined: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.smem_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            ws_b0 = get_ptr_as_int64(workspace, Int64(0))
            claim = _atomic_add_relaxed_gpu_i32(
                ws_b0 + Int64(_WS64_ROUTE_CLAIM * 4), Int32(1)
            )
            st_shared_i32(smem_base + Int32(self.ctrl_off + 16), (claim == Int32(0)).to(Int32))
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
            self._inline_route_pack(
                raw_topk_ids, global_to_combined, packed_route_indices,
                block_expert_ids, get_ptr_as_int64(workspace, Int64(0)), smem_base, tid, warp_id, lane,
                active_m * Int32(self.top_k), route_num_experts, tier0_num_experts + tier1_num_experts,
            )
        if tid == Int32(0):
            ws_b1 = get_ptr_as_int64(workspace, Int64(0))
            rdy = _ld_global_acquire_gpu_i32(ws_b1 + Int64(_WS64_ROUTE_READY * 4))
            while rdy == Int32(0):
                _nanosleep(Int32(8))
                rdy = _ld_global_acquire_gpu_i32(ws_b1 + Int64(_WS64_ROUTE_READY * 4))
            st_shared_i32(smem_base + Int32(self.ctrl_off + 20), rdy)
            st_shared_v4_u32(
                smem_base + Int32(self.zero16_off),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
        cute.arch.sync_threads()
        rdy_word = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 20))
        actual_blocks_0 = (rdy_word & Int32(0xFFFF)) - Int32(1)
        has_g2_0 = (rdy_word >> Int32(16)) & Int32(1)
        pdl_signaled = Int32(0)

        sum_ctas_0 = Int32(0)
        if cutlass.const_expr(self.in_kernel_sum):
            sum_ctas_0 = (active_m * Int32(self.hidden_size // 128) + Int32(3)) >> Int32(2)

        if actual_blocks_0 > Int32(0) or sum_ctas_0 > Int32(0):
            fc1_half_128 = self.intermediate_size // 128
            fc1_n_128 = 2 * fc1_half_128
            fc2_n_128 = self.hidden_size // 128
            rot_nblk = self.hidden_size // 128
            row_sum_stride = _MAX_ROUTE_BLOCKS
            act_rs_slot = 2 * self.fc1_split_k
            rot_scratch_slot = 2 * self.fc1_split_k + 1

            if tid == Int32(0):
                fc1_mode_0 = Int32(0)
                if cutlass.const_expr(self.low_m_n32_thresh > 0):
                    if has_g2_0 == Int32(0) and actual_blocks_0 <= Int32(self.low_m_n32_thresh):
                        fc1_mode_0 = Int32(2)
                if cutlass.const_expr(self.low_m_n64_thresh > 0):
                    if fc1_mode_0 == Int32(0) and has_g2_0 == Int32(0) and actual_blocks_0 <= Int32(self.low_m_n64_thresh):
                        fc1_mode_0 = Int32(1)
                use_fc2_n64_0 = Int32(0)
                if cutlass.const_expr(self.fc2_low_m_n64_thresh > 0):
                    use_fc2_n64_0 = (
                        has_g2_0 == Int32(0)
                        and actual_blocks_0 <= Int32(self.fc2_low_m_n64_thresh)
                    ).to(Int32)

                fc1_tpb_0 = (Int32(fc1_n_128) << fc1_mode_0) * Int32(self.fc1_split_k)
                fc2_tpb_0 = cutlass.select_(
                    use_fc2_n64_0 != Int32(0), Int32(2 * fc2_n_128), Int32(fc2_n_128)
                )

                eff_rot_0 = Int32(self.rot_splits)
                if actual_blocks_0 > Int32(48):
                    eff_rot_0 = Int32(1)
                elif actual_blocks_0 > Int32(24) and eff_rot_0 > Int32(2):
                    eff_rot_0 = Int32(2)
                elif actual_blocks_0 > Int32(12) and eff_rot_0 > Int32(5):
                    eff_rot_0 = Int32(5)

                tpb_0 = eff_rot_0 + fc1_tpb_0 + fc2_tpb_0
                tot_moe_0 = actual_blocks_0 * tpb_0
                tot_all_0 = tot_moe_0 + sum_ctas_0

                act_ctas_0 = persistent_ctas
                if cutlass.const_expr(self.wave_c3_throttle and self.ctas_per_sm == 4):
                    if tot_moe_0 > persistent_ctas:
                        c3 = (persistent_ctas * Int32(3)) >> Int32(2)
                        tot_fc1 = actual_blocks_0 * fc1_tpb_0
                        tot_fc2 = actual_blocks_0 * fc2_tpb_0
                        w4 = (
                            (tot_fc1 + persistent_ctas - Int32(1)) // persistent_ctas
                            + (tot_fc2 + persistent_ctas - Int32(1)) // persistent_ctas
                        )
                        w3 = (
                            (tot_fc1 + c3 - Int32(1)) // c3
                            + (tot_fc2 + c3 - Int32(1)) // c3
                        )
                        if w4 >= w3:
                            act_ctas_0 = c3
                if tot_all_0 < act_ctas_0:
                    act_ctas_0 = tot_all_0

                st_shared_i32(smem_base + Int32(self.ctrl_off + 32), actual_blocks_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 36), fc1_mode_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 40), use_fc2_n64_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 44), fc1_tpb_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 48), fc2_tpb_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 52), eff_rot_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 56), tot_moe_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 60), tot_all_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 64), act_ctas_0)
            cute.arch.sync_threads()

            if cta < ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 64)):
                cache = Int32(0)
                running = Int32(1)
                while running != Int32(0):
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        ws_s = get_ptr_as_int64(workspace, Int64(0))
                        ab_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 32))
                        fc1_tpb_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 44))
                        fc2_tpb_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 48))
                        rot_sp_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 52))
                        tot_moe_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 56))
                        tot_all_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 60))
                        act_ctas_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 64))

                        action_d = Int32(_ACT_EXIT)
                        arg0_d = Int32(0)
                        arg1_d = Int32(0)
                        arg2_d = Int32(0)
                        g = _atomic_add_relaxed_gpu_i32(
                            ws_s + Int64(_WS64_CURSOR * 4), Int32(1)
                        )
                        if g < tot_moe_s:
                            b_rot = ab_s * rot_sp_s
                            b_fc1 = ab_s * fc1_tpb_s
                            if g < b_rot:
                                rb_t = g // rot_sp_s
                                chk_t = g - rb_t * rot_sp_s
                                action_d = Int32(_ACT_ROT)
                                arg0_d = rb_t
                                arg1_d = chk_t
                            elif g < b_rot + b_fc1:
                                t = g - b_rot
                                rb_t = t // fc1_tpb_s
                                nt_t = t - rb_t * fc1_tpb_s
                                if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                    cache = rb_t + Int32(1)
                                rot_rdy = ((cache & Int32(_SC_ROT_READY)) != Int32(0)).to(Int32)
                                if rot_rdy == Int32(0):
                                    st_val = _ld_global_acquire_gpu_i32(
                                        ws_s + Int64(_WS64_HEADER * 4) + Int64(rb_t) * Int64(4)
                                    )
                                    if cutlass.const_expr(self.zero_hfma2):
                                        if (st_val & Int32(_ST_ROT_DONE)) != Int32(0):
                                            rot_rdy = Int32(1)
                                            cache = cache | Int32(_SC_ROT_READY)
                                    else:
                                        if (st_val & Int32(_ST_ROT_MASK)) == rot_sp_s * Int32(_ST_ROT_STEP):
                                            rot_rdy = Int32(1)
                                            cache = cache | Int32(_SC_ROT_READY)
                                action_d = Int32(_ACT_FC1)
                                arg0_d = rb_t
                                arg1_d = nt_t
                                arg2_d = rot_rdy
                            else:
                                t = g - b_rot - b_fc1
                                rb_t = t // fc2_tpb_s
                                nt_t = t - rb_t * fc2_tpb_s
                                if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                    cache = rb_t + Int32(1)
                                act_rdy = ((cache & Int32(_SC_ACT_READY)) != Int32(0)).to(Int32)
                                if act_rdy == Int32(0):
                                    st_val = _ld_global_acquire_gpu_i32(
                                        ws_s + Int64(_WS64_HEADER * 4) + Int64(rb_t) * Int64(4)
                                    )
                                    if (st_val & Int32(_ST_ACT_READY)) != Int32(0):
                                        act_rdy = Int32(1)
                                        cache = cache | Int32(_SC_ACT_READY)
                                pdl_now = Int32(0)
                                if cutlass.const_expr(not self.in_kernel_sum):
                                    pdl_now = (g + act_ctas_s >= tot_moe_s).to(Int32)
                                action_d = Int32(_ACT_FC2)
                                arg0_d = rb_t
                                arg1_d = nt_t
                                arg2_d = act_rdy | (pdl_now << Int32(1))
                        elif cutlass.const_expr(self.in_kernel_sum) and g < tot_all_s:
                            action_d = Int32(_ACT_SUM)
                            arg0_d = g - tot_moe_s
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 0), action_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 4), arg0_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 8), arg1_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 12), arg2_d)
                    cute.arch.sync_threads()

                    action = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 0))
                    rb = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 4))
                    arg1 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 8))
                    arg2 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 12))

                    if action == Int32(_ACT_EXIT):
                        running = Int32(0)
                    elif cutlass.const_expr(self.in_kernel_sum) and action == Int32(_ACT_SUM):
                        ab_sum = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 32))
                        use_fc2_n64_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 40))
                        blk_done_t = cutlass.select_(
                            use_fc2_n64_s != Int32(0), ab_sum * Int32(2), ab_sum
                        )
                        self._run_inline_topk_sum_blk(
                            get_ptr_as_int64(fc2, Int64(0)),
                            get_ptr_as_int64(output, Int64(0)),
                            topk_weights, raw_topk_ids, global_to_combined, down_svh,
                            get_ptr_as_int64(workspace, Int64(0)) + Int64(_WS64_FC2_BLK_DONE * 4), blk_done_t, rb,
                            tier0_num_experts + tier1_num_experts, route_num_experts, active_m,
                            warp_id, lane, create_l2_evict_first_policy(),
                        )
                    elif action == Int32(_ACT_ROT):
                        ws_r = get_ptr_as_int64(workspace, Int64(0))
                        bs_r = get_ptr_as_int64(blk_sums, Int64(0))
                        eff_rot_r = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 52))
                        b_l2_rot = create_l2_evict_first_policy()
                        rot_scratch_base = bs_r + Int64(rot_scratch_slot * row_sum_stride * 4)
                        meta = block_expert_ids[rb].to(Int32)
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        use_ef_rot = ((meta >> Int32(30)) & Int32(1)) ^ Int32(1)
                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = packed_route_indices[rb * Int32(self.block_m) + lane].to(Int32)
                        tok_lane = route_lane // Int32(self.top_k)

                        blks_per_chunk_r = (Int32(rot_nblk) + eff_rot_r - Int32(1)) // eff_rot_r
                        blk_start = arg1 * blks_per_chunk_r
                        blk_end = blk_start + blks_per_chunk_r
                        if blk_end > Int32(rot_nblk):
                            blk_end = Int32(rot_nblk)

                        sg0 = _lane_bit_sign_f32(lane, Int32(1))
                        sg1 = _lane_bit_sign_f32(lane, Int32(2))
                        sg2 = _lane_bit_sign_f32(lane, Int32(4))
                        sg3 = _lane_bit_sign_f32(lane, Int32(8))
                        sg4 = _lane_bit_sign_f32(lane, Int32(16))

                        rot_gate_base_r = get_ptr_as_int64(rotation_gate, Int64(0))
                        rot_up_base_r = get_ptr_as_int64(rotation_up, Int64(0))
                        blk = blk_start + warp_id
                        while blk < blk_end:
                            col0 = blk * Int32(128) + lane * Int32(4)
                            s_off = Int64(combined_expert) * Int64(self.hidden_size) + Int64(col0)
                            gw0 = Uint32(0)
                            gw1 = Uint32(0)
                            uw0 = Uint32(0)
                            uw1 = Uint32(0)
                            if use_ef_rot != Int32(0):
                                gw0, gw1 = _ld_global_nc_v2_u32_l2hint(
                                    get_ptr_as_int64(gate_suh, s_off), b_l2_rot
                                )
                                uw0, uw1 = _ld_global_nc_v2_u32_l2hint(
                                    get_ptr_as_int64(up_suh, s_off), b_l2_rot
                                )
                            else:
                                gw0, gw1 = ld_global_nc_v2_u32(get_ptr_as_int64(gate_suh, s_off))
                                uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                            r_idx = Int32(0)
                            while r_idx < valid_rows:
                                route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                                tok_r = cute.arch.shuffle_sync(tok_lane, r_idx)
                                x_off = Int64(tok_r) * Int64(self.hidden_size) + Int64(col0)
                                out_off = Int64(route_r) * Int64(self.hidden_size) + Int64(col0)
                                xw0, xw1 = ld_global_nc_v2_u32(
                                    get_ptr_as_int64(rotation_input, x_off)
                                )
                                xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                                xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                                gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, gw0))
                                gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, gw1))
                                uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                                uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                                gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                    _had128_quad_pair_branchless(
                                        gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3,
                                        sg0, sg1, sg2, sg3, sg4,
                                    )
                                )
                                gp01 = pack_f32x2_to_f16x2(gh0, gh1)
                                gp23 = pack_f32x2_to_f16x2(gh2, gh3)
                                up01 = pack_f32x2_to_f16x2(uh0, uh1)
                                up23 = pack_f32x2_to_f16x2(uh2, uh3)
                                st_global_v2_u32(rot_gate_base_r + out_off * Int64(2), gp01, gp23)
                                st_global_v2_u32(rot_up_base_r + out_off * Int64(2), up01, up23)
                                if cutlass.const_expr(self.zero_hfma2):
                                    gf0, gf1 = f16x2_to_f32x2(gp01)
                                    gf2, gf3 = f16x2_to_f32x2(gp23)
                                    gs_v = (gf0 + gf1) + (gf2 + gf3)
                                    uf0, uf1 = f16x2_to_f32x2(up01)
                                    uf2, uf3 = f16x2_to_f32x2(up23)
                                    us_v = (uf0 + uf1) + (uf2 + uf3)
                                    for d in cutlass.range_constexpr(5):
                                        gs_v = gs_v + cute.arch.shuffle_sync_bfly(gs_v, offset=(1 << d))
                                        us_v = us_v + cute.arch.shuffle_sync_bfly(us_v, offset=(1 << d))
                                    if lane == Int32(0):
                                        r_sum_idx = Int64(route_r) * Int64(2 * rot_nblk) + Int64(blk)
                                        _st_global_f32(rot_scratch_base + r_sum_idx * Int64(4), gs_v)
                                        _st_global_f32(
                                            rot_scratch_base + (r_sum_idx + Int64(rot_nblk)) * Int64(4),
                                            us_v,
                                        )
                                r_idx += Int32(1)
                            blk += Int32(4)

                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            prev_rot = _atomic_add_acq_rel_gpu_i32(
                                ws_r + Int64(_WS64_HEADER * 4) + Int64(rb) * Int64(4),
                                Int32(_ST_ROT_STEP),
                            )
                            if cutlass.const_expr(self.zero_hfma2):
                                is_last_rot = (
                                    ((prev_rot & Int32(_ST_ROT_MASK)) + Int32(_ST_ROT_STEP))
                                    == eff_rot_r * Int32(_ST_ROT_STEP)
                                ).to(Int32)
                                st_shared_i32(smem_base + Int32(self.ctrl_off + 24), is_last_rot)
                        if cutlass.const_expr(self.zero_hfma2):
                            cute.arch.sync_threads()
                            if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 24)) != Int32(0):
                                r_red = warp_id
                                while r_red < valid_rows:
                                    rt_red = cute.arch.shuffle_sync(route_lane, r_red)
                                    bg = rot_scratch_base + Int64(rt_red) * Int64(2 * rot_nblk * 4)
                                    bu = bg + Int64(rot_nblk * 4)
                                    if cutlass.const_expr(self.fc1_split_k == 1):
                                        vg = _ld_global_cg_f32_pred(
                                            bg + Int64(lane) * Int64(4), (lane < Int32(rot_nblk)).to(Int32)
                                        )
                                        vu = _ld_global_cg_f32_pred(
                                            bu + Int64(lane) * Int64(4), (lane < Int32(rot_nblk)).to(Int32)
                                        )
                                        if cutlass.const_expr(rot_nblk > 32):
                                            vg = vg + _ld_global_cg_f32_pred(
                                                bg + Int64(lane + Int32(32)) * Int64(4),
                                                (lane + Int32(32) < Int32(rot_nblk)).to(Int32),
                                            )
                                            vu = vu + _ld_global_cg_f32_pred(
                                                bu + Int64(lane + Int32(32)) * Int64(4),
                                                (lane + Int32(32) < Int32(rot_nblk)).to(Int32),
                                            )
                                        for d in cutlass.range_constexpr(5):
                                            vg = vg + cute.arch.shuffle_sync_bfly(vg, offset=(1 << d))
                                            vu = vu + cute.arch.shuffle_sync_bfly(vu, offset=(1 << d))
                                        if lane == Int32(0):
                                            _st_global_f32(bs_r + Int64(rt_red) * Int64(4), vg)
                                            _st_global_f32(
                                                bs_r + (Int64(row_sum_stride) + Int64(rt_red)) * Int64(4),
                                                vu,
                                            )
                                    else:
                                        half_nblk = rot_nblk // 2
                                        in_h = (lane < Int32(half_nblk)).to(Int32)
                                        vg0 = _ld_global_cg_f32_pred(bg + Int64(lane) * Int64(4), in_h)
                                        vg1 = _ld_global_cg_f32_pred(
                                            bg + Int64(lane + Int32(half_nblk)) * Int64(4), in_h
                                        )
                                        vu0 = _ld_global_cg_f32_pred(bu + Int64(lane) * Int64(4), in_h)
                                        vu1 = _ld_global_cg_f32_pred(
                                            bu + Int64(lane + Int32(half_nblk)) * Int64(4), in_h
                                        )
                                        if cutlass.const_expr(half_nblk > 32):
                                            in_h2 = (lane + Int32(32) < Int32(half_nblk)).to(Int32)
                                            vg0 = vg0 + _ld_global_cg_f32_pred(
                                                bg + Int64(lane + Int32(32)) * Int64(4), in_h2
                                            )
                                            vg1 = vg1 + _ld_global_cg_f32_pred(
                                                bg + Int64(lane + Int32(half_nblk + 32)) * Int64(4), in_h2
                                            )
                                            vu0 = vu0 + _ld_global_cg_f32_pred(
                                                bu + Int64(lane + Int32(32)) * Int64(4), in_h2
                                            )
                                            vu1 = vu1 + _ld_global_cg_f32_pred(
                                                bu + Int64(lane + Int32(half_nblk + 32)) * Int64(4), in_h2
                                            )
                                        for d in cutlass.range_constexpr(5):
                                            vg0 = vg0 + cute.arch.shuffle_sync_bfly(vg0, offset=(1 << d))
                                            vg1 = vg1 + cute.arch.shuffle_sync_bfly(vg1, offset=(1 << d))
                                            vu0 = vu0 + cute.arch.shuffle_sync_bfly(vu0, offset=(1 << d))
                                            vu1 = vu1 + cute.arch.shuffle_sync_bfly(vu1, offset=(1 << d))
                                        if lane == Int32(0):
                                            _st_global_f32(bs_r + Int64(rt_red) * Int64(4), vg0)
                                            _st_global_f32(
                                                bs_r + (Int64(row_sum_stride) + Int64(rt_red)) * Int64(4),
                                                vg1,
                                            )
                                            _st_global_f32(
                                                bs_r + (Int64(2 * row_sum_stride) + Int64(rt_red)) * Int64(4),
                                                vu0,
                                            )
                                            _st_global_f32(
                                                bs_r + (Int64(3 * row_sum_stride) + Int64(rt_red)) * Int64(4),
                                                vu1,
                                            )
                                    r_red += Int32(4)
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_r + Int64(_WS64_HEADER * 4) + Int64(rb) * Int64(4),
                                        Int32(_ST_ROT_DONE),
                                    )
                    else:
                        is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                        signal_pdl = Int32(0)
                        if cutlass.const_expr(not self.in_kernel_sum):
                            if is_fc1_rt == Int32(0):
                                if (arg2 & Int32(2)) != Int32(0) and pdl_signaled == Int32(0):
                                    signal_pdl = Int32(1)

                        meta = block_expert_ids[rb].to(Int32)
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        use_ef = ((meta >> Int32(30)) & Int32(1)) ^ Int32(1)
                        b_l2_cur = create_l2_evict_first_policy()
                        if use_ef == Int32(0):
                            b_l2_cur = create_l2_evict_unchanged_policy()

                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = packed_route_indices[rb * Int32(self.block_m) + lane].to(Int32)

                        fc1_mode_g = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 36))
                        use_fc2_n64_g = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 40))
                        ks_idx = Int32(0)
                        output_n_tile = arg1
                        eff_fc1_half = Int32(fc1_half_128) << fc1_mode_g
                        if cutlass.const_expr(self.fc1_split_k > 1):
                            if is_fc1_rt != Int32(0):
                                eff_fc1_n = eff_fc1_half << Int32(1)
                                if arg1 >= eff_fc1_n:
                                    ks_idx = Int32(1)
                                    output_n_tile = arg1 - eff_fc1_n
                        tile_mode_now = cutlass.select_(is_fc1_rt != Int32(0), fc1_mode_g, use_fc2_n64_g)
                        descriptor_row = Int32(2)
                        proj = Int32(0)
                        local_n_tile = output_n_tile
                        if is_fc1_rt != Int32(0):
                            if output_n_tile >= eff_fc1_half:
                                descriptor_row = Int32(1)
                                proj = Int32(1)
                                local_n_tile = output_n_tile - eff_fc1_half
                            else:
                                descriptor_row = Int32(0)

                        tot_exp_g = tier0_num_experts + tier1_num_experts
                        descriptor = descriptor_map[
                            Int64(descriptor_row) * Int64(tot_exp_g) + Int64(combined_expert)
                        ].to(Int32)

                        if descriptor >= Int32(0):
                            tier = descriptor >> Int32(self.descriptor_bits)
                            local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
                            t0_lim = tier0_fc2_experts
                            t1_lim = tier1_fc2_experts
                            if is_fc1_rt != Int32(0):
                                if proj != Int32(0):
                                    t0_lim = tier0_up_experts
                                    t1_lim = tier1_up_experts
                                else:
                                    t0_lim = tier0_gate_experts
                                    t1_lim = tier1_gate_experts
                            is_t0 = tier == Int32(0) and local_expert < t0_lim
                            is_t1 = tier == Int32(1) and local_expert < t1_lim

                            if is_t0 or is_t1:
                                ws_state_addr = get_ptr_as_int64(workspace, Int64(0)) + Int64(_WS64_HEADER * 4) + Int64(rb) * Int64(4)
                                bs_g = get_ptr_as_int64(blk_sums, Int64(0))
                                a_tensor_base = get_ptr_as_int64(activated, Int64(0))
                                a_stride_bytes = Int32(self.intermediate_size * 2)
                                c_tensor_base = get_ptr_as_int64(fc2, Int64(0))
                                c_stride_elem = Int32(self.hidden_size)
                                k_slabs = Int32(self.intermediate_size // 64)
                                wait_dep = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                                dep_mask = Int32(_ST_ACT_READY)
                                dep_val = Int32(_ST_ACT_READY)
                                pdl_flag = signal_pdl
                                rs_cur_base = bs_g + Int64(act_rs_slot * row_sum_stride * 4)
                                fc1_k_slabs = (self.hidden_size // 64) // self.fc1_split_k
                                k_slab_off = Int32(0)
                                if is_fc1_rt != Int32(0):
                                    k_slab_off = ks_idx * Int32(fc1_k_slabs)
                                    a_tensor_base = get_ptr_as_int64(rotation_gate, Int64(0))
                                    if proj != Int32(0):
                                        a_tensor_base = get_ptr_as_int64(rotation_up, Int64(0))
                                    if cutlass.const_expr(self.fc1_split_k > 1):
                                        a_tensor_base = a_tensor_base + Int64(k_slab_off) * Int64(128)
                                    a_stride_bytes = Int32(self.hidden_size * 2)
                                    c_tensor_base = get_ptr_as_int64(fc1, Int64(0))
                                    if cutlass.const_expr(self.fc1_split_k > 1):
                                        c_tensor_base = c_tensor_base + Int64(ks_idx) * Int64(active_m) * Int64(self.top_k * 2 * self.intermediate_size * 2)
                                    c_stride_elem = Int32(2 * self.intermediate_size)
                                    k_slabs = Int32(fc1_k_slabs)
                                    wait_dep = (arg2 == Int32(0)).to(Int32)
                                    dep_mask = (
                                        Int32(_ST_ROT_DONE)
                                        if cutlass.const_expr(self.zero_hfma2)
                                        else Int32(_ST_ROT_MASK)
                                    )
                                    dep_val = (
                                        Int32(_ST_ROT_DONE)
                                        if cutlass.const_expr(self.zero_hfma2)
                                        else ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 52)) * Int32(_ST_ROT_STEP)
                                    )
                                    pdl_flag = Int32(0)
                                    rs_slot_fc1 = Int64(proj) * Int64(self.fc1_split_k) + Int64(ks_idx)
                                    rs_cur_base = bs_g + rs_slot_fc1 * Int64(row_sum_stride * 4)

                                half_n16 = self.intermediate_size // 16
                                n16 = self.hidden_size // 16
                                n_blk_step = Int32(8) >> tile_mode_now

                                if is_t0:
                                    t_u32 = trellis_tile_u32(MUL1_K2P5_BITS)
                                    b_base_p = get_ptr_as_int64(t0_w2, Int64(0))
                                    g_scale = cutlass.Float32(0.0)
                                    b_k16 = Int64(n16 * t_u32)
                                    b_tile = Int64(0)
                                    if is_fc1_rt != Int32(0):
                                        b_base_p = get_ptr_as_int64(t0_w13, Int64(0))
                                        g_scale = t0_w13_global[local_expert].to(cutlass.Float32)
                                        proj_u32 = Int64((self.hidden_size // 16) * half_n16 * t_u32)
                                        b_k16 = Int64(half_n16 * t_u32)
                                        b_tile = (
                                            Int64(proj) * Int64(tier0_gate_experts) * proj_u32
                                            + Int64(local_expert) * proj_u32
                                            + Int64(local_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                        )
                                        if cutlass.const_expr(self.fc1_split_k > 1):
                                            b_tile = b_tile + Int64(k_slab_off) * Int64(4) * b_k16
                                    else:
                                        g_scale = t0_w2_global[local_expert].to(cutlass.Float32)
                                        exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
                                        b_tile = (
                                            Int64(local_expert) * exp_u32
                                            + Int64(output_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                        )
                                    if cutlass.const_expr(self.low_m_n32_thresh > 0) and tile_mode_now == Int32(2):
                                        self._run_gemm_k64_g1(
                                            32, MUL1_K2P5_BITS, self.stages_low,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale, rs_cur_base, output_n_tile,
                                            a_tensor_base, b_base_p, b_tile, b_k16,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_id, lane, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                        )
                                    elif cutlass.const_expr(self.low_m_n64_thresh > 0 or self.fc2_low_m_n64_thresh > 0) and tile_mode_now == Int32(1):
                                        self._run_gemm_k64_g1(
                                            64, MUL1_K2P5_BITS, self.stages_low,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale, rs_cur_base, output_n_tile,
                                            a_tensor_base, b_base_p, b_tile, b_k16,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_id, lane, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                        )
                                    elif cutlass.const_expr(self.block_m == 16) and valid_rows > Int32(8):
                                        self._run_gemm_k64_g2(
                                            128, MUL1_K2P5_BITS, min(self.stages_t0, 3),
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale, rs_cur_base, output_n_tile,
                                            a_tensor_base, b_base_p, b_tile, b_k16,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_id, lane, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                        )
                                    else:
                                        self._run_gemm_k64_g1(
                                            128, MUL1_K2P5_BITS, self.stages_t0,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale, rs_cur_base, output_n_tile,
                                            a_tensor_base, b_base_p, b_tile, b_k16,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_id, lane, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                        )
                                else:
                                    t_u32 = trellis_tile_u32(3)
                                    b_base_p = get_ptr_as_int64(t1_w2, Int64(0))
                                    g_scale = cutlass.Float32(0.0)
                                    b_k16 = Int64(n16 * t_u32)
                                    b_tile = Int64(0)
                                    if is_fc1_rt != Int32(0):
                                        b_base_p = get_ptr_as_int64(t1_w13, Int64(0))
                                        g_scale = t1_w13_global[local_expert].to(cutlass.Float32)
                                        proj_u32 = Int64((self.hidden_size // 16) * half_n16 * t_u32)
                                        b_k16 = Int64(half_n16 * t_u32)
                                        b_tile = (
                                            Int64(proj) * Int64(tier1_gate_experts) * proj_u32
                                            + Int64(local_expert) * proj_u32
                                            + Int64(local_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                        )
                                        if cutlass.const_expr(self.fc1_split_k > 1):
                                            b_tile = b_tile + Int64(k_slab_off) * Int64(4) * b_k16
                                    else:
                                        g_scale = t1_w2_global[local_expert].to(cutlass.Float32)
                                        exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
                                        b_tile = (
                                            Int64(local_expert) * exp_u32
                                            + Int64(output_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                        )
                                    if cutlass.const_expr(self.low_m_n32_thresh > 0) and tile_mode_now == Int32(2):
                                        self._run_gemm_k64_g1(
                                            32, 3, self.stages_low,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale, rs_cur_base, output_n_tile,
                                            a_tensor_base, b_base_p, b_tile, b_k16,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_id, lane, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                        )
                                    elif cutlass.const_expr(self.low_m_n64_thresh > 0 or self.fc2_low_m_n64_thresh > 0) and tile_mode_now == Int32(1):
                                        self._run_gemm_k64_g1(
                                            64, 3, self.stages_low,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale, rs_cur_base, output_n_tile,
                                            a_tensor_base, b_base_p, b_tile, b_k16,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_id, lane, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                        )
                                    elif cutlass.const_expr(self.block_m == 16) and valid_rows > Int32(8):
                                        self._run_gemm_k64_g2(
                                            128, 3, min(self.stages_t1, 3),
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale, rs_cur_base, output_n_tile,
                                            a_tensor_base, b_base_p, b_tile, b_k16,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_id, lane, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                        )
                                    else:
                                        self._run_gemm_k64_g1(
                                            128, 3, self.stages_t1,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            g_scale, rs_cur_base, output_n_tile,
                                            a_tensor_base, b_base_p, b_tile, b_k16,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_id, lane, b_l2_cur,
                                            wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                        )
                                if pdl_flag != Int32(0):
                                    pdl_signaled = Int32(1)

                        if is_fc1_rt != Int32(0):
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                ws_f1 = get_ptr_as_int64(workspace, Int64(0))
                                fc1_tpb_f1 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 44))
                                old_st = _atomic_add_acq_rel_gpu_i32(
                                    ws_f1 + Int64(_WS64_HEADER * 4) + Int64(rb) * Int64(4), Int32(1)
                                )
                                is_last = (
                                    (old_st & Int32(_ST_FC1_MASK)) + Int32(1) == fc1_tpb_f1
                                ).to(Int32)
                                st_shared_i32(smem_base + Int32(self.ctrl_off + 16), is_last)
                            cute.arch.sync_threads()
                            if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
                                self._run_fused_act_block(
                                    get_ptr_as_int64(fc1, Int64(0)),
                                    Int64(active_m) * Int64(self.top_k * 2 * self.intermediate_size * 2),
                                    get_ptr_as_int64(activated, Int64(0)),
                                    get_ptr_as_int64(blk_sums, Int64(0)) + Int64(act_rs_slot * row_sum_stride * 4),
                                    intermediate_rotations,
                                    combined_expert,
                                    route_lane,
                                    valid_rows,
                                    smem_base,
                                    warp_id,
                                    lane,
                                )
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    _atomic_add_acq_rel_gpu_i32(
                                        get_ptr_as_int64(workspace, Int64(0)) + Int64(_WS64_HEADER * 4) + Int64(rb) * Int64(4),
                                        Int32(_ST_ACT_READY),
                                    )
                        elif cutlass.const_expr(self.in_kernel_sum):
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                use_fc2_n64_f2 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 40))
                                blk_h128 = cutlass.select_(
                                    use_fc2_n64_f2 != Int32(0),
                                    output_n_tile >> Int32(1),
                                    output_n_tile,
                                )
                                _atomic_add_acq_rel_gpu_i32(
                                    get_ptr_as_int64(workspace, Int64(0)) + Int64(_WS64_FC2_BLK_DONE * 4) + Int64(blk_h128) * Int64(4),
                                    Int32(1),
                                )

        if cutlass.const_expr(not self.in_kernel_sum):
            if pdl_signaled == Int32(0):
                cute.arch.griddepcontrol_launch_dependents()

        cute.arch.sync_threads()
        ws_ex = get_ptr_as_int64(workspace, Int64(0))
        if tid == Int32(0):
            old_exit = _atomic_add_acq_rel_gpu_i32(
                ws_ex + Int64(_WS64_EXIT_COUNT * 4), Int32(1)
            )
            st_shared_i32(
                smem_base + Int32(self.ctrl_off + 16),
                (old_exit + Int32(1) == persistent_ctas).to(Int32),
            )
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
            total_reset = Int32(_WS64_HEADER) + actual_blocks_0
            idx = tid
            while idx < total_reset:
                _st_global_relaxed_gpu_i32(ws_ex + Int64(idx) * Int64(4), Int32(0))
                idx += Int32(128)

    @cute.jit
    def __call__(
        self,
        rotation_input_ptr: cute.Pointer,
        rotation_gate_ptr: cute.Pointer,
        rotation_up_ptr: cute.Pointer,
        gate_suh_ptr: cute.Pointer,
        up_suh_ptr: cute.Pointer,
        t0_w13_ptr: cute.Pointer,
        t0_w2_ptr: cute.Pointer,
        t0_w13_global_ptr: cute.Pointer,
        t0_w2_global_ptr: cute.Pointer,
        t1_w13_ptr: cute.Pointer,
        t1_w2_ptr: cute.Pointer,
        t1_w13_global_ptr: cute.Pointer,
        t1_w2_global_ptr: cute.Pointer,
        fc1_ptr: cute.Pointer,
        activated_ptr: cute.Pointer,
        fc2_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        blk_sums_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        intermediate_rotations_ptr: cute.Pointer,
        down_svh_ptr: cute.Pointer,
        workspace_ptr: cute.Pointer,
        packed_route_indices_ptr: cute.Pointer,
        raw_topk_ids_ptr: cute.Pointer,
        block_expert_ids_ptr: cute.Pointer,
        descriptor_map_ptr: cute.Pointer,
        global_to_combined_ptr: cute.Pointer,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        t0_e = Int64(tier0_num_experts)
        t1_e = Int64(tier1_num_experts)
        tot_e = t0_e + t1_e
        h16 = Int64(self.hidden_size // 16)
        i16 = Int64(self.intermediate_size // 16)
        u0 = Int64(trellis_tile_u32(MUL1_K2P5_BITS))
        u1 = Int64(trellis_tile_u32(3))
        cap_r = Int64(active_m) * Int64(self.top_k)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        self.persistent_kernel(
            flat(rotation_input_ptr, Int64(active_m) * Int64(self.hidden_size)),
            flat(rotation_gate_ptr, cap_r * Int64(self.hidden_size)),
            flat(rotation_up_ptr, cap_r * Int64(self.hidden_size)),
            flat(gate_suh_ptr, tot_e * Int64(self.hidden_size)),
            flat(up_suh_ptr, tot_e * Int64(self.hidden_size)),
            flat(t0_w13_ptr, (Int64(tier0_gate_experts) + Int64(tier0_up_experts)) * h16 * i16 * u0),
            flat(t0_w2_ptr, Int64(tier0_fc2_experts) * i16 * h16 * u0),
            flat(t0_w13_global_ptr, t0_e),
            flat(t0_w2_global_ptr, t0_e),
            flat(t1_w13_ptr, (Int64(tier1_gate_experts) + Int64(tier1_up_experts)) * h16 * i16 * u1),
            flat(t1_w2_ptr, Int64(tier1_fc2_experts) * i16 * h16 * u1),
            flat(t1_w13_global_ptr, t1_e),
            flat(t1_w2_global_ptr, t1_e),
            flat(fc1_ptr, cap_r * Int64(self.fc1_split_k * 2 * self.intermediate_size)),
            flat(activated_ptr, cap_r * Int64(self.intermediate_size)),
            flat(fc2_ptr, cap_r * Int64(self.hidden_size)),
            flat(output_ptr, Int64(active_m) * Int64(self.hidden_size)),
            flat(blk_sums_ptr, Int64(_MAX_ROUTE_BLOCKS) * Int64(2 * self.fc1_split_k + 1 + 2 * (self.hidden_size // 128))),
            flat(topk_weights_ptr, cap_r),
            flat(intermediate_rotations_ptr, tot_e * Int64(3 * self.intermediate_size)),
            flat(down_svh_ptr, tot_e * Int64(self.hidden_size)),
            flat(workspace_ptr, Int64(_WORKSPACE64_WORDS)),
            flat(packed_route_indices_ptr, Int64(_MAX_ROUTE_BLOCKS * self.block_m)),
            flat(raw_topk_ids_ptr, cap_r),
            flat(block_expert_ids_ptr, Int64(_MAX_ROUTE_BLOCKS)),
            flat(descriptor_map_ptr, Int64(3) * tot_e),
            flat(global_to_combined_ptr, Int64(route_num_experts) + Int64(1)),
            tier0_num_experts,
            tier1_num_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            route_num_experts,
            active_m,
            persistent_ctas,
        ).launch(
            grid=(persistent_ctas, 1, 1),
            block=[128, 1, 1],
            min_blocks_per_mp=self.ctas_per_sm,
            use_pdl=not self.in_kernel_sum,
            stream=stream,
        )


def compile_v41_mul1_n128_k64(
    *,
    arch: str,
    sms: int,
    max_rows: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    output_dtype: str,
    swiglu_limit: float,
    tier0_num_experts: int,
    tier1_num_experts: int,
    route_num_experts: int,
    config_override: dict[str, Any] | None = None,
) -> V41Mul1DecodeCompileResult:
    is_small_inter = int(intermediate_size) <= 1152
    cfg = dict(
        block_m=16,
        in_kernel_sum=False,
        fc1_split_k=2 if (arch == "sm120" and is_small_inter) else 1,
        stages_t0=3,
        stages_t1=3,
        stages_low=4,
        ctas_per_sm=4,
        rot_splits=10,
        wait_nanosleep=16,
        zero_hfma2=True,
        opt_extract=True,
        wave_c3_throttle=True,
        low_m_n32_thresh=0,
        low_m_n64_thresh=10,
        fc2_low_m_n64_thresh=10 if arch == "sm120" else 0,
    )
    if config_override:
        cfg.update(config_override)
    desc_bits = _descriptor_bits(route_num_experts)

    kernel = V41Mul1N128K64Kernel(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        descriptor_bits=desc_bits,
        output_dtype=output_dtype,
        swiglu_limit=swiglu_limit,
        **cfg,
    )
    persistent_ctas = max(1, int(sms) * int(kernel.ctas_per_sm))

    total_experts = int(tier0_num_experts) + int(tier1_num_experts)
    topk_sum = None
    if not kernel.in_kernel_sum:
        topk_sum = compile_fitq_syav_topk_sum(
            topk=top_k,
            hidden_size=hidden_size,
            num_experts=total_experts,
            route_num_experts=route_num_experts,
            route_ids_dtype=torch.int32,
            use_expert_map=True,
            full_rotation_output_dtype=output_dtype,
            broadcast_svh=False,
            in_kernel_finalize=False,
        )

    out_cutlass_dt = cutlass.BFloat16 if output_dtype == "bf16" else cutlass.Float32
    ckey = (arch, kernel.cache_key())
    compiled_core = _V41_N128_K64_CACHE.get(ckey)
    if compiled_core is None:
        raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=ckey)
        compile_args = (
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(out_cutlass_dt, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
            Int32(tier0_num_experts),
            Int32(tier1_num_experts),
            Int32(tier0_num_experts),
            Int32(tier1_num_experts),
            Int32(tier0_num_experts),
            Int32(tier1_num_experts),
            Int32(tier0_num_experts),
            Int32(tier1_num_experts),
            Int32(route_num_experts),
            Int32(max_rows),
            Int32(persistent_ctas),
            current_cuda_stream(),
        )
        compiled_core = b12x_compile(
            kernel,
            *compile_args,
            compile_spec=KernelCompileSpec.from_key(
                "moe.w4a16.v41_mul1_n128_k64",
                V41Mul1N128K64Kernel.KERNEL_VERSION,
                ckey,
            ),
        )
        _V41_N128_K64_CACHE[ckey] = compiled_core

    return V41Mul1DecodeCompileResult(
        compiled_core=compiled_core,
        topk_sum=topk_sum,
        kernel=kernel,
        max_rows=int(max_rows),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        top_k=int(top_k),
        output_dtype=str(output_dtype),
        sms=int(sms),
        persistent_ctas=persistent_ctas,
        tier0_num_experts=int(tier0_num_experts),
        tier1_num_experts=int(tier1_num_experts),
        route_num_experts=int(route_num_experts),
    )


def make_v41_mul1_n128_k64_buffers(
    plan: V41Mul1DecodeCompileResult,
    device: Any,
) -> V41Mul1DecodeBuffers:
    cap_routes = plan.max_rows * plan.top_k
    out_dt = torch.bfloat16 if plan.output_dtype == "bf16" else torch.float32
    out_cutlass_dt = cutlass.BFloat16 if plan.output_dtype == "bf16" else cutlass.Float32
    ws = _alloc_64k((_WORKSPACE64_WORDS,), torch.int32, device)
    ws.zero_()
    rot_gate = _alloc_64k((cap_routes * plan.hidden_size,), torch.float16, device)
    rot_up = _alloc_64k((cap_routes * plan.hidden_size,), torch.float16, device)
    fc1 = _alloc_64k((cap_routes * plan.kernel.fc1_split_k * 2 * plan.intermediate_size,), torch.float16, device)
    activated = _alloc_64k((cap_routes * plan.intermediate_size,), torch.float16, device)
    fc2 = _alloc_64k((cap_routes * plan.hidden_size,), torch.float16, device)
    output = _alloc_64k((plan.max_rows, plan.hidden_size), out_dt, device)
    blk_sums = _alloc_64k(
        (max(cap_routes, _MAX_ROUTE_BLOCKS) * (2 * plan.kernel.fc1_split_k + 1 + 2 * (plan.hidden_size // 128)),),
        torch.float32,
        device,
    )
    packed_routes = _alloc_64k((_MAX_ROUTE_BLOCKS * plan.kernel.block_m,), torch.int32, device)
    block_experts = _alloc_64k((_MAX_ROUTE_BLOCKS,), torch.int32, device)
    return V41Mul1DecodeBuffers(
        rotation_gate=rot_gate,
        rotation_up=rot_up,
        fc1=fc1,
        activated=activated,
        fc2=fc2,
        output=output,
        blk_sums=blk_sums,
        packed_route_indices=packed_routes,
        block_expert_ids=block_experts,
        workspace=ws,
        rotation_gate_ptr=make_ptr(cutlass.Float16, rot_gate.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        rotation_up_ptr=make_ptr(cutlass.Float16, rot_up.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        fc1_ptr=make_ptr(cutlass.Float16, fc1.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        activated_ptr=make_ptr(cutlass.Float16, activated.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        fc2_ptr=make_ptr(cutlass.Float16, fc2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        output_ptr=make_ptr(out_cutlass_dt, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        blk_sums_ptr=make_ptr(cutlass.Float32, blk_sums.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        packed_route_indices_ptr=make_ptr(cutlass.Int32, packed_routes.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        block_expert_ids_ptr=make_ptr(cutlass.Int32, block_experts.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        workspace_ptr=make_ptr(cutlass.Int32, ws.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
    )
