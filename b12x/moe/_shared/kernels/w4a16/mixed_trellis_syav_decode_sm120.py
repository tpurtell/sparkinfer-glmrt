"""SM120 (RTX PRO 6000 / RTX 5090) FITQ SyAv, Q2/Q3 and T4 non-cooperative decode kernel.

Targets the SM120 cooperative decode/verify path (``size_m <= 80``, ``moe_block_size == 8``,
``trellis_codebook == "fitq"``, SyAv or Q at K2/K3, Q3K3 + T4, or flat T4) for BOTH
2-chain (``tile_k == 64``, e.g. ``m=1, 8, 80``) AND 4-chain (``tile_k == 128``, e.g. ``m=16, 32``)
geometries.

Structural highlights (100% bitwise identical to ``W4A16MixedTrellisKernel`` & the ``#619`` oracle):
1. Single-kernel persistent work-stealing decode with deterministic cursors (NO ``ws_ready_base``
   queue!), so FC2 CTAs claim ``(rb, nt)`` immediately once FC1 is claimed and prefetch cold
   ``W2`` B-slabs from HBM while waiting on per-block activation readiness — overlapping ``W2``
   DRAM fetches with ``rot + FC1 + act`` at ``m=1`` and ``m=8``.
2. Exploits SyAv's tiny 2-bit / 3-bit B-slab footprint (2048 B / 3072 B per K128xN64 slab) to fit
   4 pipeline stages at 4 resident CTAs/SM (752 CTAs on 188-SM RTX PRO 6000) across ALL decode
   capacities (``m=1, 8, 32``), and pins ``activated`` A-slabs in SMEM across multi-tile FC2
   chunks whenever ``intermediate_size <= 512`` (``k_slabs <= 4 == stages``).
   N64 T4 needs 4096 B per slab and uses three stages. Q3 retains its four-stage ring.
3. Zero-division hoisted 2-bit (exact 1 ``cp.async.cg``/thread, zero loop, zero predication) and
   3-bit (hoisted ``Int64`` offsets, 1 unconditional + 1 predicated ``cp.async.cg``) B-slab loaders.
4. Zero-shuffle double-buffered SyAv consumer with predicated ``t2`` LDS for K3 and compact 2-reg
   exact per-warp zero-point MMA folded before cross-warp chain reduction (both 2-chain and 4-chain).
5. Strictly static compile-time dispatch (never branches on live ``active_m``) and full ``Int64``
   pool-scaled offset arithmetic.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_f16_from_f32,
    st_shared_i32,
    st_shared_v4_f32,
    st_shared_v4_u32,
)
from b12x.gemm.trellis_linear._fitq import (
    FITQ_SYAV_ZERO_POINT,
    FITQ_T2,
    FITQ_T3,
    FITQ_T4,
    fitq_cf_to_half2x4,
    fitq_q_lane_consts,
    fitq_q_lane_words,
    fitq_q_to_half2x4,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
    fitq_syav_windows_to_half2x4,
    fitq_syav_windows_to_half2x4_interleaved,
)
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.trellis_codebooks import FITQ

from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_k4 import (
    _ACT_EXIT,
    _ACT_FC1,
    _ACT_FC2,
    _ACT_ROT,
    _A_SLAB_BYTES_FULL,
    _A_SLAB_BYTES_M1,
    _CACHE_ACT_READY_BIT,
    _CACHE_ROT_READY_BIT,
    _CACHE_TAG_MASK,
    _CACHE_VALID_BIT,
    _CACHE_VALID_SHIFT,
    _WS_EXIT_COUNT,
    _WS_FC1_CURSOR,
    _WS_FC2_CURSOR,
    _WS_HEADER,
    _WS_ROT_CURSOR,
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

# Wider per-block state bitfield (supports rot_splits up to 127 without overflowing sign bit).
_ROT_DONE_STEP = 0x01000000
_ROT_MASK = 0x7F000000
_ACT_READY_BIT = 0x00800000
_FC1_CNT_MASK = 0x007FFFFF


# Optional ablation overrides for matched SM120 decode benchmarking.
_SM120_SYAV_DECODE_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_sm120_syav_decode_override", default=None
)


@contextmanager
def sm120_syav_decode_override(cfg: dict[str, Any] | None) -> Iterator[None]:
    tok = _SM120_SYAV_DECODE_OVERRIDE.set(dict(cfg) if cfg is not None else None)
    try:
        yield
    finally:
        _SM120_SYAV_DECODE_OVERRIDE.reset(tok)


@cute.jit
def _cp_async_wait_rem(rem: Int32, max_rem: cutlass.Constexpr[int]):
    """Wait until at most ``min(rem, max_rem)`` cp.async groups remain in flight."""
    if cutlass.const_expr(max_rem >= 7) and rem >= Int32(7):
        cute.arch.cp_async_wait_group(7)
    elif cutlass.const_expr(max_rem >= 6) and rem >= Int32(6):
        cute.arch.cp_async_wait_group(6)
    elif cutlass.const_expr(max_rem >= 5) and rem >= Int32(5):
        cute.arch.cp_async_wait_group(5)
    elif cutlass.const_expr(max_rem >= 4) and rem >= Int32(4):
        cute.arch.cp_async_wait_group(4)
    elif cutlass.const_expr(max_rem >= 3) and rem >= Int32(3):
        cute.arch.cp_async_wait_group(3)
    elif cutlass.const_expr(max_rem >= 2) and rem >= Int32(2):
        cute.arch.cp_async_wait_group(2)
    elif cutlass.const_expr(max_rem >= 1) and rem >= Int32(1):
        cute.arch.cp_async_wait_group(1)
    else:
        cute.arch.cp_async_wait_group(0)


def _syav_persistent_smem_layout(
    tile_n: int,
    ring0: tuple[int, int],
    ring1: tuple[int, int],
    a_slab_bytes: int,
) -> tuple[int, int, int, int, int]:
    """Each B ring is (depth, stride in bytes). Only one tier runs per chunk."""
    a_off = max(depth * stride for depth, stride in (ring0, ring1))
    fold_off = a_off + max(ring0[0], ring1[0]) * a_slab_bytes
    fold_bytes = 1024 if tile_n == 32 else 2048
    out_bytes = 8 * (tile_n + 8) * 2
    zero16_off = ((max(fold_off + fold_bytes, out_bytes) + 15) // 16) * 16
    ctrl_off = zero16_off + 16
    # 11 int32 control words: action, arg0..2, cache, is_last, rot/fc1/fc2 bases, first_iter, active_ctas (44 B).
    total_bytes = ((ctrl_off + 44 + 15) // 16) * 16
    return a_off, fold_off, zero16_off, ctrl_off, total_bytes // 4


def _syav_nonpersistent_smem_layout(
    tile_n: int,
    max_bits: int,
    stages: int,
    chains: int,
) -> tuple[int, int, int, int]:
    """Return ``(b_stage_bytes, a_off, fold_off, total_words)`` for fallback GEMM."""
    cta_n_blocks = tile_n // 16
    b_stage_bytes = 8 * cta_n_blocks * 32 * max_bits
    a_off = stages * b_stage_bytes
    fold_off = a_off + stages * _A_SLAB_BYTES_FULL
    # 2-chain: 2 N-warps x (cta_n_blocks//2) frags x 32 lanes x 16B = cta_n_blocks * 512 B.
    # 4-chain: 2-half pass uses 2048 B per 2-frag pair -> 2048 B suffices for tile_n=64/128.
    fold_bytes = 2048 if chains == 4 else (cta_n_blocks * 512)
    out_bytes = 8 * (tile_n + 8) * 2
    total_bytes = max(fold_off + fold_bytes, out_bytes)
    total_bytes = ((total_bytes + 15) // 16) * 16
    return b_stage_bytes, a_off, fold_off, total_bytes // 4


@cute.jit
def _syav_load_tile_words(
    tb: Int32,
    w0_b: Int32,
    w1_b: Int32,
    w2_b: Int32,
    cross,
):
    t0 = ld_shared_u32(tb + w0_b)
    t1 = ld_shared_u32(tb + w1_b)
    t2 = t1
    if cutlass.const_expr(cross is not None):
        if cross:
            t2 = ld_shared_u32(tb + w2_b)
    return t0, t1, t2


@cute.jit
def _consume_slab_syav(
    bits: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    chains: cutlass.Constexpr[int],
    b_stage_base: Int32,
    a_rd_stage0: Int32,
    a_rd_stage1: Int32,
    a_sub_stride: Int32,
    warp_row: Int32,
    w_n: Int32,
    w0_b: Int32,
    w1_b: Int32,
    w2_b: Int32,
    o0: Int32,
    o1: Int32,
    cross,
    k0: Uint32,
    k1: Uint32,
    acc,
    zacc,
):
    """Consume one K128 SMEM slab of FITQ SyAv, Q or T4 tiles with zero shuffles and
    exact per-warp zero-point accumulation.

    Supports both ``chains == 2`` (``tile_k == 64``: 4 K16 steps per K128 slab per warp,
    ``sub in {0, 1}, kk in {0, 1}``) and ``chains == 4`` (``tile_k == 128``: 2 K16 steps
    per K128 slab per warp, ``kk in {0, 1}``).
    """
    cta_n_blocks = tile_n // 16
    tile_bytes = 32 * bits
    k16_bytes = cta_n_blocks * tile_bytes
    kind = FITQ_T2 if bits == 2 else FITQ_T3
    zp = Uint32(FITQ_SYAV_ZERO_POINT * 0x10001)

    b_warp_base = (
        b_stage_base
        + warp_row * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )

    if cutlass.const_expr(chains == 4):
        # 4-chain (tile_k == 128): each warp processes its 2 K16 chunks (kk = 0, 1).
        # Double-buffer across jj = 0..n_frags-1 within each K16 step to hide LDS latency.
        for kk in cutlass.range_constexpr(2):
            a_addr = a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1
            a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
            b_sub_base = b_warp_base + Int32(kk * k16_bytes)
            w0_cur, w1_cur, w2_cur = _syav_load_tile_words(
                b_sub_base, w0_b, w1_b, w2_b, cross
            )
            # Issue the 1 ZP MMA right after A lands while B0 LDS is in flight.
            z0, z1, _z2, _z3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                zacc[0][0], zacc[1][0], zacc[0][0], zacc[1][0],
                zp, zp, zp, zp, a0, a1,
            )
            zacc[0][0] = z0
            zacc[1][0] = z1
            for jj in cutlass.range_constexpr(n_frags):
                if cutlass.const_expr(jj + 1 < n_frags):
                    w0_nxt, w1_nxt, w2_nxt = _syav_load_tile_words(
                        b_sub_base + Int32((jj + 1) * tile_bytes),
                        w0_b, w1_b, w2_b, cross,
                    )
                x0, x1 = fitq_syav_windows(
                    w0_cur, w1_cur, w2_cur, o0, o1, cross, kind
                )
                p0, p1, p2, p3 = fitq_syav_windows_to_half2x4_interleaved(x0, x1, k0, k1)
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                    acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    p0, p2, p1, p3, a0, a1,
                )
                acc[jj * 4 + 0][0] = d0
                acc[jj * 4 + 1][0] = d1
                acc[jj * 4 + 2][0] = d2
                acc[jj * 4 + 3][0] = d3
                if cutlass.const_expr(jj + 1 < n_frags):
                    w0_cur, w1_cur, w2_cur = w0_nxt, w1_nxt, w2_nxt
    else:
        # 2-chain (tile_k == 64): 4 K16 steps per K128 slab, double-buffered across jj
        # with ZP MMA hiding jj=0 LDS latency -> zero stack spills at 4 CTAs/SM.
        for sub in cutlass.range_constexpr(2):
            sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
            for kk in cutlass.range_constexpr(2):
                a_addr = (
                    a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1
                ) + sub_off
                a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
                b_sub_base = b_warp_base + Int32((sub * 4 + kk) * k16_bytes)
                w0_cur, w1_cur, w2_cur = _syav_load_tile_words(
                    b_sub_base, w0_b, w1_b, w2_b, cross
                )
                z0, z1, _z2, _z3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    zacc[0][0], zacc[1][0], zacc[0][0], zacc[1][0],
                    zp, zp, zp, zp, a0, a1,
                )
                zacc[0][0] = z0
                zacc[1][0] = z1
                for jj in cutlass.range_constexpr(n_frags):
                    if cutlass.const_expr(jj + 1 < n_frags):
                        w0_nxt, w1_nxt, w2_nxt = _syav_load_tile_words(
                            b_sub_base + Int32((jj + 1) * tile_bytes),
                            w0_b, w1_b, w2_b, cross,
                        )
                    x0, x1 = fitq_syav_windows(
                        w0_cur, w1_cur, w2_cur, o0, o1, cross, kind
                    )
                    p0, p1, p2, p3 = fitq_syav_windows_to_half2x4_interleaved(x0, x1, k0, k1)
                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                        p0, p2, p1, p3, a0, a1,
                    )
                    acc[jj * 4 + 0][0] = d0
                    acc[jj * 4 + 1][0] = d1
                    acc[jj * 4 + 2][0] = d2
                    acc[jj * 4 + 3][0] = d3
                    if cutlass.const_expr(jj + 1 < n_frags):
                        w0_cur, w1_cur, w2_cur = w0_nxt, w1_nxt, w2_nxt


@cute.jit
def _centered_tile_words(kind: cutlass.Constexpr[str], tb: Int32, wp_b: Int32, wc_b: Int32, wf_b):
    """Load T4 with one LDS.64 or one Q tile's ``(previous coarse, coarse, fine)`` words of this lane: 2 LDS at K = 2, 3 at K = 3
    (``wf_b`` is None at K = 2 and the fine word is unused)."""
    if cutlass.const_expr(kind == FITQ_T4):
        # T4 stores adjacent coarse/fine words per lane pair. Previous coarse comes by shuffle.
        coarse, fine = ld_shared_v2_u32(tb + wp_b)
        return coarse, coarse, fine
    prev = ld_shared_u32(tb + wp_b)
    coarse = ld_shared_u32(tb + wc_b)
    fine = coarse
    if cutlass.const_expr(wf_b is not None):
        fine = ld_shared_u32(tb + wf_b)
    return prev, coarse, fine


@cute.jit
def _consume_slab_centered(
    kind: cutlass.Constexpr[str],
    bits: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    chains: cutlass.Constexpr[int],
    b_stage_base: Int32,
    a_rd_stage0: Int32,
    a_rd_stage1: Int32,
    a_sub_stride: Int32,
    warp_row: Int32,
    w_n: Int32,
    wp_b: Int32,
    wc_b: Int32,
    wf_b,
    qc,
    acc,
):
    """Consume one K128 SMEM slab of FITQ Q or T4 tiles (``kind``; ``bits`` is the stored K): the slab
    walk of :func:`_consume_slab_syav` with the split-trellis Q decode and no zero-point MMA (the
    fragments ``2q - 2*centre`` carry their centre). LDS of fragment ``jj + 1`` are issued before the
    decode and MMA of fragment ``jj``."""
    cta_n_blocks = tile_n // 16
    tile_bytes = 32 * bits
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = (
        b_stage_base
        + warp_row * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )
    for sub in cutlass.range_constexpr(1 if chains == 4 else 2):
        sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
        for kk in cutlass.range_constexpr(2):
            a_addr = (a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1) + sub_off
            b_sub_base = b_warp_base + Int32(
                (kk if chains == 4 else sub * 4 + kk) * k16_bytes
            )
            p_cur, c_cur, f_cur = _centered_tile_words(kind, b_sub_base, wp_b, wc_b, wf_b)
            a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
            for jj in cutlass.range_constexpr(n_frags):
                if cutlass.const_expr(jj + 1 < n_frags):
                    p_nxt, c_nxt, f_nxt = _centered_tile_words(
                        kind, b_sub_base + Int32((jj + 1) * tile_bytes), wp_b, wc_b, wf_b
                    )
                if cutlass.const_expr(kind == FITQ_T4):
                    p0, p1, p2, p3 = fitq_cf_to_half2x4(c_cur, f_cur, cute.arch.lane_idx(), kind)
                else:
                    p0, p1, p2, p3 = fitq_q_to_half2x4(p_cur, c_cur, f_cur, qc, kind)
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                    acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    p0, p2, p1, p3, a0, a1,
                )
                acc[jj * 4 + 0][0] = d0
                acc[jj * 4 + 1][0] = d1
                acc[jj * 4 + 2][0] = d2
                acc[jj * 4 + 3][0] = d3
                if cutlass.const_expr(jj + 1 < n_frags):
                    p_cur, c_cur, f_cur = p_nxt, c_nxt, f_nxt


class W4A16MixedTrellisSM120SyAvDecode(W4A16MixedTrellisKernel):
    """SM120 non-cooperative persistent decode kernel for FITQ SyAv, Q or T4 routed experts."""

    SM120_SYAV_DECODE_VERSION = 7

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
    ):
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            paired_boundary=None,
            compact_weights=False,
            token_major_rotation=False,
        )
        if (
            self.tier0.trellis_codebook != FITQ
            or self.tier0.trellis_bits not in (2, 3, 4)
            or self.tier1.trellis_bits not in (2, 3, 4)
            or self.driver.moe_block_size != 8
            or self.driver.fc2.moe_block_size != 8
            or self.driver.fc2.schedule_route_block_factor != 1
            or self.driver.direct_topk_routes
            or self.driver.fused_input_rotation
            or self.driver.broadcast_suh
            or self.driver.coupled_hadamard
            or self.driver.rotation_input_dtype != "bf16"
            or self.driver.fc1.tile_k not in (64, 128)
            or self.driver.fc2.tile_k != self.driver.fc1.tile_k
            or self.hidden_size % 128 != 0
            or self.intermediate_size % 128 != 0
        ):
            raise ValueError(
                "W4A16MixedTrellisSM120SyAvDecode requires SM120 FITQ SyAv, Q or T4 m8 K64/K128 geometry"
            )
        ovr = _SM120_SYAV_DECODE_OVERRIDE.get() or {}
        # Both Q and T4 return centered fragments. Only Q has a runtime unit header.
        tiers = (self.tier0.fc1, self.tier1.fc1)
        self.centered = all(t.fitq_q or t.fitq_code == FITQ_T4 for t in tiers)
        if not self.centered and not all(t.fitq_syav for t in tiers):
            raise ValueError("fitq centered tiers cannot be mixed with SyAv tiers")
        self.kind_by_bits = {
            int(self.tier0.trellis_bits): self.tier0.fc1.fitq_code,
            int(self.tier1.trellis_bits): self.tier1.fc1.fitq_code,
        }
        self.t0_fitq_unit = None if tiers[0].fitq_q else float(tiers[0].fitq_output_unit)
        self.t1_fitq_unit = None if tiers[1].fitq_q else float(tiers[1].fitq_output_unit)
        self.max_bits = max(int(self.tier0.trellis_bits), int(self.tier1.trellis_bits))
        self.chains = int(self.driver.fc1.tile_k) // 32  # 2 (K64) or 4 (K128)
        self.is_m1_bucket = int(self.size_m) == 1
        default_n = 64
        if self.max_bits == 4:
            from .mixed_trellis_k4_decode_sm120 import _default_sm120_k4_persistent_fc1_tile_n

            # Both projections share a GEMM body. Spread small one-token jobs across
            # more CTAs while keeping four warps for the rotation and activation.
            default_n = _default_sm120_k4_persistent_fc1_tile_n(
                size_m=self.size_m, intermediate_size=self.intermediate_size,
                top_k=self.top_k, chains=self.chains,
            )
        req_tile_n = int(ovr.get("tile_n", default_n))
        if req_tile_n == 32 and self.chains != 2:
            req_tile_n = 64
        self.persistent_tile_n = req_tile_n
        self.narrow_t4 = self.max_bits == 4 and req_tile_n == 32
        self.persistent_threads = 64 if req_tile_n == 32 and not self.narrow_t4 else 128
        self.persistent_warps = self.persistent_threads // 32
        self.fc1_fallback_warps = 4
        self.persistent_a_slab_bytes = (
            _A_SLAB_BYTES_M1 if self.is_m1_bucket and self.max_bits < 4 else _A_SLAB_BYTES_FULL
        )
        # The B rings are mutually exclusive. Four Q3 slabs and three T4 slabs
        # both use 12 KiB at N64. A uses the deeper ring, including for I512 pinning.
        def ring(bits):
            depth = int(ovr.get("stages", 3 if bits == 4 and req_tile_n == 64 else 4))
            stride_bits = bits if self.max_bits == 4 else self.max_bits
            return depth, 8 * (req_tile_n // 16) * 32 * stride_bits

        self.ring0 = ring(int(self.tier0.trellis_bits))
        self.ring1 = ring(int(self.tier1.trellis_bits))
        self.persistent_ctas_per_sm = int(ovr.get("ctas_per_sm", 4))
        self.persistent_layout = _syav_persistent_smem_layout(
            req_tile_n, self.ring0, self.ring1, self.persistent_a_slab_bytes
        )
        smem_w = self.persistent_layout[-1]
        smem_b = smem_w * 4 + 1024
        max_fit_ctas = max(1, 102400 // smem_b)
        if self.persistent_ctas_per_sm > max_fit_ctas:
            self.persistent_ctas_per_sm = max_fit_ctas
        rot_nblk = self.hidden_size // 128
        default_rot_splits = max(
            1, min((rot_nblk + self.persistent_warps - 1) // self.persistent_warps, 4)
        )
        self.rot_splits = int(ovr.get("rot_splits", default_rot_splits))
        if not (1 <= self.rot_splits <= 127):
            raise ValueError(f"rot_splits must be in 1..127, got {self.rot_splits}")
        self.wait_nanosleep = int(ovr.get("wait_nanosleep", 0))
        # Fallback non-persistent tile_n (only used when max_m_blocks + 4 > 4 * runtime_sms).
        self.fallback_tile_n = 128
        self.fallback_stages = 4

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "sm120_syav_decode",
                self.SM120_SYAV_DECODE_VERSION,
                self.chains,
                self.is_m1_bucket,
                self.persistent_tile_n,
                self.ring0,
                self.ring1,
                self.persistent_a_slab_bytes,
                self.persistent_ctas_per_sm,
                self.rot_splits,
                self.wait_nanosleep,
            ),
        )

    @cute.jit
    def __call__(
        self,
        rotation_input_ptr: cute.Pointer,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        t0_w13_ptr: cute.Pointer,
        t0_w2_ptr: cute.Pointer,
        t0_w13_scales_ptr: cute.Pointer,
        t0_w2_scales_ptr: cute.Pointer,
        t0_w13_global_ptr: cute.Pointer,
        t0_w2_global_ptr: cute.Pointer,
        t1_w13_ptr: cute.Pointer,
        t1_w2_ptr: cute.Pointer,
        t1_w13_scales_ptr: cute.Pointer,
        t1_w2_scales_ptr: cute.Pointer,
        t1_w13_global_ptr: cute.Pointer,
        t1_w2_global_ptr: cute.Pointer,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        packed_route_indices: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map_ptr: cute.Pointer,
        global_to_combined_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        fc1_scratch: cute.Tensor,
        fc2_scratch: cute.Tensor,
        workspace: cute.Tensor,
        intermediate_rotations_ptr: cute.Pointer,
        gate_suh_ptr: cute.Pointer,
        up_suh_ptr: cute.Pointer,
        trellis_lut_ptr: cute.Pointer,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
    ):
        tier0_experts = cutlass.Int64(tier0_num_experts)
        tier1_experts = cutlass.Int64(tier1_num_experts)
        tier0_fc2 = cutlass.Int64(tier0_fc2_experts)
        tier1_fc2 = cutlass.Int64(tier1_fc2_experts)
        tier0_gate = cutlass.Int64(tier0_gate_experts)
        tier1_gate = cutlass.Int64(tier1_gate_experts)
        total_experts = tier0_experts + tier1_experts

        h16 = cutlass.Int64(self.hidden_size // 16)
        fc1_n16 = cutlass.Int64(self.driver.fc1_cols // 16)
        i16 = cutlass.Int64(self.intermediate_size // 16)
        b0 = cutlass.Int64(8 * self.tier0.trellis_bits)
        b1 = cutlass.Int64(8 * self.tier1.trellis_bits)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        t0_w13 = flat(t0_w13_ptr, tier0_gate * h16 * fc1_n16 * b0)
        t1_w13 = flat(t1_w13_ptr, tier1_gate * h16 * fc1_n16 * b1)
        t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * b0)
        t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * b1)

        t0_w13_global = flat(t0_w13_global_ptr, tier0_gate * cutlass.Int64(self.driver.fc1_cols))
        t1_w13_global = flat(t1_w13_global_ptr, tier1_gate * cutlass.Int64(self.driver.fc1_cols))
        t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2 * cutlass.Int64(self.hidden_size))
        t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2 * cutlass.Int64(self.hidden_size))

        descriptor_map = flat(descriptor_map_ptr, cutlass.Int64(3) * total_experts)
        global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(cutlass.Int64))
        intermediate_rotations = flat(
            intermediate_rotations_ptr,
            total_experts * cutlass.Int64(3 * self.intermediate_size),
        )
        gate_suh = flat(gate_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        rotation_input = flat(
            rotation_input_ptr,
            active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size),
        )

        live_routes = active_m * Int32(self.top_k)
        active_experts_bound = live_routes
        if active_experts_bound > route_num_experts:
            active_experts_bound = route_num_experts
        max_live_blocks = (live_routes + Int32(7) * active_experts_bound) // Int32(8)
        if max_live_blocks > Int32(self.driver.max_m_blocks):
            max_live_blocks = Int32(self.driver.max_m_blocks)
        if max_live_blocks < Int32(1):
            max_live_blocks = Int32(1)

        runtime_sms = grid_x // Int32(self.blocks_per_sm)
        if runtime_sms < Int32(1):
            runtime_sms = Int32(1)
        ws_cap = runtime_sms * Int32(4)

        # Strictly static dispatch on compiled capacity (never branches on live active_m).
        if Int32(_WS_HEADER) + Int32(self.driver.max_m_blocks) <= ws_cap:
            persistent_ctas = runtime_sms * Int32(self.persistent_ctas_per_sm)
            self.persistent_decode_kernel(
                rotation_input,
                rotation_gate,
                rotation_up,
                gate_suh,
                up_suh,
                t0_w13,
                t0_w2,
                t0_w13_global,
                t0_w2_global,
                t1_w13,
                t1_w2,
                t1_w13_global,
                t1_w2_global,
                fc1,
                activated,
                fc2,
                intermediate_rotations,
                workspace,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                active_m,
                max_live_blocks,
                persistent_ctas,
            ).launch(
                grid=(persistent_ctas, 1, 1),
                block=[self.persistent_threads, 1, 1],
                min_blocks_per_mp=self.persistent_ctas_per_sm,
                stream=stream,
            )
        else:
            # Multi-kernel PDL fallback (only if workspace_sms is tiny vs max_m_blocks).
            do_fused_act = (Int32(self.driver.max_m_blocks) <= ws_cap).to(Int32)
            rot_units = live_routes * Int32(self.hidden_size // 128)
            rot_ctas = (rot_units + Int32(7)) // Int32(8)
            if rot_ctas < Int32(1):
                rot_ctas = Int32(1)
            fc1_n_tiles = (2 * self.intermediate_size) // self.fallback_tile_n
            fc2_n_tiles = self.hidden_size // self.fallback_tile_n
            act_units = live_routes * Int32(self.intermediate_size // 128)
            act_ctas = (act_units + Int32(3)) // Int32(4)
            if act_ctas < Int32(1):
                act_ctas = Int32(1)

            self.rot_kernel(
                rotation_input,
                rotation_gate,
                rotation_up,
                gate_suh,
                up_suh,
                raw_topk_ids,
                global_to_combined,
                route_num_experts,
                tier0_num_experts + tier1_num_experts,
                active_m,
            ).launch(grid=(rot_ctas, 1, 1), block=[256, 1, 1], stream=stream)

            self.fc1_fallback_kernel(
                rotation_gate,
                rotation_up,
                t0_w13,
                t0_w13_global,
                t1_w13,
                t1_w13_global,
                fc1,
                activated,
                intermediate_rotations,
                workspace,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                active_m,
                do_fused_act,
            ).launch(
                grid=(fc1_n_tiles, max_live_blocks, 1),
                block=[32 * self.fc1_fallback_warps, 1, 1],
                use_pdl=True,
                stream=stream,
            )

            if do_fused_act == Int32(0):
                self.act_kernel(
                    fc1,
                    activated,
                    intermediate_rotations,
                    raw_topk_ids,
                    global_to_combined,
                    descriptor_map,
                    route_num_experts,
                    tier0_num_experts + tier1_num_experts,
                    active_m,
                ).launch(
                    grid=(act_ctas, 1, 1),
                    block=[128, 1, 1],
                    use_pdl=True,
                    stream=stream,
                )

            self.fc2_fallback_kernel(
                activated,
                t0_w2,
                t0_w2_global,
                t1_w2,
                t1_w2_global,
                fc2,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                tier0_fc2_experts,
                tier1_fc2_experts,
                active_m,
            ).launch(
                grid=(fc2_n_tiles, max_live_blocks, 1),
                block=[128, 1, 1],
                use_pdl=True,
                stream=stream,
            )

    # ------------------------------------------------------------------
    # Zero-division hoisted 2-bit / 3-bit B-slab & A-slab loaders
    # ------------------------------------------------------------------

    @cute.jit
    def _fetch_b_slab_syav_n32(
        self,
        bits: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_addr: Int64,
        b3_off0: Int64,
        b3_off1: Int64,
        b3_valid1: Int32,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        """One vector per thread for four-warp N32, two passes for two-warp Q3."""
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        if cutlass.const_expr(self.narrow_t4 or bits == 2):
            if cutlass.const_expr(bits != 3) or tid < Int32(96):
                if use_evict_first != Int32(0):
                    _cp_async4_l2hint(b_dst_tid, b_slab_addr, b_l2_policy)
                else:
                    cp_async4_shared_global(b_dst_tid, b_slab_addr)
        else:
            if use_evict_first != Int32(0):
                _cp_async4_l2hint(b_dst_tid, b_slab_addr + b3_off0, b_l2_policy)
                _cp_async4_pred_l2hint(
                    b_dst_tid + Int32(1024), b_slab_addr + b3_off1, b3_valid1, b_l2_policy
                )
            else:
                cp_async4_shared_global(b_dst_tid, b_slab_addr + b3_off0)
                cp_async4_shared_global_pred(
                    b_dst_tid + Int32(1024), b_slab_addr + b3_off1, b3_valid1
                )

    @cute.jit
    def _fetch_b_slab_syav_n64(
        self,
        bits: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_addr: Int64,
        b3_off0: Int64,
        b3_off1: Int64,
        b3_valid1: Int32,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        """Load one K128 x N64 SyAv weight slab with 128 threads, zero divisions.

        - ``bits == 2``: 128 chunks -> exact 1 unconditional 16B ``cp.async.cg``/thread.
        - ``bits == 3``: 192 chunks -> 1 unconditional + 1 predicated (``tid < 64``) 16B copy.
        """
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        if cutlass.const_expr(bits == 2):
            if use_evict_first != Int32(0):
                _cp_async4_l2hint(b_dst_tid, b_slab_addr, b_l2_policy)
            else:
                cp_async4_shared_global(b_dst_tid, b_slab_addr)
        elif cutlass.const_expr(bits == 4):
            if use_evict_first != Int32(0):
                _cp_async4_l2hint(b_dst_tid, b_slab_addr, b_l2_policy)
                _cp_async4_l2hint(b_dst_tid + Int32(2048), b_slab_addr + b3_off1, b_l2_policy)
            else:
                cp_async4_shared_global(b_dst_tid, b_slab_addr)
                cp_async4_shared_global(b_dst_tid + Int32(2048), b_slab_addr + b3_off1)
        else:
            if use_evict_first != Int32(0):
                _cp_async4_l2hint(b_dst_tid, b_slab_addr + b3_off0, b_l2_policy)
                _cp_async4_pred_l2hint(
                    b_dst_tid + Int32(2048), b_slab_addr + b3_off1, b3_valid1, b_l2_policy
                )
            else:
                cp_async4_shared_global(b_dst_tid, b_slab_addr + b3_off0)
                cp_async4_shared_global_pred(
                    b_dst_tid + Int32(2048), b_slab_addr + b3_off1, b3_valid1
                )

    @cute.jit
    def _fetch_b_slab_syav_n128(
        self,
        bits: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_addr: Int64,
        b2_iter_step_bytes: Int64,
        b3_off0: Int64,
        b3_off1: Int64,
        b3_off2: Int64,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        """Load one K128 x N128 SyAv weight slab with 128 threads, zero divisions.

        - ``bits == 2``: 256 chunks -> exact 2 unconditional 16B copies/thread.
        - ``bits == 3``: 384 chunks -> exact 3 unconditional 16B copies/thread.
        """
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        if cutlass.const_expr(bits == 2):
            if use_evict_first != Int32(0):
                _cp_async4_l2hint(b_dst_tid, b_slab_addr, b_l2_policy)
                _cp_async4_l2hint(
                    b_dst_tid + Int32(2048), b_slab_addr + b2_iter_step_bytes, b_l2_policy
                )
            else:
                cp_async4_shared_global(b_dst_tid, b_slab_addr)
                cp_async4_shared_global(
                    b_dst_tid + Int32(2048), b_slab_addr + b2_iter_step_bytes
                )
        elif cutlass.const_expr(bits == 4):
            for j in cutlass.range_constexpr(4):
                dst = b_dst_tid + Int32(2048 * j)
                src = b_slab_addr + Int64(j) * b2_iter_step_bytes
                if use_evict_first != Int32(0):
                    _cp_async4_l2hint(dst, src, b_l2_policy)
                else:
                    cp_async4_shared_global(dst, src)
        else:
            if use_evict_first != Int32(0):
                _cp_async4_l2hint(b_dst_tid, b_slab_addr + b3_off0, b_l2_policy)
                _cp_async4_l2hint(b_dst_tid + Int32(2048), b_slab_addr + b3_off1, b_l2_policy)
                _cp_async4_l2hint(b_dst_tid + Int32(4096), b_slab_addr + b3_off2, b_l2_policy)
            else:
                cp_async4_shared_global(b_dst_tid, b_slab_addr + b3_off0)
                cp_async4_shared_global(b_dst_tid + Int32(2048), b_slab_addr + b3_off1)
                cp_async4_shared_global(b_dst_tid + Int32(4096), b_slab_addr + b3_off2)

    @cute.jit
    def _fetch_a_prerot_slab(
        self,
        a_stage_base: Int32,
        a_row_base0: Int64,
        a_swz_off0: Int32,
        a_valid0: Int32,
        slab: Int32,
    ):
        cp_async4_shared_global_pred(
            a_stage_base + a_swz_off0,
            a_row_base0 + Int64(slab) * Int64(256),
            a_valid0,
        )

    # ------------------------------------------------------------------
    # Activation helper (branchless pair H128 + SiLU/SiTU + H128)
    # ------------------------------------------------------------------

    @cute.jit
    def _activate_h128_quad(
        self,
        gp01: Uint32,
        gp23: Uint32,
        up01: Uint32,
        up23: Uint32,
        svg01: Uint32,
        svg23: Uint32,
        svu01: Uint32,
        svu23: Uint32,
        sd01: Uint32,
        sd23: Uint32,
        lane: Int32,
    ):
        g0, g1 = f16x2_to_f32x2(gp01)
        g2, g3 = f16x2_to_f32x2(gp23)
        u0, u1 = f16x2_to_f32x2(up01)
        u2, u3 = f16x2_to_f32x2(up23)

        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = self.driver._had128_quad_pair_branchless(
            g0, g1, g2, g3, u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4
        )

        svg0, svg1 = f16x2_to_f32x2(svg01)
        svg2, svg3 = f16x2_to_f32x2(svg23)
        svu0, svu1 = f16x2_to_f32x2(svu01)
        svu2, svu3 = f16x2_to_f32x2(svu23)
        sd0, sd1 = f16x2_to_f32x2(sd01)
        sd2, sd3 = f16x2_to_f32x2(sd23)

        ig0, iu0 = self.driver._clamp_swiglu_inputs(gh0 * svg0, uh0 * svu0)
        ig1, iu1 = self.driver._clamp_swiglu_inputs(gh1 * svg1, uh1 * svu1)
        ig2, iu2 = self.driver._clamp_swiglu_inputs(gh2 * svg2, uh2 * svu2)
        ig3, iu3 = self.driver._clamp_swiglu_inputs(gh3 * svg3, uh3 * svu3)

        if cutlass.const_expr(self.driver.activation_is_situ):
            beta = cutlass.Float32(SITU_DEFAULT_BETA)
            inv_beta = cutlass.Float32(1.0 / SITU_DEFAULT_BETA)
            linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
            a0 = (
                beta
                * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math)
                * self.driver._sigmoid_f32(ig0)
                * linear_beta
                * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math)
                * sd0
            )
            a1 = (
                beta
                * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math)
                * self.driver._sigmoid_f32(ig1)
                * linear_beta
                * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math)
                * sd1
            )
            a2 = (
                beta
                * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math)
                * self.driver._sigmoid_f32(ig2)
                * linear_beta
                * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math)
                * sd2
            )
            a3 = (
                beta
                * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math)
                * self.driver._sigmoid_f32(ig3)
                * linear_beta
                * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math)
                * sd3
            )
        else:
            a0 = self.driver._gated_silu(ig0) * iu0 * sd0
            a1 = self.driver._gated_silu(ig1) * iu1 * sd1
            a2 = self.driver._gated_silu(ig2) * iu2 * sd2
            a3 = self.driver._gated_silu(ig3) * iu3 * sd3

        o0, o1, o2, o3 = self.driver._had128_quad_branchless(
            a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
        )
        return pack_f32x2_to_f16x2(o0, o1), pack_f32x2_to_f16x2(o2, o3)

    @cute.jit
    def _run_fused_act_block(
        self,
        fc1_base: Int64,
        activated_base: Int64,
        intermediate_rotations: cute.Tensor,
        combined_expert: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        warp_id: Int32,
        lane: Int32,
        warps: cutlass.Constexpr[int],
    ):
        nblk = Int32(self.intermediate_size // 128)
        total_units = valid_rows * nblk
        isz = Int64(self.intermediate_size)
        exp_rot_base = Int64(combined_expert) * Int64(3 * self.intermediate_size)
        u = warp_id
        while u < total_units:
            r = u // nblk
            blk = u - r * nblk
            route = cute.arch.shuffle_sync(route_lane, r)
            col0 = blk * Int32(128) + lane * Int32(4)
            g_off = Int64(route) * Int64(2 * self.intermediate_size) + Int64(col0)
            u_off = g_off + isz
            s_off = exp_rot_base + Int64(col0)

            gp01, gp23 = _ld_global_cg_v2_u32(fc1_base + g_off * Int64(2))
            up01, up23 = _ld_global_cg_v2_u32(fc1_base + u_off * Int64(2))
            svg01, svg23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off)
            )
            svu01, svu23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off + isz)
            )
            sd01, sd23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off + isz + isz)
            )

            p01, p23 = self._activate_h128_quad(
                gp01, gp23, up01, up23, svg01, svg23, svu01, svu23, sd01, sd23, lane
            )
            out_off = Int64(route) * isz + Int64(col0)
            st_global_v2_u32(activated_base + out_off * Int64(2), p01, p23)
            u += Int32(warps)

    # ------------------------------------------------------------------
    # Disjoint-SMEM epilogue (2-chain AND 4-chain, 2048 B fold buffer)
    # ------------------------------------------------------------------

    @cute.jit
    def _epilogue_store_disjoint_n64(
        self,
        fold_off: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc,
        zacc,
        unit_f32: cutlass.Float32,
        output_n_tile: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        row_scales_addr: Int64,
    ):
        """Disjoint-SMEM epilogue for persistent decode (both 2-chain and 4-chain).

        Folds each warp's exact zero-point accumulator into its partials BEFORE cross-warp
        reduction so the FP32 summation order is bitwise identical to ``W4A16GemmKernel``
        for both ``tile_k == 64`` (``acc[0] + acc[1]``) and ``tile_k == 128``
        (``acc[0] + ((acc[1] + acc[3]) + acc[2])``).
        """
        fold_base = smem_base + Int32(fold_off)
        n_frags = 2 if self.chains == 2 else 4

        # Step 0: per-warp zero-point fold BEFORE cross-warp chain reduction (SyAv; Q codes have none).
        if cutlass.const_expr(zacc is not None):
            z0 = zacc[0][0]
            z1 = zacc[1][0]
            for jj in cutlass.range_constexpr(n_frags):
                acc[jj * 4 + 0][0] = acc[jj * 4 + 0][0] + z0
                acc[jj * 4 + 1][0] = acc[jj * 4 + 1][0] + z1
                acc[jj * 4 + 2][0] = acc[jj * 4 + 2][0] + z0
                acc[jj * 4 + 3][0] = acc[jj * 4 + 3][0] + z1

        if cutlass.const_expr(self.narrow_t4):
            # One 16-column fragment per N warp. Keep the K64 chain sum
            # before row scaling and reuse each warp's fold area after the read.
            base = fold_base + w_n * Int32(512)
            if warp_row == Int32(1):
                st_shared_v4_f32(base + lane * Int32(16), acc[0][0], acc[1][0], acc[2][0], acc[3][0])
            cute.arch.sync_threads()
            if warp_row == Int32(0):
                f0, f1, f2, f3 = ld_shared_v4_f32(base + lane * Int32(16))
                cute.arch.sync_warp()
                row0 = (lane & Int32(3)) << Int32(1)
                col = lane >> Int32(2)
                scales = row_scales_addr + Int64(w_n * Int32(16) + (col & Int32(-2))) * Int64(2)
                lo0, lo1 = f16x2_to_f32x2(ld_global_nc_u32(scales))
                hi0, hi1 = f16x2_to_f32x2(ld_global_nc_u32(scales + Int64(16)))
                odd = (lane & Int32(4)) != Int32(0)
                lo = cutlass.select_(odd, lo1, lo0) * unit_f32
                hi = cutlass.select_(odd, hi1, hi0) * unit_f32
                dst = base + (row0 * Int32(24) + col) * Int32(2)
                st_shared_f16_from_f32(dst, (acc[0][0] + f0) * lo)
                st_shared_f16_from_f32(dst + Int32(48), (acc[1][0] + f1) * lo)
                st_shared_f16_from_f32(dst + Int32(16), (acc[2][0] + f2) * hi)
                st_shared_f16_from_f32(dst + Int32(64), (acc[3][0] + f3) * hi)
                cute.arch.sync_warp()
                row = lane >> Int32(1)
                c8 = lane & Int32(1)
                route_idx = cute.arch.shuffle_sync(route_lane, row)
                if lane < Int32(16) and row < valid_rows:
                    q0, q1, q2, q3 = ld_shared_v4_u32(base + row * Int32(48) + c8 * Int32(16))
                    out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                        output_n_tile * Int32(32) + w_n * Int32(16) + c8 * Int32(8)
                    )
                    st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
        elif cutlass.const_expr(self.chains == 2):
            if warp_row == Int32(1):
                for jj in cutlass.range_constexpr(2):
                    f_addr = (
                        fold_base
                        + ((w_n * Int32(2) + Int32(jj)) * Int32(32) + lane) * Int32(16)
                    )
                    st_shared_v4_f32(
                        f_addr,
                        acc[jj * 4 + 0][0],
                        acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0],
                        acc[jj * 4 + 3][0],
                    )
            cute.arch.sync_threads()

            if warp_row == Int32(0):
                f_addr0 = fold_base + (w_n * Int32(64) + lane) * Int32(16)
                f_addr1 = f_addr0 + Int32(512)
                f0_0, f0_1, f0_2, f0_3 = ld_shared_v4_f32(f_addr0)
                f1_0, f1_1, f1_2, f1_3 = ld_shared_v4_f32(f_addr1)
                cute.arch.sync_warp()

                half_out_base = fold_base + w_n * Int32(1024)
                row0 = (lane & Int32(3)) << Int32(1)
                row1 = row0 + Int32(1)
                col_lo0 = lane >> Int32(2)
                col_hi0 = col_lo0 + Int32(8)
                col_lo1 = col_lo0 + Int32(16)
                col_hi1 = col_lo0 + Int32(24)

                tile_col0 = w_n * Int32(32) + col_lo0
                odd_col = (lane & Int32(4)) != Int32(0)
                s0, s1 = f16x2_to_f32x2(
                    ld_global_nc_u32(
                        row_scales_addr + (tile_col0 & Int32(-2)).to(Int64) * Int64(2)
                    )
                )
                sc_lo0 = cutlass.select_(odd_col, s1, s0) * unit_f32
                s0, s1 = f16x2_to_f32x2(
                    ld_global_nc_u32(
                        row_scales_addr + ((tile_col0 + Int32(8)) & Int32(-2)).to(Int64) * Int64(2)
                    )
                )
                sc_hi0 = cutlass.select_(odd_col, s1, s0) * unit_f32
                s0, s1 = f16x2_to_f32x2(
                    ld_global_nc_u32(
                        row_scales_addr + ((tile_col0 + Int32(16)) & Int32(-2)).to(Int64) * Int64(2)
                    )
                )
                sc_lo1 = cutlass.select_(odd_col, s1, s0) * unit_f32
                s0, s1 = f16x2_to_f32x2(
                    ld_global_nc_u32(
                        row_scales_addr + ((tile_col0 + Int32(24)) & Int32(-2)).to(Int64) * Int64(2)
                    )
                )
                sc_hi1 = cutlass.select_(odd_col, s1, s0) * unit_f32

                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_lo0) * Int32(2),
                    (acc[0][0] + f0_0) * sc_lo0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_lo0) * Int32(2),
                    (acc[1][0] + f0_1) * sc_lo0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_hi0) * Int32(2),
                    (acc[2][0] + f0_2) * sc_hi0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_hi0) * Int32(2),
                    (acc[3][0] + f0_3) * sc_hi0,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_lo1) * Int32(2),
                    (acc[4][0] + f1_0) * sc_lo1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_lo1) * Int32(2),
                    (acc[5][0] + f1_1) * sc_lo1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row0 * Int32(40) + col_hi1) * Int32(2),
                    (acc[6][0] + f1_2) * sc_hi1,
                )
                st_shared_f16_from_f32(
                    half_out_base + (row1 * Int32(40) + col_hi1) * Int32(2),
                    (acc[7][0] + f1_3) * sc_hi1,
                )
            cute.arch.sync_warp()

            if tid < Int32(32 if self.persistent_tile_n == 32 else 64):
                w_out = Int32(0) if cutlass.const_expr(self.persistent_tile_n == 32) else (tid >> Int32(5))
                l_out = tid & Int32(31)
                row = l_out >> Int32(2)
                c8 = l_out & Int32(3)
                route_idx = cute.arch.shuffle_sync(route_lane, row)
                if row < valid_rows:
                    q0, q1, q2, q3 = ld_shared_v4_u32(
                        fold_base
                        + w_out * Int32(1024)
                        + row * Int32(80)
                        + c8 * Int32(16)
                    )
                    out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                        output_n_tile * Int32(self.persistent_tile_n) + w_out * Int32(32) + c8 * Int32(8)
                    )
                    st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
        else:
            # 4-chain (tile_k == 128): two 32-column halves sharing the 2048 B disjoint fold buffer
            # so SMEM stays at 22.8 KB (4 resident CTAs/SM on SM120!).
            # Exact reduction order: acc[0] + ((acc[1] + acc[3]) + acc[2]).
            row0 = (lane & Int32(3)) << Int32(1)
            row1 = row0 + Int32(1)
            col_lo0 = lane >> Int32(2)
            col_hi0 = col_lo0 + Int32(8)
            col_lo1 = col_lo0 + Int32(16)
            col_hi1 = col_lo0 + Int32(24)
            odd_col = (lane & Int32(4)) != Int32(0)

            for half in cutlass.range_constexpr(2):
                jj0 = 2 * half
                jj1 = 2 * half + 1
                if warp_row == Int32(2):
                    st_shared_v4_f32(
                        fold_base + lane * Int32(16),
                        acc[jj0 * 4 + 0][0], acc[jj0 * 4 + 1][0],
                        acc[jj0 * 4 + 2][0], acc[jj0 * 4 + 3][0],
                    )
                    st_shared_v4_f32(
                        fold_base + Int32(512) + lane * Int32(16),
                        acc[jj1 * 4 + 0][0], acc[jj1 * 4 + 1][0],
                        acc[jj1 * 4 + 2][0], acc[jj1 * 4 + 3][0],
                    )
                if warp_row == Int32(3):
                    st_shared_v4_f32(
                        fold_base + Int32(1024) + lane * Int32(16),
                        acc[jj0 * 4 + 0][0], acc[jj0 * 4 + 1][0],
                        acc[jj0 * 4 + 2][0], acc[jj0 * 4 + 3][0],
                    )
                    st_shared_v4_f32(
                        fold_base + Int32(1536) + lane * Int32(16),
                        acc[jj1 * 4 + 0][0], acc[jj1 * 4 + 1][0],
                        acc[jj1 * 4 + 2][0], acc[jj1 * 4 + 3][0],
                    )
                cute.arch.sync_threads()

                if warp_row == Int32(1):
                    w0_0, w0_1, w0_2, w0_3 = ld_shared_v4_f32(fold_base + lane * Int32(16))
                    r0_0, r0_1, r0_2, r0_3 = ld_shared_v4_f32(fold_base + Int32(1024) + lane * Int32(16))
                    st_shared_v4_f32(
                        fold_base + lane * Int32(16),
                        (acc[jj0 * 4 + 0][0] + r0_0) + w0_0,
                        (acc[jj0 * 4 + 1][0] + r0_1) + w0_1,
                        (acc[jj0 * 4 + 2][0] + r0_2) + w0_2,
                        (acc[jj0 * 4 + 3][0] + r0_3) + w0_3,
                    )
                    w1_0, w1_1, w1_2, w1_3 = ld_shared_v4_f32(fold_base + Int32(512) + lane * Int32(16))
                    r1_0, r1_1, r1_2, r1_3 = ld_shared_v4_f32(fold_base + Int32(1536) + lane * Int32(16))
                    st_shared_v4_f32(
                        fold_base + Int32(512) + lane * Int32(16),
                        (acc[jj1 * 4 + 0][0] + r1_0) + w1_0,
                        (acc[jj1 * 4 + 1][0] + r1_1) + w1_1,
                        (acc[jj1 * 4 + 2][0] + r1_2) + w1_2,
                        (acc[jj1 * 4 + 3][0] + r1_3) + w1_3,
                    )
                cute.arch.sync_threads()

                if warp_row == Int32(0):
                    f0_0, f0_1, f0_2, f0_3 = ld_shared_v4_f32(fold_base + lane * Int32(16))
                    f1_0, f1_1, f1_2, f1_3 = ld_shared_v4_f32(fold_base + Int32(512) + lane * Int32(16))

                    tile_col0 = Int32(half * 32) + col_lo0
                    s0, s1 = f16x2_to_f32x2(
                        ld_global_nc_u32(
                            row_scales_addr + (tile_col0 & Int32(-2)).to(Int64) * Int64(2)
                        )
                    )
                    sc_lo0 = cutlass.select_(odd_col, s1, s0) * unit_f32
                    s0, s1 = f16x2_to_f32x2(
                        ld_global_nc_u32(
                            row_scales_addr + ((tile_col0 + Int32(8)) & Int32(-2)).to(Int64) * Int64(2)
                        )
                    )
                    sc_hi0 = cutlass.select_(odd_col, s1, s0) * unit_f32
                    s0, s1 = f16x2_to_f32x2(
                        ld_global_nc_u32(
                            row_scales_addr + ((tile_col0 + Int32(16)) & Int32(-2)).to(Int64) * Int64(2)
                        )
                    )
                    sc_lo1 = cutlass.select_(odd_col, s1, s0) * unit_f32
                    s0, s1 = f16x2_to_f32x2(
                        ld_global_nc_u32(
                            row_scales_addr + ((tile_col0 + Int32(24)) & Int32(-2)).to(Int64) * Int64(2)
                        )
                    )
                    sc_hi1 = cutlass.select_(odd_col, s1, s0) * unit_f32

                    half_out_base = fold_base + Int32(1024)
                    st_shared_f16_from_f32(
                        half_out_base + (row0 * Int32(40) + col_lo0) * Int32(2),
                        (acc[jj0 * 4 + 0][0] + f0_0) * sc_lo0,
                    )
                    st_shared_f16_from_f32(
                        half_out_base + (row1 * Int32(40) + col_lo0) * Int32(2),
                        (acc[jj0 * 4 + 1][0] + f0_1) * sc_lo0,
                    )
                    st_shared_f16_from_f32(
                        half_out_base + (row0 * Int32(40) + col_hi0) * Int32(2),
                        (acc[jj0 * 4 + 2][0] + f0_2) * sc_hi0,
                    )
                    st_shared_f16_from_f32(
                        half_out_base + (row1 * Int32(40) + col_hi0) * Int32(2),
                        (acc[jj0 * 4 + 3][0] + f0_3) * sc_hi0,
                    )
                    st_shared_f16_from_f32(
                        half_out_base + (row0 * Int32(40) + col_lo1) * Int32(2),
                        (acc[jj1 * 4 + 0][0] + f1_0) * sc_lo1,
                    )
                    st_shared_f16_from_f32(
                        half_out_base + (row1 * Int32(40) + col_lo1) * Int32(2),
                        (acc[jj1 * 4 + 1][0] + f1_1) * sc_lo1,
                    )
                    st_shared_f16_from_f32(
                        half_out_base + (row0 * Int32(40) + col_hi1) * Int32(2),
                        (acc[jj1 * 4 + 2][0] + f1_2) * sc_hi1,
                    )
                    st_shared_f16_from_f32(
                        half_out_base + (row1 * Int32(40) + col_hi1) * Int32(2),
                        (acc[jj1 * 4 + 3][0] + f1_3) * sc_hi1,
                    )
                    cute.arch.sync_warp()
                    row = lane >> Int32(2)
                    c8 = lane & Int32(3)
                    route_idx = cute.arch.shuffle_sync(route_lane, row)
                    if row < valid_rows:
                        q0, q1, q2, q3 = ld_shared_v4_u32(
                            half_out_base + row * Int32(80) + c8 * Int32(16)
                        )
                        out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                            output_n_tile * Int32(64) + Int32(half * 32) + c8 * Int32(8)
                        )
                        st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
                if cutlass.const_expr(half == 0):
                    cute.arch.sync_threads()

    # ------------------------------------------------------------------
    # Multi-tile pipelined persistent GEMM chunk
    # ------------------------------------------------------------------

    @cute.jit
    def _run_gemm_chunk_persistent(
        self,
        bits: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_slab_bytes: cutlass.Constexpr[int],
        b_stage_bytes: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        fold_off: cutlass.Constexpr[int],
        zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: cutlass.Float32,
        output_n_tile_start: Int32,
        n_chunk: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        row_scales_addr: Int64,
    ):
        tile_n = self.persistent_tile_n
        n_frags = 1 if self.narrow_t4 else (2 if self.chains == 2 else 4)
        cta_n_blocks = tile_n // 16
        tile_u32 = 8 * bits
        pref = stages - 1
        pow2_stages = (stages & (stages - 1)) == 0
        b_tile_step_u32 = Int64(cta_n_blocks * tile_u32)
        b_tile_step_bytes = b_tile_step_u32 * Int64(4)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        kind = self.kind_by_bits[int(bits)]
        qc = None
        if cutlass.const_expr(kind == FITQ_T4):
            w0_b = (lane & Int32(30)) * Int32(4)
            w1_b = w0_b
            w2_b = None
        elif cutlass.const_expr(self.centered):
            wp, wc, wf = fitq_q_lane_words(lane, kind)
            w0_b = wp * Int32(4)
            w1_b = wc * Int32(4)
            w2_b = None if wf is None else wf * Int32(4)
            qc = fitq_q_lane_consts(lane, kind)
        else:
            w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
            w0_b = w0 * Int32(4)
            w1_b = w1 * Int32(4)
            w2_b = w2 * Int32(4)
            k0, k1 = fitq_syav_lane_keys(lane)

        a_base = smem_base + Int32(a_off)
        zero16_addr = smem_base + Int32(zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_stage_stride = Int32(0)
        a_sub_stride = Int32(0)
        if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
            if r_ldm == Int32(0) and valid_rows > Int32(0):
                a_rd_base0 = a_base + (k_base << Int32(4))
                a_rd_base1 = a_base + ((k_base + Int32(2)) << Int32(4))
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)
        else:
            if r_ldm < valid_rows:
                a_rd_base0 = a_base + (
                    ((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4)
                )
                a_rd_base1 = a_base + (
                    ((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)
                )
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)

        # Hoist zero-division B-slab offsets outside the K-loop (64-bit addressing).
        b3_off0 = Int64(0)
        b3_off1 = Int64(0)
        b3_valid1 = Int32(0)
        if cutlass.const_expr(self.narrow_t4):
            # Four warps cover the 128 T4 or 96 Q3 vector copies in a single pass.
            chunks = 4 * bits
            k16_0 = tid // Int32(chunks)
            in_k16_0 = tid - k16_0 * Int32(chunks)
            b_base_addr = b_tensor_base + (
                b_tile_base_u32 + Int64(k16_0) * b_k16_stride_u32 + Int64(in_k16_0 * 4)
            ) * Int64(4)
        elif cutlass.const_expr(tile_n == 32):
            if cutlass.const_expr(bits != 3):
                chunk_shift = 3 if bits == 2 else 4
                k16_0 = tid >> Int32(chunk_shift)
                in_k16_0 = tid & Int32((1 << chunk_shift) - 1)
                b3_off1 = Int64(16) * b_k16_stride_u32  # T4 second copy starts four K16s later
                b_base_addr = b_tensor_base + (
                    b_tile_base_u32
                    + Int64(k16_0) * b_k16_stride_u32
                    + Int64(in_k16_0 * 4)
                ) * Int64(4)
            else:
                b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
                k16_0 = tid // Int32(12)
                in_k16_0 = tid - k16_0 * Int32(12)
                b3_off0 = (Int64(k16_0) * b_k16_stride_u32 + Int64(in_k16_0 * 4)) * Int64(4)
                chunk_1 = (tid & Int32(31)) + Int32(64)
                k16_1 = chunk_1 // Int32(12)
                in_k16_1 = chunk_1 - k16_1 * Int32(12)
                b3_off1 = (Int64(k16_1) * b_k16_stride_u32 + Int64(in_k16_1 * 4)) * Int64(4)
                b3_valid1 = (tid < Int32(32)).to(Int32)
        else:
            if cutlass.const_expr(bits != 3):
                chunk_shift = 4 if bits == 2 else 5
                k16_0 = tid >> Int32(chunk_shift)
                in_k16_0 = tid & Int32((1 << chunk_shift) - 1)
                b3_off1 = Int64(16) * b_k16_stride_u32  # T4 second copy starts four K16s later
                b_base_addr = b_tensor_base + (
                    b_tile_base_u32
                    + Int64(k16_0) * b_k16_stride_u32
                    + Int64(in_k16_0 * 4)
                ) * Int64(4)
            else:
                b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
                k16_0 = tid // Int32(24)
                in_k16_0 = tid - k16_0 * Int32(24)
                b3_off0 = (Int64(k16_0) * b_k16_stride_u32 + Int64(in_k16_0 * 4)) * Int64(4)
                chunk_1 = (tid & Int32(63)) + Int32(128)
                k16_1 = chunk_1 // Int32(24)
                in_k16_1 = chunk_1 - k16_1 * Int32(24)
                b3_off1 = (Int64(k16_1) * b_k16_stride_u32 + Int64(in_k16_1 * 4)) * Int64(4)
                b3_valid1 = (tid < Int32(64)).to(Int32)

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
            a_swz_off0 = c0_a << Int32(4)
            a_valid0 = (row0 == Int32(0) and valid_rows > Int32(0)).to(Int32)
        else:
            a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
            a_valid0 = (row0 < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )
        # When tile_n==32 (64 threads) runs with full 8-row A slabs, each thread copies 2 rows.
        need_a_row1 = self.persistent_threads == 64 and a_slab_bytes != _A_SLAB_BYTES_M1
        a_swz_off1 = Int32(0)
        a_valid1 = Int32(0)
        a_row_base1 = Int64(0)
        if cutlass.const_expr(need_a_row1):
            row1_a = row0 + Int32(4)
            route1_a = cute.arch.shuffle_sync(route_lane, row1_a)
            a_swz_off1 = ((row1_a << Int32(4)) + (c0_a ^ row1_a)) << Int32(4)
            a_valid1 = (row1_a < valid_rows).to(Int32)
            a_row_base1 = (
                a_tensor_base
                + Int64(route1_a) * Int64(a_stride_bytes)
                + Int64(c0_a << Int32(4))
            )

        total_steps = n_chunk * k_slabs
        pin_a = (k_slabs <= Int32(stages)).to(Int32)

        # Build prologue step coordinates for p = 0..pref-1 (zero integer divisions).
        p_c_cur = Int32(0)
        p_s_cur = Int32(0)
        p_cs = []
        p_ss = []
        for _p in cutlass.range_constexpr(pref):
            p_cs.append(p_c_cur)
            p_ss.append(p_s_cur)
            p_s_cur = p_s_cur + Int32(1)
            if p_s_cur == k_slabs:
                p_s_cur = Int32(0)
                p_c_cur = p_c_cur + Int32(1)
        next_c = p_c_cur
        next_s = p_s_cur

        in_flight = total_steps
        if in_flight > Int32(pref):
            in_flight = Int32(pref)

        if wait_dep != Int32(0):
            # Prefetch up to (stages - 1) cold B slabs from HBM while polling rot/act readiness.
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    if cutlass.const_expr(tile_n == 32):
                        self._fetch_b_slab_syav_n32(
                            bits, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                            b3_off0, b3_off1, b3_valid1, tid, lane, use_evict_first, b_l2_policy,
                        )
                    else:
                        self._fetch_b_slab_syav_n64(
                            bits, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                            b3_off0, b3_off1, b3_valid1, tid, lane, use_evict_first, b_l2_policy,
                        )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            # A prologue now that rot/act is published in L2.
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        self._fetch_a_prerot_slab(
                            a_base + Int32(p * a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0, p_ss[p],
                        )
                        if cutlass.const_expr(need_a_row1):
                            self._fetch_a_prerot_slab(
                                a_base + Int32(p * a_slab_bytes),
                                a_row_base1, a_swz_off1, a_valid1, p_ss[p],
                            )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    if cutlass.const_expr(tile_n == 32):
                        self._fetch_b_slab_syav_n32(
                            bits, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                            b3_off0, b3_off1, b3_valid1, tid, lane, use_evict_first, b_l2_policy,
                        )
                    else:
                        self._fetch_b_slab_syav_n64(
                            bits, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                            b3_off0, b3_off1, b3_valid1, tid, lane, use_evict_first, b_l2_policy,
                        )
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        self._fetch_a_prerot_slab(
                            a_base + Int32(p * a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0, p_ss[p],
                        )
                        if cutlass.const_expr(need_a_row1):
                            self._fetch_a_prerot_slab(
                                a_base + Int32(p * a_slab_bytes),
                                a_row_base1, a_swz_off1, a_valid1, p_ss[p],
                            )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        # Main multi-tile loop (general stages-deep SMEM ring).
        b_stage = Int32(0)
        g = Int32(0)
        next_g = Int32(pref)

        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        zacc = None
        if cutlass.const_expr(not self.centered):
            zacc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(2)]

        c_idx = Int32(0)
        while c_idx < n_chunk:
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)
            if cutlass.const_expr(not self.centered):
                zacc[0].fill(0.0)
                zacc[1].fill(0.0)

            s = Int32(0)
            while s < k_slabs:
                if cutlass.const_expr(pow2_stages):
                    wr_b_stage = (b_stage + Int32(pref)) & Int32(stages - 1)
                else:
                    wr_b_stage = b_stage + Int32(pref)
                    if wr_b_stage >= Int32(stages):
                        wr_b_stage -= Int32(stages)
                issued = (next_g < total_steps).to(Int32)
                if issued != Int32(0):
                    b_addr_n = (
                        b_base_addr
                        + Int64(next_c) * b_tile_step_bytes
                        + Int64(next_s) * b_slab_step_bytes
                    )
                    if cutlass.const_expr(tile_n == 32):
                        self._fetch_b_slab_syav_n32(
                            bits, smem_base + wr_b_stage * Int32(b_stage_bytes), b_addr_n,
                            b3_off0, b3_off1, b3_valid1, tid, lane, use_evict_first, b_l2_policy,
                        )
                    else:
                        self._fetch_b_slab_syav_n64(
                            bits, smem_base + wr_b_stage * Int32(b_stage_bytes), b_addr_n,
                            b3_off0, b3_off1, b3_valid1, tid, lane, use_evict_first, b_l2_policy,
                        )
                    if pin_a == Int32(0) or next_c == Int32(0):
                        self._fetch_a_prerot_slab(
                            a_base + wr_b_stage * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0, next_s,
                        )
                        if cutlass.const_expr(need_a_row1):
                            self._fetch_a_prerot_slab(
                                a_base + wr_b_stage * Int32(a_slab_bytes),
                                a_row_base1, a_swz_off1, a_valid1, next_s,
                            )
                    cute.arch.cp_async_commit_group()
                    next_g += Int32(1)
                    next_s += Int32(1)
                    if next_s == k_slabs:
                        next_s = Int32(0)
                        next_c += Int32(1)

                a_st = b_stage
                if pin_a != Int32(0):
                    a_st = s
                a_stage_off = a_st * a_stage_stride
                if cutlass.const_expr(self.centered):
                    _consume_slab_centered(
                        kind,
                        bits,
                        tile_n,
                        n_frags,
                        self.chains,
                        smem_base + b_stage * Int32(b_stage_bytes),
                        a_rd_base0 + a_stage_off,
                        a_rd_base1 + a_stage_off,
                        a_sub_stride,
                        warp_row,
                        w_n,
                        w0_b,
                        w1_b,
                        w2_b,
                        qc,
                        acc,
                    )
                else:
                    _consume_slab_syav(
                        bits,
                        tile_n,
                        n_frags,
                        self.chains,
                        smem_base + b_stage * Int32(b_stage_bytes),
                        a_rd_base0 + a_stage_off,
                        a_rd_base1 + a_stage_off,
                        a_sub_stride,
                        warp_row,
                        w_n,
                        w0_b,
                        w1_b,
                        w2_b,
                        o0,
                        o1,
                        cross,
                        k0,
                        k1,
                        acc,
                        zacc,
                    )

                if cutlass.const_expr(pow2_stages):
                    b_stage = (b_stage + Int32(1)) & Int32(stages - 1)
                else:
                    b_stage += Int32(1)
                    if b_stage == Int32(stages):
                        b_stage = Int32(0)

                rem_after = total_steps - Int32(2) - g
                if s + Int32(1) < k_slabs:
                    _cp_async_wait_rem(rem_after, pref - 1)
                    cute.arch.sync_threads()
                else:
                    self._epilogue_store_disjoint_n64(
                        fold_off,
                        c_tensor_base,
                        c_stride_elem,
                        acc,
                        zacc,
                        unit_f32,
                        output_n_tile_start + c_idx,
                        route_lane,
                        valid_rows,
                        smem_base,
                        tid,
                        warp_row,
                        w_n,
                        lane,
                        row_scales_addr + Int64(c_idx) * Int64(tile_n * 2),
                    )
                    if c_idx + Int32(1) < n_chunk:
                        _cp_async_wait_rem(rem_after, pref - 1)
                        cute.arch.sync_threads()

                g += Int32(1)
                s += Int32(1)
            c_idx += Int32(1)

    # ------------------------------------------------------------------
    # Single-kernel persistent decode (rot + FC1 + fused act + FC2 + PDL)
    # ------------------------------------------------------------------

    @cute.kernel
    def persistent_decode_kernel(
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
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        max_live_blocks: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
    ):
        tile_n = self.persistent_tile_n
        a_slab_bytes = self.persistent_a_slab_bytes
        rot_splits = self.rot_splits
        rot_ready_val = rot_splits * _ROT_DONE_STEP
        (
            a_off,
            fold_off,
            zero16_off,
            ctrl_off,
            smem_words,
        ) = self.persistent_layout

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        if cutlass.const_expr(self.persistent_threads == 64):
            w_n = Int32(0)
            warp_row = warp_id
        elif cutlass.const_expr(self.chains == 2):
            w_n = warp_id & Int32(1)
            warp_row = warp_id >> Int32(1)
        else:
            w_n = Int32(0)
            warp_row = warp_id

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, smem_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            st_shared_v4_u32(
                smem_base + Int32(zero16_off),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
            st_shared_i32(smem_base + Int32(ctrl_off + 16), Int32(0))

        actual_blocks = packed_route_count[Int32(0)].to(Int32) >> Int32(3)
        if actual_blocks > max_live_blocks:
            actual_blocks = max_live_blocks
        if actual_blocks < Int32(0):
            actual_blocks = Int32(0)

        ws_base = get_ptr_as_int64(workspace, Int64(0))
        ws_state_base = ws_base + Int64(_WS_HEADER * 4)
        pdl_signaled = Int32(0)
        participate = Int32(0)
        active_ctas = persistent_ctas

        if actual_blocks > Int32(0):
            total_experts = tier0_num_experts + tier1_num_experts
            live_routes = active_m * Int32(self.top_k)

            fc1_half_tiles = self.intermediate_size // tile_n
            fc1_n_tiles = 2 * fc1_half_tiles
            fc2_n_tiles = self.hidden_size // tile_n
            rot_nblk = self.hidden_size // 128
            blks_per_chunk = (rot_nblk + rot_splits - 1) // rot_splits

            # Wave-aware adaptive multi-tile chunking (never crosses gate/up half).
            fc1_chunk = Int32(1)
            if cutlass.const_expr(fc1_half_tiles % 2 == 0):
                fc1_t2 = actual_blocks * Int32(fc1_n_tiles // 2)
                fc1_rem2 = fc1_t2 - (fc1_t2 // persistent_ctas) * persistent_ctas
                if fc1_t2 >= persistent_ctas * Int32(2) and (
                    fc1_rem2 == Int32(0)
                    or fc1_rem2 * Int32(2) >= persistent_ctas
                    or fc1_t2 >= persistent_ctas * Int32(4)
                ):
                    fc1_chunk = Int32(2)
            fc1_tasks_per_block = Int32(fc1_n_tiles) // fc1_chunk

            # With 4 pipeline stages, intermediate_size <= 512 pins A in SMEM across chunks!
            fc2_chunk = Int32(1)
            if cutlass.const_expr(
                fc2_n_tiles % 4 == 0 and self.intermediate_size <= 512
            ):
                fc2_t4 = actual_blocks * Int32(fc2_n_tiles // 4)
                fc2_rem4 = fc2_t4 - (fc2_t4 // persistent_ctas) * persistent_ctas
                if fc2_t4 >= persistent_ctas and (
                    fc2_rem4 == Int32(0)
                    or fc2_rem4 * Int32(2) >= persistent_ctas
                    or fc2_t4 >= persistent_ctas * Int32(3)
                ):
                    fc2_chunk = Int32(4)
            if cutlass.const_expr(fc2_n_tiles % 2 == 0):
                if fc2_chunk == Int32(1):
                    fc2_t2 = actual_blocks * Int32(fc2_n_tiles // 2)
                    fc2_rem2 = fc2_t2 - (fc2_t2 // persistent_ctas) * persistent_ctas
                    if fc2_t2 >= persistent_ctas and (
                        fc2_rem2 == Int32(0)
                        or fc2_rem2 * Int32(2) >= persistent_ctas
                        or fc2_t2 >= persistent_ctas * Int32(2)
                    ):
                        fc2_chunk = Int32(2)
            fc2_tasks_per_block = Int32(fc2_n_tiles) // fc2_chunk

            total_rot_tasks = actual_blocks * Int32(rot_splits)
            total_fc1_tasks = actual_blocks * fc1_tasks_per_block
            total_fc2_tasks = actual_blocks * fc2_tasks_per_block
            total_all_tasks = total_rot_tasks + total_fc1_tasks + total_fc2_tasks
            if total_all_tasks < active_ctas:
                active_ctas = total_all_tasks

            if cta < active_ctas:
                participate = Int32(1)
                if tid == Int32(0):
                    rb_s = total_rot_tasks
                    if persistent_ctas < rb_s:
                        rb_s = persistent_ctas
                    rem1 = persistent_ctas - rb_s
                    fb1_s = total_fc1_tasks
                    if rem1 < fb1_s:
                        fb1_s = rem1
                    rem2 = rem1 - fb1_s
                    fb2_s = total_fc2_tasks
                    if rem2 < fb2_s:
                        fb2_s = rem2
                    st_shared_i32(smem_base + Int32(ctrl_off + 24), rb_s)
                    st_shared_i32(smem_base + Int32(ctrl_off + 28), fb1_s)
                    st_shared_i32(smem_base + Int32(ctrl_off + 32), fb2_s)
                    st_shared_i32(smem_base + Int32(ctrl_off + 36), Int32(1))
                    st_shared_i32(smem_base + Int32(ctrl_off + 40), active_ctas)

                rot_gate_base = get_ptr_as_int64(rotation_gate, Int64(0))
                rot_up_base = get_ptr_as_int64(rotation_up, Int64(0))
                fc1_base_ptr = get_ptr_as_int64(fc1, Int64(0))
                activated_base = get_ptr_as_int64(activated, Int64(0))
                fc2_base_ptr = get_ptr_as_int64(fc2, Int64(0))
                b_l2_policy = create_l2_evict_first_policy()

                phase = Int32(0)
                running = Int32(1)
                while running != Int32(0):
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        action_d = Int32(_ACT_EXIT)
                        arg0_d = Int32(0)
                        arg1_d = Int32(0)
                        arg2_d = Int32(0)
                        got_work = Int32(0)
                        t = Int32(0)
                        rot_base = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 24))
                        fc1_base = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 28))
                        fc2_base = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 32))
                        first_iter = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 36))
                        if first_iter != Int32(0):
                            if cta >= rot_base:
                                phase = Int32(1)
                            if cta >= rot_base + fc1_base:
                                phase = Int32(2)
                        cache = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 16))
                        while got_work == Int32(0):
                            if phase == Int32(0):
                                if first_iter != Int32(0):
                                    t = cta
                                    first_iter = Int32(0)
                                elif rot_base < total_rot_tasks:
                                    t = rot_base + _atomic_add_relaxed_gpu_i32(
                                        ws_base + Int64(_WS_ROT_CURSOR * 4), Int32(1)
                                    )
                                else:
                                    t = total_rot_tasks
                                if t < total_rot_tasks:
                                    if cutlass.const_expr(rot_splits == 1):
                                        rb_t = t
                                        chk_t = Int32(0)
                                    elif cutlass.const_expr(rot_splits == 4):
                                        rb_t = t >> Int32(2)
                                        chk_t = t & Int32(3)
                                    elif cutlass.const_expr(rot_splits == 8):
                                        rb_t = t >> Int32(3)
                                        chk_t = t & Int32(7)
                                    else:
                                        rb_t = t // Int32(rot_splits)
                                        chk_t = t - rb_t * Int32(rot_splits)
                                    if (cache & Int32(_CACHE_TAG_MASK)) != rb_t + Int32(1):
                                        ce = block_expert_ids[rb_t].to(Int32)
                                        v = (ce >= Int32(0) and ce < total_experts).to(Int32)
                                        if v != Int32(0):
                                            r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                                            if r0 < Int32(0) or r0 >= live_routes:
                                                v = Int32(0)
                                        cache = (rb_t + Int32(1)) | (v << Int32(_CACHE_VALID_SHIFT))
                                    valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                    if valid_blk != Int32(0):
                                        action_d = Int32(_ACT_ROT)
                                        arg0_d = rb_t
                                        arg1_d = chk_t
                                        got_work = Int32(1)
                                    else:
                                        _atomic_add_acq_rel_gpu_i32(
                                            ws_state_base + Int64(rb_t) * Int64(4),
                                            Int32(_ROT_DONE_STEP),
                                        )
                                else:
                                    phase = Int32(1)
                            elif phase == Int32(1):
                                if first_iter != Int32(0):
                                    t = cta - rot_base
                                    first_iter = Int32(0)
                                elif fc1_base < total_fc1_tasks:
                                    t = fc1_base + _atomic_add_relaxed_gpu_i32(
                                        ws_base + Int64(_WS_FC1_CURSOR * 4), Int32(1)
                                    )
                                else:
                                    t = total_fc1_tasks
                                if t < total_fc1_tasks:
                                    rb_t = t // fc1_tasks_per_block
                                    c_t = t - rb_t * fc1_tasks_per_block
                                    nt_t = c_t * fc1_chunk
                                    if (cache & Int32(_CACHE_TAG_MASK)) != rb_t + Int32(1):
                                        ce = block_expert_ids[rb_t].to(Int32)
                                        v = (ce >= Int32(0) and ce < total_experts).to(Int32)
                                        if v != Int32(0):
                                            r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                                            if r0 < Int32(0) or r0 >= live_routes:
                                                v = Int32(0)
                                        cache = (rb_t + Int32(1)) | (v << Int32(_CACHE_VALID_SHIFT))
                                    valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                    if valid_blk != Int32(0):
                                        rot_ready = ((cache & Int32(_CACHE_ROT_READY_BIT)) != Int32(0)).to(Int32)
                                        if rot_ready == Int32(0):
                                            st_val = _ld_global_acquire_gpu_i32(
                                                ws_state_base + Int64(rb_t) * Int64(4)
                                            )
                                            if (st_val & Int32(_ROT_MASK)) == Int32(rot_ready_val):
                                                rot_ready = Int32(1)
                                                cache = cache | Int32(_CACHE_ROT_READY_BIT)
                                        action_d = Int32(_ACT_FC1)
                                        arg0_d = rb_t
                                        arg1_d = nt_t
                                        arg2_d = rot_ready
                                        got_work = Int32(1)
                                    else:
                                        old_st = _atomic_add_acq_rel_gpu_i32(
                                            ws_state_base + Int64(rb_t) * Int64(4), Int32(1)
                                        )
                                        if (old_st & Int32(_FC1_CNT_MASK)) + Int32(1) == fc1_tasks_per_block:
                                            _atomic_add_acq_rel_gpu_i32(
                                                ws_state_base + Int64(rb_t) * Int64(4),
                                                Int32(_ACT_READY_BIT),
                                            )
                                else:
                                    phase = Int32(2)
                            else:
                                if first_iter != Int32(0):
                                    t = cta - rot_base - fc1_base
                                    first_iter = Int32(0)
                                elif fc2_base < total_fc2_tasks:
                                    t = fc2_base + _atomic_add_relaxed_gpu_i32(
                                        ws_base + Int64(_WS_FC2_CURSOR * 4), Int32(1)
                                    )
                                else:
                                    t = total_fc2_tasks
                                if t < total_fc2_tasks:
                                    rb_t = t // fc2_tasks_per_block
                                    c_t = t - rb_t * fc2_tasks_per_block
                                    nt_t = c_t * fc2_chunk
                                    if (cache & Int32(_CACHE_TAG_MASK)) != rb_t + Int32(1):
                                        ce = block_expert_ids[rb_t].to(Int32)
                                        v = (ce >= Int32(0) and ce < total_experts).to(Int32)
                                        if v != Int32(0):
                                            r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                                            if r0 < Int32(0) or r0 >= live_routes:
                                                v = Int32(0)
                                        cache = (rb_t + Int32(1)) | (v << Int32(_CACHE_VALID_SHIFT))
                                    valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                    if valid_blk != Int32(0):
                                        pdl_now = (t + persistent_ctas >= total_fc2_tasks).to(Int32)
                                        act_done = ((cache & Int32(_CACHE_ACT_READY_BIT)) != Int32(0)).to(Int32)
                                        if act_done == Int32(0):
                                            st_val = _ld_global_acquire_gpu_i32(
                                                ws_state_base + Int64(rb_t) * Int64(4)
                                            )
                                            if (st_val & Int32(_ACT_READY_BIT)) != Int32(0):
                                                act_done = Int32(1)
                                                cache = cache | Int32(_CACHE_ACT_READY_BIT)
                                        action_d = Int32(_ACT_FC2)
                                        arg0_d = rb_t
                                        arg1_d = nt_t
                                        arg2_d = act_done | (pdl_now << Int32(1))
                                        got_work = Int32(1)
                                else:
                                    action_d = Int32(_ACT_EXIT)
                                    got_work = Int32(1)
                        st_shared_i32(smem_base + Int32(ctrl_off + 36), first_iter)
                        st_shared_i32(smem_base + Int32(ctrl_off + 16), cache)
                        st_shared_i32(smem_base + Int32(ctrl_off + 0), action_d)
                        st_shared_i32(smem_base + Int32(ctrl_off + 4), arg0_d)
                        st_shared_i32(smem_base + Int32(ctrl_off + 8), arg1_d)
                        st_shared_i32(smem_base + Int32(ctrl_off + 12), arg2_d)
                    cute.arch.sync_threads()

                    action = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 0))
                    rb = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 4))
                    arg1 = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 8))
                    arg2 = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 12))

                    if action == Int32(_ACT_EXIT):
                        running = Int32(0)
                    elif action == Int32(_ACT_ROT):
                        combined_expert = block_expert_ids[rb].to(Int32)
                        r_lane = live_routes
                        if lane < Int32(8):
                            r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                        is_valid = (
                            lane < Int32(8)
                            and r_lane >= Int32(0)
                            and r_lane < live_routes
                        ).to(Int32)
                        valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                        route_lane = Int32(0)
                        if is_valid != Int32(0):
                            route_lane = r_lane
                        tok_lane = route_lane // Int32(self.top_k)

                        use_ef_rot = Int32(1)
                        if rb + Int32(1) < actual_blocks:
                            if block_expert_ids[rb + Int32(1)].to(Int32) == combined_expert:
                                use_ef_rot = Int32(0)

                        if cutlass.const_expr(rot_splits == 1):
                            blk_start = Int32(0)
                            blk_end = Int32(rot_nblk)
                        else:
                            blk_start = arg1 * Int32(blks_per_chunk)
                            blk_end = blk_start + Int32(blks_per_chunk)
                            if blk_end > Int32(rot_nblk):
                                blk_end = Int32(rot_nblk)

                        sg0 = _lane_bit_sign_f32(lane, Int32(1))
                        sg1 = _lane_bit_sign_f32(lane, Int32(2))
                        sg2 = _lane_bit_sign_f32(lane, Int32(4))
                        sg3 = _lane_bit_sign_f32(lane, Int32(8))
                        sg4 = _lane_bit_sign_f32(lane, Int32(16))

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
                                    get_ptr_as_int64(gate_suh, s_off), b_l2_policy
                                )
                                uw0, uw1 = _ld_global_nc_v2_u32_l2hint(
                                    get_ptr_as_int64(up_suh, s_off), b_l2_policy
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
                                    self.driver._had128_quad_pair_branchless(
                                        gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3,
                                        sg0, sg1, sg2, sg3, sg4,
                                    )
                                )
                                st_global_v2_u32(
                                    rot_gate_base + out_off * Int64(2),
                                    pack_f32x2_to_f16x2(gh0, gh1),
                                    pack_f32x2_to_f16x2(gh2, gh3),
                                )
                                st_global_v2_u32(
                                    rot_up_base + out_off * Int64(2),
                                    pack_f32x2_to_f16x2(uh0, uh1),
                                    pack_f32x2_to_f16x2(uh2, uh3),
                                )
                                r_idx += Int32(1)
                            blk += Int32(self.persistent_warps)

                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            _atomic_add_acq_rel_gpu_i32(
                                ws_state_base + Int64(rb) * Int64(4),
                                Int32(_ROT_DONE_STEP),
                            )
                    else:
                        # Unified FC1 / FC2 pipelined chunk body.
                        is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                        if is_fc1_rt == Int32(0):
                            if (arg2 & Int32(2)) != Int32(0) and pdl_signaled == Int32(0):
                                cute.arch.griddepcontrol_launch_dependents()
                                pdl_signaled = Int32(1)
                        output_n_tile = arg1
                        combined_expert = block_expert_ids[rb].to(Int32)

                        descriptor_row = Int32(2)
                        proj = Int32(0)
                        local_n_tile = output_n_tile
                        if is_fc1_rt != Int32(0):
                            if output_n_tile >= Int32(fc1_half_tiles):
                                descriptor_row = Int32(1)
                                proj = Int32(1)
                                local_n_tile = output_n_tile - Int32(fc1_half_tiles)
                            else:
                                descriptor_row = Int32(0)

                        r_lane = live_routes
                        if lane < Int32(8):
                            r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                        is_valid = (
                            lane < Int32(8)
                            and r_lane >= Int32(0)
                            and r_lane < live_routes
                        ).to(Int32)
                        valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                        route_lane = Int32(0)
                        if is_valid != Int32(0):
                            route_lane = r_lane

                        descriptor = descriptor_map[
                            Int64(descriptor_row) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int32)

                        if valid_rows > Int32(0) and descriptor >= Int32(0):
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
                                use_evict_first = Int32(1)
                                if rb + Int32(1) < actual_blocks:
                                    if block_expert_ids[rb + Int32(1)].to(Int32) == combined_expert:
                                        use_evict_first = Int32(0)

                                a_tensor_base = activated_base
                                a_stride_bytes = Int32(self.intermediate_size * 2)
                                c_tensor_base = fc2_base_ptr
                                c_stride_elem = Int32(self.hidden_size)
                                k_slabs = Int32(self.intermediate_size // 128)
                                n_chunk = fc2_chunk
                                wait_dep = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                                dep_mask = Int32(_ACT_READY_BIT)
                                dep_val = Int32(_ACT_READY_BIT)
                                if is_fc1_rt != Int32(0):
                                    a_tensor_base = rot_gate_base
                                    if proj != Int32(0):
                                        a_tensor_base = rot_up_base
                                    a_stride_bytes = Int32(self.hidden_size * 2)
                                    c_tensor_base = fc1_base_ptr
                                    c_stride_elem = Int32(2 * self.intermediate_size)
                                    k_slabs = Int32(self.hidden_size // 128)
                                    n_chunk = fc1_chunk
                                    wait_dep = (arg2 == Int32(0)).to(Int32)
                                    dep_mask = Int32(_ROT_MASK)
                                    dep_val = Int32(rot_ready_val)

                                cta_n_blocks = tile_n // 16
                                ws_state_addr = ws_state_base + Int64(rb) * Int64(4)

                                if is_t0:
                                    bits0 = self.tier0.trellis_bits
                                    tile_u32_0 = 8 * bits0
                                    unit_f32 = cutlass.Float32(0.0 if self.t0_fitq_unit is None else self.t0_fitq_unit)
                                    b_base_0 = Int64(0)
                                    row_scales_addr = Int64(0)
                                    b_k16_stride_0 = Int64(0)
                                    b_tile_base_0 = Int64(0)
                                    if is_fc1_rt != Int32(0):
                                        b_base_0 = get_ptr_as_int64(t0_w13, Int64(0))
                                        rs_plane = Int64(tier0_gate_experts) * Int64(self.intermediate_size)
                                        rs_idx = (
                                            Int64(proj) * rs_plane
                                            + Int64(local_expert) * Int64(self.intermediate_size)
                                            + Int64(local_n_tile) * Int64(tile_n)
                                        )
                                        row_scales_addr = get_ptr_as_int64(t0_w13_global, Int64(0)) + rs_idx * Int64(2)
                                        half_n16 = self.intermediate_size // 16
                                        proj_expert_u32 = (self.hidden_size // 16) * half_n16 * tile_u32_0
                                        b_k16_stride_0 = Int64(half_n16 * tile_u32_0)
                                        plane_u32 = Int64(tier0_gate_experts) * Int64(proj_expert_u32)
                                        b_tile_base_0 = (
                                            Int64(proj) * plane_u32
                                            + Int64(local_expert) * Int64(proj_expert_u32)
                                            + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32_0)
                                        )
                                    else:
                                        b_base_0 = get_ptr_as_int64(t0_w2, Int64(0))
                                        rs_idx = (
                                            Int64(local_expert) * Int64(self.hidden_size)
                                            + Int64(output_n_tile) * Int64(tile_n)
                                        )
                                        row_scales_addr = get_ptr_as_int64(t0_w2_global, Int64(0)) + rs_idx * Int64(2)
                                        n16 = self.hidden_size // 16
                                        expert_u32 = (self.intermediate_size // 16) * n16 * tile_u32_0
                                        b_k16_stride_0 = Int64(n16 * tile_u32_0)
                                        b_tile_base_0 = (
                                            Int64(local_expert) * Int64(expert_u32)
                                            + Int64(output_n_tile) * Int64(cta_n_blocks * tile_u32_0)
                                        )
                                    if cutlass.const_expr(self.t0_fitq_unit is None):
                                        # The table's runtime unit / 2 (four bytes before its first row).
                                        unit_table = get_ptr_as_int64(t0_w2_global, Int64(0))
                                        if is_fc1_rt != Int32(0):
                                            unit_table = get_ptr_as_int64(t0_w13_global, Int64(0))
                                        unit_f32 = ld_global_nc_f32(unit_table - Int64(4))
                                    self._run_gemm_chunk_persistent(
                                        bits0, self.ring0[0], a_slab_bytes, self.ring0[1],
                                        a_off, fold_off, zero16_off,
                                        a_stride_bytes, c_tensor_base, c_stride_elem,
                                        unit_f32, output_n_tile, n_chunk,
                                        a_tensor_base, b_base_0, b_tile_base_0, b_k16_stride_0,
                                        k_slabs, route_lane, valid_rows, smem_base,
                                        tid, warp_row, w_n, lane,
                                        use_evict_first, b_l2_policy,
                                        wait_dep, ws_state_addr, dep_mask, dep_val,
                                        row_scales_addr,
                                    )
                                else:
                                    bits1 = self.tier1.trellis_bits
                                    tile_u32_1 = 8 * bits1
                                    unit_f32 = cutlass.Float32(0.0 if self.t1_fitq_unit is None else self.t1_fitq_unit)
                                    b_base_1 = Int64(0)
                                    row_scales_addr = Int64(0)
                                    b_k16_stride_1 = Int64(0)
                                    b_tile_base_1 = Int64(0)
                                    if is_fc1_rt != Int32(0):
                                        b_base_1 = get_ptr_as_int64(t1_w13, Int64(0))
                                        rs_plane = Int64(tier1_gate_experts) * Int64(self.intermediate_size)
                                        rs_idx = (
                                            Int64(proj) * rs_plane
                                            + Int64(local_expert) * Int64(self.intermediate_size)
                                            + Int64(local_n_tile) * Int64(tile_n)
                                        )
                                        row_scales_addr = get_ptr_as_int64(t1_w13_global, Int64(0)) + rs_idx * Int64(2)
                                        half_n16 = self.intermediate_size // 16
                                        proj_expert_u32 = (self.hidden_size // 16) * half_n16 * tile_u32_1
                                        b_k16_stride_1 = Int64(half_n16 * tile_u32_1)
                                        plane_u32 = Int64(tier1_gate_experts) * Int64(proj_expert_u32)
                                        b_tile_base_1 = (
                                            Int64(proj) * plane_u32
                                            + Int64(local_expert) * Int64(proj_expert_u32)
                                            + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32_1)
                                        )
                                    else:
                                        b_base_1 = get_ptr_as_int64(t1_w2, Int64(0))
                                        rs_idx = (
                                            Int64(local_expert) * Int64(self.hidden_size)
                                            + Int64(output_n_tile) * Int64(tile_n)
                                        )
                                        row_scales_addr = get_ptr_as_int64(t1_w2_global, Int64(0)) + rs_idx * Int64(2)
                                        n16 = self.hidden_size // 16
                                        expert_u32 = (self.intermediate_size // 16) * n16 * tile_u32_1
                                        b_k16_stride_1 = Int64(n16 * tile_u32_1)
                                        b_tile_base_1 = (
                                            Int64(local_expert) * Int64(expert_u32)
                                            + Int64(output_n_tile) * Int64(cta_n_blocks * tile_u32_1)
                                        )
                                    if cutlass.const_expr(self.t1_fitq_unit is None):
                                        # The table's runtime unit / 2 (four bytes before its first row).
                                        unit_table = get_ptr_as_int64(t1_w2_global, Int64(0))
                                        if is_fc1_rt != Int32(0):
                                            unit_table = get_ptr_as_int64(t1_w13_global, Int64(0))
                                        unit_f32 = ld_global_nc_f32(unit_table - Int64(4))
                                    self._run_gemm_chunk_persistent(
                                        bits1, self.ring1[0], a_slab_bytes, self.ring1[1],
                                        a_off, fold_off, zero16_off,
                                        a_stride_bytes, c_tensor_base, c_stride_elem,
                                        unit_f32, output_n_tile, n_chunk,
                                        a_tensor_base, b_base_1, b_tile_base_1, b_k16_stride_1,
                                        k_slabs, route_lane, valid_rows, smem_base,
                                        tid, warp_row, w_n, lane,
                                        use_evict_first, b_l2_policy,
                                        wait_dep, ws_state_addr, dep_mask, dep_val,
                                        row_scales_addr,
                                    )

                        if is_fc1_rt != Int32(0):
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                old_st = _atomic_add_acq_rel_gpu_i32(
                                    ws_state_base + Int64(rb) * Int64(4), Int32(1)
                                )
                                is_last = (
                                    (old_st & Int32(_FC1_CNT_MASK)) + Int32(1) == fc1_tasks_per_block
                                ).to(Int32)
                                st_shared_i32(smem_base + Int32(ctrl_off + 20), is_last)
                            cute.arch.sync_threads()
                            if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 20)) != Int32(0):
                                if valid_rows > Int32(0):
                                    self._run_fused_act_block(
                                        fc1_base_ptr,
                                        activated_base,
                                        intermediate_rotations,
                                        combined_expert,
                                        route_lane,
                                        valid_rows,
                                        warp_id,
                                        lane,
                                        self.persistent_warps,
                                    )
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb) * Int64(4),
                                        Int32(_ACT_READY_BIT),
                                    )

        if pdl_signaled == Int32(0):
            cute.arch.griddepcontrol_launch_dependents()

        # Unique last-exiting active CTA resets workspace for CUDA graph replay.
        if participate != Int32(0):
            cute.arch.sync_threads()
            if tid == Int32(0):
                old_exit = _atomic_add_acq_rel_gpu_i32(
                    ws_base + Int64(_WS_EXIT_COUNT * 4), Int32(1)
                )
                act_c = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 40))
                st_shared_i32(
                    smem_base + Int32(ctrl_off + 20),
                    (old_exit + Int32(1) == act_c).to(Int32),
                )
            cute.arch.sync_threads()
            if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 20)) != Int32(0):
                total_reset = Int32(_WS_HEADER) + actual_blocks
                idx = tid
                while idx < total_reset:
                    _st_global_relaxed_gpu_i32(ws_base + Int64(idx) * Int64(4), Int32(0))
                    idx += Int32(self.persistent_threads)

    # ------------------------------------------------------------------
    # Multi-kernel PDL fallback (only if workspace_sms is tiny vs max_m_blocks)
    # ------------------------------------------------------------------

    @cute.jit
    def _fallback_gemm_tile_body(
        self,
        is_fc1: cutlass.Constexpr[bool],
        a_gate: cute.Tensor,
        a_up: cute.Tensor,
        t0_b: cute.Tensor,
        t0_global: cute.Tensor,
        t1_b: cute.Tensor,
        t1_global: cute.Tensor,
        c_flat: cute.Tensor,
        activated: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_bound0: Int32,
        tier1_bound0: Int32,
        tier0_bound1: Int32,
        tier1_bound1: Int32,
        active_m: Int32,
        do_fused_act: Int32,
    ):
        tile_n = self.fallback_tile_n  # 128
        stages = self.fallback_stages  # 4
        n_frags = 4 if self.chains == 2 else 8
        b_stage_bytes, a_off, fold_off, smem_words = _syav_nonpersistent_smem_layout(
            tile_n, self.max_bits, stages, self.chains
        )

        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        output_n_tile = Int32(bidx)
        rb = Int32(bidy)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        if cutlass.const_expr(self.chains == 2):
            w_n = warp_id & Int32(1)
            warp_row = warp_id >> Int32(1)
        else:
            w_n = Int32(0)
            warp_row = warp_id

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, smem_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        pdl_signaled = Int32(0)

        actual_blocks = packed_route_count[Int32(0)].to(Int32) >> Int32(3)
        if rb < actual_blocks:
            total_experts = tier0_num_experts + tier1_num_experts
            combined_expert = block_expert_ids[rb].to(Int32)
            if combined_expert >= Int32(0) and combined_expert < total_experts:
                descriptor_row = Int32(2)
                proj = Int32(0)
                local_n_tile = output_n_tile
                if cutlass.const_expr(is_fc1):
                    fc1_half_tiles = self.intermediate_size // tile_n
                    if output_n_tile >= Int32(fc1_half_tiles):
                        descriptor_row = Int32(1)
                        proj = Int32(1)
                        local_n_tile = output_n_tile - Int32(fc1_half_tiles)
                    else:
                        descriptor_row = Int32(0)

                live_routes = active_m * Int32(self.top_k)
                r_lane = live_routes
                if lane < Int32(8):
                    r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                is_valid = (
                    lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes
                ).to(Int32)
                valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                route_lane = Int32(0)
                if is_valid != Int32(0):
                    route_lane = r_lane

                if valid_rows > Int32(0):
                    descriptor = descriptor_map[
                        Int64(descriptor_row) * Int64(total_experts) + Int64(combined_expert)
                    ].to(Int32)

                    if descriptor >= Int32(0):
                        tier = descriptor >> Int32(self.descriptor_bits)
                        local_expert = descriptor & Int32((1 << self.descriptor_bits) - 1)
                        t0_lim = tier0_bound0
                        t1_lim = tier1_bound0
                        if cutlass.const_expr(is_fc1):
                            if proj != Int32(0):
                                t0_lim = tier0_bound1
                                t1_lim = tier1_bound1
                        is_t0 = tier == Int32(0) and local_expert < t0_lim
                        is_t1 = tier == Int32(1) and local_expert < t1_lim

                        if is_t0 or is_t1:
                            if tid == Int32(0):
                                st_shared_v4_u32(
                                    smem_base + Int32(fold_off),
                                    Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                                )
                            use_evict_first = Int32(1)
                            if rb + Int32(1) < actual_blocks:
                                if block_expert_ids[rb + Int32(1)].to(Int32) == combined_expert:
                                    use_evict_first = Int32(0)
                            b_l2_policy = create_l2_evict_first_policy()

                            a_tensor_base = get_ptr_as_int64(a_gate, Int64(0))
                            if cutlass.const_expr(is_fc1):
                                if proj != Int32(0):
                                    a_tensor_base = get_ptr_as_int64(a_up, Int64(0))
                            a_stride_bytes = Int32(
                                self.hidden_size * 2 if is_fc1 else self.intermediate_size * 2
                            )
                            c_stride_elem = Int32(
                                2 * self.intermediate_size if is_fc1 else self.hidden_size
                            )
                            c_tensor_base = get_ptr_as_int64(c_flat, Int64(0))
                            k_slabs = Int32(
                                self.hidden_size // 128 if is_fc1 else self.intermediate_size // 128
                            )

                            acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
                            zacc = None
                            if cutlass.const_expr(not self.centered):
                                zacc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(2)]
                            for idx in cutlass.range_constexpr(4 * n_frags):
                                acc[idx].fill(0.0)
                            if cutlass.const_expr(not self.centered):
                                zacc[0].fill(0.0)
                                zacc[1].fill(0.0)

                            cta_n_blocks = tile_n // 16  # 8
                            unit_f32 = cutlass.Float32(0.0 if self.t0_fitq_unit is None else self.t0_fitq_unit)
                            row_scales_addr = Int64(0)

                            for t_idx in cutlass.range_constexpr(2):
                                take = is_t0 if cutlass.const_expr(t_idx == 0) else (not is_t0)
                                if take:
                                    bits_t = (
                                        self.tier0.trellis_bits
                                        if cutlass.const_expr(t_idx == 0)
                                        else self.tier1.trellis_bits
                                    )
                                    t_b = t0_b if cutlass.const_expr(t_idx == 0) else t1_b
                                    t_g = t0_global if cutlass.const_expr(t_idx == 0) else t1_global
                                    gate_cnt = tier0_bound0 if cutlass.const_expr(t_idx == 0) else tier1_bound0
                                    if cutlass.const_expr(self.centered and bits_t != 4):
                                        unit_f32 = ld_global_nc_f32(get_ptr_as_int64(t_g, Int64(0)) - Int64(4))
                                    else:
                                        unit_f32 = cutlass.Float32(
                                            self.t0_fitq_unit
                                            if cutlass.const_expr(t_idx == 0)
                                            else self.t1_fitq_unit
                                        )
                                    tile_u32 = 8 * bits_t
                                    if cutlass.const_expr(is_fc1):
                                        rs_plane = Int64(gate_cnt) * Int64(self.intermediate_size)
                                        rs_idx = (
                                            Int64(proj) * rs_plane
                                            + Int64(local_expert) * Int64(self.intermediate_size)
                                            + Int64(local_n_tile) * Int64(tile_n)
                                        )
                                        half_n16 = self.intermediate_size // 16
                                        proj_expert_u32 = (self.hidden_size // 16) * half_n16 * tile_u32
                                        b_k16_stride = Int64(half_n16 * tile_u32)
                                        plane_u32 = Int64(gate_cnt) * Int64(proj_expert_u32)
                                        b_tile_base = (
                                            Int64(proj) * plane_u32
                                            + Int64(local_expert) * Int64(proj_expert_u32)
                                            + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32)
                                        )
                                    else:
                                        rs_idx = (
                                            Int64(local_expert) * Int64(self.hidden_size)
                                            + Int64(output_n_tile) * Int64(tile_n)
                                        )
                                        n16 = self.hidden_size // 16
                                        expert_u32 = (self.intermediate_size // 16) * n16 * tile_u32
                                        b_k16_stride = Int64(n16 * tile_u32)
                                        b_tile_base = (
                                            Int64(local_expert) * Int64(expert_u32)
                                            + Int64(output_n_tile) * Int64(cta_n_blocks * tile_u32)
                                        )
                                    row_scales_addr = get_ptr_as_int64(t_g, Int64(0)) + rs_idx * Int64(2)
                                    b_tensor_base = get_ptr_as_int64(t_b, Int64(0))
                                    b_slab_step_bytes = Int64(8) * b_k16_stride * Int64(4)
                                    b2_iter_step_bytes = Int64(0)
                                    b3_off0 = Int64(0)
                                    b3_off1 = Int64(0)
                                    b3_off2 = Int64(0)
                                    if cutlass.const_expr(bits_t != 3):
                                        chunk_shift = 5 if bits_t == 2 else 6
                                        k16_0 = tid >> Int32(chunk_shift)
                                        in_k16_0 = tid & Int32((1 << chunk_shift) - 1)
                                        b2_iter_step_bytes = Int64(16 if bits_t == 2 else 8) * b_k16_stride
                                        b_base_addr = b_tensor_base + (
                                            b_tile_base
                                            + Int64(k16_0) * b_k16_stride
                                            + Int64(in_k16_0 * 4)
                                        ) * Int64(4)
                                    else:
                                        b_base_addr = b_tensor_base + b_tile_base * Int64(4)
                                        k16_0 = tid // Int32(48)
                                        in_k16_0 = tid - k16_0 * Int32(48)
                                        b3_off0 = (Int64(k16_0) * b_k16_stride + Int64(in_k16_0 * 4)) * Int64(4)
                                        c1 = tid + Int32(128)
                                        k16_1 = c1 // Int32(48)
                                        in_k16_1 = c1 - k16_1 * Int32(48)
                                        b3_off1 = (Int64(k16_1) * b_k16_stride + Int64(in_k16_1 * 4)) * Int64(4)
                                        c2 = tid + Int32(256)
                                        k16_2 = c2 // Int32(48)
                                        in_k16_2 = c2 - k16_2 * Int32(48)
                                        b3_off2 = (Int64(k16_2) * b_k16_stride + Int64(in_k16_2 * 4)) * Int64(4)

                                    kind = self.kind_by_bits[int(bits_t)]
                                    qc = None
                                    if cutlass.const_expr(kind == FITQ_T4):
                                        w0_b = (lane & Int32(30)) * Int32(4)
                                        w1_b = w0_b
                                        w2_b = None
                                    elif cutlass.const_expr(self.centered):
                                        wp, wc, wf = fitq_q_lane_words(lane, kind)
                                        w0_b = wp * Int32(4)
                                        w1_b = wc * Int32(4)
                                        w2_b = None if wf is None else wf * Int32(4)
                                        qc = fitq_q_lane_consts(lane, kind)
                                    else:
                                        w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
                                        w0_b = w0 * Int32(4)
                                        w1_b = w1 * Int32(4)
                                        w2_b = w2 * Int32(4)
                                        k0, k1 = fitq_syav_lane_keys(lane)

                                    a_base = smem_base + Int32(a_off)
                                    zero16_addr = smem_base + Int32(fold_off)
                                    l16 = lane & Int32(15)
                                    r_ldm = l16 & Int32(7)
                                    c0_ldm = l16 >> Int32(3)
                                    k_base = (warp_row << Int32(2)) + c0_ldm
                                    a_rd_base0 = zero16_addr
                                    a_rd_base1 = zero16_addr
                                    a_stage_stride = Int32(0)
                                    a_sub_stride = Int32(0)
                                    if r_ldm < valid_rows:
                                        a_rd_base0 = a_base + (((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4))
                                        a_rd_base1 = a_base + (((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4))
                                        a_stage_stride = Int32(_A_SLAB_BYTES_FULL)
                                        a_sub_stride = Int32(128)

                                    row0 = tid >> Int32(4)
                                    c0_a = tid & Int32(15)
                                    route0 = cute.arch.shuffle_sync(route_lane, row0)
                                    a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
                                    a_valid0 = (row0 < valid_rows).to(Int32)
                                    a_row_base0 = (
                                        a_tensor_base
                                        + Int64(route0) * Int64(a_stride_bytes)
                                        + Int64(c0_a << Int32(4))
                                    )

                                    # PDL prologue: prefetch B0..B2, wait on prior kernel, then fetch A0..A2.
                                    self._fetch_b_slab_syav_n128(
                                        bits_t, smem_base, b_base_addr, b2_iter_step_bytes,
                                        b3_off0, b3_off1, b3_off2, tid, lane, use_evict_first, b_l2_policy,
                                    )
                                    if k_slabs > Int32(1):
                                        self._fetch_b_slab_syav_n128(
                                            bits_t, smem_base + Int32(b_stage_bytes),
                                            b_base_addr + b_slab_step_bytes, b2_iter_step_bytes,
                                            b3_off0, b3_off1, b3_off2, tid, lane, use_evict_first, b_l2_policy,
                                        )
                                    if k_slabs > Int32(2):
                                        self._fetch_b_slab_syav_n128(
                                            bits_t, smem_base + Int32(2 * b_stage_bytes),
                                            b_base_addr + Int64(2) * b_slab_step_bytes, b2_iter_step_bytes,
                                            b3_off0, b3_off1, b3_off2, tid, lane, use_evict_first, b_l2_policy,
                                        )
                                    cute.arch.cp_async_commit_group()
                                    cute.arch.griddepcontrol_wait()
                                    cute.arch.griddepcontrol_launch_dependents()
                                    pdl_signaled = Int32(1)

                                    self._fetch_a_prerot_slab(a_base, a_row_base0, a_swz_off0, a_valid0, Int32(0))
                                    cute.arch.cp_async_commit_group()
                                    if k_slabs > Int32(1):
                                        self._fetch_a_prerot_slab(
                                            a_base + Int32(_A_SLAB_BYTES_FULL),
                                            a_row_base0, a_swz_off0, a_valid0, Int32(1),
                                        )
                                        cute.arch.cp_async_commit_group()
                                        if k_slabs > Int32(2):
                                            self._fetch_a_prerot_slab(
                                                a_base + Int32(2 * _A_SLAB_BYTES_FULL),
                                                a_row_base0, a_swz_off0, a_valid0, Int32(2),
                                            )
                                            cute.arch.cp_async_commit_group()
                                            cute.arch.cp_async_wait_group(2)
                                        else:
                                            cute.arch.cp_async_wait_group(1)
                                    else:
                                        cute.arch.cp_async_wait_group(0)
                                    cute.arch.sync_threads()

                                    stage = Int32(0)
                                    s = Int32(0)
                                    while s < k_slabs:
                                        wr_stage = (stage + Int32(3)) & Int32(3)
                                        next3 = s + Int32(3)
                                        if next3 < k_slabs:
                                            self._fetch_b_slab_syav_n128(
                                                bits_t,
                                                smem_base + wr_stage * Int32(b_stage_bytes),
                                                b_base_addr + Int64(next3) * b_slab_step_bytes,
                                                b2_iter_step_bytes,
                                                b3_off0, b3_off1, b3_off2,
                                                tid, lane, use_evict_first, b_l2_policy,
                                            )
                                            self._fetch_a_prerot_slab(
                                                a_base + wr_stage * Int32(_A_SLAB_BYTES_FULL),
                                                a_row_base0, a_swz_off0, a_valid0, next3,
                                            )
                                            cute.arch.cp_async_commit_group()

                                        a_stage_off = stage * a_stage_stride
                                        if cutlass.const_expr(self.centered):
                                            _consume_slab_centered(
                                                kind, bits_t, tile_n, n_frags, self.chains,
                                                smem_base + stage * Int32(b_stage_bytes),
                                                a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                                                a_sub_stride, warp_row, w_n,
                                                w0_b, w1_b, w2_b, qc, acc,
                                            )
                                        else:
                                            _consume_slab_syav(
                                                bits_t, tile_n, n_frags, self.chains,
                                                smem_base + stage * Int32(b_stage_bytes),
                                                a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                                                a_sub_stride, warp_row, w_n,
                                                w0_b, w1_b, w2_b, o0, o1, cross, k0, k1,
                                                acc, zacc,
                                            )
                                        if next3 < k_slabs:
                                            cute.arch.cp_async_wait_group(2)
                                            cute.arch.sync_threads()
                                        elif s + Int32(2) < k_slabs:
                                            cute.arch.cp_async_wait_group(1)
                                            cute.arch.sync_threads()
                                        elif s + Int32(1) < k_slabs:
                                            cute.arch.cp_async_wait_group(0)
                                            cute.arch.sync_threads()
                                        stage = (stage + Int32(1)) & Int32(3)
                                        s += Int32(1)

                            # Wait before overwriting zero16 (aliased at fold_off).
                            cute.arch.sync_threads()
                            self._epilogue_store_fallback_n128(
                                fold_off,
                                c_tensor_base,
                                c_stride_elem,
                                acc,
                                zacc,
                                unit_f32,
                                output_n_tile,
                                route_lane,
                                valid_rows,
                                smem_base,
                                tid,
                                warp_row,
                                w_n,
                                lane,
                                row_scales_addr,
                            )

                if cutlass.const_expr(is_fc1):
                    if do_fused_act != Int32(0):
                        cute.arch.sync_threads()
                        expected_tiles = Int32((2 * self.intermediate_size) // tile_n)
                        if tid == Int32(0):
                            ws_addr = get_ptr_as_int64(workspace, Int64(rb))
                            old = _atomic_add_acq_rel_gpu_i32(ws_addr, Int32(1))
                            done = (old + Int32(1) == expected_tiles).to(Int32)
                            if done != Int32(0):
                                _st_global_relaxed_gpu_i32(ws_addr, Int32(0))
                            st_shared_i32(smem_base, done)
                        cute.arch.sync_threads()
                        if ld_shared_i32_relaxed(smem_base) != Int32(0):
                            self._run_fused_act_block(
                                get_ptr_as_int64(c_flat, Int64(0)),
                                get_ptr_as_int64(activated, Int64(0)),
                                intermediate_rotations,
                                combined_expert,
                                route_lane,
                                valid_rows,
                                warp_id,
                                lane,
                                self.fc1_fallback_warps,
                            )

        if pdl_signaled == Int32(0):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _epilogue_store_fallback_n128(
        self,
        fold_off: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc,
        zacc,
        unit_f32: cutlass.Float32,
        output_n_tile: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        row_scales_addr: Int64,
    ):
        tile_n = 128
        n_frags = 4 if self.chains == 2 else 8
        fold_base = smem_base + Int32(fold_off)
        out_base = smem_base
        out_stride_elem = tile_n + 8

        if cutlass.const_expr(zacc is not None):
            z0 = zacc[0][0]
            z1 = zacc[1][0]
            for jj in cutlass.range_constexpr(n_frags):
                acc[jj * 4 + 0][0] = acc[jj * 4 + 0][0] + z0
                acc[jj * 4 + 1][0] = acc[jj * 4 + 1][0] + z1
                acc[jj * 4 + 2][0] = acc[jj * 4 + 2][0] + z0
                acc[jj * 4 + 3][0] = acc[jj * 4 + 3][0] + z1

        row0 = (lane & Int32(3)) << Int32(1)
        row1 = row0 + Int32(1)
        odd_col = (lane & Int32(4)) != Int32(0)

        if cutlass.const_expr(self.chains == 2):
            if warp_row == Int32(1):
                for jj in cutlass.range_constexpr(4):
                    f_addr = fold_base + ((w_n * Int32(4) + Int32(jj)) * Int32(32) + lane) * Int32(16)
                    st_shared_v4_f32(
                        f_addr,
                        acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    )
            cute.arch.sync_threads()

            if warp_row == Int32(0):
                col_base = w_n * Int32(64) + (lane >> Int32(2))
                for jj in cutlass.range_constexpr(4):
                    f_addr = fold_base + ((w_n * Int32(4) + Int32(jj)) * Int32(32) + lane) * Int32(16)
                    f0, f1, f2, f3 = ld_shared_v4_f32(f_addr)
                    col_lo = col_base + Int32(jj * 16)
                    col_hi = col_lo + Int32(8)
                    s0_lo, s1_lo = f16x2_to_f32x2(
                        ld_global_nc_u32(row_scales_addr + (col_lo & Int32(-2)).to(Int64) * Int64(2))
                    )
                    sc_lo = cutlass.select_(odd_col, s1_lo, s0_lo) * unit_f32
                    s0_hi, s1_hi = f16x2_to_f32x2(
                        ld_global_nc_u32(row_scales_addr + (col_hi & Int32(-2)).to(Int64) * Int64(2))
                    )
                    sc_hi = cutlass.select_(odd_col, s1_hi, s0_hi) * unit_f32
                    st_shared_f16_from_f32(
                        out_base + (row0 * Int32(out_stride_elem) + col_lo) * Int32(2),
                        (acc[jj * 4 + 0][0] + f0) * sc_lo,
                    )
                    st_shared_f16_from_f32(
                        out_base + (row1 * Int32(out_stride_elem) + col_lo) * Int32(2),
                        (acc[jj * 4 + 1][0] + f1) * sc_lo,
                    )
                    st_shared_f16_from_f32(
                        out_base + (row0 * Int32(out_stride_elem) + col_hi) * Int32(2),
                        (acc[jj * 4 + 2][0] + f2) * sc_hi,
                    )
                    st_shared_f16_from_f32(
                        out_base + (row1 * Int32(out_stride_elem) + col_hi) * Int32(2),
                        (acc[jj * 4 + 3][0] + f3) * sc_hi,
                    )
            cute.arch.sync_threads()
        else:
            # 4-chain n128 fallback: 4 passes of 2 frags each into 2048 B fold_base,
            # writing transposed FP16 directly to out_base (smem_base).
            for p in cutlass.range_constexpr(4):
                jj0 = 2 * p
                jj1 = 2 * p + 1
                if warp_row == Int32(2):
                    st_shared_v4_f32(
                        fold_base + lane * Int32(16),
                        acc[jj0 * 4 + 0][0], acc[jj0 * 4 + 1][0],
                        acc[jj0 * 4 + 2][0], acc[jj0 * 4 + 3][0],
                    )
                    st_shared_v4_f32(
                        fold_base + Int32(512) + lane * Int32(16),
                        acc[jj1 * 4 + 0][0], acc[jj1 * 4 + 1][0],
                        acc[jj1 * 4 + 2][0], acc[jj1 * 4 + 3][0],
                    )
                if warp_row == Int32(3):
                    st_shared_v4_f32(
                        fold_base + Int32(1024) + lane * Int32(16),
                        acc[jj0 * 4 + 0][0], acc[jj0 * 4 + 1][0],
                        acc[jj0 * 4 + 2][0], acc[jj0 * 4 + 3][0],
                    )
                    st_shared_v4_f32(
                        fold_base + Int32(1536) + lane * Int32(16),
                        acc[jj1 * 4 + 0][0], acc[jj1 * 4 + 1][0],
                        acc[jj1 * 4 + 2][0], acc[jj1 * 4 + 3][0],
                    )
                cute.arch.sync_threads()
                if warp_row == Int32(1):
                    w0_0, w0_1, w0_2, w0_3 = ld_shared_v4_f32(fold_base + lane * Int32(16))
                    r0_0, r0_1, r0_2, r0_3 = ld_shared_v4_f32(fold_base + Int32(1024) + lane * Int32(16))
                    st_shared_v4_f32(
                        fold_base + lane * Int32(16),
                        (acc[jj0 * 4 + 0][0] + r0_0) + w0_0,
                        (acc[jj0 * 4 + 1][0] + r0_1) + w0_1,
                        (acc[jj0 * 4 + 2][0] + r0_2) + w0_2,
                        (acc[jj0 * 4 + 3][0] + r0_3) + w0_3,
                    )
                    w1_0, w1_1, w1_2, w1_3 = ld_shared_v4_f32(fold_base + Int32(512) + lane * Int32(16))
                    r1_0, r1_1, r1_2, r1_3 = ld_shared_v4_f32(fold_base + Int32(1536) + lane * Int32(16))
                    st_shared_v4_f32(
                        fold_base + Int32(512) + lane * Int32(16),
                        (acc[jj1 * 4 + 0][0] + r1_0) + w1_0,
                        (acc[jj1 * 4 + 1][0] + r1_1) + w1_1,
                        (acc[jj1 * 4 + 2][0] + r1_2) + w1_2,
                        (acc[jj1 * 4 + 3][0] + r1_3) + w1_3,
                    )
                cute.arch.sync_threads()
                if warp_row == Int32(0):
                    for sub_j in cutlass.range_constexpr(2):
                        jj = jj0 + sub_j
                        f0, f1, f2, f3 = ld_shared_v4_f32(
                            fold_base + Int32(sub_j * 512) + lane * Int32(16)
                        )
                        col_lo = Int32(jj * 16) + (lane >> Int32(2))
                        col_hi = col_lo + Int32(8)
                        s0_lo, s1_lo = f16x2_to_f32x2(
                            ld_global_nc_u32(row_scales_addr + (col_lo & Int32(-2)).to(Int64) * Int64(2))
                        )
                        sc_lo = cutlass.select_(odd_col, s1_lo, s0_lo) * unit_f32
                        s0_hi, s1_hi = f16x2_to_f32x2(
                            ld_global_nc_u32(row_scales_addr + (col_hi & Int32(-2)).to(Int64) * Int64(2))
                        )
                        sc_hi = cutlass.select_(odd_col, s1_hi, s0_hi) * unit_f32
                        st_shared_f16_from_f32(
                            out_base + (row0 * Int32(out_stride_elem) + col_lo) * Int32(2),
                            (acc[jj * 4 + 0][0] + f0) * sc_lo,
                        )
                        st_shared_f16_from_f32(
                            out_base + (row1 * Int32(out_stride_elem) + col_lo) * Int32(2),
                            (acc[jj * 4 + 1][0] + f1) * sc_lo,
                        )
                        st_shared_f16_from_f32(
                            out_base + (row0 * Int32(out_stride_elem) + col_hi) * Int32(2),
                            (acc[jj * 4 + 2][0] + f2) * sc_hi,
                        )
                        st_shared_f16_from_f32(
                            out_base + (row1 * Int32(out_stride_elem) + col_hi) * Int32(2),
                            (acc[jj * 4 + 3][0] + f3) * sc_hi,
                        )
                cute.arch.sync_threads()

        row = tid >> Int32(4)
        c8 = tid & Int32(15)
        route_idx = cute.arch.shuffle_sync(route_lane, row)
        if row < valid_rows:
            q0, q1, q2, q3 = ld_shared_v4_u32(
                out_base + (row * Int32(out_stride_elem) + c8 * Int32(8)) * Int32(2)
            )
            out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                output_n_tile * Int32(tile_n) + c8 * Int32(8)
            )
            st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)

    @cute.kernel
    def fc1_fallback_kernel(
        self,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        t0_w13: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t1_w13: cute.Tensor,
        t1_w13_global: cute.Tensor,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        do_fused_act: cutlass.Int32,
    ):
        self._fallback_gemm_tile_body(
            True,
            rotation_gate, rotation_up,
            t0_w13, t0_w13_global, t1_w13, t1_w13_global,
            fc1, activated, intermediate_rotations, workspace,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_gate_experts, tier1_gate_experts,
            tier0_up_experts, tier1_up_experts,
            active_m, do_fused_act,
        )

    @cute.kernel
    def fc2_fallback_kernel(
        self,
        activated: cute.Tensor,
        t0_w2: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w2_global: cute.Tensor,
        fc2: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        self._fallback_gemm_tile_body(
            False,
            activated, activated,
            t0_w2, t0_w2_global, t1_w2, t1_w2_global,
            fc2, activated, activated, packed_route_count,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_fc2_experts, tier1_fc2_experts,
            tier0_fc2_experts, tier1_fc2_experts,
            active_m, Int32(0),
        )

    @cute.kernel
    def rot_kernel(
        self,
        x_input: cute.Tensor,
        a_gate: cute.Tensor,
        a_up: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        route_num_experts: cutlass.Int32,
        total_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        unit = cta * Int32(8) + (tid >> Int32(5))

        nblk = Int32(self.hidden_size // 128)
        total_units = active_m * Int32(self.top_k) * nblk
        if unit < total_units:
            tb = unit // Int32(self.top_k)
            k = unit - tb * Int32(self.top_k)
            token = tb // nblk
            blk = tb - token * nblk
            route = token * Int32(self.top_k) + k

            ex_lane0 = Int32(-1)
            if lane == Int32(0):
                ge = raw_topk_ids[route].to(Int32)
                if ge >= Int32(0) and ge < route_num_experts:
                    ce = global_to_combined[ge].to(Int32)
                    if ce >= Int32(0) and ce < total_experts:
                        ex_lane0 = ce
            expert = cute.arch.shuffle_sync(ex_lane0, Int32(0))
            if expert >= Int32(0):
                col0 = blk * Int32(128) + lane * Int32(4)
                x_off = Int64(token) * Int64(self.hidden_size) + Int64(col0)
                s_off = Int64(expert) * Int64(self.hidden_size) + Int64(col0)
                out_off = Int64(route) * Int64(self.hidden_size) + Int64(col0)

                xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(x_input, x_off))
                gw0, gw1 = ld_global_nc_v2_u32(get_ptr_as_int64(gate_suh, s_off))
                uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))

                xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, gw0))
                gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, gw1))
                uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                sg0 = _lane_bit_sign_f32(lane, Int32(1))
                sg1 = _lane_bit_sign_f32(lane, Int32(2))
                sg2 = _lane_bit_sign_f32(lane, Int32(4))
                sg3 = _lane_bit_sign_f32(lane, Int32(8))
                sg4 = _lane_bit_sign_f32(lane, Int32(16))
                gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                    self.driver._had128_quad_pair_branchless(
                        gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                    )
                )
                st_global_v2_u32(
                    get_ptr_as_int64(a_gate, out_off),
                    pack_f32x2_to_f16x2(gh0, gh1),
                    pack_f32x2_to_f16x2(gh2, gh3),
                )
                st_global_v2_u32(
                    get_ptr_as_int64(a_up, out_off),
                    pack_f32x2_to_f16x2(uh0, uh1),
                    pack_f32x2_to_f16x2(uh2, uh3),
                )

    @cute.kernel
    def act_kernel(
        self,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        descriptor_map: cute.Tensor,
        route_num_experts: cutlass.Int32,
        total_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        unit = cta * Int32(4) + (tid >> Int32(5))

        nblk = Int32(self.intermediate_size // 128)
        total_units = active_m * Int32(self.top_k) * nblk
        if unit < total_units:
            route = unit // nblk
            blk = unit - route * nblk

            ex_lane0 = Int32(-1)
            if lane == Int32(0):
                ge = raw_topk_ids[route].to(Int32)
                if ge >= Int32(0) and ge < route_num_experts:
                    ce = global_to_combined[ge].to(Int32)
                    if ce >= Int32(0) and ce < total_experts:
                        ex_lane0 = ce
            expert = cute.arch.shuffle_sync(ex_lane0, Int32(0))
            if expert >= Int32(0):
                isz = Int64(self.intermediate_size)
                col0 = blk * Int32(128) + lane * Int32(4)
                s_off = Int64(expert) * Int64(3 * self.intermediate_size) + Int64(col0)
                svg01, svg23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off))
                svu01, svu23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz))
                sd01, sd23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz + isz))

                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()

                g_off = Int64(route) * Int64(2 * self.intermediate_size) + Int64(col0)
                u_off = g_off + isz
                gp01, gp23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, g_off))
                up01, up23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, u_off))
                p01, p23 = self._activate_h128_quad(
                    gp01, gp23, up01, up23, svg01, svg23, svu01, svu23, sd01, sd23, lane
                )
                out_off = Int64(route) * isz + Int64(col0)
                st_global_v2_u32(get_ptr_as_int64(activated, out_off), p01, p23)
