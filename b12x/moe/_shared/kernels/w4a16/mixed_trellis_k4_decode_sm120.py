"""SM120 (RTX PRO 6000 / RTX 5090) unified persistent K4 routed-expert decode & verify kernel.

Handles ALL three K4 codebooks (FITQ, MUL1, MCG), BOTH 2-chain (``tile_k == 64``) and
4-chain (``tile_k == 128``) geometries, BOTH contiguous and compact weight layouts, and ALL
decode/verify capacities ``size_m <= 80`` (``M = 1..64/80``) in ONE single persistent
work-stealing kernel whenever ``4 + max_m_blocks <= 4 * runtime_sms``.

Design highlights (100% bitwise identical to ``W4A16MixedTrellisKernel`` & FP32 oracle,
and 100% bitwise invariant across live ``M = 1..64``):

1. Single persistent kernel across ``M = 1..80`` with strictly static dispatch (never
   branches on live ``active_m`` -> guaranteed ``spec == decode`` bitwise invariance).
2. Zero ``ws_ready_base`` queue (4 + ``max_m_blocks`` workspace words): fits all shipping
   families (Qwen4, GLM 5.3 Flash, ERNIE 5.5 Flash, Hy4-flash) through ``cap = 80`` on
   both 188-SM RTX PRO 6000 and 170-SM RTX 5090, and lets FC2 CTAs claim ``(rb, nt)``
   immediately and prefetch cold ``W2`` slabs from HBM while ``rot + FC1 + act`` run.
3. Deadlock-free unified monotonic atomic ticket cursor (strict ``ROT -> FC1 -> FC2``
   topological ordering) + packed per-block scheduler cache in SMEM -> guarantees
   forward progress for ANY resident CTA count ``R >= 1`` and ANY CTA admission order.
4. Per-tier adaptive B-stage ring sharing one compact SMEM arena: K4 gets 4–5 pipeline
   stages even in mixed ``(4, 6)`` FITQ / ``(4, 5)`` MUL1/MCG packages, enabling 4–5
   resident CTAs/SM and A-slab SMEM pinning for ``intermediate_size <= 512``.
5. Zero-division hoisted 64-bit B-slab loaders for all bitrates ``bits in {3, 4, 5, 6}``
   and both ``tile_n in {32, 64}`` (128 threads/CTA), plus double-buffered ``ldmatrix`` +
   ``LDS`` consumers for ALL 3 codebooks (FITQ, MUL1, MCG).
6. Disjoint-SMEM epilogue supporting uninterrupted multi-tile ``cp.async`` streaming
   chunks across consecutive N-tiles, plus optional ``live_rows_ptr`` live-row graph twins.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    pack_f32x2_to_f16x2,
    packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4,
    packed_dequant_trellis_mul1_to_half2x4,
    packed_dequant_trellis_stream_to_half2x4,
    packed_dequant_trellis_to_half2x4,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_f16_from_f32,
    st_shared_i32,
    st_shared_v4_f32,
    st_shared_v4_u32,
    trellis_align_stream_u32x2,
)
from b12x._lib.live_rows import load_live_rows
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.kernels.trellis_ring import trellis256_lane_geom_bits
from b12x.moe._shared.trellis_codebooks import FITQ, MCG, MUL1

from .fitq2_routed import (
    fitq2_a16_permute_quad_f16x2,
    fitq2_k8_lane_consts,
    fitq2_k8_lane_offsets,
    fitq2_k8_load_shared,
    fitq2_k8_to_half2x4,
    fitq2_n64_major_chunk_tile_delta_bytes,
    fitq2_n64_major_tile_offset_u32,
)
from .k4_mul1_policy import K4Mul1DecodePolicy, resolve_k4_mul1_decode_policy
from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_k4 import (
    _ACT_ACT_ONLY,
    _ACT_EXIT,
    _ACT_FC1,
    _ACT_FC2,
    _ACT_ROT,
    _A_SLAB_BYTES_FULL,
    _A_SLAB_BYTES_M1,
    _CACHE_ACT_READY_BIT,
    _CACHE_LW_MASK,
    _CACHE_LW_SHIFT,
    _CACHE_ROT_READY_BIT,
    _CACHE_TAG_MASK,
    _CACHE_VALID_BIT,
    _CACHE_VALID_SHIFT,
    _WS_EXIT_COUNT,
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
    _packed_dequant_trellis_mcg_fast,
    _prmt_b32_5432,
    _shf_r_wrap_b32,
    _st_global_relaxed_gpu_i32,
    _st_shared_v2_u32,
)


@dsl_user_op
def _prefetch_global_l2(
    gmem_addr: Int64,
    *,
    loc=None,
    ip=None,
):
    """Non-faulting L2 cache-line prefetch hint."""
    llvm.inline_asm(
        None,
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )

# Two route blocks packed per 32-bit workspace state word (even rb in low 16 bits,
# odd rb in high 16 bits) so even 896-expert topk=16 cap=80 (944 blocks -> 472 words)
# fits comfortably inside the stock 4*sms zeroed workspace on both RTX 5090 (680 words)
# and RTX PRO 6000 (752 words):
#   bits 0..8  (0x01FF): fc1_done_count (<= 511; max fc1_n_tiles <= 511)
#   bit  9     (0x0200): act_ready      (added once)
#   bits 10..14(0x7C00): rot_done_count (rot_splits <= 16 <= 31 -> max 0x4000, bit 15 guard = 0)
_HALF_FC1_MASK = 0x01FF
_HALF_ACT_READY_BIT = 0x0200
_HALF_ROT_STEP = 0x0400
_HALF_ROT_MASK = 0x7C00

# Exact lossless bitfield capacity bounds for the 32-bit thread-0 scheduler ``cache``
# word (bits 0..10 tag ``rb_t + 1``, bit 11 valid, bits 12..24 live width ``lw``,
# bit 25 ``_CACHE_ROT_READY_BIT``, bit 26 ``_CACHE_ACT_READY_BIT``) and the 16-bit
# per-block ``ws_state`` half-word above.
SM120_K4_DECODE_MAX_CACHE_BLOCKS = _CACHE_TAG_MASK  # 2047
SM120_K4_DECODE_MAX_LIVE_WIDTH = _CACHE_LW_MASK >> _CACHE_LW_SHIFT  # 8191
SM120_K4_DECODE_MAX_INTERMEDIATE = (SM120_K4_DECODE_MAX_LIVE_WIDTH // 128) * 128  # 8064
SM120_K4_DECODE_MAX_FC1_COMPLETIONS = _HALF_FC1_MASK  # 511
SM120_K4_DECODE_MAX_ROT_COMPLETIONS = _HALF_ROT_MASK // _HALF_ROT_STEP  # 31
SM120_K4_DECODE_MAX_ROT_SPLITS = min(16, SM120_K4_DECODE_MAX_ROT_COMPLETIONS)  # 16


def _default_sm120_k4_persistent_fc1_tile_n(
    *,
    size_m: int,
    intermediate_size: int,
    top_k: int,
    chains: int,
) -> int:
    is_m1_bucket = int(size_m) == 1
    m1_fc1_n64_tiles = int(top_k) * ((2 * int(intermediate_size)) // 64)
    return 32 if (is_m1_bucket and int(chains) == 2 and m1_fc1_n64_tiles <= 256) else 64


def _default_sm120_k4_rot_splits(*, size_m: int, hidden_size: int) -> int:
    rot_nblk = int(hidden_size) // 128
    if int(size_m) == 1:
        target_rot = max(1, min((rot_nblk + 1) // 2, 8))
        if rot_nblk % target_rot != 0:
            divs = [d for d in range(target_rot, 0, -1) if rot_nblk % d == 0]
            if divs and divs[0] >= 4:
                target_rot = divs[0]
        return target_rot
    return max(1, min((rot_nblk + 3) // 4, 8))


def sm120_k4_decode_bitfield_violations(
    *,
    intermediate_size: int,
    fc1_tile_n: int,
    rot_splits: int,
    max_m_blocks: int,
) -> tuple[str, ...]:
    """Return every scheduler-cache or ``ws_state`` bitfield bound violated by a shape."""
    inter = int(intermediate_size)
    tile_n = int(fc1_tile_n)
    splits = int(rot_splits)
    blocks = int(max_m_blocks)
    violations: list[str] = []
    if inter <= 0 or inter > SM120_K4_DECODE_MAX_LIVE_WIDTH:
        violations.append(
            f"intermediate_size={inter} exceeds 13-bit scheduler cache width limit "
            f"{SM120_K4_DECODE_MAX_LIVE_WIDTH} (max 128-aligned: "
            f"{SM120_K4_DECODE_MAX_INTERMEDIATE})"
        )
    if tile_n <= 0 or (2 * inter) % tile_n != 0:
        violations.append(
            f"fc1_tile_n={tile_n} must positively divide 2*intermediate_size={2 * inter}"
        )
    else:
        # Worst-case completion count occurs at fc1_chunk == 1 (all N-tiles independent).
        fc1_n_tiles = (2 * inter) // tile_n
        if fc1_n_tiles > SM120_K4_DECODE_MAX_FC1_COMPLETIONS:
            violations.append(
                f"FC1 completion count {fc1_n_tiles} (2*{inter}//{tile_n}) exceeds "
                f"9-bit ws_state counter limit {SM120_K4_DECODE_MAX_FC1_COMPLETIONS}"
            )
    if not (1 <= splits <= SM120_K4_DECODE_MAX_ROT_SPLITS):
        violations.append(
            f"rot_splits={splits} must be in 1..{SM120_K4_DECODE_MAX_ROT_SPLITS} "
            f"(5-bit ws_state counter limit {SM120_K4_DECODE_MAX_ROT_COMPLETIONS})"
        )
    if blocks < 1 or blocks > SM120_K4_DECODE_MAX_CACHE_BLOCKS:
        violations.append(
            f"max_m_blocks={blocks} exceeds 11-bit scheduler cache tag limit "
            f"{SM120_K4_DECODE_MAX_CACHE_BLOCKS}"
        )
    return tuple(violations)


def sm120_k4_decode_persistent_eligible(
    *,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    fc1_tile_k: int,
    max_m_blocks: int,
    fc1_tile_n: int | None = None,
    rot_splits: int | None = None,
) -> bool:
    """Return True iff the geometry fits losslessly in SM120 K4 persistent bitfields."""
    if int(hidden_size) <= 0 or int(hidden_size) % 128 != 0:
        return False
    if int(intermediate_size) <= 0 or int(intermediate_size) % 128 != 0:
        return False
    if int(fc1_tile_k) not in (64, 128):
        return False
    chains = int(fc1_tile_k) // 32
    resolved_fc1_tile_n = (
        _default_sm120_k4_persistent_fc1_tile_n(
            size_m=size_m,
            intermediate_size=intermediate_size,
            top_k=top_k,
            chains=chains,
        )
        if fc1_tile_n is None
        else int(fc1_tile_n)
    )
    resolved_rot_splits = (
        _default_sm120_k4_rot_splits(size_m=size_m, hidden_size=hidden_size)
        if rot_splits is None
        else int(rot_splits)
    )
    return not sm120_k4_decode_bitfield_violations(
        intermediate_size=intermediate_size,
        fc1_tile_n=resolved_fc1_tile_n,
        rot_splits=resolved_rot_splits,
        max_m_blocks=max_m_blocks,
    )

# Context-local override for matched SM120 K4 ablation sweeps.
_SM120_K4_DECODE_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_sm120_k4_decode_override", default=None
)


@contextmanager
def sm120_k4_decode_override(cfg: dict[str, Any] | None) -> Iterator[None]:
    tok = _SM120_K4_DECODE_OVERRIDE.set(dict(cfg) if cfg is not None else None)
    try:
        yield
    finally:
        _SM120_K4_DECODE_OVERRIDE.reset(tok)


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


def _b_stage_bytes_for(tile_n: int, bits: int) -> int:
    return 8 * (tile_n // 16) * 32 * bits


def _k4_sm120_persistent_smem_layout(
    fc1_tile_n: int,
    fc2_tile_n: int,
    b0: int,
    b1: int,
    s_fc1_t0: int,
    s_fc1_t1: int,
    s_fc2_t0: int,
    s_fc2_t1: int,
    a_stages: int,
    a_slab_bytes: int,
    chains: int,
    overlap_epilogue: bool = False,
) -> tuple[int, int, int, int, int]:
    """Return ``(a_off, fold_off, zero16_off, ctrl_off, total_words)``.

    Both tiers and both phases share one B-ring sized to the maximum of FC1/FC2
    tier-0/tier-1 rings. In single-tile mode (``overlap_epilogue=True``), the
    epilogue folds and stages inside ``[0, b_ring_bytes)`` after the K-loop
    finishes, freeing 2–4 KB/CTA so N=64 fits 4 CTAs/SM and N=128 fits 3 CTAs/SM.
    """
    tile_n = max(fc1_tile_n, fc2_tile_n)
    b_ring_bytes = max(
        s_fc1_t0 * _b_stage_bytes_for(fc1_tile_n, b0),
        s_fc1_t1 * _b_stage_bytes_for(fc1_tile_n, b1),
        s_fc2_t0 * _b_stage_bytes_for(fc2_tile_n, b0),
        s_fc2_t1 * _b_stage_bytes_for(fc2_tile_n, b1),
    )
    if tile_n == 32:
        fold_bytes = 1024
        epilogue_bytes = 1024
    else:
        fold_bytes = 2048
        epilogue_bytes = 2048
    if overlap_epilogue:
        b_ring_bytes = max(b_ring_bytes, ((epilogue_bytes + 127) // 128) * 128)
        a_off = b_ring_bytes
        fold_off = 0
        # Zero-overhead SMEM packing: unused ldmatrix rows read row 0 of a_base
        # (never stored to gmem), and the 16-byte scheduler broadcast aliases the
        # last 16 bytes of a_ring (never written until after prologue sync_threads),
        # keeping (4,6) K6 stages=3 at exactly 24,576 B (4 CTAs/SM on SM120).
        zero16_off = a_off
        ctrl_off = a_off + a_stages * a_slab_bytes - 16
        total_bytes = a_off + a_stages * a_slab_bytes
    else:
        a_off = b_ring_bytes
        fold_off = a_off + a_stages * a_slab_bytes
        out_bytes = 8 * (tile_n + 8) * 2
        zero16_off = ((max(fold_off + fold_bytes, out_bytes) + 15) // 16) * 16
        ctrl_off = zero16_off + 16
        total_bytes = ((ctrl_off + 16 + 15) // 16) * 16
    return a_off, fold_off, zero16_off, ctrl_off, total_bytes // 4


def _k4_sm120_fallback_smem_layout(
    tile_n: int,
    max_bits: int,
    stages: int,
    chains: int,
) -> tuple[int, int, int, int]:
    """Return ``(b_stage_bytes, a_off, fold_off, total_words)`` for fallback GEMM."""
    b_stage_bytes = _b_stage_bytes_for(tile_n, max_bits)
    a_off = stages * b_stage_bytes
    fold_off = a_off + stages * _A_SLAB_BYTES_FULL
    cta_n_blocks = tile_n // 16
    fold_bytes = 2048 if chains == 4 else (cta_n_blocks * 512)
    out_bytes = 8 * (tile_n + 8) * 2
    total_bytes = ((max(fold_off + fold_bytes, out_bytes) + 15) // 16) * 16
    return b_stage_bytes, a_off, fold_off, total_bytes // 4


@cute.jit
def _dequant_k4_word(
    codebook: cutlass.Constexpr[str],
    bw: Uint32,
    prev_lane: Int32,
):
    aw = cute.arch.shuffle_sync(bw, prev_lane)
    if cutlass.const_expr(codebook == MUL1):
        return packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4(bw, aw)
    win_a = bw
    win_b = _prmt_b32_5432(bw, aw)
    return _packed_dequant_trellis_mcg_fast(win_a, win_b, 4)


@cute.jit
def _dequant_nonk4_tile(
    codebook: cutlass.Constexpr[str],
    bits: cutlass.Constexpr[int],
    tbase: Int32,
    g0_off: Int32,
    g1_off: Int32,
    g2_off: Int32,
    g3_off: Int32,
    g_s0: Int32,
    g_s1: Int32,
):
    if cutlass.const_expr(bits == 5):
        b0 = ld_shared_u32(tbase + g0_off)
        b1 = ld_shared_u32(tbase + g1_off)
        x0 = ld_shared_u32(tbase + g2_off)
        x1 = ld_shared_u32(tbase + g3_off)
        win_b = _shf_r_wrap_b32(b1, b0, g_s0)
        win_a = _shf_r_wrap_b32(x1, x0, g_s1)
        if cutlass.const_expr(codebook == MUL1):
            return packed_dequant_trellis_mul1_to_half2x4(win_a, win_b, 5)
        return _packed_dequant_trellis_mcg_fast(win_a, win_b, 5)
    if cutlass.const_expr(bits == 6):
        z0 = ld_shared_u32(tbase + g0_off)
        z1 = ld_shared_u32(tbase + g1_off)
        z2 = ld_shared_u32(tbase + g2_off)
        win_a, win_b = trellis_align_stream_u32x2(z0, z1, z2, g_s0, g_s1)
        if cutlass.const_expr(codebook == MUL1):
            return packed_dequant_trellis_mul1_to_half2x4(win_a, win_b, 6)
        return packed_dequant_trellis_stream_to_half2x4(win_a, win_b, 6)
    # bits == 3 (or 2): funnel256 from two words
    aw = ld_shared_u32(tbase + g0_off)
    bw = ld_shared_u32(tbase + g1_off)
    merged = (Int64(aw) << Int64(32)) | Int64(bw)
    win_a = Uint32(merged >> Int64(g_s0))
    win_b = Uint32(merged >> Int64(g_s0 + Int32(4 * bits)))
    if cutlass.const_expr(codebook == MUL1):
        return packed_dequant_trellis_mul1_to_half2x4(win_a, win_b, bits)
    return packed_dequant_trellis_to_half2x4(win_a, win_b, bits)


@cute.jit
def _consume_slab_sm120_k4(
    codebook: cutlass.Constexpr[str],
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
    lane: Int32,
    prev_lane: Int32,
    g0_off: Int32,
    g1_off: Int32,
    g2_off: Int32,
    g3_off: Int32,
    g_s0: Int32,
    g_s1: Int32,
    fk0: Uint32,
    fk1: Uint32,
    fsck: Uint32,
    fsh: Int32,
    ffsh: Int32,
    kind: cutlass.Constexpr,
    acc,
):
    """Consume one K128 SMEM slab across FITQ, MUL1, and MCG for 2-chain or 4-chain.

    Double-buffers ``ldmatrix`` + ``LDS`` across K16 steps for ALL 3 codebooks on
    ``n_frags <= 2`` so LDS latency overlaps completely behind dequant ALU + HMMA.
    """
    cta_n_blocks = tile_n // 16
    tile_bytes = 32 * bits
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = (
        b_stage_base
        + warp_row * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )
    sub_steps = ((0, 0), (0, 1)) if chains == 4 else ((0, 0), (0, 1), (1, 0), (1, 1))
    n_steps = len(sub_steps)

    if cutlass.const_expr(codebook == FITQ):
        c_off, f_off = fitq2_k8_lane_offsets(lane, kind)
        consts = (
            prev_lane,
            fk0,
            fk1,
            None if cutlass.const_expr(bits == 4) else fsck,
            fsh,
            ffsh,
        )

        if cutlass.const_expr(bits == 4 and n_frags <= 2):
            a0_cur, a1_cur = ldmatrix_m8n8x2_b16(a_rd_stage0)
            w_cur = []
            for jj in cutlass.range_constexpr(n_frags):
                tb = b_warp_base + Int32(jj * tile_bytes)
                w_cur.append(fitq2_k8_load_shared(tb, c_off, f_off, kind))
            for s_idx in cutlass.range_constexpr(n_steps):
                if cutlass.const_expr(s_idx + 1 < n_steps):
                    nxt_sub, nxt_kk = sub_steps[s_idx + 1]
                    nxt_sub_off = Int32(0) if cutlass.const_expr(nxt_sub == 0) else a_sub_stride
                    nxt_a_addr = (
                        a_rd_stage0 if cutlass.const_expr(nxt_kk == 0) else a_rd_stage1
                    ) + nxt_sub_off
                    a0_nxt, a1_nxt = ldmatrix_m8n8x2_b16(nxt_a_addr)
                    nxt_b_base = b_warp_base + Int32((nxt_sub * 4 + nxt_kk) * k16_bytes)
                    w_nxt = []
                    for jj in cutlass.range_constexpr(n_frags):
                        tb = nxt_b_base + Int32(jj * tile_bytes)
                        w_nxt.append(fitq2_k8_load_shared(tb, c_off, f_off, kind))
                for jj in cutlass.range_constexpr(n_frags):
                    o0, o1, o2, o3 = fitq2_k8_to_half2x4(
                        w_cur[jj][0], w_cur[jj][1], w_cur[jj][2], w_cur[jj][3], consts, kind,
                    )
                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                        o0, o2, o1, o3, a0_cur, a1_cur,
                    )
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0], acc[jj * 4 + 2][0], acc[jj * 4 + 3][0] = d0, d1, d2, d3
                if cutlass.const_expr(s_idx + 1 < n_steps):
                    a0_cur, a1_cur = a0_nxt, a1_nxt
                    w_cur = w_nxt
        else:
            # n_frags >= 4 (4-chain N64 or fallback N128) or fq6: double-buffer across jj.
            for s_idx in cutlass.range_constexpr(n_steps):
                sub, kk = sub_steps[s_idx]
                sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
                a_addr = (a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1) + sub_off
                a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
                b_sub_base = b_warp_base + Int32((sub * 4 + kk) * k16_bytes)
                w_cur = fitq2_k8_load_shared(b_sub_base, c_off, f_off, kind)
                for jj in cutlass.range_constexpr(n_frags):
                    if cutlass.const_expr(jj + 1 < n_frags):
                        tb_n = b_sub_base + Int32((jj + 1) * tile_bytes)
                        w_nxt = fitq2_k8_load_shared(tb_n, c_off, f_off, kind)
                    o0, o1, o2, o3 = fitq2_k8_to_half2x4(
                        w_cur[0], w_cur[1], w_cur[2], w_cur[3], consts, kind,
                    )
                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                        o0, o2, o1, o3, a0, a1,
                    )
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0], acc[jj * 4 + 2][0], acc[jj * 4 + 3][0] = d0, d1, d2, d3
                    if cutlass.const_expr(jj + 1 < n_frags):
                        w_cur = w_nxt
        return

    # MUL1 & MCG
    if cutlass.const_expr(bits == 4 and n_frags <= 2):
        # Double-buffered across K16 steps for BOTH MUL1 K4 AND MCG K4!
        a0_cur, a1_cur = ldmatrix_m8n8x2_b16(a_rd_stage0)
        b_lane_0 = b_warp_base + lane * Int32(4)
        bw_cur = []
        for jj in cutlass.range_constexpr(n_frags):
            bw_cur.append(ld_shared_u32(b_lane_0 + Int32(jj * tile_bytes)))
        for s_idx in cutlass.range_constexpr(n_steps):
            o0_0, o1_0, o2_0, o3_0 = _dequant_k4_word(codebook, bw_cur[0], prev_lane)
            if cutlass.const_expr(s_idx + 1 < n_steps):
                nxt_sub, nxt_kk = sub_steps[s_idx + 1]
                nxt_sub_off = Int32(0) if cutlass.const_expr(nxt_sub == 0) else a_sub_stride
                nxt_a_addr = (
                    a_rd_stage0 if cutlass.const_expr(nxt_kk == 0) else a_rd_stage1
                ) + nxt_sub_off
                a0_nxt, a1_nxt = ldmatrix_m8n8x2_b16(nxt_a_addr)
                nxt_b_lane = (
                    b_warp_base
                    + Int32((nxt_sub * 4 + nxt_kk) * k16_bytes)
                    + lane * Int32(4)
                )
                bw_nxt = []
                for jj in cutlass.range_constexpr(n_frags):
                    bw_nxt.append(ld_shared_u32(nxt_b_lane + Int32(jj * tile_bytes)))
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc[0][0], acc[1][0], acc[2][0], acc[3][0],
                o0_0, o2_0, o1_0, o3_0, a0_cur, a1_cur,
            )
            acc[0][0], acc[1][0], acc[2][0], acc[3][0] = d0, d1, d2, d3
            for jj in cutlass.range_constexpr(1, n_frags):
                o0, o1, o2, o3 = _dequant_k4_word(codebook, bw_cur[jj], prev_lane)
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                    acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    o0, o2, o1, o3, a0_cur, a1_cur,
                )
                acc[jj * 4 + 0][0], acc[jj * 4 + 1][0], acc[jj * 4 + 2][0], acc[jj * 4 + 3][0] = d0, d1, d2, d3
            if cutlass.const_expr(s_idx + 1 < n_steps):
                a0_cur, a1_cur = a0_nxt, a1_nxt
                bw_cur = bw_nxt
    elif cutlass.const_expr(bits == 4):
        # n_frags >= 4 (4-chain N64 or fallback N128): double-buffer across jj.
        for s_idx in cutlass.range_constexpr(n_steps):
            sub, kk = sub_steps[s_idx]
            sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
            a_addr = (a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1) + sub_off
            a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
            b_lane_off = b_warp_base + Int32((sub * 4 + kk) * k16_bytes) + lane * Int32(4)
            bw_cur = ld_shared_u32(b_lane_off)
            for jj in cutlass.range_constexpr(n_frags):
                if cutlass.const_expr(jj + 1 < n_frags):
                    bw_nxt = ld_shared_u32(b_lane_off + Int32((jj + 1) * tile_bytes))
                o0, o1, o2, o3 = _dequant_k4_word(codebook, bw_cur, prev_lane)
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                    acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    o0, o2, o1, o3, a0, a1,
                )
                acc[jj * 4 + 0][0], acc[jj * 4 + 1][0], acc[jj * 4 + 2][0], acc[jj * 4 + 3][0] = d0, d1, d2, d3
                if cutlass.const_expr(jj + 1 < n_frags):
                    bw_cur = bw_nxt
    else:
        # bits in (3, 5, 6) for MUL1/MCG
        for s_idx in cutlass.range_constexpr(n_steps):
            sub, kk = sub_steps[s_idx]
            sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
            a_addr = (a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1) + sub_off
            a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
            b_sub_base = b_warp_base + Int32((sub * 4 + kk) * k16_bytes)
            for jj in cutlass.range_constexpr(n_frags):
                tbase = b_sub_base + Int32(jj * tile_bytes)
                o0, o1, o2, o3 = _dequant_nonk4_tile(
                    codebook, bits, tbase, g0_off, g1_off, g2_off, g3_off, g_s0, g_s1
                )
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                    acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    o0, o2, o1, o3, a0, a1,
                )
                acc[jj * 4 + 0][0], acc[jj * 4 + 1][0], acc[jj * 4 + 2][0], acc[jj * 4 + 3][0] = d0, d1, d2, d3


class W4A16MixedTrellisSM120K4Decode(W4A16MixedTrellisKernel):
    """SM120 (compute 12.0) unified persistent K4 decode & verify kernel.

    Preserves the exact ``v41_exl3_core`` AOT ABI, ``blocks_per_sm``, and reported
    ``shared_memory_bytes`` (``shared_words``) of stock ``W4A16MixedTrellisKernel``
    while serving ALL decode & verify row counts ``M = 1..80`` in a single persistent
    non-cooperative kernel across FITQ, MUL1, and MCG K4 codebooks.
    """

    SM120_K4_DECODE_VERSION = 12

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
        compact_weights: bool = False,
        ling_policy: K4Mul1DecodePolicy | None = None,
        live_rows: bool = False,
    ):
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            paired_boundary=None,
            compact_weights=compact_weights,
            token_major_rotation=False,
        )
        if (
            (self.tier0.trellis_bits, self.tier1.trellis_bits) not in ((4, 5), (4, 6), (3, 4))
            or self.tier0.trellis_codebook not in (MCG, MUL1, FITQ)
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
                "W4A16MixedTrellisSM120K4Decode requires SM120 MCG, MUL1, or FITQ K3/K4/K5-K6 m8 K64/K128 geometry"
            )
        ovr = _SM120_K4_DECODE_OVERRIDE.get() or {}
        self.live_rows = bool(live_rows)
        self.codebook = str(self.tier0.trellis_codebook)
        self.is_fitq = self.codebook == FITQ
        self.t0_fitq_unit = float(self.tier0.fc1.fitq_output_unit) if self.is_fitq else 1.0
        self.t1_fitq_unit = float(self.tier1.fc1.fitq_output_unit) if self.is_fitq else 1.0
        self.b0 = int(self.tier0.trellis_bits)
        self.b1 = int(self.tier1.trellis_bits)
        self.max_bits = max(self.b0, self.b1)
        self.chains = int(self.driver.fc1.tile_k) // 32  # 2 (K64) or 4 (K128)
        self.is_m1_bucket = int(self.size_m) == 1

        decode_policy = ling_policy or resolve_k4_mul1_decode_policy(
            hidden_size=int(self.hidden_size),
            intermediate_size=int(self.intermediate_size),
            top_k=int(self.top_k),
            tier0_bits=self.b0,
            tier1_bits=self.b1,
            codebook=self.codebook,
            activation=str(self.driver.activation),
            has_swiglu_limit=bool(getattr(self.driver, "has_swiglu_limit", False)),
            compact_weights=bool(self.compact_weights),
            capability=(12, 0),
        )
        self.decode_policy_profile = decode_policy.profile_id
        self.ernie_sm120 = decode_policy.is_ernie_sm120

        # Persistent CTA tile widths for FC1 and FC2 (each 32, 64, or 128; always 128 threads = 4 warps).
        # At M=1 (cap==1), when N64 FC1 produces <= 256 tiles across top_k experts (e.g. Qwen4
        # K=8/I=512 -> 128, Hy4 TP4 K=16/I=384 -> 192, GLM Flash TP2 K=8/I=1024 -> 256), using
        # fc1_tile_n=32 doubles FC1 CTA parallelism to saturate SM120's 188 SMs while keeping
        # fc2_tile_n=64 so FC2 runs in a single compact wave.
        default_fc1_tile_n = _default_sm120_k4_persistent_fc1_tile_n(
            size_m=int(self.size_m),
            intermediate_size=int(self.intermediate_size),
            top_k=int(self.top_k),
            chains=self.chains,
        )
        default_fc2_tile_n = 64
        if "tile_n" in ovr:
            base_tile_n = int(ovr["tile_n"])
            default_fc1_tile_n = base_tile_n
            default_fc2_tile_n = base_tile_n
        self.persistent_fc1_tile_n = int(ovr.get("fc1_tile_n", default_fc1_tile_n))
        self.persistent_fc2_tile_n = int(ovr.get("fc2_tile_n", default_fc2_tile_n))
        if (
            self.persistent_fc1_tile_n not in (32, 64)
            or self.persistent_fc2_tile_n not in (32, 64)
        ):
            raise ValueError(
                f"unsupported SM120 K4 persistent tile_n: fc1={self.persistent_fc1_tile_n}, fc2={self.persistent_fc2_tile_n}"
            )
        if (
            (2 * self.intermediate_size) % self.persistent_fc1_tile_n != 0
            or self.intermediate_size % self.persistent_fc1_tile_n != 0
            or self.hidden_size % self.persistent_fc2_tile_n != 0
        ):
            raise ValueError(
                f"tile_n must divide intermediate/hidden: fc1={self.persistent_fc1_tile_n} (I={self.intermediate_size}), "
                f"fc2={self.persistent_fc2_tile_n} (H={self.hidden_size})"
            )
        self.persistent_tile_n = max(self.persistent_fc1_tile_n, self.persistent_fc2_tile_n)
        self.persistent_threads = 128
        self.persistent_warps = 4
        # Always allocate full 8-row A-slabs (2048 B) even at cap==1 so duplicate routes
        # packing >1 row into one expert block remain bitwise exact across all geometries.
        self.persistent_a_slab_bytes = _A_SLAB_BYTES_FULL

        # Use one dedicated 32-bit state word per route block whenever it fits inside
        # both RTX 5090 (680 words) and RTX PRO 6000 (752 words) workspaces, eliminating
        # cross-block atomic contention; fall back to 2-blocks/word only for >676 blocks (e.g. Kimi cap=80).
        self.pack_two_blocks_per_word = bool(
            ovr.get("pack_two_blocks_per_word", (_WS_HEADER + int(self.driver.max_m_blocks)) > 680)
        )

        self.fc1_chunk_max = int(ovr.get("fc1_chunk_max", 1))
        self.fc2_chunk_max = int(ovr.get("fc2_chunk_max", 1))
        if self.fc1_chunk_max < 1 or self.fc2_chunk_max < 1:
            raise ValueError(
                f"fc1_chunk_max and fc2_chunk_max must be >= 1, got "
                f"fc1={self.fc1_chunk_max}, fc2={self.fc2_chunk_max}"
            )
        single_tile_mode = (self.fc1_chunk_max == 1 and self.fc2_chunk_max == 1)
        self.overlap_epilogue = bool(ovr.get("overlap_epilogue", single_tile_mode))
        if not single_tile_mode:
            self.overlap_epilogue = False
        self.prefetch_inter_rot = bool(ovr.get("prefetch_inter_rot", self.is_m1_bucket))
        self.wave_c3_throttle = bool(ovr.get("wave_c3_throttle", True))

        # Per-tier, per-phase stage depths sharing one compact B-ring at 4 CTAs/SM:
        #   N64 @ 4 CTAs/SM (<= 24,576 B/CTA): K3/K4/K5/K6=3, A=3 (24,576 B exact for K6!).
        #   N32 FC1 inside N64 ring (cap=1): FC1 K3/K4=4, K5=3, K6=3; FC2 K3/K4/K5=3, K6=2; A=4.
        if self.persistent_tile_n == 32:
            def_s_fc1 = {3: 5, 4: 5, 5: 4, 6: 4}
            def_s_fc2 = {3: 5, 4: 5, 5: 4, 6: 4}
            def_a_stages = 5
            def_ctas = 4
        else:
            if self.persistent_fc1_tile_n == 32:
                def_s_fc1 = {3: 4, 4: 4, 5: 3, 6: 3}
                def_s_fc2 = {3: 3, 4: 3, 5: 3, 6: 2}
                def_a_stages = 4
            else:
                def_s_fc2 = {3: 3, 4: 3, 5: 3, 6: 3 if self.overlap_epilogue else 2}
                def_s_fc1 = dict(def_s_fc2)
                def_a_stages = 3
            def_ctas = 4

        s_ovr = ovr.get("stages")
        if s_ovr is not None:
            self.stages_fc1_t0 = int(s_ovr)
            self.stages_fc1_t1 = int(s_ovr)
            self.stages_fc2_t0 = int(s_ovr)
            self.stages_fc2_t1 = int(s_ovr)
        else:
            st0 = ovr.get("stages_t0")
            st1 = ovr.get("stages_t1")
            self.stages_fc2_t0 = int(ovr.get("stages_fc2_t0", st0 if st0 is not None else def_s_fc2[self.b0]))
            self.stages_fc2_t1 = int(ovr.get("stages_fc2_t1", st1 if st1 is not None else def_s_fc2[self.b1]))
            self.stages_fc1_t0 = int(ovr.get("stages_fc1_t0", st0 if st0 is not None else def_s_fc1[self.b0]))
            self.stages_fc1_t1 = int(ovr.get("stages_fc1_t1", st1 if st1 is not None else def_s_fc1[self.b1]))
        for stage_name, stage_val in (
            ("stages_fc1_t0", self.stages_fc1_t0),
            ("stages_fc1_t1", self.stages_fc1_t1),
            ("stages_fc2_t0", self.stages_fc2_t0),
            ("stages_fc2_t1", self.stages_fc2_t1),
        ):
            if stage_val < 2:
                raise ValueError(
                    f"SM120 K4 persistent pipeline requires {stage_name} >= 2, got {stage_val}"
                )
        self.stages_t0 = self.stages_fc2_t0
        self.stages_t1 = self.stages_fc2_t1
        min_a_req = max(
            self.stages_fc1_t0,
            self.stages_fc1_t1,
            self.stages_fc2_t0,
            self.stages_fc2_t1,
        )
        self.a_stages = max(int(ovr.get("a_stages", def_a_stages)), min_a_req)
        self.persistent_ctas_per_sm = int(ovr.get("ctas_per_sm", def_ctas))
        if self.persistent_ctas_per_sm < 1:
            raise ValueError(
                f"ctas_per_sm must be >= 1, got {self.persistent_ctas_per_sm}"
            )
        _, _, _, _, smem_w = _k4_sm120_persistent_smem_layout(
            self.persistent_fc1_tile_n,
            self.persistent_fc2_tile_n,
            self.b0,
            self.b1,
            self.stages_fc1_t0,
            self.stages_fc1_t1,
            self.stages_fc2_t0,
            self.stages_fc2_t1,
            self.a_stages,
            self.persistent_a_slab_bytes,
            self.chains,
            self.overlap_epilogue,
        )
        smem_b = smem_w * 4 + 1024
        max_fit_ctas = max(1, 102400 // smem_b)
        if self.persistent_ctas_per_sm > max_fit_ctas:
            self.persistent_ctas_per_sm = max_fit_ctas

        default_rot_splits = _default_sm120_k4_rot_splits(
            size_m=int(self.size_m),
            hidden_size=int(self.hidden_size),
        )
        self.rot_splits = int(ovr.get("rot_splits", default_rot_splits))
        bitfield_errors = sm120_k4_decode_bitfield_violations(
            intermediate_size=int(self.intermediate_size),
            fc1_tile_n=int(self.persistent_fc1_tile_n),
            rot_splits=int(self.rot_splits),
            max_m_blocks=int(self.driver.max_m_blocks),
        )
        if bitfield_errors:
            raise ValueError(
                "W4A16MixedTrellisSM120K4Decode persistent state bitfields cannot represent "
                f"this geometry: {'; '.join(bitfield_errors)}"
            )
        self.wait_nanosleep = int(ovr.get("wait_nanosleep", 16))
        default_w0_fc2_cap = -1
        if self.is_m1_bucket:
            m1_rot_fc1 = self.top_k * (
                self.rot_splits + (2 * self.intermediate_size) // self.persistent_fc1_tile_n
            )
            m1_fc2 = self.top_k * (self.hidden_size // self.persistent_fc2_tile_n)
            if m1_rot_fc1 >= m1_fc2:
                default_w0_fc2_cap = 0
        self.wave0_fc2_cap = int(ovr.get("wave0_fc2_cap", default_w0_fc2_cap))
        self.fallback_tile_n = 128
        self.fallback_stages = 2 if self.max_bits >= 6 else 3
        # Keep self.shared_words and self.blocks_per_sm unchanged from super().__init__
        # so AOT manifest discriminators stay compatible with stock.

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        if self.ernie_sm120:
            policy_tokens: tuple[object, ...] = ("ernie_sm120",)
        elif self.decode_policy_profile != "default":
            policy_tokens = ("k4_mul1_sm120", self.decode_policy_profile)
        else:
            policy_tokens = ()
        return super().__cache_key__ + (
            (
                "sm120_k4_decode_persistent_smallm",
                self.SM120_K4_DECODE_VERSION,
                self.chains,
                self.is_m1_bucket,
                self.persistent_fc1_tile_n,
                self.persistent_fc2_tile_n,
                self.stages_fc1_t0,
                self.stages_fc1_t1,
                self.stages_fc2_t0,
                self.stages_fc2_t1,
                self.a_stages,
                self.persistent_a_slab_bytes,
                self.persistent_ctas_per_sm,
                self.rot_splits,
                self.wait_nanosleep,
                self.fc1_chunk_max,
                self.fc2_chunk_max,
                self.wave0_fc2_cap,
                self.overlap_epilogue,
                self.prefetch_inter_rot,
                self.pack_two_blocks_per_word,
                self.wave_c3_throttle,
                self.live_rows,
                *policy_tokens,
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tier0_experts = cutlass.Int64(tier0_num_experts)
        tier1_experts = cutlass.Int64(tier1_num_experts)
        tier0_fc2 = cutlass.Int64(tier0_fc2_experts)
        tier1_fc2 = cutlass.Int64(tier1_fc2_experts)
        tier0_gate = cutlass.Int64(tier0_gate_experts)
        tier1_gate = cutlass.Int64(tier1_gate_experts)
        tier0_up = cutlass.Int64(tier0_up_experts)
        tier1_up = cutlass.Int64(tier1_up_experts)
        total_experts = tier0_experts + tier1_experts

        h16 = cutlass.Int64(self.hidden_size // 16)
        half_n16 = cutlass.Int64(self.intermediate_size // 16)
        i16 = half_n16
        b0 = cutlass.Int64(8 * self.b0)
        b1 = cutlass.Int64(8 * self.b1)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        if cutlass.const_expr(self.compact_weights):
            t0_w13 = flat(t0_w13_ptr, cutlass.Int64(1))
            t1_w13 = flat(t1_w13_ptr, cutlass.Int64(1))
            t0_w2 = flat(t0_w2_ptr, cutlass.Int64(1))
            t1_w2 = flat(t1_w2_ptr, cutlass.Int64(1))
        else:
            t0_w13 = flat(t0_w13_ptr, (tier0_gate + tier0_up) * h16 * half_n16 * b0)
            t1_w13 = flat(t1_w13_ptr, (tier1_gate + tier1_up) * h16 * half_n16 * b1)
            t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * b0)
            t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * b1)

        if cutlass.const_expr(self.is_fitq):
            t0_w13_global = flat(t0_w13_global_ptr, (tier0_gate + tier0_up) * cutlass.Int64(self.intermediate_size))
            t1_w13_global = flat(t1_w13_global_ptr, (tier1_gate + tier1_up) * cutlass.Int64(self.intermediate_size))
            t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2 * cutlass.Int64(self.hidden_size))
            t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2 * cutlass.Int64(self.hidden_size))
        else:
            t0_w13_global = flat(t0_w13_global_ptr, tier0_experts)
            t1_w13_global = flat(t1_w13_global_ptr, tier1_experts)
            t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2)
            t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2)

        descriptor_map = flat(
            descriptor_map_ptr,
            cutlass.Int64(self.COMPACT_DESCRIPTOR_ROWS if self.compact_weights else 3)
            * total_experts,
        )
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
        needed_state_words = (
            (self.driver.max_m_blocks + 1) // 2
            if self.pack_two_blocks_per_word
            else self.driver.max_m_blocks
        )
        if Int32(_WS_HEADER + needed_state_words) <= ws_cap:
            persistent_ctas = runtime_sms * Int32(self.persistent_ctas_per_sm)
            if cutlass.const_expr(live_rows_ptr is None):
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
                self.persistent_decode_kernel_live(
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
                    live_rows_ptr,
                ).launch(
                    grid=(persistent_ctas, 1, 1),
                    block=[self.persistent_threads, 1, 1],
                    min_blocks_per_mp=self.persistent_ctas_per_sm,
                    stream=stream,
                )
        else:
            # Multi-kernel PDL fallback (only if max_m_blocks + 4 > 4 * runtime_sms).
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
                live_rows_ptr,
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
                live_rows_ptr,
            ).launch(
                grid=(fc1_n_tiles, max_live_blocks, 1),
                block=[128, 1, 1],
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
                    live_rows_ptr,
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
                live_rows_ptr,
            ).launch(
                grid=(fc2_n_tiles, max_live_blocks, 1),
                block=[128, 1, 1],
                use_pdl=True,
                stream=stream,
            )

    # ------------------------------------------------------------------
    # Zero-division hoisted 64-bit B-slab & A-slab loaders (128 threads)
    # ------------------------------------------------------------------

    @cute.jit
    def _hoist_b_slab_offsets(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        tid: Int32,
        n64_k_tiles: cutlass.Constexpr[int] = 0,
    ):
        """Hoist all Int64 per-thread chunk offsets outside the K-loop (zero divisions in loop)."""
        cta_n_blocks = tile_n // 16
        chunks_per_k16 = cta_n_blocks * 2 * bits
        total_chunks = 8 * chunks_per_k16
        iters = (total_chunks + 127) // 128

        b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
        offs = []
        valids = []
        for it in cutlass.range_constexpr(iters):
            rem_tail = total_chunks - it * 128
            if cutlass.const_expr(rem_tail >= 128):
                chunk = Int32(it * 128) + tid
                val = Int32(1)
            else:
                chunk = Int32(it * 128) + (tid & Int32(rem_tail - 1)) if cutlass.const_expr((rem_tail & (rem_tail - 1)) == 0) else (
                    Int32(it * 128) + cutlass.select_(tid < Int32(rem_tail), tid, Int32(0))
                )
                val = (tid < Int32(rem_tail)).to(Int32)
            k16 = chunk // Int32(chunks_per_k16)
            in_k16 = chunk - k16 * Int32(chunks_per_k16)
            if cutlass.const_expr(n64_k_tiles > 0 and tile_n > 64):
                chunks_per_n64 = 8 * bits
                grp = in_k16 // Int32(chunks_per_n64)
                in_grp = in_k16 - grp * Int32(chunks_per_n64)
                off_b = (
                    Int64(grp) * Int64(n64_k_tiles * 4 * 8 * bits)
                    + Int64(k16) * b_k16_stride_u32
                    + Int64(in_grp * 4)
                ) * Int64(4)
            else:
                off_b = (Int64(k16) * b_k16_stride_u32 + Int64(in_k16 * 4)) * Int64(4)
            offs.append(off_b)
            valids.append(val)
        return b_base_addr, offs, valids

    @cute.jit
    def _fetch_b_slab_hoisted(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_addr: Int64,
        b_offs,
        b_valids,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        cta_n_blocks = tile_n // 16
        total_chunks = 8 * cta_n_blocks * 2 * bits
        iters = (total_chunks + 127) // 128
        b_dst_tid = b_stage_base + tid * Int32(16)

        if use_evict_first != Int32(0):
            for it in cutlass.range_constexpr(iters):
                dst = b_dst_tid + Int32(it * 2048)
                src = b_slab_addr + b_offs[it]
                if cutlass.const_expr((it + 1) * 128 <= total_chunks):
                    _cp_async4_l2hint(dst, src, b_l2_policy)
                else:
                    _cp_async4_pred_l2hint(dst, src, b_valids[it], b_l2_policy)
        else:
            for it in cutlass.range_constexpr(iters):
                dst = b_dst_tid + Int32(it * 2048)
                src = b_slab_addr + b_offs[it]
                if cutlass.const_expr((it + 1) * 128 <= total_chunks):
                    cp_async4_shared_global(dst, src)
                else:
                    cp_async4_shared_global_pred(dst, src, b_valids[it])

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

    @cute.jit
    def _ws_state_addr_shift(
        self,
        ws_state_base: Int64,
        rb: Int32,
    ):
        if cutlass.const_expr(self.pack_two_blocks_per_word):
            return (
                ws_state_base + Int64(rb >> Int32(1)) * Int64(4),
                (rb & Int32(1)) << Int32(4),
            )
        return ws_state_base + Int64(rb) * Int64(4), Int32(0)

    # ------------------------------------------------------------------
    # Branchless Activation helper (pair H128 + SiLU/SiTU + H128)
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
        p0 = pack_f32x2_to_f16x2(o0, o1)
        p1 = pack_f32x2_to_f16x2(o2, o3)
        if cutlass.const_expr(self.is_fitq):
            p0, p1 = fitq2_a16_permute_quad_f16x2(p0, p1, lane)
        return p0, p1

    @cute.jit
    def _run_fused_act_block(
        self,
        fc1_base: Int64,
        activated_base: Int64,
        intermediate_rotations: cute.Tensor,
        combined_expert: Int32,
        live_width: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        warp_id: Int32,
        lane: Int32,
    ):
        nblk = live_width >> Int32(7)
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
            u += Int32(4)

    # ------------------------------------------------------------------
    # Disjoint-SMEM epilogue (tile_n in {32, 64}, chains in {2, 4})
    # ------------------------------------------------------------------

    @cute.jit
    def _load_scale_pair_lo_hi(
        self,
        row_scales_addr: Int64,
        col_lo: Int32,
        global_scale_f32: cutlass.Float32,
    ):
        if cutlass.const_expr(self.is_fitq):
            s0, s1 = self._fitq_load_pair(row_scales_addr, col_lo.to(Int64))
            return s0 * global_scale_f32, s1 * global_scale_f32
        return global_scale_f32, global_scale_f32

    @cute.jit
    def _epilogue_store_disjoint(
        self,
        tile_n: cutlass.Constexpr[int],
        fold_off: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc,
        global_scale_f32: cutlass.Float32,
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
        """Disjoint or overlapped-SMEM epilogue for ``tile_n in {32, 64, 128}`` and ``chains in {2, 4}``.

        When ``fold_off == 0`` (single-tile overlapped SMEM), synchronizes all warps
        before reusing ``[0, b_ring_bytes)`` so B/A consumption finishes cleanly first.
        """
        if cutlass.const_expr(fold_off == 0):
            cute.arch.sync_threads()
        fold_base = smem_base + Int32(fold_off)
        row0 = (lane & Int32(3)) << Int32(1)
        row1 = row0 + Int32(1)
        if cutlass.const_expr(self.is_fitq):
            col_lo0 = (lane >> Int32(2)) << Int32(1)
            col_hi0 = col_lo0 + Int32(1)
        else:
            col_lo0 = lane >> Int32(2)
            col_hi0 = col_lo0 + Int32(8)

        if cutlass.const_expr(self.chains == 2):
            if cutlass.const_expr(tile_n == 32):
                # 2 N-warps x 1 frag (16 cols/warp) -> 1024 B fold_base (512 B/warp).
                if warp_row == Int32(1):
                    f_addr = fold_base + (w_n * Int32(32) + lane) * Int32(16)
                    st_shared_v4_f32(f_addr, acc[0][0], acc[1][0], acc[2][0], acc[3][0])
                cute.arch.sync_threads()

                if warp_row == Int32(0):
                    f_addr = fold_base + (w_n * Int32(32) + lane) * Int32(16)
                    f0, f1, f2, f3 = ld_shared_v4_f32(f_addr)
                    cute.arch.sync_warp()

                    half_out_base = fold_base + w_n * Int32(512)
                    tile_col0 = w_n * Int32(16) + col_lo0
                    sc_lo0, sc_hi0 = self._load_scale_pair_lo_hi(row_scales_addr, tile_col0, global_scale_f32)

                    # Stride 24 FP16 (48 B/row -> 384 B <= 512 B), bank-conflict-free!
                    st_shared_f16_from_f32(half_out_base + (row0 * Int32(24) + col_lo0) * Int32(2), (acc[0][0] + f0) * sc_lo0)
                    st_shared_f16_from_f32(half_out_base + (row1 * Int32(24) + col_lo0) * Int32(2), (acc[1][0] + f1) * sc_lo0)
                    st_shared_f16_from_f32(half_out_base + (row0 * Int32(24) + col_hi0) * Int32(2), (acc[2][0] + f2) * sc_hi0)
                    st_shared_f16_from_f32(half_out_base + (row1 * Int32(24) + col_hi0) * Int32(2), (acc[3][0] + f3) * sc_hi0)
                    cute.arch.sync_warp()

                    # 16 lanes store 8 rows x 2 chunks of 8 FP16 (16 B) = 16 cols/warp!
                    row = lane >> Int32(1)
                    c8 = lane & Int32(1)
                    route_idx = cute.arch.shuffle_sync(route_lane, row)
                    if lane < Int32(16) and row < valid_rows:
                        q0, q1, q2, q3 = ld_shared_v4_u32(
                            half_out_base + row * Int32(48) + c8 * Int32(16)
                        )
                        out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                            output_n_tile * Int32(32) + w_n * Int32(16) + c8 * Int32(8)
                        )
                        st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
            elif cutlass.const_expr(tile_n == 64):
                # tile_n == 64: 2 N-warps x 2 frags (32 cols/warp) -> 2048 B fold_base (1024 B/warp).
                if warp_row == Int32(1):
                    for jj in cutlass.range_constexpr(2):
                        f_addr = (
                            fold_base
                            + ((w_n * Int32(2) + Int32(jj)) * Int32(32) + lane) * Int32(16)
                        )
                        st_shared_v4_f32(
                            f_addr,
                            acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                            acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                        )
                cute.arch.sync_threads()

                if warp_row == Int32(0):
                    f_addr0 = fold_base + (w_n * Int32(64) + lane) * Int32(16)
                    f_addr1 = f_addr0 + Int32(512)
                    f0_0, f0_1, f0_2, f0_3 = ld_shared_v4_f32(f_addr0)
                    f1_0, f1_1, f1_2, f1_3 = ld_shared_v4_f32(f_addr1)
                    cute.arch.sync_warp()

                    half_out_base = fold_base + w_n * Int32(1024)
                    col_lo1 = col_lo0 + Int32(16)
                    col_hi1 = col_hi0 + Int32(16)
                    tile_col0 = w_n * Int32(32) + col_lo0

                    sc_lo0, sc_hi0 = self._load_scale_pair_lo_hi(row_scales_addr, tile_col0, global_scale_f32)
                    sc_lo1, sc_hi1 = self._load_scale_pair_lo_hi(row_scales_addr, tile_col0 + Int32(16), global_scale_f32)

                    st_shared_f16_from_f32(half_out_base + (row0 * Int32(40) + col_lo0) * Int32(2), (acc[0][0] + f0_0) * sc_lo0)
                    st_shared_f16_from_f32(half_out_base + (row1 * Int32(40) + col_lo0) * Int32(2), (acc[1][0] + f0_1) * sc_lo0)
                    st_shared_f16_from_f32(half_out_base + (row0 * Int32(40) + col_hi0) * Int32(2), (acc[2][0] + f0_2) * sc_hi0)
                    st_shared_f16_from_f32(half_out_base + (row1 * Int32(40) + col_hi0) * Int32(2), (acc[3][0] + f0_3) * sc_hi0)
                    st_shared_f16_from_f32(half_out_base + (row0 * Int32(40) + col_lo1) * Int32(2), (acc[4][0] + f1_0) * sc_lo1)
                    st_shared_f16_from_f32(half_out_base + (row1 * Int32(40) + col_lo1) * Int32(2), (acc[5][0] + f1_1) * sc_lo1)
                    st_shared_f16_from_f32(half_out_base + (row0 * Int32(40) + col_hi1) * Int32(2), (acc[6][0] + f1_2) * sc_hi1)
                    st_shared_f16_from_f32(half_out_base + (row1 * Int32(40) + col_hi1) * Int32(2), (acc[7][0] + f1_3) * sc_hi1)
                    cute.arch.sync_warp()

                    row = lane >> Int32(2)
                    c8 = lane & Int32(3)
                    route_idx = cute.arch.shuffle_sync(route_lane, row)
                    if row < valid_rows:
                        q0, q1, q2, q3 = ld_shared_v4_u32(
                            half_out_base + row * Int32(80) + c8 * Int32(16)
                        )
                        out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                            output_n_tile * Int32(64) + w_n * Int32(32) + c8 * Int32(8)
                        )
                        st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
        else:
            # 4-chain (tile_k == 128): exact reduction acc[0] + ((acc[1] + acc[3]) + acc[2]).
            # Processes 2 frags (32 cols) per pass for N64, or 1 frag (16 cols) per pass for N32.
            if cutlass.const_expr(tile_n == 32):
                for half in cutlass.range_constexpr(2):
                    if warp_row == Int32(2):
                        st_shared_v4_f32(
                            fold_base + lane * Int32(16),
                            acc[half * 4 + 0][0], acc[half * 4 + 1][0],
                            acc[half * 4 + 2][0], acc[half * 4 + 3][0],
                        )
                    if warp_row == Int32(3):
                        st_shared_v4_f32(
                            fold_base + Int32(512) + lane * Int32(16),
                            acc[half * 4 + 0][0], acc[half * 4 + 1][0],
                            acc[half * 4 + 2][0], acc[half * 4 + 3][0],
                        )
                    cute.arch.sync_threads()
                    if warp_row == Int32(1):
                        w0, w1, w2, w3 = ld_shared_v4_f32(fold_base + lane * Int32(16))
                        r0, r1, r2, r3 = ld_shared_v4_f32(fold_base + Int32(512) + lane * Int32(16))
                        st_shared_v4_f32(
                            fold_base + lane * Int32(16),
                            (acc[half * 4 + 0][0] + r0) + w0,
                            (acc[half * 4 + 1][0] + r1) + w1,
                            (acc[half * 4 + 2][0] + r2) + w2,
                            (acc[half * 4 + 3][0] + r3) + w3,
                        )
                    cute.arch.sync_threads()
                    if warp_row == Int32(0):
                        f0, f1, f2, f3 = ld_shared_v4_f32(fold_base + lane * Int32(16))
                        tile_col0 = Int32(half * 16) + col_lo0
                        sc_lo0, sc_hi0 = self._load_scale_pair_lo_hi(row_scales_addr, tile_col0, global_scale_f32)
                        half_out_base = fold_base + Int32(512)
                        st_shared_f16_from_f32(half_out_base + (row0 * Int32(24) + col_lo0) * Int32(2), (acc[half * 4 + 0][0] + f0) * sc_lo0)
                        st_shared_f16_from_f32(half_out_base + (row1 * Int32(24) + col_lo0) * Int32(2), (acc[half * 4 + 1][0] + f1) * sc_lo0)
                        st_shared_f16_from_f32(half_out_base + (row0 * Int32(24) + col_hi0) * Int32(2), (acc[half * 4 + 2][0] + f2) * sc_hi0)
                        st_shared_f16_from_f32(half_out_base + (row1 * Int32(24) + col_hi0) * Int32(2), (acc[half * 4 + 3][0] + f3) * sc_hi0)
                        cute.arch.sync_warp()
                        row = lane >> Int32(1)
                        c8 = lane & Int32(1)
                        route_idx = cute.arch.shuffle_sync(route_lane, row)
                        if lane < Int32(16) and row < valid_rows:
                            q0, q1, q2, q3 = ld_shared_v4_u32(half_out_base + row * Int32(48) + c8 * Int32(16))
                            out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                                output_n_tile * Int32(32) + Int32(half * 16) + c8 * Int32(8)
                            )
                            st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
                    if cutlass.const_expr(half == 0):
                        cute.arch.sync_threads()
            else:
                col_lo1 = col_lo0 + Int32(16)
                col_hi1 = col_hi0 + Int32(16)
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
                        sc_lo0, sc_hi0 = self._load_scale_pair_lo_hi(row_scales_addr, tile_col0, global_scale_f32)
                        sc_lo1, sc_hi1 = self._load_scale_pair_lo_hi(row_scales_addr, tile_col0 + Int32(16), global_scale_f32)
                        half_out_base = fold_base + Int32(1024)
                        st_shared_f16_from_f32(half_out_base + (row0 * Int32(40) + col_lo0) * Int32(2), (acc[jj0 * 4 + 0][0] + f0_0) * sc_lo0)
                        st_shared_f16_from_f32(half_out_base + (row1 * Int32(40) + col_lo0) * Int32(2), (acc[jj0 * 4 + 1][0] + f0_1) * sc_lo0)
                        st_shared_f16_from_f32(half_out_base + (row0 * Int32(40) + col_hi0) * Int32(2), (acc[jj0 * 4 + 2][0] + f0_2) * sc_hi0)
                        st_shared_f16_from_f32(half_out_base + (row1 * Int32(40) + col_hi0) * Int32(2), (acc[jj0 * 4 + 3][0] + f0_3) * sc_hi0)
                        st_shared_f16_from_f32(half_out_base + (row0 * Int32(40) + col_lo1) * Int32(2), (acc[jj1 * 4 + 0][0] + f1_0) * sc_lo1)
                        st_shared_f16_from_f32(half_out_base + (row1 * Int32(40) + col_lo1) * Int32(2), (acc[jj1 * 4 + 1][0] + f1_1) * sc_lo1)
                        st_shared_f16_from_f32(half_out_base + (row0 * Int32(40) + col_hi1) * Int32(2), (acc[jj1 * 4 + 2][0] + f1_2) * sc_hi1)
                        st_shared_f16_from_f32(half_out_base + (row1 * Int32(40) + col_hi1) * Int32(2), (acc[jj1 * 4 + 3][0] + f1_3) * sc_hi1)
                        cute.arch.sync_warp()
                        row = lane >> Int32(2)
                        c8 = lane & Int32(3)
                        route_idx = cute.arch.shuffle_sync(route_lane, row)
                        if row < valid_rows:
                            q0, q1, q2, q3 = ld_shared_v4_u32(half_out_base + row * Int32(80) + c8 * Int32(16))
                            out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                                output_n_tile * Int32(64) + Int32(half * 32) + c8 * Int32(8)
                            )
                            st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
                    if cutlass.const_expr(half == 0):
                        cute.arch.sync_threads()

    # ------------------------------------------------------------------
    # Multi-tile pipelined persistent GEMM chunk (per-tier stages + A-pin)
    # ------------------------------------------------------------------

    @cute.jit
    def _run_gemm_single_persistent(
        self,
        tile_n: cutlass.Constexpr[int],
        bits: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_slab_bytes: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        fold_off: cutlass.Constexpr[int],
        zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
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
        signal_pdl: Int32,
    ):
        """Streamlined single-tile (n_chunk == 1) pipelined persistent GEMM.

        Zero chunk-loop bookkeeping, incremental 64-bit B pointer advance, unified
        A/B stage ring index, and epilogue placed cleanly outside the K-loop.
        """
        cta_n_blocks = tile_n // 16
        n_frags = (cta_n_blocks // 2) if self.chains == 2 else cta_n_blocks
        b_stage_bytes = _b_stage_bytes_for(tile_n, bits)
        pref = stages - 1
        pow2_stages = (stages & (stages - 1)) == 0
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        fk0 = fk1 = fsck = Uint32(0)
        fsh = ffsh = Int32(0)
        g0_off = g1_off = g2_off = g3_off = g_s0 = g_s1 = Int32(0)
        if cutlass.const_expr(self.is_fitq):
            prev_lane, fk0, fk1, fsck_opt, fsh, ffsh = fitq2_k8_lane_consts(
                lane, self.fitq_code_of(bits)
            )
            fsck = Uint32(0) if cutlass.const_expr(fsck_opt is None) else fsck_opt
        else:
            prev_lane = (lane + Int32(31)) & Int32(31)
            if cutlass.const_expr(bits == 5):
                ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, 5)
                ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, 5)
                g0_off, g1_off = ib0 * Int32(4), ib1 * Int32(4)
                g2_off, g3_off = ia0 * Int32(4), ia1 * Int32(4)
                g_s0, g_s1 = sb, sa
            elif cutlass.const_expr(bits == 6):
                i0, i2, s2_6, delta_6 = trellis256_lane_geom_bits(lane, 0, 8, 6)
                i1 = i0 + Int32(1)
                i1 = i1 - Int32(48) * (i1 >= Int32(48)).to(Int32)
                g0_off, g1_off, g2_off = i0 * Int32(4), i1 * Int32(4), i2 * Int32(4)
                g_s0, g_s1 = s2_6, delta_6
            elif cutlass.const_expr(bits != 4):
                ia_g, ib_g, s2_g, _ = trellis256_lane_geom_bits(lane, 0, 8, bits)
                g0_off, g1_off = ia_g * Int32(4), ib_g * Int32(4)
                g_s0 = s2_g

        a_base = smem_base + Int32(a_off)
        zero16_addr = smem_base + Int32(zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_stage_stride = Int32(a_slab_bytes) if cutlass.const_expr(self.overlap_epilogue) else Int32(0)
        a_sub_stride = Int32(0)
        if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
            if r_ldm == Int32(0) and valid_rows > Int32(0):
                a_rd_base0 = a_base + (k_base << Int32(4))
                a_rd_base1 = a_base + ((k_base + Int32(2)) << Int32(4))
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)
        else:
            if r_ldm < valid_rows:
                a_rd_base0 = a_base + (((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4))
                a_rd_base1 = a_base + (((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4))
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)

        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
            bits, tile_n, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, tid
        )

        in_flight = k_slabs
        if in_flight > Int32(pref):
            in_flight = Int32(pref)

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

        if wait_dep != Int32(0):
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab_hoisted(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()

            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_a_prerot_slab(
                        a_base + Int32(p * a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0, Int32(p),
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                    self._fetch_b_slab_hoisted(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_base_addr + Int64(p) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
                    self._fetch_a_prerot_slab(
                        a_base + Int32(p * a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0, Int32(p),
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        for idx in cutlass.range_constexpr(4 * n_frags):
            acc[idx].fill(0.0)

        b_stage = Int32(0)
        next_s = Int32(pref)
        b_next_addr = b_base_addr + Int64(pref) * b_slab_step_bytes
        s = Int32(0)
        while s < k_slabs:
            if next_s < k_slabs:
                if cutlass.const_expr(pow2_stages):
                    wr_stage = (b_stage + Int32(pref)) & Int32(stages - 1)
                else:
                    wr_stage = b_stage + Int32(pref)
                    if wr_stage >= Int32(stages):
                        wr_stage -= Int32(stages)
                self._fetch_b_slab_hoisted(
                    bits, tile_n, smem_base + wr_stage * Int32(b_stage_bytes), b_next_addr,
                    b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                )
                self._fetch_a_prerot_slab(
                    a_base + wr_stage * Int32(a_slab_bytes),
                    a_row_base0, a_swz_off0, a_valid0, next_s,
                )
                cute.arch.cp_async_commit_group()
                b_next_addr += b_slab_step_bytes
                next_s += Int32(1)

            a_stage_off = b_stage * a_stage_stride
            _consume_slab_sm120_k4(
                self.codebook,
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
                lane,
                prev_lane,
                g0_off,
                g1_off,
                g2_off,
                g3_off,
                g_s0,
                g_s1,
                fk0,
                fk1,
                fsck,
                fsh,
                ffsh,
                self.fitq_code_of(bits),
                acc,
            )

            if cutlass.const_expr(pow2_stages):
                b_stage = (b_stage + Int32(1)) & Int32(stages - 1)
            else:
                b_stage += Int32(1)
                if b_stage == Int32(stages):
                    b_stage = Int32(0)

            s += Int32(1)
            if s < k_slabs:
                _cp_async_wait_rem(k_slabs - Int32(1) - s, pref - 1)
                cute.arch.sync_threads()

        self._epilogue_store_disjoint(
            tile_n,
            fold_off,
            c_tensor_base,
            c_stride_elem,
            acc,
            global_scale_f32,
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

    @cute.jit
    def _run_gemm_chunk_persistent(
        self,
        tile_n: cutlass.Constexpr[int],
        bits: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_stages: cutlass.Constexpr[int],
        a_slab_bytes: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        fold_off: cutlass.Constexpr[int],
        zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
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
        signal_pdl: Int32,
    ):
        cta_n_blocks = tile_n // 16
        n_frags = (cta_n_blocks // 2) if self.chains == 2 else cta_n_blocks
        b_stage_bytes = _b_stage_bytes_for(tile_n, bits)
        tile_u32 = 8 * bits
        pref = stages - 1
        pow2_stages = (stages & (stages - 1)) == 0
        b_tile_step_u32 = Int64(cta_n_blocks * tile_u32)
        b_tile_step_bytes = b_tile_step_u32 * Int64(4)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        # Hoist per-lane decode constants.
        fk0 = fk1 = fsck = Uint32(0)
        fsh = ffsh = Int32(0)
        g0_off = g1_off = g2_off = g3_off = g_s0 = g_s1 = Int32(0)
        if cutlass.const_expr(self.is_fitq):
            prev_lane, fk0, fk1, fsck_opt, fsh, ffsh = fitq2_k8_lane_consts(
                lane, self.fitq_code_of(bits)
            )
            fsck = Uint32(0) if cutlass.const_expr(fsck_opt is None) else fsck_opt
        else:
            prev_lane = (lane + Int32(31)) & Int32(31)
            if cutlass.const_expr(bits == 5):
                ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, 5)
                ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, 5)
                g0_off, g1_off = ib0 * Int32(4), ib1 * Int32(4)
                g2_off, g3_off = ia0 * Int32(4), ia1 * Int32(4)
                g_s0, g_s1 = sb, sa
            elif cutlass.const_expr(bits == 6):
                i0, i2, s2_6, delta_6 = trellis256_lane_geom_bits(lane, 0, 8, 6)
                i1 = i0 + Int32(1)
                i1 = i1 - Int32(48) * (i1 >= Int32(48)).to(Int32)
                g0_off, g1_off, g2_off = i0 * Int32(4), i1 * Int32(4), i2 * Int32(4)
                g_s0, g_s1 = s2_6, delta_6
            elif cutlass.const_expr(bits != 4):
                ia_g, ib_g, s2_g, _ = trellis256_lane_geom_bits(lane, 0, 8, bits)
                g0_off, g1_off = ia_g * Int32(4), ib_g * Int32(4)
                g_s0 = s2_g

        a_base = smem_base + Int32(a_off)
        zero16_addr = smem_base + Int32(zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_stage_stride = Int32(a_slab_bytes) if cutlass.const_expr(self.overlap_epilogue) else Int32(0)
        a_sub_stride = Int32(0)
        if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
            if r_ldm == Int32(0) and valid_rows > Int32(0):
                a_rd_base0 = a_base + (k_base << Int32(4))
                a_rd_base1 = a_base + ((k_base + Int32(2)) << Int32(4))
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)
        else:
            if r_ldm < valid_rows:
                a_rd_base0 = a_base + (((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4))
                a_rd_base1 = a_base + (((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4))
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)

        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
            bits, tile_n, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, tid
        )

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

        total_steps = n_chunk * k_slabs
        pin_a = (k_slabs <= Int32(a_stages)).to(Int32)

        # Prologue step coordinates (zero divisions).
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
            # Prefetch up to (stages - 1) cold B slabs while polling rot/act readiness!
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    if cutlass.const_expr(self.fitq_n64_major):
                        b_tile_delta_p = fitq2_n64_major_chunk_tile_delta_bytes(
                            tile_n, output_n_tile_start, p_cs[p], k_slabs, tile_u32
                        )
                    else:
                        b_tile_delta_p = Int64(p_cs[p]) * b_tile_step_bytes
                    b_addr_p = (
                        b_base_addr
                        + b_tile_delta_p
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    self._fetch_b_slab_hoisted(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    if cutlass.const_expr(self.wait_nanosleep > 0):
                        _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            # Signal dependent topk_sum kernel only AFTER act_ready is satisfied.
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()

            # A prologue now that rot/act is published in L2.
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        a_dst_p = p_ss[p] if cutlass.const_expr(p == 0) else cutlass.select_(pin_a != Int32(0), p_ss[p], Int32(p))
                        self._fetch_a_prerot_slab(
                            a_base + a_dst_p * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0, p_ss[p],
                        )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    if cutlass.const_expr(self.fitq_n64_major):
                        b_tile_delta_p = fitq2_n64_major_chunk_tile_delta_bytes(
                            tile_n, output_n_tile_start, p_cs[p], k_slabs, tile_u32
                        )
                    else:
                        b_tile_delta_p = Int64(p_cs[p]) * b_tile_step_bytes
                    b_addr_p = (
                        b_base_addr
                        + b_tile_delta_p
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    self._fetch_b_slab_hoisted(
                        bits, tile_n, smem_base + Int32(p * b_stage_bytes), b_addr_p,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        a_dst_p = Int32(0) if cutlass.const_expr(p == 0) else cutlass.select_(pin_a != Int32(0), p_ss[p], Int32(p))
                        self._fetch_a_prerot_slab(
                            a_base + a_dst_p * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0, p_ss[p],
                        )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        # Main multi-tile loop.
        b_stage = Int32(0)
        g = Int32(0)
        next_g = Int32(pref)

        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]

        c_idx = Int32(0)
        while c_idx < n_chunk:
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)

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
                    if cutlass.const_expr(self.fitq_n64_major):
                        b_tile_delta_n = fitq2_n64_major_chunk_tile_delta_bytes(
                            tile_n, output_n_tile_start, next_c, k_slabs, tile_u32
                        )
                    else:
                        b_tile_delta_n = Int64(next_c) * b_tile_step_bytes
                    b_addr_n = (
                        b_base_addr
                        + b_tile_delta_n
                        + Int64(next_s) * b_slab_step_bytes
                    )
                    self._fetch_b_slab_hoisted(
                        bits, tile_n, smem_base + wr_b_stage * Int32(b_stage_bytes), b_addr_n,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
                    if pin_a == Int32(0) or next_c == Int32(0):
                        wr_a_stage = cutlass.select_(pin_a != Int32(0), next_s, wr_b_stage)
                        self._fetch_a_prerot_slab(
                            a_base + wr_a_stage * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0, next_s,
                        )
                    cute.arch.cp_async_commit_group()
                    next_g += Int32(1)
                    next_s += Int32(1)
                    if next_s == k_slabs:
                        next_s = Int32(0)
                        next_c += Int32(1)

                a_st = cutlass.select_(pin_a != Int32(0), s, b_stage)
                a_stage_off = a_st * a_stage_stride
                _consume_slab_sm120_k4(
                    self.codebook,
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
                    lane,
                    prev_lane,
                    g0_off,
                    g1_off,
                    g2_off,
                    g3_off,
                    g_s0,
                    g_s1,
                    fk0,
                    fk1,
                    fsck,
                    fsh,
                    ffsh,
                    self.fitq_code_of(bits),
                    acc,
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
                    self._epilogue_store_disjoint(
                        tile_n,
                        fold_off,
                        c_tensor_base,
                        c_stride_elem,
                        acc,
                        global_scale_f32,
                        output_n_tile_start + c_idx,
                        route_lane,
                        valid_rows,
                        smem_base,
                        tid,
                        warp_row,
                        w_n,
                        lane,
                        row_scales_addr + Int64(c_idx) * Int64(tile_n * self.fitq_srow_bytes),
                    )
                    if c_idx + Int32(1) < n_chunk:
                        _cp_async_wait_rem(rem_after, pref - 1)
                        cute.arch.sync_threads()

                g += Int32(1)
                s += Int32(1)
            c_idx += Int32(1)

    # ------------------------------------------------------------------
    # Single-kernel persistent decode body (shared by exact & live-row twins)
    # ------------------------------------------------------------------

    @cute.jit
    def _persistent_decode_body(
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tile_n = self.persistent_tile_n
        fc1_tile_n = self.persistent_fc1_tile_n
        fc2_tile_n = self.persistent_fc2_tile_n
        single_tile_mode = (self.fc1_chunk_max == 1 and self.fc2_chunk_max == 1)
        a_slab_bytes = self.persistent_a_slab_bytes
        rot_splits = self.rot_splits
        rot_ready_half = rot_splits * _HALF_ROT_STEP
        a_off, fold_off, zero16_off, ctrl_off, smem_words = (
            _k4_sm120_persistent_smem_layout(
                fc1_tile_n,
                fc2_tile_n,
                self.b0,
                self.b1,
                self.stages_fc1_t0,
                self.stages_fc1_t1,
                self.stages_fc2_t0,
                self.stages_fc2_t1,
                self.a_stages,
                a_slab_bytes,
                self.chains,
                self.overlap_epilogue,
            )
        )

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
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

        if cutlass.const_expr(not self.overlap_epilogue):
            if tid == Int32(0):
                st_shared_v4_u32(
                    smem_base + Int32(zero16_off),
                    Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                )

        eff_m = load_live_rows(active_m, live_rows_ptr)

        actual_blocks = packed_route_count[Int32(0)].to(Int32) >> Int32(3)
        if actual_blocks > max_live_blocks:
            actual_blocks = max_live_blocks
        if actual_blocks < Int32(0) or eff_m <= Int32(0):
            actual_blocks = Int32(0)

        ws_base = get_ptr_as_int64(workspace, Int64(0))
        ws_state_base = ws_base + Int64(_WS_HEADER * 4)
        pdl_signaled = Int32(0)
        participate = Int32(0)
        active_ctas = persistent_ctas

        if actual_blocks > Int32(0):
            total_experts = tier0_num_experts + tier1_num_experts
            live_routes = eff_m * Int32(self.top_k)

            fc1_half_tiles = self.intermediate_size // fc1_tile_n
            fc1_n_tiles = 2 * fc1_half_tiles
            fc2_n_tiles = self.hidden_size // fc2_tile_n
            rot_nblk = self.hidden_size // 128
            blks_per_chunk = (rot_nblk + rot_splits - 1) // rot_splits

            # Wave-aware adaptive multi-tile chunking (folds away when chunk_max == 1).
            fc1_chunk = Int32(1)
            max_fc1_chk = min(self.fc1_chunk_max, 128 // fc1_tile_n) if self.compact_weights else self.fc1_chunk_max
            if cutlass.const_expr(max_fc1_chk >= 4 and fc1_half_tiles % 4 == 0):
                fc1_t4 = actual_blocks * Int32(fc1_n_tiles // 4)
                fc1_rem4 = fc1_t4 - (fc1_t4 // persistent_ctas) * persistent_ctas
                if fc1_t4 >= persistent_ctas * Int32(2) and (
                    fc1_rem4 == Int32(0)
                    or fc1_rem4 * Int32(2) >= persistent_ctas
                    or fc1_t4 >= persistent_ctas * Int32(4)
                ):
                    fc1_chunk = Int32(4)
            if cutlass.const_expr(max_fc1_chk >= 2 and fc1_half_tiles % 2 == 0):
                if fc1_chunk == Int32(1):
                    fc1_t2 = actual_blocks * Int32(fc1_n_tiles // 2)
                    fc1_rem2 = fc1_t2 - (fc1_t2 // persistent_ctas) * persistent_ctas
                    if fc1_t2 >= persistent_ctas * Int32(2) and (
                        fc1_rem2 == Int32(0)
                        or fc1_rem2 * Int32(2) >= persistent_ctas
                        or fc1_t2 >= persistent_ctas * Int32(4)
                    ):
                        fc1_chunk = Int32(2)
            fc1_tasks_per_block = Int32(fc1_n_tiles) // fc1_chunk

            fc2_chunk = Int32(1)
            can_pin_fc2 = (self.intermediate_size // 128) <= self.a_stages
            if cutlass.const_expr(self.fc2_chunk_max >= 4 and fc2_n_tiles % 4 == 0 and can_pin_fc2):
                fc2_t4 = actual_blocks * Int32(fc2_n_tiles // 4)
                fc2_rem4 = fc2_t4 - (fc2_t4 // persistent_ctas) * persistent_ctas
                if fc2_t4 >= persistent_ctas and (
                    fc2_rem4 == Int32(0)
                    or fc2_rem4 * Int32(2) >= persistent_ctas
                    or fc2_t4 >= persistent_ctas * Int32(3)
                ):
                    fc2_chunk = Int32(4)
            if cutlass.const_expr(self.fc2_chunk_max >= 2 and fc2_n_tiles % 2 == 0):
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
            w0_fc2_limit = total_fc2_tasks
            if cutlass.const_expr(self.wave0_fc2_cap >= 0):
                if Int32(self.wave0_fc2_cap) < w0_fc2_limit:
                    w0_fc2_limit = Int32(self.wave0_fc2_cap)
            total_w0_tasks = total_rot_tasks + total_fc1_tasks + w0_fc2_limit

            # Wave-aware CTA throttling at 4 CTAs/SM: if all Wave-0 tasks fit in one
            # 4-CTA/SM wave, or 4 CTAs/SM strictly reduces FC1+FC2 hardware waves, run
            # all 4*SMs; otherwise drop to 3*SMs (prefix cta < 3*SMs matches SM120
            # round-robin CTA placement -> exact 3 CTAs/SM without tail-wave contention).
            if cutlass.const_expr(self.persistent_ctas_per_sm == 4 and self.wave_c3_throttle):
                if total_w0_tasks > persistent_ctas:
                    c3 = (persistent_ctas * Int32(3)) >> Int32(2)
                    w4 = (
                        (total_fc1_tasks + persistent_ctas - Int32(1)) // persistent_ctas
                        + (total_fc2_tasks + persistent_ctas - Int32(1)) // persistent_ctas
                    )
                    w3 = (
                        (total_fc1_tasks + c3 - Int32(1)) // c3
                        + (total_fc2_tasks + c3 - Int32(1)) // c3
                    )
                    if w4 >= w3:
                        active_ctas = c3
            if total_w0_tasks < active_ctas:
                active_ctas = total_w0_tasks

            if cta < active_ctas:
                participate = Int32(1)
                rot_fc1_end = total_rot_tasks + total_fc1_tasks
                total_tasks = rot_fc1_end + total_fc2_tasks

                rot_gate_base = get_ptr_as_int64(rotation_gate, Int64(0))
                rot_up_base = get_ptr_as_int64(rotation_up, Int64(0))
                fc1_base_ptr = get_ptr_as_int64(fc1, Int64(0))
                activated_base = get_ptr_as_int64(activated, Int64(0))
                fc2_base_ptr = get_ptr_as_int64(fc2, Int64(0))
                b_l2_policy = create_l2_evict_first_policy()

                # Single unified monotonic atomic ticket cursor guarantees strict
                # topological producer-before-consumer claim order (ROT -> FC1 -> FC2)
                # with zero CTA-ID reservation, so ANY resident CTA count R >= 1 and
                # ANY CTA admission order is deadlock-free by construction.
                cache = Int32(0)
                running = Int32(1)
                while running != Int32(0):
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        action_d = Int32(_ACT_EXIT)
                        arg0_d = Int32(0)
                        arg1_d = Int32(0)
                        arg2_d = Int32(0)
                        got_work = Int32(0)
                        while got_work == Int32(0):
                            g = _atomic_add_relaxed_gpu_i32(
                                ws_base + Int64(_WS_ROT_CURSOR * 4), Int32(1)
                            )
                            if g < total_rot_tasks:
                                t = g
                                if cutlass.const_expr(rot_splits == 1):
                                    rb_t, chk_t = t, Int32(0)
                                elif cutlass.const_expr(rot_splits == 4):
                                    rb_t, chk_t = t >> Int32(2), t & Int32(3)
                                elif cutlass.const_expr(rot_splits == 8):
                                    rb_t, chk_t = t >> Int32(3), t & Int32(7)
                                else:
                                    rb_t = t // Int32(rot_splits)
                                    chk_t = t - rb_t * Int32(rot_splits)
                                if (cache & Int32(_CACHE_TAG_MASK)) != rb_t + Int32(1):
                                    ce = block_expert_ids[rb_t].to(Int32)
                                    v = (ce >= Int32(0) and ce < total_experts).to(Int32)
                                    lw = Int32(self.intermediate_size)
                                    if v != Int32(0):
                                        r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                                        if r0 < Int32(0) or r0 >= live_routes:
                                            v = Int32(0)
                                        elif cutlass.const_expr(self.compact_weights):
                                            lw = descriptor_map[
                                                Int64(3) * Int64(total_experts) + Int64(ce)
                                            ].to(Int32)
                                            if lw <= Int32(0):
                                                v = Int32(0)
                                    cache = (
                                        (rb_t + Int32(1))
                                        | (v << Int32(_CACHE_VALID_SHIFT))
                                        | (lw << Int32(_CACHE_LW_SHIFT))
                                    )
                                valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                if valid_blk != Int32(0):
                                    action_d = Int32(_ACT_ROT)
                                    arg0_d = rb_t
                                    arg1_d = chk_t
                                    got_work = Int32(1)
                                else:
                                    ws_rb_t, rb_sh_t = self._ws_state_addr_shift(ws_state_base, rb_t)
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_rb_t,
                                        Int32(_HALF_ROT_STEP) << rb_sh_t,
                                    )
                            elif g < rot_fc1_end:
                                t = g - total_rot_tasks
                                rb_t = t // fc1_tasks_per_block
                                c_t = t - rb_t * fc1_tasks_per_block
                                nt_t = c_t * fc1_chunk
                                if (cache & Int32(_CACHE_TAG_MASK)) != rb_t + Int32(1):
                                    ce = block_expert_ids[rb_t].to(Int32)
                                    v = (ce >= Int32(0) and ce < total_experts).to(Int32)
                                    lw = Int32(self.intermediate_size)
                                    if v != Int32(0):
                                        r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                                        if r0 < Int32(0) or r0 >= live_routes:
                                            v = Int32(0)
                                        elif cutlass.const_expr(self.compact_weights):
                                            lw = descriptor_map[
                                                Int64(3) * Int64(total_experts) + Int64(ce)
                                            ].to(Int32)
                                            if lw <= Int32(0):
                                                v = Int32(0)
                                    cache = (
                                        (rb_t + Int32(1))
                                        | (v << Int32(_CACHE_VALID_SHIFT))
                                        | (lw << Int32(_CACHE_LW_SHIFT))
                                    )
                                valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                lw_t = (cache & Int32(_CACHE_LW_MASK)) >> Int32(_CACHE_LW_SHIFT)
                                active_tile = valid_blk
                                if cutlass.const_expr(self.compact_weights):
                                    if active_tile != Int32(0):
                                        loc_nt = nt_t
                                        if loc_nt >= Int32(fc1_half_tiles):
                                            loc_nt -= Int32(fc1_half_tiles)
                                        if loc_nt * Int32(fc1_tile_n) >= lw_t:
                                            active_tile = Int32(0)
                                if active_tile != Int32(0):
                                    rot_ready = ((cache & Int32(_CACHE_ROT_READY_BIT)) != Int32(0)).to(Int32)
                                    if rot_ready == Int32(0):
                                        ws_rb_t, rb_sh_t = self._ws_state_addr_shift(ws_state_base, rb_t)
                                        st_val = _ld_global_acquire_gpu_i32(ws_rb_t)
                                        if ((st_val >> rb_sh_t) & Int32(_HALF_ROT_MASK)) == Int32(rot_ready_half):
                                            rot_ready = Int32(1)
                                            cache = cache | Int32(_CACHE_ROT_READY_BIT)
                                    action_d = Int32(_ACT_FC1)
                                    arg0_d = rb_t
                                    arg1_d = nt_t
                                    arg2_d = rot_ready
                                    got_work = Int32(1)
                                else:
                                    ws_rb_t, rb_sh_t = self._ws_state_addr_shift(ws_state_base, rb_t)
                                    old_st = _atomic_add_acq_rel_gpu_i32(
                                        ws_rb_t, Int32(1) << rb_sh_t
                                    )
                                    if ((old_st >> rb_sh_t) & Int32(_HALF_FC1_MASK)) + Int32(1) == fc1_tasks_per_block:
                                        if valid_blk != Int32(0):
                                            action_d = Int32(_ACT_ACT_ONLY)
                                            arg0_d = rb_t
                                            got_work = Int32(1)
                                        else:
                                            _atomic_add_acq_rel_gpu_i32(
                                                ws_rb_t,
                                                Int32(_HALF_ACT_READY_BIT) << rb_sh_t,
                                            )
                            elif g < total_tasks:
                                t = g - rot_fc1_end
                                rb_t = t // fc2_tasks_per_block
                                c_t = t - rb_t * fc2_tasks_per_block
                                nt_t = c_t * fc2_chunk
                                if (cache & Int32(_CACHE_TAG_MASK)) != rb_t + Int32(1):
                                    ce = block_expert_ids[rb_t].to(Int32)
                                    v = (ce >= Int32(0) and ce < total_experts).to(Int32)
                                    lw = Int32(self.intermediate_size)
                                    if v != Int32(0):
                                        r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                                        if r0 < Int32(0) or r0 >= live_routes:
                                            v = Int32(0)
                                        elif cutlass.const_expr(self.compact_weights):
                                            lw = descriptor_map[
                                                Int64(3) * Int64(total_experts) + Int64(ce)
                                            ].to(Int32)
                                            if lw <= Int32(0):
                                                v = Int32(0)
                                    cache = (
                                        (rb_t + Int32(1))
                                        | (v << Int32(_CACHE_VALID_SHIFT))
                                        | (lw << Int32(_CACHE_LW_SHIFT))
                                    )
                                valid_blk = (cache & Int32(_CACHE_VALID_BIT)) >> Int32(_CACHE_VALID_SHIFT)
                                if valid_blk != Int32(0):
                                    pdl_now = (t + active_ctas >= total_fc2_tasks).to(Int32)
                                    act_done = ((cache & Int32(_CACHE_ACT_READY_BIT)) != Int32(0)).to(Int32)
                                    if act_done == Int32(0):
                                        ws_rb_t, rb_sh_t = self._ws_state_addr_shift(ws_state_base, rb_t)
                                        st_val = _ld_global_acquire_gpu_i32(ws_rb_t)
                                        if ((st_val >> rb_sh_t) & Int32(_HALF_ACT_READY_BIT)) != Int32(0):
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
                            lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes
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

                        if cutlass.const_expr(blks_per_chunk == 1):
                            blk = blk_start
                            if blk < blk_end and warp_id < valid_rows:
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
                                r_idx = warp_id
                                while r_idx < valid_rows:
                                    route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                                    tok_r = cute.arch.shuffle_sync(tok_lane, r_idx)
                                    x_off = Int64(tok_r) * Int64(self.hidden_size) + Int64(col0)
                                    out_off = Int64(route_r) * Int64(self.hidden_size) + Int64(col0)
                                    xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(rotation_input, x_off))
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
                                    gp0 = pack_f32x2_to_f16x2(gh0, gh1)
                                    gp1 = pack_f32x2_to_f16x2(gh2, gh3)
                                    up0 = pack_f32x2_to_f16x2(uh0, uh1)
                                    up1 = pack_f32x2_to_f16x2(uh2, uh3)
                                    if cutlass.const_expr(self.is_fitq):
                                        gp0, gp1 = fitq2_a16_permute_quad_f16x2(gp0, gp1, lane)
                                        up0, up1 = fitq2_a16_permute_quad_f16x2(up0, up1, lane)
                                    st_global_v2_u32(rot_gate_base + out_off * Int64(2), gp0, gp1)
                                    st_global_v2_u32(rot_up_base + out_off * Int64(2), up0, up1)
                                    r_idx += Int32(4)
                        elif cutlass.const_expr(blks_per_chunk == 2):
                            blk = blk_start + (warp_id & Int32(1))
                            r_start = warp_id >> Int32(1)
                            if blk < blk_end and r_start < valid_rows:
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
                                r_idx = r_start
                                while r_idx < valid_rows:
                                    route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                                    tok_r = cute.arch.shuffle_sync(tok_lane, r_idx)
                                    x_off = Int64(tok_r) * Int64(self.hidden_size) + Int64(col0)
                                    out_off = Int64(route_r) * Int64(self.hidden_size) + Int64(col0)
                                    xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(rotation_input, x_off))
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
                                    gp0 = pack_f32x2_to_f16x2(gh0, gh1)
                                    gp1 = pack_f32x2_to_f16x2(gh2, gh3)
                                    up0 = pack_f32x2_to_f16x2(uh0, uh1)
                                    up1 = pack_f32x2_to_f16x2(uh2, uh3)
                                    if cutlass.const_expr(self.is_fitq):
                                        gp0, gp1 = fitq2_a16_permute_quad_f16x2(gp0, gp1, lane)
                                        up0, up1 = fitq2_a16_permute_quad_f16x2(up0, up1, lane)
                                    st_global_v2_u32(rot_gate_base + out_off * Int64(2), gp0, gp1)
                                    st_global_v2_u32(rot_up_base + out_off * Int64(2), up0, up1)
                                    r_idx += Int32(2)
                        else:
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
                                    gp0 = pack_f32x2_to_f16x2(gh0, gh1)
                                    gp1 = pack_f32x2_to_f16x2(gh2, gh3)
                                    up0 = pack_f32x2_to_f16x2(uh0, uh1)
                                    up1 = pack_f32x2_to_f16x2(uh2, uh3)
                                    if cutlass.const_expr(self.is_fitq):
                                        gp0, gp1 = fitq2_a16_permute_quad_f16x2(gp0, gp1, lane)
                                        up0, up1 = fitq2_a16_permute_quad_f16x2(up0, up1, lane)
                                    st_global_v2_u32(rot_gate_base + out_off * Int64(2), gp0, gp1)
                                    st_global_v2_u32(rot_up_base + out_off * Int64(2), up0, up1)
                                    r_idx += Int32(1)
                                blk += Int32(4)

                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            ws_rb, rb_sh = self._ws_state_addr_shift(ws_state_base, rb)
                            _atomic_add_acq_rel_gpu_i32(
                                ws_rb,
                                Int32(_HALF_ROT_STEP) << rb_sh,
                            )
                    elif action == Int32(_ACT_ACT_ONLY):
                        combined_expert = block_expert_ids[rb].to(Int32)
                        live_width = Int32(self.intermediate_size)
                        if cutlass.const_expr(self.compact_weights):
                            live_width = descriptor_map[
                                Int64(3) * Int64(total_experts) + Int64(combined_expert)
                            ].to(Int32)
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
                        if valid_rows > Int32(0) and live_width > Int32(0):
                            self._run_fused_act_block(
                                fc1_base_ptr,
                                activated_base,
                                intermediate_rotations,
                                combined_expert,
                                live_width,
                                route_lane,
                                valid_rows,
                                warp_id,
                                lane,
                            )
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            ws_rb, rb_sh = self._ws_state_addr_shift(ws_state_base, rb)
                            _atomic_add_acq_rel_gpu_i32(
                                ws_rb,
                                Int32(_HALF_ACT_READY_BIT) << rb_sh,
                            )
                    else:
                        is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                        signal_pdl = Int32(0)
                        if is_fc1_rt == Int32(0):
                            if (arg2 & Int32(2)) != Int32(0) and pdl_signaled == Int32(0):
                                signal_pdl = Int32(1)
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

                        live_width = Int32(self.intermediate_size)
                        weight_offset = Int64(0)
                        if cutlass.const_expr(self.compact_weights):
                            live_width = descriptor_map[
                                Int64(3) * Int64(total_experts) + Int64(combined_expert)
                            ].to(Int32)
                            weight_offset = descriptor_map[
                                (Int64(descriptor_row) + Int64(4)) * Int64(total_experts)
                                + Int64(combined_expert)
                            ].to(Int64)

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

                        descriptor = descriptor_map[
                            Int64(descriptor_row) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int32)

                        if valid_rows > Int32(0) and descriptor >= Int32(0):
                            if cutlass.const_expr(self.prefetch_inter_rot):
                                if is_fc1_rt != Int32(0) and local_n_tile == Int32(0) and proj == Int32(0):
                                    ir_lines = (3 * self.intermediate_size * 2) // 128
                                    ir_base = get_ptr_as_int64(
                                        intermediate_rotations,
                                        Int64(combined_expert) * Int64(3 * self.intermediate_size),
                                    )
                                    for li in cutlass.range_constexpr((ir_lines + 127) // 128):
                                        l_idx = Int32(li * 128) + tid
                                        if l_idx < Int32(ir_lines):
                                            _prefetch_global_l2(ir_base + Int64(l_idx) * Int64(128))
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

                                ws_state_addr, rb_sh = self._ws_state_addr_shift(ws_state_base, rb)
                                a_tensor_base = activated_base
                                a_stride_bytes = Int32(self.intermediate_size * 2)
                                c_tensor_base = fc2_base_ptr
                                c_stride_elem = Int32(self.hidden_size)
                                if cutlass.const_expr(self.fitq_n64_major):
                                    k_slabs = Int32(self.intermediate_size // 128)
                                else:
                                    k_slabs = live_width >> Int32(7)
                                n_chunk = fc2_chunk
                                wait_dep = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                                dep_mask = Int32(_HALF_ACT_READY_BIT) << rb_sh
                                dep_val = Int32(_HALF_ACT_READY_BIT) << rb_sh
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
                                    dep_mask = Int32(_HALF_ROT_MASK) << rb_sh
                                    dep_val = Int32(rot_ready_half) << rb_sh

                                fc1_cta_n_blocks = fc1_tile_n // 16
                                fc2_cta_n_blocks = fc2_tile_n // 16

                                if is_t0:
                                    bits0 = self.b0
                                    tile_u32_0 = 8 * bits0
                                    b_base_0 = Int64(0)
                                    row_scales_addr = Int64(0)
                                    global_scale_f32 = cutlass.Float32(1.0)
                                    b_k16_stride_0 = Int64(0)
                                    b_tile_base_0 = Int64(0)
                                    if is_fc1_rt != Int32(0):
                                        b_base_0 = get_ptr_as_int64(t0_w13, Int64(0))
                                        if cutlass.const_expr(self.is_fitq):
                                            global_scale_f32 = cutlass.Float32(self.t0_fitq_unit)
                                            rs_plane = Int64(tier0_gate_experts) * Int64(self.intermediate_size)
                                            rs_idx = (
                                                Int64(proj) * rs_plane
                                                + Int64(local_expert) * Int64(self.intermediate_size)
                                                + Int64(local_n_tile) * Int64(fc1_tile_n)
                                            )
                                            row_scales_addr = get_ptr_as_int64(t0_w13_global, Int64(0)) + rs_idx * Int64(self.fitq_srow_bytes)
                                        else:
                                            global_scale_f32 = t0_w13_global[local_expert].to(cutlass.Float32)
                                        if cutlass.const_expr(self.compact_weights):
                                            b_k16_stride_0 = (live_width.to(Int64) >> Int64(4)) * Int64(tile_u32_0)
                                            b_tile_base_0 = weight_offset + Int64(local_n_tile) * Int64(fc1_cta_n_blocks * tile_u32_0)
                                        else:
                                            half_n16 = self.intermediate_size // 16
                                            proj_expert_u32 = (self.hidden_size // 16) * half_n16 * tile_u32_0
                                            plane_u32 = Int64(tier0_gate_experts) * Int64(proj_expert_u32)
                                            if cutlass.const_expr(self.fitq_n64_major):
                                                b_k16_stride_0 = Int64(4 * tile_u32_0)
                                                b_tile_base_0 = (
                                                    Int64(proj) * plane_u32
                                                    + Int64(local_expert) * Int64(proj_expert_u32)
                                                    + fitq2_n64_major_tile_offset_u32(
                                                        Int64(0),
                                                        Int64(local_n_tile) * Int64(fc1_cta_n_blocks),
                                                        self.hidden_size // 16,
                                                        half_n16,
                                                        tile_u32_0,
                                                    )
                                                )
                                            else:
                                                b_k16_stride_0 = Int64(half_n16 * tile_u32_0)
                                                b_tile_base_0 = (
                                                    Int64(proj) * plane_u32
                                                    + Int64(local_expert) * Int64(proj_expert_u32)
                                                    + Int64(local_n_tile) * Int64(fc1_cta_n_blocks * tile_u32_0)
                                                )
                                    else:
                                        b_base_0 = get_ptr_as_int64(t0_w2, Int64(0))
                                        if cutlass.const_expr(self.is_fitq):
                                            global_scale_f32 = cutlass.Float32(self.t0_fitq_unit)
                                            rs_idx = (
                                                Int64(local_expert) * Int64(self.hidden_size)
                                                + Int64(output_n_tile) * Int64(fc2_tile_n)
                                            )
                                            row_scales_addr = get_ptr_as_int64(t0_w2_global, Int64(0)) + rs_idx * Int64(self.fitq_srow_bytes)
                                        else:
                                            global_scale_f32 = t0_w2_global[local_expert].to(cutlass.Float32)
                                        n16 = self.hidden_size // 16
                                        if cutlass.const_expr(self.compact_weights):
                                            b_k16_stride_0 = Int64(n16 * tile_u32_0)
                                            b_tile_base_0 = weight_offset + Int64(output_n_tile) * Int64(fc2_cta_n_blocks * tile_u32_0)
                                        else:
                                            expert_u32 = (self.intermediate_size // 16) * n16 * tile_u32_0
                                            if cutlass.const_expr(self.fitq_n64_major):
                                                b_k16_stride_0 = Int64(4 * tile_u32_0)
                                                b_tile_base_0 = (
                                                    Int64(local_expert) * Int64(expert_u32)
                                                    + fitq2_n64_major_tile_offset_u32(
                                                        Int64(0),
                                                        Int64(output_n_tile) * Int64(fc2_cta_n_blocks),
                                                        self.intermediate_size // 16,
                                                        n16,
                                                        tile_u32_0,
                                                    )
                                                )
                                            else:
                                                b_k16_stride_0 = Int64(n16 * tile_u32_0)
                                                b_tile_base_0 = (
                                                    Int64(local_expert) * Int64(expert_u32)
                                                    + Int64(output_n_tile) * Int64(fc2_cta_n_blocks * tile_u32_0)
                                                )
                                    if cutlass.const_expr(
                                        single_tile_mode
                                        and fc1_tile_n == fc2_tile_n
                                        and self.stages_fc1_t0 == self.stages_fc2_t0
                                    ):
                                        self._run_gemm_single_persistent(
                                            fc1_tile_n, bits0, self.stages_fc1_t0, a_slab_bytes,
                                            a_off, fold_off, zero16_off,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            global_scale_f32, output_n_tile,
                                            a_tensor_base, b_base_0, b_tile_base_0, b_k16_stride_0,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_policy,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            row_scales_addr, signal_pdl,
                                        )
                                    elif cutlass.const_expr(single_tile_mode):
                                        if is_fc1_rt != Int32(0):
                                            self._run_gemm_single_persistent(
                                                fc1_tile_n, bits0, self.stages_fc1_t0, a_slab_bytes,
                                                a_off, fold_off, zero16_off,
                                                a_stride_bytes, c_tensor_base, c_stride_elem,
                                                global_scale_f32, output_n_tile,
                                                a_tensor_base, b_base_0, b_tile_base_0, b_k16_stride_0,
                                                k_slabs, route_lane, valid_rows, smem_base,
                                                tid, warp_row, w_n, lane,
                                                use_evict_first, b_l2_policy,
                                                wait_dep, ws_state_addr, dep_mask, dep_val,
                                                row_scales_addr, Int32(0),
                                            )
                                        else:
                                            self._run_gemm_single_persistent(
                                                fc2_tile_n, bits0, self.stages_fc2_t0, a_slab_bytes,
                                                a_off, fold_off, zero16_off,
                                                a_stride_bytes, c_tensor_base, c_stride_elem,
                                                global_scale_f32, output_n_tile,
                                                a_tensor_base, b_base_0, b_tile_base_0, b_k16_stride_0,
                                                k_slabs, route_lane, valid_rows, smem_base,
                                                tid, warp_row, w_n, lane,
                                                use_evict_first, b_l2_policy,
                                                wait_dep, ws_state_addr, dep_mask, dep_val,
                                                row_scales_addr, signal_pdl,
                                            )
                                    elif cutlass.const_expr(
                                        fc1_tile_n == fc2_tile_n
                                        and self.stages_fc1_t0 == self.stages_fc2_t0
                                    ):
                                        self._run_gemm_chunk_persistent(
                                            fc1_tile_n, bits0, self.stages_fc1_t0, self.a_stages, a_slab_bytes,
                                            a_off, fold_off, zero16_off,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            global_scale_f32, output_n_tile, n_chunk,
                                            a_tensor_base, b_base_0, b_tile_base_0, b_k16_stride_0,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_policy,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            row_scales_addr, signal_pdl,
                                        )
                                    else:
                                        if is_fc1_rt != Int32(0):
                                            self._run_gemm_chunk_persistent(
                                                fc1_tile_n, bits0, self.stages_fc1_t0, self.a_stages, a_slab_bytes,
                                                a_off, fold_off, zero16_off,
                                                a_stride_bytes, c_tensor_base, c_stride_elem,
                                                global_scale_f32, output_n_tile, n_chunk,
                                                a_tensor_base, b_base_0, b_tile_base_0, b_k16_stride_0,
                                                k_slabs, route_lane, valid_rows, smem_base,
                                                tid, warp_row, w_n, lane,
                                                use_evict_first, b_l2_policy,
                                                wait_dep, ws_state_addr, dep_mask, dep_val,
                                                row_scales_addr, Int32(0),
                                            )
                                        else:
                                            self._run_gemm_chunk_persistent(
                                                fc2_tile_n, bits0, self.stages_fc2_t0, self.a_stages, a_slab_bytes,
                                                a_off, fold_off, zero16_off,
                                                a_stride_bytes, c_tensor_base, c_stride_elem,
                                                global_scale_f32, output_n_tile, n_chunk,
                                                a_tensor_base, b_base_0, b_tile_base_0, b_k16_stride_0,
                                                k_slabs, route_lane, valid_rows, smem_base,
                                                tid, warp_row, w_n, lane,
                                                use_evict_first, b_l2_policy,
                                                wait_dep, ws_state_addr, dep_mask, dep_val,
                                                row_scales_addr, signal_pdl,
                                            )
                                    if signal_pdl != Int32(0):
                                        pdl_signaled = Int32(1)
                                else:
                                    bits1 = self.b1
                                    tile_u32_1 = 8 * bits1
                                    b_base_1 = Int64(0)
                                    row_scales_addr = Int64(0)
                                    global_scale_f32 = cutlass.Float32(1.0)
                                    b_k16_stride_1 = Int64(0)
                                    b_tile_base_1 = Int64(0)
                                    if is_fc1_rt != Int32(0):
                                        b_base_1 = get_ptr_as_int64(t1_w13, Int64(0))
                                        if cutlass.const_expr(self.is_fitq):
                                            global_scale_f32 = cutlass.Float32(self.t1_fitq_unit)
                                            rs_plane = Int64(tier1_gate_experts) * Int64(self.intermediate_size)
                                            rs_idx = (
                                                Int64(proj) * rs_plane
                                                + Int64(local_expert) * Int64(self.intermediate_size)
                                                + Int64(local_n_tile) * Int64(fc1_tile_n)
                                            )
                                            row_scales_addr = get_ptr_as_int64(t1_w13_global, Int64(0)) + rs_idx * Int64(self.fitq_srow_bytes)
                                        else:
                                            global_scale_f32 = t1_w13_global[local_expert].to(cutlass.Float32)
                                        if cutlass.const_expr(self.compact_weights):
                                            b_k16_stride_1 = (live_width.to(Int64) >> Int64(4)) * Int64(tile_u32_1)
                                            b_tile_base_1 = weight_offset + Int64(local_n_tile) * Int64(fc1_cta_n_blocks * tile_u32_1)
                                        else:
                                            half_n16 = self.intermediate_size // 16
                                            proj_expert_u32 = (self.hidden_size // 16) * half_n16 * tile_u32_1
                                            plane_u32 = Int64(tier1_gate_experts) * Int64(proj_expert_u32)
                                            if cutlass.const_expr(self.fitq_n64_major):
                                                b_k16_stride_1 = Int64(4 * tile_u32_1)
                                                b_tile_base_1 = (
                                                    Int64(proj) * plane_u32
                                                    + Int64(local_expert) * Int64(proj_expert_u32)
                                                    + fitq2_n64_major_tile_offset_u32(
                                                        Int64(0),
                                                        Int64(local_n_tile) * Int64(fc1_cta_n_blocks),
                                                        self.hidden_size // 16,
                                                        half_n16,
                                                        tile_u32_1,
                                                    )
                                                )
                                            else:
                                                b_k16_stride_1 = Int64(half_n16 * tile_u32_1)
                                                b_tile_base_1 = (
                                                    Int64(proj) * plane_u32
                                                    + Int64(local_expert) * Int64(proj_expert_u32)
                                                    + Int64(local_n_tile) * Int64(fc1_cta_n_blocks * tile_u32_1)
                                                )
                                    else:
                                        b_base_1 = get_ptr_as_int64(t1_w2, Int64(0))
                                        if cutlass.const_expr(self.is_fitq):
                                            global_scale_f32 = cutlass.Float32(self.t1_fitq_unit)
                                            rs_idx = (
                                                Int64(local_expert) * Int64(self.hidden_size)
                                                + Int64(output_n_tile) * Int64(fc2_tile_n)
                                            )
                                            row_scales_addr = get_ptr_as_int64(t1_w2_global, Int64(0)) + rs_idx * Int64(self.fitq_srow_bytes)
                                        else:
                                            global_scale_f32 = t1_w2_global[local_expert].to(cutlass.Float32)
                                        n16 = self.hidden_size // 16
                                        if cutlass.const_expr(self.compact_weights):
                                            b_k16_stride_1 = Int64(n16 * tile_u32_1)
                                            b_tile_base_1 = weight_offset + Int64(output_n_tile) * Int64(fc2_cta_n_blocks * tile_u32_1)
                                        else:
                                            expert_u32 = (self.intermediate_size // 16) * n16 * tile_u32_1
                                            if cutlass.const_expr(self.fitq_n64_major):
                                                b_k16_stride_1 = Int64(4 * tile_u32_1)
                                                b_tile_base_1 = (
                                                    Int64(local_expert) * Int64(expert_u32)
                                                    + fitq2_n64_major_tile_offset_u32(
                                                        Int64(0),
                                                        Int64(output_n_tile) * Int64(fc2_cta_n_blocks),
                                                        self.intermediate_size // 16,
                                                        n16,
                                                        tile_u32_1,
                                                    )
                                                )
                                            else:
                                                b_k16_stride_1 = Int64(n16 * tile_u32_1)
                                                b_tile_base_1 = (
                                                    Int64(local_expert) * Int64(expert_u32)
                                                    + Int64(output_n_tile) * Int64(fc2_cta_n_blocks * tile_u32_1)
                                                )
                                    if cutlass.const_expr(
                                        single_tile_mode
                                        and fc1_tile_n == fc2_tile_n
                                        and self.stages_fc1_t1 == self.stages_fc2_t1
                                    ):
                                        self._run_gemm_single_persistent(
                                            fc1_tile_n, bits1, self.stages_fc1_t1, a_slab_bytes,
                                            a_off, fold_off, zero16_off,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            global_scale_f32, output_n_tile,
                                            a_tensor_base, b_base_1, b_tile_base_1, b_k16_stride_1,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_policy,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            row_scales_addr, signal_pdl,
                                        )
                                    elif cutlass.const_expr(single_tile_mode):
                                        if is_fc1_rt != Int32(0):
                                            self._run_gemm_single_persistent(
                                                fc1_tile_n, bits1, self.stages_fc1_t1, a_slab_bytes,
                                                a_off, fold_off, zero16_off,
                                                a_stride_bytes, c_tensor_base, c_stride_elem,
                                                global_scale_f32, output_n_tile,
                                                a_tensor_base, b_base_1, b_tile_base_1, b_k16_stride_1,
                                                k_slabs, route_lane, valid_rows, smem_base,
                                                tid, warp_row, w_n, lane,
                                                use_evict_first, b_l2_policy,
                                                wait_dep, ws_state_addr, dep_mask, dep_val,
                                                row_scales_addr, Int32(0),
                                            )
                                        else:
                                            self._run_gemm_single_persistent(
                                                fc2_tile_n, bits1, self.stages_fc2_t1, a_slab_bytes,
                                                a_off, fold_off, zero16_off,
                                                a_stride_bytes, c_tensor_base, c_stride_elem,
                                                global_scale_f32, output_n_tile,
                                                a_tensor_base, b_base_1, b_tile_base_1, b_k16_stride_1,
                                                k_slabs, route_lane, valid_rows, smem_base,
                                                tid, warp_row, w_n, lane,
                                                use_evict_first, b_l2_policy,
                                                wait_dep, ws_state_addr, dep_mask, dep_val,
                                                row_scales_addr, signal_pdl,
                                            )
                                    elif cutlass.const_expr(
                                        fc1_tile_n == fc2_tile_n
                                        and self.stages_fc1_t1 == self.stages_fc2_t1
                                    ):
                                        self._run_gemm_chunk_persistent(
                                            fc1_tile_n, bits1, self.stages_fc1_t1, self.a_stages, a_slab_bytes,
                                            a_off, fold_off, zero16_off,
                                            a_stride_bytes, c_tensor_base, c_stride_elem,
                                            global_scale_f32, output_n_tile, n_chunk,
                                            a_tensor_base, b_base_1, b_tile_base_1, b_k16_stride_1,
                                            k_slabs, route_lane, valid_rows, smem_base,
                                            tid, warp_row, w_n, lane,
                                            use_evict_first, b_l2_policy,
                                            wait_dep, ws_state_addr, dep_mask, dep_val,
                                            row_scales_addr, signal_pdl,
                                        )
                                    else:
                                        if is_fc1_rt != Int32(0):
                                            self._run_gemm_chunk_persistent(
                                                fc1_tile_n, bits1, self.stages_fc1_t1, self.a_stages, a_slab_bytes,
                                                a_off, fold_off, zero16_off,
                                                a_stride_bytes, c_tensor_base, c_stride_elem,
                                                global_scale_f32, output_n_tile, n_chunk,
                                                a_tensor_base, b_base_1, b_tile_base_1, b_k16_stride_1,
                                                k_slabs, route_lane, valid_rows, smem_base,
                                                tid, warp_row, w_n, lane,
                                                use_evict_first, b_l2_policy,
                                                wait_dep, ws_state_addr, dep_mask, dep_val,
                                                row_scales_addr, Int32(0),
                                            )
                                        else:
                                            self._run_gemm_chunk_persistent(
                                                fc2_tile_n, bits1, self.stages_fc2_t1, self.a_stages, a_slab_bytes,
                                                a_off, fold_off, zero16_off,
                                                a_stride_bytes, c_tensor_base, c_stride_elem,
                                                global_scale_f32, output_n_tile, n_chunk,
                                                a_tensor_base, b_base_1, b_tile_base_1, b_k16_stride_1,
                                                k_slabs, route_lane, valid_rows, smem_base,
                                                tid, warp_row, w_n, lane,
                                                use_evict_first, b_l2_policy,
                                                wait_dep, ws_state_addr, dep_mask, dep_val,
                                                row_scales_addr, signal_pdl,
                                            )
                                    if signal_pdl != Int32(0):
                                        pdl_signaled = Int32(1)

                        if is_fc1_rt != Int32(0):
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                ws_rb, rb_sh = self._ws_state_addr_shift(ws_state_base, rb)
                                old_st = _atomic_add_acq_rel_gpu_i32(
                                    ws_rb, Int32(1) << rb_sh
                                )
                                is_last = (
                                    ((old_st >> rb_sh) & Int32(_HALF_FC1_MASK)) + Int32(1) == fc1_tasks_per_block
                                ).to(Int32)
                                st_shared_i32(smem_base + Int32(ctrl_off + 0), is_last)
                            cute.arch.sync_threads()
                            if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 0)) != Int32(0):
                                if valid_rows > Int32(0) and live_width > Int32(0):
                                    self._run_fused_act_block(
                                        fc1_base_ptr,
                                        activated_base,
                                        intermediate_rotations,
                                        combined_expert,
                                        live_width,
                                        route_lane,
                                        valid_rows,
                                        warp_id,
                                        lane,
                                    )
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    ws_rb, rb_sh = self._ws_state_addr_shift(ws_state_base, rb)
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_rb,
                                        Int32(_HALF_ACT_READY_BIT) << rb_sh,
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
                st_shared_i32(
                    smem_base + Int32(ctrl_off + 0),
                    (old_exit + Int32(1) == active_ctas).to(Int32),
                )
            cute.arch.sync_threads()
            if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 0)) != Int32(0):
                state_words_reset = (
                    ((actual_blocks + Int32(1)) >> Int32(1))
                    if cutlass.const_expr(self.pack_two_blocks_per_word)
                    else actual_blocks
                )
                total_reset = Int32(_WS_HEADER) + state_words_reset
                idx = tid
                while idx < total_reset:
                    _st_global_relaxed_gpu_i32(ws_base + Int64(idx) * Int64(4), Int32(0))
                    idx += Int32(self.persistent_threads)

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
        self._persistent_decode_body(
            rotation_input, rotation_gate, rotation_up, gate_suh, up_suh,
            t0_w13, t0_w2, t0_w13_global, t0_w2_global,
            t1_w13, t1_w2, t1_w13_global, t1_w2_global,
            fc1, activated, fc2, intermediate_rotations, workspace,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_gate_experts, tier1_gate_experts,
            tier0_up_experts, tier1_up_experts,
            tier0_fc2_experts, tier1_fc2_experts,
            active_m, max_live_blocks, persistent_ctas, None,
        )

    @cute.kernel
    def persistent_decode_kernel_live(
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
        live_rows_ptr: cute.Pointer,
    ):
        self._persistent_decode_body(
            rotation_input, rotation_gate, rotation_up, gate_suh, up_suh,
            t0_w13, t0_w2, t0_w13_global, t0_w2_global,
            t1_w13, t1_w2, t1_w13_global, t1_w2_global,
            fc1, activated, fc2, intermediate_rotations, workspace,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_gate_experts, tier1_gate_experts,
            tier0_up_experts, tier1_up_experts,
            tier0_fc2_experts, tier1_fc2_experts,
            active_m, max_live_blocks, persistent_ctas, live_rows_ptr,
        )

    # ------------------------------------------------------------------
    # Multi-kernel PDL fallback (only if max_m_blocks + 4 > 4 * runtime_sms)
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tile_n = self.fallback_tile_n  # 128
        stages = self.fallback_stages  # 2 or 3
        n_frags = 4 if self.chains == 2 else 8
        b_stage_bytes, a_off, fold_off, smem_words = _k4_sm120_fallback_smem_layout(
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

        eff_m = load_live_rows(active_m, live_rows_ptr)
        actual_blocks = packed_route_count[Int32(0)].to(Int32) >> Int32(3)
        if actual_blocks < Int32(0) or eff_m <= Int32(0):
            actual_blocks = Int32(0)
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

                live_width = Int32(self.intermediate_size)
                weight_offset = Int64(0)
                if cutlass.const_expr(self.compact_weights):
                    live_width = descriptor_map[
                        Int64(3) * Int64(total_experts) + Int64(combined_expert)
                    ].to(Int32)
                    weight_offset = descriptor_map[
                        (Int64(descriptor_row) + Int64(4)) * Int64(total_experts)
                        + Int64(combined_expert)
                    ].to(Int64)

                live_routes = eff_m * Int32(self.top_k)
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

                tile_in_bounds = (live_width > Int32(0)).to(Int32)
                if cutlass.const_expr(is_fc1 and self.compact_weights):
                    if local_n_tile * Int32(tile_n) >= live_width:
                        tile_in_bounds = Int32(0)

                if valid_rows > Int32(0) and tile_in_bounds != Int32(0):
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
                            k_slabs = Int32(self.hidden_size // 128) if cutlass.const_expr(is_fc1) else (live_width >> Int32(7))

                            acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
                            for idx in cutlass.range_constexpr(4 * n_frags):
                                acc[idx].fill(0.0)

                            cta_n_blocks = tile_n // 16
                            global_scale_f32 = cutlass.Float32(1.0)
                            row_scales_addr = Int64(0)

                            for t_idx in cutlass.range_constexpr(2):
                                take = is_t0 if cutlass.const_expr(t_idx == 0) else (not is_t0)
                                if take:
                                    bits_t = self.b0 if cutlass.const_expr(t_idx == 0) else self.b1
                                    t_b = t0_b if cutlass.const_expr(t_idx == 0) else t1_b
                                    t_g = t0_global if cutlass.const_expr(t_idx == 0) else t1_global
                                    gate_cnt = tier0_bound0 if cutlass.const_expr(t_idx == 0) else tier1_bound0
                                    tile_u32 = 8 * bits_t
                                    if cutlass.const_expr(self.is_fitq):
                                        global_scale_f32 = cutlass.Float32(
                                            self.t0_fitq_unit if cutlass.const_expr(t_idx == 0) else self.t1_fitq_unit
                                        )
                                        if cutlass.const_expr(is_fc1):
                                            rs_plane = Int64(gate_cnt) * Int64(self.intermediate_size)
                                            rs_idx = (
                                                Int64(proj) * rs_plane
                                                + Int64(local_expert) * Int64(self.intermediate_size)
                                                + Int64(local_n_tile) * Int64(tile_n)
                                            )
                                        else:
                                            rs_idx = (
                                                Int64(local_expert) * Int64(self.hidden_size)
                                                + Int64(output_n_tile) * Int64(tile_n)
                                            )
                                        row_scales_addr = get_ptr_as_int64(t_g, Int64(0)) + rs_idx * Int64(self.fitq_srow_bytes)
                                    else:
                                        global_scale_f32 = t_g[local_expert].to(cutlass.Float32)

                                    if cutlass.const_expr(is_fc1):
                                        if cutlass.const_expr(self.compact_weights):
                                            b_k16_stride = (live_width.to(Int64) >> Int64(4)) * Int64(tile_u32)
                                            b_tile_base = weight_offset + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32)
                                        else:
                                            half_n16 = self.intermediate_size // 16
                                            proj_expert_u32 = (self.hidden_size // 16) * half_n16 * tile_u32
                                            plane_u32 = Int64(gate_cnt) * Int64(proj_expert_u32)
                                            if cutlass.const_expr(self.fitq_n64_major):
                                                b_k16_stride = Int64(4 * tile_u32)
                                                b_tile_base = (
                                                    Int64(proj) * plane_u32
                                                    + Int64(local_expert) * Int64(proj_expert_u32)
                                                    + fitq2_n64_major_tile_offset_u32(
                                                        Int64(0),
                                                        Int64(local_n_tile) * Int64(cta_n_blocks),
                                                        self.hidden_size // 16,
                                                        half_n16,
                                                        tile_u32,
                                                    )
                                                )
                                            else:
                                                b_k16_stride = Int64(half_n16 * tile_u32)
                                                b_tile_base = (
                                                    Int64(proj) * plane_u32
                                                    + Int64(local_expert) * Int64(proj_expert_u32)
                                                    + Int64(local_n_tile) * Int64(cta_n_blocks * tile_u32)
                                                )
                                    else:
                                        n16 = self.hidden_size // 16
                                        if cutlass.const_expr(self.compact_weights):
                                            b_k16_stride = Int64(n16 * tile_u32)
                                            b_tile_base = weight_offset + Int64(output_n_tile) * Int64(cta_n_blocks * tile_u32)
                                        else:
                                            expert_u32 = (self.intermediate_size // 16) * n16 * tile_u32
                                            if cutlass.const_expr(self.fitq_n64_major):
                                                b_k16_stride = Int64(4 * tile_u32)
                                                b_tile_base = (
                                                    Int64(local_expert) * Int64(expert_u32)
                                                    + fitq2_n64_major_tile_offset_u32(
                                                        Int64(0),
                                                        Int64(output_n_tile) * Int64(cta_n_blocks),
                                                        self.intermediate_size // 16,
                                                        n16,
                                                        tile_u32,
                                                    )
                                                )
                                            else:
                                                b_k16_stride = Int64(n16 * tile_u32)
                                                b_tile_base = (
                                                    Int64(local_expert) * Int64(expert_u32)
                                                    + Int64(output_n_tile) * Int64(cta_n_blocks * tile_u32)
                                                )
                                    b_tensor_base = get_ptr_as_int64(t_b, Int64(0))
                                    b_slab_step_bytes = Int64(8) * b_k16_stride * Int64(4)
                                    if cutlass.const_expr(self.fitq_n64_major):
                                        fb_n64_k_tiles = (
                                            self.hidden_size // 16 if is_fc1 else self.intermediate_size // 16
                                        )
                                        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
                                            bits_t, tile_n, b_tensor_base, b_tile_base, b_k16_stride, tid, fb_n64_k_tiles
                                        )
                                    else:
                                        b_base_addr, b_offs, b_valids = self._hoist_b_slab_offsets(
                                            bits_t, tile_n, b_tensor_base, b_tile_base, b_k16_stride, tid
                                        )

                                    fk0 = fk1 = fsck = Uint32(0)
                                    fsh = ffsh = Int32(0)
                                    g0_off = g1_off = g2_off = g3_off = g_s0 = g_s1 = Int32(0)
                                    if cutlass.const_expr(self.is_fitq):
                                        prev_lane, fk0, fk1, fsck_opt, fsh, ffsh = fitq2_k8_lane_consts(
                                            lane, self.fitq_code_of(bits_t)
                                        )
                                        fsck = Uint32(0) if cutlass.const_expr(fsck_opt is None) else fsck_opt
                                    else:
                                        prev_lane = (lane + Int32(31)) & Int32(31)
                                        if cutlass.const_expr(bits_t == 5):
                                            ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, 5)
                                            ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, 5)
                                            g0_off, g1_off = ib0 * Int32(4), ib1 * Int32(4)
                                            g2_off, g3_off = ia0 * Int32(4), ia1 * Int32(4)
                                            g_s0, g_s1 = sb, sa
                                        elif cutlass.const_expr(bits_t == 6):
                                            i0, i2, s2_6, delta_6 = trellis256_lane_geom_bits(lane, 0, 8, 6)
                                            i1 = i0 + Int32(1)
                                            i1 = i1 - Int32(48) * (i1 >= Int32(48)).to(Int32)
                                            g0_off, g1_off, g2_off = i0 * Int32(4), i1 * Int32(4), i2 * Int32(4)
                                            g_s0, g_s1 = s2_6, delta_6
                                        elif cutlass.const_expr(bits_t != 4):
                                            ia_g, ib_g, s2_g, _ = trellis256_lane_geom_bits(lane, 0, 8, bits_t)
                                            g0_off, g1_off = ia_g * Int32(4), ib_g * Int32(4)
                                            g_s0 = s2_g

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

                                    pref = stages - 1
                                    for p in cutlass.range_constexpr(pref):
                                        if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                                            self._fetch_b_slab_hoisted(
                                                bits_t, tile_n, smem_base + Int32(p * b_stage_bytes),
                                                b_base_addr + Int64(p) * b_slab_step_bytes,
                                                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                                            )
                                    cute.arch.cp_async_commit_group()
                                    cute.arch.griddepcontrol_wait()
                                    cute.arch.griddepcontrol_launch_dependents()
                                    pdl_signaled = Int32(1)

                                    in_fl = k_slabs
                                    if in_fl > Int32(pref):
                                        in_fl = Int32(pref)
                                    for p in cutlass.range_constexpr(pref):
                                        if cutlass.const_expr(p == 0) or Int32(p) < k_slabs:
                                            self._fetch_a_prerot_slab(
                                                a_base + Int32(p * _A_SLAB_BYTES_FULL),
                                                a_row_base0, a_swz_off0, a_valid0, Int32(p),
                                            )
                                            cute.arch.cp_async_commit_group()
                                    _cp_async_wait_rem(in_fl - Int32(1), pref - 1)
                                    cute.arch.sync_threads()

                                    stage = Int32(0)
                                    s = Int32(0)
                                    while s < k_slabs:
                                        wr_stage = stage + Int32(pref)
                                        if wr_stage >= Int32(stages):
                                            wr_stage -= Int32(stages)
                                        nxt = s + Int32(pref)
                                        if nxt < k_slabs:
                                            self._fetch_b_slab_hoisted(
                                                bits_t, tile_n, smem_base + wr_stage * Int32(b_stage_bytes),
                                                b_base_addr + Int64(nxt) * b_slab_step_bytes,
                                                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                                            )
                                            self._fetch_a_prerot_slab(
                                                a_base + wr_stage * Int32(_A_SLAB_BYTES_FULL),
                                                a_row_base0, a_swz_off0, a_valid0, nxt,
                                            )
                                            cute.arch.cp_async_commit_group()

                                        a_stage_off = stage * a_stage_stride
                                        _consume_slab_sm120_k4(
                                            self.codebook, bits_t, tile_n, n_frags, self.chains,
                                            smem_base + stage * Int32(b_stage_bytes),
                                            a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                                            a_sub_stride, warp_row, w_n, lane, prev_lane,
                                            g0_off, g1_off, g2_off, g3_off, g_s0, g_s1,
                                            fk0, fk1, fsck, fsh, ffsh,
                                            self.fitq_code_of(bits_t), acc,
                                        )
                                        if s + Int32(1) < k_slabs:
                                            _cp_async_wait_rem(k_slabs - Int32(2) - s, pref - 1)
                                            cute.arch.sync_threads()
                                        stage += Int32(1)
                                        if stage == Int32(stages):
                                            stage = Int32(0)
                                        s += Int32(1)

                            cute.arch.sync_threads()
                            self._epilogue_store_fallback_n128(
                                fold_off, c_tensor_base, c_stride_elem, acc,
                                global_scale_f32, output_n_tile, route_lane, valid_rows,
                                smem_base, tid, warp_row, w_n, lane, row_scales_addr,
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
                            if valid_rows > Int32(0) and live_width > Int32(0):
                                self._run_fused_act_block(
                                    get_ptr_as_int64(c_flat, Int64(0)),
                                    get_ptr_as_int64(activated, Int64(0)),
                                    intermediate_rotations,
                                    combined_expert,
                                    live_width,
                                    route_lane,
                                    valid_rows,
                                    warp_id,
                                    lane,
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
        global_scale_f32: cutlass.Float32,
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
        fold_base = smem_base + Int32(fold_off)
        out_base = smem_base
        out_stride_elem = tile_n + 8
        row0 = (lane & Int32(3)) << Int32(1)
        row1 = row0 + Int32(1)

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
                if cutlass.const_expr(self.is_fitq):
                    col_base = w_n * Int32(64) + ((lane >> Int32(2)) << Int32(1))
                else:
                    col_base = w_n * Int32(64) + (lane >> Int32(2))
                for jj in cutlass.range_constexpr(4):
                    f_addr = fold_base + ((w_n * Int32(4) + Int32(jj)) * Int32(32) + lane) * Int32(16)
                    f0, f1, f2, f3 = ld_shared_v4_f32(f_addr)
                    col_lo = col_base + Int32(jj * 16)
                    col_hi = col_lo + Int32(1 if self.is_fitq else 8)
                    sc_lo, sc_hi = self._load_scale_pair_lo_hi(row_scales_addr, col_lo, global_scale_f32)
                    st_shared_f16_from_f32(out_base + (row0 * Int32(out_stride_elem) + col_lo) * Int32(2), (acc[jj * 4 + 0][0] + f0) * sc_lo)
                    st_shared_f16_from_f32(out_base + (row1 * Int32(out_stride_elem) + col_lo) * Int32(2), (acc[jj * 4 + 1][0] + f1) * sc_lo)
                    st_shared_f16_from_f32(out_base + (row0 * Int32(out_stride_elem) + col_hi) * Int32(2), (acc[jj * 4 + 2][0] + f2) * sc_hi)
                    st_shared_f16_from_f32(out_base + (row1 * Int32(out_stride_elem) + col_hi) * Int32(2), (acc[jj * 4 + 3][0] + f3) * sc_hi)
            cute.arch.sync_threads()
        else:
            for p in cutlass.range_constexpr(4):
                jj0, jj1 = 2 * p, 2 * p + 1
                if warp_row == Int32(2):
                    st_shared_v4_f32(fold_base + lane * Int32(16), acc[jj0 * 4 + 0][0], acc[jj0 * 4 + 1][0], acc[jj0 * 4 + 2][0], acc[jj0 * 4 + 3][0])
                    st_shared_v4_f32(fold_base + Int32(512) + lane * Int32(16), acc[jj1 * 4 + 0][0], acc[jj1 * 4 + 1][0], acc[jj1 * 4 + 2][0], acc[jj1 * 4 + 3][0])
                if warp_row == Int32(3):
                    st_shared_v4_f32(fold_base + Int32(1024) + lane * Int32(16), acc[jj0 * 4 + 0][0], acc[jj0 * 4 + 1][0], acc[jj0 * 4 + 2][0], acc[jj0 * 4 + 3][0])
                    st_shared_v4_f32(fold_base + Int32(1536) + lane * Int32(16), acc[jj1 * 4 + 0][0], acc[jj1 * 4 + 1][0], acc[jj1 * 4 + 2][0], acc[jj1 * 4 + 3][0])
                cute.arch.sync_threads()
                if warp_row == Int32(1):
                    w0_0, w0_1, w0_2, w0_3 = ld_shared_v4_f32(fold_base + lane * Int32(16))
                    r0_0, r0_1, r0_2, r0_3 = ld_shared_v4_f32(fold_base + Int32(1024) + lane * Int32(16))
                    st_shared_v4_f32(fold_base + lane * Int32(16), (acc[jj0 * 4 + 0][0] + r0_0) + w0_0, (acc[jj0 * 4 + 1][0] + r0_1) + w0_1, (acc[jj0 * 4 + 2][0] + r0_2) + w0_2, (acc[jj0 * 4 + 3][0] + r0_3) + w0_3)
                    w1_0, w1_1, w1_2, w1_3 = ld_shared_v4_f32(fold_base + Int32(512) + lane * Int32(16))
                    r1_0, r1_1, r1_2, r1_3 = ld_shared_v4_f32(fold_base + Int32(1536) + lane * Int32(16))
                    st_shared_v4_f32(fold_base + Int32(512) + lane * Int32(16), (acc[jj1 * 4 + 0][0] + r1_0) + w1_0, (acc[jj1 * 4 + 1][0] + r1_1) + w1_1, (acc[jj1 * 4 + 2][0] + r1_2) + w1_2, (acc[jj1 * 4 + 3][0] + r1_3) + w1_3)
                cute.arch.sync_threads()
                if warp_row == Int32(0):
                    for sub_j in cutlass.range_constexpr(2):
                        jj = jj0 + sub_j
                        f0, f1, f2, f3 = ld_shared_v4_f32(fold_base + Int32(sub_j * 512) + lane * Int32(16))
                        if cutlass.const_expr(self.is_fitq):
                            col_lo = Int32(jj * 16) + ((lane >> Int32(2)) << Int32(1))
                            col_hi = col_lo + Int32(1)
                        else:
                            col_lo = Int32(jj * 16) + (lane >> Int32(2))
                            col_hi = col_lo + Int32(8)
                        sc_lo, sc_hi = self._load_scale_pair_lo_hi(row_scales_addr, col_lo, global_scale_f32)
                        st_shared_f16_from_f32(out_base + (row0 * Int32(out_stride_elem) + col_lo) * Int32(2), (acc[jj * 4 + 0][0] + f0) * sc_lo)
                        st_shared_f16_from_f32(out_base + (row1 * Int32(out_stride_elem) + col_lo) * Int32(2), (acc[jj * 4 + 1][0] + f1) * sc_lo)
                        st_shared_f16_from_f32(out_base + (row0 * Int32(out_stride_elem) + col_hi) * Int32(2), (acc[jj * 4 + 2][0] + f2) * sc_hi)
                        st_shared_f16_from_f32(out_base + (row1 * Int32(out_stride_elem) + col_hi) * Int32(2), (acc[jj * 4 + 3][0] + f3) * sc_hi)
                cute.arch.sync_threads()

        row = tid >> Int32(4)
        c8 = tid & Int32(15)
        route_idx = cute.arch.shuffle_sync(route_lane, row)
        if row < valid_rows:
            q0, q1, q2, q3 = ld_shared_v4_u32(out_base + (row * Int32(out_stride_elem) + c8 * Int32(8)) * Int32(2))
            out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(output_n_tile * Int32(tile_n) + c8 * Int32(8))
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        self._fallback_gemm_tile_body(
            True, rotation_gate, rotation_up,
            t0_w13, t0_w13_global, t1_w13, t1_w13_global,
            fc1, activated, intermediate_rotations, workspace,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_gate_experts, tier1_gate_experts,
            tier0_up_experts, tier1_up_experts,
            active_m, do_fused_act, live_rows_ptr,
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        self._fallback_gemm_tile_body(
            False, activated, activated,
            t0_w2, t0_w2_global, t1_w2, t1_w2_global,
            fc2, activated, activated, packed_route_count,
            packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_fc2_experts, tier1_fc2_experts,
            tier0_fc2_experts, tier1_fc2_experts,
            active_m, Int32(0), live_rows_ptr,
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        unit = cta * Int32(8) + (tid >> Int32(5))

        nblk = Int32(self.hidden_size // 128)
        eff_m = load_live_rows(active_m, live_rows_ptr)
        total_units = eff_m * Int32(self.top_k) * nblk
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
                gp0 = pack_f32x2_to_f16x2(gh0, gh1)
                gp1 = pack_f32x2_to_f16x2(gh2, gh3)
                up0 = pack_f32x2_to_f16x2(uh0, uh1)
                up1 = pack_f32x2_to_f16x2(uh2, uh3)
                if cutlass.const_expr(self.is_fitq):
                    gp0, gp1 = fitq2_a16_permute_quad_f16x2(gp0, gp1, lane)
                    up0, up1 = fitq2_a16_permute_quad_f16x2(up0, up1, lane)
                st_global_v2_u32(get_ptr_as_int64(a_gate, out_off), gp0, gp1)
                st_global_v2_u32(get_ptr_as_int64(a_up, out_off), up0, up1)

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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        unit = cta * Int32(4) + (tid >> Int32(5))

        nblk = Int32(self.intermediate_size // 128)
        eff_m = load_live_rows(active_m, live_rows_ptr)
        total_units = eff_m * Int32(self.top_k) * nblk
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
                live_width = Int32(self.intermediate_size)
                if cutlass.const_expr(self.compact_weights):
                    live_width = descriptor_map[
                        Int64(3) * Int64(total_experts) + Int64(expert)
                    ].to(Int32)
                if blk * Int32(128) < live_width:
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
