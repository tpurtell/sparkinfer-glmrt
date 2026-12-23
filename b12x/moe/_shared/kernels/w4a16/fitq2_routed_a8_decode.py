"""Opt-in routed INT8 (``s8 x s8`` IMMA) decode for FITQ 2.0 mixed-tier MoE layers (#1064 / #1057 Part B, #1052, #1054 R1).

Code-generic: any FITQ 2.0 routed decoder that produces exact INT8 option-C registers feeds it — the low-bit codes
below 2 bits (:mod:`.fitq2_lowbit`: ``fq0p5 .. fq1p75``) and ``fq2 .. fq4p5`` / ``fq6`` (:mod:`.fitq2_routed`), one
tier per code. Selected only by ``compile_mixed_trellis(..., activations="a8", a8_decode=True)``; every default
plan keeps today's A16 kernels and cubins byte-identical. Rows ``1..64`` (``moe_block_size == 8``), SM120 and SM121
from one CuTe DSL source, supporting both gated (``silu``, ``silu_post_clamp``, ``situ``) and ungated
(``clamped_relu2``, ``relu2``) activations, both ``option_c_input_major`` and ``option_c_n64_major`` tile orders,
and dynamic ``live_rows=True`` inside CUDA graphs.

Numeric contract (FORMAT_2_DEV sections 2.2 and 4; bit-exact to ``tests/_reference/fitq2_routed_a8_decode.py``):

- Activations are the A16 decode's FP16 values: rotated inputs ``fp16(H128(fp16(x * suh)))`` and activated
  intermediate ``fp16(H128(act(H128(fc1) * sv) * sd))``, kept in natural ``k`` order. Each ``(route, K128)`` block
  is quantised in FP32 with dense part A's exact math: ``amax = max(max |x|, 1e-8)``,
  ``inv = fl(127 / amax)`` (:func:`.ws_a8.a8_inv127`, bit-exact to ``div.rn`` for all 2^31 non-negative floats),
  ``a = rne(fl(x * inv))`` stored in lane order, block factor ``s = fl(amax / 127)`` (exact FMA sequence, 0
  mismatches across all 8,388,608 FP32 mantissas and all FP16 values).
- Weights are the decoders' exact INT8 fragments ``f = mul * q - offset`` with the code's centre already removed:
  ``2q - 2*centre`` (``mul = 2``) for ``fq0p5 .. fq4p5`` (accumulated directly on raw unsigned ``q`` via factored
  epilogue rescale ``2 * acc_q - centre2 * sum_a``), ``q - 120`` for ``fq6``. Row factor is the A16 factor
  ``fl(fl(s_row) * u)`` (runtime header ``unit / 2`` for Q codes, static unit for ``fitq_t4`` / ``fitq_q4k6``).
- ``fq5`` / ``fq5p5`` hold ``q - floor(centre)`` and would need a half-unit ``-0.5 * S`` correction: refused (fail
  closed).
- FP32 order (the bitwise contract; depends only on shape ``K``, never on live rows, routes, or kernel mode): per
  output ``(route, n)`` and K1024 split ``p`` (K128 blocks ``8p .. 8p + 7``), ``T_p = fma(fl(acc_kb), s_kb, T_p)``
  ascending from 0; ``v = ((0 + T_0) + T_1) + ...``; ``y = fp16(v * fl(fl(s_row) * u))``.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async_u64_shared_global,
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_f32,
    ld_global_nc_v2_u32,
    ld_shared_i32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_shared_i32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.live_rows import load_live_rows
from b12x.gemm.trellis_linear import _fitq as _fitq_mod
from b12x.gemm.trellis_linear._fitq2 import (
    FITQ2_CODES,
    _fitq2_split_lines,
    fitq2_codes_to_s8x4x2,
    fitq2_lane_codes,
    fitq2_lane_states,
    fitq2_s8_fragment,
)
from b12x.gemm.trellis_linear._fitq_a8 import _fmax_abs_f32, _fmax_f32
from b12x.gemm.trellis_linear._fitq_a8_decode import (
    A8D_AMAX_FLOOR,
    A8D_SMEM_LIMIT,
    _f32_bits,
    _ld_dep_v4,
    _mul_rn_f32,
    _quant4_s8,
)
from b12x.gemm.trellis_linear._fitq_srow import load_srow_pair
from b12x.gemm.trellis_linear._native import add_rn_f32, ld_shared_v2_f32_offset
from b12x.moe._shared.kernels.activations import (
    CLAMPED_RELU2,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)

from .fitq2_lowbit import FITQ2_LOW_CODES, fitq2_low_decode, fitq2_low_kind, fitq2_low_lane_consts
from .fitq2_routed import (
    FITQ2_K8_KINDS,
    fitq2_k8_lane_consts,
    fitq2_k8_lane_offsets,
    fitq2_k8_load_shared,
    fitq2_k8_to_codes,
    fitq2_k8_to_s8x4x2,
    fitq2_kind,
    fitq2_n64_major_tile_offset_u32,
)
from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_fitq_decode_sm120 import _cp_async_wait_rem
from .mixed_trellis_k4 import _cp_async4_l2hint, _ld_global_cg_v2_u32
from .ws_a8 import A8_MAGIC_BITS, a8_inv127, a8_rescale, dp4a_s8_ones, imma_m16n8k32_s8

A8R_VERSION = 10
A8R_MAX_ROWS = 64
A8R_BUCKETS = (1, 4, 8, 16, 32, 48, 64)
A8R_STAGES = 3
A8R_STAGE_STRIDE = 144  # 128 B/row + 16 B padding -> 0-way bank conflicts for LDS.128
A8R_COOP_BSUB = 0       # b_sub == 0 sentinel: cooperative contiguous N_CTA serial-K GEMM
A8R_TARGET_MAX_REGS = 80       # SM120/SM121 zero-spill occupancy cap (3 CTAs @ 256 thr, 6..12 @ <=128 thr)
A8R_COOP4_TARGET_MAX_REGS = 72 # Coop nt=4 (128 thr) fits in <=72 regs w/ 0 spills -> 7 CTAs/SM for <= fq2
A8R_CODES = ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
             "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq6")
# q - floor(centre) fragments (half-unit centre): need a -0.5 * S correction this version does not carry.
A8R_REFUSED = ("fq5", "fq5p5")
A8R_GATED_ACTIVATIONS = ("silu", "silu_post_clamp", "situ")
A8R_UNGATED_ACTIVATIONS = ("relu2", CLAMPED_RELU2)
A8R_ACTIVATIONS = A8R_GATED_ACTIVATIONS + A8R_UNGATED_ACTIVATIONS
_HEURISTIC_SMEM = 48 * 1024

# Optional sweep / ablation override of the route table (included in __cache_key__ via self.routes).
_A8R_ROUTE_OVERRIDE: ContextVar[tuple | None] = ContextVar("b12x_a8r_route_override", default=None)


@contextmanager
def a8r_route_override(routes) -> Iterator[None]:
    """Temporarily override :func:`a8r_routes` during ``compile_mixed_trellis(..., a8_decode=True)``."""
    tok = _A8R_ROUTE_OVERRIDE.set(tuple(routes) if routes is not None else None)
    try:
        yield
    finally:
        _A8R_ROUTE_OVERRIDE.reset(tok)


def _smem_allocator():
    mem = getattr(cutlass, "memory", None)
    if mem is not None and hasattr(mem, "SmemAllocator"):
        return mem.SmemAllocator()
    return cutlass.utils.SmemAllocator()


# --------------------------------------------------------------------------------------------- host contract
def a8r_kind(code) -> str:
    """Canonical FITQ 2.0 name of a routed tier code (``fitq_fq1`` -> ``fq1``, ``fitq_t4`` -> ``fq4``); refuses the
    wide half-centre codes and anything without an exact INT8 routed decoder."""
    try:
        kind = fitq2_kind(code)
    except ValueError:
        raise ValueError(f"routed INT8 decode: unknown FITQ code {code!r}") from None
    if kind in A8R_REFUSED:
        raise ValueError(f"routed INT8 decode does not support {kind} (q - floor(centre) fragments need a half-unit "
                         "correction); use the A16 decode")
    if kind not in A8R_CODES:
        raise ValueError(f"routed INT8 decode: no INT8 decoder for FITQ code {code!r}")
    return kind


def a8r_fragment(kind: str) -> tuple[int, int]:
    """``(mul, offset)`` of the INT8 weight fragment ``mul * q - offset`` (centre removed)."""
    if kind in FITQ2_LOW_CODES:
        return 2, FITQ2_LOW_CODES[kind].centre2
    return fitq2_s8_fragment(kind)


def a8r_fragment_bound(kind: str) -> int:
    """Largest ``|mul * q - offset|`` over the code's ``q`` range ``[0, 2*centre]`` (fq6: ``q <= 240``)."""
    mul, off = a8r_fragment(kind)
    qmax = (FITQ2_LOW_CODES[kind] if kind in FITQ2_LOW_CODES else FITQ2_CODES[kind]).centre2
    return max(off, mul * qmax - off)


def a8r_tier_kinds(tier_keys) -> tuple[str, str]:
    """Kinds of FITQ width keys (planner markers e.g. 20050, 2020, 4, 1046 or stored widths 2, 3, 4, 6) for the
    planner's refusals."""
    from b12x.moe._shared.trellis_codebooks import FITQ_CODES, fitq_stored_width

    by_width = {fitq_stored_width(k): code for k, code in FITQ_CODES.items()}
    out = []
    for key in tier_keys:
        code = by_width.get(fitq_stored_width(int(key)))
        if code is None:
            raise ValueError(f"routed INT8 decode: width key {key!r} is not a FITQ 2.0 code")
        out.append(a8r_kind(code))
    return tuple(out)


def a8r_scratch_layout(
    capacity_routes: int,
    hidden: int,
    intermediate: int,
    *,
    is_gated: bool = True,
    asc_bytes: int = 8,
) -> dict[str, tuple[str, int, int]]:
    """Where the INT8 decode keeps its state inside the fixed A16 decode buffers: ``name -> (buffer, byte offset,
    bytes)``. Lifetimes: FC1 inputs live until FC1 completes; ``fc2`` (A16's alias of ``rotation_gate``) and
    ``asc_act`` start after FC1 completes (PDL chain). Ungated layers alias ``rotation_up`` onto ``rotation_gate``,
    so ungated stores ``asc_up`` in the upper half of ``rotation_gate`` and ``asc_act`` in the upper half of
    ``activated`` (zero overlap with ``fc2``).

    ``asc_bytes`` is 8 ``(f32 scale, i32 sum_a)`` for paired factored-centre decode and 4 ``(f32 scale)`` for
    subclasses using the legacy 4-byte scale format (e.g. ``W4A16MixedTrellisFitqA8DecodeSlots``)."""
    r, h, i, ab = int(capacity_routes), int(hidden), int(intermediate), int(asc_bytes)
    if is_gated:
        return {
            "aq_gate": ("rotation_gate", 0, r * h),
            "aq_up": ("rotation_gate", r * h, r * h),
            "asc_gate": ("rotation_up", 0, r * (h // 128) * ab),
            "asc_up": ("rotation_up", r * (h // 128) * ab, r * (h // 128) * ab),
            "fc1": ("fc1", 0, r * 2 * i * 2),
            "aq_act": ("activated", 0, r * i),
            "asc_act": ("rotation_up", 0, r * (i // 128) * ab),
            "fc2": ("rotation_gate", 0, r * h * 2),
        }
    return {
        "aq_up": ("rotation_gate", 0, r * h),
        "asc_up": ("rotation_gate", r * h, r * (h // 128) * ab),
        "fc1": ("fc1", 0, r * i * 2),
        "aq_act": ("activated", 0, r * i),
        "asc_act": ("activated", r * i, r * (i // 128) * ab),
        "fc2": ("rotation_gate", 0, r * h * 2),
    }


def a8r_buffer_bytes(
    capacity_routes: int,
    hidden: int,
    intermediate: int,
    *,
    is_gated: bool = True,
) -> dict[str, int]:
    """Byte sizes of the fixed A16 decode buffers (``make_mixed_trellis_buffers``, FP16)."""
    r = int(capacity_routes)
    if is_gated:
        return {
            "rotation_gate": 2 * r * hidden,
            "rotation_up": 2 * r * hidden,
            "fc1": 2 * r * 2 * intermediate,
            "activated": 2 * r * intermediate,
        }
    return {
        "rotation_gate": 2 * r * hidden,
        "rotation_up": 2 * r * hidden,
        "fc1": 2 * r * intermediate,
        "activated": 2 * r * intermediate,
    }


def _a8r_is_sm121(sm121: bool | None = None) -> bool:
    if sm121 is not None:
        return bool(sm121)
    from .fitq_ws_a8 import _resolve_target_cc

    return _resolve_target_cc() == (12, 1)


def a8r_coop_stages(nt: int, tile_words: int) -> int:
    """Ring depth of one legacy K128 cooperative contiguous-N CTA (used by ``fitq2_slots_a8_decode``)."""
    b_slab_bytes = 32 * int(nt) * int(tile_words)
    if b_slab_bytes <= 4096:
        return 4
    if b_slab_bytes <= 8192:
        return 3
    return 2


def _a8r_legacy_coop_smem_bytes(nt: int, tile_words: int) -> int:
    """Shared memory bytes of the legacy 1-warp-per-N16 K128 cooperative CTA (4B asc, ``a_off=128``)."""
    stages = a8r_coop_stages(nt, tile_words)
    a_off = 128
    asc_off = a_off + stages * (8 * A8R_STAGE_STRIDE)
    b_off = ((asc_off + stages * 32 + 127) // 128) * 128
    b_slab_bytes = 32 * int(nt) * int(tile_words)
    return ((b_off + stages * b_slab_bytes + 127) // 128) * 128


def a8r_coop_config(
    nt: int,
    tile_words: int,
    nkb: int = 0,
    sm121: bool | None = None,
    max_tile_words: int | None = None,
) -> tuple[int, int, int, int]:
    """``(npw, n_warps, k_step, stages)`` for paired ``gemm_coop_kernel``.

    - On SM120 (RTX), ``nt == 8`` always uses 4 warps x 2 N16 (128 threads/CTA -> 2x A/asc reuse, 2x fewer
      barriers, 4-5 CTAs/SM), with K256 super-slabs (16 IMMAs/barrier) for ``tile_words <= 16``.
    - On SM121 (Spark, LPDDR5X DRAM-BW bound above ~1.25b), ``nt == 8`` uses 4w x 2 N16 + K256 (``stages = 3``)
      for compute-bound low codes (``max_tile_words <= 10``) and 8w x 1 N16 + K128 (256 threads/CTA,
      ``stages = 4/3``) for ``max_tile_words >= 12`` to maximize concurrent DRAM requests.
    """
    nt_i = int(nt)
    tw_i = int(tile_words)
    eff_max_tw = tw_i if max_tile_words is None else int(max_tile_words)
    is_spk = _a8r_is_sm121(sm121)
    if nt_i == 8 and (not is_spk or eff_max_tw <= 10):
        npw = 2
    else:
        npw = 1
    n_warps = nt_i // npw
    k256_max_tw = 10 if is_spk else 16
    k_step = 2 if (npw == 2 and tw_i <= k256_max_tw and (nkb == 0 or nkb % 2 == 0)) else 1
    if k_step == 2:
        stages = 3 if tw_i <= 10 else 2
    else:
        b_slab_bytes = 32 * nt_i * tw_i
        if b_slab_bytes <= 4096:
            stages = 4
        elif b_slab_bytes <= 9216:
            stages = 3
        else:
            stages = 2
    return npw, n_warps, k_step, stages


def a8r_coop_smem_layout(
    nt: int,
    tile_words: int,
    nkb: int = 0,
    sm121: bool | None = None,
    max_tile_words: int | None = None,
) -> tuple[int, int, int, int, int]:
    """``(a_off, asc_off, b_off, stages, total_bytes)`` for paired ``gemm_coop_kernel``."""
    npw, _, k_step, stages = a8r_coop_config(nt, tile_words, nkb, sm121, max_tile_words)
    # 0..127: route_sm[8] + valid_sm[8] + has_any; 128..639: srow_sm (4w x 8g x 16B) when npw == 2.
    a_off = 640 if npw == 2 else 128
    a_stage_bytes = k_step * (8 * A8R_STAGE_STRIDE)
    asc_stage_bytes = k_step * 64
    asc_off = a_off + stages * a_stage_bytes
    b_off = ((asc_off + stages * asc_stage_bytes + 127) // 128) * 128
    b_slab_bytes = k_step * 32 * int(nt) * int(tile_words)
    total_bytes = ((b_off + stages * b_slab_bytes + 127) // 128) * 128
    return a_off, asc_off, b_off, stages, total_bytes


def a8r_gemm_smem_bytes(
    k: int,
    nt: int,
    b_sub: int,
    tile_words: int,
    stages: int = A8R_STAGES,
    *,
    sm121: bool | None = None,
) -> int:
    """Shared memory of one GEMM CTA (cooperative ``b_sub == 0`` or split-K ``b_sub >= 1``)."""
    if int(b_sub) == A8R_COOP_BSUB:
        return a8r_coop_smem_layout(nt, tile_words, int(k) // 128, sm121=sm121)[4]
    splits = (k + 1023) // 1024
    bps = 8 // b_sub
    raw = nt * splits * (8 - bps) * 512 if b_sub > 1 else 0
    tot = nt * (splits - 1) * 512
    ring = nt * splits * b_sub * min(stages, bps) * 32 * tile_words
    return max(16, raw + tot + ring)


def a8r_route_min_blocks_per_mp(
    k: int,
    nt: int,
    b_sub: int,
    tile_words: int | tuple[int, ...],
    *,
    target_max_regs: int | None = None,
) -> int:
    """Pinned ``min_blocks_per_mp`` launch bound for one 1-warp-per-N16 GEMM route on SM120 / SM121.

    Matches the SM120/SM121 hardware occupancy model (64K regs in 4 sub-partitions,
    256-reg warp alloc unit, 100 KiB SMEM with 1 KiB CTA reserve and 128 B granularity,
    1536 max threads/SM) capped at ``A8R_COOP4_TARGET_MAX_REGS`` (72 regs -> 7 CTAs/SM for
    ``<= fq2``) on cooperative ``nt=4`` routes and ``A8R_TARGET_MAX_REGS`` (80 regs) on all
    other routes. Used by ``fitq2_slots_a8_decode`` and split-K routes."""
    if target_max_regs is None:
        target_max_regs = (
            A8R_COOP4_TARGET_MAX_REGS
            if (int(b_sub) == A8R_COOP_BSUB and int(nt) == 4)
            else A8R_TARGET_MAX_REGS
        )
    tws = (int(tile_words),) if isinstance(tile_words, int) else tuple(int(w) for w in tile_words)
    if int(b_sub) == A8R_COOP_BSUB:
        threads = 32 * int(nt)
        smem = max(_a8r_legacy_coop_smem_bytes(nt, w) for w in tws)
    else:
        splits = (int(k) + 1023) // 1024
        threads = 32 * int(nt) * splits * int(b_sub)
        smem = a8r_gemm_smem_bytes(int(k), int(nt), int(b_sub), max(tws))
    smem_alloc = ((smem + 1024 + 127) // 128) * 128
    by_smem = 102400 // smem_alloc
    by_thr = 1536 // threads
    warps = threads // 32
    regs_per_warp = ((int(target_max_regs) * 32 + 255) // 256) * 256
    by_reg = ((16384 // regs_per_warp) * 4) // warps
    return max(1, min(by_smem, by_thr, by_reg, 32))


def a8r_paired_launch_shape(
    k: int,
    nt: int,
    b_sub: int,
    tile_words: int | tuple[int, ...],
    *,
    sm121: bool | None = None,
) -> tuple[int, int, int]:
    """``(cta_threads, min_blocks_per_mp, smem_bytes)`` for paired ``W4A16MixedTrellisFitqA8Decode`` routes.

    Targets high residency with zero register spills across SM120 and SM121 for both cooperative
    (including ``4w x 2 N16`` 128-thread ``nt=8``) and split-K routes."""
    tws = (int(tile_words),) if isinstance(tile_words, int) else tuple(int(w) for w in tile_words)
    max_tw = max(tws)
    nkb = int(k) // 128
    if int(b_sub) == A8R_COOP_BSUB:
        npw, n_warps, _, _ = a8r_coop_config(nt, max_tw, nkb, sm121=sm121, max_tile_words=max_tw)
        cta_threads = 32 * n_warps
        smem_bytes = max(
            a8r_coop_smem_layout(nt, w, nkb, sm121=sm121, max_tile_words=max_tw)[4] for w in tws
        )
        smem_alloc = ((smem_bytes + 1024 + 127) // 128) * 128
        smem_cap = 102400 // smem_alloc
        if int(nt) == 8:
            if npw == 2:
                # 128 threads/CTA (4w x 2 N16): 5 CTAs/SM <= 96 regs, 4 CTAs/SM <= 128 regs -> zero spills.
                mb = min(5 if max_tw <= 16 else 4, smem_cap)
            else:
                # 256 threads/CTA (8w x 1 N16, Spark DRAM-BW codes): 4 CTAs/SM <= 64 regs (tw<=14), else 3.
                mb = 4 if (smem_cap >= 4 and max_tw <= 14) else min(3, smem_cap)
        elif int(nt) == 4:
            # 128 threads/CTA (4w x 1 N16): 6 CTAs/SM <= 80 regs (<= fq2p5), 5 <= 96 regs, 4 <= 128 regs.
            mb = min(6, smem_cap)
        else:
            # nt == 2 (64 threads/CTA): 80-reg cap (<= 9 CTAs/SM) fits cleanly with zero spills.
            mb = min(a8r_route_min_blocks_per_mp(k, nt, b_sub, tws), smem_cap)
        return cta_threads, max(1, mb), smem_bytes
    splits = (int(k) + 1023) // 1024
    cta_threads = 32 * int(nt) * splits * int(b_sub)
    smem_bytes = a8r_gemm_smem_bytes(int(k), int(nt), int(b_sub), max_tw)
    # Split-K: <= 80 regs for tw <= 16 (3 CTAs @ 256 thr), <= 96/128 regs for wider codes (2 CTAs @ 256 thr).
    smem_alloc = ((smem_bytes + 1024 + 127) // 128) * 128
    by_smem = 102400 // smem_alloc
    by_thr = 1536 // cta_threads
    target_regs = A8R_TARGET_MAX_REGS if max_tw <= 16 else 96
    warps = cta_threads // 32
    regs_per_warp = ((target_regs * 32 + 255) // 256) * 256
    by_reg = ((16384 // regs_per_warp) * 4) // warps
    mb = max(1, min(by_smem, by_thr, by_reg, 32))
    return cta_threads, mb, smem_bytes


def a8r_route_reg_cap(min_blocks_per_mp: int, threads: int) -> int:
    """Largest register count/thread that achieves ``min_blocks_per_mp`` CTAs of ``threads`` threads."""
    warps = (int(threads) + 31) // 32
    per_smsp = (int(min_blocks_per_mp) * warps + 3) // 4
    if per_smsp <= 0:
        return 255
    return ((16384 // per_smsp) // 256) * 256 // 32 // 8 * 8


def _pick_coop_nt(n16: int, target_nt: int, tile_words: int, sm121: bool | None = None) -> int | None:
    nt = target_nt
    while nt >= 2:
        if n16 % nt == 0 and a8r_coop_smem_layout(nt, tile_words, sm121=sm121)[4] <= A8D_SMEM_LIMIT:
            return nt
        nt //= 2
    return None


def _pick_split_route(k: int, n16: int, target_nt: int, tile_words: int) -> tuple[int, int]:
    splits = (k + 1023) // 1024
    nt = target_nt
    while nt > 1 and (n16 % nt or nt * splits > 32):
        nt //= 2
    blocks = min(8, k // 128)
    while True:
        for b_sub in (8, 4, 2, 1):
            if (
                b_sub <= blocks
                and nt * splits * b_sub <= max(8, nt * splits)
                and a8r_gemm_smem_bytes(k, nt, b_sub, tile_words) <= _HEURISTIC_SMEM
            ):
                return nt, b_sub
        if nt == 1:
            return 1, 1
        nt //= 2


def _gemm_route(
    k: int,
    n16: int,
    rows: int,
    sm121: bool,
    tile_words: int,
    *,
    aligned_n64: bool = False,
) -> tuple[int, int]:
    """``(nt, b_sub)`` of one GEMM for a rows bucket (``b_sub == 0`` = cooperative contiguous-N serial-K)."""
    splits = (k + 1023) // 1024
    if splits > 32:
        raise ValueError(f"routed INT8 decode supports K <= 32768, got K={k}")
    if sm121:
        # GB10 (48 SMs, 64B DRAM sectors):
        # - For tile_words >= 32 (fq4/fq4p5/fq6), N64 (nt=4) is >= 512 B (8+ exact 64B sectors) with stages=4.
        # - For rows <= 1 with tile_words == 4 (fq0p5 flat), N64 gives 2x CTAs + stages=4 (matches/beats base).
        # - For rows <= 8 with small N16 <= 32 (qwen FC1), N64 gives 2x more CTAs for 48-SM balance.
        # - Otherwise N128 (nt=8) aligns EVERY code (fq0p5..fq3p5) to exact 64B multiples.
        use_n64 = (
            tile_words >= 32
            or (rows <= 8 and n16 <= 32)
            or (rows <= 1 and tile_words == 4)
        )
        target_nt = 4 if use_n64 else 8
        coop_nt = _pick_coop_nt(n16, target_nt, tile_words, sm121=True)
        if coop_nt is not None:
            return coop_nt, A8R_COOP_BSUB
        return _pick_split_route(k, n16, 2, tile_words)
    # SM120 (188 SMs): at rows=1 with small N16 (e.g. q4 FC1 n16=32, 8 blocks), split-K keeps SMs busy;
    # from rows >= 4 (or large N16), cooperative N64/N128 dominates both DRAM coalescing and L2/SMEM reuse.
    if rows <= 1 and n16 <= 64:
        return _pick_split_route(k, n16, 2 if n16 % 2 == 0 else 1, tile_words)
    target_nt = 4 if rows <= 16 else 8
    coop_nt = _pick_coop_nt(n16, target_nt, tile_words, sm121=False)
    if coop_nt is not None:
        return coop_nt, A8R_COOP_BSUB
    return _pick_split_route(k, n16, 1, tile_words)


def a8r_routes(
    hidden: int,
    intermediate: int,
    *,
    max_rows: int = A8R_MAX_ROWS,
    sm121: bool = False,
    tile_words: int = 32,
    aligned_n64: bool = False,
):
    """``((rows bucket, (fc1 nt, fc1 b_sub), (fc2 nt, fc2 b_sub)), ...)`` up to the bucket holding ``max_rows``,
    consecutive equal routes merged (the larger bucket bound kept). Routes never change the bits."""
    if not 0 < max_rows <= A8R_MAX_ROWS:
        raise ValueError(f"routed INT8 decode supports capacity 1..{A8R_MAX_ROWS} rows, got {max_rows}")
    routes = []
    for rows in A8R_BUCKETS:
        cfg = (
            rows,
            _gemm_route(hidden, intermediate // 16, rows, sm121, tile_words, aligned_n64=aligned_n64),
            _gemm_route(intermediate, hidden // 16, rows, sm121, tile_words, aligned_n64=aligned_n64),
        )
        if routes and routes[-1][1:] == cfg[1:]:
            routes[-1] = cfg
        else:
            routes.append(cfg)
        if rows >= max_rows:
            break
    return tuple(routes)


def a8r_check_routes(hidden: int, intermediate: int, routes, tile_words: int, *, sm121: bool | None = None) -> int:
    """Validate routes against both GEMMs, each with its own per-projection N16 count (FC1: ``I/16`` per gate/up
    projection, FC2: ``H/16``; never inferred from K, so ``H == I`` is fine). Returns the largest CTA shared
    memory in bytes."""
    smem = 0
    for _, fc1_cfg, fc2_cfg in routes:
        for name, k, n16, (nt, b_sub) in (
            ("FC1", hidden, intermediate // 16, fc1_cfg),
            ("FC2", intermediate, hidden // 16, fc2_cfg),
        ):
            splits = (k + 1023) // 1024
            if int(b_sub) == A8R_COOP_BSUB:
                if nt not in (2, 4, 8) or n16 % nt:
                    raise ValueError(
                        f"routed INT8 decode {name} route (nt={nt}, b_sub={b_sub}) does not tile its "
                        f"{n16} N16 tiles per projection"
                    )
            else:
                if nt not in (1, 2, 4, 8) or b_sub not in (1, 2, 4, 8) or n16 % nt:
                    raise ValueError(
                        f"routed INT8 decode {name} route (nt={nt}, b_sub={b_sub}) does not tile its "
                        f"{n16} N16 tiles per projection"
                    )
                if nt * splits * b_sub > 32:
                    raise ValueError(
                        f"routed INT8 decode {name} K={k}: route (nt={nt}, b_sub={b_sub}) needs "
                        f"{nt * splits * b_sub} warps (> 32)"
                    )
            need = a8r_gemm_smem_bytes(k, nt, b_sub, tile_words, sm121=sm121)
            if need > A8D_SMEM_LIMIT:
                raise ValueError(
                    f"routed INT8 decode {name} K={k}: route (nt={nt}, b_sub={b_sub}) needs {need} B "
                    f"of shared memory (> {A8D_SMEM_LIMIT})"
                )
            smem = max(smem, need)
    return smem


def a8r_validate_plan(
    *,
    size_m,
    hidden_size,
    intermediate_size,
    moe_block_size,
    activation,
    activations,
    warp_specialized,
    trellis_codebook,
    tier_bits,
    options,
) -> tuple[str, str]:
    """The planner's opt-in refusals (``compile_mixed_trellis(a8_decode=True)``), before any device work.
    Returns the tier kinds."""
    from b12x.moe._shared.kernels.activations import normalize_moe_activation
    from b12x.moe._shared.trellis_codebooks import FITQ, normalize_mixed_codebook

    if activations != "a8":
        raise ValueError("a8_decode requires activations='a8'")
    if warp_specialized:
        raise ValueError("a8_decode is the routed decode (warp_specialized=False); prefill INT8 runs on FITQ WS A8")
    if normalize_mixed_codebook(trellis_codebook) != FITQ:
        raise ValueError("a8_decode requires the FITQ codebook")
    act = normalize_moe_activation(activation)
    if act not in A8R_ACTIVATIONS:
        raise ValueError(f"a8_decode supports {A8R_ACTIVATIONS}, got {activation!r}")
    if not 0 < int(size_m) <= A8R_MAX_ROWS:
        raise ValueError(f"a8_decode supports capacity 1..{A8R_MAX_ROWS} rows (the decode cap), got {size_m}")
    if int(moe_block_size) != 8:
        raise ValueError("a8_decode requires moe_block_size=8 (one IMMA n8 per route block)")
    if (
        int(hidden_size) % 128
        or int(intermediate_size) % 128
        or int(hidden_size) > 32768
        or int(intermediate_size) > 32768
    ):
        raise ValueError("a8_decode requires hidden and intermediate sizes that are multiples of 128, at most 32768")
    defaults = {
        "direct_topk_routes": False,
        "broadcast_suh": False,
        "broadcast_svh": False,
        "paired_boundary": None,
        "compact_weights": False,
        "token_major_rotation": False,
        "fused_input_rotation": False,
        "input_format": "bf16",
        "rotation_input_dtype": "bf16",
        "fc2_dtype": "fp16",
        "decode_schedule": None,
        "a8_schedule": None,
        "ws_accum_bits": None,
        "ws_shared_fc1_rotation": False,
        "ws_dynamic_tiles": False,
        "ws_input_stages": None,
        "ws_prerotate": None,
        "row_addresses": False,
        "ling_fixed64": False,
        "force_blocks_per_sm": None,
        "_kimi_tp6_override": None,
        "_k4_decode_override": None,
        "_mul1_routed_decode_override": None,
        "_sm121_mul1_routed_decode_override": None,
    }
    for name, value in options.items():
        if name in defaults and value != defaults[name]:
            raise ValueError(f"a8_decode does not support {name}={value!r}")
    return a8r_tier_kinds(tier_bits)


# --------------------------------------------------------------------------------------------- device helpers
@dsl_user_op
def _ld_dep_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Coherent scalar load of scratch written by the PDL primary grid, ordered after ``griddepcontrol.wait``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_dep_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_dep_v2_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_v2_u32(addr: Int64, v0: Uint32, v1: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Int32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_ca16_zfill(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_ca4_zfill(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_ca16(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.ca.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_ca8(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.ca.shared.global [$0], [$1], 8;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _create_l2_normal_policy(*, loc=None, ip=None) -> Uint64:
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_normal.b64 $0, 1.0;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_v2_u32(addr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _a8r_rescale_factored(
    t0: Float32,
    t1: Float32,
    t2: Float32,
    t3: Float32,
    acc0: Uint32,
    acc1: Uint32,
    acc2: Uint32,
    acc3: Uint32,
    s0_bits: Uint32,
    sum_a0: Uint32,
    s1_bits: Uint32,
    sum_a1: Uint32,
    centre2: int,
    *,
    loc=None,
    ip=None,
):
    """Exact ``t + float(2 * acc_q - centre2 * sum_a) * s`` for all four lane accumulators."""
    neg_c2 = -int(centre2)
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Float32(t0).ir_value(loc=loc, ip=ip),
            Float32(t1).ir_value(loc=loc, ip=ip),
            Float32(t2).ir_value(loc=loc, ip=ip),
            Float32(t3).ir_value(loc=loc, ip=ip),
            Uint32(acc0).ir_value(loc=loc, ip=ip),
            Uint32(acc1).ir_value(loc=loc, ip=ip),
            Uint32(acc2).ir_value(loc=loc, ip=ip),
            Uint32(acc3).ir_value(loc=loc, ip=ip),
            Uint32(s0_bits).ir_value(loc=loc, ip=ip),
            Uint32(sum_a0).ir_value(loc=loc, ip=ip),
            Uint32(s1_bits).ir_value(loc=loc, ip=ip),
            Uint32(sum_a1).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .s32 b0, b1, m0, m1, m2, m3; .reg .f32 f0, f1, f2, f3, s0, s1;\n"
        "mov.b32 s0, $12;\n"
        "mov.b32 s1, $14;\n"
        f"mad.lo.s32 b0, $13, {neg_c2}, {A8_MAGIC_BITS};\n"
        f"mad.lo.s32 b1, $15, {neg_c2}, {A8_MAGIC_BITS};\n"
        "mad.lo.s32 m0, $8, 2, b0;\n"
        "mad.lo.s32 m1, $9, 2, b1;\n"
        "mad.lo.s32 m2, $10, 2, b0;\n"
        "mad.lo.s32 m3, $11, 2, b1;\n"
        "mov.b32 f0, m0; sub.rn.f32 f0, f0, 0f4B400000; fma.rn.f32 $0, f0, s0, $4;\n"
        "mov.b32 f1, m1; sub.rn.f32 f1, f1, 0f4B400000; fma.rn.f32 $1, f1, s1, $5;\n"
        "mov.b32 f2, m2; sub.rn.f32 f2, f2, 0f4B400000; fma.rn.f32 $2, f2, s0, $6;\n"
        "mov.b32 f3, m3; sub.rn.f32 f3, f3, 0f4B400000; fma.rn.f32 $3, f3, s1, $7; }",
        "=f,=f,=f,=f,f,f,f,f,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _a8r_rescale_factored_2(
    ta0: Float32,
    ta1: Float32,
    ta2: Float32,
    ta3: Float32,
    tb0: Float32,
    tb1: Float32,
    tb2: Float32,
    tb3: Float32,
    aa0: Uint32,
    aa1: Uint32,
    aa2: Uint32,
    aa3: Uint32,
    ab0: Uint32,
    ab1: Uint32,
    ab2: Uint32,
    ab3: Uint32,
    s0_bits: Uint32,
    sum_a0: Uint32,
    s1_bits: Uint32,
    sum_a1: Uint32,
    centre2: int,
    *,
    loc=None,
    ip=None,
):
    """Fused factored rescale of two N16 tiles sharing ``(s0, sum_a0, s1, sum_a1)``."""
    neg_c2 = -int(centre2)
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [
            Float32(ta0).ir_value(loc=loc, ip=ip),
            Float32(ta1).ir_value(loc=loc, ip=ip),
            Float32(ta2).ir_value(loc=loc, ip=ip),
            Float32(ta3).ir_value(loc=loc, ip=ip),
            Float32(tb0).ir_value(loc=loc, ip=ip),
            Float32(tb1).ir_value(loc=loc, ip=ip),
            Float32(tb2).ir_value(loc=loc, ip=ip),
            Float32(tb3).ir_value(loc=loc, ip=ip),
            Uint32(aa0).ir_value(loc=loc, ip=ip),
            Uint32(aa1).ir_value(loc=loc, ip=ip),
            Uint32(aa2).ir_value(loc=loc, ip=ip),
            Uint32(aa3).ir_value(loc=loc, ip=ip),
            Uint32(ab0).ir_value(loc=loc, ip=ip),
            Uint32(ab1).ir_value(loc=loc, ip=ip),
            Uint32(ab2).ir_value(loc=loc, ip=ip),
            Uint32(ab3).ir_value(loc=loc, ip=ip),
            Uint32(s0_bits).ir_value(loc=loc, ip=ip),
            Uint32(sum_a0).ir_value(loc=loc, ip=ip),
            Uint32(s1_bits).ir_value(loc=loc, ip=ip),
            Uint32(sum_a1).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .s32 b0, b1, m0, m1, m2, m3; .reg .f32 f0, f1, f2, f3, s0, s1;\n"
        "mov.b32 s0, $24;\n"
        "mov.b32 s1, $26;\n"
        f"mad.lo.s32 b0, $25, {neg_c2}, {A8_MAGIC_BITS};\n"
        f"mad.lo.s32 b1, $27, {neg_c2}, {A8_MAGIC_BITS};\n"
        "mad.lo.s32 m0, $16, 2, b0; mad.lo.s32 m1, $17, 2, b1;\n"
        "mad.lo.s32 m2, $18, 2, b0; mad.lo.s32 m3, $19, 2, b1;\n"
        "mov.b32 f0, m0; sub.rn.f32 f0, f0, 0f4B400000; fma.rn.f32 $0, f0, s0, $8;\n"
        "mov.b32 f1, m1; sub.rn.f32 f1, f1, 0f4B400000; fma.rn.f32 $1, f1, s1, $9;\n"
        "mov.b32 f2, m2; sub.rn.f32 f2, f2, 0f4B400000; fma.rn.f32 $2, f2, s0, $10;\n"
        "mov.b32 f3, m3; sub.rn.f32 f3, f3, 0f4B400000; fma.rn.f32 $3, f3, s1, $11;\n"
        "mad.lo.s32 m0, $20, 2, b0; mad.lo.s32 m1, $21, 2, b1;\n"
        "mad.lo.s32 m2, $22, 2, b0; mad.lo.s32 m3, $23, 2, b1;\n"
        "mov.b32 f0, m0; sub.rn.f32 f0, f0, 0f4B400000; fma.rn.f32 $4, f0, s0, $12;\n"
        "mov.b32 f1, m1; sub.rn.f32 f1, f1, 0f4B400000; fma.rn.f32 $5, f1, s1, $13;\n"
        "mov.b32 f2, m2; sub.rn.f32 f2, f2, 0f4B400000; fma.rn.f32 $6, f2, s0, $14;\n"
        "mov.b32 f3, m3; sub.rn.f32 f3, f3, 0f4B400000; fma.rn.f32 $7, f3, s1, $15; }",
        "=f,=f,=f,=f,=f,=f,=f,=f,f,f,f,f,f,f,f,f,r,r,r,r,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(8))


@dsl_user_op
def _a8r_div_by_127(amax: Float32, *, loc=None, ip=None) -> Float32:
    """Bit-exact ``div.rn.f32(amax, 127.0)`` for all normal ``amax >= 1e-8`` (0 mismatches across all 8,388,608
    FP32 mantissas and all FP16 values), preserving ``+inf`` / ``NaN``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 q, r, res; .reg .b32 b, e; .reg .pred pi;\n"
            "mul.rn.f32 q, $1, 0f3C010204;\n"
            "fma.rn.f32 r, q, 0fC2FE0000, $1;\n"
            "fma.rn.f32 res, r, 0f3C010204, q;\n"
            "mov.b32 b, $1; bfe.u32 e, b, 23, 8; setp.eq.u32 pi, e, 255;\n"
            "selp.f32 $0, $1, res, pi; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _fp16_round4(v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    """The A16 path's FP16 activations, back in FP32 (exact)."""
    f0, f1 = f16x2_to_f32x2(pack_f32x2_to_f16x2(v0, v1))
    f2, f3 = f16x2_to_f32x2(pack_f32x2_to_f16x2(v2, v3))
    return f0, f1, f2, f3


@cute.jit
def _quant_block_quad(f0: Float32, f1: Float32, f2: Float32, f3: Float32):
    """One warp's K128 block (lane ``l`` holds naturals ``4l .. 4l+3``): bit-exact to dense part A's quantiser
    math without ``div.rn`` software-call overhead. Returns ``(word_s8x4, s_f32, sum_a_i32)``."""
    amax = _fmax_abs_f32(Float32(0.0), f0)
    amax = _fmax_abs_f32(amax, f1)
    amax = _fmax_abs_f32(amax, f2)
    amax = _fmax_abs_f32(amax, f3)
    # amax is guaranteed non-NaN >= +0.0 (bit pattern in [0, 0x7f800000]): s32 max is bit-exact to fmax.
    amax_bits = cute.arch.warp_redux_sync(_f32_bits(amax).to(Int32), "max")
    amax = _fmax_f32(u32_as_f32(Uint32(amax_bits)), Float32(A8D_AMAX_FLOOR))
    inv = a8_inv127(amax)
    word = _quant4_s8(f0, f1, f2, f3, inv)
    sum_a = cute.arch.warp_redux_sync(dp4a_s8_ones(word, Int32(0)), "add")
    return word, _a8r_div_by_127(amax), sum_a


@cute.jit
def _lane_block_word(lane: Int32) -> Int32:
    """Byte offset of the lane's word in a block's lane-order store: naturals ``16i + 4c`` (``i = lane >> 2``,
    ``c = lane & 3``) at word ``8c + i``, so GEMM lane ``(g, c)`` reads its B registers with two 16-byte loads."""
    return ((lane & Int32(3)) * Int32(8) + (lane >> Int32(2))) * Int32(4)


# --------------------------------------------------------------------------------------------- legacy centered decoders (slots compat)
def _lane_consts(lane: Int32, kind: str):
    """Lane-only decoder constants for centered ``s8x4`` decoders (used by ``fitq2_slots_a8_decode``)."""
    if fitq2_low_kind(kind) is not None:
        return fitq2_low_lane_consts(lane, kind)
    if kind in FITQ2_K8_KINDS:
        return fitq2_k8_lane_offsets(lane, kind), fitq2_k8_lane_consts(lane, kind)
    return None


def _decode_s8(tile_base: Int32, lane: Int32, consts, kind: str):
    """Exact centered INT8x4 option-C registers ``(h0, h1)`` of the shared tile at ``tile_base`` (used by
    ``fitq2_slots_a8_decode``)."""
    if fitq2_low_kind(kind) is not None:
        return fitq2_low_decode(tile_base, lane, consts, kind, "s8")
    if kind == "fq4":
        (c_off, _), kc = consts
        c0, c1, f0, f1 = ld_shared_v4_u32(tile_base + c_off)
        return fitq2_k8_to_s8x4x2(c0, c1, f0, f1, kc, kind)
    if kind in FITQ2_K8_KINDS:
        (c_off, f_off), kc = consts
        c0, c1, f0, f1 = fitq2_k8_load_shared(tile_base, c_off, f_off, kind)
        return fitq2_k8_to_s8x4x2(c0, c1, f0, f1, kc, kind)
    x0, x1, f0, f1 = fitq2_lane_states(tile_base, lane, kind, global_tile=False)
    r0, r1 = fitq2_lane_codes(x0, x1, f0, f1, lane, kind)
    return fitq2_codes_to_s8x4x2(r0, r1, kind)


# --------------------------------------------------------------------------------------------- fast raw-q decoders (#1054 R1)
def _use_factored_q(kind: str) -> bool:
    """True when ``w = 2*q - centre2`` with ``0 <= q <= 127`` so IMMA consumes raw ``q`` directly."""
    mul, _ = a8r_fragment(kind)
    if mul != 2:
        return False
    qmax = (FITQ2_LOW_CODES[kind] if kind in FITQ2_LOW_CODES else FITQ2_CODES[kind]).centre2
    return qmax <= 127


def _a8r_sel4(i: Int32, values):
    a, b, d, e = (Uint32(v) for v in values)
    return cutlass.select_(i < Int32(2), cutlass.select_(i == Int32(0), a, b), cutlass.select_(i == Int32(2), d, e))


@dsl_user_op
def _a8r_asm_u32(n_out: int, ins, lines: list[str], *, loc=None, ip=None):
    values = [(Int32(v) if isinstance(v, Int32) else Uint32(v)).ir_value(loc=loc, ip=ip) for v in ins]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * n_out),
        values,
        "\n".join(lines),
        ",".join(["=&r"] * n_out + ["r"] * len(values)),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n_out))


def _a8r_low_quad_lines(fam: str, x: str, k: str, s: str | None, out: str) -> list[str]:
    if fam == "Q2":
        return [
            f"mul.lo.u32 A, {x}, {k};",
            "shr.u32 t, A, 4;",
            "and.b32 t, t, 0x0f0f0f0f;",
            f"mad.lo.u32 {out}, t, 0xfffffff1, A;",
        ]
    if fam == "U4_V8":
        return [f"mul.lo.u32 A, {x}, {k};", f"shr.u32 A, A, {s};", f"and.b32 {out}, A, 0x0f0f0f0f;"]
    if fam == "V16_LIN":
        return [f"mul.lo.u32 A, {x}, {k};", f"shr.u32 A, A, {s};", f"and.b32 {out}, A, 0x03030303;"]
    if fam == "V16_TERN":
        return [
            f"mul.lo.u32 A, {x}, {k};",
            "shr.u32 t, A, 1;",
            "and.b32 t, t, 0x55555555;",
            "sub.u32 S, A, t;",
            f"shr.u32 S, S, {s};",
            f"and.b32 {out}, S, 0x03030303;",
        ]
    raise ValueError(fam)


def _a8r_low_vec64_info(spec):
    """Compile-time check: can all 32 lanes of a non-k8 low code load both states via 3 shared loads?
    Returns ``(can_3lds, all_diff)`` dynamically from ``spec`` (one-source compliant)."""
    if (
        spec.mapping not in ("c", "split")
        or spec.ks == 8
        or spec.words % 2 != 0
        or spec.family not in ("Q2", "U4_V8", "V16_LIN", "V16_TERN")
    ):
        return False, False
    bits = spec.steps * spec.ks
    all_diff = True
    for lane in range(32):
        g, c = lane >> 2, lane & 3
        if spec.mapping == "c":
            steps = (8 * g + c, 8 * g + 4 + c)
        else:
            steps = (4 * g + (c >> 1), 4 * g + 2 + (c >> 1)) if spec.v == 8 else (2 * g, 2 * g + 1)
        ws = [((spec.ks * (t + 1) + bits - 32) % bits) >> 5 for t in steps]
        d = (ws[1] - ws[0]) % spec.words
        if d not in (0, 1):
            return False, False
        if d == 0:
            all_diff = False
    return True, all_diff


def _a8r_low_ring_rt(spec, t: Int32):
    bits = spec.steps * spec.ks
    a = (Int32(spec.ks) * (t + Int32(1)) + Int32(bits - 32)) % Int32(bits)
    return a >> Int32(5), a & Int32(31)


def _lane_consts_a8r(lane: Int32, kind: str):
    """Lane-only decoder constants for raw-q factored decoders, hoisted out of the K loop."""
    g, c = lane >> Int32(2), lane & Int32(3)
    if fitq2_low_kind(kind) is not None:
        spec = FITQ2_LOW_CODES[kind]
        if spec.mapping == "xchg" and spec.family in ("V16_LIN", "V16_TERN"):
            t0 = Int32(2) * g + (c & Int32(1))
            w0, o0 = _a8r_low_ring_rt(spec, t0)
            n0 = (w0 + Int32(1)) % Int32(spec.words)
            k0 = _a8r_sel4(t0 & Int32(3), _fitq_mod.FITQ_K0)
            return ("low_xchg", w0 * Int32(4), n0 * Int32(4), o0, k0, c * Int32(2), lane & Int32(1))
        can_3lds, all_diff = _a8r_low_vec64_info(spec)
        if can_3lds:
            if spec.mapping == "c":
                t0, t1 = Int32(8) * g + c, Int32(8) * g + Int32(4) + c
            elif spec.v == 8:
                t0, t1 = Int32(4) * g + (c >> Int32(1)), Int32(4) * g + Int32(2) + (c >> Int32(1))
            else:
                t0, t1 = Int32(2) * g, Int32(2) * g + Int32(1)
            w0, o0 = _a8r_low_ring_rt(spec, t0)
            w1, o1 = _a8r_low_ring_rt(spec, t1)
            n0 = (w0 + Int32(1)) % Int32(spec.words)
            n1 = (w1 + Int32(1)) % Int32(spec.words)
            diff = None if all_diff else cutlass.select_(w1 != w0, Int32(1), Int32(0))
            ph0, ph1 = t0 & Int32(3), t1 & Int32(3)
            if spec.family == "Q2":
                q = (c & Int32(1)) if spec.v == 8 else Int32(0)
                k0 = cutlass.select_(q != Int32(0), _a8r_sel4(ph0, _fitq_mod.FITQ_K1), _a8r_sel4(ph0, _fitq_mod.FITQ_K0))
                k1 = cutlass.select_(q != Int32(0), _a8r_sel4(ph1, _fitq_mod.FITQ_K1), _a8r_sel4(ph1, _fitq_mod.FITQ_K0))
                s0 = None
            else:
                k0 = _a8r_sel4(ph0, _fitq_mod.FITQ_K0)
                k1 = _a8r_sel4(ph1, _fitq_mod.FITQ_K0)
                s0 = ((c & Int32(1)) * Int32(4)) if spec.family == "U4_V8" else (c * Int32(2))
            return ("low_3lds", all_diff, w0 * Int32(4), n0 * Int32(4), n1 * Int32(4), o0, o1, k0, k1, s0, diff)
        return ("low_std", fitq2_low_lane_consts(lane, kind))
    if kind in FITQ2_K8_KINDS:
        if kind in ("fq2", "fq3", "fq4"):
            prev_g = (g - Int32(1)) & Int32(7)
            k0 = _a8r_sel4(c, _fitq_mod.FITQ_K0)
            sh = Int32(24) - c * Int32(8)
            if kind == "fq2":
                return ("k8_fq2", g * Int32(8), prev_g * Int32(8) + Int32(4), k0, _a8r_sel4(c, _fitq_mod.FITQ_K1), sh)
            if kind == "fq3":
                return (
                    "k8_fq3", g * Int32(8), prev_g * Int32(8) + Int32(4),
                    Int32(64) + g * Int32(4), k0, sh, Int32(3) - c, c + Int32(1),
                )
            fsh = (Int32(2) - c * Int32(2)) & Int32(31)
            return ("k8_fq4", g * Int32(16), prev_g * Int32(16) + Int32(4), k0, _a8r_sel4(c, _fitq_mod.FITQ_K1), sh, fsh)
        return ("k8", fitq2_k8_lane_offsets(lane, kind), fitq2_k8_lane_consts(lane, kind))
    spec = FITQ2_CODES[kind]
    if (
        spec.ks in (6, 10)
        and spec.coarse in (2, 3)
        and spec.scale == 1
        and ((spec.fine == 0 and spec.delta == 0) or (spec.fine == 2 and spec.delta == 4))
    ):
        W = spec.coarse_words
        bits = 64 * spec.ks
        t0 = Int32(8) * g + c
        a0 = (Int32(spec.ks) * (t0 + Int32(1)) + Int32(bits - 32)) % Int32(bits)
        a1 = (Int32(spec.ks) * (t0 + Int32(5)) + Int32(bits - 32)) % Int32(bits)
        w0, o0 = a0 >> Int32(5), a0 & Int32(31)
        w1, o1 = a1 >> Int32(5), a1 & Int32(31)
        n0 = (w0 + Int32(1)) % Int32(W)
        n1 = (w1 + Int32(1)) % Int32(W)
        k0 = _a8r_sel4(c, _fitq_mod.FITQ_K0)
        k1 = _a8r_sel4(c, _fitq_mod.FITQ_K1) if spec.coarse >= 3 else None
        f_off = Int32(W * 4) + g * Int32(8) if spec.fine == 2 else None
        fsh = (Int32(2) - c * Int32(2)) & Int32(31) if spec.fine == 2 else None
        if spec.ks == 6:
            diff = cutlass.select_(w1 != w0, Int32(1), Int32(0))
            return ("hi_3lds_k6", w0 * Int32(4), n0 * Int32(4), n1 * Int32(4), o0, o1, k0, k1, f_off, fsh, diff)
        return ("hi_4lds_k10", w0 * Int32(4), n0 * Int32(4), w1 * Int32(4), n1 * Int32(4), o0, o1, k0, k1, f_off, fsh)
    return ("hi_std",)


def _decode_weights(tile_base: Int32, lane: Int32, consts, kind: str):
    """Exact option-C B registers ``(h0, h1)``: raw u8x4 ``q`` when ``_use_factored_q(kind)`` else s8x4."""
    tag = consts[0]
    if tag == "low_xchg":
        _, w0_off, n0_off, o0, k0, s0, odd = consts
        spec = FITQ2_LOW_CODES[kind]
        c0 = ld_shared_u32(tile_base + w0_off)
        c1 = ld_shared_u32(tile_base + n0_off)
        s_lines = [
            "{ .reg .b32 x0, A, t;",
            "shf.l.clamp.b32 x0, $2, $1, $3;",
            "mul.lo.u32 A, x0, $4;",
        ]
        if spec.family == "V16_TERN":
            s_lines += ["shr.u32 t, A, 1;", "and.b32 t, t, 0x55555555;", "sub.u32 $0, A, t;"]
        else:
            s_lines += ["mov.b32 $0, A;"]
        (s_self,) = _a8r_asm_u32(1, [c0, c1, o0, k0], s_lines + ["}"])
        s_other = Uint32(cute.arch.shuffle_sync_bfly(Int32(s_self), offset=1))
        return _a8r_asm_u32(
            2,
            [s_self, s_other, s0, odd],
            [
                "{ .reg .b32 u0, u1; .reg .pred p;",
                "setp.ne.u32 p, $5, 0;",
                "selp.b32 u0, $3, $2, p;",
                "selp.b32 u1, $2, $3, p;",
                "shr.u32 u0, u0, $4; and.b32 $0, u0, 0x03030303;",
                "shr.u32 u1, u1, $4; and.b32 $1, u1, 0x03030303;",
                "}",
            ],
        )
    if tag == "low_3lds":
        _, all_diff, w0_off, n0_off, n1_off, o0, o1, k0, k1, s0, diff = consts
        spec = FITQ2_LOW_CODES[kind]
        u0 = ld_shared_u32(tile_base + w0_off)
        u1 = ld_shared_u32(tile_base + n0_off)
        u2 = ld_shared_u32(tile_base + n1_off)
        ins = [u0, u1, u2, o0, o1, k0, k1]
        idx = 9
        diff_op = None
        if not all_diff:
            ins.append(diff)
            diff_op = f"${idx}"
            idx += 1
        s_op = None
        if s0 is not None:
            ins.append(s0)
            s_op = f"${idx}"
            idx += 1
        lines = [
            "{ .reg .b32 v0, x0, x1, A, S, t; .reg .pred pd;",
            "shf.l.clamp.b32 x0, $3, $2, $5;",
        ]
        if all_diff:
            lines.append("shf.l.clamp.b32 x1, $4, $3, $6;")
        else:
            lines += [
                f"setp.ne.u32 pd, {diff_op}, 0;",
                "selp.b32 v0, $3, $2, pd;",
                "shf.l.clamp.b32 x1, $4, v0, $6;",
            ]
        lines += _a8r_low_quad_lines(spec.family, "x0", "$7", s_op, "$0")
        lines += _a8r_low_quad_lines(spec.family, "x1", "$8", s_op, "$1")
        return _a8r_asm_u32(2, ins, lines + ["}"])
    if tag == "low_std":
        return fitq2_low_decode(tile_base, lane, consts[1], kind, "codes")
    if tag == "k8_fq2":
        _, c_off, prev_off, k0, k1, sh = consts
        c0, c1 = ld_shared_v2_u32(tile_base + c_off)
        prev = ld_shared_u32(tile_base + prev_off)
        return _a8r_asm_u32(
            2,
            [prev, c0, c1, k0, k1, sh],
            [
                "{ .reg .b32 x0, x1, A, B, t, r;",
                "shf.r.wrap.b32 x0, $3, $2, $7;",
                "shf.r.wrap.b32 x1, $4, $3, $7;",
                "mul.lo.u32 A, x0, $5; shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; mad.lo.u32 r, t, 0xfffffff1, A;",
                "mul.lo.u32 B, x0, $6; and.b32 B, B, 0x0f0f0f0f; add.u32 $0, r, B;",
                "mul.lo.u32 A, x1, $5; shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; mad.lo.u32 r, t, 0xfffffff1, A;",
                "mul.lo.u32 B, x1, $6; and.b32 B, B, 0x0f0f0f0f; add.u32 $1, r, B;",
                "}",
            ],
        )
    if tag == "k8_fq3":
        _, c_off, prev_off, f_off, k0, sh, fsh0, fsh1 = consts
        c0, c1 = ld_shared_v2_u32(tile_base + c_off)
        prev = ld_shared_u32(tile_base + prev_off)
        f0 = ld_shared_u32(tile_base + f_off)
        return _a8r_asm_u32(
            2,
            [prev, c0, c1, f0, k0, sh, fsh0, fsh1],
            [
                "{ .reg .b32 x0, x1, A, t, f, r;",
                "shf.r.wrap.b32 x0, $3, $2, $7;",
                "shf.r.wrap.b32 x1, $4, $3, $7;",
                "mul.lo.u32 A, x0, $6; shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; mad.lo.u32 r, t, 0xfffffff1, A;",
                "shl.b32 f, $5, $8; and.b32 f, f, 0x08080808; add.u32 $0, r, f;",
                "mul.lo.u32 A, x1, $6; shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; mad.lo.u32 r, t, 0xfffffff1, A;",
                "shr.u32 f, $5, $9; and.b32 f, f, 0x08080808; add.u32 $1, r, f;",
                "}",
            ],
        )
    if tag == "k8_fq4":
        _, c_off, prev_off, k0, k1, sh, fsh = consts
        c0, c1, f0, f1 = ld_shared_v4_u32(tile_base + c_off)
        prev = ld_shared_u32(tile_base + prev_off)
        op = {"prev": "$2", "c0": "$3", "c1": "$4", "f0": "$5", "f1": "$6", "k0": "$7", "k1": "$8", "sh": "$9", "fsh": "$10"}
        return _a8r_asm_u32(2, [prev, c0, c1, f0, f1, k0, k1, sh, fsh], _fitq2_split_lines("fitq_t4", "codes", op))
    if tag == "k8":
        (c_off, f_off), kc = consts[1], consts[2]
        c0, c1, f0, f1 = fitq2_k8_load_shared(tile_base, c_off, f_off, kind)
        if _use_factored_q(kind):
            return fitq2_k8_to_codes(c0, c1, f0, f1, kc, kind)
        return fitq2_k8_to_s8x4x2(c0, c1, f0, f1, kc, kind)
    if tag in ("hi_3lds_k6", "hi_4lds_k10"):
        spec = FITQ2_CODES[kind]
        if tag == "hi_3lds_k6":
            _, w0_off, n0_off, n1_off, o0, o1, k0, k1, f_off, fsh, diff = consts
            u0 = ld_shared_u32(tile_base + w0_off)
            u1 = ld_shared_u32(tile_base + n0_off)
            u2 = ld_shared_u32(tile_base + n1_off)
            ins = [u0, u1, u2, o0, o1, k0, diff]
            idx = 9
            lines = [
                "{ .reg .b32 v0, x0, x1, A, B, t, f, r; .reg .pred pd;",
                "shf.l.clamp.b32 x0, $3, $2, $5;",
                "setp.ne.u32 pd, $8, 0;",
                "selp.b32 v0, $3, $2, pd;",
                "shf.l.clamp.b32 x1, $4, v0, $6;",
            ]
            op_k0 = "$7"
        else:
            _, w0_off, n0_off, w1_off, n1_off, o0, o1, k0, k1, f_off, fsh = consts
            u0 = ld_shared_u32(tile_base + w0_off)
            u1 = ld_shared_u32(tile_base + n0_off)
            v0 = ld_shared_u32(tile_base + w1_off)
            v1 = ld_shared_u32(tile_base + n1_off)
            ins = [u0, u1, v0, v1, o0, o1, k0]
            idx = 9
            lines = [
                "{ .reg .b32 x0, x1, A, B, t, f, r;",
                "shf.l.clamp.b32 x0, $3, $2, $6;",
                "shf.l.clamp.b32 x1, $5, $4, $7;",
            ]
            op_k0 = "$8"
        if k1 is not None:
            ins.append(k1)
            op_k1 = f"${idx}"
            idx += 1
        if spec.fine == 2:
            fw0, fw1 = ld_shared_v2_u32(tile_base + f_off)
            ins += [fw0, fw1, fsh]
            op_fw0, op_fw1, op_fsh = f"${idx}", f"${idx + 1}", f"${idx + 2}"
        if spec.window < 32:
            mask = (1 << spec.window) - 1
            lines += [f"and.b32 x0, x0, {mask:#x};", f"and.b32 x1, x1, {mask:#x};"]
        for s_idx, x_reg in enumerate(("x0", "x1")):
            lines += [
                f"mul.lo.u32 A, {x_reg}, {op_k0};",
                "shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f;",
                "mad.lo.u32 r, t, 0xfffffff1, A;",
            ]
            if spec.coarse >= 3:
                lines += [f"mul.lo.u32 B, {x_reg}, {op_k1};", "and.b32 B, B, 0x0f0f0f0f;", "add.u32 r, r, B;"]
            if spec.fine == 2:
                fw_op = op_fw0 if s_idx == 0 else op_fw1
                lines += [
                    f"shf.l.wrap.b32 f, {fw_op}, {fw_op}, {op_fsh};",
                    "and.b32 f, f, 0x0c0c0c0c;",
                    f"add.u32 ${s_idx}, r, f;",
                ]
            else:
                lines.append(f"mov.b32 ${s_idx}, r;")
        return _a8r_asm_u32(2, ins, lines + ["}"])
    x0, x1, f0, f1 = fitq2_lane_states(tile_base, lane, kind, global_tile=False)
    r0, r1 = fitq2_lane_codes(x0, x1, f0, f1, lane, kind)
    if _use_factored_q(kind):
        return r0, r1
    return fitq2_codes_to_s8x4x2(r0, r1, kind)


# --------------------------------------------------------------------------------------------- kernel
class W4A16MixedTrellisFitqA8Decode(W4A16MixedTrellisKernel):
    """Routed INT8 decode of a two-tier FITQ 2.0 layer: rot+quant, FC1, act+quant, FC2 (see module docstring).
    The compiled entry has the mixed Trellis ABI (``W4A16MixedTrellisKernel.__call__`` [+ optional ``live_rows_ptr``])."""

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
        routes=None,
        live_rows: bool = False,
        tile_order: str | None = None,
        fitq_n64_major: bool | None = None,
    ):
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            paired_boundary=None,
            compact_weights=False,
            token_major_rotation=False,
            tile_order=tile_order,
            fitq_n64_major=fitq_n64_major,
        )
        self.live_rows = bool(live_rows)
        self.is_gated = bool(self.driver.activation_is_gated)
        # Paired decode uses 8B (scale, sum_a) per K128 block for factored centre2; subclasses
        # (W4A16MixedTrellisFitqA8DecodeSlots) inherit the 4B scale format untouched.
        self._factored_asc = type(self) is W4A16MixedTrellisFitqA8Decode
        if (
            self.driver.trellis_codebook != "fitq"
            or str(self.driver.activation) not in A8R_ACTIVATIONS
            or self.driver.moe_block_size != 8
            or self.driver.direct_topk_routes
            or self.driver.fused_input_rotation
            or self.driver.broadcast_suh
            or self.driver.coupled_hadamard
            or self.driver.rotation_input_dtype != "bf16"
            or not 0 < int(self.size_m) <= A8R_MAX_ROWS
            or self.hidden_size % 128
            or self.intermediate_size % 128
        ):
            raise ValueError(
                "routed INT8 decode requires a FITQ m8 decode (rows 1..64, K % 128 == 0, "
                "per-expert SUH, BF16 input)"
            )
        self.kinds = tuple(a8r_kind(t.fc1.fitq_code) for t in (self.tier0, self.tier1))
        self.tile_words = tuple(int(t.trellis_tile_u32) for t in (self.tier0, self.tier1))
        for kind, words in zip(self.kinds, self.tile_words):
            if words % 2:
                raise ValueError(f"routed INT8 decode stages even-word tiles; {kind} tile has {words} words")
        # None: Q code's runtime unit / 2 in the bound row-scale table's header; else the static factor.
        self.static_units = tuple(
            None if t.fc1.fitq_q else float(t.fc1.fitq_output_unit)
            for t in (self.tier0, self.tier1)
        )
        self.same_tier_code = (
            self.kinds[0] == self.kinds[1] and self.static_units[0] == self.static_units[1]
        )
        self.capacity_routes = int(self.size_m) * int(self.top_k)
        self.nkb_h = self.hidden_size // 128
        self.nkb_i = self.intermediate_size // 128
        asc_bytes = 8 if self._factored_asc else 4
        layout = a8r_scratch_layout(
            self.capacity_routes, self.hidden_size, self.intermediate_size,
            is_gated=self.is_gated, asc_bytes=asc_bytes,
        )
        sizes = a8r_buffer_bytes(
            self.capacity_routes, self.hidden_size, self.intermediate_size, is_gated=self.is_gated
        )
        for name, (buf, off, nbytes) in layout.items():
            if off + nbytes > sizes[buf]:
                raise ValueError(f"routed INT8 decode scratch {name} does not fit {buf}")
        self.layout = {name: off for name, (_, off, _) in layout.items()}
        self.sm121 = _a8r_is_sm121()
        if routes is None:
            ovr = _A8R_ROUTE_OVERRIDE.get()
            if ovr is not None:
                routes = ovr
            else:
                routes = a8r_routes(
                    self.hidden_size,
                    self.intermediate_size,
                    max_rows=int(self.size_m),
                    sm121=self.sm121,
                    tile_words=max(self.tile_words),
                    aligned_n64=all(w % 4 == 0 for w in self.tile_words),
                )
        self.routes = tuple((int(r), tuple(f1), tuple(f2)) for r, f1, f2 in routes)
        if not self.routes or self.routes[-1][0] < int(self.size_m):
            raise ValueError("routed INT8 decode routes must cover the planned capacity")
        smem = a8r_check_routes(
            self.hidden_size, self.intermediate_size, self.routes, max(self.tile_words), sm121=self.sm121
        )
        self.shared_words = (smem + 3) // 4
        # Merge consecutive equal routes per GEMM so __call__ never compiles duplicate cubin kernels.
        self.fc1_routes = self._dedup_gemm_routes(self.routes, idx=1)
        self.fc2_routes = self._dedup_gemm_routes(self.routes, idx=2)

    @staticmethod
    def _dedup_gemm_routes(routes, *, idx: int):
        out = []
        for entry in routes:
            pair = (entry[0], entry[idx])
            if out and out[-1][1] == pair[1]:
                out[-1] = pair
            else:
                out.append(pair)
        return tuple(out)

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "fitq_a8_decode",
                A8R_VERSION,
                self.sm121,
                self._factored_asc,
                self.kinds,
                tuple(a8r_fragment(k) for k in self.kinds),
                tuple(FITQ2_LOW_CODES.get(k) for k in self.kinds),
                (_fitq_mod.FITQ_K0, _fitq_mod.FITQ_K1),
                self.tile_words,
                self.static_units,
                self.routes,
                self.live_rows,
                self.is_gated,
                A8R_STAGES,
            ),
        )

    # ------------------------------------------------------------------ addressing (the one helper)
    @cute.jit
    def _tile_addr(
        self,
        w_base: Int64,
        is_fc1: cutlass.Constexpr,
        proj: Int32,
        local: Int32,
        gate_cnt: Int32,
        k16: Int32,
        n16: Int32,
        tile_words: cutlass.Constexpr,
    ) -> Int64:
        """Global byte address of K16 row ``k16``, N16 tile ``n16`` of tier-local expert ``local``."""
        if cutlass.const_expr(self.fitq_n64_major):
            if cutlass.const_expr(is_fc1):
                k_tiles = self.hidden_size // 16
                n_tiles = self.intermediate_size // 16
                plane_expert = (
                    Int64(proj) * Int64(gate_cnt) + Int64(local)
                    if cutlass.const_expr(self.is_gated)
                    else Int64(local)
                )
            else:
                k_tiles = self.intermediate_size // 16
                n_tiles = self.hidden_size // 16
                plane_expert = Int64(local)
            expert_u32 = plane_expert * Int64(k_tiles * n_tiles * tile_words)
            return w_base + (
                expert_u32 + fitq2_n64_major_tile_offset_u32(k16, n16, k_tiles, n_tiles, tile_words)
            ) * Int64(4)
        if cutlass.const_expr(is_fc1):
            plane_expert = (
                Int64(proj) * Int64(gate_cnt) + Int64(local)
                if cutlass.const_expr(self.is_gated)
                else Int64(local)
            )
            tile = (
                plane_expert * Int64(self.hidden_size // 16) + Int64(k16)
            ) * Int64(self.intermediate_size // 16) + Int64(n16)
        else:
            tile = (
                Int64(local) * Int64(self.intermediate_size // 16) + Int64(k16)
            ) * Int64(self.hidden_size // 16) + Int64(n16)
        return w_base + tile * Int64(4 * tile_words)

    # ------------------------------------------------------------------ 1. rotation + quantisation
    @cute.kernel
    def rot_quant_kernel(
        self,
        x_input: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        active_m: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """One warp per ``(route, K128 block)`` (4 warps/CTA): BF16 -> FP16 * SUH -> H128 -> FP16 -> INT8."""
        cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        tid = Int32(cute.arch.thread_idx()[0])
        cta = Int32(cute.arch.block_idx()[0])
        lane = tid & Int32(31)
        unit = cta * Int32(4) + (tid >> Int32(5))
        nblk = Int32(self.nkb_h)
        if unit < eff_m * Int32(self.top_k) * nblk:
            if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0):
                tk_sh = self.top_k.bit_length() - 1
                tb = unit >> Int32(tk_sh)
                k = unit & Int32(self.top_k - 1)
            else:
                tb = unit // Int32(self.top_k)
                k = unit - tb * Int32(self.top_k)
            if cutlass.const_expr((self.nkb_h & (self.nkb_h - 1)) == 0):
                nb_sh = self.nkb_h.bit_length() - 1
                token = tb >> Int32(nb_sh)
                blk = tb & Int32(self.nkb_h - 1)
            else:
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
                xw0, xw1 = ld_global_nc_v2_u32(get_ptr_as_int64(x_input, x_off))
                xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                sg0 = _lane_bit_sign_f32(lane, Int32(1))
                sg1 = _lane_bit_sign_f32(lane, Int32(2))
                sg2 = _lane_bit_sign_f32(lane, Int32(4))
                sg3 = _lane_bit_sign_f32(lane, Int32(8))
                sg4 = _lane_bit_sign_f32(lane, Int32(16))
                q_base = get_ptr_as_int64(rotation_gate, Int64(0))
                row = Int64(route) * Int64(self.hidden_size) + Int64(blk * Int32(128) + _lane_block_word(lane))
                asc_stride = 8 if self._factored_asc else 4
                s_idx = (Int64(route) * Int64(self.nkb_h) + Int64(blk)) * Int64(asc_stride)
                if cutlass.const_expr(self.is_gated):
                    gw0, gw1 = ld_global_nc_v2_u32(get_ptr_as_int64(gate_suh, s_off))
                    uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                    gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, gw0))
                    gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, gw1))
                    uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                    uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                    gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = self.driver._had128_quad_pair_branchless(
                        gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                    )
                    g0, g1, g2, g3 = _fp16_round4(gh0, gh1, gh2, gh3)
                    u0, u1, u2, u3 = _fp16_round4(uh0, uh1, uh2, uh3)
                    wg, sgate, sum_g = _quant_block_quad(g0, g1, g2, g3)
                    wu, sup, sum_u = _quant_block_quad(u0, u1, u2, u3)
                    st_global_u32(q_base + Int64(self.layout["aq_gate"]) + row, wg)
                    st_global_u32(q_base + Int64(self.layout["aq_up"]) + row, wu)
                    if lane == Int32(0):
                        s_base = get_ptr_as_int64(rotation_up, Int64(0))
                        if cutlass.const_expr(self._factored_asc):
                            _st_global_v2_u32(s_base + Int64(self.layout["asc_gate"]) + s_idx, _f32_bits(sgate), sum_g)
                            _st_global_v2_u32(s_base + Int64(self.layout["asc_up"]) + s_idx, _f32_bits(sup), sum_u)
                        else:
                            st_global_f32(s_base + Int64(self.layout["asc_gate"]) + s_idx, sgate)
                            st_global_f32(s_base + Int64(self.layout["asc_up"]) + s_idx, sup)
                else:
                    uw0, uw1 = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh, s_off))
                    uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                    uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                    uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(
                        uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                    )
                    u0, u1, u2, u3 = _fp16_round4(uh0, uh1, uh2, uh3)
                    wu, sup, sum_u = _quant_block_quad(u0, u1, u2, u3)
                    st_global_u32(q_base + Int64(self.layout["aq_up"]) + row, wu)
                    if lane == Int32(0):
                        if cutlass.const_expr(self._factored_asc):
                            _st_global_v2_u32(q_base + Int64(self.layout["asc_up"]) + s_idx, _f32_bits(sup), sum_u)
                        else:
                            st_global_f32(q_base + Int64(self.layout["asc_up"]) + s_idx, sup)

    # ------------------------------------------------------------------ 3. activation + quantisation
    @cute.jit
    def _act_quad_gated(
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
        """Gated A16 ``_activate_h128_quad`` math (pair H128, SV, clamp, SiLU/SiTU, SD, H128) in natural order."""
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
            beta = Float32(SITU_DEFAULT_BETA)
            inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
            fm = self.driver.fast_math
            a0 = (
                beta * cute.math.tanh(ig0 * inv_beta, fastmath=fm) * self.driver._sigmoid_f32(ig0)
                * linear_beta * cute.math.tanh(iu0 / linear_beta, fastmath=fm) * sd0
            )
            a1 = (
                beta * cute.math.tanh(ig1 * inv_beta, fastmath=fm) * self.driver._sigmoid_f32(ig1)
                * linear_beta * cute.math.tanh(iu1 / linear_beta, fastmath=fm) * sd1
            )
            a2 = (
                beta * cute.math.tanh(ig2 * inv_beta, fastmath=fm) * self.driver._sigmoid_f32(ig2)
                * linear_beta * cute.math.tanh(iu2 / linear_beta, fastmath=fm) * sd2
            )
            a3 = (
                beta * cute.math.tanh(ig3 * inv_beta, fastmath=fm) * self.driver._sigmoid_f32(ig3)
                * linear_beta * cute.math.tanh(iu3 / linear_beta, fastmath=fm) * sd3
            )
        else:
            a0 = self.driver._gated_silu(ig0) * iu0 * sd0
            a1 = self.driver._gated_silu(ig1) * iu1 * sd1
            a2 = self.driver._gated_silu(ig2) * iu2 * sd2
            a3 = self.driver._gated_silu(ig3) * iu3 * sd3
        return self.driver._had128_quad_branchless(a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4)

    @cute.jit
    def _act_quad_ungated(
        self,
        up01: Uint32,
        up23: Uint32,
        svu01: Uint32,
        svu23: Uint32,
        sd01: Uint32,
        sd23: Uint32,
        lane: Int32,
    ):
        """Ungated A16 ``clamped_relu2`` / ``relu2`` math (H128, SV, act, SD, H128) in natural order."""
        u0, u1 = f16x2_to_f32x2(up01)
        u2, u3 = f16x2_to_f32x2(up23)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4)
        svu0, svu1 = f16x2_to_f32x2(svu01)
        svu2, svu3 = f16x2_to_f32x2(svu23)
        sd0, sd1 = f16x2_to_f32x2(sd01)
        sd2, sd3 = f16x2_to_f32x2(sd23)
        if cutlass.const_expr(self.driver.activation_is_clamped_relu2):
            a0, a1, a2, a3 = self.driver._rotated_clamped_relu2_quad(
                uh0, uh1, uh2, uh3, svu0, svu1, svu2, svu3, sd0, sd1, sd2, sd3
            )
        else:
            a0, a1, a2, a3 = self.driver._rotated_relu2_quad(
                uh0, uh1, uh2, uh3, svu0, svu1, svu2, svu3, sd0, sd1, sd2, sd3
            )
        return self.driver._had128_quad_branchless(a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4)

    @cute.kernel
    def act_quant_kernel(
        self,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        rotation_up: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        active_m: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """One warp per ``(route, K128 block)`` (2 warps/CTA): FC1 FP16 -> activation -> FP16 -> INT8 for FC2."""
        cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        tid = Int32(cute.arch.thread_idx()[0])
        cta = Int32(cute.arch.block_idx()[0])
        lane = tid & Int32(31)
        unit = cta * Int32(2) + (tid >> Int32(5))
        nblk = Int32(self.nkb_i)
        if unit < eff_m * Int32(self.top_k) * nblk:
            if cutlass.const_expr((self.nkb_i & (self.nkb_i - 1)) == 0):
                nb_sh = self.nkb_i.bit_length() - 1
                route = unit >> Int32(nb_sh)
                blk = unit & Int32(self.nkb_i - 1)
            else:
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
                if cutlass.const_expr(self.is_gated):
                    s_off = Int64(expert) * Int64(3 * self.intermediate_size) + Int64(col0)
                    svg01, svg23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off))
                    svu01, svu23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz))
                    sd01, sd23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz + isz))
                    cute.arch.griddepcontrol_wait()
                    g_off = Int64(route) * Int64(2 * self.intermediate_size) + Int64(col0)
                    gp01, gp23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, g_off))
                    up01, up23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, g_off + isz))
                    o0, o1, o2, o3 = self._act_quad_gated(
                        gp01, gp23, up01, up23, svg01, svg23, svu01, svu23, sd01, sd23, lane
                    )
                else:
                    s_off = Int64(expert) * Int64(2 * self.intermediate_size) + Int64(col0)
                    svu01, svu23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off))
                    sd01, sd23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_off + isz))
                    cute.arch.griddepcontrol_wait()
                    u_off = Int64(route) * isz + Int64(col0)
                    up01, up23 = _ld_global_cg_v2_u32(get_ptr_as_int64(fc1, u_off))
                    o0, o1, o2, o3 = self._act_quad_ungated(up01, up23, svu01, svu23, sd01, sd23, lane)
                f0, f1, f2, f3 = _fp16_round4(o0, o1, o2, o3)
                word, s_blk, sum_a = _quant_block_quad(f0, f1, f2, f3)
                q_base = get_ptr_as_int64(activated, Int64(0)) + Int64(self.layout["aq_act"])
                st_global_u32(q_base + Int64(route) * isz + Int64(blk * Int32(128) + _lane_block_word(lane)), word)
                if lane == Int32(0):
                    s_buf = rotation_up if cutlass.const_expr(self.is_gated) else activated
                    s_base = get_ptr_as_int64(s_buf, Int64(0)) + Int64(self.layout["asc_act"])
                    if cutlass.const_expr(self._factored_asc):
                        _st_global_v2_u32(
                            s_base + (Int64(route) * Int64(self.nkb_i) + Int64(blk)) * Int64(8),
                            _f32_bits(s_blk),
                            sum_a,
                        )
                    else:
                        st_global_f32(
                            s_base + (Int64(route) * Int64(self.nkb_i) + Int64(blk)) * Int64(4),
                            s_blk,
                        )

    # ------------------------------------------------------------------ 2/4. routed INT8 GEMM helpers
    def _gemm_geom(self, is_fc1: bool):
        """``(K, K128 blocks, K1024 splits, N16 tiles per projection, output columns)``."""
        if is_fc1:
            fc1_cols = 2 * self.intermediate_size if self.is_gated else self.intermediate_size
            k, n16, cols = self.hidden_size, self.intermediate_size // 16, fc1_cols
        else:
            k, n16, cols = self.intermediate_size, self.hidden_size // 16, self.hidden_size
        return k, k // 128, (k + 1023) // 1024, n16, cols

    def _smem_storage(self, words: int):
        class Storage:
            pass

        Storage.__annotations__ = {"smem": cute.struct.Align[cute.struct.MemRange[Uint32, max(16, words)], 128]}
        return cute.struct(Storage)

    # ------------------------------------------------------------------ legacy staging helpers (inherited by slots)
    @cute.jit
    def _issue_coop_b_slab(
        self,
        stage: Int32,
        tid: Int32,
        b_slab_addr: Int64,
        b_hoisted_offs: cute.Tensor,
        b_off: cutlass.Constexpr[int],
        b_slab_bytes: cutlass.Constexpr[int],
        b_total_chunks: cutlass.Constexpr[int],
        b_passes: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        smem_base: Int32,
    ):
        """Legacy CTA-cooperative 16-byte ``cp.async.cg`` (inherited by ``W4A16MixedTrellisFitqA8DecodeSlots``)."""
        b_stage = smem_base + Int32(b_off) + stage * Int32(b_slab_bytes)
        for p in cutlass.range_constexpr(b_passes):
            if cutlass.const_expr((p + 1) * cta_threads <= b_total_chunks):
                dst = b_stage + Int32(p * cta_threads * 16) + tid * Int32(16)
                src = b_slab_addr + b_hoisted_offs[p]
                if use_evict_first != Int32(0):
                    _cp_async4_l2hint(dst, src, b_l2_policy)
                else:
                    cp_async4_shared_global(dst, src)
            else:
                rem = b_total_chunks - p * cta_threads
                if tid < Int32(rem):
                    dst = b_stage + Int32(p * cta_threads * 16) + tid * Int32(16)
                    src = b_slab_addr + b_hoisted_offs[p]
                    if use_evict_first != Int32(0):
                        _cp_async4_l2hint(dst, src, b_l2_policy)
                    else:
                        cp_async4_shared_global(dst, src)

    @cute.jit
    def _issue_coop_b_slab_n64(
        self,
        stage: Int32,
        g_tid: Int32,
        b_group_kb: Int64,
        b_group_smem_off: Int32,
        b_off: cutlass.Constexpr[int],
        b_slab_bytes: cutlass.Constexpr[int],
        group_chunks: cutlass.Constexpr[int],
        group_passes: cutlass.Constexpr[int],
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        smem_base: Int32,
    ):
        """Legacy N64-major CTA-cooperative staging (inherited by ``W4A16MixedTrellisFitqA8DecodeSlots``)."""
        b_stage_g = smem_base + Int32(b_off) + stage * Int32(b_slab_bytes) + b_group_smem_off
        for p in cutlass.range_constexpr(group_passes):
            off_bytes = p * 128 * 16
            if cutlass.const_expr((p + 1) * 128 <= group_chunks):
                dst = b_stage_g + Int32(off_bytes)
                src = b_group_kb + Int64(off_bytes)
                if use_evict_first != Int32(0):
                    _cp_async4_l2hint(dst, src, b_l2_policy)
                else:
                    cp_async4_shared_global(dst, src)
            else:
                rem = group_chunks - p * 128
                if g_tid < Int32(rem):
                    dst = b_stage_g + Int32(off_bytes)
                    src = b_group_kb + Int64(off_bytes)
                    if use_evict_first != Int32(0):
                        _cp_async4_l2hint(dst, src, b_l2_policy)
                    else:
                        cp_async4_shared_global(dst, src)

    @cute.jit
    def _issue_coop_a_slab(
        self,
        kb: Int32,
        stage: Int32,
        tid: Int32,
        aq_base: Int64,
        asc_base: Int64,
        a_route: Int32,
        a_valid: Int32,
        sc_route: Int32,
        sc_valid: Int32,
        k_size: cutlass.Constexpr[int],
        nkb: cutlass.Constexpr[int],
        smem_base: Int32,
        a_off: cutlass.Constexpr[int],
        asc_off: cutlass.Constexpr[int],
        nt: cutlass.Constexpr[int],
    ):
        """Legacy 4B-scale A-slab staging (inherited by ``W4A16MixedTrellisFitqA8DecodeSlots``)."""
        if tid < Int32(64):
            r = tid >> Int32(3)
            ch = tid & Int32(7)
            a_dst = (
                smem_base
                + Int32(a_off)
                + stage * Int32(8 * A8R_STAGE_STRIDE)
                + r * Int32(A8R_STAGE_STRIDE)
                + ch * Int32(16)
            )
            a_src = (
                aq_base
                + a_route.to(Int64) * Int64(k_size)
                + kb.to(Int64) * Int64(128)
                + (ch * Int32(16)).to(Int64)
            )
            _cp_async_ca16_zfill(a_dst, a_src, cutlass.select_(a_valid != Int32(0), Int32(16), Int32(0)))
        if cutlass.const_expr(nt == 2):
            if tid < Int32(8):
                sc_dst = smem_base + Int32(asc_off) + stage * Int32(32) + tid * Int32(4)
                sc_src = asc_base + (sc_route.to(Int64) * Int64(nkb) + kb.to(Int64)) * Int64(4)
                _cp_async_ca4_zfill(sc_dst, sc_src, cutlass.select_(sc_valid != Int32(0), Int32(4), Int32(0)))
        else:
            if tid >= Int32(64) and tid < Int32(72):
                r = tid - Int32(64)
                sc_dst = smem_base + Int32(asc_off) + stage * Int32(32) + r * Int32(4)
                sc_src = asc_base + (sc_route.to(Int64) * Int64(nkb) + kb.to(Int64)) * Int64(4)
                _cp_async_ca4_zfill(sc_dst, sc_src, cutlass.select_(sc_valid != Int32(0), Int32(4), Int32(0)))

    @cute.jit
    def _stage_block_split(
        self,
        slot: Int32,
        w_base: Int64,
        is_fc1: cutlass.Constexpr,
        proj: Int32,
        local: Int32,
        gate_cnt: Int32,
        kb: Int32,
        n16: Int32,
        lane: Int32,
        nkb: cutlass.Constexpr,
        tile_words: cutlass.Constexpr,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        """Legacy split-K input-major staging (inherited by ``W4A16MixedTrellisFitqA8DecodeSlots``)."""
        if kb < Int32(nkb):
            if cutlass.const_expr(tile_words % 4 == 0):
                q = tile_words // 4
                n_ch = 8 * q
                for it in cutlass.range_constexpr((n_ch + 31) // 32):
                    ch = lane + Int32(32 * it)
                    if cutlass.const_expr((it + 1) * 32 <= n_ch):
                        t = ch // Int32(q)
                        w = ch - t * Int32(q)
                        dst = slot + t * Int32(4 * tile_words) + w * Int32(16)
                        src = self._tile_addr(
                            w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16, tile_words
                        ) + Int64(w) * Int64(16)
                        if use_evict_first != Int32(0):
                            _cp_async4_l2hint(dst, src, b_l2_policy)
                        else:
                            cp_async4_shared_global(dst, src)
                    else:
                        if ch < Int32(n_ch):
                            t = ch // Int32(q)
                            w = ch - t * Int32(q)
                            dst = slot + t * Int32(4 * tile_words) + w * Int32(16)
                            src = self._tile_addr(
                                w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16, tile_words
                            ) + Int64(w) * Int64(16)
                            if use_evict_first != Int32(0):
                                _cp_async4_l2hint(dst, src, b_l2_policy)
                            else:
                                cp_async4_shared_global(dst, src)
            else:
                half = tile_words // 2
                n_ch = 8 * half
                for it in cutlass.range_constexpr((n_ch + 31) // 32):
                    ch = lane + Int32(32 * it)
                    if cutlass.const_expr((it + 1) * 32 <= n_ch):
                        t = ch // Int32(half)
                        w = ch - t * Int32(half)
                        src = self._tile_addr(
                            w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16, tile_words
                        )
                        cp_async_u64_shared_global(
                            slot + t * Int32(4 * tile_words) + w * Int32(8), src + Int64(w) * Int64(8)
                        )
                    else:
                        if ch < Int32(n_ch):
                            t = ch // Int32(half)
                            w = ch - t * Int32(half)
                            src = self._tile_addr(
                                w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16, tile_words
                            )
                            cp_async_u64_shared_global(
                                slot + t * Int32(4 * tile_words) + w * Int32(8), src + Int64(w) * Int64(8)
                            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _stage_block_split_n64(
        self,
        slot: Int32,
        n16_base: Int64,
        kb: Int32,
        lane: Int32,
        nkb: cutlass.Constexpr,
        tile_words: cutlass.Constexpr,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        """Legacy split-K N64-major staging (inherited by ``W4A16MixedTrellisFitqA8DecodeSlots``)."""
        if kb < Int32(nkb):
            tile_bytes = 4 * tile_words
            k16_stride_bytes = 4 * tile_bytes
            blk_base = n16_base + Int64(kb) * Int64(8 * k16_stride_bytes)
            if cutlass.const_expr(tile_words % 4 == 0):
                q = tile_words // 4
                n_ch = 8 * q
                for it in cutlass.range_constexpr((n_ch + 31) // 32):
                    ch = lane + Int32(32 * it)
                    if cutlass.const_expr((it + 1) * 32 <= n_ch):
                        t = ch // Int32(q)
                        w = ch - t * Int32(q)
                        dst = slot + t * Int32(tile_bytes) + w * Int32(16)
                        src = blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(16))
                        if use_evict_first != Int32(0):
                            _cp_async4_l2hint(dst, src, b_l2_policy)
                        else:
                            cp_async4_shared_global(dst, src)
                    else:
                        if ch < Int32(n_ch):
                            t = ch // Int32(q)
                            w = ch - t * Int32(q)
                            dst = slot + t * Int32(tile_bytes) + w * Int32(16)
                            src = blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(16))
                            if use_evict_first != Int32(0):
                                _cp_async4_l2hint(dst, src, b_l2_policy)
                            else:
                                cp_async4_shared_global(dst, src)
            else:
                half = tile_words // 2
                n_ch = 8 * half
                for it in cutlass.range_constexpr((n_ch + 31) // 32):
                    ch = lane + Int32(32 * it)
                    if cutlass.const_expr((it + 1) * 32 <= n_ch):
                        t = ch // Int32(half)
                        w = ch - t * Int32(half)
                        cp_async_u64_shared_global(
                            slot + t * Int32(tile_bytes) + w * Int32(8),
                            blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(8)),
                        )
                    else:
                        if ch < Int32(n_ch):
                            t = ch // Int32(half)
                            w = ch - t * Int32(half)
                            cp_async_u64_shared_global(
                                slot + t * Int32(tile_bytes) + w * Int32(8),
                                blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(8)),
                            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _rescale(self, total: cute.Tensor, acc0: Uint32, acc1: Uint32, acc2: Uint32, acc3: Uint32,
                 s_row0: Int64, s_row1: Int64, kb: Int32):
        """Legacy 4B-scale rescale (inherited by ``W4A16MixedTrellisFitqA8DecodeSlots``)."""
        s0 = _ld_dep_f32(s_row0 + Int64(kb) * Int64(4))
        s1 = _ld_dep_f32(s_row1 + Int64(kb) * Int64(4))
        total[0] = a8_rescale(total[0], acc0, s0)
        total[1] = a8_rescale(total[1], acc1, s1)
        total[2] = a8_rescale(total[2], acc2, s0)
        total[3] = a8_rescale(total[3], acc3, s1)

    # ------------------------------------------------------------------ Mode A: Cooperative contiguous-N serial-K (#1054 R1)
    @cute.jit
    def _issue_coop_b_slab_r1(
        self,
        stage: Int32,
        tid: Int32,
        b_slab_addr: Int64,
        b_hoisted_offs: cute.Tensor,
        b_off: cutlass.Constexpr[int],
        b_slab_bytes: cutlass.Constexpr[int],
        b_total_chunks: cutlass.Constexpr[int],
        b_passes: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        b_l2_policy: Uint64,
        smem_base: Int32,
    ):
        """CTA-cooperative 16-byte ``cp.async.cg`` of one K128/K256 x ``nt*16`` weight slab (pre-selected L2 policy)."""
        b_stage = smem_base + Int32(b_off) + stage * Int32(b_slab_bytes)
        for p in cutlass.range_constexpr(b_passes):
            if cutlass.const_expr((p + 1) * cta_threads <= b_total_chunks):
                dst = b_stage + Int32(p * cta_threads * 16) + tid * Int32(16)
                src = b_slab_addr + b_hoisted_offs[p].to(Int64)
                _cp_async4_l2hint(dst, src, b_l2_policy)
            else:
                rem = b_total_chunks - p * cta_threads
                if tid < Int32(rem):
                    dst = b_stage + Int32(p * cta_threads * 16) + tid * Int32(16)
                    src = b_slab_addr + b_hoisted_offs[p].to(Int64)
                    _cp_async4_l2hint(dst, src, b_l2_policy)

    @cute.jit
    def _issue_coop_b_slab_n64_r1(
        self,
        stage: Int32,
        g_tid: Int32,
        b_group_kb: Int64,
        b_group_smem_off: Int32,
        b_off: cutlass.Constexpr[int],
        b_slab_bytes: cutlass.Constexpr[int],
        group_chunks: cutlass.Constexpr[int],
        group_passes: cutlass.Constexpr[int],
        grp_thr: cutlass.Constexpr[int],
        b_l2_policy: Uint64,
        smem_base: Int32,
    ):
        """CTA-cooperative 16-byte ``cp.async.cg`` of N64-major K128/K256 weight slab(s) for ``nt in (4, 8)``.

        Each ``grp_thr``-thread sub-CTA (64 threads for ``4w x 2 N16``, 128 threads for ``nt=4`` or ``8w x 1 N16``)
        copies one N64 group's contiguous ``k16_rows * 4 * tile_bytes`` slab directly into N64-group-major SMEM
        with zero divide/mod and zero hoisted offset table."""
        b_stage_g = smem_base + Int32(b_off) + stage * Int32(b_slab_bytes) + b_group_smem_off
        for p in cutlass.range_constexpr(group_passes):
            off_bytes = p * grp_thr * 16
            if cutlass.const_expr((p + 1) * grp_thr <= group_chunks):
                dst = b_stage_g + Int32(off_bytes)
                src = b_group_kb + Int64(off_bytes)
                _cp_async4_l2hint(dst, src, b_l2_policy)
            else:
                rem = group_chunks - p * grp_thr
                if g_tid < Int32(rem):
                    dst = b_stage_g + Int32(off_bytes)
                    src = b_group_kb + Int64(off_bytes)
                    _cp_async4_l2hint(dst, src, b_l2_policy)

    @cute.jit
    def _issue_coop_a_slab_r1(
        self,
        kb_base: Int32,
        stage: Int32,
        tid: Int32,
        aq_base: Int64,
        asc_base: Int64,
        a_route: Int32,
        a_valid: Int32,
        sc_route: Int32,
        sc_valid: Int32,
        k_size: cutlass.Constexpr[int],
        nkb: cutlass.Constexpr[int],
        smem_base: Int32,
        a_off: cutlass.Constexpr[int],
        asc_off: cutlass.Constexpr[int],
        k_step: cutlass.Constexpr[int],
    ):
        """Stage ``k_step`` (1 or 2) 8-row INT8 A-slabs (144 B/row) + 8B ``(scale, sum_a)`` pairs; dead rows are
        elided so padded rows generate zero global/L2/SMEM traffic."""
        if cutlass.const_expr(k_step == 2):
            if a_valid != Int32(0):
                half = tid >> Int32(6)
                r = (tid >> Int32(3)) & Int32(7)
                ch = tid & Int32(7)
                a_dst = (
                    smem_base
                    + Int32(a_off)
                    + stage * Int32(2 * 8 * A8R_STAGE_STRIDE)
                    + (half * Int32(8) + r) * Int32(A8R_STAGE_STRIDE)
                    + ch * Int32(16)
                )
                a_src = (
                    aq_base
                    + a_route.to(Int64) * Int64(k_size)
                    + (kb_base + half).to(Int64) * Int64(128)
                    + (ch * Int32(16)).to(Int64)
                )
                _cp_async_ca16(a_dst, a_src)
            if tid < Int32(16):
                if sc_valid != Int32(0):
                    sc_half = tid >> Int32(3)
                    sc_dst = smem_base + Int32(asc_off) + stage * Int32(128) + tid * Int32(8)
                    sc_src = asc_base + (sc_route.to(Int64) * Int64(nkb) + (kb_base + sc_half).to(Int64)) * Int64(8)
                    _cp_async_ca8(sc_dst, sc_src)
        else:
            if tid < Int32(64):
                if a_valid != Int32(0):
                    r = tid >> Int32(3)
                    ch = tid & Int32(7)
                    a_dst = (
                        smem_base
                        + Int32(a_off)
                        + stage * Int32(8 * A8R_STAGE_STRIDE)
                        + r * Int32(A8R_STAGE_STRIDE)
                        + ch * Int32(16)
                    )
                    a_src = (
                        aq_base
                        + a_route.to(Int64) * Int64(k_size)
                        + kb_base.to(Int64) * Int64(128)
                        + (ch * Int32(16)).to(Int64)
                    )
                    _cp_async_ca16(a_dst, a_src)
            if tid < Int32(8):
                if sc_valid != Int32(0):
                    sc_dst = smem_base + Int32(asc_off) + stage * Int32(64) + tid * Int32(8)
                    sc_src = asc_base + (sc_route.to(Int64) * Int64(nkb) + kb_base.to(Int64)) * Int64(8)
                    _cp_async_ca8(sc_dst, sc_src)

    @cute.jit
    def _coop_compute_k128(
        self,
        a_rd: Int32,
        asc_rd: Int32,
        b_warp_base: Int32,
        split_a0: Float32,
        split_a1: Float32,
        split_a2: Float32,
        split_a3: Float32,
        split_b0: Float32,
        split_b1: Float32,
        split_b2: Float32,
        split_b3: Float32,
        npw: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        tile_words: cutlass.Constexpr[int],
        factored_q: cutlass.Constexpr[bool],
        centre2: cutlass.Constexpr[int],
        b_row_stride: cutlass.Constexpr[int],
        consts,
        lane: Int32,
    ):
        init_acc = Uint32(0) if cutlass.const_expr(factored_q) else Uint32(A8_MAGIC_BITS)
        if cutlass.const_expr(npw == 2):
            b_a = b_warp_base
            b_b = b_warp_base + Int32(4 * tile_words)
            x0, x1, x2, x3 = ld_shared_v4_u32(a_rd)
            w0_0, w0_1 = _decode_weights(b_a, lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_a + Int32(b_row_stride), lane, consts, kind)
            aa0, aa1, aa2, aa3 = imma_m16n8k32_s8(
                init_acc, init_acc, init_acc, init_acc, w0_0, w0_1, w1_0, w1_1, x0, x1
            )
            w0_0, w0_1 = _decode_weights(b_a + Int32(2 * b_row_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_a + Int32(3 * b_row_stride), lane, consts, kind)
            aa0, aa1, aa2, aa3 = imma_m16n8k32_s8(aa0, aa1, aa2, aa3, w0_0, w0_1, w1_0, w1_1, x2, x3)

            w0_0, w0_1 = _decode_weights(b_b, lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_b + Int32(b_row_stride), lane, consts, kind)
            ab0, ab1, ab2, ab3 = imma_m16n8k32_s8(
                init_acc, init_acc, init_acc, init_acc, w0_0, w0_1, w1_0, w1_1, x0, x1
            )
            w0_0, w0_1 = _decode_weights(b_b + Int32(2 * b_row_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_b + Int32(3 * b_row_stride), lane, consts, kind)
            ab0, ab1, ab2, ab3 = imma_m16n8k32_s8(ab0, ab1, ab2, ab3, w0_0, w0_1, w1_0, w1_1, x2, x3)

            x4, x5, x6, x7 = ld_shared_v4_u32(a_rd + Int32(16))
            w0_0, w0_1 = _decode_weights(b_a + Int32(4 * b_row_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_a + Int32(5 * b_row_stride), lane, consts, kind)
            aa0, aa1, aa2, aa3 = imma_m16n8k32_s8(aa0, aa1, aa2, aa3, w0_0, w0_1, w1_0, w1_1, x4, x5)
            w0_0, w0_1 = _decode_weights(b_a + Int32(6 * b_row_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_a + Int32(7 * b_row_stride), lane, consts, kind)
            aa0, aa1, aa2, aa3 = imma_m16n8k32_s8(aa0, aa1, aa2, aa3, w0_0, w0_1, w1_0, w1_1, x6, x7)

            w0_0, w0_1 = _decode_weights(b_b + Int32(4 * b_row_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_b + Int32(5 * b_row_stride), lane, consts, kind)
            ab0, ab1, ab2, ab3 = imma_m16n8k32_s8(ab0, ab1, ab2, ab3, w0_0, w0_1, w1_0, w1_1, x4, x5)
            w0_0, w0_1 = _decode_weights(b_b + Int32(6 * b_row_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_b + Int32(7 * b_row_stride), lane, consts, kind)
            ab0, ab1, ab2, ab3 = imma_m16n8k32_s8(ab0, ab1, ab2, ab3, w0_0, w0_1, w1_0, w1_1, x6, x7)

            s0_bits, sum_a0, s1_bits, sum_a1 = ld_shared_v4_u32(asc_rd)
            if cutlass.const_expr(factored_q):
                split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = (
                    _a8r_rescale_factored_2(
                        split_a0, split_a1, split_a2, split_a3,
                        split_b0, split_b1, split_b2, split_b3,
                        aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3,
                        s0_bits, sum_a0, s1_bits, sum_a1, centre2,
                    )
                )
            else:
                s0, s1 = u32_as_f32(s0_bits), u32_as_f32(s1_bits)
                split_a0 = a8_rescale(split_a0, aa0, s0)
                split_a1 = a8_rescale(split_a1, aa1, s1)
                split_a2 = a8_rescale(split_a2, aa2, s0)
                split_a3 = a8_rescale(split_a3, aa3, s1)
                split_b0 = a8_rescale(split_b0, ab0, s0)
                split_b1 = a8_rescale(split_b1, ab1, s1)
                split_b2 = a8_rescale(split_b2, ab2, s0)
                split_b3 = a8_rescale(split_b3, ab3, s1)
            return split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3
        else:
            x0, x1, x2, x3 = ld_shared_v4_u32(a_rd)
            w0_0, w0_1 = _decode_weights(b_warp_base, lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_warp_base + Int32(b_row_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(
                init_acc, init_acc, init_acc, init_acc, w0_0, w0_1, w1_0, w1_1, x0, x1
            )
            w0_0, w0_1 = _decode_weights(b_warp_base + Int32(2 * b_row_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_warp_base + Int32(3 * b_row_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x2, x3)
            x4, x5, x6, x7 = ld_shared_v4_u32(a_rd + Int32(16))
            w0_0, w0_1 = _decode_weights(b_warp_base + Int32(4 * b_row_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_warp_base + Int32(5 * b_row_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x4, x5)
            w0_0, w0_1 = _decode_weights(b_warp_base + Int32(6 * b_row_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(b_warp_base + Int32(7 * b_row_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x6, x7)
            s0_bits, sum_a0, s1_bits, sum_a1 = ld_shared_v4_u32(asc_rd)
            if cutlass.const_expr(factored_q):
                split_a0, split_a1, split_a2, split_a3 = _a8r_rescale_factored(
                    split_a0, split_a1, split_a2, split_a3, acc0, acc1, acc2, acc3,
                    s0_bits, sum_a0, s1_bits, sum_a1, centre2,
                )
            else:
                s0, s1 = u32_as_f32(s0_bits), u32_as_f32(s1_bits)
                split_a0 = a8_rescale(split_a0, acc0, s0)
                split_a1 = a8_rescale(split_a1, acc1, s1)
                split_a2 = a8_rescale(split_a2, acc2, s0)
                split_a3 = a8_rescale(split_a3, acc3, s1)
            return split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3

    @cute.jit
    def _coop_step_body(
        self,
        s_idx: Int32,
        cur_stage: Int32,
        next_stage: Int32,
        split_a0: Float32,
        split_a1: Float32,
        split_a2: Float32,
        split_a3: Float32,
        split_b0: Float32,
        split_b1: Float32,
        split_b2: Float32,
        split_b3: Float32,
        eff_stages: cutlass.Constexpr[int],
        n_steps: cutlass.Constexpr[int],
        k_step: cutlass.Constexpr[int],
        npw: cutlass.Constexpr[int],
        nkb: cutlass.Constexpr[int],
        k: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        tile_words: cutlass.Constexpr[int],
        factored_q: cutlass.Constexpr[bool],
        centre2: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        asc_off: cutlass.Constexpr[int],
        b_off: cutlass.Constexpr[int],
        b_slab_bytes: cutlass.Constexpr[int],
        b_row_stride: cutlass.Constexpr[int],
        use_n64_group_slab: cutlass.Constexpr[bool],
        b_total_chunks: cutlass.Constexpr[int],
        b_passes: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        group_chunks: cutlass.Constexpr[int],
        group_passes: cutlass.Constexpr[int],
        grp_thr: cutlass.Constexpr[int],
        smem_base: Int32,
        b_tile_base: Int64,
        b_stage_stride_bytes: Int64,
        b_hoisted_offs,
        g_tid: Int32,
        b_group_smem_off: Int32,
        b_warp_off: Int32,
        b_l2_policy: Uint64,
        a_base: Int64,
        s_base: Int64,
        a_route: Int32,
        a_valid: Int32,
        sc_route: Int32,
        sc_valid: Int32,
        a_lane_off: Int32,
        consts,
        tid: Int32,
        lane: Int32,
        c: Int32,
    ):
        cute.arch.cp_async_wait_group(eff_stages - 2)
        cute.arch.sync_threads()

        next_s = s_idx + Int32(eff_stages - 1)
        if next_s < Int32(n_steps):
            if cutlass.const_expr(use_n64_group_slab):
                self._issue_coop_b_slab_n64_r1(
                    next_stage, g_tid, b_tile_base + next_s.to(Int64) * b_stage_stride_bytes,
                    b_group_smem_off, b_off, b_slab_bytes, group_chunks, group_passes, grp_thr,
                    b_l2_policy, smem_base,
                )
            else:
                self._issue_coop_b_slab_r1(
                    next_stage, tid, b_tile_base + next_s.to(Int64) * b_stage_stride_bytes, b_hoisted_offs,
                    b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    b_l2_policy, smem_base,
                )
            self._issue_coop_a_slab_r1(
                next_s * Int32(k_step), next_stage, tid, a_base, s_base,
                a_route, a_valid, sc_route, sc_valid,
                k, nkb, smem_base, a_off, asc_off, k_step,
            )
        cute.arch.cp_async_commit_group()

        a_stage = smem_base + Int32(a_off) + cur_stage * Int32(k_step * 8 * A8R_STAGE_STRIDE) + a_lane_off
        asc_stage = smem_base + Int32(asc_off) + cur_stage * Int32(k_step * 64) + c * Int32(16)
        b_stage = smem_base + Int32(b_off) + cur_stage * Int32(b_slab_bytes) + b_warp_off
        split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._coop_compute_k128(
            a_stage, asc_stage, b_stage,
            split_a0, split_a1, split_a2, split_a3,
            split_b0, split_b1, split_b2, split_b3,
            npw, kind, tile_words, factored_q, centre2, b_row_stride, consts, lane,
        )
        if cutlass.const_expr(k_step == 2):
            split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._coop_compute_k128(
                a_stage + Int32(8 * A8R_STAGE_STRIDE),
                asc_stage + Int32(64),
                b_stage + Int32(8 * b_row_stride),
                split_a0, split_a1, split_a2, split_a3,
                split_b0, split_b1, split_b2, split_b3,
                npw, kind, tile_words, factored_q, centre2, b_row_stride, consts, lane,
            )
        return split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3

    @cute.jit
    def _coop_tier_tile(
        self,
        tier: cutlass.Constexpr[int],
        is_fc1: cutlass.Constexpr[bool],
        nt: cutlass.Constexpr[int],
        smem_base: Int32,
        w_base: Int64,
        g_base: Int64,
        a_base: Int64,
        s_base: Int64,
        out_base: Int64,
        proj: Int32,
        local: Int32,
        gate_cnt: Int32,
        group: Int32,
        a_route: Int32,
        a_valid: Int32,
        sc_route: Int32,
        sc_valid: Int32,
        b_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Cooperative contiguous-N serial-K GEMM (100% bit-exact K1024 order; 4w x 2 N16 + K256 for N128)."""
        kind = self.kinds[tier]
        tile_words = self.tile_words[tier]
        factored_q = _use_factored_q(kind)
        _, centre2 = a8r_fragment(kind)
        k, nkb, splits, n16_proj, cols = self._gemm_geom(is_fc1)
        assert n16_proj % nt == 0, f"coop route nt={nt} requires n16_proj={n16_proj} % nt == 0"
        max_tw = max(self.tile_words)
        npw, n_warps, k_step, stages = a8r_coop_config(nt, tile_words, nkb, self.sm121, max_tw)
        a_off, asc_off, b_off, _, _ = a8r_coop_smem_layout(nt, tile_words, nkb, self.sm121, max_tw)
        n_steps = nkb // k_step
        eff_stages = min(stages, n_steps + 1)
        cta_threads = 32 * n_warps
        tile_bytes = 4 * tile_words
        k16_slab_bytes = nt * tile_bytes
        k16_rows = 8 * k_step
        b_slab_bytes = k16_rows * k16_slab_bytes
        k16_chunks = k16_slab_bytes // 16
        b_total_chunks = k16_rows * k16_chunks
        b_passes = (b_total_chunks + cta_threads - 1) // cta_threads

        g = lane >> Int32(2)
        c = lane & Int32(3)
        n16 = group * Int32(nt) + warp * Int32(npw)
        col = n16 * Int32(16) + g * Int32(2)
        out_col = col
        if cutlass.const_expr(is_fc1 and self.is_gated):
            out_col = proj * Int32(self.intermediate_size) + col

        use_n64_group_slab = self.fitq_n64_major and nt in (4, 8)
        group_slab_bytes = k16_rows * 4 * tile_bytes
        group_chunks = group_slab_bytes // 16
        grp_thr = 64 if (nt == 8 and npw == 2) else 128
        group_passes = (group_chunks + grp_thr - 1) // grp_thr
        b_row_stride = (4 * tile_bytes) if use_n64_group_slab else k16_slab_bytes

        if cutlass.const_expr(use_n64_group_slab):
            g0_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), group * Int32(nt), tile_words
            )
            b_stage_stride_bytes = Int64(group_slab_bytes)
            if cutlass.const_expr(nt == 8):
                ng_stride_bytes = Int64(k // 16) * Int64(4 * tile_bytes)
                if cutlass.const_expr(npw == 2):
                    g_idx = tid >> Int32(6)
                    g_tid = tid & Int32(63)
                    b_warp_off = (
                        (warp >> Int32(1)) * Int32(group_slab_bytes)
                        + (warp & Int32(1)) * Int32(2 * tile_bytes)
                    )
                else:
                    g_idx = tid >> Int32(7)
                    g_tid = tid & Int32(127)
                    b_warp_off = (
                        (warp >> Int32(2)) * Int32(group_slab_bytes)
                        + (warp & Int32(3)) * Int32(tile_bytes)
                    )
                b_tile_base = g0_base + g_idx.to(Int64) * ng_stride_bytes + (g_tid * Int32(16)).to(Int64)
                b_group_smem_off = g_idx * Int32(group_slab_bytes) + g_tid * Int32(16)
            else:
                g_tid = tid
                b_tile_base = g0_base + (tid * Int32(16)).to(Int64)
                b_group_smem_off = tid * Int32(16)
                b_warp_off = warp * Int32(tile_bytes)
            b_hoisted_offs = None
        else:
            b_tile_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), group * Int32(nt), tile_words
            )
            b_k16_stride_bytes = Int32(4 * tile_bytes) if cutlass.const_expr(self.fitq_n64_major) else Int32(n16_proj * tile_bytes)
            b_stage_stride_bytes = Int64(k16_rows) * b_k16_stride_bytes.to(Int64)
            g_tid = tid
            b_group_smem_off = Int32(0)
            b_warp_off = warp * Int32(npw * tile_bytes)

            # Hoist zero-division per-pass 32-bit offsets for the B-slab (saves 50% regs vs Int64).
            b_hoisted_offs = cute.make_rmem_tensor((b_passes,), Int32)
            for p in cutlass.range_constexpr(b_passes):
                ch = tid + Int32(p * cta_threads)
                if cutlass.const_expr((p + 1) * cta_threads <= b_total_chunks):
                    k16 = ch // Int32(k16_chunks)
                    col_ch = ch - k16 * Int32(k16_chunks)
                    b_hoisted_offs[p] = k16 * b_k16_stride_bytes + col_ch * Int32(16)
                else:
                    pass_rem = b_total_chunks - p * cta_threads
                    if tid < Int32(pass_rem):
                        k16 = ch // Int32(k16_chunks)
                        col_ch = ch - k16 * Int32(k16_chunks)
                        b_hoisted_offs[p] = k16 * b_k16_stride_bytes + col_ch * Int32(16)
                    else:
                        b_hoisted_offs[p] = Int32(0)

        consts = _lane_consts_a8r(lane, kind)

        # Stage-0 cold weight fetch starts FIRST before any cold srow/unit load or griddepcontrol_wait.
        if cutlass.const_expr(use_n64_group_slab):
            self._issue_coop_b_slab_n64_r1(
                Int32(0), g_tid, b_tile_base, b_group_smem_off,
                b_off, b_slab_bytes, group_chunks, group_passes, grp_thr,
                b_l2_policy, smem_base,
            )
        else:
            self._issue_coop_b_slab_r1(
                Int32(0), tid, b_tile_base, b_hoisted_offs,
                b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                b_l2_policy, smem_base,
            )

        # Issue async srow + unit loads in parallel with stage-0 weight fetch & PDL wait (never consumed here!).
        if cutlass.const_expr(self.static_units[tier] is None):
            unit = ld_global_nc_f32(g_base - Int64(4))
        else:
            unit = Float32(self.static_units[tier])
        if cutlass.const_expr(is_fc1):
            rs_idx = (
                (proj * gate_cnt + local) * Int32(self.intermediate_size) + col
                if cutlass.const_expr(self.is_gated)
                else local * Int32(self.intermediate_size) + col
            )
        else:
            rs_idx = local * Int32(self.hidden_size) + col
        fa = Float32(0.0)
        fb = Float32(0.0)
        fab = Float32(0.0)
        fbb = Float32(0.0)
        if cutlass.const_expr(npw == 2):
            if c == Int32(0):
                fa, fb = load_srow_pair(g_base, rs_idx)
                fab, fbb = load_srow_pair(g_base, rs_idx + Int32(16))
        else:
            fa, fb = load_srow_pair(g_base, rs_idx)

        # Zero dead-row asc SMEM slots once in prologue (never touched by cp.async -> zero proxy hazard).
        asc_total_slots = eff_stages * k_step * 8
        if tid < Int32(asc_total_slots):
            if ld_shared_i32(smem_base + Int32(32) + (tid & Int32(7)) * Int32(4)) == Int32(0):
                _st_shared_v2_u32(smem_base + Int32(asc_off) + tid * Int32(8), Uint32(0), Uint32(0))

        cute.arch.griddepcontrol_wait()
        self._issue_coop_a_slab_r1(
            Int32(0), Int32(0), tid, a_base, s_base, a_route, a_valid, sc_route, sc_valid,
            k, nkb, smem_base, a_off, asc_off, k_step,
        )
        cute.arch.cp_async_commit_group()

        pre = eff_stages - 1
        for s in cutlass.range_constexpr(1, pre):
            if cutlass.const_expr(use_n64_group_slab):
                self._issue_coop_b_slab_n64_r1(
                    Int32(s), g_tid, b_tile_base + Int64(s) * b_stage_stride_bytes, b_group_smem_off,
                    b_off, b_slab_bytes, group_chunks, group_passes, grp_thr,
                    b_l2_policy, smem_base,
                )
            else:
                self._issue_coop_b_slab_r1(
                    Int32(s), tid, b_tile_base + Int64(s) * b_stage_stride_bytes, b_hoisted_offs,
                    b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    b_l2_policy, smem_base,
                )
            self._issue_coop_a_slab_r1(
                Int32(s * k_step), Int32(s), tid, a_base, s_base, a_route, a_valid, sc_route, sc_valid,
                k, nkb, smem_base, a_off, asc_off, k_step,
            )
            cute.arch.cp_async_commit_group()

        if cutlass.const_expr(npw == 2):
            # All prologue B/A prefetches are in flight in DRAM; stash srow*unit into 512B SMEM to free 4 regs.
            if c == Int32(0):
                st_shared_v4_u32(
                    smem_base + Int32(128) + (warp * Int32(8) + g) * Int32(16),
                    _f32_bits(_mul_rn_f32(fa, unit)),
                    _f32_bits(_mul_rn_f32(fb, unit)),
                    _f32_bits(_mul_rn_f32(fab, unit)),
                    _f32_bits(_mul_rn_f32(fbb, unit)),
                )

        a_lane_off = g * Int32(A8R_STAGE_STRIDE) + c * Int32(32)
        grand_a0 = Float32(0.0)
        grand_a1 = Float32(0.0)
        grand_a2 = Float32(0.0)
        grand_a3 = Float32(0.0)
        grand_b0 = Float32(0.0)
        grand_b1 = Float32(0.0)
        grand_b2 = Float32(0.0)
        grand_b3 = Float32(0.0)

        steps_per_split = 8 // k_step
        if cutlass.const_expr(splits == 1):
            split_a0 = Float32(0.0)
            split_a1 = Float32(0.0)
            split_a2 = Float32(0.0)
            split_a3 = Float32(0.0)
            split_b0 = Float32(0.0)
            split_b1 = Float32(0.0)
            split_b2 = Float32(0.0)
            split_b3 = Float32(0.0)
            cur_stage = Int32(0)
            next_stage = Int32(eff_stages - 1)
            for s_idx in cutlass.range(n_steps, unroll=1):
                cs = (s_idx & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else cur_stage
                ns = ((s_idx + Int32(eff_stages - 1)) & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else next_stage
                split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._coop_step_body(
                    s_idx, cs, ns,
                    split_a0, split_a1, split_a2, split_a3,
                    split_b0, split_b1, split_b2, split_b3,
                    eff_stages, n_steps, k_step, npw, nkb, k, kind, tile_words, factored_q, centre2,
                    a_off, asc_off, b_off, b_slab_bytes, b_row_stride, use_n64_group_slab,
                    b_total_chunks, b_passes, cta_threads, group_chunks, group_passes, grp_thr,
                    smem_base, b_tile_base, b_stage_stride_bytes, b_hoisted_offs,
                    g_tid, b_group_smem_off, b_warp_off, b_l2_policy,
                    a_base, s_base, a_route, a_valid, sc_route, sc_valid, a_lane_off, consts, tid, lane, c,
                )
                if cutlass.const_expr(eff_stages not in (2, 4)):
                    cur_stage = cutlass.select_(cur_stage + Int32(1) < Int32(eff_stages), cur_stage + Int32(1), Int32(0))
                    next_stage = cutlass.select_(next_stage + Int32(1) < Int32(eff_stages), next_stage + Int32(1), Int32(0))
            grand_a0 = add_rn_f32(Float32(0.0), split_a0)
            grand_a1 = add_rn_f32(Float32(0.0), split_a1)
            grand_a2 = add_rn_f32(Float32(0.0), split_a2)
            grand_a3 = add_rn_f32(Float32(0.0), split_a3)
            if cutlass.const_expr(npw == 2):
                grand_b0 = add_rn_f32(Float32(0.0), split_b0)
                grand_b1 = add_rn_f32(Float32(0.0), split_b1)
                grand_b2 = add_rn_f32(Float32(0.0), split_b2)
                grand_b3 = add_rn_f32(Float32(0.0), split_b3)
        elif cutlass.const_expr(nkb % 8 == 0):
            cur_stage = Int32(0)
            next_stage = Int32(eff_stages - 1)
            for sp in cutlass.range(splits, unroll=1):
                split_a0 = Float32(0.0)
                split_a1 = Float32(0.0)
                split_a2 = Float32(0.0)
                split_a3 = Float32(0.0)
                split_b0 = Float32(0.0)
                split_b1 = Float32(0.0)
                split_b2 = Float32(0.0)
                split_b3 = Float32(0.0)
                s_base_idx = sp * Int32(steps_per_split)
                for s_in in cutlass.range(steps_per_split, unroll=1):
                    s_idx = s_base_idx + s_in
                    cs = (s_idx & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else cur_stage
                    ns = ((s_idx + Int32(eff_stages - 1)) & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else next_stage
                    split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._coop_step_body(
                        s_idx, cs, ns,
                        split_a0, split_a1, split_a2, split_a3,
                        split_b0, split_b1, split_b2, split_b3,
                        eff_stages, n_steps, k_step, npw, nkb, k, kind, tile_words, factored_q, centre2,
                        a_off, asc_off, b_off, b_slab_bytes, b_row_stride, use_n64_group_slab,
                        b_total_chunks, b_passes, cta_threads, group_chunks, group_passes, grp_thr,
                        smem_base, b_tile_base, b_stage_stride_bytes, b_hoisted_offs,
                        g_tid, b_group_smem_off, b_warp_off, b_l2_policy,
                        a_base, s_base, a_route, a_valid, sc_route, sc_valid, a_lane_off, consts, tid, lane, c,
                    )
                    if cutlass.const_expr(eff_stages not in (2, 4)):
                        cur_stage = cutlass.select_(cur_stage + Int32(1) < Int32(eff_stages), cur_stage + Int32(1), Int32(0))
                        next_stage = cutlass.select_(next_stage + Int32(1) < Int32(eff_stages), next_stage + Int32(1), Int32(0))
                grand_a0 = add_rn_f32(grand_a0, split_a0)
                grand_a1 = add_rn_f32(grand_a1, split_a1)
                grand_a2 = add_rn_f32(grand_a2, split_a2)
                grand_a3 = add_rn_f32(grand_a3, split_a3)
                if cutlass.const_expr(npw == 2):
                    grand_b0 = add_rn_f32(grand_b0, split_b0)
                    grand_b1 = add_rn_f32(grand_b1, split_b1)
                    grand_b2 = add_rn_f32(grand_b2, split_b2)
                    grand_b3 = add_rn_f32(grand_b3, split_b3)
        else:
            split_a0 = Float32(0.0)
            split_a1 = Float32(0.0)
            split_a2 = Float32(0.0)
            split_a3 = Float32(0.0)
            split_b0 = Float32(0.0)
            split_b1 = Float32(0.0)
            split_b2 = Float32(0.0)
            split_b3 = Float32(0.0)
            cur_stage = Int32(0)
            next_stage = Int32(eff_stages - 1)
            for s_idx in cutlass.range(n_steps, unroll=1):
                cs = (s_idx & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else cur_stage
                ns = ((s_idx + Int32(eff_stages - 1)) & Int32(eff_stages - 1)) if cutlass.const_expr(eff_stages in (2, 4)) else next_stage
                split_a0, split_a1, split_a2, split_a3, split_b0, split_b1, split_b2, split_b3 = self._coop_step_body(
                    s_idx, cs, ns,
                    split_a0, split_a1, split_a2, split_a3,
                    split_b0, split_b1, split_b2, split_b3,
                    eff_stages, n_steps, k_step, npw, nkb, k, kind, tile_words, factored_q, centre2,
                    a_off, asc_off, b_off, b_slab_bytes, b_row_stride, use_n64_group_slab,
                    b_total_chunks, b_passes, cta_threads, group_chunks, group_passes, grp_thr,
                    smem_base, b_tile_base, b_stage_stride_bytes, b_hoisted_offs,
                    g_tid, b_group_smem_off, b_warp_off, b_l2_policy,
                    a_base, s_base, a_route, a_valid, sc_route, sc_valid, a_lane_off, consts, tid, lane, c,
                )
                if (s_idx & Int32(steps_per_split - 1)) == Int32(steps_per_split - 1) or s_idx == Int32(n_steps - 1):
                    grand_a0 = add_rn_f32(grand_a0, split_a0)
                    grand_a1 = add_rn_f32(grand_a1, split_a1)
                    grand_a2 = add_rn_f32(grand_a2, split_a2)
                    grand_a3 = add_rn_f32(grand_a3, split_a3)
                    split_a0 = Float32(0.0)
                    split_a1 = Float32(0.0)
                    split_a2 = Float32(0.0)
                    split_a3 = Float32(0.0)
                    if cutlass.const_expr(npw == 2):
                        grand_b0 = add_rn_f32(grand_b0, split_b0)
                        grand_b1 = add_rn_f32(grand_b1, split_b1)
                        grand_b2 = add_rn_f32(grand_b2, split_b2)
                        grand_b3 = add_rn_f32(grand_b3, split_b3)
                        split_b0 = Float32(0.0)
                        split_b1 = Float32(0.0)
                        split_b2 = Float32(0.0)
                        split_b3 = Float32(0.0)
                if cutlass.const_expr(eff_stages not in (2, 4)):
                    cur_stage = cutlass.select_(cur_stage + Int32(1) < Int32(eff_stages), cur_stage + Int32(1), Int32(0))
                    next_stage = cutlass.select_(next_stage + Int32(1) < Int32(eff_stages), next_stage + Int32(1), Int32(0))

        # Epilogue
        v0 = ld_shared_i32(smem_base + Int32(32) + (c * Int32(2)) * Int32(4))
        v1 = ld_shared_i32(smem_base + Int32(32) + (c * Int32(2) + Int32(1)) * Int32(4))
        if cutlass.const_expr(npw == 2):
            sa0, sb0, sa1, sb1 = ld_shared_v4_u32(smem_base + Int32(128) + (warp * Int32(8) + g) * Int32(16))
            fa_ua, fb_ua = u32_as_f32(sa0), u32_as_f32(sb0)
            fa_ub, fb_ub = u32_as_f32(sa1), u32_as_f32(sb1)
            if v0 != Int32(0):
                r0 = ld_shared_i32(smem_base + (c * Int32(2)) * Int32(4))
                o0 = out_base + (Int64(r0) * Int64(cols) + Int64(out_col)) * Int64(2)
                st_global_u32(o0, pack_f32x2_to_f16x2(_mul_rn_f32(grand_a0, fa_ua), _mul_rn_f32(grand_a2, fb_ua)))
                st_global_u32(
                    o0 + Int64(32),
                    pack_f32x2_to_f16x2(_mul_rn_f32(grand_b0, fa_ub), _mul_rn_f32(grand_b2, fb_ub)),
                )
            if v1 != Int32(0):
                r1 = ld_shared_i32(smem_base + (c * Int32(2) + Int32(1)) * Int32(4))
                o1 = out_base + (Int64(r1) * Int64(cols) + Int64(out_col)) * Int64(2)
                st_global_u32(o1, pack_f32x2_to_f16x2(_mul_rn_f32(grand_a1, fa_ua), _mul_rn_f32(grand_a3, fb_ua)))
                st_global_u32(
                    o1 + Int64(32),
                    pack_f32x2_to_f16x2(_mul_rn_f32(grand_b1, fa_ub), _mul_rn_f32(grand_b3, fb_ub)),
                )
        else:
            fa_u = _mul_rn_f32(fa, unit)
            fb_u = _mul_rn_f32(fb, unit)
            if v0 != Int32(0):
                r0 = ld_shared_i32(smem_base + (c * Int32(2)) * Int32(4))
                st_global_u32(
                    out_base + (Int64(r0) * Int64(cols) + Int64(out_col)) * Int64(2),
                    pack_f32x2_to_f16x2(_mul_rn_f32(grand_a0, fa_u), _mul_rn_f32(grand_a2, fb_u)),
                )
            if v1 != Int32(0):
                r1 = ld_shared_i32(smem_base + (c * Int32(2) + Int32(1)) * Int32(4))
                st_global_u32(
                    out_base + (Int64(r1) * Int64(cols) + Int64(out_col)) * Int64(2),
                    pack_f32x2_to_f16x2(_mul_rn_f32(grand_a1, fa_u), _mul_rn_f32(grand_a3, fb_u)),
                )

    @cute.kernel
    def gemm_coop_kernel(
        self,
        is_fc1: cutlass.Constexpr,
        a_q: cute.Tensor,
        a_scale: cute.Tensor,
        t0_w: cute.Tensor,
        t0_g: cute.Tensor,
        t1_w: cute.Tensor,
        t1_g: cute.Tensor,
        out: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        t0_bound0: Int32,
        t1_bound0: Int32,
        t0_bound1: Int32,
        t1_bound1: Int32,
        active_m: Int32,
        nt: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Cooperative contiguous-N serial-K GEMM (grid ``(groups [x2 if gated FC1], live blocks)``)."""
        cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        _, nkb, _, n16_proj, _ = self._gemm_geom(is_fc1)
        tid = Int32(cute.arch.thread_idx()[0])
        gx = Int32(cute.arch.block_idx()[0])
        rb = Int32(cute.arch.block_idx()[1])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        max_tw = max(self.tile_words)
        smem_bytes = max(
            a8r_coop_smem_layout(nt, self.tile_words[0], nkb, sm121=self.sm121, max_tile_words=max_tw)[4],
            a8r_coop_smem_layout(nt, self.tile_words[1], nkb, sm121=self.sm121, max_tile_words=max_tw)[4],
        )
        smem = _smem_allocator()
        storage = smem.allocate(self._smem_storage(smem_bytes // 4))
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())

        groups = n16_proj // nt
        proj = Int32(0)
        group = gx
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.is_gated):
                if gx >= Int32(groups):
                    proj = Int32(1)
                    group = gx - Int32(groups)
        descriptor_row = (
            (proj if cutlass.const_expr(self.is_gated) else Int32(1))
            if cutlass.const_expr(is_fc1)
            else Int32(2)
        )
        actual_blocks = _ld_dep_i32(get_ptr_as_int64(packed_route_count, Int64(0))) >> Int32(3)
        if rb < actual_blocks:
            total_experts = tier0_num_experts + tier1_num_experts
            blk_exp_base = get_ptr_as_int64(block_expert_ids, Int64(0))
            combined = _ld_dep_i32(blk_exp_base + Int64(rb) * Int64(4))
            if combined >= Int32(0) and combined < total_experts:
                d = descriptor_map[Int64(descriptor_row) * Int64(total_experts) + Int64(combined)].to(Int32)
                if d >= Int32(0):
                    tier = d >> Int32(self.descriptor_bits)
                    local = d & Int32((1 << self.descriptor_bits) - 1)
                    t0_lim = t0_bound0
                    t1_lim = t1_bound0
                    if cutlass.const_expr(is_fc1):
                        if cutlass.const_expr(self.is_gated):
                            if proj != Int32(0):
                                t0_lim = t0_bound1
                                t1_lim = t1_bound1
                        else:
                            t0_lim = t0_bound1
                            t1_lim = t1_bound1
                    is_t0 = tier == Int32(0) and local < t0_lim
                    is_t1 = tier == Int32(1) and local < t1_lim
                    if is_t0 or is_t1:
                        live_routes = eff_m * Int32(self.top_k)
                        # Warp 0 resolves block routes, pads invalid rows with the block's first valid route.
                        if warp == Int32(0):
                            r_lane = live_routes
                            if lane < Int32(8):
                                r_lane = _ld_dep_i32(
                                    get_ptr_as_int64(packed_route_indices, Int64(rb * Int32(8) + lane))
                                )
                            is_v = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                            has_any = cute.arch.warp_redux_sync(is_v, "add")
                            first = cutlass.select_(is_v != Int32(0), lane, Int32(31))
                            for si in cutlass.range_constexpr(3):
                                other = cute.arch.shuffle_sync_bfly(first, offset=1 << si)
                                first = cutlass.select_(other < first, other, first)
                            first_route = cute.arch.shuffle_sync(r_lane, first)
                            safe_route = cutlass.select_(is_v != Int32(0), r_lane, first_route)
                            if lane < Int32(8):
                                st_shared_i32(smem_base + lane * Int32(4), safe_route)
                                st_shared_i32(smem_base + Int32(32) + lane * Int32(4), is_v)
                            if lane == Int32(0):
                                st_shared_i32(smem_base + Int32(64), has_any)
                        cute.arch.sync_threads()

                        if ld_shared_i32(smem_base + Int32(64)) != Int32(0):
                            a_route = Int32(0)
                            a_valid = Int32(0)
                            sc_route = Int32(0)
                            sc_valid = Int32(0)
                            has_k256 = any(
                                a8r_coop_config(nt, w, nkb, sm121=self.sm121, max_tile_words=max_tw)[2] == 2
                                for w in self.tile_words
                            )
                            if cutlass.const_expr(has_k256):
                                a_r = (tid >> Int32(3)) & Int32(7)
                                a_route = ld_shared_i32(smem_base + a_r * Int32(4))
                                a_valid = ld_shared_i32(smem_base + Int32(32) + a_r * Int32(4))
                                if tid < Int32(16):
                                    sc_r = tid & Int32(7)
                                    sc_route = ld_shared_i32(smem_base + sc_r * Int32(4))
                                    sc_valid = ld_shared_i32(smem_base + Int32(32) + sc_r * Int32(4))
                            else:
                                if tid < Int32(64):
                                    a_r = tid >> Int32(3)
                                    a_route = ld_shared_i32(smem_base + a_r * Int32(4))
                                    a_valid = ld_shared_i32(smem_base + Int32(32) + a_r * Int32(4))
                                if tid < Int32(8):
                                    sc_route = ld_shared_i32(smem_base + tid * Int32(4))
                                    sc_valid = ld_shared_i32(smem_base + Int32(32) + tid * Int32(4))

                            use_evict_first = Int32(1)
                            if rb + Int32(1) < actual_blocks:
                                if _ld_dep_i32(blk_exp_base + Int64(rb + Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            if rb > Int32(0):
                                if _ld_dep_i32(blk_exp_base + Int64(rb - Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            b_l2_policy = cutlass.select_(
                                use_evict_first != Int32(0),
                                create_l2_evict_first_policy(),
                                _create_l2_normal_policy(),
                            )

                            a_base = get_ptr_as_int64(a_q, Int64(0))
                            s_base = get_ptr_as_int64(a_scale, Int64(0))
                            if cutlass.const_expr(is_fc1):
                                if cutlass.const_expr(self.is_gated):
                                    a_base = a_base + Int64(self.layout["aq_gate"])
                                    s_base = s_base + Int64(self.layout["asc_gate"])
                                    if proj != Int32(0):
                                        a_base = a_base + Int64(self.layout["aq_up"] - self.layout["aq_gate"])
                                        s_base = s_base + Int64(self.layout["asc_up"] - self.layout["asc_gate"])
                                else:
                                    a_base = a_base + Int64(self.layout["aq_up"])
                                    s_base = s_base + Int64(self.layout["asc_up"])
                            else:
                                a_base = a_base + Int64(self.layout["aq_act"])
                                s_base = s_base + Int64(self.layout["asc_act"])
                            out_base = get_ptr_as_int64(out, Int64(0))

                            if cutlass.const_expr(self.same_tier_code):
                                w_base = get_ptr_as_int64(t0_w, Int64(0))
                                g_base = get_ptr_as_int64(t0_g, Int64(0))
                                gate_cnt = t0_bound0
                                if not is_t0:
                                    w_base = get_ptr_as_int64(t1_w, Int64(0))
                                    g_base = get_ptr_as_int64(t1_g, Int64(0))
                                    gate_cnt = t1_bound0
                                self._coop_tier_tile(
                                    0, is_fc1, nt, smem_base, w_base, g_base, a_base, s_base, out_base,
                                    proj, local, gate_cnt, group, a_route, a_valid, sc_route, sc_valid,
                                    b_l2_policy, tid, warp, lane,
                                )
                            else:
                                if is_t0:
                                    self._coop_tier_tile(
                                        0, is_fc1, nt, smem_base, get_ptr_as_int64(t0_w, Int64(0)),
                                        get_ptr_as_int64(t0_g, Int64(0)), a_base, s_base, out_base,
                                        proj, local, t0_bound0, group, a_route, a_valid, sc_route, sc_valid,
                                        b_l2_policy, tid, warp, lane,
                                    )
                                else:
                                    self._coop_tier_tile(
                                        1, is_fc1, nt, smem_base, get_ptr_as_int64(t1_w, Int64(0)),
                                        get_ptr_as_int64(t1_g, Int64(0)), a_base, s_base, out_base,
                                        proj, local, t1_bound0, group, a_route, a_valid, sc_route, sc_valid,
                                        b_l2_policy, tid, warp, lane,
                                    )

    # ------------------------------------------------------------------ Mode B: Split-K GEMM (low-row latency, #1054 R1)
    @cute.jit
    def _stage_block_split_r1(
        self,
        slot: Int32,
        w_base: Int64,
        is_fc1: cutlass.Constexpr,
        proj: Int32,
        local: Int32,
        gate_cnt: Int32,
        kb: Int32,
        n16: Int32,
        lane: Int32,
        nkb: cutlass.Constexpr,
        tile_words: cutlass.Constexpr,
        b_l2_policy: Uint64,
    ):
        """Stage one warp's 8 K16 tiles of block ``kb`` into ``slot`` (16B ``cp.async.cg`` + L2 policy when ``W % 4 == 0``)."""
        if kb < Int32(nkb):
            if cutlass.const_expr(tile_words % 4 == 0):
                q = tile_words // 4
                n_ch = 8 * q
                for it in cutlass.range_constexpr((n_ch + 31) // 32):
                    ch = lane + Int32(32 * it)
                    if cutlass.const_expr((it + 1) * 32 <= n_ch):
                        t = ch // Int32(q)
                        w = ch - t * Int32(q)
                        dst = slot + t * Int32(4 * tile_words) + w * Int32(16)
                        src = self._tile_addr(
                            w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16, tile_words
                        ) + Int64(w) * Int64(16)
                        _cp_async4_l2hint(dst, src, b_l2_policy)
                    else:
                        if ch < Int32(n_ch):
                            t = ch // Int32(q)
                            w = ch - t * Int32(q)
                            dst = slot + t * Int32(4 * tile_words) + w * Int32(16)
                            src = self._tile_addr(
                                w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16, tile_words
                            ) + Int64(w) * Int64(16)
                            _cp_async4_l2hint(dst, src, b_l2_policy)
            else:
                half = tile_words // 2
                n_ch = 8 * half
                for it in cutlass.range_constexpr((n_ch + 31) // 32):
                    ch = lane + Int32(32 * it)
                    if cutlass.const_expr((it + 1) * 32 <= n_ch):
                        t = ch // Int32(half)
                        w = ch - t * Int32(half)
                        src = self._tile_addr(
                            w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16, tile_words
                        )
                        cp_async_u64_shared_global(
                            slot + t * Int32(4 * tile_words) + w * Int32(8), src + Int64(w) * Int64(8)
                        )
                    else:
                        if ch < Int32(n_ch):
                            t = ch // Int32(half)
                            w = ch - t * Int32(half)
                            src = self._tile_addr(
                                w_base, is_fc1, proj, local, gate_cnt, kb * Int32(8) + t, n16, tile_words
                            )
                            cp_async_u64_shared_global(
                                slot + t * Int32(4 * tile_words) + w * Int32(8), src + Int64(w) * Int64(8)
                            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _stage_block_split_n64_r1(
        self,
        slot: Int32,
        n16_base: Int64,
        kb: Int32,
        lane: Int32,
        nkb: cutlass.Constexpr,
        tile_words: cutlass.Constexpr,
        b_l2_policy: Uint64,
    ):
        """N64-major split-K staging using hoisted ``n16_base`` and ``4 * tile_bytes`` K16 stride."""
        if kb < Int32(nkb):
            tile_bytes = 4 * tile_words
            k16_stride_bytes = 4 * tile_bytes
            blk_base = n16_base + Int64(kb) * Int64(8 * k16_stride_bytes)
            if cutlass.const_expr(tile_words % 4 == 0):
                q = tile_words // 4
                n_ch = 8 * q
                for it in cutlass.range_constexpr((n_ch + 31) // 32):
                    ch = lane + Int32(32 * it)
                    if cutlass.const_expr((it + 1) * 32 <= n_ch):
                        t = ch // Int32(q)
                        w = ch - t * Int32(q)
                        dst = slot + t * Int32(tile_bytes) + w * Int32(16)
                        src = blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(16))
                        _cp_async4_l2hint(dst, src, b_l2_policy)
                    else:
                        if ch < Int32(n_ch):
                            t = ch // Int32(q)
                            w = ch - t * Int32(q)
                            dst = slot + t * Int32(tile_bytes) + w * Int32(16)
                            src = blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(16))
                            _cp_async4_l2hint(dst, src, b_l2_policy)
            else:
                half = tile_words // 2
                n_ch = 8 * half
                for it in cutlass.range_constexpr((n_ch + 31) // 32):
                    ch = lane + Int32(32 * it)
                    if cutlass.const_expr((it + 1) * 32 <= n_ch):
                        t = ch // Int32(half)
                        w = ch - t * Int32(half)
                        cp_async_u64_shared_global(
                            slot + t * Int32(tile_bytes) + w * Int32(8),
                            blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(8)),
                        )
                    else:
                        if ch < Int32(n_ch):
                            t = ch // Int32(half)
                            w = ch - t * Int32(half)
                            cp_async_u64_shared_global(
                                slot + t * Int32(tile_bytes) + w * Int32(8),
                                blk_base + Int64(t * Int32(k16_stride_bytes) + w * Int32(8)),
                            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _rescale_loaded(
        self,
        total: cute.Tensor,
        acc0: Uint32,
        acc1: Uint32,
        acc2: Uint32,
        acc3: Uint32,
        s0_bits: Uint32,
        sum_a0: Uint32,
        s1_bits: Uint32,
        sum_a1: Uint32,
        factored_q: cutlass.Constexpr[bool],
        centre2: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(factored_q):
            t0, t1, t2, t3 = _a8r_rescale_factored(
                total[0], total[1], total[2], total[3], acc0, acc1, acc2, acc3,
                s0_bits, sum_a0, s1_bits, sum_a1, centre2,
            )
            total[0], total[1], total[2], total[3] = t0, t1, t2, t3
        else:
            s0, s1 = u32_as_f32(s0_bits), u32_as_f32(s1_bits)
            total[0] = a8_rescale(total[0], acc0, s0)
            total[1] = a8_rescale(total[1], acc1, s1)
            total[2] = a8_rescale(total[2], acc2, s0)
            total[3] = a8_rescale(total[3], acc3, s1)

    @cute.jit
    def _split_k128_compute(
        self,
        slot: Int32,
        kb: Int32,
        b_idx: Int32,
        a_row: Int64,
        s_row0: Int64,
        s_row1: Int64,
        total: cute.Tensor,
        smem_lane: Int32,
        j: Int32,
        split: Int32,
        sub: Int32,
        splits: cutlass.Constexpr[int],
        b_sub: cutlass.Constexpr[int],
        bps: cutlass.Constexpr[int],
        rem: cutlass.Constexpr[int],
        nkb: cutlass.Constexpr[int],
        kind: cutlass.Constexpr[str],
        tile_words: cutlass.Constexpr[int],
        factored_q: cutlass.Constexpr[bool],
        centre2: cutlass.Constexpr[int],
        consts,
        lane: Int32,
    ):
        if kb < Int32(nkb):
            a_blk = a_row + Int64(kb) * Int64(128)
            init_acc = Uint32(0) if cutlass.const_expr(factored_q) else Uint32(A8_MAGIC_BITS)
            t_stride = 4 * tile_words
            x0, x1, x2, x3 = _ld_dep_v4(a_blk)
            x4, x5, x6, x7 = _ld_dep_v4(a_blk + Int64(16))
            s0_bits = Uint32(0)
            sum_a0 = Uint32(0)
            s1_bits = Uint32(0)
            sum_a1 = Uint32(0)
            if cutlass.const_expr(b_sub == 1):
                s0_bits, sum_a0 = _ld_dep_v2_u32(s_row0 + Int64(kb) * Int64(8))
                s1_bits, sum_a1 = _ld_dep_v2_u32(s_row1 + Int64(kb) * Int64(8))
            else:
                if sub == Int32(0):
                    s0_bits, sum_a0 = _ld_dep_v2_u32(s_row0 + Int64(kb) * Int64(8))
                    s1_bits, sum_a1 = _ld_dep_v2_u32(s_row1 + Int64(kb) * Int64(8))
            w0_0, w0_1 = _decode_weights(slot, lane, consts, kind)
            w1_0, w1_1 = _decode_weights(slot + Int32(t_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(
                init_acc, init_acc, init_acc, init_acc, w0_0, w0_1, w1_0, w1_1, x0, x1
            )
            w0_0, w0_1 = _decode_weights(slot + Int32(2 * t_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(slot + Int32(3 * t_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(
                acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x2, x3
            )
            w0_0, w0_1 = _decode_weights(slot + Int32(4 * t_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(slot + Int32(5 * t_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(
                acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x4, x5
            )
            w0_0, w0_1 = _decode_weights(slot + Int32(6 * t_stride), lane, consts, kind)
            w1_0, w1_1 = _decode_weights(slot + Int32(7 * t_stride), lane, consts, kind)
            acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(
                acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, x6, x7
            )
            if cutlass.const_expr(b_sub == 1):
                self._rescale_loaded(
                    total, acc0, acc1, acc2, acc3, s0_bits, sum_a0, s1_bits, sum_a1, factored_q, centre2
                )
            else:
                if sub == Int32(0):
                    self._rescale_loaded(
                        total, acc0, acc1, acc2, acc3, s0_bits, sum_a0, s1_bits, sum_a1, factored_q, centre2
                    )
                else:
                    slot_idx = (j * Int32(splits) + split) * Int32(rem) + (sub - Int32(1)) * Int32(bps) + b_idx
                    st_shared_v4_u32(smem_lane + slot_idx * Int32(512), acc0, acc1, acc2, acc3)

    @cute.jit
    def _split_tier_tile(
        self,
        tier: cutlass.Constexpr,
        is_fc1: cutlass.Constexpr,
        nt: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        smem_base: Int32,
        w_base: Int64,
        g_base: Int64,
        a_base: Int64,
        s_base: Int64,
        out_base: Int64,
        proj: Int32,
        local: Int32,
        gate_cnt: Int32,
        group: Int32,
        route_lane: Int32,
        is_valid: Int32,
        b_l2_policy: Uint64,
        lane: Int32,
        warp: Int32,
    ):
        """Split-K GEMM tile with non-unrolled ring pipeline and factored centre."""
        kind = self.kinds[tier]
        tile_words = self.tile_words[tier]
        factored_q = _use_factored_q(kind)
        _, centre2 = a8r_fragment(kind)
        k, nkb, splits, _, cols = self._gemm_geom(is_fc1)
        bps = 8 // b_sub
        stages = min(A8R_STAGES, bps)
        rem = 8 - bps
        blk_bytes = 32 * max(self.tile_words)
        raw_bytes = nt * splits * rem * 512 if b_sub > 1 else 0
        tot_off = raw_bytes
        ring_off = tot_off + nt * (splits - 1) * 512
        g = lane >> Int32(2)
        c = lane & Int32(3)
        j = warp // Int32(splits * b_sub)
        wr = warp - j * Int32(splits * b_sub)
        split = wr // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else wr
        sub = wr - split * Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        n16 = group * Int32(nt) + j
        smem_lane = smem_base + lane * Int32(16)
        ring = smem_base + Int32(ring_off) + warp * Int32(stages * blk_bytes)
        consts = _lane_consts_a8r(lane, kind)

        kb0 = split * Int32(8) + sub * Int32(bps)
        if cutlass.const_expr(self.fitq_n64_major):
            n16_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), n16, tile_words
            )
            for b in cutlass.range_constexpr(stages):
                self._stage_block_split_n64_r1(
                    ring + Int32(b * blk_bytes), n16_base, kb0 + Int32(b), lane, nkb,
                    tile_words, b_l2_policy,
                )
        else:
            for b in cutlass.range_constexpr(stages):
                self._stage_block_split_r1(
                    ring + Int32(b * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                    kb0 + Int32(b), n16, lane, nkb, tile_words, b_l2_policy,
                )
        col = n16 * Int32(16) + g * Int32(2)
        fa = Float32(0.0)
        fb = Float32(0.0)
        unit = Float32(0.0) if cutlass.const_expr(self.static_units[tier] is None) else Float32(self.static_units[tier])
        if split == Int32(0) and sub == Int32(0):
            if cutlass.const_expr(is_fc1):
                rs_idx = (
                    (proj * gate_cnt + local) * Int32(self.intermediate_size) + col
                    if cutlass.const_expr(self.is_gated)
                    else local * Int32(self.intermediate_size) + col
                )
            else:
                rs_idx = local * Int32(self.hidden_size) + col
            fa, fb = load_srow_pair(g_base, rs_idx)
            if cutlass.const_expr(self.static_units[tier] is None):
                unit = ld_global_nc_f32(g_base - Int64(4))
        cute.arch.griddepcontrol_wait()
        row_b = cute.arch.shuffle_sync(route_lane, g)
        row_0 = cute.arch.shuffle_sync(route_lane, c * Int32(2))
        row_1 = cute.arch.shuffle_sync(route_lane, c * Int32(2) + Int32(1))
        a_row = a_base + Int64(row_b) * Int64(k) + Int64(c * Int32(32))
        s_row0 = s_base + Int64(row_0) * Int64(8 * nkb)
        s_row1 = s_base + Int64(row_1) * Int64(8 * nkb)
        total = cute.make_rmem_tensor((4,), Float32)
        total.fill(Float32(0.0))

        if cutlass.const_expr(bps <= A8R_STAGES):
            for b in cutlass.range_constexpr(bps):
                cute.arch.cp_async_wait_group(bps - 1 - b)
                cute.arch.sync_warp()
                self._split_k128_compute(
                    ring + Int32(b * blk_bytes), kb0 + Int32(b), Int32(b),
                    a_row, s_row0, s_row1, total, smem_lane, j, split, sub,
                    splits, b_sub, bps, rem, nkb, kind, tile_words, factored_q, centre2, consts, lane,
                )
        elif cutlass.const_expr(bps <= 4):
            # Unrolled 4-step pipeline (qwen r=1): all 3 initial blocks overlap PDL wait, 1 tail stage at b=0.
            for b in cutlass.range_constexpr(bps):
                cute.arch.cp_async_wait_group(min(b + stages, bps) - b - 1)
                cute.arch.sync_warp()
                self._split_k128_compute(
                    ring + Int32((b % stages) * blk_bytes), kb0 + Int32(b), Int32(b),
                    a_row, s_row0, s_row1, total, smem_lane, j, split, sub,
                    splits, b_sub, bps, rem, nkb, kind, tile_words, factored_q, centre2, consts, lane,
                )
                if cutlass.const_expr(b + stages < bps):
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.fitq_n64_major):
                        self._stage_block_split_n64_r1(
                            ring + Int32((b % stages) * blk_bytes), n16_base, kb0 + Int32(b + stages),
                            lane, nkb, tile_words, b_l2_policy,
                        )
                    else:
                        self._stage_block_split_r1(
                            ring + Int32((b % stages) * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                            kb0 + Int32(b + stages), n16, lane, nkb, tile_words, b_l2_policy,
                        )
        else:
            cur_s = Int32(0)
            for b in cutlass.range(bps, unroll=1):
                cute.arch.cp_async_wait_group(stages - 1)
                cute.arch.sync_warp()
                self._split_k128_compute(
                    ring + cur_s * Int32(blk_bytes), kb0 + b, b,
                    a_row, s_row0, s_row1, total, smem_lane, j, split, sub,
                    splits, b_sub, bps, rem, nkb, kind, tile_words, factored_q, centre2, consts, lane,
                )
                cute.arch.sync_warp()
                next_b = b + Int32(stages)
                if next_b < Int32(bps):
                    if cutlass.const_expr(self.fitq_n64_major):
                        self._stage_block_split_n64_r1(
                            ring + cur_s * Int32(blk_bytes), n16_base, kb0 + next_b,
                            lane, nkb, tile_words, b_l2_policy,
                        )
                    else:
                        self._stage_block_split_r1(
                            ring + cur_s * Int32(blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                            kb0 + next_b, n16, lane, nkb, tile_words, b_l2_policy,
                        )
                else:
                    cute.arch.cp_async_commit_group()
                cur_s = cutlass.select_(cur_s + Int32(1) < Int32(stages), cur_s + Int32(1), Int32(0))

        if cutlass.const_expr(b_sub > 1):
            sc_s0 = cute.make_rmem_tensor((rem,), Uint32)
            sc_a0 = cute.make_rmem_tensor((rem,), Uint32)
            sc_s1 = cute.make_rmem_tensor((rem,), Uint32)
            sc_a1 = cute.make_rmem_tensor((rem,), Uint32)
            if sub == Int32(0):
                for b_rem in cutlass.range_constexpr(rem):
                    kb_rem = split * Int32(8) + Int32(bps + b_rem)
                    if kb_rem < Int32(nkb):
                        s0_b, sa0 = _ld_dep_v2_u32(s_row0 + Int64(kb_rem) * Int64(8))
                        s1_b, sa1 = _ld_dep_v2_u32(s_row1 + Int64(kb_rem) * Int64(8))
                        sc_s0[b_rem] = s0_b
                        sc_a0[b_rem] = sa0
                        sc_s1[b_rem] = s1_b
                        sc_a1[b_rem] = sa1
            cute.arch.sync_threads()
            if sub == Int32(0):
                for b_rem in cutlass.range_constexpr(rem):
                    kb_rem = split * Int32(8) + Int32(bps + b_rem)
                    if kb_rem < Int32(nkb):
                        slot_idx = (j * Int32(splits) + split) * Int32(rem) + Int32(b_rem)
                        r0, r1, r2, r3 = ld_shared_v4_u32(smem_lane + slot_idx * Int32(512))
                        self._rescale_loaded(
                            total, r0, r1, r2, r3,
                            sc_s0[b_rem], sc_a0[b_rem], sc_s1[b_rem], sc_a1[b_rem],
                            factored_q, centre2,
                        )
        if cutlass.const_expr(splits > 1):
            if sub == Int32(0) and split > Int32(0):
                t_idx = j * Int32(splits - 1) + split - Int32(1)
                st_shared_v4_u32(
                    smem_lane + Int32(tot_off) + t_idx * Int32(512),
                    _f32_bits(total[0]), _f32_bits(total[1]), _f32_bits(total[2]), _f32_bits(total[3]),
                )
            cute.arch.sync_threads()
        if split == Int32(0) and sub == Int32(0):
            s0 = add_rn_f32(Float32(0.0), total[0])
            s1 = add_rn_f32(Float32(0.0), total[1])
            s2 = add_rn_f32(Float32(0.0), total[2])
            s3 = add_rn_f32(Float32(0.0), total[3])
            for sp in cutlass.range_constexpr(splits - 1):
                t_idx = j * Int32(splits - 1) + Int32(sp)
                p0, p1, p2, p3 = ld_shared_v4_u32(smem_lane + Int32(tot_off) + t_idx * Int32(512))
                s0 = add_rn_f32(s0, u32_as_f32(p0))
                s1 = add_rn_f32(s1, u32_as_f32(p1))
                s2 = add_rn_f32(s2, u32_as_f32(p2))
                s3 = add_rn_f32(s3, u32_as_f32(p3))
            fa_u = _mul_rn_f32(fa, unit)
            fb_u = _mul_rn_f32(fb, unit)
            out_col = col
            if cutlass.const_expr(is_fc1 and self.is_gated):
                out_col = proj * Int32(self.intermediate_size) + col
            v0 = cute.arch.shuffle_sync(is_valid, c * Int32(2))
            v1 = cute.arch.shuffle_sync(is_valid, c * Int32(2) + Int32(1))
            if v0 != Int32(0):
                st_global_u32(
                    out_base + (Int64(row_0) * Int64(cols) + Int64(out_col)) * Int64(2),
                    pack_f32x2_to_f16x2(_mul_rn_f32(s0, fa_u), _mul_rn_f32(s2, fb_u)),
                )
            if v1 != Int32(0):
                st_global_u32(
                    out_base + (Int64(row_1) * Int64(cols) + Int64(out_col)) * Int64(2),
                    pack_f32x2_to_f16x2(_mul_rn_f32(s1, fa_u), _mul_rn_f32(s3, fb_u)),
                )

    @cute.kernel
    def gemm_split_kernel(
        self,
        is_fc1: cutlass.Constexpr,
        a_q: cute.Tensor,
        a_scale: cute.Tensor,
        t0_w: cute.Tensor,
        t0_g: cute.Tensor,
        t1_w: cute.Tensor,
        t1_g: cute.Tensor,
        out: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        t0_bound0: Int32,
        t1_bound0: Int32,
        t0_bound1: Int32,
        t1_bound1: Int32,
        active_m: Int32,
        nt: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Split-K GEMM (grid ``(N16 groups [x2 if gated FC1], live blocks)``, ``nt * splits * b_sub`` warps)."""
        cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        k, _, _, n16_proj, _ = self._gemm_geom(is_fc1)
        tid = Int32(cute.arch.thread_idx()[0])
        gx = Int32(cute.arch.block_idx()[0])
        rb = Int32(cute.arch.block_idx()[1])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        smem = _smem_allocator()
        storage = smem.allocate(
            self._smem_storage(a8r_gemm_smem_bytes(k, nt, b_sub, max(self.tile_words)) // 4)
        )
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())
        groups = n16_proj // nt
        proj = Int32(0)
        group = gx
        if cutlass.const_expr(is_fc1 and self.is_gated):
            if gx >= Int32(groups):
                proj = Int32(1)
                group = gx - Int32(groups)
        descriptor_row = (
            (proj if cutlass.const_expr(self.is_gated) else Int32(1))
            if cutlass.const_expr(is_fc1)
            else Int32(2)
        )
        actual_blocks = _ld_dep_i32(get_ptr_as_int64(packed_route_count, Int64(0))) >> Int32(3)
        if rb < actual_blocks:
            total_experts = tier0_num_experts + tier1_num_experts
            blk_exp_base = get_ptr_as_int64(block_expert_ids, Int64(0))
            combined = _ld_dep_i32(blk_exp_base + Int64(rb) * Int64(4))
            if combined >= Int32(0) and combined < total_experts:
                live_routes = eff_m * Int32(self.top_k)
                r_lane = live_routes
                if lane < Int32(8):
                    r_lane = _ld_dep_i32(get_ptr_as_int64(packed_route_indices, Int64(rb * Int32(8) + lane)))
                is_valid = (lane < Int32(8) and r_lane >= Int32(0) and r_lane < live_routes).to(Int32)
                valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                first = cutlass.select_(is_valid != Int32(0), lane, Int32(31))
                for si in cutlass.range_constexpr(3):
                    other = cute.arch.shuffle_sync_bfly(first, offset=1 << si)
                    first = cutlass.select_(other < first, other, first)
                first_route = cute.arch.shuffle_sync(r_lane, first)
                route_lane = cutlass.select_(is_valid != Int32(0), r_lane, first_route)
                if valid_rows > Int32(0):
                    d = descriptor_map[Int64(descriptor_row) * Int64(total_experts) + Int64(combined)].to(Int32)
                    if d >= Int32(0):
                        tier = d >> Int32(self.descriptor_bits)
                        local = d & Int32((1 << self.descriptor_bits) - 1)
                        t0_lim = t0_bound0
                        t1_lim = t1_bound0
                        if cutlass.const_expr(is_fc1):
                            if cutlass.const_expr(self.is_gated):
                                if proj != Int32(0):
                                    t0_lim = t0_bound1
                                    t1_lim = t1_bound1
                            else:
                                t0_lim = t0_bound1
                                t1_lim = t1_bound1
                        is_t0 = tier == Int32(0) and local < t0_lim
                        is_t1 = tier == Int32(1) and local < t1_lim
                        if is_t0 or is_t1:
                            use_evict_first = Int32(1)
                            if rb + Int32(1) < actual_blocks:
                                if _ld_dep_i32(blk_exp_base + Int64(rb + Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            if rb > Int32(0):
                                if _ld_dep_i32(blk_exp_base + Int64(rb - Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            b_l2_policy = cutlass.select_(
                                use_evict_first != Int32(0),
                                create_l2_evict_first_policy(),
                                _create_l2_normal_policy(),
                            )

                            a_base = get_ptr_as_int64(a_q, Int64(0))
                            s_base = get_ptr_as_int64(a_scale, Int64(0))
                            if cutlass.const_expr(is_fc1):
                                if cutlass.const_expr(self.is_gated):
                                    a_base = a_base + Int64(self.layout["aq_gate"])
                                    s_base = s_base + Int64(self.layout["asc_gate"])
                                    if proj != Int32(0):
                                        a_base = a_base + Int64(self.layout["aq_up"] - self.layout["aq_gate"])
                                        s_base = s_base + Int64(self.layout["asc_up"] - self.layout["asc_gate"])
                                else:
                                    a_base = a_base + Int64(self.layout["aq_up"])
                                    s_base = s_base + Int64(self.layout["asc_up"])
                            else:
                                a_base = a_base + Int64(self.layout["aq_act"])
                                s_base = s_base + Int64(self.layout["asc_act"])
                            out_base = get_ptr_as_int64(out, Int64(0))

                            if cutlass.const_expr(self.same_tier_code):
                                w_base = get_ptr_as_int64(t0_w, Int64(0))
                                g_base = get_ptr_as_int64(t0_g, Int64(0))
                                gate_cnt = t0_bound0
                                if not is_t0:
                                    w_base = get_ptr_as_int64(t1_w, Int64(0))
                                    g_base = get_ptr_as_int64(t1_g, Int64(0))
                                    gate_cnt = t1_bound0
                                self._split_tier_tile(
                                    0, is_fc1, nt, b_sub, smem_base, w_base, g_base, a_base, s_base, out_base,
                                    proj, local, gate_cnt, group, route_lane, is_valid,
                                    b_l2_policy, lane, warp,
                                )
                            else:
                                if is_t0:
                                    self._split_tier_tile(
                                        0, is_fc1, nt, b_sub, smem_base, get_ptr_as_int64(t0_w, Int64(0)),
                                        get_ptr_as_int64(t0_g, Int64(0)), a_base, s_base, out_base,
                                        proj, local, t0_bound0, group, route_lane, is_valid,
                                        b_l2_policy, lane, warp,
                                    )
                                else:
                                    self._split_tier_tile(
                                        1, is_fc1, nt, b_sub, smem_base, get_ptr_as_int64(t1_w, Int64(0)),
                                        get_ptr_as_int64(t1_g, Int64(0)), a_base, s_base, out_base,
                                        proj, local, t1_bound0, group, route_lane, is_valid,
                                        b_l2_policy, lane, warp,
                                    )

    # ------------------------------------------------------------------ launch
    @cute.jit
    def _launch_one_gemm(
        self,
        is_fc1: cutlass.Constexpr,
        args,
        max_live_blocks: Int32,
        active_m: Int32,
        nt: cutlass.Constexpr,
        b_sub: cutlass.Constexpr,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        k, _, _, n16_proj, _ = self._gemm_geom(is_fc1)
        proj_mult = 2 if (is_fc1 and self.is_gated) else 1
        grid_x = proj_mult * (n16_proj // nt)
        cta_threads, min_blocks, _ = a8r_paired_launch_shape(
            k, nt, b_sub, self.tile_words, sm121=self.sm121
        )
        if cutlass.const_expr(b_sub == A8R_COOP_BSUB):
            self.gemm_coop_kernel(is_fc1, *args, active_m, nt, live_rows_ptr).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(cta_threads, 1, 1),
                stream=stream,
                min_blocks_per_mp=min_blocks,
                use_pdl=True,
            )
        else:
            self.gemm_split_kernel(is_fc1, *args, active_m, nt, b_sub, live_rows_ptr).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(cta_threads, 1, 1),
                stream=stream,
                min_blocks_per_mp=min_blocks,
                use_pdl=True,
            )

    @cute.jit
    def _launch_gemm(
        self,
        is_fc1: cutlass.Constexpr,
        args,
        max_live_blocks: Int32,
        active_m: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        index: cutlass.Constexpr = 0,
    ):
        """Bucket of the live rows (per-GEMM deduplicated constexpr routes, runtime choice; one program)."""
        gemm_routes = self.fc1_routes if is_fc1 else self.fc2_routes
        rows_max, (nt, b_sub) = gemm_routes[index]
        if cutlass.const_expr(index == len(gemm_routes) - 1):
            self._launch_one_gemm(is_fc1, args, max_live_blocks, active_m, nt, b_sub, stream, live_rows_ptr)
        else:
            if active_m <= Int32(rows_max):
                self._launch_one_gemm(is_fc1, args, max_live_blocks, active_m, nt, b_sub, stream, live_rows_ptr)
            else:
                self._launch_gemm(is_fc1, args, max_live_blocks, active_m, stream, live_rows_ptr, index + 1)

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
        """Mixed Trellis ABI (``grid_x``, scale/LUT pointers, and split-K scratch unused)."""
        total_experts = cutlass.Int64(tier0_num_experts) + cutlass.Int64(tier1_num_experts)
        h16 = cutlass.Int64(self.hidden_size // 16)
        i16 = cutlass.Int64(self.intermediate_size // 16)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        w0 = cutlass.Int64(self.tile_words[0])
        w1 = cutlass.Int64(self.tile_words[1])
        t0_w13_planes = (
            cutlass.Int64(tier0_gate_experts) + cutlass.Int64(tier0_up_experts)
            if cutlass.const_expr(self.is_gated)
            else cutlass.Int64(tier0_up_experts)
        )
        if t0_w13_planes < cutlass.Int64(1):
            t0_w13_planes = cutlass.Int64(1)
        t1_w13_planes = (
            cutlass.Int64(tier1_gate_experts) + cutlass.Int64(tier1_up_experts)
            if cutlass.const_expr(self.is_gated)
            else cutlass.Int64(tier1_up_experts)
        )
        if t1_w13_planes < cutlass.Int64(1):
            t1_w13_planes = cutlass.Int64(1)
        t0_fc2_p = cutlass.Int64(tier0_fc2_experts)
        if t0_fc2_p < cutlass.Int64(1):
            t0_fc2_p = cutlass.Int64(1)
        t1_fc2_p = cutlass.Int64(tier1_fc2_experts)
        if t1_fc2_p < cutlass.Int64(1):
            t1_fc2_p = cutlass.Int64(1)

        t0_w13 = flat(t0_w13_ptr, t0_w13_planes * h16 * i16 * w0)
        t1_w13 = flat(t1_w13_ptr, t1_w13_planes * h16 * i16 * w1)
        t0_w2 = flat(t0_w2_ptr, t0_fc2_p * i16 * h16 * w0)
        t1_w2 = flat(t1_w2_ptr, t1_fc2_p * i16 * h16 * w1)
        t0_w13_global = flat(t0_w13_global_ptr, t0_w13_planes * cutlass.Int64(self.intermediate_size))
        t1_w13_global = flat(t1_w13_global_ptr, t1_w13_planes * cutlass.Int64(self.intermediate_size))
        t0_w2_global = flat(t0_w2_global_ptr, t0_fc2_p * cutlass.Int64(self.hidden_size))
        t1_w2_global = flat(t1_w2_global_ptr, t1_fc2_p * cutlass.Int64(self.hidden_size))
        descriptor_map = flat(descriptor_map_ptr, cutlass.Int64(3) * total_experts)
        global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(cutlass.Int64))
        inter_cols = cutlass.Int64((3 if self.is_gated else 2) * self.intermediate_size)
        intermediate_rotations = flat(intermediate_rotations_ptr, total_experts * inter_cols)
        gate_suh = flat(gate_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        rotation_input = flat(rotation_input_ptr, active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size))

        live_routes = active_m * Int32(self.top_k)
        active_experts_bound = live_routes
        if active_experts_bound > route_num_experts:
            active_experts_bound = route_num_experts
        max_live_blocks = (live_routes + Int32(7) * active_experts_bound) // Int32(8)
        if max_live_blocks > Int32(self.driver.max_m_blocks):
            max_live_blocks = Int32(self.driver.max_m_blocks)
        if max_live_blocks < Int32(1):
            max_live_blocks = Int32(1)
        combined_experts = tier0_num_experts + tier1_num_experts

        if active_m > Int32(0) and active_m <= Int32(self.size_m):
            rot_ctas = (live_routes * Int32(self.nkb_h) + Int32(3)) // Int32(4)
            self.rot_quant_kernel(
                rotation_input, gate_suh, up_suh, raw_topk_ids, global_to_combined, rotation_gate,
                rotation_up, route_num_experts, combined_experts, active_m, live_rows_ptr,
            ).launch(grid=(rot_ctas, 1, 1), block=(128, 1, 1), stream=stream)

            fc1_scale_buf = rotation_up if cutlass.const_expr(self.is_gated) else rotation_gate
            fc1_args = (
                rotation_gate, fc1_scale_buf, t0_w13, t0_w13_global, t1_w13, t1_w13_global, fc1,
                packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
                tier0_num_experts, tier1_num_experts, tier0_gate_experts, tier1_gate_experts,
                tier0_up_experts, tier1_up_experts,
            )
            self._launch_gemm(True, fc1_args, max_live_blocks, active_m, stream, live_rows_ptr)

            act_ctas = (live_routes * Int32(self.nkb_i) + Int32(1)) // Int32(2)
            self.act_quant_kernel(
                fc1, activated, rotation_up, intermediate_rotations, raw_topk_ids,
                global_to_combined, route_num_experts, combined_experts, active_m, live_rows_ptr,
            ).launch(grid=(act_ctas, 1, 1), block=(64, 1, 1), stream=stream, use_pdl=True)

            fc2_scale_buf = rotation_up if cutlass.const_expr(self.is_gated) else activated
            fc2_args = (
                activated, fc2_scale_buf, t0_w2, t0_w2_global, t1_w2, t1_w2_global, fc2,
                packed_route_indices, block_expert_ids, packed_route_count, descriptor_map,
                tier0_num_experts, tier1_num_experts, tier0_fc2_experts, tier1_fc2_experts,
                tier0_fc2_experts, tier1_fc2_experts,
            )
            self._launch_gemm(False, fc2_args, max_live_blocks, active_m, stream, live_rows_ptr)
