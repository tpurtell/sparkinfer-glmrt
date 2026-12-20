"""Opt-in routed INT8 (``s8 x s8`` IMMA) decode for FITQ 2.0 mixed-tier MoE layers (#1064 / #1057 Part B, #1052).

Code-generic: any FITQ 2.0 routed decoder that produces exact INT8 option-C registers feeds it — the low-bit codes
below 2 bits (:mod:`.fitq2_lowbit`: ``fq0p5 .. fq1p75``) and ``fq2 .. fq4p5`` / ``fq6`` (:mod:`.fitq2_routed`), one
tier per code. Selected only by ``compile_mixed_trellis(..., activations="a8", a8_decode=True)``; every default
plan keeps today's A16 kernels and cubins byte-identical. Rows ``1..64`` (``moe_block_size == 8``), SM120 and SM121
from one CuTe DSL source, supporting both gated (``silu``, ``silu_post_clamp``, ``situ``) and ungated
(``clamped_relu2``, ``relu2``) activations and dynamic ``live_rows=True`` inside CUDA graphs.

Numeric contract (FORMAT_2_DEV sections 2.2 and 4; bit-exact to ``tests/_reference/fitq2_routed_a8_decode.py``):

- Activations are the A16 decode's FP16 values: rotated inputs ``fp16(H128(fp16(x * suh)))`` and activated
  intermediate ``fp16(H128(act(H128(fc1) * sv) * sd))``, kept in natural ``k`` order. Each ``(route, K128)`` block
  is quantised in FP32 with dense part A's exact math: ``amax = max(max |x|, 1e-8)``,
  ``inv = fl(127 / amax)`` (:func:`.ws_a8.a8_inv127`, bit-exact to ``div.rn`` for all 2^31 non-negative floats),
  ``a = rne(fl(x * inv))`` stored in lane order, block factor ``s = fl(amax / 127)`` (exact FMA sequence, 0
  mismatches across all 8,388,608 FP32 mantissas and all FP16 values).
- Weights are the decoders' exact INT8 fragments ``f = mul * q - offset`` with the code's centre already removed:
  ``2q - 2*centre`` (``mul = 2``) for ``fq0p5 .. fq4p5``, ``q - 120`` for ``fq6``. Row factor is the A16 factor
  ``fl(fl(s_row) * u)`` (runtime header ``unit / 2`` for Q codes, static unit for ``fitq_t4`` / ``fitq_q4k6``).
- ``fq5`` / ``fq5p5`` hold ``q - floor(centre)`` and would need a half-unit ``-0.5 * S`` correction: refused (fail
  closed).
- FP32 order (the bitwise contract; depends only on shape ``K``, never on live rows, routes, or kernel mode): per
  output ``(route, n)`` and K1024 split ``p`` (K128 blocks ``8p .. 8p + 7``), ``T_p = fma(fl(acc_kb), s_kb, T_p)``
  ascending from 0; ``v = ((0 + T_0) + T_1) + ...``; ``y = fp16(v * fl(fl(s_row) * u))``.

GEMM execution modes (selected per ``(rows bucket, GEMM, arch)`` by :func:`a8r_routes`; bitwise identical):

- **Cooperative contiguous ``N_CTA`` serial-K** (``b_sub == 0``, ``nt in (2, 4, 8)`` -> ``N32 / N64 / N128``):
  ``nt`` warps/CTA cooperatively stage ``nt`` contiguous ``N16`` weight tiles per K16 row with hoisted zero-division
  16-byte ``cp.async.cg`` (+ ``L2::evict_first`` on single-block experts) alongside one shared 8-row A-slab
  (144 B/row, 0-way bank conflicts, hardware zero-fill for padded rows) and 8 block scales in the same ``cp.async``
  ring. Stage-0 weights prefetch before ``griddepcontrol.wait`` (PDL overlap). Interleaved K32 decode + IMMA keeps
  live weight registers to 4 words/lane (no ``dec[8, 2]`` register bloat), 1 ``sync_threads()`` per K128, zero
  split-reduction SMEM.
- **Split-K** (``b_sub in (1, 2, 4, 8)``, ``nt in (1, 2, 4)``): for low-block-count latency (e.g. ``rows = 1`` on
  small ``I``), ``nt * splits * b_sub`` warps/CTA with 16-byte ``cp.async.cg`` + ``L2::evict_first`` (when
  ``tile_words % 4 == 0``) and interleaved K32 decode + IMMA.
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
from b12x.gemm.trellis_linear._fitq2 import (
    FITQ2_CODES,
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
    fitq2_k8_to_s8x4x2,
    fitq2_kind,
    fitq2_n64_major_tile_offset_u32,
)
from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_fitq_decode_sm120 import _cp_async_wait_rem
from .mixed_trellis_k4 import _cp_async4_l2hint, _ld_global_cg_v2_u32
from .ws_a8 import A8_MAGIC_BITS, a8_inv127, a8_rescale, imma_m16n8k32_s8

A8R_VERSION = 3
A8R_MAX_ROWS = 64
A8R_BUCKETS = (1, 4, 8, 16, 32, 48, 64)
A8R_STAGES = 3
A8R_STAGE_STRIDE = 144  # 128 B/row + 16 B padding -> 0-way bank conflicts for LDS.128
A8R_COOP_BSUB = 0       # b_sub == 0 sentinel: cooperative contiguous N_CTA serial-K GEMM
A8R_TARGET_MAX_REGS = 80  # SM120/SM121 zero-spill occupancy cap (3 CTAs @ 256 thr, 6 CTAs @ 128 thr)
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
) -> dict[str, tuple[str, int, int]]:
    """Where the INT8 decode keeps its state inside the fixed A16 decode buffers: ``name -> (buffer, byte offset,
    bytes)``. Lifetimes: FC1 inputs live until FC1 completes; ``fc2`` (A16's alias of ``rotation_gate``) and
    ``asc_act`` start after FC1 completes (PDL chain). Ungated layers alias ``rotation_up`` onto ``rotation_gate``,
    so ungated stores ``asc_up`` in the upper half of ``rotation_gate`` and ``asc_act`` in the upper half of
    ``activated`` (zero overlap with ``fc2``)."""
    r, h, i = int(capacity_routes), int(hidden), int(intermediate)
    if is_gated:
        return {
            "aq_gate": ("rotation_gate", 0, r * h),
            "aq_up": ("rotation_gate", r * h, r * h),
            "asc_gate": ("rotation_up", 0, r * (h // 128) * 4),
            "asc_up": ("rotation_up", r * (h // 128) * 4, r * (h // 128) * 4),
            "fc1": ("fc1", 0, r * 2 * i * 2),
            "aq_act": ("activated", 0, r * i),
            "asc_act": ("rotation_up", 0, r * (i // 128) * 4),
            "fc2": ("rotation_gate", 0, r * h * 2),
        }
    return {
        "aq_up": ("rotation_gate", 0, r * h),
        "asc_up": ("rotation_gate", r * h, r * (h // 128) * 4),
        "fc1": ("fc1", 0, r * i * 2),
        "aq_act": ("activated", 0, r * i),
        "asc_act": ("activated", r * i, r * (i // 128) * 4),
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


def a8r_coop_stages(nt: int, tile_words: int) -> int:
    """Ring depth of one cooperative contiguous-N CTA targeting >= 3-4 CTAs/SM residency."""
    b_slab_bytes = 32 * int(nt) * int(tile_words)
    if b_slab_bytes <= 4096:
        return 4
    if b_slab_bytes <= 8192:
        return 3
    return 2


def a8r_coop_smem_layout(nt: int, tile_words: int) -> tuple[int, int, int, int, int]:
    """``(a_off, asc_off, b_off, stages, total_bytes)`` for ``gemm_coop_kernel``."""
    stages = a8r_coop_stages(nt, tile_words)
    a_off = 128  # 0..127: CTA route_sm[8] + valid_sm[8]
    asc_off = a_off + stages * (8 * A8R_STAGE_STRIDE)
    b_off = ((asc_off + stages * 32 + 127) // 128) * 128
    b_slab_bytes = 32 * int(nt) * int(tile_words)
    total_bytes = ((b_off + stages * b_slab_bytes + 127) // 128) * 128
    return a_off, asc_off, b_off, stages, total_bytes


def a8r_gemm_smem_bytes(k: int, nt: int, b_sub: int, tile_words: int, stages: int = A8R_STAGES) -> int:
    """Shared memory of one GEMM CTA (cooperative ``b_sub == 0`` or split-K ``b_sub >= 1``)."""
    if int(b_sub) == A8R_COOP_BSUB:
        return a8r_coop_smem_layout(nt, tile_words)[4]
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
    target_max_regs: int = A8R_TARGET_MAX_REGS,
) -> int:
    """Pinned ``min_blocks_per_mp`` launch bound for one GEMM route on SM120 / SM121.

    Matches the SM120/SM121 hardware occupancy model (64K regs in 4 sub-partitions,
    256-reg warp alloc unit, 100 KiB SMEM with 1 KiB CTA reserve and 128 B granularity,
    1536 max threads/SM) capped at ``target_max_regs`` so every cooperative (``nt=2/4/8``)
    and split-K route preserves full measured occupancy with zero register spills.
    """
    tws = (int(tile_words),) if isinstance(tile_words, int) else tuple(int(w) for w in tile_words)
    if int(b_sub) == A8R_COOP_BSUB:
        threads = 32 * int(nt)
        smem = max(a8r_coop_smem_layout(nt, w)[4] for w in tws)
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


def a8r_route_reg_cap(min_blocks_per_mp: int, threads: int) -> int:
    """Largest register count/thread that achieves ``min_blocks_per_mp`` CTAs of ``threads`` threads."""
    warps = (int(threads) + 31) // 32
    per_smsp = (int(min_blocks_per_mp) * warps + 3) // 4
    if per_smsp <= 0:
        return 255
    return ((16384 // per_smsp) // 256) * 256 // 32 // 8 * 8


def _pick_coop_nt(n16: int, target_nt: int, tile_words: int) -> int | None:
    nt = target_nt
    while nt >= 2:
        if n16 % nt == 0 and a8r_coop_smem_layout(nt, tile_words)[4] <= A8D_SMEM_LIMIT:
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


def _gemm_route(k: int, n16: int, rows: int, sm121: bool, tile_words: int) -> tuple[int, int]:
    """``(nt, b_sub)`` of one GEMM for a rows bucket (``b_sub == 0`` = cooperative contiguous-N serial-K).

    Prioritises 16-byte coalesced contiguous-N slab loads (N64/N128) and shared SMEM activations so non-64B-tile
    codes (``fq0p75, fq1, fq1p25, fq1p5, fq1p75, fq2p5, fq3, fq3p5, fq4p5``) achieve full DRAM sector efficiency,
    using split-K only when single-row decode has too few CTAs to saturate 188-SM RTX PRO 6000."""
    splits = (k + 1023) // 1024
    if splits > 32:
        raise ValueError(f"routed INT8 decode supports K <= 32768, got K={k}")
    if sm121:
        # GB10 (48 SMs, 64B DRAM sectors, #1064 measured route sweep):
        # - For tile_words >= 32 (fq4/fq4p5/fq6), N64 (nt=4) is already >= 512 B (8+ exact 64B sectors)
        #   and keeps stages=4 + higher occupancy than N128 (stages=3/2).
        # - For rows <= 8 with small N16 <= 32 (q4 FC1), N64 gives 2x more CTAs for 48-SM balance.
        # - Otherwise N128 (nt=8) aligns EVERY code (fq0p5..fq3p5) to exact 64B multiples with 8x A reuse.
        target_nt = 4 if (tile_words >= 32 or (rows <= 8 and n16 <= 32)) else 8
        coop_nt = _pick_coop_nt(n16, target_nt, tile_words)
        if coop_nt is not None:
            return coop_nt, A8R_COOP_BSUB
        return _pick_split_route(k, n16, 2, tile_words)
    # SM120 (188 SMs): at rows=1 with small N16 (e.g. q4 FC1 n16=32, 8 blocks), split-K keeps SMs busy;
    # from rows >= 4 (or large N16), cooperative N64/N128 dominates both DRAM coalescing and L2/SMEM reuse.
    if rows <= 1 and n16 <= 64:
        return _pick_split_route(k, n16, 2 if n16 % 2 == 0 else 1, tile_words)
    target_nt = 4 if rows <= 16 else 8
    coop_nt = _pick_coop_nt(n16, target_nt, tile_words)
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
):
    """``((rows bucket, (fc1 nt, fc1 b_sub), (fc2 nt, fc2 b_sub)), ...)`` up to the bucket holding ``max_rows``,
    consecutive equal routes merged (the larger bucket bound kept). Routes never change the bits."""
    if not 0 < max_rows <= A8R_MAX_ROWS:
        raise ValueError(f"routed INT8 decode supports capacity 1..{A8R_MAX_ROWS} rows, got {max_rows}")
    routes = []
    for rows in A8R_BUCKETS:
        cfg = (
            rows,
            _gemm_route(hidden, intermediate // 16, rows, sm121, tile_words),
            _gemm_route(intermediate, hidden // 16, rows, sm121, tile_words),
        )
        if routes and routes[-1][1:] == cfg[1:]:
            routes[-1] = cfg
        else:
            routes.append(cfg)
        if rows >= max_rows:
            break
    return tuple(routes)


def a8r_check_routes(hidden: int, intermediate: int, routes, tile_words: int) -> int:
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
            need = a8r_gemm_smem_bytes(k, nt, b_sub, tile_words)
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
    math without ``div.rn`` software-call overhead. Returns the lane's INT8x4 word and ``fl(amax / 127)``."""
    amax = _fmax_abs_f32(Float32(0.0), f0)
    amax = _fmax_abs_f32(amax, f1)
    amax = _fmax_abs_f32(amax, f2)
    amax = _fmax_abs_f32(amax, f3)
    for si in cutlass.range_constexpr(5):
        amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
    amax = _fmax_f32(amax, Float32(A8D_AMAX_FLOOR))
    inv = a8_inv127(amax)
    return _quant4_s8(f0, f1, f2, f3, inv), _a8r_div_by_127(amax)


@cute.jit
def _lane_block_word(lane: Int32) -> Int32:
    """Byte offset of the lane's word in a block's lane-order store: naturals ``16i + 4c`` (``i = lane >> 2``,
    ``c = lane & 3``) at word ``8c + i``, so GEMM lane ``(g, c)`` reads its B registers with two 16-byte loads."""
    return ((lane & Int32(3)) * Int32(8) + (lane >> Int32(2))) * Int32(4)


def _lane_consts(lane: Int32, kind: str):
    """Lane-only decoder constants, hoisted out of the K loop."""
    if fitq2_low_kind(kind) is not None:
        return fitq2_low_lane_consts(lane, kind)
    if kind in FITQ2_K8_KINDS:
        return fitq2_k8_lane_offsets(lane, kind), fitq2_k8_lane_consts(lane, kind)
    return None


def _decode_s8(tile_base: Int32, lane: Int32, consts, kind: str):
    """Exact INT8x4 option-C registers ``(h0, h1)`` of the shared tile at ``tile_base`` (all 32 lanes call)."""
    if fitq2_low_kind(kind) is not None:
        return fitq2_low_decode(tile_base, lane, consts, kind, "s8")
    if kind == "fq4":
        # Staged fq4 [C2g, C2g+1, F2g, F2g+1]: single 16-byte LDS.128 instead of two 8-byte LDS.64.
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
        layout = a8r_scratch_layout(
            self.capacity_routes, self.hidden_size, self.intermediate_size, is_gated=self.is_gated
        )
        sizes = a8r_buffer_bytes(
            self.capacity_routes, self.hidden_size, self.intermediate_size, is_gated=self.is_gated
        )
        for name, (buf, off, nbytes) in layout.items():
            if off + nbytes > sizes[buf]:
                raise ValueError(f"routed INT8 decode scratch {name} does not fit {buf}")
        self.layout = {name: off for name, (_, off, _) in layout.items()}
        if routes is None:
            ovr = _A8R_ROUTE_OVERRIDE.get()
            if ovr is not None:
                routes = ovr
            else:
                from .fitq_ws_a8 import _resolve_target_cc

                routes = a8r_routes(
                    self.hidden_size,
                    self.intermediate_size,
                    max_rows=int(self.size_m),
                    sm121=_resolve_target_cc() == (12, 1),
                    tile_words=max(self.tile_words),
                )
        self.routes = tuple((int(r), tuple(f1), tuple(f2)) for r, f1, f2 in routes)
        if not self.routes or self.routes[-1][0] < int(self.size_m):
            raise ValueError("routed INT8 decode routes must cover the planned capacity")
        smem = a8r_check_routes(self.hidden_size, self.intermediate_size, self.routes, max(self.tile_words))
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
                self.kinds,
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
                s_idx = (Int64(route) * Int64(self.nkb_h) + Int64(blk)) * Int64(4)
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
                    wg, sgate = _quant_block_quad(g0, g1, g2, g3)
                    wu, sup = _quant_block_quad(u0, u1, u2, u3)
                    st_global_u32(q_base + Int64(self.layout["aq_gate"]) + row, wg)
                    st_global_u32(q_base + Int64(self.layout["aq_up"]) + row, wu)
                    if lane == Int32(0):
                        s_base = get_ptr_as_int64(rotation_up, Int64(0))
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
                    wu, sup = _quant_block_quad(u0, u1, u2, u3)
                    st_global_u32(q_base + Int64(self.layout["aq_up"]) + row, wu)
                    if lane == Int32(0):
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
                word, s_blk = _quant_block_quad(f0, f1, f2, f3)
                q_base = get_ptr_as_int64(activated, Int64(0)) + Int64(self.layout["aq_act"])
                st_global_u32(q_base + Int64(route) * isz + Int64(blk * Int32(128) + _lane_block_word(lane)), word)
                if lane == Int32(0):
                    s_buf = rotation_up if cutlass.const_expr(self.is_gated) else activated
                    s_base = get_ptr_as_int64(s_buf, Int64(0)) + Int64(self.layout["asc_act"])
                    st_global_f32(s_base + (Int64(route) * Int64(self.nkb_i) + Int64(blk)) * Int64(4), s_blk)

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

    # ------------------------------------------------------------------ Mode A: Cooperative contiguous-N serial-K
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
        """CTA-cooperative 16-byte ``cp.async.cg`` of one K128 x ``nt*16`` contiguous weight slab."""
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
        check_g_valid: cutlass.Constexpr[bool] = False,
        g_valid: Int32 = Int32(1),
    ):
        """CTA-cooperative 16-byte ``cp.async.cg`` of N64-major K128 weight slab(s) for ``nt in (4, 8)``.

        Each 128-thread half-CTA (4 warps) copies one N64 group's contiguous ``8 * 4 * tile_bytes``
        K128 slab directly into N64-group-major SMEM ``[grp, k16=0..7, sub=0..3, tile_bytes]`` with
        zero divide/mod and zero hoisted offset table.
        """
        b_stage_g = smem_base + Int32(b_off) + stage * Int32(b_slab_bytes) + b_group_smem_off
        for p in cutlass.range_constexpr(group_passes):
            off_bytes = p * 128 * 16
            if cutlass.const_expr((p + 1) * 128 <= group_chunks):
                if cutlass.const_expr(not check_g_valid) or g_valid != Int32(0):
                    dst = b_stage_g + Int32(off_bytes)
                    src = b_group_kb + Int64(off_bytes)
                    if use_evict_first != Int32(0):
                        _cp_async4_l2hint(dst, src, b_l2_policy)
                    else:
                        cp_async4_shared_global(dst, src)
            else:
                rem = group_chunks - p * 128
                if (cutlass.const_expr(not check_g_valid) or g_valid != Int32(0)) and g_tid < Int32(rem):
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
        """Stage 8-row INT8 A-slab (144 B/row) + 8 FP32 scales via ``cp.async.ca`` with zero-fill for padded rows."""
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
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Cooperative ``nt``-warp serial-K GEMM over ``nt`` contiguous N16 tiles (100% bit-exact K1024 order)."""
        kind = self.kinds[tier]
        tile_words = self.tile_words[tier]
        k, nkb, _, n16_proj, cols = self._gemm_geom(is_fc1)
        a_off, asc_off, b_off, stages, _ = a8r_coop_smem_layout(nt, tile_words)
        cta_threads = 32 * nt
        tile_bytes = 4 * tile_words
        k16_slab_bytes = nt * tile_bytes
        b_slab_bytes = 8 * k16_slab_bytes
        k16_chunks = k16_slab_bytes // 16
        b_total_chunks = 8 * k16_chunks
        b_passes = (b_total_chunks + cta_threads - 1) // cta_threads

        # Static metadata & weight offsets before griddepcontrol_wait (PDL overlap).
        g = lane >> Int32(2)
        c = lane & Int32(3)
        n16 = group * Int32(nt) + warp
        col = n16 * Int32(16) + g * Int32(2)
        if cutlass.const_expr(is_fc1):
            rs_idx = (
                (proj * gate_cnt + local) * Int32(self.intermediate_size) + col
                if cutlass.const_expr(self.is_gated)
                else local * Int32(self.intermediate_size) + col
            )
        else:
            rs_idx = local * Int32(self.hidden_size) + col
        fa, fb = load_srow_pair(g_base, rs_idx, self.fitq_srow_bytes)
        if cutlass.const_expr(self.static_units[tier] is None):
            unit = ld_global_nc_f32(g_base - Int64(4))
        else:
            unit = Float32(self.static_units[tier])

        use_n64_group_slab = self.fitq_n64_major and nt in (4, 8)
        if cutlass.const_expr(use_n64_group_slab):
            group_slab_bytes = 8 * 4 * tile_bytes
            group_chunks = group_slab_bytes // 16
            group_passes = (group_chunks + 127) // 128
            g0_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), group * Int32(nt), tile_words
            )
            b_k128_stride_bytes = Int64(group_slab_bytes)
            if cutlass.const_expr(nt == 8):
                ng_stride_bytes = Int64(k // 16) * Int64(4 * tile_bytes)
                g_idx = tid >> Int32(7)
                g_tid = tid & Int32(127)
                b_group_base = (
                    g0_base + g_idx.to(Int64) * ng_stride_bytes + (g_tid * Int32(16)).to(Int64)
                )
                b_group_smem_off = g_idx * Int32(group_slab_bytes) + g_tid * Int32(16)
                b_warp_off = (
                    (warp >> Int32(2)) * Int32(group_slab_bytes)
                    + (warp & Int32(3)) * Int32(tile_bytes)
                )
                has_g1_tail = (n16_proj % 8) != 0
                g_valid = (
                    ((group * Int32(2) + g_idx) < Int32(n16_proj // 4)).to(Int32)
                    if cutlass.const_expr(has_g1_tail)
                    else Int32(1)
                )
            else:
                g_tid = tid
                b_group_base = g0_base + (tid * Int32(16)).to(Int64)
                b_group_smem_off = tid * Int32(16)
                b_warp_off = warp * Int32(tile_bytes)
                has_g1_tail = False
                g_valid = Int32(1)
        else:
            b_tile_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), group * Int32(nt), tile_words
            )
            b_k16_stride_bytes = (
                Int64(4 * tile_bytes)
                if cutlass.const_expr(self.fitq_n64_major)
                else Int64(n16_proj) * Int64(tile_bytes)
            )
            b_k128_stride_bytes = Int64(8) * b_k16_stride_bytes

            # Hoist zero-division per-pass Int64 offsets for the K128 x (nt*16) B-slab.
            b_hoisted_offs = cute.make_rmem_tensor((b_passes,), Int64)
            for p in cutlass.range_constexpr(b_passes):
                ch = tid + Int32(p * cta_threads)
                if cutlass.const_expr((p + 1) * cta_threads <= b_total_chunks):
                    k16 = ch // Int32(k16_chunks)
                    col_ch = ch - k16 * Int32(k16_chunks)
                    b_hoisted_offs[p] = k16.to(Int64) * b_k16_stride_bytes + (col_ch * Int32(16)).to(Int64)
                else:
                    pass_rem = b_total_chunks - p * cta_threads
                    if tid < Int32(pass_rem):
                        k16 = ch // Int32(k16_chunks)
                        col_ch = ch - k16 * Int32(k16_chunks)
                        b_hoisted_offs[p] = k16.to(Int64) * b_k16_stride_bytes + (col_ch * Int32(16)).to(Int64)
                    else:
                        b_hoisted_offs[p] = Int64(0)

        consts = _lane_consts(lane, kind)

        # Stage-0 cold weight fetch starts BEFORE griddepcontrol_wait (overlaps with rot_quant / act_quant).
        if cutlass.const_expr(use_n64_group_slab):
            self._issue_coop_b_slab_n64(
                Int32(0), g_tid, b_group_base, b_group_smem_off,
                b_off, b_slab_bytes, group_chunks, group_passes,
                use_evict_first, b_l2_policy, smem_base, has_g1_tail, g_valid,
            )
        else:
            self._issue_coop_b_slab(
                Int32(0), tid, b_tile_base, b_hoisted_offs,
                b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                use_evict_first, b_l2_policy, smem_base,
            )
        cute.arch.griddepcontrol_wait()
        self._issue_coop_a_slab(
            Int32(0), Int32(0), tid, a_base, s_base, a_route, a_valid, sc_route, sc_valid,
            k, nkb, smem_base, a_off, asc_off, nt,
        )
        cute.arch.cp_async_commit_group()

        pre = min(stages - 1, nkb)
        for s in cutlass.range_constexpr(1, pre):
            if cutlass.const_expr(use_n64_group_slab):
                self._issue_coop_b_slab_n64(
                    Int32(s), g_tid, b_group_base + Int64(s) * b_k128_stride_bytes, b_group_smem_off,
                    b_off, b_slab_bytes, group_chunks, group_passes,
                    use_evict_first, b_l2_policy, smem_base, has_g1_tail, g_valid,
                )
            else:
                self._issue_coop_b_slab(
                    Int32(s), tid, b_tile_base + Int64(s) * b_k128_stride_bytes, b_hoisted_offs,
                    b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                    use_evict_first, b_l2_policy, smem_base,
                )
            self._issue_coop_a_slab(
                Int32(s), Int32(s), tid, a_base, s_base, a_route, a_valid, sc_route, sc_valid,
                k, nkb, smem_base, a_off, asc_off, nt,
            )
            cute.arch.cp_async_commit_group()

        a_lane_off = g * Int32(A8R_STAGE_STRIDE) + c * Int32(32)
        grand0 = Float32(0.0)
        grand1 = Float32(0.0)
        grand2 = Float32(0.0)
        grand3 = Float32(0.0)
        split0 = Float32(0.0)
        split1 = Float32(0.0)
        split2 = Float32(0.0)
        split3 = Float32(0.0)
        magic = Uint32(A8_MAGIC_BITS)
        cur_stage = Int32(0)
        next_stage = Int32(stages - 1)

        # Main K128 loop: 1 barrier per slab, mathematically race-free for every stages >= 2 and nkb >= 1.
        for kb in cutlass.range(nkb, unroll=1):
            rem_kb = Int32(nkb - 1) - kb
            if rem_kb > Int32(stages - 2):
                rem_kb = Int32(stages - 2)
            _cp_async_wait_rem(rem_kb, stages - 2)
            cute.arch.sync_threads()

            next_kb = kb + Int32(stages - 1)
            if next_kb < Int32(nkb):
                if cutlass.const_expr(use_n64_group_slab):
                    self._issue_coop_b_slab_n64(
                        next_stage, g_tid, b_group_base + next_kb.to(Int64) * b_k128_stride_bytes,
                        b_group_smem_off, b_off, b_slab_bytes, group_chunks, group_passes,
                        use_evict_first, b_l2_policy, smem_base, has_g1_tail, g_valid,
                    )
                else:
                    self._issue_coop_b_slab(
                        next_stage, tid, b_tile_base + next_kb.to(Int64) * b_k128_stride_bytes, b_hoisted_offs,
                        b_off, b_slab_bytes, b_total_chunks, b_passes, cta_threads,
                        use_evict_first, b_l2_policy, smem_base,
                    )
                self._issue_coop_a_slab(
                    next_kb, next_stage, tid, a_base, s_base, a_route, a_valid, sc_route, sc_valid,
                    k, nkb, smem_base, a_off, asc_off, nt,
                )
                cute.arch.cp_async_commit_group()

            a_rd = smem_base + Int32(a_off) + cur_stage * Int32(8 * A8R_STAGE_STRIDE) + a_lane_off
            x0, x1, x2, x3 = ld_shared_v4_u32(a_rd)
            x4, x5, x6, x7 = ld_shared_v4_u32(a_rd + Int32(16))
            xs = (x0, x1, x2, x3, x4, x5, x6, x7)
            s0, s1 = ld_shared_v2_f32_offset(
                smem_base + Int32(asc_off) + cur_stage * Int32(32) + c * Int32(8), 0
            )

            if cutlass.const_expr(self.fitq_n64_major and nt == 8):
                b_warp_base = (
                    smem_base
                    + Int32(b_off)
                    + cur_stage * Int32(b_slab_bytes)
                    + b_warp_off
                )
                b_row_stride = 4 * tile_bytes
            else:
                b_warp_base = (
                    smem_base
                    + Int32(b_off)
                    + cur_stage * Int32(b_slab_bytes)
                    + warp * Int32(tile_bytes)
                )
                b_row_stride = k16_slab_bytes
            acc0, acc1, acc2, acc3 = magic, magic, magic, magic
            for jj in cutlass.range_constexpr(4):
                w0_0, w0_1 = _decode_s8(
                    b_warp_base + Int32((2 * jj) * b_row_stride), lane, consts, kind
                )
                w1_0, w1_1 = _decode_s8(
                    b_warp_base + Int32((2 * jj + 1) * b_row_stride), lane, consts, kind
                )
                acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(
                    acc0, acc1, acc2, acc3,
                    w0_0, w0_1, w1_0, w1_1,
                    xs[2 * jj], xs[2 * jj + 1],
                )
            split0 = a8_rescale(split0, acc0, s0)
            split1 = a8_rescale(split1, acc1, s1)
            split2 = a8_rescale(split2, acc2, s0)
            split3 = a8_rescale(split3, acc3, s1)

            if (kb & Int32(7)) == Int32(7) or kb == Int32(nkb - 1):
                grand0 = add_rn_f32(grand0, split0)
                grand1 = add_rn_f32(grand1, split1)
                grand2 = add_rn_f32(grand2, split2)
                grand3 = add_rn_f32(grand3, split3)
                split0 = Float32(0.0)
                split1 = Float32(0.0)
                split2 = Float32(0.0)
                split3 = Float32(0.0)
            if cutlass.const_expr(stages in (2, 4)):
                cur_stage = (cur_stage + Int32(1)) & Int32(stages - 1)
                next_stage = (next_stage + Int32(1)) & Int32(stages - 1)
            else:
                cur_stage = cutlass.select_(cur_stage + Int32(1) < Int32(stages), cur_stage + Int32(1), Int32(0))
                next_stage = cutlass.select_(next_stage + Int32(1) < Int32(stages), next_stage + Int32(1), Int32(0))

        # Epilogue: identical FP32 -> FP16 store to tests/_reference/fitq2_routed_a8_decode.py.
        fa_u = _mul_rn_f32(fa, unit)
        fb_u = _mul_rn_f32(fb, unit)
        out_col = col
        if cutlass.const_expr(is_fc1 and self.is_gated):
            out_col = proj * Int32(self.intermediate_size) + col
        v0 = ld_shared_i32(smem_base + Int32(32) + (c * Int32(2)) * Int32(4))
        v1 = ld_shared_i32(smem_base + Int32(32) + (c * Int32(2) + Int32(1)) * Int32(4))
        if v0 != Int32(0):
            r0 = ld_shared_i32(smem_base + (c * Int32(2)) * Int32(4))
            st_global_u32(
                out_base + (Int64(r0) * Int64(cols) + Int64(out_col)) * Int64(2),
                pack_f32x2_to_f16x2(_mul_rn_f32(grand0, fa_u), _mul_rn_f32(grand2, fb_u)),
            )
        if v1 != Int32(0):
            r1 = ld_shared_i32(smem_base + (c * Int32(2) + Int32(1)) * Int32(4))
            st_global_u32(
                out_base + (Int64(r1) * Int64(cols) + Int64(out_col)) * Int64(2),
                pack_f32x2_to_f16x2(_mul_rn_f32(grand1, fa_u), _mul_rn_f32(grand3, fb_u)),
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
        """Cooperative ``nt``-warp contiguous-N serial-K GEMM (grid ``(groups [x2 if gated FC1], live blocks)``)."""
        cute.arch.griddepcontrol_launch_dependents()
        eff_m = load_live_rows(active_m, live_rows_ptr) if cutlass.const_expr(self.live_rows) else active_m
        _, _, _, n16_proj, _ = self._gemm_geom(is_fc1)
        tid = Int32(cute.arch.thread_idx()[0])
        gx = Int32(cute.arch.block_idx()[0])
        rb = Int32(cute.arch.block_idx()[1])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem_bytes = max(
            a8r_coop_smem_layout(nt, self.tile_words[0])[4],
            a8r_coop_smem_layout(nt, self.tile_words[1])[4],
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
                            first = cutlass.select_(is_v != Int32(0), lane, Int32(31))
                            for si in cutlass.range_constexpr(3):
                                other = cute.arch.shuffle_sync_bfly(first, offset=1 << si)
                                first = cutlass.select_(other < first, other, first)
                            first_route = cute.arch.shuffle_sync(r_lane, first)
                            safe_route = cutlass.select_(is_v != Int32(0), r_lane, first_route)
                            if lane < Int32(8):
                                st_shared_i32(smem_base + lane * Int32(4), safe_route)
                                st_shared_i32(smem_base + Int32(32) + lane * Int32(4), is_v)
                        cute.arch.sync_threads()

                        v_any = Int32(0)
                        for ri in cutlass.range_constexpr(8):
                            v_any = v_any | ld_shared_i32(smem_base + Int32(32 + 4 * ri))
                        if v_any != Int32(0):
                            a_route = Int32(0)
                            a_valid = Int32(0)
                            sc_route = Int32(0)
                            sc_valid = Int32(0)
                            if tid < Int32(64):
                                rr = tid >> Int32(3)
                                a_route = ld_shared_i32(smem_base + rr * Int32(4))
                                a_valid = ld_shared_i32(smem_base + Int32(32) + rr * Int32(4))
                            if cutlass.const_expr(nt == 2):
                                if tid < Int32(8):
                                    sc_route = ld_shared_i32(smem_base + tid * Int32(4))
                                    sc_valid = ld_shared_i32(smem_base + Int32(32) + tid * Int32(4))
                            else:
                                if tid >= Int32(64) and tid < Int32(72):
                                    rr = tid - Int32(64)
                                    sc_route = ld_shared_i32(smem_base + rr * Int32(4))
                                    sc_valid = ld_shared_i32(smem_base + Int32(32) + rr * Int32(4))

                            use_evict_first = Int32(1)
                            if rb + Int32(1) < actual_blocks:
                                if _ld_dep_i32(blk_exp_base + Int64(rb + Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            if rb > Int32(0):
                                if _ld_dep_i32(blk_exp_base + Int64(rb - Int32(1)) * Int64(4)) == combined:
                                    use_evict_first = Int32(0)
                            b_l2_policy = create_l2_evict_first_policy()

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
                                    use_evict_first, b_l2_policy, tid, warp, lane,
                                )
                            else:
                                if is_t0:
                                    self._coop_tier_tile(
                                        0, is_fc1, nt, smem_base, get_ptr_as_int64(t0_w, Int64(0)),
                                        get_ptr_as_int64(t0_g, Int64(0)), a_base, s_base, out_base,
                                        proj, local, t0_bound0, group, a_route, a_valid, sc_route, sc_valid,
                                        use_evict_first, b_l2_policy, tid, warp, lane,
                                    )
                                else:
                                    self._coop_tier_tile(
                                        1, is_fc1, nt, smem_base, get_ptr_as_int64(t1_w, Int64(0)),
                                        get_ptr_as_int64(t1_g, Int64(0)), a_base, s_base, out_base,
                                        proj, local, t1_bound0, group, a_route, a_valid, sc_route, sc_valid,
                                        use_evict_first, b_l2_policy, tid, warp, lane,
                                    )

    # ------------------------------------------------------------------ Mode B: Split-K GEMM (low-row latency)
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
        """Stage one warp's 8 K16 tiles of block ``kb`` into ``slot`` (16B ``cp.async.cg`` + L2 hint when ``W % 4 == 0``)."""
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
        s0 = _ld_dep_f32(s_row0 + Int64(kb) * Int64(4))
        s1 = _ld_dep_f32(s_row1 + Int64(kb) * Int64(4))
        total[0] = a8_rescale(total[0], acc0, s0)
        total[1] = a8_rescale(total[1], acc1, s1)
        total[2] = a8_rescale(total[2], acc2, s0)
        total[3] = a8_rescale(total[3], acc3, s1)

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
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        lane: Int32,
        warp: Int32,
    ):
        """Split-K GEMM tile with interleaved K32 decode + IMMA (zero ``dec[8, 2]`` register bloat)."""
        kind = self.kinds[tier]
        tile_words = self.tile_words[tier]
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
        consts = _lane_consts(lane, kind)

        col = n16 * Int32(16) + g * Int32(2)
        if cutlass.const_expr(is_fc1):
            rs_idx = (
                (proj * gate_cnt + local) * Int32(self.intermediate_size) + col
                if cutlass.const_expr(self.is_gated)
                else local * Int32(self.intermediate_size) + col
            )
        else:
            rs_idx = local * Int32(self.hidden_size) + col
        fa, fb = load_srow_pair(g_base, rs_idx, self.fitq_srow_bytes)
        if cutlass.const_expr(self.static_units[tier] is None):
            unit = ld_global_nc_f32(g_base - Int64(4))
        else:
            unit = Float32(self.static_units[tier])

        kb0 = split * Int32(8) + sub * Int32(bps)
        if cutlass.const_expr(self.fitq_n64_major):
            n16_base = self._tile_addr(
                w_base, is_fc1, proj, local, gate_cnt, Int32(0), n16, tile_words
            )
            for b in cutlass.range_constexpr(stages):
                self._stage_block_split_n64(
                    ring + Int32(b * blk_bytes), n16_base, kb0 + Int32(b), lane, nkb,
                    tile_words, use_evict_first, b_l2_policy,
                )
        else:
            for b in cutlass.range_constexpr(stages):
                self._stage_block_split(
                    ring + Int32(b * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                    kb0 + Int32(b), n16, lane, nkb, tile_words, use_evict_first, b_l2_policy,
                )
        cute.arch.griddepcontrol_wait()
        row_b = cute.arch.shuffle_sync(route_lane, g)
        row_0 = cute.arch.shuffle_sync(route_lane, c * Int32(2))
        row_1 = cute.arch.shuffle_sync(route_lane, c * Int32(2) + Int32(1))
        a_row = a_base + Int64(row_b) * Int64(k) + Int64(c * Int32(32))
        s_row0 = s_base + Int64(row_0) * Int64(4 * nkb)
        s_row1 = s_base + Int64(row_1) * Int64(4 * nkb)
        total = cute.make_rmem_tensor((4,), Float32)
        total.fill(Float32(0.0))
        magic = Uint32(A8_MAGIC_BITS)

        for b in cutlass.range_constexpr(bps):
            kb = kb0 + Int32(b)
            cute.arch.cp_async_wait_group(min(b + stages, bps) - b - 1)
            cute.arch.sync_warp()
            if kb < Int32(nkb):
                slot = ring + Int32((b % stages) * blk_bytes)
                a_blk = a_row + Int64(kb) * Int64(128)
                x0, x1, x2, x3 = _ld_dep_v4(a_blk)
                x4, x5, x6, x7 = _ld_dep_v4(a_blk + Int64(16))
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                acc0, acc1, acc2, acc3 = magic, magic, magic, magic
                for jj in cutlass.range_constexpr(4):
                    w0_0, w0_1 = _decode_s8(slot + Int32((2 * jj) * 4 * tile_words), lane, consts, kind)
                    w1_0, w1_1 = _decode_s8(slot + Int32((2 * jj + 1) * 4 * tile_words), lane, consts, kind)
                    acc0, acc1, acc2, acc3 = imma_m16n8k32_s8(
                        acc0, acc1, acc2, acc3, w0_0, w0_1, w1_0, w1_1, xs[2 * jj], xs[2 * jj + 1]
                    )
                if cutlass.const_expr(b_sub == 1):
                    self._rescale(total, acc0, acc1, acc2, acc3, s_row0, s_row1, kb)
                else:
                    if sub == Int32(0):
                        self._rescale(total, acc0, acc1, acc2, acc3, s_row0, s_row1, kb)
                    else:
                        slot_idx = (j * Int32(splits) + split) * Int32(rem) + (sub - Int32(1)) * Int32(bps) + Int32(b)
                        st_shared_v4_u32(smem_lane + slot_idx * Int32(512), acc0, acc1, acc2, acc3)
            cute.arch.sync_warp()
            if cutlass.const_expr(b + stages < bps):
                if cutlass.const_expr(self.fitq_n64_major):
                    self._stage_block_split_n64(
                        ring + Int32((b % stages) * blk_bytes), n16_base, kb0 + Int32(b + stages),
                        lane, nkb, tile_words, use_evict_first, b_l2_policy,
                    )
                else:
                    self._stage_block_split(
                        ring + Int32((b % stages) * blk_bytes), w_base, is_fc1, proj, local, gate_cnt,
                        kb0 + Int32(b + stages), n16, lane, nkb, tile_words, use_evict_first, b_l2_policy,
                    )

        if cutlass.const_expr(b_sub > 1):
            cute.arch.sync_threads()
            if sub == Int32(0):
                for b_rem in cutlass.range_constexpr(rem):
                    kb_rem = split * Int32(8) + Int32(bps + b_rem)
                    if kb_rem < Int32(nkb):
                        slot_idx = (j * Int32(splits) + split) * Int32(rem) + Int32(b_rem)
                        r0, r1, r2, r3 = ld_shared_v4_u32(smem_lane + slot_idx * Int32(512))
                        self._rescale(total, r0, r1, r2, r3, s_row0, s_row1, kb_rem)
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
                            b_l2_policy = create_l2_evict_first_policy()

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
                                    proj, local, gate_cnt, group, route_lane, is_valid, use_evict_first,
                                    b_l2_policy, lane, warp,
                                )
                            else:
                                if is_t0:
                                    self._split_tier_tile(
                                        0, is_fc1, nt, b_sub, smem_base, get_ptr_as_int64(t0_w, Int64(0)),
                                        get_ptr_as_int64(t0_g, Int64(0)), a_base, s_base, out_base,
                                        proj, local, t0_bound0, group, route_lane, is_valid, use_evict_first,
                                        b_l2_policy, lane, warp,
                                    )
                                else:
                                    self._split_tier_tile(
                                        1, is_fc1, nt, b_sub, smem_base, get_ptr_as_int64(t1_w, Int64(0)),
                                        get_ptr_as_int64(t1_g, Int64(0)), a_base, s_base, out_base,
                                        proj, local, t1_bound0, group, route_lane, is_valid, use_evict_first,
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
        k, _, splits, n16_proj, _ = self._gemm_geom(is_fc1)
        proj_mult = 2 if (is_fc1 and self.is_gated) else 1
        grid_x = proj_mult * (n16_proj // nt)
        min_blocks = a8r_route_min_blocks_per_mp(k, nt, b_sub, self.tile_words)
        if cutlass.const_expr(b_sub == A8R_COOP_BSUB):
            self.gemm_coop_kernel(is_fc1, *args, active_m, nt, live_rows_ptr).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(32 * nt, 1, 1),
                stream=stream,
                min_blocks_per_mp=min_blocks,
                use_pdl=True,
            )
        else:
            self.gemm_split_kernel(is_fc1, *args, active_m, nt, b_sub, live_rows_ptr).launch(
                grid=(grid_x, max_live_blocks, 1),
                block=(32 * nt * splits * b_sub, 1, 1),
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
