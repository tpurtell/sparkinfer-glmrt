"""SM120 persistent FITQ 2.0 routed-expert decode kernel (v7): 2wN x 2wK K128 N64/N32 + K64 N128 g2.

Unified table-driven SM120 decode kernel for ALL FITQ 2.0 routed codes (2..5 bpw in
half steps: fq2, q3k2p5, fq3, q2k3p5, t4, q3k4p5, q3k5, plus any code registered in
``FITQ_A16_LAYOUTS``) and ALL pairs across capacities 1..128 (exact and live rows).

Structural design (100% bitwise identical to ``reference_fitq_routed_moe(..., tile_k=64)``):
1. Table-driven ``Fitq2CodeSpec`` descriptor drives flat 128-thread warp-uniform
   coalesced B-slab ``cp.async.cg`` loaders (zero divisions in K-loop, zero half-warp
   predication waste across all 2..5 bpw codes) and hoisted single-block inline-PTX
   decoders with Direct-LDS zero-SHFL coarse extraction and scaled-K1 IMAD fusion.
2. ``2wN x 2wK`` (``n_frags = 2``) K128 x N64 slab consumer halves ``ldmatrix`` count
   (2x A-fragment reuse across N), pipelines ``LDS``+``LDSM`` continuously across all
   tiles in the K128 slab, eliminates A-XORs from the K-loop, and fits strict SM120
   99 KiB (<= 24,576 B/CTA, 4 resident CTAs/SM) across EVERY width 2..5 bpw including
   5-bit ``N128 g2`` and ``I <= 512`` SMEM FC2 A-pinning.
3. Three static-geometry-driven operating regimes (zero live quantities in compile keys):
   - ``cap == 1``: 128t x 4 CTAs/SM with 256 B 1-row A-slabs (4 pow2 stages for ALL
     widths 2..5 bpw) and wave-fitting ``K128 x N32`` / ``K128 x N64``.
   - Small-I L2-hot (``I <= 512, cap < 128``): lean single-GEMM ``bm = 8`` ``K128 x N64``
     with multi-tile chunks and SMEM FC2 A-pinning (no N32/N128 code bloat).
   - Large-I / high-cap DRAM-bound (``I >= 1024`` or ``cap >= 128``): ``bm = 16`` with
     ``2wN x 2wK K128 x N64`` (1..8 rows) + ``K64 x N128 g2`` (9..16 rows), multi-tile
     pipelined chunks, LPT scheduling, and compact 1536 B disjoint epilogue.
4. 3-cursor lock-free ``first_iter`` dispatch across ROT/FC1/FC2, 4-route unrolled inline
   route packing (up to 512 routes in 1 global pass), loop-flipped fused SwiGLU/SiTU,
   and 2-kernel PDL ``routed_topk_sum``.
"""

from __future__ import annotations

import struct
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async4_shared_global_pred,
    create_l2_evict_first_policy,
    create_l2_evict_unchanged_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_f32,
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
from b12x._lib.live_rows import load_live_rows
from b12x.gemm.trellis_linear._fitq import (
    FITQ_FQ2,
    FITQ_FQ3,
    FITQ_K0,
    FITQ_K1,
    FITQ_OUTPUT_UNIT_BITS,
    FITQ_T4,
)
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.trellis_codebooks import (
    FITQ,
    FITQ_A16_LAYOUTS,
    FITQ_Q4K6_KEY,
)

from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32, _vote_ballot_u32
from .mixed_trellis import W4A16MixedTrellisKernel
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
    _ACT_EXIT,
    _ACT_FC1,
    _ACT_FC2,
    _ACT_ROT,
    _ROUTE_SMEM_BYTES,
    _ST_ACT_READY,
    _ST_FC1_MASK,
    _ST_ROT_MASK,
    _ST_ROT_STEP,
    _atomic_add_shared_i32,
    _cp_async_wait_rem,
    _ctz_u32,
    _had128_quad_branchless,
    _had128_quad_pair_branchless,
    _ld_global_i32,
    _match_any_sync_u32,
    _popc_u32,
    _st_global_i32,
    _st_global_release_gpu_i32,
)

SM120_FITQ2_DECODE_SUPPORTED_ACTIVATIONS = frozenset(
    {"silu", "silu_post_clamp", "situ"}
)

# 6-word workspace header (all zeroed by the last exiting CTA).
_F2_WS_ROUTE_CLAIM = 0
_F2_WS_ROUTE_READY = 1
_F2_WS_ROT_CURSOR = 2
_F2_WS_FC1_CURSOR = 3
_F2_WS_FC2_CURSOR = 4
_F2_WS_EXIT_COUNT = 5
_F2_WS_HDR_LEN = 6

_SC_TAG_MASK = 0xFFFF
_SC_ROT_READY = 1 << 16
_SC_ACT_READY = 1 << 17

_A_K64_SLAB_BYTES = 1024   # 8 rows x 64 FP16
_A_K128_SLAB_BYTES = 2048  # 8 rows x 128 FP16
_A_K128_M1_BYTES = 256     # 1 row  x 128 FP16 (cap == 1)

# SM120 has 99 KiB (101,376 B) SMEM/SM with 1024 B allocation granularity -> 24 KiB/CTA
# (24,576 B total = 23,552 B user + 1,024 B static) is the strict 4 CTAs/SM ceiling.
_SM120_4CTA_USER_SMEM_MAX = 23552

# Optional runtime override for matched SM120 FITQ 2.0 ablation experiments.
_SM120_FITQ2_DECODE_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_sm120_fitq2_decode_override", default=None
)


@contextmanager
def sm120_fitq2_decode_override(cfg: dict[str, Any] | None) -> Iterator[None]:
    tok = _SM120_FITQ2_DECODE_OVERRIDE.set(dict(cfg) if cfg is not None else None)
    try:
        yield
    finally:
        _SM120_FITQ2_DECODE_OVERRIDE.reset(tok)


class Fitq2CodeSpec(NamedTuple):
    """Unified compile-time code descriptor driving all SM120 FITQ 2.0 loaders & decoders."""

    key: int
    code: str
    step: int
    window: int
    fine_bits: int
    q3: bool
    scale: int
    delta: int
    centre2: int
    interleaved: bool
    static_unit: float | None
    tile_u32: int

    @property
    def coarse_words(self) -> int:
        return 2 * self.step

    @property
    def q_max(self) -> int:
        c_max = 45 if self.q3 else 30
        f_max = (1 << self.fine_bits) - 1 if self.fine_bits > 0 else 0
        return self.scale * c_max + self.delta * f_max

    @property
    def use_doubled_u8(self) -> bool:
        """True when storing 2*q in u8 avoids a second HADD2 (odd centre2 and 2*q_max <= 255)."""
        return (self.centre2 & 1) == 1 and 2 * self.q_max <= 255

    @property
    def use_scaled_k1(self) -> bool:
        """True when pre-multiplying K1 by scale (2 or 4) fuses (c0+c1)*scale into one IMAD."""
        return (
            (not (self.use_doubled_u8 and self.scale == 1))
            and self.q3
            and self.scale in (2, 4)
        )

    @property
    def needs_w2(self) -> bool:
        """True when direct-LDS coarse extraction requires 3 coarse words (step+window > 32)."""
        return (
            (not self.interleaved)
            and (not (self.step == 8 and self.window == 32))
            and (self.step + self.window > 32)
        )


def fitq2_code_spec_from_key(key: int) -> Fitq2CodeSpec | None:
    """Resolve a FITQ 2.0 routed marker/width key into a unified ``Fitq2CodeSpec``."""
    key = int(key)
    if key == FITQ_Q4K6_KEY:
        return None
    if key == 2020 or key == 2:
        return Fitq2CodeSpec(
            key=2020,
            code=FITQ_FQ2,
            step=8,
            window=32,
            fine_bits=0,
            q3=True,
            scale=1,
            delta=0,
            centre2=45,
            interleaved=False,
            static_unit=None,
            tile_u32=16,
        )
    if key == 2030 or key == 3:
        return Fitq2CodeSpec(
            key=2030,
            code=FITQ_FQ3,
            step=8,
            window=32,
            fine_bits=1,
            q3=False,
            scale=1,
            delta=8,
            centre2=38,
            interleaved=False,
            static_unit=None,
            tile_u32=24,
        )
    if key == 4:
        t4_half_unit = struct.unpack(
            "<f", struct.pack("<I", FITQ_OUTPUT_UNIT_BITS[FITQ_T4])
        )[0]
        return Fitq2CodeSpec(
            key=4,
            code=FITQ_T4,
            step=8,
            window=32,
            fine_bits=2,
            q3=True,
            scale=1,
            delta=4,
            centre2=57,
            interleaved=True,
            static_unit=float(t4_half_unit),
            tile_u32=32,
        )
    layout = FITQ_A16_LAYOUTS.get(key)
    if layout is not None:
        if (
            layout.step not in (6, 8, 10)
            or layout.window not in (24, 32)
            or layout.fine not in (0, 1, 2, 3, 4)
            or layout.words % 4 != 0
        ):
            return None
        return Fitq2CodeSpec(
            key=key,
            code=layout.code,
            step=int(layout.step),
            window=int(layout.window),
            fine_bits=int(layout.fine),
            q3=bool(layout.q3),
            scale=int(layout.scale),
            delta=int(layout.delta),
            centre2=int(layout.centre2),
            interleaved=False,
            static_unit=None,
            tile_u32=int(layout.words),
        )
    return None


def _b_k64_stage_bytes(tile_n: int, spec: Fitq2CodeSpec) -> int:
    return 4 * (tile_n // 16) * 4 * spec.tile_u32


def _b_k128_stage_bytes(tile_n: int, spec: Fitq2CodeSpec) -> int:
    return 8 * (tile_n // 16) * 4 * spec.tile_u32


def _compute_fitq2_fc2_scratch_layout(
    *,
    size_m: int,
    top_k: int,
    block_m: int,
) -> tuple[int, int, int, int]:
    """Return ``(ws_state_off, bm_meta_off, bm_routes_off, total_bytes)`` (all 128B aligned)."""
    align128 = lambda n: ((int(n) + 127) // 128) * 128
    max_blocks = max(int(size_m) * int(top_k), 1)
    ws_state_off = 0
    bm_meta_off = align128(ws_state_off + max_blocks * 4)
    bm_routes_off = align128(bm_meta_off + max_blocks * 4)
    total_bytes = align128(bm_routes_off + max_blocks * int(block_m) * 4)
    return ws_state_off, bm_meta_off, bm_routes_off, total_bytes


def _smem_layout_fitq2(
    spec0: Fitq2CodeSpec,
    spec1: Fitq2CodeSpec,
    stages_g2_0: int,
    stages_g2_1: int,
    stages_n64_0: int,
    stages_n64_1: int,
    pin_a_0: bool,
    pin_a_1: bool,
    stages_n32_0: int,
    stages_n32_1: int,
    a_k128_bytes: int,
    a_pin_slots_k128: int,
    has_n128: bool,
    enable_n32: bool,
    block_m: int,
) -> tuple[int, int, int, bool, int]:
    """Return ``(epi_off, zero16_off, ctrl_off, compact_fold, total_words)``."""
    align128 = lambda n: ((int(n) + 127) // 128) * 128

    def _ring_k64(b_stages: int, a_slots: int, tile_n: int, sp: Fitq2CodeSpec, a_bytes: int) -> int:
        return align128(b_stages * _b_k64_stage_bytes(tile_n, sp)) + a_slots * a_bytes

    def _ring_k128(b_stages: int, a_slots: int, tile_n: int, sp: Fitq2CodeSpec, a_bytes: int) -> int:
        return align128(b_stages * _b_k128_stage_bytes(tile_n, sp)) + a_slots * a_bytes

    a_slots_0 = max(stages_n64_0, a_pin_slots_k128) if pin_a_0 else stages_n64_0
    a_slots_1 = max(stages_n64_1, a_pin_slots_k128) if pin_a_1 else stages_n64_1
    rings = [
        _ring_k128(stages_n64_0, a_slots_0, 64, spec0, a_k128_bytes),
        _ring_k128(stages_n64_1, a_slots_1, 64, spec1, a_k128_bytes),
    ]
    if enable_n32:
        rings.extend([
            _ring_k128(stages_n32_0, stages_n32_0, 32, spec0, a_k128_bytes),
            _ring_k128(stages_n32_1, stages_n32_1, 32, spec1, a_k128_bytes),
        ])
    if has_n128 and block_m >= 16:
        rings.extend([
            _ring_k64(stages_g2_0, stages_g2_0, 128, spec0, 2 * _A_K64_SLAB_BYTES),
            _ring_k64(stages_g2_1, stages_g2_1, 128, spec1, 2 * _A_K64_SLAB_BYTES),
        ])

    ring_max = align128(max(rings))
    # Use fast 2048 B single-sync fold when it fits inside SM120's strict 4-CTA ceiling;
    # fall back to 1024 B (non-N128) / 1536 B (N128) compact disjoint epilogue for 4.5-5b!
    compact_fold = (ring_max + 2048 + 128) > _SM120_4CTA_USER_SMEM_MAX
    if compact_fold:
        epi_bytes = 1536 if has_n128 else 1024
    else:
        epi_bytes = 2048

    epi_off = ring_max
    zero16_off = align128(epi_off + epi_bytes)
    ctrl_off = zero16_off + 16  # 16B zero16 + up to 112B ctrl (28 i32s) fits in 128B!
    total_bytes = zero16_off + 128
    # Only need 8 KiB route-pack histogram when cap > 1 (cap == 1 uses 1-warp route pack).
    if a_k128_bytes > _A_K128_M1_BYTES:
        total_bytes = max(total_bytes, _ROUTE_SMEM_BYTES)
    total_bytes = align128(total_bytes)
    return epi_off, zero16_off, ctrl_off, compact_fold, total_bytes // 4


# ---------------------------------------------------------------------------
# Unified hoisted Direct-LDS geometry + zero-SHFL single-block inline PTX decoder
# ---------------------------------------------------------------------------


def _half_const(value: int) -> int:
    """FP16 bits of ``-(1024 + value)`` in both halves, ``0 <= value < 1024``."""
    return (0xE400 | value) * 0x10001


@cute.jit
def _fitq2_lane_geom(spec: cutlass.Constexpr[Fitq2CodeSpec], lane: Int32):
    """Precompute all per-lane Direct-LDS SMEM byte offsets, shifts, flags, and
    multipliers ONCE outside the K-loop (zero divisions/modulos, zero coarse SHFLs!).
    """
    odd = (lane & Int32(1)) != Int32(0)
    k0_0 = cutlass.select_(odd, Uint32(FITQ_K0[2]), Uint32(FITQ_K0[0]))
    k0_1 = cutlass.select_(odd, Uint32(FITQ_K0[3]), Uint32(FITQ_K0[1]))
    doubled_k1 = spec.use_doubled_u8 and spec.scale == 1 and spec.q3
    if cutlass.const_expr(doubled_k1):
        k1_mult = 2
    elif cutlass.const_expr(spec.use_scaled_k1):
        k1_mult = spec.scale
    else:
        k1_mult = 1
    k1_tbl = [(k1_mult * v) & 0xFFFFFFFF for v in FITQ_K1]
    k1_0 = (
        cutlass.select_(odd, Uint32(k1_tbl[2]), Uint32(k1_tbl[0]))
        if cutlass.const_expr(spec.q3)
        else Uint32(0)
    )
    k1_1 = (
        cutlass.select_(odd, Uint32(k1_tbl[3]), Uint32(k1_tbl[1]))
        if cutlass.const_expr(spec.q3)
        else Uint32(0)
    )

    c_off2_b = Int32(0)
    cross_flag = Int32(0)

    if cutlass.const_expr(spec.interleaved):
        c_off0_b = ((lane + Int32(30)) & Int32(30)) * Int32(4)
        c_off1_b = (lane & Int32(30)) * Int32(4)
        o0 = cutlass.select_(odd, Int32(8), Int32(24))
        o1 = cutlass.select_(odd, Int32(0), Int32(16))
    elif cutlass.const_expr(spec.step == 8 and spec.window == 32):
        j = lane >> Int32(1)
        c_off0_b = ((j + Int32(15)) & Int32(15)) * Int32(4)
        c_off1_b = j * Int32(4)
        o0 = cutlass.select_(odd, Int32(8), Int32(24))
        o1 = cutlass.select_(odd, Int32(0), Int32(16))
    elif cutlass.const_expr(spec.step + spec.window <= 32):
        cw = spec.coarse_words
        stream_bits = 64 * spec.step
        s = (
            Int32(spec.step) * (Int32(2) * lane + Int32(1))
            + Int32(stream_bits - spec.window)
        ) % Int32(stream_bits)
        w0 = s >> Int32(5)
        w1 = w0 + Int32(1)
        if w1 == Int32(cw):
            w1 = Int32(0)
        c_off0_b = w0 * Int32(4)
        c_off1_b = w1 * Int32(4)
        o0 = s & Int32(31)
        o1 = Int32(0)
    else:
        cw = spec.coarse_words
        stream_bits = 64 * spec.step
        s = (
            Int32(spec.step) * (Int32(2) * lane + Int32(1))
            + Int32(stream_bits - spec.window)
        ) % Int32(stream_bits)
        w0 = s >> Int32(5)
        w1 = w0 + Int32(1)
        if w1 >= Int32(cw):
            w1 = w1 - Int32(cw)
        w2 = w0 + Int32(2)
        if w2 >= Int32(cw):
            w2 = w2 - Int32(cw)
        o0 = s & Int32(31)
        o1_raw = o0 + Int32(spec.step)
        cross = o1_raw >= Int32(32)
        o1 = cutlass.select_(cross, o1_raw - Int32(32), o1_raw)
        c_off0_b = w0 * Int32(4)
        c_off1_b = w1 * Int32(4)
        c_off2_b = w2 * Int32(4)
        cross_flag = cross.to(Int32)

    if cutlass.const_expr(spec.interleaved):
        f_off_b = Int32(0)
        fsh_or_flag = (lane & Int32(1)) << Int32(2)
    elif cutlass.const_expr(spec.fine_bits == 0):
        f_off_b = Int32(0)
        fsh_or_flag = Int32(0)
    elif cutlass.const_expr(spec.fine_bits == 1):
        f_off_b = (Int32(spec.coarse_words) + (lane >> Int32(2))) * Int32(4)
        fsh_or_flag = (lane & Int32(3)) << Int32(1)
    elif cutlass.const_expr(spec.fine_bits == 2):
        f_off_b = (Int32(spec.coarse_words) + (lane >> Int32(1))) * Int32(4)
        fsh_or_flag = (lane & Int32(1)) << Int32(2)
    elif cutlass.const_expr(spec.fine_bits == 3):
        pair = lane & Int32(3)
        sub_p = cutlass.select_(pair < Int32(3), pair, Int32(2))
        f_off_b = (
            Int32(spec.coarse_words) + (lane >> Int32(2)) * Int32(3) + sub_p
        ) * Int32(4)
        fsh_or_flag = (pair == Int32(3)).to(Int32)
    else:
        f_off_b = (Int32(spec.coarse_words) + lane) * Int32(4)
        fsh_or_flag = Int32(0)

    return (
        c_off0_b,
        c_off1_b,
        c_off2_b,
        f_off_b,
        o0,
        o1,
        cross_flag,
        fsh_or_flag,
        k0_0,
        k0_1,
        k1_0,
        k1_1,
    )


@cute.jit
def _load_fitq2_tile_words(
    spec: cutlass.Constexpr[Fitq2CodeSpec],
    tile_base: Int32,
    c_off0_b: Int32,
    c_off1_b: Int32,
    c_off2_b: Int32,
    f_off_b: Int32,
):
    """Issue bank-conflict-free Direct-LDS loads for one 16x16 FITQ 2.0 tile."""
    if cutlass.const_expr(spec.interleaved):
        wa = ld_shared_u32(tile_base + c_off0_b)
        wb, fw = ld_shared_v2_u32(tile_base + c_off1_b)
        return wa, wb, Uint32(0), fw
    wa = ld_shared_u32(tile_base + c_off0_b)
    wb = ld_shared_u32(tile_base + c_off1_b)
    wc = (
        ld_shared_u32(tile_base + c_off2_b)
        if cutlass.const_expr(spec.needs_w2)
        else Uint32(0)
    )
    fw = (
        ld_shared_u32(tile_base + f_off_b)
        if cutlass.const_expr(spec.fine_bits > 0)
        else Uint32(0)
    )
    return wa, wb, wc, fw


@dsl_user_op
def _dequant_fitq2_tile_ptx(
    spec: Fitq2CodeSpec,
    wa: Uint32,
    wb: Uint32,
    wc: Uint32,
    fw: Uint32,
    o0: Int32,
    o1: Int32,
    cross_flag: Int32,
    fsh_or_flag: Int32,
    k0_0: Uint32,
    k0_1: Uint32,
    k1_0: Uint32,
    k1_1: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Zero-coarse-SHFL single-block inline-PTX decoder to 4 exact FP16x2 pairs of ``2*q - centre2``."""
    named: list[tuple[str, Any]] = [
        ("wa", Uint32(wa).ir_value(loc=loc, ip=ip)),
        ("wb", Uint32(wb).ir_value(loc=loc, ip=ip)),
        ("k0_0", Uint32(k0_0).ir_value(loc=loc, ip=ip)),
        ("k0_1", Uint32(k0_1).ir_value(loc=loc, ip=ip)),
    ]
    if spec.q3:
        named.append(("k1_0", Uint32(k1_0).ir_value(loc=loc, ip=ip)))
        named.append(("k1_1", Uint32(k1_1).ir_value(loc=loc, ip=ip)))
    if spec.interleaved or (spec.step == 8 and spec.window == 32):
        named.append(("o0", Int32(o0).ir_value(loc=loc, ip=ip)))
        named.append(("o1", Int32(o1).ir_value(loc=loc, ip=ip)))
    elif spec.step + spec.window <= 32:
        named.append(("o0", Int32(o0).ir_value(loc=loc, ip=ip)))
    else:
        named.append(("wc", Uint32(wc).ir_value(loc=loc, ip=ip)))
        named.append(("o0", Int32(o0).ir_value(loc=loc, ip=ip)))
        named.append(("o1", Int32(o1).ir_value(loc=loc, ip=ip)))
        named.append(("cross", Int32(cross_flag).ir_value(loc=loc, ip=ip)))
    if spec.fine_bits > 0:
        named.append(("fw", Uint32(fw).ir_value(loc=loc, ip=ip)))
        if spec.fine_bits in (1, 2, 3):
            named.append(("fsh", Int32(fsh_or_flag).ir_value(loc=loc, ip=ip)))

    ops = {name: f"${4 + i}" for i, (name, _) in enumerate(named)}
    inputs = [val for _, val in named]

    doubled = spec.use_doubled_u8
    doubled_k1 = doubled and spec.scale == 1 and spec.q3
    scaled_k1 = spec.use_scaled_k1
    odd_tail = (not doubled) and ((spec.centre2 & 1) == 1)

    if doubled:
        kexp = 0x64646464
        kneg = _half_const(spec.centre2)
    else:
        kexp = 0x68686868
        kneg = (0xE800 | (spec.centre2 // 2)) * 0x10001

    lines = [
        "{",
        ".reg .b32 x0, x1, hi1, lo1, A, B, t, r, fb, fu, fv, f, p, kexp, kneg, km1;",
        ".reg .pred pflag;",
        f"mov.b32 kexp, {kexp:#x};",
        f"mov.b32 kneg, {kneg:#x};",
    ]
    if odd_tail:
        lines.append("mov.b32 km1, 0xbc00bc00;")

    # 1. Zero-SHFL coarse state extraction from Direct-LDS words.
    if spec.interleaved or (spec.step == 8 and spec.window == 32):
        lines += [
            f"shf.r.wrap.b32 x0, {ops['wb']}, {ops['wa']}, {ops['o0']};",
            f"shf.r.wrap.b32 x1, {ops['wb']}, {ops['wa']}, {ops['o1']};",
        ]
    elif spec.step + spec.window <= 32:
        s0_shr = 32 - spec.window
        s1_shr = 32 - spec.window - spec.step
        wmask = (1 << spec.window) - 1
        lines += [
            f"shf.l.clamp.b32 t, {ops['wb']}, {ops['wa']}, {ops['o0']};",
            f"shr.u32 x0, t, {s0_shr};",
        ]
        if s1_shr > 0:
            lines.append(f"shr.u32 x1, t, {s1_shr};")
            lines.append(f"and.b32 x1, x1, {wmask:#x};")
        else:
            lines.append(f"and.b32 x1, t, {wmask:#x};")
    else:
        lines += [
            f"setp.ne.u32 pflag, {ops['cross']}, 0;",
            f"shf.l.clamp.b32 x0, {ops['wb']}, {ops['wa']}, {ops['o0']};",
            f"selp.b32 hi1, {ops['wb']}, {ops['wa']}, pflag;",
            f"selp.b32 lo1, {ops['wc']}, {ops['wb']}, pflag;",
            f"shf.l.clamp.b32 x1, lo1, hi1, {ops['o1']};",
        ]
        if spec.window < 32:
            wshr = 32 - spec.window
            lines += [
                f"shr.u32 x0, x0, {wshr};",
                f"shr.u32 x1, x1, {wshr};",
            ]

    # 2. Prepare fine bits once for both steps.
    if spec.fine_bits in (1, 2):
        lines.append(f"shr.u32 fb, {ops['fw']}, {ops['fsh']};")
    elif spec.fine_bits == 3:
        lines += [
            f"shfl.sync.bfly.b32 fu, {ops['fw']}, 3, 0x1f, 0xffffffff;",
            f"shfl.sync.bfly.b32 fv, {ops['fw']}, 2, 0x1f, 0xffffffff;",
            f"shfl.sync.bfly.b32 f, {ops['fw']}, 1, 0x1f, 0xffffffff;",
            f"setp.ne.u32 pflag, {ops['fsh']}, 0;",
            "shr.u32 fu, fu, 6; and.b32 fu, fu, 0x03030303;",
            "shr.u32 fv, fv, 4; and.b32 fv, fv, 0x0c0c0c0c;",
            "shr.u32 f, f, 2;   and.b32 f, f, 0x30303030;",
            "or.b32 fu, fu, fv; or.b32 fu, fu, f;",
            f"selp.b32 fb, fu, {ops['fw']}, pflag;",
        ]
    elif spec.fine_bits == 4:
        lines.append(f"mov.b32 fb, {ops['fw']};")

    # 3. Decode step 0 and step 1 sequentially.
    for s in range(2):
        x_op = f"x{s}"
        k0_op = ops[f"k0_{s}"]
        lines += [
            f"mul.lo.u32 A, {x_op}, {k0_op};",
            "shr.u32 t, A, 4;",
            "and.b32 t, t, 0x0f0f0f0f;",
            "mad.lo.u32 r, t, 0xfffffff1, A;",
        ]
        if spec.q3:
            k1_op = ops[f"k1_{s}"]
            lines.append(f"mul.lo.u32 B, {x_op}, {k1_op};")

        if doubled_k1:
            lines.append("and.b32 B, B, 0x1e1e1e1e;")
            if spec.fine_bits == 0:
                lines.append("mad.lo.u32 r, r, 2, B;")
            elif spec.fine_bits == 2 and spec.delta == 4:
                sh_amt = 3 - 2 * s
                lines += [
                    f"shl.b32 f, fb, {sh_amt};",
                    "and.b32 f, f, 0x18181818;",
                    "add.u32 B, B, f;",
                    "mad.lo.u32 r, r, 2, B;",
                ]
            else:
                fmask = 0x01010101 * ((1 << spec.fine_bits) - 1)
                if s == 0:
                    lines.append(f"and.b32 f, fb, {fmask:#x};")
                else:
                    lines += [
                        f"shr.u32 f, fb, {spec.fine_bits};",
                        f"and.b32 f, f, {fmask:#x};",
                    ]
                lines += [
                    f"mad.lo.u32 B, f, {2 * spec.delta}, B;",
                    "mad.lo.u32 r, r, 2, B;",
                ]
        else:
            if scaled_k1:
                smask = 0x0F0F0F0F * spec.scale
                lines += [
                    f"and.b32 B, B, {smask:#x};",
                    f"mad.lo.u32 r, r, {spec.scale}, B;",
                ]
            else:
                if spec.q3:
                    lines += [
                        "and.b32 B, B, 0x0f0f0f0f;",
                        "add.u32 r, r, B;",
                    ]
                if spec.scale != 1:
                    if (spec.scale & (spec.scale - 1)) == 0:
                        lines.append(f"shl.b32 r, r, {spec.scale.bit_length() - 1};")
                    else:
                        lines.append(f"mul.lo.u32 r, r, {spec.scale};")
            if spec.fine_bits > 0:
                if spec.fine_bits == 1 and spec.delta == 8:
                    sh_amt = 3 - s
                    lines += [
                        f"shl.b32 f, fb, {sh_amt};",
                        "and.b32 f, f, 0x08080808;",
                        "add.u32 r, r, f;",
                    ]
                elif spec.fine_bits == 2 and spec.delta == 4:
                    if s == 0:
                        lines += [
                            "shl.b32 f, fb, 2;",
                            "and.b32 f, f, 0x0c0c0c0c;",
                            "add.u32 r, r, f;",
                        ]
                    else:
                        lines += [
                            "and.b32 f, fb, 0x0c0c0c0c;",
                            "add.u32 r, r, f;",
                        ]
                else:
                    fmask = 0x01010101 * ((1 << spec.fine_bits) - 1)
                    if s == 0:
                        lines.append(f"and.b32 f, fb, {fmask:#x};")
                    else:
                        lines += [
                            f"shr.u32 f, fb, {spec.fine_bits};",
                            f"and.b32 f, f, {fmask:#x};",
                        ]
                    if spec.delta == 1:
                        lines.append("add.u32 r, r, f;")
                    else:
                        lines.append(f"mad.lo.u32 r, f, {spec.delta}, r;")
            if doubled:
                lines.append("shl.b32 r, r, 1;")

        for pair, selector in enumerate((0x4140, 0x4342)):
            dst = 2 * s + pair
            lines += [
                f"prmt.b32 p, r, kexp, {selector:#x};",
                f"add.rn.f16x2 ${dst}, p, kneg;",
            ]
            if odd_tail:
                lines.append(f"add.rn.f16x2 ${dst}, ${dst}, km1;")

    lines.append("}")
    constraints = "=&r,=&r,=&r,=&r," + ",".join(["r"] * len(inputs))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        inputs,
        "\n".join(lines),
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


# ---------------------------------------------------------------------------
# Flat 128-thread warp-uniform coalesced B-slab helpers (K128 N64/N32 & K64 N128)
# ---------------------------------------------------------------------------


@cute.jit
def _precompute_b_flat128(
    spec: cutlass.Constexpr[Fitq2CodeSpec],
    k_slices: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    b_k16_stride_u32: Int64,
    tid: Int32,
):
    """Hoist per-pass 64-bit byte offsets once outside the K-loop (zero K-loop divisions)."""
    chunks_per_k16 = (tile_n // 16) * (spec.tile_u32 // 4)
    total_chunks = k_slices * chunks_per_k16
    full_passes = total_chunks // 128
    rem = total_chunks % 128
    is_pow2_c = (chunks_per_k16 & (chunks_per_k16 - 1)) == 0
    c_shift = chunks_per_k16.bit_length() - 1
    c_mask = chunks_per_k16 - 1

    offs = []
    for p in cutlass.range_constexpr(full_passes):
        if cutlass.const_expr(p > 0 and (128 % chunks_per_k16 == 0)):
            offs.append(offs[0] + Int64(p * (128 // chunks_per_k16) * 4) * b_k16_stride_u32)
        else:
            chunk = tid + Int32(p * 128)
            if cutlass.const_expr(is_pow2_c):
                k16 = chunk >> Int32(c_shift)
                in_k16 = chunk & Int32(c_mask)
            else:
                k16 = chunk // Int32(chunks_per_k16)
                in_k16 = chunk - k16 * Int32(chunks_per_k16)
            offs.append((Int64(k16) * b_k16_stride_u32 + Int64(in_k16 * 4)) * Int64(4))

    off_rem = Int64(0)
    if cutlass.const_expr(rem > 0):
        safe_t = cutlass.select_(tid < Int32(rem), tid, Int32(0))
        chunk_r = Int32(full_passes * 128) + safe_t
        if cutlass.const_expr(is_pow2_c):
            k16_r = chunk_r >> Int32(c_shift)
            in_k16_r = chunk_r & Int32(c_mask)
        else:
            k16_r = chunk_r // Int32(chunks_per_k16)
            in_k16_r = chunk_r - k16_r * Int32(chunks_per_k16)
        off_rem = (Int64(k16_r) * b_k16_stride_u32 + Int64(in_k16_r * 4)) * Int64(4)

    return offs, off_rem


@cute.jit
def _fetch_b_flat128(
    spec: cutlass.Constexpr[Fitq2CodeSpec],
    k_slices: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    b_stage_base: Int32,
    b_slab_addr: Int64,
    offs,
    off_rem: Int64,
    tid: Int32,
    b_l2_policy: Uint64,
):
    """Issue warp-uniform coalesced 16B ``cp.async.cg`` loads for one B slab."""
    chunks_per_k16 = (tile_n // 16) * (spec.tile_u32 // 4)
    total_chunks = k_slices * chunks_per_k16
    full_passes = total_chunks // 128
    rem = total_chunks % 128
    dst0 = b_stage_base + tid * Int32(16)
    for p in cutlass.range_constexpr(full_passes):
        _cp_async4_l2hint(dst0 + Int32(p * 2048), b_slab_addr + offs[p], b_l2_policy)
    if cutlass.const_expr(rem > 0):
        if cutlass.const_expr((rem % 32) == 0):
            if tid < Int32(rem):
                _cp_async4_l2hint(
                    dst0 + Int32(full_passes * 2048),
                    b_slab_addr + off_rem,
                    b_l2_policy,
                )
        else:
            _cp_async4_pred_l2hint(
                dst0 + Int32(full_passes * 2048),
                b_slab_addr + off_rem,
                (tid < Int32(rem)).to(Int32),
                b_l2_policy,
            )


# ---------------------------------------------------------------------------
# Exact 2-chain slab consumers: 2wN x 2wK K128 (N32/N64) & 4wN x 1wK K64 g2 (N128)
# ---------------------------------------------------------------------------


@cute.jit
def _consume_slab_fitq2_k128_2w(
    spec: cutlass.Constexpr[Fitq2CodeSpec],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    b_stage_base: Int32,
    a_rd_stage0: Int32,
    a_rd_stage1: Int32,
    a_sub_stride: Int32,
    w_n: Int32,
    w_k: Int32,
    c_off0_b: Int32,
    c_off1_b: Int32,
    c_off2_b: Int32,
    f_off_b: Int32,
    o0: Int32,
    o1: Int32,
    cross_flag: Int32,
    fsh_or_flag: Int32,
    k0_0: Uint32,
    k0_1: Uint32,
    k1_0: Uint32,
    k1_1: Uint32,
    acc,
):
    """2wN x 2wK K128 slab consumer (1..8 rows, exact 2-chain order matching tile_k=64).

    - ``w_k == 0`` accumulates chain 0 (k16 slices 0, 1, 4, 5).
    - ``w_k == 1`` accumulates chain 1 (k16 slices 2, 3, 6, 7).
    - Halves ``ldmatrix`` count for N64 (``n_frags = 2``, 4 LDSMs per 8 HMMAs) and
      continuously overlaps ``LDS`` + ``LDSM`` with decode + ``HMMA`` across every step.
    """
    cta_n_blocks = tile_n // 16
    tile_bytes = 4 * spec.tile_u32
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = (
        b_stage_base
        + w_k * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )

    a0_cur, a1_cur = ldmatrix_m8n8x2_b16(a_rd_stage0)
    wa_cur, wb_cur, wc_cur, fw_cur = _load_fitq2_tile_words(
        spec, b_warp_base, c_off0_b, c_off1_b, c_off2_b, f_off_b
    )

    # 4 k-steps per K128 slab: (sub=0,kk=0), (0,1), (1,0), (1,1) -> slice offsets 0, 1, 4, 5
    for step in cutlass.range_constexpr(4):
        sub = step >> 1
        kk = step & 1
        b_sub_base = b_warp_base + Int32((sub * 4 + kk) * k16_bytes)

        if cutlass.const_expr(n_frags == 2):
            # Prefetch jj=1 B words before decoding jj=0; reuse a0_cur, a1_cur across both!
            wa_1, wb_1, wc_1, fw_1 = _load_fitq2_tile_words(
                spec, b_sub_base + Int32(tile_bytes),
                c_off0_b, c_off1_b, c_off2_b, f_off_b,
            )
            p0, p1, p2, p3 = _dequant_fitq2_tile_ptx(
                spec, wa_cur, wb_cur, wc_cur, fw_cur,
                o0, o1, cross_flag, fsh_or_flag,
                k0_0, k0_1, k1_0, k1_1,
            )
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc[0][0], acc[1][0], acc[2][0], acc[3][0],
                p0, p2, p1, p3, a0_cur, a1_cur,
            )
            acc[0][0], acc[1][0], acc[2][0], acc[3][0] = d0, d1, d2, d3

            # Prefetch next step's (a0, a1) + jj=0 B words before decoding jj=1!
            if cutlass.const_expr(step + 1 < 4):
                ns = (step + 1) >> 1
                nk = (step + 1) & 1
                a_nxt_addr = (a_rd_stage0 if cutlass.const_expr(nk == 0) else a_rd_stage1) + (
                    Int32(0) if cutlass.const_expr(ns == 0) else a_sub_stride
                )
                a0_nxt, a1_nxt = ldmatrix_m8n8x2_b16(a_nxt_addr)
                wa_nxt, wb_nxt, wc_nxt, fw_nxt = _load_fitq2_tile_words(
                    spec, b_warp_base + Int32((ns * 4 + nk) * k16_bytes),
                    c_off0_b, c_off1_b, c_off2_b, f_off_b,
                )

            p0, p1, p2, p3 = _dequant_fitq2_tile_ptx(
                spec, wa_1, wb_1, wc_1, fw_1,
                o0, o1, cross_flag, fsh_or_flag,
                k0_0, k0_1, k1_0, k1_1,
            )
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc[4][0], acc[5][0], acc[6][0], acc[7][0],
                p0, p2, p1, p3, a0_cur, a1_cur,
            )
            acc[4][0], acc[5][0], acc[6][0], acc[7][0] = d0, d1, d2, d3

            if cutlass.const_expr(step + 1 < 4):
                a0_cur, a1_cur = a0_nxt, a1_nxt
                wa_cur, wb_cur, wc_cur, fw_cur = wa_nxt, wb_nxt, wc_nxt, fw_nxt
        else:
            p0, p1, p2, p3 = _dequant_fitq2_tile_ptx(
                spec, wa_cur, wb_cur, wc_cur, fw_cur,
                o0, o1, cross_flag, fsh_or_flag,
                k0_0, k0_1, k1_0, k1_1,
            )
            if cutlass.const_expr(step + 1 < 4):
                ns = (step + 1) >> 1
                nk = (step + 1) & 1
                a_nxt_addr = (a_rd_stage0 if cutlass.const_expr(nk == 0) else a_rd_stage1) + (
                    Int32(0) if cutlass.const_expr(ns == 0) else a_sub_stride
                )
                a0_nxt, a1_nxt = ldmatrix_m8n8x2_b16(a_nxt_addr)
                wa_nxt, wb_nxt, wc_nxt, fw_nxt = _load_fitq2_tile_words(
                    spec, b_warp_base + Int32((ns * 4 + nk) * k16_bytes),
                    c_off0_b, c_off1_b, c_off2_b, f_off_b,
                )
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc[0][0], acc[1][0], acc[2][0], acc[3][0],
                p0, p2, p1, p3, a0_cur, a1_cur,
            )
            acc[0][0], acc[1][0], acc[2][0], acc[3][0] = d0, d1, d2, d3
            if cutlass.const_expr(step + 1 < 4):
                a0_cur, a1_cur = a0_nxt, a1_nxt
                wa_cur, wb_cur, wc_cur, fw_cur = wa_nxt, wb_nxt, wc_nxt, fw_nxt


@cute.jit
def _consume_slab_fitq2_k64_g2(
    spec: cutlass.Constexpr[Fitq2CodeSpec],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    b_stage_base: Int32,
    a0_rd_cur: Int32,
    a1_rd_cur: Int32,
    w_n: Int32,
    c_off0_b: Int32,
    c_off1_b: Int32,
    c_off2_b: Int32,
    f_off_b: Int32,
    o0: Int32,
    o1: Int32,
    cross_flag: Int32,
    fsh_or_flag: Int32,
    k0_0: Uint32,
    k0_1: Uint32,
    k1_0: Uint32,
    k1_1: Uint32,
    acc0_g0,
    acc1_g0,
    acc0_g1,
    acc1_g1,
):
    """2-group register B-reuse K64 slab consumer (9..16 rows), exact 2-chain."""
    cta_n_blocks = tile_n // 16
    tile_bytes = 4 * spec.tile_u32
    k16_bytes = cta_n_blocks * tile_bytes
    b_warp_base = b_stage_base + w_n * Int32(n_frags * tile_bytes)

    g0_a0, g0_a1 = ldmatrix_m8n8x2_b16(a0_rd_cur)
    g1_a0, g1_a1 = ldmatrix_m8n8x2_b16(a1_rd_cur)
    wa_cur, wb_cur, wc_cur, fw_cur = [], [], [], []
    for jj in cutlass.range_constexpr(n_frags):
        a_j, b_j, c_j, f_j = _load_fitq2_tile_words(
            spec, b_warp_base + Int32(jj * tile_bytes), c_off0_b, c_off1_b, c_off2_b, f_off_b
        )
        wa_cur.append(a_j)
        wb_cur.append(b_j)
        wc_cur.append(c_j)
        fw_cur.append(f_j)

    for kk in cutlass.range_constexpr(4):
        acc_g0 = acc0_g0 if cutlass.const_expr(kk < 2) else acc1_g0
        acc_g1 = acc0_g1 if cutlass.const_expr(kk < 2) else acc1_g1
        p0_0, p1_0, p2_0, p3_0 = _dequant_fitq2_tile_ptx(
            spec, wa_cur[0], wb_cur[0], wc_cur[0], fw_cur[0],
            o0, o1, cross_flag, fsh_or_flag,
            k0_0, k0_1, k1_0, k1_1,
        )
        if cutlass.const_expr(kk + 1 < 4):
            g0_a0_n, g0_a1_n = ldmatrix_m8n8x2_b16(a0_rd_cur ^ Int32((kk + 1) * 32))
            g1_a0_n, g1_a1_n = ldmatrix_m8n8x2_b16(a1_rd_cur ^ Int32((kk + 1) * 32))
            nxt_b_base = b_warp_base + Int32((kk + 1) * k16_bytes)
            wa_nxt, wb_nxt, wc_nxt, fw_nxt = [], [], [], []
            for jj in cutlass.range_constexpr(n_frags):
                a_j, b_j, c_j, f_j = _load_fitq2_tile_words(
                    spec, nxt_b_base + Int32(jj * tile_bytes),
                    c_off0_b, c_off1_b, c_off2_b, f_off_b,
                )
                wa_nxt.append(a_j)
                wb_nxt.append(b_j)
                wc_nxt.append(c_j)
                fw_nxt.append(f_j)

        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc_g0[0][0], acc_g0[1][0], acc_g0[2][0], acc_g0[3][0],
            p0_0, p2_0, p1_0, p3_0, g0_a0, g0_a1,
        )
        acc_g0[0][0], acc_g0[1][0], acc_g0[2][0], acc_g0[3][0] = d0, d1, d2, d3
        e0, e1, e2, e3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc_g1[0][0], acc_g1[1][0], acc_g1[2][0], acc_g1[3][0],
            p0_0, p2_0, p1_0, p3_0, g1_a0, g1_a1,
        )
        acc_g1[0][0], acc_g1[1][0], acc_g1[2][0], acc_g1[3][0] = e0, e1, e2, e3

        for jj in cutlass.range_constexpr(1, n_frags):
            p0, p1, p2, p3 = _dequant_fitq2_tile_ptx(
                spec, wa_cur[jj], wb_cur[jj], wc_cur[jj], fw_cur[jj],
                o0, o1, cross_flag, fsh_or_flag,
                k0_0, k0_1, k1_0, k1_1,
            )
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc_g0[jj * 4 + 0][0], acc_g0[jj * 4 + 1][0],
                acc_g0[jj * 4 + 2][0], acc_g0[jj * 4 + 3][0],
                p0, p2, p1, p3, g0_a0, g0_a1,
            )
            acc_g0[jj * 4 + 0][0] = d0
            acc_g0[jj * 4 + 1][0] = d1
            acc_g0[jj * 4 + 2][0] = d2
            acc_g0[jj * 4 + 3][0] = d3
            e0, e1, e2, e3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc_g1[jj * 4 + 0][0], acc_g1[jj * 4 + 1][0],
                acc_g1[jj * 4 + 2][0], acc_g1[jj * 4 + 3][0],
                p0, p2, p1, p3, g1_a0, g1_a1,
            )
            acc_g1[jj * 4 + 0][0] = e0
            acc_g1[jj * 4 + 1][0] = e1
            acc_g1[jj * 4 + 2][0] = e2
            acc_g1[jj * 4 + 3][0] = e3

        if cutlass.const_expr(kk + 1 < 4):
            g0_a0, g0_a1 = g0_a0_n, g0_a1_n
            g1_a0, g1_a1 = g1_a0_n, g1_a1_n
            wa_cur, wb_cur, wc_cur, fw_cur = wa_nxt, wb_nxt, wc_nxt, fw_nxt


# ---------------------------------------------------------------------------
# Persistent SM120 FITQ 2.0 Routed Decode Kernel (v7)
# ---------------------------------------------------------------------------


class W4A16MixedTrellisFitq2SM120Decode(W4A16MixedTrellisKernel):
    """SM120 persistent FITQ 2.0 routed decode (2wN x 2wK K128 N64/N32 + K64 N128 g2)."""

    KERNEL_VERSION = 7

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        tier0_key: int,
        tier1_key: int,
        descriptor_bits: int = 9,
        live_rows: bool = False,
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
        act = str(self.driver.activation).strip().lower()
        spec0 = fitq2_code_spec_from_key(tier0_key)
        spec1 = fitq2_code_spec_from_key(tier1_key)
        total_experts = int(self.tier0.num_experts) + int(self.tier1.num_experts)
        if (
            self.tier0.trellis_codebook != FITQ
            or self.tier1.trellis_codebook != FITQ
            or int(self.fitq_srow_bytes) != 4
            or spec0 is None
            or spec1 is None
            or self.compact_weights
            or not self.driver.activation_is_gated
            or act not in SM120_FITQ2_DECODE_SUPPORTED_ACTIVATIONS
            or int(self.hidden_size) < 128
            or int(self.hidden_size) % 128 != 0
            or int(self.intermediate_size) < 128
            or int(self.intermediate_size) % 128 != 0
            or not (1 <= int(self.top_k) <= 32)
            or not (1 <= int(self.size_m) <= 128)
            or total_experts > 2048
            or int(self.driver.moe_block_size) != 8
            or int(self.driver.fc2.moe_block_size) != 8
            or int(self.driver.fc2.schedule_route_block_factor) != 1
            or self.driver.direct_topk_routes
            or self.driver.fused_input_rotation
            or self.driver.broadcast_suh
            or self.driver.coupled_hadamard
            or self.driver.rotation_input_dtype != "bf16"
            or int(self.driver.fc1.tile_k) != 64
            or int(self.driver.fc2.tile_k) != 64
        ):
            raise ValueError(
                "W4A16MixedTrellisFitq2SM120Decode requires SM120 FITQ 2.0 (srow=4) "
                "non-compact m8 K64 gated decode geometry (128-aligned H/I, m in 1..128)"
            )

        ovr = _SM120_FITQ2_DECODE_OVERRIDE.get() or {}
        self.spec0 = spec0
        self.spec1 = spec1
        self.tier0_key = int(tier0_key)
        self.tier1_key = int(tier1_key)
        self.live_rows = bool(live_rows)

        # Three static geometry regimes (zero live request quantities in compile keys):
        # 1. cap == 1: 128t x 4 CTAs/SM, 256B 1-row A-slabs, K128 N32/N64 (4 pow2 stages).
        # 2. Small-I L2-hot (I <= 512, cap < 128): bm8, single K128 N64 GEMM + A-pin + chunks.
        # 3. Large-I / high-cap DRAM-bound (I >= 1024 or cap >= 128): bm16, K128 N64 + K64 N128 g2.
        self.is_cap1 = int(self.size_m) == 1 and int(self.top_k) <= 8
        default_small_i = (
            self.is_cap1
            or (int(self.intermediate_size) <= 512 and int(self.size_m) < 128)
        )
        self.small_i_mode = bool(ovr.get("small_i_mode", default_small_i))
        if self.small_i_mode:
            default_bm = 8
            default_n128 = False
            default_lpt = False
        else:
            default_bm = 8 if int(self.size_m) * int(self.top_k) <= 8 else 16
            default_n128 = int(self.size_m) > 1 or int(self.top_k) > 16
            default_lpt = True

        self.block_m = int(ovr.get("block_m", default_bm))
        if self.block_m not in (8, 16):
            raise ValueError(f"block_m must be 8 or 16, got {self.block_m}")
        self.has_n128 = bool(ovr.get("has_n128", default_n128))
        self.enable_n32 = bool(ovr.get("enable_n32", self.is_cap1))
        self.lpt_order = bool(ovr.get("lpt_order", default_lpt))
        self.enable_chunks = bool(ovr.get("enable_chunks", not self.is_cap1))
        self.fc2_chunk_3q = bool(ovr.get("fc2_chunk_3q", True))

        self.fc1_split_k = 1
        self.fc1_tile_n = 128 if self.has_n128 else 64
        self.fc2_tile_n = 128 if self.has_n128 else 64
        self.a_k128_bytes = _A_K128_M1_BYTES if self.is_cap1 else _A_K128_SLAB_BYTES

        # Pin all FC2 K128 A-slabs in SMEM whenever I <= 512 and cap > 1 (4 KiB I=256, 8 KiB I=512).
        self.a_pin_slots_k128 = (
            int(self.intermediate_size) // 128
            if ((not self.is_cap1) and int(self.intermediate_size) <= 512)
            else 0
        )

        # Strict SM120 4-CTA/SM ring budget: user SMEM <= 23,552 B (total <= 24,576 B = 24 KiB).
        # Prefer pow2 stages = 4 when it fits (clean `& 3` wrap, matching base).
        min_epi = 1536 if self.has_n128 else 1024
        max_ring_compact = _SM120_4CTA_USER_SMEM_MAX - min_epi - 128  # 21,888 (N128) or 22,400
        max_ring_fast = _SM120_4CTA_USER_SMEM_MAX - 2048 - 128        # 21,376
        align128 = lambda n: ((n + 127) // 128) * 128

        def _auto_g2(sp: Fitq2CodeSpec) -> int:
            bb = _b_k64_stage_bytes(128, sp)
            for st in (4, 3, 2):
                if align128(st * bb) + st * (2 * _A_K64_SLAB_BYTES) <= max_ring_compact:
                    return st
            return 2

        def _auto_k128_n64(sp: Fitq2CodeSpec) -> tuple[int, bool]:
            bb = _b_k128_stage_bytes(64, sp)
            if self.a_pin_slots_k128 > 0:
                for st in (4, 3):
                    a_sl = max(st, self.a_pin_slots_k128)
                    if align128(st * bb) + a_sl * self.a_k128_bytes <= max_ring_compact:
                        return st, True
            for st in (4, 3, 2):
                if align128(st * bb) + st * self.a_k128_bytes <= max_ring_compact:
                    return st, False
            return 2, False

        def _auto_k128_n32(sp: Fitq2CodeSpec) -> int:
            bb = _b_k128_stage_bytes(32, sp)
            for st in (4, 3, 2):
                if align128(st * bb) + st * self.a_k128_bytes <= max_ring_fast:
                    return st
            return 2

        st_n64_0, pin_0 = _auto_k128_n64(spec0)
        st_n64_1, pin_1 = _auto_k128_n64(spec1)
        self.stages_g2_0 = int(ovr.get("stages_g2_0", _auto_g2(spec0)))
        self.stages_g2_1 = int(ovr.get("stages_g2_1", _auto_g2(spec1)))
        self.stages_n64_0 = int(ovr.get("stages_n64_0", st_n64_0))
        self.stages_n64_1 = int(ovr.get("stages_n64_1", st_n64_1))
        self.pin_a_0 = bool(ovr.get("pin_a_0", pin_0))
        self.pin_a_1 = bool(ovr.get("pin_a_1", pin_1))
        self.stages_n32_0 = int(ovr.get("stages_n32_0", _auto_k128_n32(spec0)))
        self.stages_n32_1 = int(ovr.get("stages_n32_1", _auto_k128_n32(spec1)))

        self.ctas_per_sm = int(ovr.get("ctas_per_sm", 4))
        rot_nblk = int(self.hidden_size) // 128
        default_rot_splits = max(1, min((rot_nblk + 3) // 4, 4))
        self.rot_splits = int(ovr.get("rot_splits", default_rot_splits))
        self.wait_nanosleep = int(ovr.get("wait_nanosleep", 0))

        (
            self.epi_off,
            self.zero16_off,
            self.ctrl_off,
            self.compact_fold,
            self.smem_words,
        ) = _smem_layout_fitq2(
            self.spec0,
            self.spec1,
            self.stages_g2_0,
            self.stages_g2_1,
            self.stages_n64_0,
            self.stages_n64_1,
            self.pin_a_0,
            self.pin_a_1,
            self.stages_n32_0,
            self.stages_n32_1,
            self.a_k128_bytes,
            self.a_pin_slots_k128,
            self.has_n128,
            self.enable_n32,
            self.block_m,
        )
        # True SM120 occupancy accounting: 99 KiB (101,376 B) / SM, 1024 B granularity + 1024 B static.
        smem_alloc_bytes = ((self.smem_words * 4 + 1024 + 1023) // 1024) * 1024
        max_fit = max(1, 101376 // smem_alloc_bytes)
        if self.ctas_per_sm > max_fit:
            self.ctas_per_sm = max_fit
        self.persistent_ctas_per_sm = self.ctas_per_sm
        self.cta_threads = 128
        self.shared_words = self.smem_words

        (
            self.ws_state_off,
            self.bm_meta_off,
            self.bm_routes_off,
            self.fc2_scratch_min_bytes,
        ) = _compute_fitq2_fc2_scratch_layout(
            size_m=self.size_m,
            top_k=self.top_k,
            block_m=self.block_m,
        )

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "fitq2_sm120_decode",
                self.KERNEL_VERSION,
                self.spec0,
                self.spec1,
                self.live_rows,
                self.is_cap1,
                self.small_i_mode,
                self.block_m,
                self.has_n128,
                self.enable_n32,
                self.lpt_order,
                self.enable_chunks,
                self.fc2_chunk_3q,
                self.a_k128_bytes,
                self.a_pin_slots_k128,
                self.stages_g2_0,
                self.stages_g2_1,
                self.stages_n64_0,
                self.stages_n64_1,
                self.pin_a_0,
                self.pin_a_1,
                self.stages_n32_0,
                self.stages_n32_1,
                self.compact_fold,
                self.persistent_ctas_per_sm,
                self.rot_splits,
                self.wait_nanosleep,
                self.fc2_scratch_min_bytes,
            ),
        )

    # ------------------------------------------------------------------
    # Disjoint-SMEM epilogues (2wN x 2wK K128 & 4wN x 1wK K64 g2)
    # ------------------------------------------------------------------

    @cute.jit
    def _epilogue_2w_fitq2(
        self,
        tile_n: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc,
        unit_f32: cutlass.Float32,
        row_scales_addr: Int64,
        out_col_base: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        w_n: Int32,
        w_k: Int32,
        lane: Int32,
    ):
        """Disjoint-SMEM 2-chain fold + vectorized FP16 store for ``2wN x 2wK`` N32/N64."""
        fold_base = smem_base + Int32(self.epi_off)
        row0 = (lane & Int32(3)) << Int32(1)
        row1 = row0 + Int32(1)
        col_lo0 = lane >> Int32(2)
        col_hi0 = col_lo0 + Int32(8)

        if cutlass.const_expr(tile_n == 32):
            base = fold_base + w_n * Int32(512)
            if w_k != Int32(0):
                st_shared_v4_f32(
                    base + lane * Int32(16),
                    acc[0][0], acc[1][0], acc[2][0], acc[3][0],
                )
            cute.arch.sync_threads()
            if w_k == Int32(0):
                f0, f1, f2, f3 = ld_shared_v4_f32(base + lane * Int32(16))
                cute.arch.sync_warp()
                tc = w_n * Int32(16) + col_lo0
                sc_lo = ld_global_nc_f32(row_scales_addr + Int64(tc) * Int64(4)) * unit_f32
                sc_hi = ld_global_nc_f32(row_scales_addr + Int64(tc + Int32(8)) * Int64(4)) * unit_f32
                st_shared_f16_from_f32(base + (row0 * Int32(24) + col_lo0) * Int32(2), (acc[0][0] + f0) * sc_lo)
                st_shared_f16_from_f32(base + (row1 * Int32(24) + col_lo0) * Int32(2), (acc[1][0] + f1) * sc_lo)
                st_shared_f16_from_f32(base + (row0 * Int32(24) + col_hi0) * Int32(2), (acc[2][0] + f2) * sc_hi)
                st_shared_f16_from_f32(base + (row1 * Int32(24) + col_hi0) * Int32(2), (acc[3][0] + f3) * sc_hi)
                cute.arch.sync_warp()
                row = lane >> Int32(1)
                c8 = lane & Int32(1)
                route_idx = cute.arch.shuffle_sync(route_lane, row)
                if lane < Int32(16) and row < valid_rows:
                    q0, q1, q2, q3 = ld_shared_v4_u32(base + row * Int32(48) + c8 * Int32(16))
                    out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                        out_col_base + w_n * Int32(16) + c8 * Int32(8)
                    )
                    st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
        elif cutlass.const_expr(not self.compact_fold):
            # Fast single-sync 2048 B disjoint fold (each w_n owns its own 1024 B half).
            half_base = fold_base + w_n * Int32(1024)
            if w_k != Int32(0):
                st_shared_v4_f32(
                    half_base + lane * Int32(16),
                    acc[0][0], acc[1][0], acc[2][0], acc[3][0],
                )
                st_shared_v4_f32(
                    half_base + Int32(512) + lane * Int32(16),
                    acc[4][0], acc[5][0], acc[6][0], acc[7][0],
                )
            cute.arch.sync_threads()
            if w_k == Int32(0):
                f0_0, f0_1, f0_2, f0_3 = ld_shared_v4_f32(half_base + lane * Int32(16))
                f1_0, f1_1, f1_2, f1_3 = ld_shared_v4_f32(half_base + Int32(512) + lane * Int32(16))
                cute.arch.sync_warp()

                col_lo1 = col_lo0 + Int32(16)
                col_hi1 = col_lo0 + Int32(24)
                tc0 = w_n * Int32(32) + col_lo0
                sc_lo0 = ld_global_nc_f32(row_scales_addr + Int64(tc0) * Int64(4)) * unit_f32
                sc_hi0 = ld_global_nc_f32(row_scales_addr + Int64(tc0 + Int32(8)) * Int64(4)) * unit_f32
                sc_lo1 = ld_global_nc_f32(row_scales_addr + Int64(tc0 + Int32(16)) * Int64(4)) * unit_f32
                sc_hi1 = ld_global_nc_f32(row_scales_addr + Int64(tc0 + Int32(24)) * Int64(4)) * unit_f32

                st_shared_f16_from_f32(half_base + (row0 * Int32(40) + col_lo0) * Int32(2), (acc[0][0] + f0_0) * sc_lo0)
                st_shared_f16_from_f32(half_base + (row1 * Int32(40) + col_lo0) * Int32(2), (acc[1][0] + f0_1) * sc_lo0)
                st_shared_f16_from_f32(half_base + (row0 * Int32(40) + col_hi0) * Int32(2), (acc[2][0] + f0_2) * sc_hi0)
                st_shared_f16_from_f32(half_base + (row1 * Int32(40) + col_hi0) * Int32(2), (acc[3][0] + f0_3) * sc_hi0)
                st_shared_f16_from_f32(half_base + (row0 * Int32(40) + col_lo1) * Int32(2), (acc[4][0] + f1_0) * sc_lo1)
                st_shared_f16_from_f32(half_base + (row1 * Int32(40) + col_lo1) * Int32(2), (acc[5][0] + f1_1) * sc_lo1)
                st_shared_f16_from_f32(half_base + (row0 * Int32(40) + col_hi1) * Int32(2), (acc[6][0] + f1_2) * sc_hi1)
                st_shared_f16_from_f32(half_base + (row1 * Int32(40) + col_hi1) * Int32(2), (acc[7][0] + f1_3) * sc_hi1)
                cute.arch.sync_warp()

                row = lane >> Int32(2)
                c8 = lane & Int32(3)
                route_idx = cute.arch.shuffle_sync(route_lane, row)
                if row < valid_rows:
                    q0, q1, q2, q3 = ld_shared_v4_u32(half_base + row * Int32(80) + c8 * Int32(16))
                    out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                        out_col_base + w_n * Int32(32) + c8 * Int32(8)
                    )
                    st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
        else:
            # Compact 1024 B disjoint fold (each w_n strictly owns 512 B: 0..511 and 512..1023).
            base = fold_base + w_n * Int32(512)
            for jj in cutlass.range_constexpr(2):
                if w_k != Int32(0):
                    st_shared_v4_f32(
                        base + lane * Int32(16),
                        acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    )
                cute.arch.sync_threads()
                if w_k == Int32(0):
                    f0, f1, f2, f3 = ld_shared_v4_f32(base + lane * Int32(16))
                    cute.arch.sync_warp()
                    tc = w_n * Int32(32) + Int32(jj * 16) + col_lo0
                    sc_lo = ld_global_nc_f32(row_scales_addr + Int64(tc) * Int64(4)) * unit_f32
                    sc_hi = ld_global_nc_f32(row_scales_addr + Int64(tc + Int32(8)) * Int64(4)) * unit_f32
                    st_shared_f16_from_f32(base + (row0 * Int32(24) + col_lo0) * Int32(2), (acc[jj * 4 + 0][0] + f0) * sc_lo)
                    st_shared_f16_from_f32(base + (row1 * Int32(24) + col_lo0) * Int32(2), (acc[jj * 4 + 1][0] + f1) * sc_lo)
                    st_shared_f16_from_f32(base + (row0 * Int32(24) + col_hi0) * Int32(2), (acc[jj * 4 + 2][0] + f2) * sc_hi)
                    st_shared_f16_from_f32(base + (row1 * Int32(24) + col_hi0) * Int32(2), (acc[jj * 4 + 3][0] + f3) * sc_hi)
                    cute.arch.sync_warp()
                    row = lane >> Int32(1)
                    c8 = lane & Int32(1)
                    route_idx = cute.arch.shuffle_sync(route_lane, row)
                    if lane < Int32(16) and row < valid_rows:
                        q0, q1, q2, q3 = ld_shared_v4_u32(base + row * Int32(48) + c8 * Int32(16))
                        out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                            out_col_base + w_n * Int32(32) + Int32(jj * 16) + c8 * Int32(8)
                        )
                        st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
                if cutlass.const_expr(jj == 0):
                    cute.arch.sync_threads()

    @cute.jit
    def _epilogue_4warp_g2(
        self,
        row_base: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc0,
        acc1,
        sc_lo0: cutlass.Float32,
        sc_hi0: cutlass.Float32,
        sc_lo1: cutlass.Float32,
        sc_hi1: cutlass.Float32,
        out_col_base: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        w_n: Int32,
        lane: Int32,
    ):
        """Zero-sync_threads 4-warp parallel N128 epilogue in 1536 B (4 warps x 384 B)."""
        half_out_base = smem_base + Int32(self.epi_off) + w_n * Int32(384)
        row0 = (lane & Int32(3)) << Int32(1)
        row1 = row0 + Int32(1)
        col_lo0 = lane >> Int32(2)
        col_hi0 = col_lo0 + Int32(8)
        row = lane >> Int32(1)
        c8 = lane & Int32(1)
        route_idx = cute.arch.shuffle_sync(route_lane, row + Int32(row_base))

        # Half 0 (cols 0..15)
        st_shared_f16_from_f32(half_out_base + (row0 * Int32(24) + col_lo0) * Int32(2), (acc0[0][0] + acc1[0][0]) * sc_lo0)
        st_shared_f16_from_f32(half_out_base + (row1 * Int32(24) + col_lo0) * Int32(2), (acc0[1][0] + acc1[1][0]) * sc_lo0)
        st_shared_f16_from_f32(half_out_base + (row0 * Int32(24) + col_hi0) * Int32(2), (acc0[2][0] + acc1[2][0]) * sc_hi0)
        st_shared_f16_from_f32(half_out_base + (row1 * Int32(24) + col_hi0) * Int32(2), (acc0[3][0] + acc1[3][0]) * sc_hi0)
        cute.arch.sync_warp()
        if lane < Int32(16) and row + Int32(row_base) < valid_rows:
            q0, q1, q2, q3 = ld_shared_v4_u32(half_out_base + row * Int32(48) + c8 * Int32(16))
            out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                out_col_base + w_n * Int32(32) + c8 * Int32(8)
            )
            st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)
        cute.arch.sync_warp()

        # Half 1 (cols 16..31)
        st_shared_f16_from_f32(half_out_base + (row0 * Int32(24) + col_lo0) * Int32(2), (acc0[4][0] + acc1[4][0]) * sc_lo1)
        st_shared_f16_from_f32(half_out_base + (row1 * Int32(24) + col_lo0) * Int32(2), (acc0[5][0] + acc1[5][0]) * sc_lo1)
        st_shared_f16_from_f32(half_out_base + (row0 * Int32(24) + col_hi0) * Int32(2), (acc0[6][0] + acc1[6][0]) * sc_hi1)
        st_shared_f16_from_f32(half_out_base + (row1 * Int32(24) + col_hi0) * Int32(2), (acc0[7][0] + acc1[7][0]) * sc_hi1)
        cute.arch.sync_warp()
        if lane < Int32(16) and row + Int32(row_base) < valid_rows:
            q0, q1, q2, q3 = ld_shared_v4_u32(half_out_base + row * Int32(48) + c8 * Int32(16))
            out_elem = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                out_col_base + w_n * Int32(32) + Int32(16) + c8 * Int32(8)
            )
            st_global_v4_u32(c_tensor_base + out_elem * Int64(2), q0, q1, q2, q3)

    # ------------------------------------------------------------------
    # Multi-tile pipelined GEMM bodies
    # ------------------------------------------------------------------

    @cute.jit
    def _run_gemm_k128_2w_chunk(
        self,
        tile_n: cutlass.Constexpr[int],
        spec: cutlass.Constexpr[Fitq2CodeSpec],
        stages: cutlass.Constexpr[int],
        allow_pin_a: cutlass.Constexpr[bool],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: cutlass.Float32,
        row_scales_addr: Int64,
        output_n_tile_start: Int32,
        n_chunk: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs_128: Int32,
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
        """Multi-tile pipelined ``2wN x 2wK`` K128 x N{32,64} GEMM (1..8 rows, exact 2-chain)."""
        (
            c_off0_b, c_off1_b, c_off2_b, f_off_b, o0, o1, cross_flag, fsh_or_flag,
            k0_0, k0_1, k1_0, k1_1,
        ) = _fitq2_lane_geom(spec, lane)
        cta_n_blocks = tile_n // 16
        n_frags = tile_n // 32
        b_stage_bytes = _b_k128_stage_bytes(tile_n, spec)
        a_slab_bytes = self.a_k128_bytes
        pref = stages - 1
        pow2_stages = (stages & (stages - 1)) == 0
        b_tile_step_bytes = Int64(cta_n_blocks * spec.tile_u32) * Int64(4)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        b_offs, b_off_rem = _precompute_b_flat128(spec, 8, tile_n, b_k16_stride_u32, tid)
        b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)

        a_base = smem_base + Int32(((stages * b_stage_bytes + 127) // 128) * 128)
        zero16_addr = smem_base + Int32(self.zero16_off)
        w_n = warp_id & Int32(1)
        w_k = warp_id >> Int32(1)

        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (w_k << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_stage_stride = Int32(0)
        a_sub_stride = Int32(0)
        if cutlass.const_expr(a_slab_bytes == _A_K128_M1_BYTES):
            if r_ldm == Int32(0) and valid_rows > Int32(0):
                a_rd_base0 = a_base + (k_base << Int32(4))
                a_rd_base1 = a_base + ((k_base + Int32(2)) << Int32(4))
                a_stage_stride = Int32(_A_K128_M1_BYTES)
                a_sub_stride = Int32(128)
        else:
            if r_ldm < valid_rows:
                a_rd_base0 = a_base + (((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4))
                a_rd_base1 = a_base + (((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4))
                a_stage_stride = Int32(_A_K128_SLAB_BYTES)
                a_sub_stride = Int32(128)

        row_a = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row_a)
        if cutlass.const_expr(a_slab_bytes == _A_K128_M1_BYTES):
            a_swz_off0 = c0_a << Int32(4)
            a_valid0 = (row_a == Int32(0) and valid_rows > Int32(0)).to(Int32)
        else:
            a_swz_off0 = ((row_a << Int32(4)) + (c0_a ^ row_a)) << Int32(4)
            a_valid0 = (row_a < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        total_steps = n_chunk * k_slabs_128
        pin_a = Int32(0)
        if cutlass.const_expr(allow_pin_a and self.a_pin_slots_k128 > 0):
            pin_a = (k_slabs_128 <= Int32(self.a_pin_slots_k128)).to(Int32)

        p_c_cur = Int32(0)
        p_s_cur = Int32(0)
        p_cs = []
        p_ss = []
        for _p in cutlass.range_constexpr(pref):
            p_cs.append(p_c_cur)
            p_ss.append(p_s_cur)
            p_s_cur = p_s_cur + Int32(1)
            if p_s_cur == k_slabs_128:
                p_s_cur = Int32(0)
                p_c_cur = p_c_cur + Int32(1)
        next_c = p_c_cur
        next_s = p_s_cur

        in_flight = total_steps
        if in_flight > Int32(pref):
            in_flight = Int32(pref)

        if wait_dep != Int32(0):
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    _fetch_b_flat128(
                        spec, 8, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_addr_p, b_offs, b_off_rem, tid, b_l2_policy,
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
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        a_slot_p = p_ss[p] if pin_a != Int32(0) else Int32(p)
                        cp_async4_shared_global_pred(
                            a_base + a_slot_p * Int32(a_slab_bytes) + a_swz_off0,
                            a_row_base0 + Int64(p_ss[p]) * Int64(256),
                            a_valid0,
                        )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    _fetch_b_flat128(
                        spec, 8, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_addr_p, b_offs, b_off_rem, tid, b_l2_policy,
                    )
                    if cutlass.const_expr(p == 0) or pin_a == Int32(0) or p_cs[p] == Int32(0):
                        a_slot_p = p_ss[p] if pin_a != Int32(0) else Int32(p)
                        cp_async4_shared_global_pred(
                            a_base + a_slot_p * Int32(a_slab_bytes) + a_swz_off0,
                            a_row_base0 + Int64(p_ss[p]) * Int64(256),
                            a_valid0,
                        )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]

        b_stage = Int32(0)
        g = Int32(0)
        next_g = Int32(pref)
        c_idx = Int32(0)
        while c_idx < n_chunk:
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)

            s = Int32(0)
            while s < k_slabs_128:
                if next_g < total_steps:
                    if cutlass.const_expr(pow2_stages):
                        wr_b_stage = (b_stage + Int32(pref)) & Int32(stages - 1)
                    else:
                        wr_b_stage = b_stage + Int32(pref)
                        if wr_b_stage >= Int32(stages):
                            wr_b_stage -= Int32(stages)
                    b_addr_n = (
                        b_base_addr
                        + Int64(next_c) * b_tile_step_bytes
                        + Int64(next_s) * b_slab_step_bytes
                    )
                    _fetch_b_flat128(
                        spec, 8, tile_n, smem_base + wr_b_stage * Int32(b_stage_bytes),
                        b_addr_n, b_offs, b_off_rem, tid, b_l2_policy,
                    )
                    if pin_a == Int32(0) or next_c == Int32(0):
                        a_wr_slot = next_s if pin_a != Int32(0) else wr_b_stage
                        cp_async4_shared_global_pred(
                            a_base + a_wr_slot * Int32(a_slab_bytes) + a_swz_off0,
                            a_row_base0 + Int64(next_s) * Int64(256),
                            a_valid0,
                        )
                    cute.arch.cp_async_commit_group()
                    next_g += Int32(1)
                    next_s += Int32(1)
                    if next_s == k_slabs_128:
                        next_s = Int32(0)
                        next_c += Int32(1)

                a_rd_slot = s if pin_a != Int32(0) else b_stage
                a_stage_off = a_rd_slot * a_stage_stride
                _consume_slab_fitq2_k128_2w(
                    spec, tile_n, n_frags,
                    smem_base + b_stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off,
                    a_rd_base1 + a_stage_off,
                    a_sub_stride,
                    w_n, w_k,
                    c_off0_b, c_off1_b, c_off2_b, f_off_b, o0, o1, cross_flag, fsh_or_flag,
                    k0_0, k0_1, k1_0, k1_1,
                    acc,
                )

                if cutlass.const_expr(pow2_stages):
                    b_stage = (b_stage + Int32(1)) & Int32(stages - 1)
                else:
                    b_stage += Int32(1)
                    if b_stage == Int32(stages):
                        b_stage = Int32(0)

                rem_after = total_steps - Int32(2) - g
                if s + Int32(1) < k_slabs_128:
                    if rem_after >= Int32(pref - 1):
                        cute.arch.cp_async_wait_group(pref - 1)
                    else:
                        _cp_async_wait_rem(rem_after, pref - 1)
                    cute.arch.sync_threads()
                else:
                    self._epilogue_2w_fitq2(
                        tile_n,
                        c_tensor_base, c_stride_elem,
                        acc, unit_f32,
                        row_scales_addr + Int64(c_idx) * Int64(tile_n * 4),
                        (output_n_tile_start + c_idx) * Int32(tile_n),
                        route_lane, valid_rows, smem_base, w_n, w_k, lane,
                    )
                    if c_idx + Int32(1) < n_chunk:
                        if rem_after >= Int32(pref - 1):
                            cute.arch.cp_async_wait_group(pref - 1)
                        else:
                            _cp_async_wait_rem(rem_after, pref - 1)
                        cute.arch.sync_threads()
                g += Int32(1)
                s += Int32(1)
            c_idx += Int32(1)

    @cute.jit
    def _run_gemm_k64_g2(
        self,
        spec: cutlass.Constexpr[Fitq2CodeSpec],
        g2_stages: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: cutlass.Float32,
        row_scales_addr: Int64,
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
        warp_id: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        signal_pdl: Int32,
    ):
        """Multi-tile pipelined K64 x N128 g2 GEMM (9..16 rows) with flat 128t B-loader."""
        (
            c_off0_b, c_off1_b, c_off2_b, f_off_b, o0, o1, cross_flag, fsh_or_flag,
            k0_0, k0_1, k1_0, k1_1,
        ) = _fitq2_lane_geom(spec, lane)
        tile_n = 128
        cta_n_blocks = 8
        n_frags = 2
        b_stage_bytes = _b_k64_stage_bytes(tile_n, spec)
        a_g2_stride = 2 * _A_K64_SLAB_BYTES
        pref = g2_stages - 1
        pow2_stages = (g2_stages & (g2_stages - 1)) == 0
        b_tile_step_bytes = Int64(cta_n_blocks * spec.tile_u32) * Int64(4)
        b_slab_step_bytes = Int64(4) * b_k16_stride_u32 * Int64(4)

        b_offs, b_off_rem = _precompute_b_flat128(spec, 4, tile_n, b_k16_stride_u32, tid)
        b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)

        a_base = smem_base + Int32(((g2_stages * b_stage_bytes + 127) // 128) * 128)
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

        total_steps = n_chunk * k_slabs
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
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    _fetch_b_flat128(
                        spec, 4, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_addr_p, b_offs, b_off_rem, tid, b_l2_policy,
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
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    cp_async4_shared_global_pred(
                        a_base + Int32(p * a_g2_stride) + a_swz_g2,
                        a_row_base_g2 + Int64(p_ss[p]) * Int64(128),
                        a_valid_g2,
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()
        else:
            if signal_pdl != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
            for p in cutlass.range_constexpr(pref):
                if cutlass.const_expr(p == 0) or Int32(p) < total_steps:
                    b_addr_p = (
                        b_base_addr
                        + Int64(p_cs[p]) * b_tile_step_bytes
                        + Int64(p_ss[p]) * b_slab_step_bytes
                    )
                    _fetch_b_flat128(
                        spec, 4, tile_n, smem_base + Int32(p * b_stage_bytes),
                        b_addr_p, b_offs, b_off_rem, tid, b_l2_policy,
                    )
                    cp_async4_shared_global_pred(
                        a_base + Int32(p * a_g2_stride) + a_swz_g2,
                        a_row_base_g2 + Int64(p_ss[p]) * Int64(128),
                        a_valid_g2,
                    )
                    cute.arch.cp_async_commit_group()
            _cp_async_wait_rem(in_flight - Int32(1), pref - 1)
            cute.arch.sync_threads()

        acc0_g0 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        acc1_g0 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        acc0_g1 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        acc1_g1 = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)]
        col_base = warp_id * Int32(32) + (lane >> Int32(2))

        b_stage = Int32(0)
        g = Int32(0)
        next_g = Int32(pref)
        c_idx = Int32(0)
        while c_idx < n_chunk:
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc0_g0[idx].fill(0.0)
                acc1_g0[idx].fill(0.0)
                acc0_g1[idx].fill(0.0)
                acc1_g1[idx].fill(0.0)

            s = Int32(0)
            while s < k_slabs:
                if next_g < total_steps:
                    if cutlass.const_expr(pow2_stages):
                        wr_b_stage = (b_stage + Int32(pref)) & Int32(g2_stages - 1)
                    else:
                        wr_b_stage = b_stage + Int32(pref)
                        if wr_b_stage >= Int32(g2_stages):
                            wr_b_stage -= Int32(g2_stages)
                    b_addr_n = (
                        b_base_addr
                        + Int64(next_c) * b_tile_step_bytes
                        + Int64(next_s) * b_slab_step_bytes
                    )
                    _fetch_b_flat128(
                        spec, 4, tile_n, smem_base + wr_b_stage * Int32(b_stage_bytes),
                        b_addr_n, b_offs, b_off_rem, tid, b_l2_policy,
                    )
                    cp_async4_shared_global_pred(
                        a_base + wr_b_stage * Int32(a_g2_stride) + a_swz_g2,
                        a_row_base_g2 + Int64(next_s) * Int64(128),
                        a_valid_g2,
                    )
                    cute.arch.cp_async_commit_group()
                    next_g += Int32(1)
                    next_s += Int32(1)
                    if next_s == k_slabs:
                        next_s = Int32(0)
                        next_c += Int32(1)

                a_off_cur = b_stage * Int32(a_g2_stride)
                _consume_slab_fitq2_k64_g2(
                    spec, tile_n, n_frags,
                    smem_base + b_stage * Int32(b_stage_bytes),
                    a0_rd_base0 + a_off_cur,
                    a1_rd_base0 + (a_off_cur & a1_rd_mask),
                    warp_id,
                    c_off0_b, c_off1_b, c_off2_b, f_off_b, o0, o1, cross_flag, fsh_or_flag,
                    k0_0, k0_1, k1_0, k1_1,
                    acc0_g0, acc1_g0, acc0_g1, acc1_g1,
                )

                if cutlass.const_expr(pow2_stages):
                    b_stage = (b_stage + Int32(1)) & Int32(g2_stages - 1)
                else:
                    b_stage += Int32(1)
                    if b_stage == Int32(g2_stages):
                        b_stage = Int32(0)

                rem_after = total_steps - Int32(2) - g
                if s + Int32(1) < k_slabs:
                    if rem_after >= Int32(pref - 1):
                        cute.arch.cp_async_wait_group(pref - 1)
                    else:
                        _cp_async_wait_rem(rem_after, pref - 1)
                    cute.arch.sync_threads()
                else:
                    rs_c = row_scales_addr + Int64(c_idx) * Int64(tile_n * 4)
                    sc_lo0 = ld_global_nc_f32(rs_c + Int64(col_base) * Int64(4)) * unit_f32
                    sc_hi0 = ld_global_nc_f32(rs_c + Int64(col_base + Int32(8)) * Int64(4)) * unit_f32
                    sc_lo1 = ld_global_nc_f32(rs_c + Int64(col_base + Int32(16)) * Int64(4)) * unit_f32
                    sc_hi1 = ld_global_nc_f32(rs_c + Int64(col_base + Int32(24)) * Int64(4)) * unit_f32
                    out_c = (output_n_tile_start + c_idx) * Int32(tile_n)
                    self._epilogue_4warp_g2(
                        0, c_tensor_base, c_stride_elem, acc0_g0, acc1_g0,
                        sc_lo0, sc_hi0, sc_lo1, sc_hi1,
                        out_c, route_lane, valid_rows, smem_base, warp_id, lane,
                    )
                    cute.arch.sync_warp()
                    self._epilogue_4warp_g2(
                        8, c_tensor_base, c_stride_elem, acc0_g1, acc1_g1,
                        sc_lo0, sc_hi0, sc_lo1, sc_hi1,
                        out_c, route_lane, valid_rows, smem_base, warp_id, lane,
                    )
                    if c_idx + Int32(1) < n_chunk:
                        if rem_after >= Int32(pref - 1):
                            cute.arch.cp_async_wait_group(pref - 1)
                        else:
                            _cp_async_wait_rem(rem_after, pref - 1)
                        cute.arch.sync_threads()
                g += Int32(1)
                s += Int32(1)
            c_idx += Int32(1)

    @cute.jit
    def _dispatch_tier_gemm(
        self,
        spec: cutlass.Constexpr[Fitq2CodeSpec],
        stages_g2: cutlass.Constexpr[int],
        stages_n64: cutlass.Constexpr[int],
        pin_a: cutlass.Constexpr[bool],
        stages_n32: cutlass.Constexpr[int],
        tile_mode: Int32,
        n_chunk: Int32,
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        unit_f32: cutlass.Float32,
        rs_addr: Int64,
        output_n_tile: Int32,
        a_tensor_base: Int64,
        b_base_p: Int64,
        b_tile: Int64,
        b_k16: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_id: Int32,
        lane: Int32,
        b_l2_cur: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        pdl_flag: Int32,
    ):
        """Dispatch K128 N32 (cap1), K128 N64 (1..8 rows), or K64 N128 g2 (9..16 rows)."""
        if cutlass.const_expr(self.enable_n32) and tile_mode == Int32(2):
            self._run_gemm_k128_2w_chunk(
                32, spec, stages_n32, False,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_f32, rs_addr, output_n_tile, Int32(1),
                a_tensor_base, b_base_p, b_tile, b_k16,
                k_slabs >> Int32(1), route_lane, valid_rows, smem_base,
                tid, warp_id, lane, b_l2_cur,
                wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
            )
        elif cutlass.const_expr(not self.has_n128) or tile_mode == Int32(1):
            self._run_gemm_k128_2w_chunk(
                64, spec, stages_n64, pin_a,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_f32, rs_addr, output_n_tile, n_chunk,
                a_tensor_base, b_base_p, b_tile, b_k16,
                k_slabs >> Int32(1), route_lane, valid_rows, smem_base,
                tid, warp_id, lane, b_l2_cur,
                wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
            )
        elif cutlass.const_expr(self.block_m >= 16) and valid_rows > Int32(8):
            self._run_gemm_k64_g2(
                spec, stages_g2,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_f32, rs_addr, output_n_tile, n_chunk,
                a_tensor_base, b_base_p, b_tile, b_k16,
                k_slabs, route_lane, valid_rows, smem_base,
                tid, warp_id, lane, b_l2_cur,
                wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
            )
        else:
            # 1..8 row block inside an N128 (has_multi=1) wave: run pipelined 2x K128 x N64!
            self._run_gemm_k128_2w_chunk(
                64, spec, stages_n64, pin_a,
                a_stride_bytes, c_tensor_base, c_stride_elem,
                unit_f32, rs_addr, output_n_tile * Int32(2), n_chunk * Int32(2),
                a_tensor_base, b_base_p, b_tile, b_k16,
                k_slabs >> Int32(1), route_lane, valid_rows, smem_base,
                tid, warp_id, lane, b_l2_cur,
                wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
            )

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
    ):
        """Loop-flipped fused H128 + SwiGLU/SiTU + H128: loads svg/svu/sd ONCE per H128 block."""
        nblk_c = self.intermediate_size // 128
        isz = Int64(self.intermediate_size)
        exp_rot_base = Int64(combined_expert) * Int64(3 * self.intermediate_size)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        if cutlass.const_expr(nblk_c >= 4):
            blk = warp_id
            r_start = Int32(0)
            r_step = Int32(1)
            blk_step = Int32(4)
        elif cutlass.const_expr(nblk_c == 2):
            blk = warp_id & Int32(1)
            r_start = warp_id >> Int32(1)
            r_step = Int32(2)
            blk_step = Int32(2)
        else:
            blk = Int32(0)
            r_start = warp_id
            r_step = Int32(4)
            blk_step = Int32(1)

        while blk < Int32(nblk_c):
            col0 = blk * Int32(128) + lane * Int32(4)
            s_off = exp_rot_base + Int64(col0)
            svg01, svg23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off)
            )
            svu01, svu23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off + isz)
            )
            sd01, sd23 = ld_global_nc_v2_u32(
                get_ptr_as_int64(intermediate_rotations, s_off + isz + isz)
            )
            svg0, svg1 = f16x2_to_f32x2(svg01)
            svg2, svg3 = f16x2_to_f32x2(svg23)
            svu0, svu1 = f16x2_to_f32x2(svu01)
            svu2, svu3 = f16x2_to_f32x2(svu23)
            sd0, sd1 = f16x2_to_f32x2(sd01)
            sd2, sd3 = f16x2_to_f32x2(sd23)

            r = r_start
            while r < valid_rows:
                route = cute.arch.shuffle_sync(route_lane, r)
                g_off = Int64(route) * Int64(2 * self.intermediate_size) + Int64(col0)
                u_off = g_off + isz
                gp01, gp23 = _ld_global_cg_v2_u32(fc1_base + g_off * Int64(2))
                up01, up23 = _ld_global_cg_v2_u32(fc1_base + u_off * Int64(2))

                g0, g1 = f16x2_to_f32x2(gp01)
                g2, g3 = f16x2_to_f32x2(gp23)
                u0, u1 = f16x2_to_f32x2(up01)
                u2, u3 = f16x2_to_f32x2(up23)
                gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = _had128_quad_pair_branchless(
                    g0, g1, g2, g3, u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4
                )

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

                o0, o1, o2, o3 = _had128_quad_branchless(
                    a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                )
                out_off = Int64(route) * isz + Int64(col0)
                st_global_v2_u32(
                    activated_base + out_off * Int64(2),
                    pack_f32x2_to_f16x2(o0, o1),
                    pack_f32x2_to_f16x2(o2, o3),
                )
                r += r_step
            blk += blk_step

    @cute.jit
    def _inline_route_pack(
        self,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        bm_routes_base: Int64,
        bm_meta_base: Int64,
        ws_state_base: Int64,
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
                    has_multi_f = Int32(0)
                    if cutlass.const_expr(self.block_m > 8):
                        has_multi_f = (_vote_ballot_u32((cnt_w > Int32(8)).to(Int32)) != Uint32(0)).to(Int32)
                    my_blk_head = _popc_u32(head_mask & lower_mask)
                    head_lane = _ctz_u32(eq_mask) if ex_w >= Int32(0) else Int32(0)
                    my_blk = cute.arch.shuffle_sync(my_blk_head, head_lane)
                    if is_head != Int32(0):
                        _st_global_i32(
                            bm_meta_base + Int64(my_blk) * Int64(4),
                            ex_w | (cnt_w << Int32(16)),
                        )
                    if ex_w >= Int32(0):
                        _st_global_i32(
                            bm_routes_base
                            + Int64(my_blk * Int32(self.block_m) + rank_w) * Int64(4),
                            lane,
                        )
                    if lane == Int32(0):
                        st_shared_i32(
                            smem_base + Int32(self.ctrl_off + 28),
                            (tot_blks + Int32(1)) | (has_multi_f << Int32(16)),
                        )
                if lane == Int32(0):
                    st_shared_i32(smem_base + Int32(self.ctrl_off + 24), fast_ok)
            cute.arch.sync_threads()
            done_fast = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 24))
            if done_fast != Int32(0):
                rdy_fast = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 28))
                tot_fast = (rdy_fast & Int32(0xFFFF)) - Int32(1)
                if tid < tot_fast:
                    _st_global_relaxed_gpu_i32(
                        ws_state_base + Int64(tid) * Int64(4), Int32(0)
                    )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_global_release_gpu_i32(
                        ws_base + Int64(_F2_WS_ROUTE_READY * 4),
                        rdy_fast,
                    )

        if cutlass.const_expr(not self.is_cap1) and done_fast == Int32(0):
            i = tid
            while i < total_experts:
                st_shared_i32(smem_base + i * Int32(4), Int32(0))
                i += Int32(128)
            cute.arch.sync_threads()

            use_loop = Int32(0)
            if cutlass.const_expr(self.size_m * self.top_k > 512):
                use_loop = (live_routes > Int32(512)).to(Int32)

            ex0 = Int32(-1)
            ex1 = Int32(-1)
            ex2 = Int32(-1)
            ex3 = Int32(-1)
            r0 = tid
            r1 = tid + Int32(128)
            r2 = tid + Int32(256)
            r3 = tid + Int32(384)
            if cutlass.const_expr(self.size_m * self.top_k > 512) and use_loop != Int32(0):
                r = tid
                while r < live_routes:
                    raw_r = raw_topk_ids[r].to(Int32)
                    if raw_r >= Int32(0) and raw_r < route_num_experts:
                        e_r = global_to_combined[raw_r].to(Int32)
                        if e_r >= Int32(0) and e_r < total_experts:
                            _atomic_add_shared_i32(smem_base + e_r * Int32(4), Int32(1))
                    r += Int32(128)
            else:
                if r0 < live_routes:
                    raw0 = raw_topk_ids[r0].to(Int32)
                    if raw0 >= Int32(0) and raw0 < route_num_experts:
                        e0 = global_to_combined[raw0].to(Int32)
                        if e0 >= Int32(0) and e0 < total_experts:
                            ex0 = e0
                            _atomic_add_shared_i32(smem_base + e0 * Int32(4), Int32(1))
                if r1 < live_routes:
                    raw1 = raw_topk_ids[r1].to(Int32)
                    if raw1 >= Int32(0) and raw1 < route_num_experts:
                        e1 = global_to_combined[raw1].to(Int32)
                        if e1 >= Int32(0) and e1 < total_experts:
                            ex1 = e1
                            _atomic_add_shared_i32(smem_base + e1 * Int32(4), Int32(1))
                if r2 < live_routes:
                    raw2 = raw_topk_ids[r2].to(Int32)
                    if raw2 >= Int32(0) and raw2 < route_num_experts:
                        e2 = global_to_combined[raw2].to(Int32)
                        if e2 >= Int32(0) and e2 < total_experts:
                            ex2 = e2
                            _atomic_add_shared_i32(smem_base + e2 * Int32(4), Int32(1))
                if r3 < live_routes:
                    raw3 = raw_topk_ids[r3].to(Int32)
                    if raw3 >= Int32(0) and raw3 < route_num_experts:
                        e3 = global_to_combined[raw3].to(Int32)
                        if e3 >= Int32(0) and e3 < total_experts:
                            ex3 = e3
                            _atomic_add_shared_i32(smem_base + e3 * Int32(4), Int32(1))
            cute.arch.sync_threads()

            per_t = (total_experts + Int32(127)) >> Int32(7)
            e_start = tid * per_t
            e_end = e_start + per_t
            if e_end > total_experts:
                e_end = total_experts

            my_big = Int32(0)
            my_small = Int32(0)
            idx = e_start
            while idx < e_end:
                e = (
                    (total_experts - Int32(1) - idx)
                    if cutlass.const_expr(self.lpt_order)
                    else idx
                )
                c = ld_shared_i32_relaxed(smem_base + e * Int32(4))
                if c > Int32(0):
                    nb = (c + Int32(bm_mask)) >> Int32(bm_shift)
                    if cutlass.const_expr(self.lpt_order and self.block_m > 8) and c > Int32(8):
                        my_big += nb
                    else:
                        my_small += nb
                idx += Int32(1)

            packed_my = (my_big << Int32(16)) | my_small
            val = packed_my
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
            excl_packed = warp_base + val - packed_my
            tot_packed = w0 + w1 + w2 + w3
            total_big = tot_packed >> Int32(16)
            total_small = tot_packed & Int32(0xFFFF)
            total_blocks = total_big + total_small
            run_big = excl_packed >> Int32(16)
            run_small = total_big + (excl_packed & Int32(0xFFFF))

            local_has_multi = Int32(0)
            idx = e_start
            while idx < e_end:
                e = (
                    (total_experts - Int32(1) - idx)
                    if cutlass.const_expr(self.lpt_order)
                    else idx
                )
                c = ld_shared_i32_relaxed(smem_base + e * Int32(4))
                if c > Int32(0):
                    nb = (c + Int32(bm_mask)) >> Int32(bm_shift)
                    blk0 = run_small
                    if cutlass.const_expr(self.lpt_order and self.block_m > 8):
                        if c > Int32(8):
                            blk0 = run_big
                    st_shared_i32(smem_base + e * Int32(4), blk0 << Int32(16))
                    b = Int32(0)
                    while b < nb:
                        rem = c - (b << Int32(bm_shift))
                        vr = Int32(self.block_m)
                        if rem < vr:
                            vr = rem
                        if cutlass.const_expr(self.block_m > 8) and vr > Int32(8):
                            local_has_multi = Int32(1)
                        same_next = (b + Int32(1) < nb).to(Int32)
                        packed_meta = e | (vr << Int32(16)) | (same_next << Int32(30))
                        _st_global_i32(
                            bm_meta_base + Int64(blk0 + b) * Int64(4),
                            packed_meta,
                        )
                        b += Int32(1)
                    if cutlass.const_expr(self.lpt_order and self.block_m > 8):
                        if c > Int32(8):
                            run_big += nb
                        else:
                            run_small += nb
                    else:
                        run_small += nb
                idx += Int32(1)
            if cutlass.const_expr((not self.lpt_order) and self.block_m > 8):
                m_w = (_vote_ballot_u32(local_has_multi) != Uint32(0)).to(Int32)
                if lane == Int32(0):
                    st_shared_i32(scan_base + Int32(16) + warp_id * Int32(4), m_w)
            cute.arch.sync_threads()

            if cutlass.const_expr(self.size_m * self.top_k > 512) and use_loop != Int32(0):
                r = tid
                while r < live_routes:
                    raw_r = raw_topk_ids[r].to(Int32)
                    if raw_r >= Int32(0) and raw_r < route_num_experts:
                        e_r = global_to_combined[raw_r].to(Int32)
                        if e_r >= Int32(0) and e_r < total_experts:
                            old_r = _atomic_add_shared_i32(smem_base + e_r * Int32(4), Int32(1))
                            rb_r = (old_r >> Int32(16)) + ((old_r & Int32(0xFFFF)) >> Int32(bm_shift))
                            sl_r = old_r & Int32(bm_mask)
                            _st_global_i32(
                                bm_routes_base
                                + Int64(rb_r * Int32(self.block_m) + sl_r) * Int64(4),
                                r,
                            )
                    r += Int32(128)
            else:
                if ex0 >= Int32(0):
                    old0 = _atomic_add_shared_i32(smem_base + ex0 * Int32(4), Int32(1))
                    rb0 = (old0 >> Int32(16)) + ((old0 & Int32(0xFFFF)) >> Int32(bm_shift))
                    sl0 = old0 & Int32(bm_mask)
                    _st_global_i32(
                        bm_routes_base
                        + Int64(rb0 * Int32(self.block_m) + sl0) * Int64(4),
                        r0,
                    )
                if ex1 >= Int32(0):
                    old1 = _atomic_add_shared_i32(smem_base + ex1 * Int32(4), Int32(1))
                    rb1 = (old1 >> Int32(16)) + ((old1 & Int32(0xFFFF)) >> Int32(bm_shift))
                    sl1 = old1 & Int32(bm_mask)
                    _st_global_i32(
                        bm_routes_base
                        + Int64(rb1 * Int32(self.block_m) + sl1) * Int64(4),
                        r1,
                    )
                if ex2 >= Int32(0):
                    old2 = _atomic_add_shared_i32(smem_base + ex2 * Int32(4), Int32(1))
                    rb2 = (old2 >> Int32(16)) + ((old2 & Int32(0xFFFF)) >> Int32(bm_shift))
                    sl2 = old2 & Int32(bm_mask)
                    _st_global_i32(
                        bm_routes_base
                        + Int64(rb2 * Int32(self.block_m) + sl2) * Int64(4),
                        r2,
                    )
                if ex3 >= Int32(0):
                    old3 = _atomic_add_shared_i32(smem_base + ex3 * Int32(4), Int32(1))
                    rb3 = (old3 >> Int32(16)) + ((old3 & Int32(0xFFFF)) >> Int32(bm_shift))
                    sl3 = old3 & Int32(bm_mask)
                    _st_global_i32(
                        bm_routes_base
                        + Int64(rb3 * Int32(self.block_m) + sl3) * Int64(4),
                        r3,
                    )

            zi = tid
            while zi < total_blocks:
                _st_global_relaxed_gpu_i32(ws_state_base + Int64(zi) * Int64(4), Int32(0))
                zi += Int32(128)
            cute.arch.sync_threads()

            if tid == Int32(0):
                any_multi = Int32(0)
                if cutlass.const_expr(self.block_m > 8):
                    if cutlass.const_expr(self.lpt_order):
                        any_multi = (total_big > Int32(0)).to(Int32)
                    else:
                        any_multi = (
                            ld_shared_i32_relaxed(scan_base + Int32(16))
                            | ld_shared_i32_relaxed(scan_base + Int32(20))
                            | ld_shared_i32_relaxed(scan_base + Int32(24))
                            | ld_shared_i32_relaxed(scan_base + Int32(28))
                        )
                _st_global_release_gpu_i32(
                    ws_base + Int64(_F2_WS_ROUTE_READY * 4),
                    (total_blocks + Int32(1)) | (any_multi << Int32(16)),
                )

    @cute.jit
    def _persistent_body(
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
        fc2_scratch: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        raw_topk_ids: cute.Tensor,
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        eff_m = load_live_rows(active_m, live_rows_ptr)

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
                ws_b0 + Int64(_F2_WS_ROUTE_CLAIM * 4), Int32(1)
            )
            st_shared_i32(smem_base + Int32(self.ctrl_off + 16), (claim == Int32(0)).to(Int32))
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
            sc_p = get_ptr_as_int64(fc2_scratch, Int64(0))
            self._inline_route_pack(
                raw_topk_ids,
                global_to_combined,
                sc_p + Int64(self.bm_routes_off),
                sc_p + Int64(self.bm_meta_off),
                sc_p + Int64(self.ws_state_off),
                get_ptr_as_int64(workspace, Int64(0)),
                smem_base,
                tid,
                warp_id,
                lane,
                eff_m * Int32(self.top_k),
                route_num_experts,
                tier0_num_experts + tier1_num_experts,
            )
        if tid == Int32(0):
            st_shared_v4_u32(
                smem_base + Int32(self.zero16_off),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
            ws_b1 = get_ptr_as_int64(workspace, Int64(0))
            rdy = _ld_global_acquire_gpu_i32(ws_b1 + Int64(_F2_WS_ROUTE_READY * 4))
            while rdy == Int32(0):
                _nanosleep(Int32(8))
                rdy = _ld_global_acquire_gpu_i32(ws_b1 + Int64(_F2_WS_ROUTE_READY * 4))
            st_shared_i32(smem_base + Int32(self.ctrl_off + 20), rdy)
        cute.arch.sync_threads()
        rdy_word = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 20))
        actual_blocks_0 = (rdy_word & Int32(0xFFFF)) - Int32(1)
        has_multi_0 = (rdy_word >> Int32(16)) & Int32(1)
        pdl_signaled = Int32(0)

        if actual_blocks_0 > Int32(0):
            fc1_half_128 = self.intermediate_size // 128
            fc1_n_128 = 2 * fc1_half_128
            fc2_n_128 = self.hidden_size // 128
            rot_nblk = self.hidden_size // 128

            if tid == Int32(0):
                eff_rot_0 = Int32(self.rot_splits)
                if actual_blocks_0 > Int32(48):
                    eff_rot_0 = Int32(1)
                elif actual_blocks_0 > Int32(24) and eff_rot_0 > Int32(2):
                    eff_rot_0 = Int32(2)

                # Mode: 0=N128 (g2 + 2x K128 N64), 1=N64 (K128 N64), 2=N32 (cap1 K128 N32).
                fc1_mode_0 = Int32(0) if cutlass.const_expr(self.has_n128) else Int32(1)
                fc2_mode_0 = Int32(0) if cutlass.const_expr(self.has_n128) else Int32(1)
                if has_multi_0 == Int32(0):
                    if cutlass.const_expr(self.enable_n32) and (
                        actual_blocks_0 * Int32(fc1_n_128 * 4) <= persistent_ctas
                    ):
                        fc1_mode_0 = Int32(2)
                    else:
                        fc1_mode_0 = Int32(1)
                    if cutlass.const_expr(self.enable_n32) and (
                        actual_blocks_0 * Int32(fc2_n_128 * 4) <= persistent_ctas
                    ):
                        fc2_mode_0 = Int32(2)
                    else:
                        fc2_mode_0 = Int32(1)

                fc1_ntiles_0 = Int32(fc1_n_128) << fc1_mode_0
                fc2_ntiles_0 = Int32(fc2_n_128) << fc2_mode_0

                # Wave-aware multi-tile chunking (never crosses gate/up half!).
                fc1_chunk_0 = Int32(1)
                fc2_chunk_0 = Int32(1)
                if cutlass.const_expr(self.enable_chunks):
                    if fc1_mode_0 != Int32(2):
                        half_t1 = Int32(fc1_half_128) << fc1_mode_0
                        if (half_t1 & Int32(1)) == Int32(0):
                            t2 = actual_blocks_0 * half_t1
                            rem2 = t2 - (t2 // persistent_ctas) * persistent_ctas
                            if t2 >= persistent_ctas * Int32(2) and (
                                rem2 == Int32(0)
                                or rem2 * Int32(2) >= persistent_ctas
                                or t2 >= persistent_ctas * Int32(4)
                            ):
                                fc1_chunk_0 = Int32(2)
                    if fc2_mode_0 != Int32(2):
                        if cutlass.const_expr(self.small_i_mode):
                            if (fc2_ntiles_0 & Int32(3)) == Int32(0):
                                t4 = actual_blocks_0 * (fc2_ntiles_0 >> Int32(2))
                                rem4 = t4 - (t4 // persistent_ctas) * persistent_ctas
                                thresh4 = (
                                    (persistent_ctas * Int32(3)) >> Int32(2)
                                    if cutlass.const_expr(self.fc2_chunk_3q)
                                    else persistent_ctas
                                )
                                if t4 >= thresh4 and (
                                    t4 < persistent_ctas
                                    or rem4 == Int32(0)
                                    or rem4 * Int32(2) >= persistent_ctas
                                    or t4 >= persistent_ctas * Int32(3)
                                ):
                                    fc2_chunk_0 = Int32(4)
                        if fc2_chunk_0 == Int32(1) and (fc2_ntiles_0 & Int32(1)) == Int32(0):
                            t2 = actual_blocks_0 * (fc2_ntiles_0 >> Int32(1))
                            rem2 = t2 - (t2 // persistent_ctas) * persistent_ctas
                            thresh2 = (
                                (persistent_ctas * Int32(3)) >> Int32(2)
                                if cutlass.const_expr(self.small_i_mode and self.fc2_chunk_3q)
                                else persistent_ctas * Int32(2)
                            )
                            if t2 >= thresh2 and (
                                t2 < persistent_ctas
                                or rem2 == Int32(0)
                                or rem2 * Int32(2) >= persistent_ctas
                                or t2 >= persistent_ctas * Int32(2)
                            ):
                                fc2_chunk_0 = Int32(2)

                fc1_tpb_0 = fc1_ntiles_0 // fc1_chunk_0
                fc2_tpb_0 = fc2_ntiles_0 // fc2_chunk_0

                tot_rot_0 = actual_blocks_0 * eff_rot_0
                tot_fc1_0 = actual_blocks_0 * fc1_tpb_0
                tot_fc2_0 = actual_blocks_0 * fc2_tpb_0
                tot_moe_0 = tot_rot_0 + tot_fc1_0 + tot_fc2_0

                act_ctas_0 = persistent_ctas
                if tot_moe_0 < act_ctas_0:
                    act_ctas_0 = tot_moe_0

                # 3-phase lock-free first_iter partition across active CTAs.
                rb_s = tot_rot_0
                if act_ctas_0 < rb_s:
                    rb_s = act_ctas_0
                rem1 = act_ctas_0 - rb_s
                fb1_s = tot_fc1_0
                if rem1 < fb1_s:
                    fb1_s = rem1
                rem2 = rem1 - fb1_s
                fb2_s = tot_fc2_0
                if rem2 < fb2_s:
                    fb2_s = rem2

                st_shared_i32(smem_base + Int32(self.ctrl_off + 32), actual_blocks_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 36), fc1_mode_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 40), fc2_mode_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 44), fc1_tpb_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 48), fc2_tpb_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 52), eff_rot_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 56), fc1_chunk_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 60), fc2_chunk_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 64), act_ctas_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 68), rb_s)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 72), fb1_s)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 76), fb2_s)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 80), tot_rot_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 84), tot_fc1_0)
                st_shared_i32(smem_base + Int32(self.ctrl_off + 88), tot_fc2_0)
            cute.arch.sync_threads()

            if cta < ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 64)):
                cache = Int32(0)
                phase = Int32(0)
                first_iter = Int32(1)
                running = Int32(1)
                while running != Int32(0):
                    if first_iter == Int32(0):
                        cute.arch.sync_threads()
                    if tid == Int32(0):
                        ws_s = get_ptr_as_int64(workspace, Int64(0))
                        ws_st_s = get_ptr_as_int64(fc2_scratch, Int64(0)) + Int64(self.ws_state_off)
                        fc1_tpb_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 44))
                        fc2_tpb_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 48))
                        rot_sp_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 52))
                        fc1_chk_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 56))
                        fc2_chk_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 60))
                        act_ctas_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 64))
                        rot_base_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 68))
                        fc1_base_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 72))
                        fc2_base_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 76))
                        tot_rot_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 80))
                        tot_fc1_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 84))
                        tot_fc2_s = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 88))

                        if first_iter != Int32(0):
                            if cta >= rot_base_s:
                                phase = Int32(1)
                            if cta >= rot_base_s + fc1_base_s:
                                phase = Int32(2)

                        action_d = Int32(_ACT_EXIT)
                        arg0_d = Int32(0)
                        arg1_d = Int32(0)
                        arg2_d = Int32(0)
                        got_work = Int32(0)
                        while got_work == Int32(0):
                            if phase == Int32(0):
                                t = tot_rot_s
                                if first_iter != Int32(0):
                                    t = cta
                                    first_iter = Int32(0)
                                elif rot_base_s < tot_rot_s:
                                    t = rot_base_s + _atomic_add_relaxed_gpu_i32(
                                        ws_s + Int64(_F2_WS_ROT_CURSOR * 4), Int32(1)
                                    )
                                if t < tot_rot_s:
                                    rb_t = t // rot_sp_s
                                    chk_t = t - rb_t * rot_sp_s
                                    action_d = Int32(_ACT_ROT)
                                    arg0_d = rb_t
                                    arg1_d = chk_t
                                    got_work = Int32(1)
                                else:
                                    phase = Int32(1)
                            elif phase == Int32(1):
                                t = tot_fc1_s
                                if first_iter != Int32(0):
                                    t = cta - rot_base_s
                                    first_iter = Int32(0)
                                elif fc1_base_s < tot_fc1_s:
                                    t = fc1_base_s + _atomic_add_relaxed_gpu_i32(
                                        ws_s + Int64(_F2_WS_FC1_CURSOR * 4), Int32(1)
                                    )
                                if t < tot_fc1_s:
                                    rb_t = t // fc1_tpb_s
                                    c_t = t - rb_t * fc1_tpb_s
                                    nt_t = c_t * fc1_chk_s
                                    if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                        cache = rb_t + Int32(1)
                                    rot_rdy = ((cache & Int32(_SC_ROT_READY)) != Int32(0)).to(Int32)
                                    if rot_rdy == Int32(0):
                                        st_val = _ld_global_acquire_gpu_i32(
                                            ws_st_s + Int64(rb_t) * Int64(4)
                                        )
                                        if (st_val & Int32(_ST_ROT_MASK)) == rot_sp_s * Int32(_ST_ROT_STEP):
                                            rot_rdy = Int32(1)
                                            cache = cache | Int32(_SC_ROT_READY)
                                    action_d = Int32(_ACT_FC1)
                                    arg0_d = rb_t
                                    arg1_d = nt_t
                                    arg2_d = rot_rdy
                                    got_work = Int32(1)
                                else:
                                    phase = Int32(2)
                            else:
                                t = tot_fc2_s
                                if first_iter != Int32(0):
                                    t = cta - rot_base_s - fc1_base_s
                                    first_iter = Int32(0)
                                elif fc2_base_s < tot_fc2_s:
                                    t = fc2_base_s + _atomic_add_relaxed_gpu_i32(
                                        ws_s + Int64(_F2_WS_FC2_CURSOR * 4), Int32(1)
                                    )
                                if t < tot_fc2_s:
                                    rb_t = t // fc2_tpb_s
                                    c_t = t - rb_t * fc2_tpb_s
                                    nt_t = c_t * fc2_chk_s
                                    if (cache & Int32(_SC_TAG_MASK)) != rb_t + Int32(1):
                                        cache = rb_t + Int32(1)
                                    act_rdy = ((cache & Int32(_SC_ACT_READY)) != Int32(0)).to(Int32)
                                    if act_rdy == Int32(0):
                                        st_val = _ld_global_acquire_gpu_i32(
                                            ws_st_s + Int64(rb_t) * Int64(4)
                                        )
                                        if (st_val & Int32(_ST_ACT_READY)) != Int32(0):
                                            act_rdy = Int32(1)
                                            cache = cache | Int32(_SC_ACT_READY)
                                    pdl_now = (t + act_ctas_s >= tot_fc2_s).to(Int32)
                                    action_d = Int32(_ACT_FC2)
                                    arg0_d = rb_t
                                    arg1_d = nt_t
                                    arg2_d = act_rdy | (pdl_now << Int32(1))
                                    got_work = Int32(1)
                                else:
                                    action_d = Int32(_ACT_EXIT)
                                    got_work = Int32(1)

                        st_shared_i32(smem_base + Int32(self.ctrl_off + 0), action_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 4), arg0_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 8), arg1_d)
                        st_shared_i32(smem_base + Int32(self.ctrl_off + 12), arg2_d)
                    cute.arch.sync_threads()
                    first_iter = Int32(0)

                    action = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 0))
                    rb = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 4))
                    arg1 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 8))
                    arg2 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 12))

                    if action == Int32(_ACT_EXIT):
                        running = Int32(0)
                    elif action == Int32(_ACT_ROT):
                        sc_r = get_ptr_as_int64(fc2_scratch, Int64(0))
                        ws_st_r = sc_r + Int64(self.ws_state_off)
                        eff_rot_r = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 52))
                        b_l2_rot = create_l2_evict_first_policy()
                        meta = _ld_global_i32(sc_r + Int64(self.bm_meta_off) + Int64(rb) * Int64(4))
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        use_ef_rot = ((meta >> Int32(30)) & Int32(1)) ^ Int32(1)
                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = _ld_global_i32(
                                sc_r
                                + Int64(self.bm_routes_off)
                                + Int64(rb * Int32(self.block_m) + lane) * Int64(4)
                            )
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
                                st_global_v2_u32(
                                    rot_gate_base_r + out_off * Int64(2),
                                    pack_f32x2_to_f16x2(gh0, gh1),
                                    pack_f32x2_to_f16x2(gh2, gh3),
                                )
                                st_global_v2_u32(
                                    rot_up_base_r + out_off * Int64(2),
                                    pack_f32x2_to_f16x2(uh0, uh1),
                                    pack_f32x2_to_f16x2(uh2, uh3),
                                )
                                r_idx += Int32(1)
                            blk += Int32(4)

                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            _atomic_add_acq_rel_gpu_i32(
                                ws_st_r + Int64(rb) * Int64(4),
                                Int32(_ST_ROT_STEP),
                            )
                    else:
                        is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                        signal_pdl = Int32(0)
                        if is_fc1_rt == Int32(0):
                            if (arg2 & Int32(2)) != Int32(0) and pdl_signaled == Int32(0):
                                signal_pdl = Int32(1)

                        sc_g = get_ptr_as_int64(fc2_scratch, Int64(0))
                        meta = _ld_global_i32(sc_g + Int64(self.bm_meta_off) + Int64(rb) * Int64(4))
                        combined_expert = meta & Int32(0xFFFF)
                        valid_rows = (meta >> Int32(16)) & Int32(0xFF)
                        use_ef = ((meta >> Int32(30)) & Int32(1)) ^ Int32(1)
                        b_l2_cur = create_l2_evict_first_policy()
                        if use_ef == Int32(0):
                            b_l2_cur = create_l2_evict_unchanged_policy()

                        route_lane = Int32(0)
                        if lane < valid_rows:
                            route_lane = _ld_global_i32(
                                sc_g
                                + Int64(self.bm_routes_off)
                                + Int64(rb * Int32(self.block_m) + lane) * Int64(4)
                            )

                        tile_mode = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 40))
                        n_chunk = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 60))
                        output_n_tile = arg1
                        descriptor_row = Int32(2)
                        proj = Int32(0)
                        local_n_tile = output_n_tile
                        if is_fc1_rt != Int32(0):
                            tile_mode = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 36))
                            n_chunk = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 56))
                            half_tiles = Int32(fc1_half_128) << tile_mode
                            if output_n_tile >= half_tiles:
                                descriptor_row = Int32(1)
                                proj = Int32(1)
                                local_n_tile = output_n_tile - half_tiles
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
                                sc_m = get_ptr_as_int64(fc2_scratch, Int64(0))
                                ws_state_addr = sc_m + Int64(self.ws_state_off) + Int64(rb) * Int64(4)
                                a_tensor_base = get_ptr_as_int64(activated, Int64(0))
                                a_stride_bytes = Int32(self.intermediate_size * 2)
                                c_tensor_base = get_ptr_as_int64(fc2, Int64(0))
                                c_stride_elem = Int32(self.hidden_size)
                                k_slabs = Int32(self.intermediate_size // 64)
                                wait_dep = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                                dep_mask = Int32(_ST_ACT_READY)
                                dep_val = Int32(_ST_ACT_READY)
                                pdl_flag = signal_pdl
                                if is_fc1_rt != Int32(0):
                                    a_tensor_base = get_ptr_as_int64(rotation_gate, Int64(0))
                                    if proj != Int32(0):
                                        a_tensor_base = get_ptr_as_int64(rotation_up, Int64(0))
                                    a_stride_bytes = Int32(self.hidden_size * 2)
                                    c_tensor_base = get_ptr_as_int64(fc1, Int64(0))
                                    c_stride_elem = Int32(2 * self.intermediate_size)
                                    k_slabs = Int32(self.hidden_size // 64)
                                    wait_dep = (arg2 == Int32(0)).to(Int32)
                                    dep_mask = Int32(_ST_ROT_MASK)
                                    dep_val = ld_shared_i32_relaxed(
                                        smem_base + Int32(self.ctrl_off + 52)
                                    ) * Int32(_ST_ROT_STEP)
                                    pdl_flag = Int32(0)

                                half_n16 = self.intermediate_size // 16
                                n16 = self.hidden_size // 16
                                n_blk_step = Int32(8) >> tile_mode
                                n_col_step = Int32(128) >> tile_mode

                                if cutlass.const_expr(self.spec0 == self.spec1):
                                    sp = self.spec0
                                    t_u32 = sp.tile_u32
                                    b_base_p = Int64(0)
                                    b_k16 = Int64(0)
                                    b_tile = Int64(0)
                                    rs_addr = Int64(0)
                                    unit_tbl = Int64(0)
                                    if is_t0:
                                        if is_fc1_rt != Int32(0):
                                            b_base_p = get_ptr_as_int64(t0_w13, Int64(0))
                                            unit_tbl = get_ptr_as_int64(t0_w13_global, Int64(0))
                                            rs_idx = (
                                                Int64(proj) * Int64(tier0_gate_experts) * Int64(self.intermediate_size)
                                                + Int64(local_expert) * Int64(self.intermediate_size)
                                                + Int64(local_n_tile) * Int64(n_col_step)
                                            )
                                            rs_addr = unit_tbl + rs_idx * Int64(4)
                                            proj_u32 = Int64((self.hidden_size // 16) * half_n16 * t_u32)
                                            b_k16 = Int64(half_n16 * t_u32)
                                            b_tile = (
                                                Int64(proj) * Int64(tier0_gate_experts) * proj_u32
                                                + Int64(local_expert) * proj_u32
                                                + Int64(local_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                            )
                                        else:
                                            b_base_p = get_ptr_as_int64(t0_w2, Int64(0))
                                            unit_tbl = get_ptr_as_int64(t0_w2_global, Int64(0))
                                            rs_idx = (
                                                Int64(local_expert) * Int64(self.hidden_size)
                                                + Int64(output_n_tile) * Int64(n_col_step)
                                            )
                                            rs_addr = unit_tbl + rs_idx * Int64(4)
                                            exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
                                            b_k16 = Int64(n16 * t_u32)
                                            b_tile = (
                                                Int64(local_expert) * exp_u32
                                                + Int64(output_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                            )
                                    else:
                                        if is_fc1_rt != Int32(0):
                                            b_base_p = get_ptr_as_int64(t1_w13, Int64(0))
                                            unit_tbl = get_ptr_as_int64(t1_w13_global, Int64(0))
                                            rs_idx = (
                                                Int64(proj) * Int64(tier1_gate_experts) * Int64(self.intermediate_size)
                                                + Int64(local_expert) * Int64(self.intermediate_size)
                                                + Int64(local_n_tile) * Int64(n_col_step)
                                            )
                                            rs_addr = unit_tbl + rs_idx * Int64(4)
                                            proj_u32 = Int64((self.hidden_size // 16) * half_n16 * t_u32)
                                            b_k16 = Int64(half_n16 * t_u32)
                                            b_tile = (
                                                Int64(proj) * Int64(tier1_gate_experts) * proj_u32
                                                + Int64(local_expert) * proj_u32
                                                + Int64(local_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                            )
                                        else:
                                            b_base_p = get_ptr_as_int64(t1_w2, Int64(0))
                                            unit_tbl = get_ptr_as_int64(t1_w2_global, Int64(0))
                                            rs_idx = (
                                                Int64(local_expert) * Int64(self.hidden_size)
                                                + Int64(output_n_tile) * Int64(n_col_step)
                                            )
                                            rs_addr = unit_tbl + rs_idx * Int64(4)
                                            exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
                                            b_k16 = Int64(n16 * t_u32)
                                            b_tile = (
                                                Int64(local_expert) * exp_u32
                                                + Int64(output_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                            )
                                    unit_f32 = (
                                        ld_global_nc_f32(unit_tbl - Int64(4))
                                        if cutlass.const_expr(sp.static_unit is None)
                                        else cutlass.Float32(sp.static_unit)
                                    )
                                    self._dispatch_tier_gemm(
                                        sp, self.stages_g2_0, self.stages_n64_0, self.pin_a_0,
                                        self.stages_n32_0,
                                        tile_mode, n_chunk, a_stride_bytes, c_tensor_base, c_stride_elem,
                                        unit_f32, rs_addr, output_n_tile,
                                        a_tensor_base, b_base_p, b_tile, b_k16,
                                        k_slabs, route_lane, valid_rows, smem_base,
                                        tid, warp_id, lane, b_l2_cur,
                                        wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                    )
                                elif is_t0:
                                    sp = self.spec0
                                    t_u32 = sp.tile_u32
                                    b_base_p = get_ptr_as_int64(t0_w2, Int64(0))
                                    unit_tbl = get_ptr_as_int64(t0_w2_global, Int64(0))
                                    b_k16 = Int64(n16 * t_u32)
                                    rs_addr = Int64(0)
                                    b_tile = Int64(0)
                                    if is_fc1_rt != Int32(0):
                                        b_base_p = get_ptr_as_int64(t0_w13, Int64(0))
                                        unit_tbl = get_ptr_as_int64(t0_w13_global, Int64(0))
                                        rs_idx = (
                                            Int64(proj) * Int64(tier0_gate_experts) * Int64(self.intermediate_size)
                                            + Int64(local_expert) * Int64(self.intermediate_size)
                                            + Int64(local_n_tile) * Int64(n_col_step)
                                        )
                                        rs_addr = unit_tbl + rs_idx * Int64(4)
                                        proj_u32 = Int64((self.hidden_size // 16) * half_n16 * t_u32)
                                        b_k16 = Int64(half_n16 * t_u32)
                                        b_tile = (
                                            Int64(proj) * Int64(tier0_gate_experts) * proj_u32
                                            + Int64(local_expert) * proj_u32
                                            + Int64(local_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                        )
                                    else:
                                        rs_idx = (
                                            Int64(local_expert) * Int64(self.hidden_size)
                                            + Int64(output_n_tile) * Int64(n_col_step)
                                        )
                                        rs_addr = unit_tbl + rs_idx * Int64(4)
                                        exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
                                        b_tile = (
                                            Int64(local_expert) * exp_u32
                                            + Int64(output_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                        )
                                    unit_f32 = (
                                        ld_global_nc_f32(unit_tbl - Int64(4))
                                        if cutlass.const_expr(sp.static_unit is None)
                                        else cutlass.Float32(sp.static_unit)
                                    )
                                    self._dispatch_tier_gemm(
                                        sp, self.stages_g2_0, self.stages_n64_0, self.pin_a_0,
                                        self.stages_n32_0,
                                        tile_mode, n_chunk, a_stride_bytes, c_tensor_base, c_stride_elem,
                                        unit_f32, rs_addr, output_n_tile,
                                        a_tensor_base, b_base_p, b_tile, b_k16,
                                        k_slabs, route_lane, valid_rows, smem_base,
                                        tid, warp_id, lane, b_l2_cur,
                                        wait_dep, ws_state_addr, dep_mask, dep_val, pdl_flag,
                                    )
                                else:
                                    sp = self.spec1
                                    t_u32 = sp.tile_u32
                                    b_base_p = get_ptr_as_int64(t1_w2, Int64(0))
                                    unit_tbl = get_ptr_as_int64(t1_w2_global, Int64(0))
                                    b_k16 = Int64(n16 * t_u32)
                                    rs_addr = Int64(0)
                                    b_tile = Int64(0)
                                    if is_fc1_rt != Int32(0):
                                        b_base_p = get_ptr_as_int64(t1_w13, Int64(0))
                                        unit_tbl = get_ptr_as_int64(t1_w13_global, Int64(0))
                                        rs_idx = (
                                            Int64(proj) * Int64(tier1_gate_experts) * Int64(self.intermediate_size)
                                            + Int64(local_expert) * Int64(self.intermediate_size)
                                            + Int64(local_n_tile) * Int64(n_col_step)
                                        )
                                        rs_addr = unit_tbl + rs_idx * Int64(4)
                                        proj_u32 = Int64((self.hidden_size // 16) * half_n16 * t_u32)
                                        b_k16 = Int64(half_n16 * t_u32)
                                        b_tile = (
                                            Int64(proj) * Int64(tier1_gate_experts) * proj_u32
                                            + Int64(local_expert) * proj_u32
                                            + Int64(local_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                        )
                                    else:
                                        rs_idx = (
                                            Int64(local_expert) * Int64(self.hidden_size)
                                            + Int64(output_n_tile) * Int64(n_col_step)
                                        )
                                        rs_addr = unit_tbl + rs_idx * Int64(4)
                                        exp_u32 = Int64((self.intermediate_size // 16) * n16 * t_u32)
                                        b_tile = (
                                            Int64(local_expert) * exp_u32
                                            + Int64(output_n_tile) * Int64(n_blk_step) * Int64(t_u32)
                                        )
                                    unit_f32 = (
                                        ld_global_nc_f32(unit_tbl - Int64(4))
                                        if cutlass.const_expr(sp.static_unit is None)
                                        else cutlass.Float32(sp.static_unit)
                                    )
                                    self._dispatch_tier_gemm(
                                        sp, self.stages_g2_1, self.stages_n64_1, self.pin_a_1,
                                        self.stages_n32_1,
                                        tile_mode, n_chunk, a_stride_bytes, c_tensor_base, c_stride_elem,
                                        unit_f32, rs_addr, output_n_tile,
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
                                ws_st_f1 = get_ptr_as_int64(fc2_scratch, Int64(0)) + Int64(self.ws_state_off)
                                fc1_tpb_f1 = ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 44))
                                old_st = _atomic_add_acq_rel_gpu_i32(
                                    ws_st_f1 + Int64(rb) * Int64(4), Int32(1)
                                )
                                is_last = (
                                    (old_st & Int32(_ST_FC1_MASK)) + Int32(1) == fc1_tpb_f1
                                ).to(Int32)
                                st_shared_i32(smem_base + Int32(self.ctrl_off + 16), is_last)
                            cute.arch.sync_threads()
                            if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
                                self._run_fused_act_block(
                                    get_ptr_as_int64(fc1, Int64(0)),
                                    get_ptr_as_int64(activated, Int64(0)),
                                    intermediate_rotations,
                                    combined_expert,
                                    route_lane,
                                    valid_rows,
                                    warp_id,
                                    lane,
                                )
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    _atomic_add_acq_rel_gpu_i32(
                                        get_ptr_as_int64(fc2_scratch, Int64(0))
                                        + Int64(self.ws_state_off)
                                        + Int64(rb) * Int64(4),
                                        Int32(_ST_ACT_READY),
                                    )

        if pdl_signaled == Int32(0):
            cute.arch.griddepcontrol_launch_dependents()

        cute.arch.sync_threads()
        ws_ex = get_ptr_as_int64(workspace, Int64(0))
        if tid == Int32(0):
            old_exit = _atomic_add_acq_rel_gpu_i32(
                ws_ex + Int64(_F2_WS_EXIT_COUNT * 4), Int32(1)
            )
            st_shared_i32(
                smem_base + Int32(self.ctrl_off + 16),
                (old_exit + Int32(1) == persistent_ctas).to(Int32),
            )
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(self.ctrl_off + 16)) != Int32(0):
            if tid < Int32(_F2_WS_HDR_LEN):
                _st_global_relaxed_gpu_i32(ws_ex + Int64(tid) * Int64(4), Int32(0))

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
        fc2_scratch: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        raw_topk_ids: cute.Tensor,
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
        self._persistent_body(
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
            fc2_scratch,
            intermediate_rotations,
            workspace,
            raw_topk_ids,
            descriptor_map,
            global_to_combined,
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
            None,
        )

    @cute.kernel
    def persistent_kernel_live(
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
        fc2_scratch: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        workspace: cute.Tensor,
        raw_topk_ids: cute.Tensor,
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
        live_rows_ptr: cute.Pointer,
    ):
        self._persistent_body(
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
            fc2_scratch,
            intermediate_rotations,
            workspace,
            raw_topk_ids,
            descriptor_map,
            global_to_combined,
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
            live_rows_ptr,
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
        t0_e = Int64(tier0_num_experts)
        t1_e = Int64(tier1_num_experts)
        tot_e = t0_e + t1_e
        h16 = Int64(self.hidden_size // 16)
        i16 = Int64(self.intermediate_size // 16)
        u0 = Int64(self.spec0.tile_u32)
        u1 = Int64(self.spec1.tile_u32)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        rotation_input = flat(rotation_input_ptr, Int64(active_m) * Int64(self.hidden_size))
        gate_suh = flat(gate_suh_ptr, tot_e * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, tot_e * Int64(self.hidden_size))
        t0_w13 = flat(t0_w13_ptr, (Int64(tier0_gate_experts) + Int64(tier0_up_experts)) * h16 * i16 * u0)
        t0_w2 = flat(t0_w2_ptr, Int64(tier0_fc2_experts) * i16 * h16 * u0)
        t0_w13_global = flat(t0_w13_global_ptr, (Int64(tier0_gate_experts) + Int64(tier0_up_experts)) * Int64(self.intermediate_size))
        t0_w2_global = flat(t0_w2_global_ptr, Int64(tier0_fc2_experts) * Int64(self.hidden_size))
        t1_w13 = flat(t1_w13_ptr, (Int64(tier1_gate_experts) + Int64(tier1_up_experts)) * h16 * i16 * u1)
        t1_w2 = flat(t1_w2_ptr, Int64(tier1_fc2_experts) * i16 * h16 * u1)
        t1_w13_global = flat(t1_w13_global_ptr, (Int64(tier1_gate_experts) + Int64(tier1_up_experts)) * Int64(self.intermediate_size))
        t1_w2_global = flat(t1_w2_global_ptr, Int64(tier1_fc2_experts) * Int64(self.hidden_size))
        intermediate_rotations = flat(
            intermediate_rotations_ptr, tot_e * Int64(3 * self.intermediate_size)
        )
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * tot_e)
        global_to_combined = flat(global_to_combined_ptr, Int64(route_num_experts))

        runtime_sms = grid_x // Int32(self.blocks_per_sm)
        if runtime_sms < Int32(1):
            runtime_sms = Int32(1)
        persistent_ctas = runtime_sms * Int32(self.persistent_ctas_per_sm)

        if cutlass.const_expr(live_rows_ptr is None):
            self.persistent_kernel(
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
                fc2_scratch,
                intermediate_rotations,
                workspace,
                raw_topk_ids,
                descriptor_map,
                global_to_combined,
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
                block=[self.cta_threads, 1, 1],
                min_blocks_per_mp=self.persistent_ctas_per_sm,
                use_pdl=True,
                stream=stream,
            )
        else:
            self.persistent_kernel_live(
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
                fc2_scratch,
                intermediate_rotations,
                workspace,
                raw_topk_ids,
                descriptor_map,
                global_to_combined,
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
                live_rows_ptr,
            ).launch(
                grid=(persistent_ctas, 1, 1),
                block=[self.cta_threads, 1, 1],
                min_blocks_per_mp=self.persistent_ctas_per_sm,
                use_pdl=True,
                stream=stream,
            )
