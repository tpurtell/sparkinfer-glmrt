"""Dedicated CuTe DSL FITQ warp-specialized INT8 (A8) routed-MoE prefill engine.

100% CuTe DSL (zero Triton compute kernels). Strictly opt-in for
``trellis_codebook == "fitq"`` with ``warp_specialized=True, activations="a8"``
and ``a8_schedule != "retrofit"``, leaving MCG, MUL1, exact FITQ A16, and
``a8_schedule="retrofit"`` cubins 100% byte-identical.

Round 3 architecture (SM120 RTX PRO 6000 + SM121 GB10 Spark):
1. Paired ``M=64, N=256`` fused FC1+Act kernel (``ws_fc1_act_a8_kernel``;
   ``N=128`` fallback when ``intermediate_size % 256 != 0``):
   - Computes ``gate[0..N]`` then ``up[0..N]`` per CTA with full ``N=256`` width
     (native ``gate_tier != up_tier`` heterogeneous projection support).
   - Stores pre-row-scale intermediate ``gate`` in SMEM as compact per-32-col
     signed 10-bit + round-up BF16 scale (``21,504 B`` for ``64 x 256``),
     applying exact FP32 ``grs * gscale`` after unpack for ``up_rows=4``
     (all 8 consumer warps active in parallel).
   - **SM121 in-tile producer** (``ws_prerotate_a8=False``): dedicated
     ``2 x 4,096 B`` zero-bank-conflict ``cp.async.cg.L2::128B`` raw ``BF16 X``
     ring overlapped with 8-threads/row packed-FP16 H128 (``_a8_rot16_h2``,
     branch-guarded tiny-input lift for full ``5e-5`` accuracy with zero
     hot-path prescale cost, ``a_stages=2, bc_stages=4``).
   - **SM120 / ``broadcast_suh`` hoisted prerotation** (``ws_prerotate_a8=True``):
     exact power-of-2 BF16 pre-normalized quarter-row H128 (``_a8_rot32_h2``)
     aliasing ``rotation_up`` -> ``rotation_gate`` and unlocking ``a_stages=3,
     bc_stages=4`` in FC1.
   - **Shared FC1 rotation** (``shared_fc1_rotation=True``, needs ``broadcast_suh``:
     one SUH for every expert and both projections, as MC-FITQ checkpoints ship it):
     ``ws_token_quant_rot16_a8_kernel`` quantizes each token once into one INT8 row
     (``H`` bytes + ``H/128`` float2 meta) with the in-tile ``_a8_rot16_h2`` numerics, so
     the output is bit-identical to the SM121 in-tile producer while FC1 gathers INT8
     rows straight from L2 for both projections (GB10 m2752 FC1 8.5 -> 6.0 ms).
   - **Merged waves** (``row_addresses=True``, every FC1 rotation mode): ``rotation_input``
     and ``output`` are Int64 tables of absolute row byte addresses, so two queued units run
     as one launch with one FC1 weight pass and every member row keeps its singleton bits.
     On SM121 a wave whose FC2 accumulator bank would not stay in L2 runs FC2 as two
     token-range passes (GB10 GLM Flash TP2 K4, against two singleton launches: 2 x 2752
     rows about 21 -> 16 ms, 2 x 4096 rows about 25 -> 22 ms).
   - Emits tight 16B-aligned L2-warm ``activated`` rows (``(I + I//16 + 15) & ~15``)
     and computes per-token shared exponent ``tok_exp[tok]`` via
     ``red.relaxed.gpu.global.max.u32`` for overflow-free fixed-point FC2 reduction.
2. Eliminated ``buffers.fc2`` DRAM round-trip via exact associative fixed-point
   direct-reduce FC2 (``ws_fc2_a8_kernel``, ``red.relaxed.gpu.global.add.s32``):
   - Zero-bank-conflict 4-row FP32 SMEM transpose -> exact FP32 H128 +
     ``down_svh * topk_weights`` -> coalesced 128B ``REDG.S32`` into L2-resident
     ``workspace`` accumulator (mathematically associative/commutative: bitwise
     identical across CTA schedules and shuffled ``topk_ids`` column order,
     zero 9-bit FC2 quantization error).
   - **SM121 (`in_kernel_finalize=True`)**: slice-outer scheduling over a
     ``4 MiB`` L2-pinned accumulator ring with multi-CTA cooperative
     help-to-finalize (writes final output, zeroes ``accum`` in L2, releases
     ring slot; ``FitqTopKSumA8Kernel`` becomes a 0.0 us no-op).
   - **SM120 (`in_kernel_finalize=False`)**: route-block-outer scheduling into
     L2-resident ``32 MiB`` accumulator (`activated` read once), finalized and
     self-zeroed by 1-CTA-per-token ``FitqTopKSumA8Kernel.kernel_finalize``.
"""

from __future__ import annotations

import math
import struct
from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import OptLevel
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint64, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics import (
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2,
    f16x2_to_f32x2,
    fmax_f32,
    get_ptr_as_int64,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_u32_l2hint,
    st_global_v2_u32,
    st_global_v2_u32_l2hint,
    st_global_v4_f32,
    st_global_v4_u32,
    st_shared_f32,
    st_shared_i32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.gemm.trellis_linear._fitq import (
    FITQ_CENTRE2,
    FITQ_OUTPUT_UNIT_BITS,
    FITQ_T4,
    FITQ_Q4K6,
    FITQ_Q4K6_CENTRE,
    FITQ_T6,
    fitq_lane_decode_consts,
    fitq_lane_words,
    fitq_native_s8,
    fitq_q_lane_consts,
    fitq_q_lane_words,
    fitq_q_to_s8x4x2,
    fitq_split_to_s8x4x2_hoisted,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
    fitq_syav_windows_to_s8x4x2,
)
from b12x.moe._shared.trellis_codebooks import (
    FITQ,
    FITQ_Q4K6_KEY,
    FITQ_A16_LAYOUTS,
    FITQ_Q_STREAM_BITS,
    FITQ_Q_WIDTHS,
    normalize_mixed_codebook,
)
from b12x.moe._shared.kernels.activations import (
    CLAMPED_RELU2,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
    is_gated_moe_activation,
)

from .fitq_sm120_a8_m128 import (
    CoopSM120M128A8Mixin,
    _SM120_M128_A8_OVERRIDE,
    compute_sm120_m128_fc1_layout,
    compute_sm120_m128_fc2_layout,
)
from .kernel import (
    W4A16TopKSumCompileResult,
    _had_bfly_quad_fma,
    _lane_bit_sign_f32,
    _pack_f32x2_to_bf16x2_exact,
)
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _CLAIM_SLOTS,
    _MAX_BC_STAGES,
    _PRODUCER_THREADS,
    _TILE_STAGES,
    _atom_add_acq_rel_gpu,
    _atom_add_relaxed_gpu,
    _consumer_bar_sync,
    _consumer_bar_sync_128,
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _fence_proxy_async_shared_cta,
    _mbar_arrive,
    _mbar_arrive_expect_tx,
    _mbar_init,
    _mbar_wait,
    _producer_bar_sync,
    _st_relaxed_gpu_u32,
)
from .ws_a8 import (
    A8_MAGIC_BITS,
    a8_rescale,
    dp4a_s8_ones,
    f32x4_to_s8x4,
    imma_m16n8k32_s8,
    prmt_b32,
    st_shared_v2_u32_a8,
)

_RS_H128 = 0.088388347648  # 1 / sqrt(128)
_RS_H128_DIV_127 = _RS_H128 / 127.0
_INV_511 = 1.0 / 511.0
_FITQ_TOPK_SUM_A8_CACHE: dict[tuple[object, ...], W4A16TopKSumCompileResult] = {}

# FC2 magnitude bounds use 57 times the T4 output factor or 120 times
# the whole Q4K6 unit for q - 120 fragments. Keys are the FITQ markers.
FITQ_WS_A8_OUTPUT_UNIT = {
    4: struct.unpack("<f", struct.pack("<I", FITQ_OUTPUT_UNIT_BITS[FITQ_T4]))[0],
    FITQ_Q4K6_KEY: struct.unpack("<f", struct.pack("<I", FITQ_OUTPUT_UNIT_BITS[FITQ_Q4K6]))[0],
}
FITQ_WS_A8_CENTRE2 = {
    4: int(FITQ_CENTRE2[FITQ_T4]),
}
# FITQ SyAv (t2/t3) tiers: INT8 fragments q - 128 (|.| <= 128) plus the zero point
# 421/256 = 128 - centre per unit of sum_k x, under the row factor srow * unit:
#   T2/T3: (128 + 421/256) * unit, an upper bound of max |q - centre| * unit.
FITQ_WS_A8_SYAV_ZERO_POINT = 421.0 / 256.0
FITQ_WS_A8_SYAV_BITS = (2, 3)
FITQ_WS_A8_CODE_MAX_MAG = {
    4: FITQ_WS_A8_CENTRE2[4] * FITQ_WS_A8_OUTPUT_UNIT[4],
}
FITQ_WS_A8_CODE_MAX_MAG[FITQ_Q4K6_KEY] = FITQ_Q4K6_CENTRE * float(FITQ_WS_A8_OUTPUT_UNIT[FITQ_Q4K6_KEY])
# Stored bits per weight of every code the A8 K loops decode.
_FITQ_WS_A8_CODE_BITS = {
    FITQ_T4: 4, FITQ_Q4K6: 6,
    **{spec.code: key for key, spec in FITQ_A16_LAYOUTS.items()},
    **{FITQ_Q_WIDTHS[key]: bits for key, bits in FITQ_Q_STREAM_BITS.items()},
}


def fitq_ws_a8_code(code: str, bits: int) -> str:
    """``code`` if the A8 K loops decode it from ``bits``-wide tiles. Tile widths are shared
    between codes, so a code without its own decode is refused, never decoded as another."""
    if _FITQ_WS_A8_CODE_BITS.get(code) != bits:
        raise ValueError(f"FITQ WS A8 has no decode for code {code!r} at K={bits}")
    return code


# Conservative FP32 rounding floor absorbing K-loop sum, T6 2*facc+rb recentering, H128,
# 1/sqrt(128), srow/svh/wt products, and float rounding before cvt.rni. For larger K
# (intermediate_size > 4096), compute_fitq_ws_a8_accum_shift scales above this floor via
# 1 + 4*(I+64)*2^-24, and both eligibility and shift certification cap I at
# FITQ_WS_A8_MAX_INTERMEDIATE_SIZE.
FITQ_WS_A8_FP32_SAFETY = 1.001
FITQ_WS_A8_MAX_INTERMEDIATE_SIZE = 65536
# Runtime accum_shift bounds: accum_shift >= -125 guarantees q_shift = accum_shift + 127 - e_max
# >= -252 for every finite FP32 e_max <= 254, covered losslessly by the two-factor normal FP32
# power-of-2 split (s0, s1 in [2^{-126}, 2^{-63}]).
FITQ_WS_A8_MIN_ACCUM_SHIFT = -125
FITQ_WS_A8_MAX_ACCUM_SHIFT = 126

# Tile header word count (16 int32s = 64 B, 16-byte aligned; holds dual gate+up meta for FC1).
_FITQ_TILE_HEADER_WORDS = 16
# Register split for 384-thread CTAs: 128*112 + 256*192 = 63,488 <= 65,536.
_FITQ_PRODUCER_REGS = 112
_FITQ_CONSUMER_REGS = 192
# Double-buffered 16-row coalesced L2::128B cp.async raw BF16 ring: 2 x 4096 B = 8192 B.
_RAW_SLAB_BYTES = 4096
_RAW_RING_BYTES = 2 * _RAW_SLAB_BYTES
# The FC2 slice accumulator bank one pass keeps beside the weight stream in GB10's 24 MiB L2
# (two-tile slices of 256-wide tiles: 2 KiB per token, so 6144 rows).
_FC2_L2_ACCUM_BYTES = 12 << 20

# Packed FP16 H128 + quantize constants.
_A8_H2_ONE = 0x3C003C00       # (+1.0, +1.0)
_A8_H2_NEG_ONE = 0xBC00BC00   # (-1.0, -1.0)
_A8_H2_ABS_MASK = 0x7FFF7FFF
_A8_H2_LIFT = 0x6C006C00      # (4096.0, 4096.0)


# ---------------------------------------------------------------------------
# Inline PTX helpers (packed FP16 H128, 9/10-bit pack/unpack, cp.async)
# ---------------------------------------------------------------------------


def _asm(ret, args, text, constraints, *, side_effects=False, loc=None, ip=None):
    return llvm.inline_asm(
        ret,
        args,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _make_h2_binary(opname: str):
    @dsl_user_op
    def op(a, b, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                f"{opname} $0, $1, $2;",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    return op


_h2_add = _make_h2_binary("add.rn.f16x2")
_h2_sub = _make_h2_binary("sub.rn.f16x2")
_h2_mul = _make_h2_binary("mul.rn.f16x2")
_h2_max = _make_h2_binary("max.f16x2")
_b32_and = _make_h2_binary("and.b32")
_bf16x2_mul = _make_h2_binary("mul.rn.bf16x2")
_u32_max = _make_h2_binary("max.u32")


@dsl_user_op
def _bf16x2_max_abs(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 x; and.b32 x, $2, 0x7fff7fff; max.bf16x2 $0, $1, x; }",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_max_halves(a: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 lo, hi; and.b32 lo, $1, 0xffff; shr.u32 hi, $1, 16; max.u32 $0, lo, hi; }",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fabs_f32(v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [Float32(v).ir_value(loc=loc, ip=ip)], "abs.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _f32_to_s32_rni(v: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [Float32(v).ir_value(loc=loc, ip=ip)], "cvt.rni.s32.f32 $0, $1;", "=r,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _f32_to_s64_rni(v: Float32, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(T.i64(), [Float32(v).ir_value(loc=loc, ip=ip)], "cvt.rni.s64.f32 $0, $1;", "=l,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _s32_to_f32_rn(v: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [Int32(v).ir_value(loc=loc, ip=ip)], "cvt.rn.f32.s32 $0, $1;", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _s32_bits_as_f32(v: Int32, *, loc=None, ip=None) -> Float32:
    """The INT32 ``v`` carried bit for bit in an FP32 metadata word."""
    return Float32(
        _asm(T.f32(), [Int32(v).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _s32_bits_to_f32_rn(v: Uint32, *, loc=None, ip=None) -> Float32:
    """FP32 value of the INT32 whose bits are ``v`` (exact for ``|v| < 2^24``)."""
    return Float32(
        _asm(T.f32(), [Uint32(v).ir_value(loc=loc, ip=ip)], "cvt.rn.f32.s32 $0, $1;", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _s64_to_f32_rn(v: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [Int64(v).ir_value(loc=loc, ip=ip)], "cvt.rn.f32.s64 $0, $1;", "=f,l", loc=loc, ip=ip)
    )


@dsl_user_op
def _red_add_s32(addr: Int64, val: Int32, *, retain=False, loc=None, ip=None):
    # On GB10 the full segment accumulator spans 16 MiB of the 24 MiB L2.
    # Prioritize it over streaming route activations until slice finalization.
    op = "red.relaxed.gpu.global.add.s32 [$0], $1;"
    if retain:
        op = ("{ .reg .b64 p; createpolicy.fractional.L2::evict_last.b64 p, 1.0; "
              "red.relaxed.gpu.global.L2::cache_hint.add.s32 [$0], $1, p; }")
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        op,
        "l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_add_s64(addr: Int64, val: Int64, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.add.u64 [$0], $1;",
        "l,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_max_u32(addr: Int64, val: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.max.u32 [$0], $1;",
        "l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_relaxed_gpu_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.u32 $0, [$1];",
            "=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.s32 $0, [$1];",
            "=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_s64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.s64 $0, [$1];",
            "=l,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_s32(addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.s32 [$0], $1;",
        "l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_s64(addr: Int64, val: Int64, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.s64 [$0], $1;",
        "l,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v4_f32_l2hint(
    addr: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32, policy: Uint64, *, loc=None, ip=None
):
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
        ],
        "st.global.L2::cache_hint.v4.f32 [$0], {$1, $2, $3, $4}, $5;",
        "l,f,f,f,f,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_gpu_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_release_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _h2_fma(a, b, c, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c)],
            "fma.rn.f16x2 $0, $1, $2, $3;",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _h2_butterfly(a, *, loc=None, ip=None) -> Uint32:
    """(lo + hi, lo - hi) of one packed f16x2 pair."""
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 s, k;\n"
            "shf.l.wrap.b32 s, $1, $1, 16;\n"
            "mov.b32 k, 0xBC003C00;\n"
            "fma.rn.f16x2 $0, $1, k, s; }",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _h2_pair_scale_to_s8x4(lo, hi, inv2, *, loc=None, ip=None) -> Uint32:
    """Two f16x2 words (k 2t,2t+1 and 2t+8,2t+9) -> int8x4 in IMMA K order."""
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (lo, hi, inv2)],
            "{ .reg .b32 c, x, y;\n"
            "mov.b32 c, 0x66006600;\n"
            "fma.rn.f16x2 x, $1, $3, c;\n"
            "fma.rn.f16x2 y, $2, $3, c;\n"
            "prmt.b32 $0, x, y, 0x6420; }",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fast_sigmoid_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Fast 3-instruction ``1 / (1 + exp(-x))`` with zero IEEE div CALL."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 t, e, d;\n"
            "mul.rn.f32 t, $1, 0fBFB8AA3B;\n"
            "ex2.approx.ftz.f32 e, t;\n"
            "add.rn.f32 d, e, 0f3F800000;\n"
            "rcp.approx.ftz.f32 $0, d; }",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_all_i32(cond: Int32, *, loc=None, ip=None) -> Int32:
    """Warp-uniform predicate via ``vote.sync.all.pred``."""
    return Int32(
        _asm(
            T.i32(),
            [Int32(cond).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p, q;\n"
            "setp.ne.b32 p, $1, 0;\n"
            "vote.sync.all.pred q, p, 0xffffffff;\n"
            "selp.s32 $0, 1, 0, q; }",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_127(amax: Float32, *, loc=None, ip=None) -> Float32:
    """Branchless ``126.9995 / amax`` when normal positive ``amax`` else ``0.0``."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 r; .reg .pred p;\n"
            "setp.gt.f32 p, $1, 0f00800000;\n"
            "rcp.approx.ftz.f32 r, $1;\n"
            "mul.rn.f32 r, r, 0f42FDFFBE;\n"
            "selp.f32 $0, r, 0f00000000, p; }",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_div_f32(num: Float32, den: Float32, *, loc=None, ip=None) -> Float32:
    """Branchless ``num / den`` via ``rcp.approx.ftz`` when normal positive ``den`` else ``0.0``."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(num).ir_value(loc=loc, ip=ip), Float32(den).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 r; .reg .pred p;\n"
            "setp.gt.f32 p, $2, 0f00800000;\n"
            "rcp.approx.ftz.f32 r, $2;\n"
            "mul.rn.f32 r, $1, r;\n"
            "selp.f32 $0, r, 0f00000000, p; }",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax_abs_f32(acc: Float32, val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(acc).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 a; abs.f32 a, $2; max.f32 $0, $1, a; }",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_as_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(T.i32(), [Float32(val).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _f32_to_bf16_ceil(val: Float32, *, loc=None, ip=None):
    """Round non-negative FP32 UP to BF16, returning ``(bf16_u32_lo16, exact_f32)``."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 u, up; .reg .pred p;\n"
        "setp.gt.f32 p, $2, 0f00800000;\n"
        "mov.b32 u, $2;\n"
        "add.u32 up, u, 0x0000ffff;\n"
        "and.b32 up, up, 0xffff0000;\n"
        "selp.b32 up, up, 0, p;\n"
        "shr.u32 $0, up, 16;\n"
        "mov.b32 $1, up; }",
        "=r,=f,f",
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_u16(addr: Int32, val: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.shared.u16 [$0], h; }",
        "r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_bf16_as_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    """Load BF16 from SMEM and shift left 16 bits -> exact FP32 (zero underflow)."""
    return Float32(
        _asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 h; .reg .u32 u; ld.shared.u16 h, [$1]; cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async16_zfill(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async8_zfill(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 8, $2;",
        "r,l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32x4_to_s10x4(v0, v1, v2, v3, inv, *, loc=None, ip=None):
    """Quantize 4 FP32 values (cols 2q,2q+1, 8+2q,8+2q+1) to signed 10-bit ``[-511..511]``.

    Returns ``(hi_s8x4, lo_2b_bits)`` where ``lo_2b_bits`` places the 2 LSBs at
    bit offsets ``0, 2, 16, 18`` so shifting by ``4*q`` and OR-reducing across
    ``q=0..3`` packs all 16 columns' 2-bit LSBs in exact column order into 1 ``uint32``.
    """
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Float32(x).ir_value(loc=loc, ip=ip) for x in (v0, v1, v2, v3, inv)],
        "{ .reg .f32 fa, fb, fc, fd; .reg .b32 m, a, b, c, d, p, q, l0, l1, l2, l3;\n"
        "mov.b32 m, 0x4B400000;\n"
        "fma.rn.f32 fa, $2, $6, m;\n"
        "fma.rn.f32 fb, $3, $6, m;\n"
        "fma.rn.f32 fc, $4, $6, m;\n"
        "fma.rn.f32 fd, $5, $6, m;\n"
        "mov.b32 a, fa; mov.b32 b, fb; mov.b32 c, fc; mov.b32 d, fd;\n"
        "and.b32 l0, a, 3; and.b32 l1, b, 3; and.b32 l2, c, 3; and.b32 l3, d, 3;\n"
        "shl.b32 l1, l1, 2; shl.b32 l2, l2, 16; shl.b32 l3, l3, 18;\n"
        "or.b32 l0, l0, l1; or.b32 l2, l2, l3; or.b32 $1, l0, l2;\n"
        "shr.u32 a, a, 2; shr.u32 b, b, 2; shr.u32 c, c, 2; shr.u32 d, d, 2;\n"
        "prmt.b32 p, a, b, 0x0040;\n"
        "prmt.b32 q, c, d, 0x0040;\n"
        "prmt.b32 $0, p, q, 0x5410; }",
        "=r,=r,f,f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _s10x4_scaled_to_f32x4(hi_s8x4: Uint32, lo_8b: Uint32, scale: Float32, *, loc=None, ip=None):
    """Exact zero-I2F unpack of 4 signed 10-bit values ``(4*hi + lo) * scale``."""
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Uint32(hi_s8x4).ir_value(loc=loc, ip=ip),
            Uint32(lo_8b).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 u, b0, b1, b2, b3, l0, l1, l2, l3, k;\n"
        ".reg .f32 f0, f1, f2, f3;\n"
        "xor.b32 u, $4, 0x80808080;\n"
        "mov.b32 k, 0x4b400000;\n"
        "bfe.u32 b0, u, 0, 8; bfe.u32 b1, u, 8, 8;\n"
        "bfe.u32 b2, u, 16, 8; bfe.u32 b3, u, 24, 8;\n"
        "bfe.u32 l0, $5, 0, 2; bfe.u32 l1, $5, 2, 2;\n"
        "bfe.u32 l2, $5, 4, 2; bfe.u32 l3, $5, 6, 2;\n"
        "shl.b32 b0, b0, 2; shl.b32 b1, b1, 2; shl.b32 b2, b2, 2; shl.b32 b3, b3, 2;\n"
        "or.b32 b0, b0, l0; or.b32 b1, b1, l1; or.b32 b2, b2, l2; or.b32 b3, b3, l3;\n"
        "or.b32 b0, b0, k; or.b32 b1, b1, k; or.b32 b2, b2, k; or.b32 b3, b3, k;\n"
        "mov.b32 f0, b0; mov.b32 f1, b1; mov.b32 f2, b2; mov.b32 f3, b3;\n"
        "sub.rn.f32 f0, f0, 0f4b400200;\n"
        "sub.rn.f32 f1, f1, 0f4b400200;\n"
        "sub.rn.f32 f2, f2, 0f4b400200;\n"
        "sub.rn.f32 f3, f3, 0f4b400200;\n"
        "mul.rn.f32 $0, f0, $6;\n"
        "mul.rn.f32 $1, f1, $6;\n"
        "mul.rn.f32 $2, f2, $6;\n"
        "mul.rn.f32 $3, f3, $6; }",
        "=f,=f,=f,=f,r,r,f",
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _had128_quad_unscaled_branchless(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32,
    sg0: Float32, sg1: Float32, sg2: Float32, sg3: Float32, sg4: Float32,
):
    """Unnormalized H128 across one warp (4 elems/lane); caller folds ``1/sqrt(128)`` into scale."""
    s0 = v0 + v1
    d0 = v0 - v1
    s1 = v2 + v3
    d1 = v2 - v3
    h0 = s0 + s1
    h1 = d0 + d1
    h2 = s0 - s1
    h3 = d0 - d1
    sgs = (sg0, sg1, sg2, sg3, sg4)
    for i in cutlass.range_constexpr(5):
        st = 1 << i
        p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
        p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
        p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
        h0, h1, h2, h3 = _had_bfly_quad_fma(h0, h1, h2, h3, p0, p1, p2, p3, sgs[i])
    return h0, h1, h2, h3


@cute.jit
def _bf16_prenorm_scales(m_u32: Uint32):
    """Exact power-of-2 BF16 pre-normalization scaling max |x| into [16.0, 32.0).

    Guarantees post-H128 amax lies in [16.0, 4096.0] (100% normal FP16 with zero
    subnormals, zero overflow, and zero tiny-lift branches) for all normal BF16 inputs
    from ~1e-36 to ~1e+36.
    """
    exp_i = Int32((m_u32 >> Uint32(7)) & Uint32(0xFF))
    pre_exp = Int32(258) - exp_i
    pre_exp = cutlass.select_(
        pre_exp < Int32(1),
        Int32(1),
        cutlass.select_(pre_exp > Int32(254), Int32(254), pre_exp),
    )
    pre_u16 = Uint32(pre_exp) << Uint32(7)
    pre_bf16x2 = cutlass.select_(
        exp_i > Int32(0), pre_u16 | (pre_u16 << Uint32(16)), Uint32(0)
    )
    inv_pre_exp = Int32(254) - pre_exp
    inv_pre_f32 = u32_as_f32(Uint32(inv_pre_exp) << Uint32(23))
    unscale = cutlass.select_(
        exp_i > Int32(0), inv_pre_f32 * Float32(_RS_H128), Float32(0.0)
    )
    return pre_bf16x2, unscale


@cute.jit
def _tok_exp_to_int_scales(e_max: Uint32, accum_shift: Int32):
    """Exact normal-FP32 power-of-2 scaling factors ``(s0, s1, q0, q1)`` for FC2 reduction.

    Given ``e_max`` (biased FP32 exponent in ``[1, 254]`` with subnormals lifted to ``1``,
    or ``0`` when all route contributions are zero) and runtime-certified ``accum_shift``:
      - ``q_shift = accum_shift + 127 - e_max``
      - Clamped to ``[-252, +126]``: clamping DOWN at ``+126`` only shrinks values (never
        violates the overflow bound). The bind-time check rejects shifts below
        -125, so even at ``e_max = 254`` the lower clamp never raises the exponent.
      - When ``q_shift >= -126``: single factor ``(2^{q_shift}, 1.0, q_shift, 0)``.
      - When ``q_shift < -126``: balanced two-factor split into two normal FP32 powers of 2
        ``q0, q1 in [-126, -63]`` with ``q0 + q1 == q_shift`` (NEVER clamped upward to -120!).
    """
    e_i = Int32(e_max)
    q_shift = accum_shift + Int32(127) - e_i
    q_clamped = cutlass.select_(
        q_shift < Int32(-252),
        Int32(-252),
        cutlass.select_(q_shift > Int32(126), Int32(126), q_shift),
    )
    need_split = q_clamped < Int32(-126)
    neg_q = Int32(0) - q_clamped
    q0_split = Int32(0) - (neg_q >> Int32(1))
    q1_split = q_clamped - q0_split
    q0 = cutlass.select_(need_split, q0_split, q_clamped)
    q1 = cutlass.select_(need_split, q1_split, Int32(0))
    s0 = cutlass.select_(
        e_i > Int32(0),
        u32_as_f32(Uint32(Int32(127) + q0) << Uint32(23)),
        Float32(0.0),
    )
    s1 = cutlass.select_(
        e_i > Int32(0),
        u32_as_f32(Uint32(Int32(127) + q1) << Uint32(23)),
        Float32(0.0),
    )
    return s0, s1, q0, q1


@cute.jit
def _tok_exp_from_int_scales(e_max: Uint32, accum_shift: Int32):
    """Exact reciprocal normal-FP32 power-of-2 restore factors ``(r0, r1, q1)`` for finalize."""
    e_i = Int32(e_max)
    q_shift = accum_shift + Int32(127) - e_i
    q_clamped = cutlass.select_(
        q_shift < Int32(-252),
        Int32(-252),
        cutlass.select_(q_shift > Int32(126), Int32(126), q_shift),
    )
    need_split = q_clamped < Int32(-126)
    neg_q = Int32(0) - q_clamped
    q0_split = Int32(0) - (neg_q >> Int32(1))
    q1_split = q_clamped - q0_split
    q0 = cutlass.select_(need_split, q0_split, q_clamped)
    q1 = cutlass.select_(need_split, q1_split, Int32(0))
    r0 = cutlass.select_(
        e_i > Int32(0),
        u32_as_f32(Uint32(Int32(127) - q0) << Uint32(23)),
        Float32(0.0),
    )
    r1 = cutlass.select_(
        e_i > Int32(0),
        u32_as_f32(Uint32(Int32(127) - q1) << Uint32(23)),
        Float32(0.0),
    )
    return r0, r1, q1


@cute.jit
def _a8_rot32_h2(xs, sw, unscale: Float32, lane: Int32, emit_t6_bias: cutlass.Constexpr,
                 emit_row_sum: cutlass.Constexpr = False):
    """Packed-FP16 quarter-row H128 + IMMA-order INT8 quantize (32 K elems/thread, 2 shuffles).

    The second metadata word is the T6 bias, or (``emit_row_sum``, FITQ SyAv) the
    exact INT32 sum of the block's INT8 values carried in FP32 bits."""
    w = [_h2_mul(xs[i], sw[i]) for i in range(16)]
    for bi in cutlass.range_constexpr(2):
        sgn = cutlass.select_(
            ((lane >> Int32(bi)) & Int32(1)) != Int32(0),
            Uint32(_A8_H2_NEG_ONE),
            Uint32(_A8_H2_ONE),
        )
        for i in cutlass.range_constexpr(16):
            w[i] = _h2_fma(w[i], sgn, cute.arch.shuffle_sync_bfly(w[i], offset=1 << bi))
    for i in cutlass.range_constexpr(16):
        w[i] = _h2_butterfly(w[i])
    for bi in cutlass.range_constexpr(4):
        b = 1 << bi
        for i in cutlass.range_constexpr(16):
            if cutlass.const_expr((i & b) == 0):
                lo = w[i]
                hi = w[i | b]
                w[i] = _h2_add(lo, hi)
                w[i | b] = _h2_sub(lo, hi)
    m = _b32_and(w[0], Uint32(_A8_H2_ABS_MASK))
    for i in cutlass.range_constexpr(1, 16):
        m = _h2_max(m, _b32_and(w[i], Uint32(_A8_H2_ABS_MASK)))
    m0, m1 = f16x2_to_f32x2(m)
    amax = fmax_f32(m0, m1)
    for bi in cutlass.range_constexpr(2):
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << bi))
    inv = _rcp_approx_127(amax)
    inv2 = pack_f32x2_to_f16x2(inv, inv)
    inv_r, _inv_hi = f16x2_to_f32x2(inv2)
    a_sc = _rcp_approx_div_f32(unscale, inv_r)
    q = []
    for ch in cutlass.range_constexpr(2):
        for t in cutlass.range_constexpr(4):
            q.append(_h2_pair_scale_to_s8x4(w[8 * ch + t], w[8 * ch + t + 4], inv2))
    bias = Float32(0.0)
    if cutlass.const_expr(emit_t6_bias):
        s_sum = Int32(0)
        for i in cutlass.range_constexpr(8):
            s_sum = dp4a_s8_ones(q[i], s_sum)
        for bi in cutlass.range_constexpr(2):
            s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << bi)
        bias = -Float32(s_sum) * a_sc
    if cutlass.const_expr(emit_row_sum):
        s_sum = Int32(0)
        for i in cutlass.range_constexpr(8):
            s_sum = dp4a_s8_ones(q[i], s_sum)
        for bi in cutlass.range_constexpr(2):
            s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << bi)
        bias = _s32_bits_as_f32(s_sum)
    return q, a_sc, bias


@cute.jit
def _a8_rot16_h2(xs, sw, lane: Int32, emit_t6_bias: cutlass.Constexpr,
                 emit_row_sum: cutlass.Constexpr = False):
    """Packed-FP16 eighth-row H128 + IMMA-order INT8 quantize (16 K elems/thread, 8 regs)."""
    w = [_h2_mul(xs[i], sw[i]) for i in range(8)]
    for bi in cutlass.range_constexpr(3):
        sgn = cutlass.select_(
            ((lane >> Int32(bi)) & Int32(1)) != Int32(0),
            Uint32(_A8_H2_NEG_ONE),
            Uint32(_A8_H2_ONE),
        )
        for i in cutlass.range_constexpr(8):
            w[i] = _h2_fma(w[i], sgn, cute.arch.shuffle_sync_bfly(w[i], offset=1 << bi))
    for i in cutlass.range_constexpr(8):
        w[i] = _h2_butterfly(w[i])
    for bi in cutlass.range_constexpr(3):
        b = 1 << bi
        for i in cutlass.range_constexpr(8):
            if cutlass.const_expr((i & b) == 0):
                lo = w[i]
                hi = w[i | b]
                w[i] = _h2_add(lo, hi)
                w[i | b] = _h2_sub(lo, hi)
    m = _b32_and(w[0], Uint32(_A8_H2_ABS_MASK))
    for i in cutlass.range_constexpr(1, 8):
        m = _h2_max(m, _b32_and(w[i], Uint32(_A8_H2_ABS_MASK)))
    m0, m1 = f16x2_to_f32x2(m)
    amax = fmax_f32(m0, m1)
    for bi in cutlass.range_constexpr(3):
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << bi))
    unscale = Float32(_RS_H128)
    if amax < Float32(0.004):
        for i in cutlass.range_constexpr(8):
            w[i] = _h2_mul(w[i], Uint32(_A8_H2_LIFT))
        amax = amax * Float32(4096.0)
        unscale = Float32(_RS_H128 / 4096.0)
    inv = _rcp_approx_127(amax)
    inv2 = pack_f32x2_to_f16x2(inv, inv)
    inv_r, _inv_hi = f16x2_to_f32x2(inv2)
    a_sc = _rcp_approx_div_f32(unscale, inv_r)
    q = []
    for t in cutlass.range_constexpr(4):
        q.append(_h2_pair_scale_to_s8x4(w[t], w[t + 4], inv2))
    bias = Float32(0.0)
    if cutlass.const_expr(emit_t6_bias):
        s_sum = Int32(0)
        for i in cutlass.range_constexpr(4):
            s_sum = dp4a_s8_ones(q[i], s_sum)
        for bi in cutlass.range_constexpr(3):
            s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << bi)
        bias = -Float32(s_sum) * a_sc
    if cutlass.const_expr(emit_row_sum):
        s_sum = Int32(0)
        for i in cutlass.range_constexpr(4):
            s_sum = dp4a_s8_ones(q[i], s_sum)
        for bi in cutlass.range_constexpr(3):
            s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << bi)
        bias = _s32_bits_as_f32(s_sum)
    return q, a_sc, bias


def _resolve_target_cc() -> tuple[int, int]:
    from b12x._lib.aot_target import active_target

    aot = active_target()
    if aot is not None:
        return (int(aot.major), int(aot.minor))
    if torch.cuda.is_available():
        maj, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        return (int(maj), int(minor))
    return (12, 0)


def fitq_ws_a8_prerotate_default(
    *,
    broadcast_suh: bool,
    hidden_size: int,
    intermediate_size: int,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Default hoisted INT8 prerotation policy for FITQ WS A8.

    SM120 hoists INT8 prerotation into ``rotation_gate`` (aliasing ``rotation_up``
    and shrinking ``fc1`` to exact metadata size); SM121 streams BF16 ``X``
    directly into in-tile ``_a8_rot16_h2``. ``broadcast_suh=True`` hoists an
    O(T) token pass on both architectures.
    """
    if broadcast_suh:
        return True
    cc = _resolve_target_cc() if capability is None else capability
    return cc == (12, 0)


def normalize_fitq_ws_a8_tile_n(
    *,
    hidden_size: int,
    intermediate_size: int,
    fc1_tile_n: int,
    fc2_tile_n: int,
) -> tuple[int, int]:
    """Normalize ``(tile_fc1, tile_fc2)`` for FITQ WS A8 without rewriting explicit ``192`` tiles.

    Prefers ``N=256`` when ``128`` was requested on a 256-aligned dimension, and narrows
    uniform ``256`` to ``128`` on FC1 when ``intermediate_size`` is an odd multiple of 128
    (e.g. ``I=384``). Explicitly requested ``192`` tiles (or any tile outside ``(128, 256)``)
    are preserved untouched so the static eligibility predicate rejects them cleanly.
    """
    tile_fc1 = int(fc1_tile_n)
    tile_fc2 = int(fc2_tile_n)
    inter = int(intermediate_size)
    hidden = int(hidden_size)
    if tile_fc1 == 128 and inter % 256 == 0:
        tile_fc1 = 256
    elif tile_fc1 == 256 and inter % 256 != 0 and inter % 128 == 0:
        tile_fc1 = 128
    if tile_fc2 == 128 and hidden % 256 == 0:
        tile_fc2 = 256
    return tile_fc1, tile_fc2


def fitq_ws_a8_fused_eligibility(
    *,
    trellis_codebook: str | int,
    activations: str,
    warp_specialized: bool,
    compact_weights: bool = False,
    row_addresses: bool = False,
    direct_topk_routes: bool = False,
    coupled_hadamard: bool = False,
    paired_boundary: str | None = None,
    token_major_rotation: bool = False,
    input_format: str = "bf16",
    rotation_input_dtype: str = "bf16",
    full_rotation_output_dtype: str = "bf16",
    activation: str = "silu",
    moe_block_size: int = 64,
    fc2_moe_block_size: int | None = None,
    fc2_schedule_route_block_factor: int = 1,
    hidden_size: int = 4096,
    intermediate_size: int = 1024,
    fc1_tile_k: int = 64,
    fc2_tile_k: int = 64,
    fc1_tile_n: int = 256,
    fc2_tile_n: int = 256,
    tier0_bits: int = 4,
    tier1_bits: int = 6,
    native_pair: bool = False,
    ws_input_stages: int | None = None,
    decode_schedule: object | None = None,
    broadcast_suh: bool = False,
    prerotate: bool | None = None,
    accum_bits: int | None = None,
    fc2_ep_rows: int | None = None,
    capability: tuple[int, int] | None = None,
    sqg_xor_cheb_t12_smem: bool = False,
    weight_layout_trellis256_pair: bool = False,
    weight_layout_trellis256_proj: bool = True,
    shared_fc1_rotation: bool = False,
) -> tuple[bool, str]:
    """Single pure static eligibility predicate for FITQ WS A8 fused direct-reduce.

    Shared by ``compile_mixed_trellis`` and ``FitqMixedTrellisWSA8Kernel.__init__``.
    Returns ``(True, "eligible")`` when all static fused requirements hold, or
    ``(False, reason)`` otherwise. Never masks SMEM overflows or rewrites explicit ``192`` tiles.
    """
    try:
        codebook = normalize_mixed_codebook(trellis_codebook)
    except ValueError:
        return False, f"unsupported trellis_codebook {trellis_codebook!r}"
    if codebook != FITQ:
        return False, f"requires FITQ codebook, got {codebook!r}"
    if str(activations) != "a8":
        return False, f"requires activations='a8', got {activations!r}"
    if not bool(warp_specialized):
        return False, "requires warp_specialized=True"
    if bool(compact_weights):
        return False, "compact_weights is unsupported by FITQ WS A8 fused"
    if bool(direct_topk_routes):
        return False, "requires packed routes (direct_topk_routes=False)"
    if bool(coupled_hadamard):
        return False, "requires H128 rotation (coupled_hadamard=False)"
    if paired_boundary is not None:
        return False, "paired_boundary is unsupported by FITQ WS A8 fused"
    if bool(token_major_rotation):
        return False, "token_major_rotation is unsupported by FITQ WS A8 fused"
    if str(input_format) != "bf16":
        return False, f"requires input_format='bf16', got {input_format!r}"
    if str(rotation_input_dtype) != "bf16":
        return False, f"requires rotation_input_dtype='bf16', got {rotation_input_dtype!r}"
    if str(full_rotation_output_dtype) not in ("bf16", "fp32"):
        return (
            False,
            f"requires full_rotation_output_dtype in ('bf16', 'fp32'), got {full_rotation_output_dtype!r}",
        )
    if str(activation).strip().lower() not in ("silu", "silu_post_clamp", "situ", "relu2", CLAMPED_RELU2):
        return False, f"unsupported activation {activation!r}"
    if decode_schedule is not None:
        return False, "decode_schedule is unsupported with warp-specialized FITQ WS A8 fused"
    if ws_input_stages is not None:
        return False, "explicit ws_input_stages is unsupported by FITQ WS A8 fused"
    if bool(broadcast_suh) and prerotate is False:
        return False, "broadcast_suh=True requires prerotate=True (or None)"
    if bool(shared_fc1_rotation) and (not bool(broadcast_suh) or not is_gated_moe_activation(activation)):
        return False, "shared_fc1_rotation=True requires gated activation with broadcast_suh=True (one SUH for every expert)"
    if bool(sqg_xor_cheb_t12_smem):
        return False, "sqg_xor_cheb_t12_smem is unsupported by FITQ WS A8 fused"
    if bool(weight_layout_trellis256_pair) or not bool(weight_layout_trellis256_proj):
        return False, "requires projection-major non-pair trellis256 weights"
    t0_b, t1_b = int(tier0_bits), int(tier1_bits)
    syav_tiers = {t0_b, t1_b} <= set(FITQ_WS_A8_SYAV_BITS)
    native = native_pair and {t0_b, t1_b} <= {2, 3, 4, *FITQ_A16_LAYOUTS}
    if not ({t0_b, t1_b} <= {4, 6} or syav_tiers or native or (t0_b == t1_b and t0_b in FITQ_A16_LAYOUTS)):
        return (
            False,
            f"requires FITQ tier bits both in (4, 6) or both SyAv (2, 3), a native pair or a flat native tier, got ({t0_b}, {t1_b})",
        )
    block = int(moe_block_size)
    if block not in (16, 32, 64):
        return False, f"requires moe_block_size in (16, 32, 64), got {block}"
    if fc2_moe_block_size is not None and int(fc2_moe_block_size) != block:
        return False, f"requires fc2_moe_block_size == moe_block_size ({block})"
    if int(fc2_schedule_route_block_factor) != 1:
        return False, f"requires fc2_schedule_route_block_factor == 1, got {fc2_schedule_route_block_factor}"
    hidden = int(hidden_size)
    inter = int(intermediate_size)
    if hidden <= 0 or hidden % 128 != 0:
        return False, f"requires hidden_size > 0 divisible by 128, got {hidden}"
    if inter <= 0 or inter % 128 != 0:
        return False, f"requires intermediate_size > 0 divisible by 128, got {inter}"
    if inter > FITQ_WS_A8_MAX_INTERMEDIATE_SIZE:
        return (
            False,
            f"intermediate_size={inter} exceeds FITQ WS A8 fused K-envelope limit "
            f"({FITQ_WS_A8_MAX_INTERMEDIATE_SIZE})",
        )
    if int(fc1_tile_k) != 64 or int(fc2_tile_k) != 64:
        return False, f"requires K=64 tiles, got ({fc1_tile_k}, {fc2_tile_k})"
    tile_fc1, tile_fc2 = normalize_fitq_ws_a8_tile_n(
        hidden_size=hidden,
        intermediate_size=inter,
        fc1_tile_n=fc1_tile_n,
        fc2_tile_n=fc2_tile_n,
    )
    if tile_fc1 not in (128, 256) or inter % tile_fc1 != 0:
        return (
            False,
            f"FC1 N-tile {tile_fc1} is unsupported for intermediate_size={inter} "
            "(FITQ WS A8 fused supports whole 128/256-wide N tiles only)",
        )
    if tile_fc2 not in (128, 256) or hidden % tile_fc2 != 0:
        return (
            False,
            f"FC2 N-tile {tile_fc2} is unsupported for hidden_size={hidden} "
            "(FITQ WS A8 fused supports whole 128/256-wide N tiles only)",
        )
    fc2_n_tiles = hidden // tile_fc2
    if fc2_n_tiles > 64:
        return (
            False,
            f"FC2 N-tile count {fc2_n_tiles} exceeds FITQ WS A8 fused limit of 64 "
            f"(hidden_size={hidden}, tile_fc2={tile_fc2})",
        )
    cc = _resolve_target_cc() if capability is None else (int(capability[0]), int(capability[1]))
    if cc not in ((12, 0), (12, 1)):
        return False, f"requires target SM capability in ((12, 0), (12, 1)), got {cc}"
    ab = 32 if accum_bits is None else int(accum_bits)
    if ab not in (32, 64):
        return False, f"requires accum_bits in (32, 64), got {ab}"
    ep = 4 if fc2_ep_rows is None else int(fc2_ep_rows)
    if ep not in (2, 4):
        return False, f"requires fc2_ep_rows in (2, 4), got {ep}"
    return True, "eligible"


def compute_fitq_w2_scale_bound(
    *,
    tier0_w2_srow: torch.Tensor,
    tier1_w2_srow: torch.Tensor,
    tier0_bits: int,
    tier1_bits: int,
    down_svh: torch.Tensor,
    hidden_size: int,
    broadcast_svh: bool,
    descriptor_map: torch.Tensor | None = None,
    descriptor_bits: int = 9,
    total_experts: int | None = None,
    code_max_mag: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Compute immutable tight block-coupled FC2 weight-scale envelope once at bind time.

    ``code_max_mag`` (Q code tiers: the unit is bound data) replaces the per-width table of
    ``C_t * u_t`` with each tier's own value.

    Fails closed on any non-finite ``w2_srow`` or ``down_svh`` element.
    Returns ``(B_w2, B_eff)`` where:
      - ``B_w2  = max_{e, b} (max_{j in b} |w2_srow[e, b, j]| * max_{m in b} |down_svh[svh_e, b, m]|)``
      - ``B_eff = max_{t in {0, 1}} (C_t * u_t * B_w2_t)``
    with ``svh_e = 0`` when ``broadcast_svh=True`` else combined expert ``e``, and
    ``C_t * u_t`` the exact centered FITQ code max magnitude times output unit factor
    (``57 * u4`` for T4, ``120 * u6`` for Q4K6). Handles all-zero ``B_w2 == 0.0`` cleanly.
    """
    hidden = int(hidden_size)
    if hidden <= 0 or hidden % 128 != 0:
        raise ValueError(f"FITQ WS A8 scale bound requires hidden_size divisible by 128, got {hidden}")
    t0_b, t1_b = int(tier0_bits), int(tier1_bits)
    # Two overlapping flat launches use one common bound. The two code
    # markers and their per-tier units may differ even on this flat path.
    for key in (t0_b, t1_b):
        if key not in FITQ_WS_A8_CODE_MAX_MAG and (key not in FITQ_Q_WIDTHS or code_max_mag is None):
            raise ValueError(f"FITQ WS A8 scale bound has no code magnitude for tier {key}")
    if code_max_mag is not None and not all(math.isfinite(v) and v > 0 for v in code_max_mag):
        raise ValueError("FITQ WS A8 requires finite positive code magnitudes")

    srow0_f = tier0_w2_srow.detach().float()
    srow1_f = tier1_w2_srow.detach().float()
    svh_f = down_svh.detach().float()
    if not (
        bool(torch.isfinite(srow0_f).all().item())
        and bool(torch.isfinite(srow1_f).all().item())
        and bool(torch.isfinite(svh_f).all().item())
    ):
        raise ValueError("FITQ WS A8 requires finite w2_global_scale and down_svh tensors")

    n_h128 = hidden // 128
    if int(svh_f.numel()) == 0 or int(svh_f.numel()) % hidden != 0:
        raise ValueError(
            f"FITQ WS A8 down_svh element count {int(svh_f.numel())} is not a positive multiple of {hidden}"
        )
    svh_rows = int(svh_f.numel()) // hidden
    if broadcast_svh and svh_rows != 1:
        raise ValueError(f"FITQ WS A8 broadcast_svh=True expects 1 SVH row, got {svh_rows}")
    svh_blk = svh_f.abs().reshape(svh_rows, n_h128, 128).amax(dim=-1)

    tier_srows = (srow0_f, srow1_f)
    tier_bits = (t0_b, t1_b)
    tier_bounds = [0.0, 0.0]
    use_desc = (
        descriptor_map is not None
        and total_experts is not None
        and int(total_experts) > 0
        and int(descriptor_map.numel()) >= 3 * int(total_experts)
    )
    if use_desc:
        tot_e = int(total_experts)
        d_row2 = (
            descriptor_map.detach()
            .reshape(-1)[2 * tot_e : 3 * tot_e]
            .to(device=svh_f.device, dtype=torch.int64)
        )
        local_mask = (1 << int(descriptor_bits)) - 1
        for t_idx, srow_f in enumerate(tier_srows):
            if int(srow_f.numel()) % hidden != 0:
                raise ValueError(
                    f"FITQ WS A8 tier{t_idx} w2_global_scale count {int(srow_f.numel())} "
                    f"is not divisible by hidden_size={hidden}"
                )
            fc2_e = int(srow_f.numel()) // hidden
            if fc2_e <= 0:
                continue
            srow_blk = srow_f.abs().reshape(fc2_e, n_h128, 128).amax(dim=-1)
            valid = d_row2 >= 0
            d_tier = d_row2 >> int(descriptor_bits)
            d_local = d_row2 & local_mask
            sel = valid & (d_tier == t_idx) & (d_local >= 0) & (d_local < fc2_e)
            comb_idx = torch.nonzero(sel, as_tuple=False).reshape(-1)
            if int(comb_idx.numel()) == 0:
                tier_bounds[t_idx] = 0.0
                continue
            loc_idx = d_local.index_select(0, comb_idx)
            s_sel = srow_blk.index_select(0, loc_idx)
            if broadcast_svh:
                v_sel = svh_blk
            elif int(comb_idx.max().item()) < svh_rows:
                v_sel = svh_blk.index_select(0, comb_idx)
            else:
                v_sel = svh_blk.amax(dim=0, keepdim=True)
            tier_bounds[t_idx] = float((s_sel * v_sel).amax().item())
    else:
        svh_max_blk = svh_blk.amax(dim=0, keepdim=True)
        for t_idx, srow_f in enumerate(tier_srows):
            if int(srow_f.numel()) % hidden != 0:
                raise ValueError(
                    f"FITQ WS A8 tier{t_idx} w2_global_scale count {int(srow_f.numel())} "
                    f"is not divisible by hidden_size={hidden}"
                )
            fc2_e = int(srow_f.numel()) // hidden
            if fc2_e <= 0:
                continue
            srow_blk = srow_f.abs().reshape(fc2_e, n_h128, 128).amax(dim=-1)
            tier_bounds[t_idx] = float((srow_blk * svh_max_blk).amax().item())

    b_w2 = max(tier_bounds[0], tier_bounds[1])
    if code_max_mag is None:
        code_max_mag = (FITQ_WS_A8_CODE_MAX_MAG[tier_bits[0]], FITQ_WS_A8_CODE_MAX_MAG[tier_bits[1]])
    b_eff = max(
        float(code_max_mag[0]) * tier_bounds[0],
        float(code_max_mag[1]) * tier_bounds[1],
    )
    if not (math.isfinite(b_w2) and math.isfinite(b_eff)) or b_w2 < 0.0 or b_eff < 0.0:
        raise ValueError(f"FITQ WS A8 invalid weight-scale bound: B_w2={b_w2}, B_eff={b_eff}")
    return float(b_w2), float(b_eff)


def compute_fitq_ws_a8_accum_shift(
    *,
    intermediate_size: int,
    top_k: int,
    accum_bits: int,
    effective_weight_bound: float,
) -> int:
    """Derive certified fixed-point shift on the representable finite-intermediate domain.

    Numeric domain preconditions (certified statically or by caller/model contract, with zero
    per-request GPU inspection):
      - Bound ``w2_srow`` and ``down_svh`` scales are finite (verified once at bind time).
      - ``intermediate_size <= FITQ_WS_A8_MAX_INTERMEDIATE_SIZE`` (65536).
      - Upstream FC1/FC2/H128 FP32 intermediates are representable and finite, and per-route
        metadata products ``a_sc * |wt|`` are finite FP32 values (exponent bits ``<= 254``;
        nonzero subnormals with exponent bits ``0`` are lifted to ``1`` in device code).

    Closed-form worst-case coherent absolute-sum bound on ``Sum_{r=0}^{top_k-1} |cvt.rni(y_r)|``:
      1. Centered FITQ max code * applied output unit factor: ``C_t * u_t`` (57*u4 or 120*u6),
         folded with exact immutable block-coupled ``B_w2`` into ``B_eff = max_t(C_t * u_t * B_w2_t)``.
      2. Coherent K-sum with ``|q_a| <= 127``: ``I * 127``.
      3. Coherent unscaled H128 gain divided by ``sqrt(128)``: ``128 / sqrt(128) = sqrt(128)``.
      4. Exponent-floor factor: ``a_sc * |wt| < 2 * 2^{e_max - 127}`` (with subnormals lifted to ``e_max >= 1``).
      5. Max route count per token: ``top_k``.
      6. Explicit K-dependent FP32 rounding + T6 recentering cancellation safety factor
         ``rho(I) = max(FITQ_WS_A8_FP32_SAFETY, 1 + 4*(I + 64)*2^-24)`` (equals ``1.001`` for
         all ``I <= 4096`` and dominates ``I/64`` block-rescaled accumulation + ``|2*facc| + |rb|``
         cancellation + H128 + scaling), plus exact per-route ``cvt.rni`` slack ``+top_k``.

    Guarantees ``Sum_{r=0}^{top_k-1} |v_r| <= 2^{accum_bits - 1} - 1`` for every subset / partial sum
    in any atomic arrival order on the stated domain. Returns ``0`` cleanly when
    ``effective_weight_bound == 0.0``.
    """
    inter = int(intermediate_size)
    k_routes = int(top_k)
    bits = int(accum_bits)
    b_eff = float(effective_weight_bound)
    if inter <= 0 or k_routes <= 0:
        raise ValueError(
            f"FITQ WS A8 accum_shift requires positive intermediate_size and top_k, got {inter}/{k_routes}"
        )
    if inter > FITQ_WS_A8_MAX_INTERMEDIATE_SIZE:
        raise ValueError(
            f"FITQ WS A8 intermediate_size={inter} exceeds certified K-envelope limit "
            f"({FITQ_WS_A8_MAX_INTERMEDIATE_SIZE})"
        )
    if bits not in (32, 64):
        raise ValueError(f"unsupported accum_bits {bits}")
    if not math.isfinite(b_eff) or b_eff < 0.0:
        raise ValueError(
            f"FITQ WS A8 accum_shift requires finite non-negative effective_weight_bound, got {b_eff}"
        )
    if b_eff == 0.0:
        return 0
    # Strict float64 ceiling strictly <= 2^{bits-1} - 1 (avoids float(2^63 - 1) rounding up to 2^63).
    limit_f = float((1 << 31) - 1) if bits == 32 else math.nextafter(float(1 << 63), 0.0)
    fp32_safety = max(FITQ_WS_A8_FP32_SAFETY, 1.0 + 4.0 * float(inter + 64) * (2.0 ** -24))
    worst_case_scale = (
        float(k_routes)
        * 2.0
        * math.sqrt(128.0)
        * float(inter)
        * 127.0
        * b_eff
        * fp32_safety
    )
    if not math.isfinite(worst_case_scale) or worst_case_scale <= 0.0:
        raise ValueError(
            f"FITQ WS A8 worst-case coherent envelope overflowed float64: M={worst_case_scale}"
        )
    budget = limit_f - float(k_routes)
    if budget <= 0.0:
        raise ValueError(f"FITQ WS A8 top_k={k_routes} exceeds signed {bits}-bit budget")
    shift = math.floor(math.log2(budget / worst_case_scale))
    while math.ldexp(worst_case_scale, shift) + float(k_routes) > limit_f:
        shift -= 1
    if shift < FITQ_WS_A8_MIN_ACCUM_SHIFT:
        raise ValueError(
            f"FITQ WS A8 certified accum_shift={shift} falls below minimum lossless two-factor "
            f"split range ({FITQ_WS_A8_MIN_ACCUM_SHIFT}) for B_eff={b_eff}"
        )
    if shift > FITQ_WS_A8_MAX_ACCUM_SHIFT:
        shift = FITQ_WS_A8_MAX_ACCUM_SHIFT
    return int(shift)


# ---------------------------------------------------------------------------
# Direct-reduce Finalize / No-op TopK-Sum companion kernel (11-arg runtime-shift ABI)
# ---------------------------------------------------------------------------


class FitqTopKSumA8Kernel:
    """Finalize fixed-point FC2 direct-reduction accumulator -> output + self-zero.

    - When ``in_kernel_finalize=True`` (SM121 L2-ring mode): ``ws_fc2_a8_kernel``
      finalizes every slice directly from L2 into ``output`` and zeroes ``accum`` +
      ``tok_exp`` before exiting, so this companion skips launch (0.0 us runtime!).
    - When ``in_kernel_finalize=False`` (SM120 L2-hot 188-SM mode): 1 CTA (8 warps)
      per token reads ``tok_exp[tok]`` once, syncs, zeroes ``tok_exp[tok]``
      race-free, converts coalesced ``accum[slot, tok, half, sub, lane]`` to
      ``output[tok, :]`` using runtime scalar ``accum_shift``, and zeroes ``accum`` in L2.
    """

    WARPS_PER_CTA = 8
    THREADS_PER_CTA = WARPS_PER_CTA * 32

    def __init__(
        self,
        *,
        topk: int,
        hidden_size: int,
        full_rotation_output_dtype: str = "bf16",
        use_expert_map: bool = True,
        broadcast_svh: bool = False,
        in_kernel_finalize: bool = True,
        accum_bits: int = 32,
        size_m: int = 2048,
        slice_halves: int = 32,
        tok_exp_rel_off: int = 0,
        launch_geometry: bool = False,
        row_addresses: bool = False,
    ):
        if hidden_size % 128:
            raise ValueError("FitqTopKSumA8Kernel requires hidden_size divisible by 128")
        self.topk = int(topk)
        self.hidden_size = int(hidden_size)
        self.full_rotation_output_bf16 = str(full_rotation_output_dtype) == "bf16"
        self.use_expert_map = bool(use_expert_map)
        self.broadcast_svh = bool(broadcast_svh)
        self.in_kernel_finalize = bool(in_kernel_finalize)
        self.accum_bits = int(accum_bits)
        self.size_m = int(size_m)
        self.slice_halves = int(slice_halves)
        self.tok_exp_rel_off = int(tok_exp_rel_off)
        self.launch_geometry = launch_geometry
        self.row_addresses = bool(row_addresses)

    @cute.jit
    def __call__(
        self,
        fc2_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        route_expert_ids_ptr: cute.Pointer,
        expert_map_ptr: cute.Pointer,
        svh_ptr: cute.Pointer,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        active_m: Int32,
        stream: cuda.CUstream,
        accum_shift: Int32,
    ):
        fc2_flat = cute.make_tensor(fc2_ptr, layout=cute.make_layout((Int64(1),), stride=(1,)))
        output_flat = cute.make_tensor(
            output_ptr, layout=cute.make_layout((Int64(1),), stride=(1,))
        )
        if cutlass.const_expr(self.in_kernel_finalize):
            if active_m < Int32(0):
                self.kernel_noop(fc2_flat, output_flat).launch(
                    grid=[1, 1, 1], block=[32, 1, 1], stream=stream
                )
        else:
            geometry = None
            if cutlass.const_expr(self.launch_geometry):
                geometry = (Int64(self.size_m), Int64(self.tok_exp_rel_off))
            self.kernel_finalize(fc2_flat, output_flat, active_m, accum_shift, geometry).launch(
                grid=[active_m, 1, 1], block=[self.THREADS_PER_CTA, 1, 1], stream=stream
            )

    @cute.kernel
    def kernel_noop(self, fc2_flat: cute.Tensor, output_flat: cute.Tensor):
        pass

    @cute.kernel
    def kernel_finalize(
        self,
        accum_flat: cute.Tensor,
        output_flat: cute.Tensor,
        active_m: Int32,
        accum_shift: Int32,
        geometry,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        tok = Int32(bidx)
        if tok < active_m:
            lane = tid & Int32(31)
            warp = tid >> Int32(5)
            accum_base = get_ptr_as_int64(accum_flat, Int64(0))
            out_base = get_ptr_as_int64(output_flat, Int64(0))
            capacity = Int64(self.size_m)
            token_offset = Int64(self.tok_exp_rel_off)
            if cutlass.const_expr(self.launch_geometry):
                capacity, token_offset = geometry
            tok_exp_addr = accum_base + token_offset + Int64(tok) * Int64(4)
            e_max = _ld_relaxed_gpu_u32(tok_exp_addr)
            cute.arch.sync_threads()
            if tid == Int32(0):
                _st_global_s32(tok_exp_addr, Int32(0))
            r0, r1, q1_s = _tok_exp_from_int_scales(e_max, accum_shift)
            elem_b = 8 if self.accum_bits == 64 else 4
            half_stride_b = Int64(128 * elem_b)
            slice_halves = self.slice_halves
            tok_stride_b = Int64(slice_halves) * half_stride_b
            slot_stride_b = capacity * tok_stride_b
            nblk = self.hidden_size // 128
            h_i64 = Int64(self.hidden_size)
            policy = create_l2_evict_first_policy()

            blk = warp
            while blk < Int32(nblk):
                slot = blk // Int32(slice_halves)
                h_in = blk - slot * Int32(slice_halves)
                a_ptr = (
                    accum_base
                    + Int64(slot) * slot_stride_b
                    + Int64(tok) * tok_stride_b
                    + Int64(h_in) * half_stride_b
                    + Int64(lane) * Int64(elem_b)
                )
                sub_step = Int64(32 * elem_b)
                if cutlass.const_expr(self.accum_bits == 64):
                    q0 = _ld_global_s64(a_ptr)
                    q1 = _ld_global_s64(a_ptr + sub_step)
                    q2 = _ld_global_s64(a_ptr + Int64(2) * sub_step)
                    q3 = _ld_global_s64(a_ptr + Int64(3) * sub_step)
                    _st_global_s64(a_ptr, Int64(0))
                    _st_global_s64(a_ptr + sub_step, Int64(0))
                    _st_global_s64(a_ptr + Int64(2) * sub_step, Int64(0))
                    _st_global_s64(a_ptr + Int64(3) * sub_step, Int64(0))
                    f0 = _s64_to_f32_rn(q0) * r0
                    f1 = _s64_to_f32_rn(q1) * r0
                    f2 = _s64_to_f32_rn(q2) * r0
                    f3 = _s64_to_f32_rn(q3) * r0
                else:
                    q0 = _ld_global_s32(a_ptr)
                    q1 = _ld_global_s32(a_ptr + sub_step)
                    q2 = _ld_global_s32(a_ptr + Int64(2) * sub_step)
                    q3 = _ld_global_s32(a_ptr + Int64(3) * sub_step)
                    _st_global_s32(a_ptr, Int32(0))
                    _st_global_s32(a_ptr + sub_step, Int32(0))
                    _st_global_s32(a_ptr + Int64(2) * sub_step, Int32(0))
                    _st_global_s32(a_ptr + Int64(3) * sub_step, Int32(0))
                    f0 = _s32_to_f32_rn(q0) * r0
                    f1 = _s32_to_f32_rn(q1) * r0
                    f2 = _s32_to_f32_rn(q2) * r0
                    f3 = _s32_to_f32_rn(q3) * r0
                if q1_s != Int32(0):
                    f0 = f0 * r1
                    f1 = f1 * r1
                    f2 = f2 * r1
                    f3 = f3 * r1
                col0 = Int64(blk * Int32(128) + lane * Int32(4))
                if cutlass.const_expr(self.full_rotation_output_bf16):
                    dst = out_base + (Int64(tok) * h_i64 + col0) * Int64(2)
                    if cutlass.const_expr(self.row_addresses):
                        dst = output_flat[Int64(tok)] + col0 * Int64(2)
                    st_global_v2_u32_l2hint(
                        dst,
                        _pack_f32x2_to_bf16x2_exact(f0, f1),
                        _pack_f32x2_to_bf16x2_exact(f2, f3),
                        policy,
                    )
                else:
                    dst = out_base + (Int64(tok) * h_i64 + col0) * Int64(4)
                    if cutlass.const_expr(self.row_addresses):
                        dst = output_flat[Int64(tok)] + col0 * Int64(4)
                    _st_global_v4_f32_l2hint(
                        dst,
                        f0, f1, f2, f3, policy,
                    )
                blk += Int32(self.WARPS_PER_CTA)


def compile_fitq_topk_sum_a8(
    *,
    topk: int,
    hidden_size: int,
    num_experts: int,
    route_num_experts: int,
    route_ids_dtype: torch.dtype = torch.int32,
    use_expert_map: bool = True,
    full_rotation_output_dtype: str = "bf16",
    broadcast_svh: bool = False,
    in_kernel_finalize: bool = True,
    accum_bits: int = 32,
    size_m: int = 2048,
    slice_halves: int = 32,
    tok_exp_rel_off: int = 0,
    launch_geometry: bool = False,
    row_addresses: bool = False,
) -> W4A16TopKSumCompileResult:
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("top-k route expert ids must be int32 or int64")
    if full_rotation_output_dtype not in ("bf16", "fp32"):
        raise ValueError("full_rotation_output_dtype must be 'fp32' or 'bf16'")
    cache_key = (
        "fitq_topk_sum_a8",
        7,
        int(topk),
        int(hidden_size),
        str(full_rotation_output_dtype),
        str(route_ids_dtype),
        bool(use_expert_map),
        bool(broadcast_svh),
        bool(in_kernel_finalize),
        int(accum_bits),
        int(size_m),
        int(slice_halves),
        int(tok_exp_rel_off),
    )
    if row_addresses:
        cache_key += (("row_addresses",),)
    if launch_geometry:
        cache_key += ("q_launch_geometry",)
    cached = _FITQ_TOPK_SUM_A8_CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(
            replace(
                cached,
                num_experts=int(num_experts),
                route_num_experts=int(route_num_experts),
            ),
            cached,
        )
    kernel = FitqTopKSumA8Kernel(
        topk=topk,
        hidden_size=hidden_size,
        full_rotation_output_dtype=full_rotation_output_dtype,
        use_expert_map=use_expert_map,
        broadcast_svh=broadcast_svh,
        in_kernel_finalize=in_kernel_finalize,
        accum_bits=accum_bits,
        size_m=size_m,
        slice_halves=slice_halves,
        tok_exp_rel_off=tok_exp_rel_off,
        launch_geometry=launch_geometry,
        row_addresses=row_addresses,
    )
    fc2_fake = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16)
    out_dtype = cutlass.BFloat16 if full_rotation_output_dtype == "bf16" else cutlass.Float32
    output_fake = make_ptr(Int64 if row_addresses else out_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    topk_weights_fake = make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
    route_cutlass_dtype = cutlass.Int32 if route_ids_dtype == torch.int32 else cutlass.Int64
    route_align = 4 if route_ids_dtype == torch.int32 else 8
    route_ids_fake = make_ptr(
        route_cutlass_dtype, route_align, cute.AddressSpace.gmem, assumed_align=route_align
    )
    expert_map_fake = make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
    svh_fake = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16)
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=cache_key)
    compiled = b12x_compile(
        kernel,
        fc2_fake,
        output_fake,
        topk_weights_fake,
        route_ids_fake,
        expert_map_fake,
        svh_fake,
        Int32(num_experts),
        Int32(route_num_experts),
        1,
        current_cuda_stream(),
        Int32(0),
        compile_spec=KernelCompileSpec.from_key("moe.w4a16.fitq_topk_sum_a8", 7, cache_key),
        dsl_compile_options=OptLevel(2),
    )
    result = W4A16TopKSumCompileResult(
        compiled=compiled,
        m=0,
        topk=int(topk),
        hidden_size=int(hidden_size),
        full_rotation=True,
        coupled_hadamard=False,
        num_experts=int(num_experts),
        route_num_experts=int(route_num_experts),
        route_ids_dtype=route_ids_dtype,
        use_expert_map=bool(use_expert_map),
        full_rotation_output_dtype=str(full_rotation_output_dtype),
        broadcast_svh=bool(broadcast_svh),
        reply_format=0,
        element_dtype="fp16",
    )
    attach_programs(result, compiled)
    _FITQ_TOPK_SUM_A8_CACHE[cache_key] = result
    return result


# ---------------------------------------------------------------------------
# Dedicated FITQ WS A8 routed-MoE prefill kernel (Round 3)
# ---------------------------------------------------------------------------


# SM120 (hidden, intermediate, top_k) whose shared-SUH K4 and K4/K6 programs decode each weight tile once
# for two route blocks of an expert, above this many average routes per expert (CuteAFD #750):
# Qwen4-35B-A3B, and GLM 5.3 Flash as a whole layer and as one of two TP ranks.
_SM120_SHARED_SUH_DECODE_SHAPES = ((2048, 512, 8), (4096, 2048, 8), (4096, 1024, 8))
_SM120_SHARED_SUH_DECODE_MIN_ROUTES = 64


class FitqMixedTrellisWSA8Kernel(CoopSM120M128A8Mixin, W4A16MixedTrellisKernel):
    """Warp-specialized FITQ INT8 (A8) routed-MoE prefill (SM120/SM121)."""

    ws_side_claim = 0
    WS_ABI_VERSION = 315
    WS_ROT_CTAS_PER_SM = 12
    WS_SLICE_DONE_OFF = 64     # workspace[16..79]: 64 int32s
    WS_FIN_CURSOR_OFF = 320    # workspace[80..143]: 64 int32s
    WS_FIN_DONE_OFF = 576      # workspace[144..207]: 64 int32s
    WS_SLOT_EPOCH_OFF = 832    # workspace[208..271]: 64 int32s
    WS_SLOT_READY_OFF = 1088   # workspace[272..335]: 64 int32s
    WS_ACCUM_BASE_OFF = 1536   # workspace[384:] (256B aligned)

    def __init__(
        self,
        *,
        driver,
        tier0,
        tier1,
        max_shared_mem: int,
        descriptor_bits: int = 9,
        ws_tile_n: tuple[int, int] | None = None,
        dynamic_tiles: bool = False,
        prerotate: bool | None = None,
        full_rotation_output_dtype: str = "bf16",
        broadcast_svh: bool = False,
        accum_bits: int | None = None,
        fc2_nt_group: int | None = None,
        fc2_ring_slots: int | None = None,
        fc2_in_kernel_finalize: bool | None = None,
        fc2_ep_rows: int | None = None,
        shared_fc1_rotation: bool = False,
        row_addresses: bool = False,
        route_num_experts: int | None = None,
    ):
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            compact_weights=False,
        )
        d = driver
        cc = _resolve_target_cc()
        raw_tile_fc1, raw_tile_fc2 = (
            (int(d.fc1.tile_n), int(d.fc2.tile_n))
            if ws_tile_n is None
            else (int(ws_tile_n[0]), int(ws_tile_n[1]))
        )
        has_pair = any(
            bool(moe.fc1.weight_layout_trellis256_pair or moe.fc2.weight_layout_trellis256_pair)
            for moe in (tier0, tier1)
        )
        has_proj = all(bool(moe.fc1.weight_layout_trellis256_proj) for moe in (tier0, tier1))
        ok, reason = fitq_ws_a8_fused_eligibility(
            trellis_codebook=d.trellis_codebook,
            activations="a8" if bool(getattr(d, "activation_output_a8", True)) else "a16",
            warp_specialized=True,
            compact_weights=False,
            row_addresses=bool(row_addresses),
            direct_topk_routes=bool(d.direct_topk_routes),
            coupled_hadamard=bool(d.coupled_hadamard),
            paired_boundary=None,
            token_major_rotation=False,
            input_format="bf16",
            rotation_input_dtype=str(d.rotation_input_dtype),
            full_rotation_output_dtype=str(full_rotation_output_dtype),
            activation=str(d.activation),
            moe_block_size=int(d.moe_block_size),
            fc2_moe_block_size=int(d.fc2.moe_block_size),
            fc2_schedule_route_block_factor=int(d.fc2.schedule_route_block_factor),
            hidden_size=int(self.hidden_size),
            intermediate_size=int(self.intermediate_size),
            fc1_tile_k=int(d.fc1.tile_k),
            fc2_tile_k=int(d.fc2.tile_k),
            fc1_tile_n=raw_tile_fc1,
            fc2_tile_n=raw_tile_fc2,
            tier0_bits=int(tier0.trellis_bits),
            tier1_bits=int(tier1.trellis_bits),
            native_pair=tier0.fc1.fitq_q or tier1.fc1.fitq_q,
            ws_input_stages=None,
            decode_schedule=None,
            broadcast_suh=bool(d.broadcast_suh),
            prerotate=prerotate,
            accum_bits=accum_bits,
            fc2_ep_rows=fc2_ep_rows,
            capability=cc,
            sqg_xor_cheb_t12_smem=bool(d.sqg_xor_cheb_t12_smem),
            weight_layout_trellis256_pair=has_pair,
            weight_layout_trellis256_proj=has_proj,
            shared_fc1_rotation=shared_fc1_rotation,
        )
        if not ok:
            raise ValueError(f"FitqMixedTrellisWSA8Kernel unsupported configuration: {reason}")
        block = int(d.moe_block_size)
        hidden = int(self.hidden_size)
        inter = int(self.intermediate_size)
        tile_fc1, tile_fc2 = normalize_fitq_ws_a8_tile_n(
            hidden_size=hidden,
            intermediate_size=inter,
            fc1_tile_n=raw_tile_fc1,
            fc2_tile_n=raw_tile_fc2,
        )

        self.ws_m = block
        self.ws_mb = block // 16
        self.ws_tiles = (tile_fc1, tile_fc2)
        self.ws_bits = (int(tier0.trellis_bits), int(tier1.trellis_bits))
        self.ws_tile_words = (tier0.trellis_tile_u32, tier1.trellis_tile_u32)
        self.ws_max_bits = max(self.ws_bits)
        self.ws_native = any(b in FITQ_A16_LAYOUTS for b in self.ws_bits)
        self.ws_flat_t4 = self.ws_bits == (4, 4)
        # FITQ SyAv (t2/t3) tiers: metadata word 1 is the block's exact INT32 row sum.
        self.ws_has_syav = all(b in FITQ_WS_A8_SYAV_BITS for b in self.ws_bits)
        # Q code tiers share the SyAv structure (tile sizes, rings, metadata), with
        # the unit read from the bound table. Wide tiers need the activation row sum for parity.
        self.ws_q = bool(tier0.fc1.fitq_q or tier1.fc1.fitq_q)
        self.ws_launch_geometry = self.ws_q or self.ws_flat_t4
        self.ws_wide = any(b in FITQ_A16_LAYOUTS and FITQ_A16_LAYOUTS[b].centre2 > 127 for b in self.ws_bits)
        self.ws_needs_row_sum = (self.ws_has_syav and not self.ws_q) or self.ws_wide
        # Both flat launches share one prerotation. Keep its metadata identical
        # even when only the second width needs a row sum (K5).
        self.ws_flat_rotation = (cc == (12, 0) and self.ws_launch_geometry
                                 and self.ws_bits[0] == self.ws_bits[1] and not shared_fc1_rotation)
        # FC2 can use K5 independently of gate/up. Both eligible lower
        # widths must publish the K128 sum even when FC1 itself needs none.
        self.ws_store_fc2_row_sum = self.ws_needs_row_sum or (
            self.ws_flat_rotation and self.ws_bits[0] in (4, 10345)
        )
        if self.ws_q and not all(t.fc1.fitq_q or t.fc1.fitq_code == FITQ_T4 for t in (tier0, tier1)):
            raise ValueError("fitq Q code tiers cannot be mixed with other fitq codes")
        self.ws_q_kinds = (tier0.fc1.fitq_code, tier1.fc1.fitq_code) if self.ws_q else (None, None)
        # The code each tier's K loop decodes.
        self.ws_codes = tuple(fitq_ws_a8_code(moe.fc1.fitq_code, int(moe.trellis_bits)) for moe in (tier0, tier1))
        # fitq_t6 INT8 fragments are q - 112: its rows carry the recentering bias.
        self.ws_has_t6 = FITQ_T6 in self.ws_codes
        self.ws_fitq = True
        self.ws_a8 = True
        self.ws_wire = False
        # Merged waves (#623): ``rotation_input`` and ``output`` are Int64 tables of absolute
        # row byte addresses. Only the X loads (token pass, route prerotation or in-tile
        # producer) and the reply stores (in-kernel finalize, or the SM120 top-k companion)
        # use them, so every member row is bit-identical to its singleton launch.
        self.row_addresses = bool(row_addresses)
        self.broadcast_suh = bool(d.broadcast_suh)
        self.broadcast_svh = bool(broadcast_svh)
        self.full_rotation_output_bf16 = str(full_rotation_output_dtype) == "bf16"
        self.ws_prerotate = False
        self.ws_stream_store = False
        self.ws_claim_state_words = 0
        self.ws_rot_ctas_per_sm = int(self.WS_ROT_CTAS_PER_SM)

        long_sm120 = (
            cc == (12, 0) and int(d.size_m) >= 1024 and block == 64
            and (hidden, inter, int(d.top_k)) in ((2048, 512, 8), (2048, 1536, 4))
        )
        # Four warps own each 128-column half in both epilogues. On long
        # SM120 tiles each warp can gather all its route metadata in one LDG.
        self.ws_gather_routes = (
            long_sm120 and not self.broadcast_suh and not self.broadcast_svh
            and fc2_ep_rows in (None, 4)
        )
        # On wide split-trellis tiles let each CTA claim work as soon as
        # it retires, with per-expert or shared (broadcast) SUH alike. The
        # existing workspace counter resets at kernel exit.
        self.ws_dynamic = bool(dynamic_tiles) or (long_sm120 and self.ws_bits == (4, 6))
        self.ws_bidir_claim = self.ws_dynamic
        self.ws_target_cc = cc
        if prerotate is None:
            self.ws_prerotate_a8 = fitq_ws_a8_prerotate_default(
                broadcast_suh=self.broadcast_suh,
                hidden_size=hidden,
                intermediate_size=inter,
                capability=cc,
            )
        else:
            self.ws_prerotate_a8 = bool(prerotate)
        # One SUH shared by every expert and by gate and up (#622): quantize each token's
        # rotated X to INT8 once (H bytes/row, the in-tile ``_a8_rot16_h2`` numerics, so
        # bit-identical to the SM121 in-tile producer) and let FC1 gather INT8 rows.
        self.ws_shared_rot = bool(shared_fc1_rotation)
        if self.ws_shared_rot:
            self.ws_prerotate_a8 = True

        # Direct fixed-point FC2->output reduction geometry (accum_shift rides as runtime Int32).
        self.ws_accum_bits = 32 if accum_bits is None else int(accum_bits)
        fc2_n_tiles = hidden // tile_fc2
        if fc2_in_kernel_finalize is None:
            self.ws_fc2_in_kernel_finalize = (cc == (12, 1))
        else:
            self.ws_fc2_in_kernel_finalize = bool(fc2_in_kernel_finalize)
        if fc2_nt_group is None:
            if self.ws_fc2_in_kernel_finalize:
                req_nt_grp = 1 if inter <= 256 else 2
            else:
                req_nt_grp = fc2_n_tiles
        else:
            req_nt_grp = int(fc2_nt_group)
        req_nt_grp = max(1, min(req_nt_grp, fc2_n_tiles))
        while fc2_n_tiles % req_nt_grp != 0:
            req_nt_grp -= 1
        self.ws_fc2_slice_nt = req_nt_grp
        self.ws_fc2_n_slices = fc2_n_tiles // req_nt_grp
        self.ws_fc2_slice_halves = req_nt_grp * (tile_fc2 // 128)
        if not self.ws_fc2_in_kernel_finalize:
            self.ws_fc2_ring_slots = self.ws_fc2_n_slices
        else:
            req_ring = (2 if req_nt_grp == 1 else 1) if fc2_ring_slots is None else int(fc2_ring_slots)
            self.ws_fc2_ring_slots = max(1, min(self.ws_fc2_n_slices, req_ring))
        self.ws_fc2_ep_rows = 4 if fc2_ep_rows is None else int(fc2_ep_rows)
        self.ws_fc2_ep_row_bytes = tile_fc2 * 4 + 32  # +8 floats -> 0-way bank conflicts across 4 rows!
        elem_b = 8 if self.ws_accum_bits == 64 else 4
        # Merged waves (#623). FC2 is row-linear, not weight-stream bound, and one slice's
        # accumulators (rows x slice columns) must stay in L2 beside the weight stream. So a
        # wave above ``ws_fc2_split_rows`` runs FC2 as two token-range passes that reuse one
        # accumulator bank, as two singleton launches would, while FC1 keeps its single merged
        # weight pass. GB10, two merged 4096-row units: GLM Flash TP2 FC2 13.6 -> 11.0 ms, wave
        # 24.7 -> 22.2 ms; H2048/I1536/E64 wave 9.4 -> 7.8 ms. Two 2752-row units keep one pass
        # (FC2 7.6 vs 8.2 ms split). Integer sums: the same bits either way.
        self._ws_fc2_tok_base = None
        self.ws_fc2_split = bool(self.row_addresses and self.ws_fc2_in_kernel_finalize)
        self.ws_fc2_split_rows = 0
        if self.ws_fc2_split and self.ws_fc2_ring_slots == 1:
            rows = _FC2_L2_ACCUM_BYTES // (self.ws_fc2_slice_halves * 128 * elem_b)
            if rows < int(d.size_m):
                self.ws_fc2_split_rows = int(rows)
        accum_bytes = (
            self.ws_fc2_ring_slots
            * int(d.size_m)
            * self.ws_fc2_slice_halves
            * 128
            * elem_b
        )
        self.ws_tok_exp_off = self.WS_ACCUM_BASE_OFF + ((accum_bytes + 255) & ~255)
        self.ws_workspace_words = (
            self.ws_tok_exp_off + ((int(d.size_m) * 4 + 255) & ~255)
        ) // 4

        # Compact INT8 A slot: block * 128 B swizzled INT8 + block * 8 B (a_sc, t6_bias) float2.
        self.ws_a_payload_bytes = block * 128
        self.ws_a_slot_bytes = block * 136  # 8704 B for block=64 (128B aligned)
        self.ws_tile_slot = 4 * (_FITQ_TILE_HEADER_WORDS + block)

        def _build_layout(
            tile_n: int,
            *,
            gate_hi_bytes: int = 0,
            gate_lo_bytes: int = 0,
            gate_sc_bytes: int = 0,
            raw_ring_bytes: int = 0,
            fc2_meta_bytes: int = 0,
            want_a: tuple[int, ...] = (4, 3, 2),
        ):
            a_slot = self.ws_a_slot_bytes
            bc_slot = 4 * (tile_n // 16) * 4 * max(self.ws_tile_words)
            fixed = (
                gate_hi_bytes
                + gate_lo_bytes
                + gate_sc_bytes
                + raw_ring_bytes
                + fc2_meta_bytes
                + _TILE_STAGES * (self.ws_tile_slot + 2 * _BARRIER_BYTES)
                + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
                + 16  # ws_cons_flag_off (flag0, flag1, immutable valid_rbs, pad)
            )
            budget = int(max_shared_mem) - 1024 - fixed
            chosen_a, chosen_bc = 0, 0
            for cand_a in want_a:
                rest = budget - cand_a * (a_slot + 2 * _BARRIER_BYTES)
                cand_bc = (
                    min(_MAX_BC_STAGES, rest // (bc_slot + 2 * _BARRIER_BYTES))
                    if rest > 0
                    else 0
                )
                if cand_bc >= 4 or (cand_a == want_a[-1] and cand_bc >= 2):
                    chosen_a, chosen_bc = cand_a, cand_bc
                    break
            if chosen_bc < 2:
                raise ValueError(
                    f"FitqMixedTrellisWSA8Kernel SMEM overflow: tile_n={tile_n} "
                    f"max_shared_mem={max_shared_mem} fixed={fixed}"
                )
            a_off = 0
            bc_off = a_off + chosen_a * a_slot
            raw_off = bc_off + chosen_bc * bc_slot
            gate_hi_off = raw_off + raw_ring_bytes
            gate_lo_off = gate_hi_off + gate_hi_bytes
            gate_sc_off = gate_lo_off + gate_lo_bytes
            fc2_meta_off = gate_sc_off + gate_sc_bytes
            tile_off = fc2_meta_off + fc2_meta_bytes
            bar_a_full = tile_off + _TILE_STAGES * self.ws_tile_slot
            bar_a_empty = bar_a_full + chosen_a * _BARRIER_BYTES
            bar_bc_full = bar_a_empty + chosen_a * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + chosen_bc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + chosen_bc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _TILE_STAGES * _BARRIER_BYTES
            claim_off = bar_t_empty + _TILE_STAGES * _BARRIER_BYTES
            cons_flag_off = claim_off + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            smem_bytes = cons_flag_off + 16
            # Every data region (rings, raw ring, gate/FC2 staging, tile headers) precedes the
            # mbarriers and the claim slots and consumer flags follow them (CuteAFD #589).
            check_mbarriers_clear_of_data(
                "FITQ Trellis WS A8", [("all", bar_a_full, claim_off)],
                [("rings + staging + tiles", 0, bar_a_full), ("claim + flags", claim_off, smem_bytes)],
                total=smem_bytes,
            )
            return {
                "a_slot": a_slot,
                "a_stages": chosen_a,
                "bc_stages": chosen_bc,
                "bc_slot": bc_slot,
                "a_off": a_off,
                "bc_off": bc_off,
                "raw_off": raw_off,
                "gate_hi_off": gate_hi_off,
                "gate_lo_off": gate_lo_off,
                "gate_sc_off": gate_sc_off,
                "fc2_meta_off": fc2_meta_off,
                "tile_off": tile_off,
                "bar_a_full": bar_a_full,
                "bar_a_empty": bar_a_empty,
                "bar_bc_full": bar_bc_full,
                "bar_bc_empty": bar_bc_empty,
                "bar_t_full": bar_t_full,
                "bar_t_empty": bar_t_empty,
                "claim_off": claim_off,
                "cons_flag_off": cons_flag_off,
                "smem_bytes": smem_bytes,
                "shared_words": (smem_bytes + 3) // 4,
            }

        is_gated = bool(d.activation_is_gated)
        self._layout_fc1 = _build_layout(
            tile_fc1,
            gate_hi_bytes=(block * tile_fc1) if is_gated else 0,
            gate_lo_bytes=(block * (tile_fc1 // 4)) if is_gated else 0,
            gate_sc_bytes=(block * (tile_fc1 // 32) * 2) if is_gated else 0,
            raw_ring_bytes=0 if self.ws_prerotate_a8 else _RAW_RING_BYTES,
            fc2_meta_bytes=4 * tile_fc1 * 2,
            want_a=(3, 2) if self.ws_prerotate_a8 else (2,),
        )
        fc2_ep_bytes = self.ws_fc2_ep_rows * self.ws_fc2_ep_row_bytes
        self._layout_fc2 = _build_layout(
            tile_fc2,
            fc2_meta_bytes=fc2_ep_bytes,
            want_a=(4, 3, 2) if self.ws_fc2_ep_rows == 2 else (3, 2),
        )

        self._ws_set_phase(True)
        self.blocks_per_sm = 1

        # Static average routes per expert from compile-time planned capacity & geometry
        # (never live request dims): M=128 weight-decode sharing needs >=2 blocks/expert on
        # average for K4/K6 FC1 (avg_routes >= 128 -> >=80% block pairing), >=1 block/expert
        # for K4/K6 FC2 (avg_routes >= 64), and >=4 blocks/expert (avg_routes >= 256 -> ~90%
        # pairing) to outperform SM120 SyAv M=64 WS FC1 and 3-CTA/SM cooperative FC2 on K2/K3.
        avg_routes = (int(d.size_m) * int(d.top_k)) // max(1, int(d.num_experts))
        # One SUH shared by every expert (CuteAFD #750): with it the shared decode measured faster
        # at 76 and 113 average routes per expert and even at 56 (RTX PRO 6000 Max-Q).
        # This counts real experts: ``d.num_experts`` sums both tier capacities, and an exporter
        # that sizes each tier for every expert doubles it. INT8 Q3+T4 runs two flat programs.
        # Only its T4 half uses the K4/K6 weight decoder, at the large prefill capacities.
        shared_suh_routes = (int(d.size_m) * int(d.top_k)) // max(
            1, int(d.num_experts if route_num_experts is None else route_num_experts)
        )
        shared_suh_decode = (
            cc == (12, 0) and block == 64 and self.broadcast_suh
            and (self.ws_bits == (4, 6) or (self.ws_flat_t4 and int(d.size_m) >= 2752))
            and (hidden, inter, int(d.top_k)) in _SM120_SHARED_SUH_DECODE_SHAPES
            and shared_suh_routes > _SM120_SHARED_SUH_DECODE_MIN_ROUTES
        )
        m128_ovr = _SM120_M128_A8_OVERRIDE.get() or {}
        m128_fc2_tile_n = int(m128_ovr.get("fc2_tile_n", 128))
        m128_fc1_req = bool(
            m128_ovr.get(
                "m128_fc1",
                (shared_suh_decode or (long_sm120 and avg_routes >= (256 if self.ws_has_syav else 128)))
                and self.ws_prerotate_a8
                and not self.ws_shared_rot
                and not self.row_addresses
                and inter % 256 == 0,
            )
        )
        m128_fc2_req = bool(
            m128_ovr.get(
                "m128_fc2",
                (shared_suh_decode or (long_sm120 and avg_routes >= (256 if self.ws_has_syav else 64)))
                and not self.ws_fc2_in_kernel_finalize
                and self.ws_fc2_n_slices == 1
                and not self.ws_fc2_split
                and not self.row_addresses
                and hidden % m128_fc2_tile_n == 0,
            )
        )
        if (not is_gated) or self.ws_native or (self.ws_q and 4 in self.ws_bits) or (self.ws_flat_t4 and not shared_suh_decode):
            # Extended layouts and ungated FC1 lack an M128 decoder. Keep flat T4 out of the generic long-SM policy.
            m128_fc1_req = m128_fc2_req = False
        self.ws_m128_fc1 = False
        self._m128_fc1_layout = None
        if (
            cc == (12, 0)
            and m128_fc1_req
            and self.ws_prerotate_a8
            and not self.ws_shared_rot
            and not self.row_addresses
            and block == 64
            and inter % 256 == 0
        ):
            # Flat T4 uses the SyAv FP16 gate, unlike the K4/K6 s10 gate.
            m128_fp16_gate = bool(m128_ovr.get("fp16_gate", self.ws_has_syav or self.ws_flat_t4))
            lay_m128_fc1 = compute_sm120_m128_fc1_layout(
                block_m=block,
                tile_n=256,
                max_bits=self.ws_max_bits,
                use_fp16_gate=m128_fp16_gate,
                max_shared_mem=int(max_shared_mem),
            )
            if lay_m128_fc1 is not None:
                self.ws_m128_fc1 = True
                self._m128_fc1_layout = lay_m128_fc1

        self.ws_m128_fc2 = False
        self._m128_fc2_layout = None
        if (
            cc == (12, 0)
            and m128_fc2_req
            and not self.ws_fc2_in_kernel_finalize
            and self.ws_fc2_n_slices == 1
            and not self.ws_fc2_split
            and not self.row_addresses
            and block == 64
            and hidden % m128_fc2_tile_n == 0
        ):
            lay_m128_fc2 = compute_sm120_m128_fc2_layout(
                block_m=block,
                tile_n=m128_fc2_tile_n,
                max_bits=self.ws_max_bits,
                max_shared_mem=int(max_shared_mem),
            )
            if lay_m128_fc2 is not None:
                self.ws_m128_fc2 = True
                self._m128_fc2_layout = lay_m128_fc2

        max_smem = max(
            self._m128_fc1_layout["smem_bytes"] if self.ws_m128_fc1 else self._layout_fc1["smem_bytes"],
            self._m128_fc2_layout["smem_bytes"] if self.ws_m128_fc2 else self._layout_fc2["smem_bytes"],
        )
        if max_smem > int(max_shared_mem):
            raise ValueError("FitqMixedTrellisWSA8Kernel SMEM exceeds device limit")
        self._ws_max_smem_bytes = max_smem
        self._ws_max_shared_words = (max_smem + 3) // 4
        self.ws_smem_bytes = max_smem
        self.shared_words = self._ws_max_shared_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            "fitq_mixed_trellis_ws_a8",
            self.WS_ABI_VERSION,
            super().__cache_key__,
            self.ws_tiles,
            self.ws_dynamic,
            self.ws_prerotate_a8,
            self.broadcast_suh,
            self.broadcast_svh,
            self.full_rotation_output_bf16,
            self.ws_stream_store,
            self.ws_target_cc,
            self.ws_accum_bits,
            self.ws_fc2_slice_nt,
            self.ws_fc2_ring_slots,
            self.ws_fc2_in_kernel_finalize,
            self.ws_fc2_ep_rows,
            self.ws_tok_exp_off,
            *(("q_launch_geometry",) if self.ws_launch_geometry else ()),
            self._layout_fc1["a_stages"],
            self._layout_fc1["bc_stages"],
            self._layout_fc2["a_stages"],
            self._layout_fc2["bc_stages"],
        ) + (("shared_fc1_rotation",) if self.ws_shared_rot else ()) + (
            ("row_addresses",) if self.row_addresses else ()
        ) + (("gather_routes_v2",) if self.ws_gather_routes else ()) + (
            (
                (
                    "ws_m128_fc1_v8",
                    self._m128_fc1_layout["tile_n"],
                    self._m128_fc1_layout["a_stages"],
                    self._m128_fc1_layout["bc_stages"],
                    self._m128_fc1_layout["use_fp16_gate"],
                ),
            )
            if self.ws_m128_fc1
            else ()
        ) + (
            (
                (
                    "coop_m128_fc2_v8",
                    self._m128_fc2_layout["tile_n"],
                    self._m128_fc2_layout["ctas_per_sm"],
                    self._m128_fc2_layout["ep_rows"],
                ),
            )
            if self.ws_m128_fc2
            else ()
        )

    # The host wrapper knows the planned capacity. Pass the geometry into
    # the GPU launches, keeping active_m (the live prefix) independent.
    # Only Q programs use this device ABI. Other codebooks retain theirs.
    @cute.jit
    def _ws_launch_args(self, workspace, claims):
        if cutlass.const_expr(self.ws_launch_geometry):
            return (workspace, Int64(self.driver.size_m), Int64(self.ws_tok_exp_off), claims)
        else:
            return workspace

    @cute.jit
    def _ws_base(self, workspace):
        if cutlass.const_expr(self.ws_launch_geometry):
            return get_ptr_as_int64(workspace[0], Int64(0))
        else:
            return get_ptr_as_int64(workspace, Int64(0))

    @cute.jit
    def _ws_capacity(self, workspace):
        if cutlass.const_expr(self.ws_launch_geometry):
            return workspace[1]
        else:
            return Int64(self.driver.size_m)

    @cute.jit
    def _ws_token_offset(self, workspace):
        if cutlass.const_expr(self.ws_launch_geometry):
            return workspace[2]
        else:
            return Int64(self.ws_tok_exp_off)

    @cute.jit
    def _ws_claim_addr(self, workspace):
        base = self._ws_base(workspace)
        if cutlass.const_expr(self.ws_side_claim != 0):
            # Treat FC2 scratch only as a selector, never as an address
            # to dereference. Ordinary scratch always selects the main pair.
            side = base + Int64(self.ws_side_claim)
            if get_ptr_as_int64(workspace[3], Int64(0)) == side:
                base = side
        return base

    def _ws_set_phase(self, is_fc1: bool):
        tile_n = self.ws_tiles[0] if is_fc1 else self.ws_tiles[1]
        self.ws_n = tile_n
        self.ws_n16 = tile_n // 16
        self.ws_consumer_warps = tile_n // 32
        self.ws_consumer_threads = tile_n
        self.ws_consumer_slots = tile_n
        self.ws_threads = self.ws_consumer_slots + _PRODUCER_THREADS
        self.ws_setmaxnreg = self.ws_threads > 256
        lay = self._layout_fc1 if is_fc1 else self._layout_fc2
        self.ws_a_slot = lay["a_slot"]
        self.ws_a_stages = lay["a_stages"]
        self.ws_bc_stages = lay["bc_stages"]
        self.ws_bc_slot = lay["bc_slot"]
        self.ws_a_off = lay["a_off"]
        self.ws_bc_off = lay["bc_off"]
        self.ws_raw_off = lay["raw_off"]
        self.ws_gate_hi_off = lay["gate_hi_off"]
        self.ws_gate_lo_off = lay["gate_lo_off"]
        self.ws_gate_sc_off = lay["gate_sc_off"]
        self.ws_fc2_meta_off = lay["fc2_meta_off"]
        self.ws_tile_off = lay["tile_off"]
        self.ws_bar_a_full = lay["bar_a_full"]
        self.ws_bar_a_empty = lay["bar_a_empty"]
        self.ws_bar_bc_full = lay["bar_bc_full"]
        self.ws_bar_bc_empty = lay["bar_bc_empty"]
        self.ws_bar_t_full = lay["bar_t_full"]
        self.ws_bar_t_empty = lay["bar_t_empty"]
        self.ws_claim_off = lay["claim_off"]
        self.ws_cons_flag_off = lay["cons_flag_off"]
        self.ws_smem_bytes = lay["smem_bytes"]
        self.shared_words = lay["shared_words"]

    # ------------------------------------------------------------------
    # Host entry: extends W4A16MixedTrellisWSKernel.__call__ with trailing
    # (down_svh_ptr, output_ptr, accum_shift) for fused direct-reduce FC2,
    # leaving all non-fused controls (MCG/MUL1/A16/retrofit) ABI-unchanged.
    # ------------------------------------------------------------------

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
        down_svh_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        accum_shift: cutlass.Int32,
    ):
        self._launch(
            rotation_input_ptr,
            rotation_gate,
            rotation_up,
            t0_w13_ptr,
            t0_w2_ptr,
            t0_w13_scales_ptr,
            t0_w2_scales_ptr,
            t0_w13_global_ptr,
            t0_w2_global_ptr,
            t1_w13_ptr,
            t1_w2_ptr,
            t1_w13_scales_ptr,
            t1_w2_scales_ptr,
            t1_w13_global_ptr,
            t1_w2_global_ptr,
            fc1,
            activated,
            fc2,
            packed_route_indices,
            raw_topk_ids,
            block_expert_ids,
            packed_route_count,
            descriptor_map_ptr,
            global_to_combined_ptr,
            topk_weights_ptr,
            fc1_scratch,
            fc2_scratch,
            workspace,
            intermediate_rotations_ptr,
            gate_suh_ptr,
            up_suh_ptr,
            trellis_lut_ptr,
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            grid_x,
            stream,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            route_num_experts,
            down_svh_ptr,
            output_ptr,
            accum_shift,
        )

    @cute.jit
    def _launch(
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
        down_svh_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        accum_shift: cutlass.Int32,
        # Row-address programs only (#623): FC2 route tables and rows, then the optional
        # second FC2 token range. Contiguous programs keep the base host ABI.
        fc2_routes_ptr: cute.Pointer | None = None,
        fc2_blocks_ptr: cute.Pointer | None = None,
        fc2_count_ptr: cute.Pointer | None = None,
        fc2_rows: cutlass.Int32 | None = None,
        tail_routes_ptr: cute.Pointer | None = None,
        tail_blocks_ptr: cute.Pointer | None = None,
        tail_count_ptr: cute.Pointer | None = None,
        tail_activated_ptr: cute.Pointer | None = None,
        tail_topk_weights_ptr: cute.Pointer | None = None,
        tail_output_ptr: cute.Pointer | None = None,
    ):
        tier0_experts = Int64(tier0_num_experts)
        tier1_experts = Int64(tier1_num_experts)
        tier0_fc2 = Int64(tier0_fc2_experts)
        tier1_fc2 = Int64(tier1_fc2_experts)
        tier0_gate = Int64(tier0_gate_experts)
        tier1_gate = Int64(tier1_gate_experts)
        total_experts = tier0_experts + tier1_experts
        h16 = Int64(self.hidden_size // 16)
        fc1_n16 = Int64(self.driver.fc1_cols // 16)
        i16 = Int64(self.intermediate_size // 16)
        b0 = Int64(self.ws_tile_words[0])
        b1 = Int64(self.ws_tile_words[1])
        fc1_cols = Int64(self.driver.fc1_cols)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        tier0_fc1_e = (
            tier0_gate
            if cutlass.const_expr(self.driver.activation_is_gated)
            else Int64(tier0_up_experts)
        )
        tier1_fc1_e = (
            tier1_gate
            if cutlass.const_expr(self.driver.activation_is_gated)
            else Int64(tier1_up_experts)
        )
        t0_w13 = flat(t0_w13_ptr, tier0_fc1_e * h16 * fc1_n16 * b0)
        t1_w13 = flat(t1_w13_ptr, tier1_fc1_e * h16 * fc1_n16 * b1)
        t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * b0)
        t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * b1)
        t0_w13_global = flat(t0_w13_global_ptr, tier0_fc1_e * fc1_cols)
        t1_w13_global = flat(t1_w13_global_ptr, tier1_fc1_e * fc1_cols)
        t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2 * Int64(self.hidden_size))
        t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2 * Int64(self.hidden_size))
        descriptor_map = flat(descriptor_map_ptr, Int64(3) * total_experts)
        rot_mult = 3 if self.driver.activation_is_gated else 2
        intermediate_rotations = flat(
            intermediate_rotations_ptr, total_experts * Int64(rot_mult * self.intermediate_size)
        )
        suh_rows = Int64(1) if cutlass.const_expr(self.broadcast_suh) else total_experts
        gate_suh = flat(gate_suh_ptr, suh_rows * Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, suh_rows * Int64(self.hidden_size))
        svh_rows = Int64(1) if cutlass.const_expr(self.broadcast_svh) else total_experts
        down_svh = flat(down_svh_ptr, svh_rows * Int64(self.hidden_size))
        output_out = flat(output_ptr, active_m.to(Int64) * Int64(self.hidden_size))
        topk_weights = flat(topk_weights_ptr, active_m.to(Int64) * Int64(self.top_k))
        rotation_input = flat(rotation_input_ptr, active_m.to(Int64) * Int64(self.hidden_size))
        if cutlass.const_expr(self.row_addresses):
            output_out = flat(output_ptr, active_m.to(Int64))
            rotation_input = flat(rotation_input_ptr, active_m.to(Int64))

        fc1_a_src = rotation_input
        fc1_meta_src = fc1
        if cutlass.const_expr(self.ws_prerotate_a8):
            global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64))
            if cutlass.const_expr(self.ws_shared_rot):
                self.ws_token_quant_rot16_a8_kernel(
                    rotation_input,
                    rotation_gate,
                    fc1,
                    gate_suh,
                    active_m,
                ).launch(
                    grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                    block=[256, 1, 1],
                    stream=stream,
                )
            elif cutlass.const_expr(self.broadcast_suh):
                self.ws_token_prerotate_a8_kernel(
                    rotation_input,
                    rotation_gate,
                    fc1,
                    gate_suh,
                    up_suh,
                    active_m,
                ).launch(
                    grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                    block=[256, 1, 1],
                    stream=stream,
                )
            else:
                self.ws_route_prerotate_a8_kernel(
                    rotation_input,
                    rotation_gate,
                    fc1,
                    gate_suh,
                    up_suh,
                    raw_topk_ids,
                    global_to_combined,
                    route_num_experts,
                    tier0_num_experts + tier1_num_experts,
                    active_m,
                ).launch(
                    grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                    block=[256, 1, 1],
                    stream=stream,
                )
            fc1_a_src = rotation_gate

        workspace = self._ws_launch_args(workspace, workspace)
        self._ws_set_phase(True)
        if cutlass.const_expr(self.ws_m128_fc1):
            fc1_lay = self._m128_fc1_layout
            self.m128_fc1_act_a8_kernel(
                fc1_a_src,
                fc1_meta_src,
                t0_w13,
                t1_w13,
                t0_w13_global,
                t1_w13_global,
                activated,
                intermediate_rotations,
                topk_weights,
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
                workspace,
            ).launch(
                grid=(grid_x * Int32(fc1_lay["ctas_per_sm"]), 1, 1),
                block=[fc1_lay["threads"], 1, 1],
                min_blocks_per_mp=fc1_lay["ctas_per_sm"],
                stream=stream,
            )
        else:
            self.ws_fc1_act_a8_kernel(
                fc1_a_src,
                fc1_meta_src,
                t0_w13,
                t1_w13,
                t0_w13_global,
                t1_w13_global,
                activated,
                intermediate_rotations,
                topk_weights,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                active_m,
                workspace,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )

        self._ws_set_phase(False)
        fc2_routes = packed_route_indices
        fc2_blocks = block_expert_ids
        fc2_count = packed_route_count
        fc2_m = active_m
        if cutlass.const_expr(self.ws_fc2_split):
            # Merged waves (#623): the host may run FC2 as two token-range passes, each with
            # its own expert-packed route tables (FC1 keeps the one merged pass).
            fc2_routes = flat(fc2_routes_ptr, Int64(self.ws_m))
            fc2_blocks = flat(fc2_blocks_ptr, Int64(1))
            fc2_count = flat(fc2_count_ptr, Int64(1))
            fc2_m = fc2_rows
        fc2_weights = (t0_w2, t1_w2, t0_w2_global, t1_w2_global)
        fc2_experts = (
            descriptor_map, tier0_num_experts, tier1_num_experts, tier0_fc2_experts, tier1_fc2_experts,
        )
        if cutlass.const_expr(self.ws_m128_fc2):
            fc2_lay = self._m128_fc2_layout
            self.m128_fc2_a8_kernel(
                activated, *fc2_weights, down_svh, topk_weights,
                fc2_routes, fc2_blocks, fc2_count, *fc2_experts, fc2_m, workspace, accum_shift,
            ).launch(
                grid=(grid_x * Int32(fc2_lay["ctas_per_sm"]), 1, 1),
                block=[fc2_lay["threads"], 1, 1],
                min_blocks_per_mp=fc2_lay["ctas_per_sm"],
                stream=stream,
            )
        else:
            self.ws_fc2_a8_kernel(
                activated, *fc2_weights, output_out, down_svh, topk_weights,
                fc2_routes, fc2_blocks, fc2_count, *fc2_experts, fc2_m, workspace, accum_shift,
            ).launch(grid=(grid_x, 1, 1), block=[self.ws_threads, 1, 1], min_blocks_per_mp=1, stream=stream)
        if cutlass.const_expr(self.ws_fc2_split):
            tail_m = active_m - fc2_rows
            if tail_m > Int32(0):
                self.ws_fc2_a8_tail_kernel(
                    flat(tail_activated_ptr, Int64(16)), *fc2_weights,
                    flat(tail_output_ptr, tail_m.to(Int64)), down_svh,
                    flat(tail_topk_weights_ptr, tail_m.to(Int64) * Int64(self.top_k)),
                    flat(tail_routes_ptr, Int64(self.ws_m)), flat(tail_blocks_ptr, Int64(1)),
                    flat(tail_count_ptr, Int64(1)), *fc2_experts, tail_m, workspace, accum_shift,
                    fc2_rows,
                ).launch(grid=(grid_x, 1, 1), block=[self.ws_threads, 1, 1], min_blocks_per_mp=1, stream=stream)
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    # ------------------------------------------------------------------
    # Hoisted packed-FP16 quarter-row INT8 prerotation (SM120 / bcast SUH)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_route_gather(self, hdr: Int32, tid: Int32, weight_base: Int64, exp_base=None):
        """Keep one row per lane, broadcasting it as each H128 reaches its epilogue."""
        row = (tid & Int32(15)) * Int32(4) + ((tid >> Int32(5)) & Int32(3))
        route = ld_shared_i32_relaxed(hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + row * Int32(4))
        # Invalid slots are masked by the epilogue. Use a legal address even
        # for those lanes so the two gathers issue without branch divergence.
        safe = cutlass.select_(route >= Int32(0), route, Int32(0))
        weight = ld_global_nc_u32(weight_base + Int64(safe) * Int64(4))
        exponent = Uint32(0)
        if cutlass.const_expr(exp_base is not None):
            exponent = ld_global_nc_u32(exp_base + Int64(safe // Int32(self.top_k)) * Int64(4))
        return weight, exponent

    @cute.jit
    def _quantize_and_store_a8_warp(
        self,
        h0: Float32,
        h1: Float32,
        h2: Float32,
        h3: Float32,
        lane: Int32,
        odd: Int32,
        src_lane: Int32,
        q_dst: Int64,
        meta_addr: Int64,
        route: Int32,
        topk_weights_base: Int64,
        tok_exp_base: Int64,
        stream_store: cutlass.Constexpr,
        route_weight=None,
    ):
        """Quantize 128 unscaled H128 elems across one warp -> IMMA-order INT8 + (a_sc, t6_bias) + tok_exp."""
        amax = _fmax_abs_f32(_fmax_abs_f32(Float32(0.0), h0), h1)
        amax = _fmax_abs_f32(_fmax_abs_f32(amax, h2), h3)
        for st in cutlass.range_constexpr(5):
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << st))
        inv = _rcp_approx_127(amax)
        nat = f32x4_to_s8x4(h0, h1, h2, h3, inv)
        lo_w = cute.arch.shuffle_sync(nat, src_lane)
        hi_w = cute.arch.shuffle_sync(nat, src_lane + Int32(2))
        q_out = cutlass.select_(
            odd != Int32(0),
            prmt_b32(lo_w, hi_w, 0x7632),
            prmt_b32(lo_w, hi_w, 0x5410),
        )
        if cutlass.const_expr(stream_store):
            st_global_u32_l2hint(q_dst, q_out, create_l2_evict_first_policy())
        else:
            st_global_u32(q_dst, q_out)
        a_sc = amax * Float32(_RS_H128_DIV_127)
        t6_b = Float32(0.0)
        if cutlass.const_expr(self.ws_has_t6):
            s_sum = dp4a_s8_ones(nat, Int32(0))
            for st in cutlass.range_constexpr(5):
                s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << st)
            t6_b = -Float32(s_sum) * a_sc
        if cutlass.const_expr(self.ws_store_fc2_row_sum):
            s_sum = dp4a_s8_ones(nat, Int32(0))
            for st in cutlass.range_constexpr(5):
                s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << st)
            t6_b = _s32_bits_as_f32(s_sum)
        if lane == Int32(0):
            if cutlass.const_expr(stream_store):
                st_global_v2_u32_l2hint(
                    meta_addr, _f32_as_u32(a_sc), _f32_as_u32(t6_b), create_l2_evict_first_policy()
                )
            else:
                st_global_v2_u32(meta_addr, _f32_as_u32(a_sc), _f32_as_u32(t6_b))
            tok = route // Int32(self.top_k)
            if cutlass.const_expr(route_weight is not None):
                wt_abs = _fabs_f32(u32_as_f32(route_weight))
            else:
                wt_abs = _fabs_f32(
                    u32_as_f32(ld_global_nc_u32(topk_weights_base + Int64(route) * Int64(4)))
                )
            a_nz = (_f32_as_u32(a_sc) & Uint32(0x7FFFFFFF)) > Uint32(0)
            w_nz = (_f32_as_u32(wt_abs) & Uint32(0x7FFFFFFF)) > Uint32(0)
            if a_nz and w_nz:
                prod_u = _f32_as_u32(a_sc * wt_abs) & Uint32(0x7FFFFFFF)
                e_bits = prod_u >> Uint32(23)
                e_bits = cutlass.select_(e_bits == Uint32(0), Uint32(1), e_bits)
                _red_max_u32(tok_exp_base + Int64(tok) * Int64(4), e_bits)

    @cute.kernel
    def ws_token_prerotate_a8_kernel(
        self,
        x_input: cute.Tensor,
        rot_out: cute.Tensor,
        meta_out: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        active_m: Int32,
    ):
        """O(T) exact-prenorm packed-FP16 quarter-row H128 + 16B coalesced INT8 store."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        part = lane & Int32(3)
        quad_id = tid >> Int32(2)
        nblk = Int32(self.hidden_size // 128)
        unit = Int32(bidx) * Int32(64) + quad_id
        stride = Int32(gdim) * Int32(64)
        # With row sums, let each quad rotate one projection to retire X
        # before quantization and keep the transform in registers.
        is_gated = self.driver.activation_is_gated
        total = active_m * nblk
        if cutlass.const_expr(is_gated and self.ws_flat_rotation):
            total = total * Int32(2)
        h_i64 = Int64(self.hidden_size)
        meta_row_b = Int64(self.hidden_size // (8 if is_gated else 16))
        meta_half_b = Int64(self.hidden_size // 16)
        x_base = get_ptr_as_int64(x_input, Int64(0))
        rot_base = get_ptr_as_int64(rot_out, Int64(0))
        meta_base = get_ptr_as_int64(meta_out, Int64(0))
        suh_bases = (get_ptr_as_int64(gate_suh, Int64(0)), get_ptr_as_int64(up_suh, Int64(0)))
        part_col = Int64(part * Int32(32))

        while unit < total:
            tok = unit // nblk
            kb = unit - tok * nblk
            if cutlass.const_expr(is_gated and self.ws_flat_rotation):
                which = tok & Int32(1)
                tok = tok >> Int32(1)
            blk_col = Int64(kb) * Int64(128) + part_col
            xb = []
            for i in cutlass.range_constexpr(4):
                src = x_base + (Int64(tok) * h_i64 + blk_col) * Int64(2) + Int64(16 * i)
                if cutlass.const_expr(self.row_addresses):
                    src = x_input[Int64(tok)] + blk_col * Int64(2) + Int64(16 * i)
                x0, x1, x2, x3 = ld_global_nc_v4_u32(src)
                xb.extend((x0, x1, x2, x3))
            mb = _b32_and(xb[0], Uint32(_A8_H2_ABS_MASK))
            for i in cutlass.range_constexpr(1, 16):
                mb = _bf16x2_max_abs(mb, xb[i])
            m_u32 = _u32_max_halves(mb)
            for bi in cutlass.range_constexpr(2):
                m_u32 = _u32_max(m_u32, cute.arch.shuffle_sync_bfly(m_u32, offset=1 << bi))
            pre_bf16x2, unscale = _bf16_prenorm_scales(m_u32)
            xh = [cvt_bf16x2_to_f16x2(_bf16x2_mul(xb[i], pre_bf16x2)) for i in range(16)]
            row_rot = rot_base + Int64(tok) * (
                Int64(2) * h_i64 if cutlass.const_expr(is_gated) else h_i64
            )
            row_meta = meta_base + Int64(tok) * meta_row_b + Int64(kb) * Int64(8)
            if cutlass.const_expr(is_gated):
                for proj in cutlass.range_constexpr(1 if self.ws_flat_rotation else 2):
                    suh = suh_bases[proj]
                    plane = Int64(proj)
                    if cutlass.const_expr(self.ws_flat_rotation):
                        suh = cutlass.select_(which == Int32(0), suh_bases[0], suh_bases[1])
                        plane = Int64(which)
                    sw = []
                    for i in cutlass.range_constexpr(4):
                        s0, s1, s2, s3 = ld_global_nc_v4_u32(
                            suh + blk_col * Int64(2) + Int64(16 * i)
                        )
                        sw.extend((s0, s1, s2, s3))
                    q, a_sc, bias = _a8_rot32_h2(xh, sw, unscale, lane, self.ws_has_t6, self.ws_needs_row_sum or self.ws_flat_rotation)
                    out_ptr = row_rot + plane * h_i64 + blk_col
                    for ch in cutlass.range_constexpr(2):
                        st_global_v4_u32(
                            out_ptr + Int64(16 * ch),
                            q[4 * ch], q[4 * ch + 1], q[4 * ch + 2], q[4 * ch + 3],
                        )
                    if part == Int32(0):
                        m_ptr = row_meta + plane * meta_half_b
                        st_global_v2_u32(m_ptr, _f32_as_u32(a_sc), _f32_as_u32(bias))
            else:
                suh = suh_bases[1]
                sw = []
                for i in cutlass.range_constexpr(4):
                    s0, s1, s2, s3 = ld_global_nc_v4_u32(
                        suh + blk_col * Int64(2) + Int64(16 * i)
                    )
                    sw.extend((s0, s1, s2, s3))
                q, a_sc, bias = _a8_rot32_h2(xh, sw, unscale, lane, self.ws_has_t6, self.ws_needs_row_sum or self.ws_flat_rotation)
                out_ptr = row_rot + blk_col
                for ch in cutlass.range_constexpr(2):
                    st_global_v4_u32(
                        out_ptr + Int64(16 * ch),
                        q[4 * ch], q[4 * ch + 1], q[4 * ch + 2], q[4 * ch + 3],
                    )
                if part == Int32(0):
                    st_global_v2_u32(row_meta, _f32_as_u32(a_sc), _f32_as_u32(bias))
            unit += stride

    @cute.kernel
    def ws_token_quant_rot16_a8_kernel(
        self,
        x_input: cute.Tensor,
        q_out: cute.Tensor,
        meta_out: cute.Tensor,
        suh: cute.Tensor,
        active_m: Int32,
    ):
        """Shared-SUH token pass (#622): one INT8 H128 row per token for both FC1 projections.

        Eight threads per (token, H128 block), each holding the 16 K elements its in-tile
        producer twin would (``_ws_rot_raw_slab16``), through the same ``_a8_rot16_h2``:
        the INT8 payload and its ``(a_sc, t6_bias)`` are bit-identical to the in-tile ones.
        Payload ``[T, H]`` INT8, meta ``[T, H/128]`` float2.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        chunk = tid & Int32(7)
        nblk = Int32(self.hidden_size // 128)
        unit = Int32(bidx) * Int32(32) + (tid >> Int32(3))
        stride = Int32(gdim) * Int32(32)
        total = active_m * nblk
        h_i64 = Int64(self.hidden_size)
        x_base = get_ptr_as_int64(x_input, Int64(0))
        q_base = get_ptr_as_int64(q_out, Int64(0))
        meta_base = get_ptr_as_int64(meta_out, Int64(0))
        suh_base = get_ptr_as_int64(suh, Int64(0))
        chunk_col = Int64(chunk * Int32(16))
        # Every thread of a warp runs the same trip count (shuffles inside _a8_rot16_h2).
        trips = (total + stride - Int32(1)) // stride
        it = Int32(0)
        while it < trips:
            live = unit < total
            safe = cutlass.select_(live, unit, Int32(0))
            tok = safe // nblk
            kb = safe - tok * nblk
            col = Int64(kb) * Int64(128) + chunk_col
            x_addr = x_base + (Int64(tok) * h_i64 + col) * Int64(2)
            if cutlass.const_expr(self.row_addresses):
                x_addr = x_input[tok].to(Int64) + col * Int64(2)
            x0, x1, x2, x3 = ld_global_nc_v4_u32(x_addr)
            x4, x5, x6, x7 = ld_global_nc_v4_u32(x_addr + Int64(16))
            s0, s1, s2, s3 = ld_global_nc_v4_u32(suh_base + col * Int64(2))
            s4, s5, s6, s7 = ld_global_nc_v4_u32(suh_base + col * Int64(2) + Int64(16))
            xh = (
                cvt_bf16x2_to_f16x2(x0),
                cvt_bf16x2_to_f16x2(x1),
                cvt_bf16x2_to_f16x2(x2),
                cvt_bf16x2_to_f16x2(x3),
                cvt_bf16x2_to_f16x2(x4),
                cvt_bf16x2_to_f16x2(x5),
                cvt_bf16x2_to_f16x2(x6),
                cvt_bf16x2_to_f16x2(x7),
            )
            q, a_sc, bias = _a8_rot16_h2(
                xh, (s0, s1, s2, s3, s4, s5, s6, s7), lane, bool(self.ws_has_t6), self.ws_needs_row_sum
            )
            if live:
                st_global_v4_u32(q_base + Int64(tok) * h_i64 + col, q[0], q[1], q[2], q[3])
                if chunk == Int32(0):
                    st_global_v2_u32(
                        meta_base + (Int64(tok) * Int64(nblk) + Int64(kb)) * Int64(8),
                        _f32_as_u32(a_sc),
                        _f32_as_u32(bias),
                    )
            unit += stride
            it += Int32(1)

    @cute.kernel
    def ws_route_prerotate_a8_kernel(
        self,
        x_input: cute.Tensor,
        rot_out: cute.Tensor,
        meta_out: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        active_m: Int32,
    ):
        """Token-major exact-prenorm packed-FP16 quarter-row H128 + 16B coalesced INT8 store."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        part = lane & Int32(3)
        quad = lane >> Int32(2)
        nblk = Int32(self.hidden_size // 128)
        unit = Int32(bidx) * Int32(8) + (tid >> Int32(5))
        stride = Int32(gdim) * Int32(8)
        is_gated = self.driver.activation_is_gated
        total = active_m * nblk
        h_i64 = Int64(self.hidden_size)
        meta_row_b = Int64(self.hidden_size // (8 if is_gated else 16))
        meta_half_b = Int64(self.hidden_size // 16)
        topk_i32 = Int32(self.top_k)
        topk_i64 = Int64(self.top_k)
        x_base = get_ptr_as_int64(x_input, Int64(0))
        rot_base = get_ptr_as_int64(rot_out, Int64(0))
        meta_base = get_ptr_as_int64(meta_out, Int64(0))
        suh_bases = (get_ptr_as_int64(gate_suh, Int64(0)), get_ptr_as_int64(up_suh, Int64(0)))
        part_col = Int64(part * Int32(32))
        route_passes = (self.top_k + 7) // 8

        # A quad owns one expert and H128. For top-4, assign the
        # otherwise idle upper half-warp to the adjacent H128 of the same
        # token. Both halves share the expert gather. All H128 butterflies
        # and integer reductions stay within their original four lanes.
        pair_blocks = self.ws_gather_routes and self.top_k == 4
        if cutlass.const_expr(pair_blocks):
            nblk = Int32(self.hidden_size // 256)
            total = active_m * nblk
            quad = quad & Int32(3)

        while unit < total:
            tok = unit // nblk
            kb = unit - tok * nblk
            if cutlass.const_expr(pair_blocks):
                kb = kb * Int32(2) + (lane >> Int32(4))
            blk_col = Int64(kb) * Int64(128) + part_col
            xb = []
            for i in cutlass.range_constexpr(4):
                src = x_base + (Int64(tok) * h_i64 + blk_col) * Int64(2) + Int64(16 * i)
                if cutlass.const_expr(self.row_addresses):
                    src = x_input[Int64(tok)] + blk_col * Int64(2) + Int64(16 * i)
                x0, x1, x2, x3 = ld_global_nc_v4_u32(src)
                xb.extend((x0, x1, x2, x3))
            mb = _b32_and(xb[0], Uint32(_A8_H2_ABS_MASK))
            for i in cutlass.range_constexpr(1, 16):
                mb = _bf16x2_max_abs(mb, xb[i])
            m_u32 = _u32_max_halves(mb)
            for bi in cutlass.range_constexpr(2):
                m_u32 = _u32_max(m_u32, cute.arch.shuffle_sync_bfly(m_u32, offset=1 << bi))
            pre_bf16x2, unscale = _bf16_prenorm_scales(m_u32)
            xh = [cvt_bf16x2_to_f16x2(_bf16x2_mul(xb[i], pre_bf16x2)) for i in range(16)]
            tok_route0 = Int64(tok) * topk_i64
            for rp in cutlass.range_constexpr(route_passes):
                r_off = Int32(8 * rp)
                my_exp = Int32(-1)
                r_lane = r_off + lane
                if lane < Int32(8) and r_lane < topk_i32:
                    g_exp = raw_topk_ids[Int64(tok) * topk_i64 + Int64(r_lane)].to(Int32)
                    if g_exp >= Int32(0) and g_exp < route_num_experts:
                        c_exp = global_to_combined[g_exp].to(Int32)
                        if c_exp >= Int32(0) and c_exp < total_experts:
                            my_exp = c_exp
                expert = cute.arch.shuffle_sync(my_exp, quad)
                ok = (expert >= Int32(0)).to(Int32)
                safe = cutlass.select_(ok != Int32(0), expert, Int32(0))
                route_id = tok_route0 + Int64(r_off + quad)
                row_rot = rot_base + route_id * (
                    Int64(2) * h_i64 if cutlass.const_expr(is_gated) else h_i64
                )
                row_meta = meta_base + route_id * meta_row_b + Int64(kb) * Int64(8)
                if cutlass.const_expr(is_gated):
                    for proj in cutlass.range_constexpr(2):
                        sw = []
                        for i in cutlass.range_constexpr(4):
                            s0, s1, s2, s3 = ld_global_nc_v4_u32(
                                suh_bases[proj]
                                + (Int64(safe) * h_i64 + blk_col) * Int64(2)
                                + Int64(16 * i)
                            )
                            sw.extend((s0, s1, s2, s3))
                        q, a_sc, bias = _a8_rot32_h2(xh, sw, unscale, lane, self.ws_has_t6, self.ws_needs_row_sum or self.ws_flat_rotation)
                        if ok != Int32(0):
                            out_ptr = (
                                row_rot
                                + (Int64(0) if cutlass.const_expr(proj == 0) else h_i64)
                                + blk_col
                            )
                            for ch in cutlass.range_constexpr(2):
                                st_global_v4_u32(
                                    out_ptr + Int64(16 * ch),
                                    q[4 * ch], q[4 * ch + 1], q[4 * ch + 2], q[4 * ch + 3],
                                )
                            if part == Int32(0):
                                m_ptr = row_meta + (
                                    Int64(0) if cutlass.const_expr(proj == 0) else meta_half_b
                                )
                                st_global_v2_u32(m_ptr, _f32_as_u32(a_sc), _f32_as_u32(bias))
                else:
                    sw = []
                    for i in cutlass.range_constexpr(4):
                        s0, s1, s2, s3 = ld_global_nc_v4_u32(
                            suh_bases[1]
                            + (Int64(safe) * h_i64 + blk_col) * Int64(2)
                            + Int64(16 * i)
                        )
                        sw.extend((s0, s1, s2, s3))
                    q, a_sc, bias = _a8_rot32_h2(xh, sw, unscale, lane, self.ws_has_t6, self.ws_needs_row_sum or self.ws_flat_rotation)
                    if ok != Int32(0):
                        out_ptr = row_rot + blk_col
                        for ch in cutlass.range_constexpr(2):
                            st_global_v4_u32(
                                out_ptr + Int64(16 * ch),
                                q[4 * ch], q[4 * ch + 1], q[4 * ch + 2], q[4 * ch + 3],
                            )
                        if part == Int32(0):
                            st_global_v2_u32(row_meta, _f32_as_u32(a_sc), _f32_as_u32(bias))
            unit += stride

    # ------------------------------------------------------------------
    # Entry kernels: Paired N=256 (or 128) FC1+Act and full-depth 9-bit FC2
    # ------------------------------------------------------------------

    @cute.kernel
    def ws_fc1_act_a8_kernel(
        self,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        active_m: Int32,
        workspace,
    ):
        self._ws_gemm_a8(
            True,
            a_src,
            a_meta_src,
            t0_w,
            t1_w,
            t0_global,
            t1_global,
            c_out,
            intermediate_rotations,
            a_src,
            topk_weights,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            gate_suh,
            up_suh,
            tier0_num_experts,
            tier1_num_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            active_m,
            workspace,
            Int32(0),
        )

    @cute.kernel
    def ws_fc2_a8_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        active_m: Int32,
        workspace,
        accum_shift: Int32,
    ):
        self._ws_gemm_a8(
            False,
            a_src,
            a_src,
            t0_w,
            t1_w,
            t0_global,
            t1_global,
            c_out,
            a_src,
            down_svh,
            topk_weights,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            a_src,
            a_src,
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            workspace,
            accum_shift,
        )

    @cute.kernel
    def ws_fc2_a8_tail_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        active_m: Int32,
        workspace,
        accum_shift: Int32,
        tok_base: Int32,
    ):
        """``ws_fc2_a8_kernel`` over the token range that starts at ``tok_base``: every table is
        the range's own (local rows) except the per-token exponents, read at ``tok_base + row``."""
        self._ws_fc2_tok_base = tok_base
        self._ws_gemm_a8(
            False,
            a_src,
            a_src,
            t0_w,
            t1_w,
            t0_global,
            t1_global,
            c_out,
            a_src,
            down_svh,
            topk_weights,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            a_src,
            a_src,
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            workspace,
            accum_shift,
        )
        self._ws_fc2_tok_base = None

    @cute.jit
    def _ws_gemm_a8(
        self,
        is_fc1: cutlass.Constexpr,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
        active_m: Int32,
        workspace,
        accum_shift: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.ws_a_stages):
                _mbar_init(base + Int32(self.ws_bar_a_full + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_a_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(self.ws_bc_stages):
                _mbar_init(base + Int32(self.ws_bar_bc_full + 8 * s), Int32(1))
                _mbar_init(
                    base + Int32(self.ws_bar_bc_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(_TILE_STAGES):
                _mbar_init(base + Int32(self.ws_bar_t_full + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_t_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            _fence_mbar_init()
        if cutlass.const_expr((not is_fc1) and self.ws_fc2_in_kernel_finalize):
            route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
            total_exp = tier0_num_experts + tier1_num_experts
            my_cnt = Int32(0)
            rb_i = tid
            while rb_i < route_blocks:
                cb = block_expert_ids[rb_i].to(Int32)
                dt, _dl = self._ws_proj_tier(
                    cb, Int32(2), tier0_lo_experts, tier1_lo_experts, descriptor_map, total_exp
                )
                if dt >= Int32(0):
                    my_cnt += Int32(1)
                rb_i += Int32(self.ws_threads)
            w_cnt = cute.arch.warp_redux_sync(my_cnt, "add")
            if (tid & Int32(31)) == Int32(0):
                st_shared_i32(base + (tid >> Int32(5)) * Int32(4), w_cnt)
            cute.arch.sync_threads()
            if tid == Int32(0):
                vr = Int32(0)
                for wi in cutlass.range_constexpr(self.ws_threads // 32):
                    vr += ld_shared_i32_relaxed(base + Int32(wi * 4))
                st_shared_i32(base + Int32(self.ws_cons_flag_off + 8), vr)
        cute.arch.sync_threads()

        k_size = self.hidden_size if is_fc1 else self.intermediate_size
        n_total = self.driver.fc1_cols if is_fc1 else self.hidden_size

        if tid >= Int32(self.ws_consumer_slots):
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_dealloc(_FITQ_PRODUCER_REGS)
            self._ws_producer_a8(
                is_fc1,
                k_size,
                n_total,
                base,
                tid - Int32(self.ws_consumer_slots),
                Int32(bidx),
                Int32(gdim),
                active_m,
                a_src,
                a_meta_src,
                t0_w,
                t1_w,
                t0_global,
                t1_global,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                tier0_num_experts,
                tier1_num_experts,
                tier0_lo_experts,
                tier1_lo_experts,
                tier0_hi_experts,
                tier1_hi_experts,
                workspace,
            )
        else:
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_alloc(_FITQ_CONSUMER_REGS)
            self._ws_consumer_a8(
                is_fc1,
                k_size,
                n_total,
                base,
                tid,
                Int32(bidx),
                Int32(gdim),
                active_m,
                c_out,
                intermediate_rotations,
                down_svh,
                topk_weights,
                workspace,
                accum_shift,
            )

    # ------------------------------------------------------------------
    # Tile scheduling (FC1: 1 paired claim = gate + up of N=256/128; FC2: N=256/128)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_proj_tier(
        self,
        combined: Int32,
        row: Int32,
        bound0: Int32,
        bound1: Int32,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
    ):
        tier = Int32(-1)
        local = Int32(0)
        if combined >= Int32(0) and combined < total_experts:
            descriptor = descriptor_map[Int64(row) * Int64(total_experts) + Int64(combined)].to(
                Int32
            )
            if descriptor >= Int32(0):
                d_tier = descriptor >> Int32(self.descriptor_bits)
                d_local = descriptor & Int32((1 << self.descriptor_bits) - 1)
                if d_tier == Int32(0) and d_local < bound0:
                    tier = Int32(0)
                    local = d_local
                if d_tier == Int32(1) and d_local < bound1:
                    tier = Int32(1)
                    local = d_local
        return tier, local

    @cute.jit
    def _ws_tile_meta(
        self,
        is_fc1: cutlass.Constexpr,
        t: Int32,
        n_tiles: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
    ):
        rb = t // n_tiles
        nt = t - rb * n_tiles
        combined = block_expert_ids[rb].to(Int32)
        total = tier0_num_experts + tier1_num_experts
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.driver.activation_is_gated):
                gt, gl = self._ws_proj_tier(
                    combined, Int32(0), tier0_lo_experts, tier1_lo_experts, descriptor_map, total
                )
                ut, ul = self._ws_proj_tier(
                    combined, Int32(1), tier0_hi_experts, tier1_hi_experts, descriptor_map, total
                )
                return rb, nt, combined, gt, gl, ut, ul
            else:
                ut, ul = self._ws_proj_tier(
                    combined, Int32(1), tier0_hi_experts, tier1_hi_experts, descriptor_map, total
                )
                return rb, nt, combined, ut, ul, ut, ul
        else:
            dt, dl = self._ws_proj_tier(
                combined, Int32(2), tier0_lo_experts, tier1_lo_experts, descriptor_map, total
            )
            return rb, nt, combined, dt, dl, dt, dl

    @cute.jit
    def _ws_next_claim(
        self,
        is_fc1: cutlass.Constexpr,
        j: Int32,
        nclaimed: Int32,
        cta: Int32,
        grid: Int32,
        route_blocks: Int32,
        n_tiles: Int32,
        claim_base: Int32,
        counter_addr: Int64,
        ptid: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
    ):
        total_tiles = route_blocks * n_tiles
        meta = (
            n_tiles,
            block_expert_ids,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_lo_experts,
            tier1_lo_experts,
            tier0_hi_experts,
            tier1_hi_experts,
        )
        t = total_tiles
        rb = Int32(0)
        nt = Int32(0)
        combined = Int32(0)
        gt = Int32(-1)
        gl = Int32(0)
        ut = Int32(-1)
        ul = Int32(0)
        if cutlass.const_expr(self.ws_dynamic):
            slot = claim_base + (j % Int32(_CLAIM_SLOTS)) * Int32(4)
            if j >= nclaimed:
                if ptid == Int32(0):
                    c = total_tiles
                    found = Int32(0)
                    raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                    while found == Int32(0):
                        if raw_k >= total_tiles:
                            c = total_tiles
                            found = Int32(1)
                        else:
                            if cutlass.const_expr(is_fc1):
                                raw_rb = raw_k // n_tiles
                                c_nt = raw_k - raw_rb * n_tiles
                            else:
                                slice_nt = Int32(self.ws_fc2_slice_nt)
                                slice_tiles = route_blocks * slice_nt
                                slice_id = raw_k // slice_tiles
                                rem = raw_k - slice_id * slice_tiles
                                raw_rb = rem // slice_nt
                                nt_in = rem - raw_rb * slice_nt
                                c_nt = slice_id * slice_nt + nt_in
                            half_rb = raw_rb >> Int32(1)
                            c_rb = cutlass.select_(
                                (raw_rb & Int32(1)) == Int32(0),
                                half_rb,
                                route_blocks - Int32(1) - half_rb,
                            )
                            c_tile = c_rb * n_tiles + c_nt
                            _rb, _nt, _cb, cgt, _cgl, cut, _cul = self._ws_tile_meta(
                                is_fc1, c_tile, *meta
                            )
                            ok = (cgt >= Int32(0) and cut >= Int32(0)).to(Int32)
                            if ok != Int32(0):
                                c = c_tile
                                found = Int32(1)
                            else:
                                raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                    st_shared_i32(slot, c)
                _producer_bar_sync()
                nclaimed = j + Int32(1)
            t = ld_shared_i32_relaxed(slot)
            j += Int32(1)
            if t < total_tiles:
                rb, nt, combined, gt, gl, ut, ul = self._ws_tile_meta(is_fc1, t, *meta)
        else:
            found = Int32(0)
            while found == Int32(0):
                raw_k = cta + j * grid
                j += Int32(1)
                if raw_k >= total_tiles:
                    t = total_tiles
                    found = Int32(1)
                else:
                    if cutlass.const_expr(is_fc1):
                        t = raw_k
                    else:
                        slice_nt = Int32(self.ws_fc2_slice_nt)
                        slice_tiles = route_blocks * slice_nt
                        slice_id = raw_k // slice_tiles
                        rem = raw_k - slice_id * slice_tiles
                        c_rb = rem // slice_nt
                        nt_in = rem - c_rb * slice_nt
                        c_nt = slice_id * slice_nt + nt_in
                        t = c_rb * n_tiles + c_nt
                    rb, nt, combined, gt, gl, ut, ul = self._ws_tile_meta(is_fc1, t, *meta)
                    if gt >= Int32(0) and ut >= Int32(0):
                        found = Int32(1)
        return j, nclaimed, t, rb, nt, combined, gt, gl, ut, ul

    @cute.jit
    def _ws_valid_rows(self, packed_route_indices: cute.Tensor, rb: Int32, live: Int32, lane: Int32):
        count = Int32(0)
        for i in cutlass.range_constexpr((self.ws_m + 31) // 32):
            r = lane + Int32(32 * i)
            if r < Int32(self.ws_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(r)].to(Int32)
                if idx < live:
                    count += Int32(1)
        return cute.arch.warp_redux_sync(count, "add")

    @cute.jit
    def _ws_weight_row(
        self,
        is_fc1: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        nt: Int32,
        proj: Int32,
        local: Int32,
        tier: Int32,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
    ):
        words = Int32(self.ws_tile_words[0])
        wbase = get_ptr_as_int64(t0_w, Int64(0))
        gate_count = tier0_gate_experts
        if tier == Int32(1):
            words = Int32(self.ws_tile_words[1])
            wbase = get_ptr_as_int64(t1_w, Int64(0))
            gate_count = tier1_gate_experts
        tile_u32 = words.to(Int64)
        row_bytes = Int32(self.ws_n16 * 4) * words
        if cutlass.const_expr(is_fc1 and self.driver.activation_is_gated):
            half_n16 = Int64(n_total // 32)
            local_n16 = Int64(nt) * Int64(self.ws_n16)
            proj_expert_u32 = Int64(k_size // 16) * half_n16 * tile_u32
            plane_u32 = gate_count.to(Int64) * proj_expert_u32
            first_u32 = (
                Int64(proj) * plane_u32 + Int64(local) * proj_expert_u32 + local_n16 * tile_u32
            )
            stride_u32 = half_n16 * tile_u32
        else:
            n16_total = Int64(n_total // 16)
            first_u32 = (
                Int64(local) * Int64(k_size // 16) * n16_total * tile_u32
                + Int64(nt) * Int64(self.ws_n16) * tile_u32
            )
            stride_u32 = n16_total * tile_u32
        return wbase + first_u32 * Int64(4), stride_u32 * Int64(4), row_bytes

    @cute.jit
    def _ws_last_block(self, block_expert_ids: cute.Tensor, rb: Int32, route_blocks: Int32):
        last = Int32(1)
        e = block_expert_ids[rb].to(Int32)
        if cutlass.const_expr(self.ws_bidir_claim):
            half = (route_blocks + Int32(1)) >> Int32(1)
            if rb < half:
                if rb + Int32(1) < half:
                    if block_expert_ids[rb + Int32(1)].to(Int32) == e:
                        last = Int32(0)
            else:
                if rb - Int32(1) >= half:
                    if block_expert_ids[rb - Int32(1)].to(Int32) == e:
                        last = Int32(0)
        else:
            if rb + Int32(1) < route_blocks:
                if block_expert_ids[rb + Int32(1)].to(Int32) == e:
                    last = Int32(0)
        return last

    @cute.jit
    def _ws_issue_bc(
        self,
        base: Int32,
        slot: Int32,
        unit: Int32,
        wrow0: Int64,
        wstride: Int64,
        row_bytes: Int32,
        last_reader: Int32,
    ):
        bar = base + Int32(self.ws_bar_bc_full) + slot * Int32(_BARRIER_BYTES)
        dst = base + Int32(self.ws_bc_off) + slot * Int32(self.ws_bc_slot)
        _mbar_arrive_expect_tx(bar, row_bytes * Int32(4))
        if last_reader != Int32(0):
            policy = create_l2_evict_first_policy()
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar_l2hint(
                    dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar, policy
                )
        else:
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar(
                    dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar
                )

    @cute.jit
    def _ws_fitq_row_scales_proj(
        self,
        is_fc1: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        table: cute.Tensor,
        local: Int32,
        nt: Int32,
        proj: cutlass.Constexpr,
    ) -> Int64:
        if cutlass.const_expr(is_fc1 and self.driver.activation_is_gated):
            half = Int64(n_total // 2)
            plane = Int64(cute.size(table)) // Int64(2)
            index = Int64(proj) * plane + Int64(local) * half + Int64(nt) * Int64(self.ws_n)
        else:
            index = Int64(local) * Int64(n_total) + Int64(nt) * Int64(self.ws_n)
        return get_ptr_as_int64(table, Int64(0)) + index * Int64(self.fitq_srow_bytes)

    @cute.jit
    def _ws_publish_tile(
        self,
        base: Int32,
        ti: Int32,
        valid: Int32,
        rb: Int32,
        nt: Int32,
        gtier: Int32,
        utier: Int32,
        gscale: Float32,
        uscale: Float32,
        grs: Int64,
        urs: Int64,
        packed_route_indices: cute.Tensor,
        live: Int32,
        ptid: Int32,
        combined: Int32,
        is_end: cutlass.Constexpr = False,
    ):
        slot = ti % Int32(_TILE_STAGES)
        _mbar_wait(
            base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES),
            ((ti // Int32(_TILE_STAGES)) & Int32(1)) ^ Int32(1),
        )
        hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_tile_slot)
        if ptid == Int32(0):
            st_shared_i32(hdr, valid)
            st_shared_i32(hdr + Int32(4), rb)
            st_shared_i32(hdr + Int32(8), nt)
            st_shared_i32(hdr + Int32(12), gtier)
            st_shared_f32(hdr + Int32(16), gscale)
            st_shared_i32(hdr + Int32(20), (grs & Int64(0xFFFFFFFF)).to(Int32))
            st_shared_i32(hdr + Int32(24), (grs >> Int64(32)).to(Int32))
            st_shared_i32(hdr + Int32(28), combined)
            st_shared_i32(hdr + Int32(32), utier)
            st_shared_f32(hdr + Int32(36), uscale)
            st_shared_i32(hdr + Int32(40), (urs & Int64(0xFFFFFFFF)).to(Int32))
            st_shared_i32(hdr + Int32(44), (urs >> Int64(32)).to(Int32))
        if cutlass.const_expr(not is_end):
            if ptid < Int32(self.ws_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(ptid)].to(Int32)
                if idx >= live:
                    idx = Int32(-1)
                st_shared_i32(hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + ptid * Int32(4), idx)
        _mbar_arrive(base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES))

    # ------------------------------------------------------------------
    # Producer: Mode A (pre-quantized INT8 cp.async: SM120 FC1 & ALL FC2)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_load_rows_int8(
        self,
        is_fc1: cutlass.Constexpr,
        rows: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb: Int32,
        ptid: Int32,
        live: Int32,
    ):
        use_token_id = is_fc1 and self.broadcast_suh
        for i in cutlass.range_constexpr(self.ws_m // 16 + 1):
            r = (ptid >> Int32(3)) + Int32(16 * i)
            if cutlass.const_expr(i == self.ws_m // 16):
                r = ptid
            row_id = Int32(-1)
            if r < Int32(self.ws_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(r)].to(Int32)
                if idx < live:
                    row_id = (idx // Int32(self.top_k)) if cutlass.const_expr(use_token_id) else idx
            rows[i] = row_id

    @cute.jit
    def _ws_issue_a_int8(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        rows: cute.Tensor,
        avalid: Int32,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        proj: Int32,
        ptid: Int32,
        bar: Int32,
    ):
        a_dst = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        c = ptid & Int32(7)
        src_base = get_ptr_as_int64(a_src, Int64(0))
        single_fc1_rot = self.ws_shared_rot or (not self.driver.activation_is_gated)
        fc1_projs = 1 if single_fc1_rot else 2
        row_stride_b = (
            Int64(fc1_projs * k_size)
            if cutlass.const_expr(is_fc1)
            else Int64((k_size + k_size // 16 + 15) & ~15)
        )
        proj_off = (
            Int64(proj) * Int64(k_size)
            if cutlass.const_expr(is_fc1 and not single_fc1_rot)
            else Int64(0)
        )
        kb_off = proj_off + Int64(kblock) * Int64(128) + Int64(c) * Int64(16)
        for i in cutlass.range_constexpr(self.ws_m // 16):
            if cutlass.const_expr(i == 0) or Int32(16 * i) < avalid:
                r = (ptid >> Int32(3)) + Int32(16 * i)
                row_id = rows[i]
                ok = (row_id >= Int32(0)).to(Int32)
                safe_r = cutlass.select_(ok != Int32(0), row_id, Int32(0))
                _cp_async16_zfill(
                    a_dst + r * Int32(128) + ((c ^ r) & Int32(7)) * Int32(16),
                    src_base + Int64(safe_r) * row_stride_b + kb_off,
                    ok * Int32(16),
                )
        if ptid < Int32(self.ws_m):
            row_id = rows[self.ws_m // 16]
            ok = (row_id >= Int32(0)).to(Int32)
            safe_r = cutlass.select_(ok != Int32(0), row_id, Int32(0))
            if cutlass.const_expr(is_fc1):
                meta_base = get_ptr_as_int64(a_meta_src, Int64(0))
                meta_row_b = Int64(fc1_projs * (k_size // 16))
                meta_proj_off = (
                    Int64(0)
                    if cutlass.const_expr(single_fc1_rot)
                    else Int64(proj) * Int64(k_size // 16)
                )
                meta_src_addr = (
                    meta_base + Int64(safe_r) * meta_row_b + meta_proj_off + Int64(kblock) * Int64(8)
                )
            else:
                meta_src_addr = (
                    src_base
                    + Int64(safe_r) * row_stride_b
                    + Int64(k_size)
                    + Int64(kblock) * Int64(8)
                )
            _cp_async8_zfill(
                a_dst + Int32(self.ws_a_payload_bytes) + ptid * Int32(8),
                meta_src_addr,
                ok * Int32(8),
            )
        _cp_async_mbar_arrive_noinc(bar)

    # ------------------------------------------------------------------
    # Producer: Mode B (SM121 coalesced 16-row L2::128B cp.async + _a8_rot16_h2)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_load_toks_slab16(
        self,
        toks: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb: Int32,
        r_loc: Int32,
        live: Int32,
    ):
        for s in cutlass.range_constexpr(self.ws_mb):
            row = Int32(16 * s) + r_loc
            tok = Int32(-1)
            if row < Int32(self.ws_m):
                idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(row)].to(Int32)
                if idx < live:
                    tok = idx // Int32(self.top_k)
            toks[s] = tok

    @cute.jit
    def _ws_cp_async_raw_slab16(
        self,
        raw_buf_addr: Int32,
        a_src_base: Int64,
        tok: Int32,
        kblock: Int32,
        r_loc: Int32,
        chunk: Int32,
    ):
        """100% coalesced 128B+128B L2::128B async copy of 16 rows x 128 BF16 (4096 B)."""
        ok = (tok >= Int32(0)).to(Int32)
        safe_tok = cutlass.select_(ok != Int32(0), tok, Int32(0))
        h_i64 = Int64(self.hidden_size)
        col0 = Int64(kblock) * Int64(128) + Int64(chunk * Int32(8))
        src0 = a_src_base + (Int64(safe_tok) * h_i64 + col0) * Int64(2)
        if cutlass.const_expr(self.row_addresses):
            src0 = _ld_global_s64(a_src_base + Int64(safe_tok) * Int64(8)) + col0 * Int64(2)
        row_b = raw_buf_addr + r_loc * Int32(256)
        nbytes = ok * Int32(16)
        _cp_async16_zfill(row_b + ((chunk ^ r_loc) & Int32(7)) * Int32(16), src0, nbytes)
        _cp_async16_zfill(
            row_b + Int32(128) + (((chunk ^ r_loc) ^ Int32(1)) & Int32(7)) * Int32(16),
            src0 + Int64(128),
            nbytes,
        )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _ws_rot_raw_slab16(
        self,
        raw_buf_addr: Int32,
        a_dst: Int32,
        row: Int32,
        r_loc: Int32,
        chunk: Int32,
        lane: Int32,
        sw_p,
        tier0_u: Int32,
    ):
        """Zero-bank-conflict read 16 BF16 elems -> _a8_rot16_h2 -> 16B SMEM store."""
        half = chunk >> Int32(2)
        c0 = (chunk & Int32(3)) << Int32(1)
        base_h = raw_buf_addr + r_loc * Int32(256) + half * Int32(128)
        swz_m = r_loc ^ half
        x0, x1, x2, x3 = ld_shared_v4_u32(base_h + ((c0 ^ swz_m) & Int32(7)) * Int32(16))
        x4, x5, x6, x7 = ld_shared_v4_u32(
            base_h + (((c0 + Int32(1)) ^ swz_m) & Int32(7)) * Int32(16)
        )
        xh = (
            cvt_bf16x2_to_f16x2(x0),
            cvt_bf16x2_to_f16x2(x1),
            cvt_bf16x2_to_f16x2(x2),
            cvt_bf16x2_to_f16x2(x3),
            cvt_bf16x2_to_f16x2(x4),
            cvt_bf16x2_to_f16x2(x5),
            cvt_bf16x2_to_f16x2(x6),
            cvt_bf16x2_to_f16x2(x7),
        )
        if tier0_u != Int32(0):
            q, a_sc, bias = _a8_rot16_h2(
                xh, sw_p, lane, bool(self.ws_codes[0] == FITQ_T6), self.ws_needs_row_sum
            )
            st_shared_v4_u32(
                a_dst + row * Int32(128) + ((chunk ^ row) & Int32(7)) * Int32(16),
                q[0], q[1], q[2], q[3],
            )
            if chunk == Int32(0):
                meta_addr = a_dst + Int32(self.ws_a_payload_bytes) + row * Int32(8)
                if cutlass.const_expr(self.ws_codes[0] == FITQ_T6 or self.ws_needs_row_sum):
                    st_shared_v2_u32_a8(meta_addr, _f32_as_u32(a_sc), _f32_as_u32(bias))
                else:
                    st_shared_f32(meta_addr, a_sc)
        else:
            q, a_sc, bias = _a8_rot16_h2(
                xh, sw_p, lane, bool(self.ws_codes[1] == FITQ_T6), self.ws_needs_row_sum
            )
            st_shared_v4_u32(
                a_dst + row * Int32(128) + ((chunk ^ row) & Int32(7)) * Int32(16),
                q[0], q[1], q[2], q[3],
            )
            if chunk == Int32(0):
                meta_addr = a_dst + Int32(self.ws_a_payload_bytes) + row * Int32(8)
                if cutlass.const_expr(self.ws_codes[1] == FITQ_T6 or self.ws_needs_row_sum):
                    st_shared_v2_u32_a8(meta_addr, _f32_as_u32(a_sc), _f32_as_u32(bias))
                else:
                    st_shared_f32(meta_addr, a_sc)

    @cute.jit
    def _ws_producer_a8(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        ptid: Int32,
        cta: Int32,
        grid: Int32,
        active_m: Int32,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
        workspace,
    ):
        lane = ptid & Int32(31)
        fc1_gated = is_fc1 and self.driver.activation_is_gated
        n_tiles = Int32((n_total // 2) // self.ws_n if fc1_gated else n_total // self.ws_n)
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        total_tiles = route_blocks * n_tiles
        live = active_m * Int32(self.top_k)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks_per_tile = Int32(k_size // 128)
        c_units = Int32(k_size // 64)
        n_projs = 2 if fc1_gated else 1
        meta = (
            block_expert_ids,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_lo_experts,
            tier1_lo_experts,
            tier0_hi_experts,
            tier1_hi_experts,
        )
        claim_base = base + Int32(self.ws_claim_off)
        counter_addr = self._ws_claim_addr(workspace)
        claim = (cta, grid, route_blocks, n_tiles, claim_base, counter_addr, ptid)
        nclaimed = Int32(0)

        # Weight cursor prologue (nc K64 units ahead across gate -> up -> next tile).
        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        cproj = Int32(0)
        cu = Int32(0)
        cwrow0 = Int64(0)
        cwstride = Int64(0)
        crow_bytes = Int32(0)
        clast = Int32(0)
        if ct < total_tiles and ptid == Int32(0):
            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                tier0_lo_experts, tier1_lo_experts,
            )
            clast = self._ws_last_block(block_expert_ids, crb, route_blocks)

        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < total_tiles:
                if ptid == Int32(0):
                    self._ws_issue_bc(base, Int32(i), cu, cwrow0, cwstride, crow_bytes, clast)
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == c_units:
                    cu = Int32(0)
                    if cutlass.const_expr(fc1_gated):
                        if cproj == Int32(0):
                            cproj = Int32(1)
                            if ptid == Int32(0):
                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut, t0_w, t1_w,
                                    tier0_lo_experts, tier1_lo_experts,
                                )
                        else:
                            cproj = Int32(0)
                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                            )
                            if ct < total_tiles and ptid == Int32(0):
                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                                    tier0_lo_experts, tier1_lo_experts,
                                )
                                clast = self._ws_last_block(block_expert_ids, crb, route_blocks)
                    else:
                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                        )
                        if ct < total_tiles and ptid == Int32(0):
                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt, t0_w, t1_w,
                                tier0_lo_experts, tier1_lo_experts,
                            )
                            clast = self._ws_last_block(block_expert_ids, crb, route_blocks)

        use_direct_int8 = (not is_fc1) or self.ws_prerotate_a8
        t0_unit = self.tier0.fc1.fitq_output_unit if is_fc1 else self.tier0.fc2.fitq_output_unit
        t1_unit = self.tier1.fc1.fitq_output_unit if is_fc1 else self.tier1.fc2.fitq_output_unit
        # Only Q tiers have a half-unit header. A paired T4 tier uses its static unit.
        if cutlass.const_expr(self.tier0.fc1.fitq_q):
            t0_unit = ld_global_nc_f32(get_ptr_as_int64(t0_global, Int64(0)) - Int64(4))
        if cutlass.const_expr(self.tier1.fc1.fitq_q):
            t1_unit = ld_global_nc_f32(get_ptr_as_int64(t1_global, Int64(0)) - Int64(4))

        if cutlass.const_expr(use_direct_int8):
            rows = cute.make_rmem_tensor((self.ws_m // 16 + 1,), Int32)
            ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            aproj = Int32(0)
            ab = Int32(0)
            prev_arb = Int32(-1)
            avalid = Int32(0)
            if at < total_tiles:
                self._ws_load_rows_int8(is_fc1, rows, packed_route_indices, arb, ptid, live)
                avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                prev_arb = arb
            a_issued = Int32(0)
            for i in cutlass.range_constexpr(na):
                if at < total_tiles:
                    self._ws_issue_a_int8(
                        is_fc1, k_size, a_src, a_meta_src, rows, avalid, base, Int32(i), ab, aproj, ptid,
                        base + Int32(self.ws_bar_a_full + i * _BARRIER_BYTES),
                    )
                    a_issued += Int32(1)
                    ab += Int32(1)
                    if ab == blocks_per_tile:
                        ab = Int32(0)
                        if cutlass.const_expr(fc1_gated):
                            if aproj == Int32(0):
                                aproj = Int32(1)
                            else:
                                aproj = Int32(0)
                                ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                    self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                                )
                                if at < total_tiles and arb != prev_arb:
                                    self._ws_load_rows_int8(
                                        is_fc1, rows, packed_route_indices, arb, ptid, live
                                    )
                                    avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                                    prev_arb = arb
                        else:
                            ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                            )
                            if at < total_tiles and arb != prev_arb:
                                self._ws_load_rows_int8(
                                    is_fc1, rows, packed_route_indices, arb, ptid, live
                                )
                                avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                                prev_arb = arb

            jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            blk = Int32(0)
            ti = Int32(0)
            while dt < total_tiles:
                dvalid = Int32(0)
                if ptid < Int32(32):
                    dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
                gscale = cutlass.select_(dgt == Int32(1), Float32(t1_unit), Float32(t0_unit))
                uscale = cutlass.select_(dut == Int32(1), Float32(t1_unit), Float32(t0_unit))
                grs = Int64(0)
                urs = Int64(0)
                if ptid == Int32(0):
                    grs = cutlass.select_(
                        dgt == Int32(1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dgl, dnt, 0),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dgl, dnt, 0),
                    )
                    if cutlass.const_expr(is_fc1):
                        urs = cutlass.select_(
                            dut == Int32(1),
                            self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dul, dnt, 1),
                            self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dul, dnt, 1),
                        )
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, dgt, dut, gscale, uscale, grs, urs,
                    packed_route_indices, live, ptid, dcomb, False,
                )
                ti += Int32(1)
                for _p in cutlass.range_constexpr(n_projs):
                    b = Int32(0)
                    while b < blocks_per_tile:
                        if blk >= Int32(1):
                            if ct < total_tiles:
                                fill = bc_issued % Int32(nc)
                                if ptid == Int32(0):
                                    _mbar_wait(
                                        base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                        ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                    )
                                    self._ws_issue_bc(
                                        base, fill, cu, cwrow0, cwstride, crow_bytes, clast
                                    )
                                bc_issued += Int32(1)
                                cu += Int32(1)
                                if cu == c_units:
                                    cu = Int32(0)
                                    if cutlass.const_expr(fc1_gated):
                                        if cproj == Int32(0):
                                            cproj = Int32(1)
                                            if ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                        else:
                                            cproj = Int32(0)
                                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                            )
                                            if ct < total_tiles and ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                                clast = self._ws_last_block(
                                                    block_expert_ids, crb, route_blocks
                                                )
                                    else:
                                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                        )
                                        if ct < total_tiles and ptid == Int32(0):
                                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            )
                                            clast = self._ws_last_block(
                                                block_expert_ids, crb, route_blocks
                                            )
                            if at < total_tiles:
                                fill = a_issued % Int32(na)
                                _mbar_wait(
                                    base + Int32(self.ws_bar_a_empty) + fill * Int32(_BARRIER_BYTES),
                                    ((a_issued // Int32(na)) & Int32(1)) ^ Int32(1),
                                )
                                self._ws_issue_a_int8(
                                    is_fc1, k_size, a_src, a_meta_src, rows, avalid, base, fill, ab, aproj,
                                    ptid, base + Int32(self.ws_bar_a_full) + fill * Int32(_BARRIER_BYTES),
                                )
                                a_issued += Int32(1)
                                ab += Int32(1)
                                if ab == blocks_per_tile:
                                    ab = Int32(0)
                                    if cutlass.const_expr(fc1_gated):
                                        if aproj == Int32(0):
                                            aproj = Int32(1)
                                        else:
                                            aproj = Int32(0)
                                            ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                                self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                                            )
                                            if at < total_tiles and arb != prev_arb:
                                                self._ws_load_rows_int8(
                                                    is_fc1, rows, packed_route_indices, arb, ptid, live
                                                )
                                                avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                                                prev_arb = arb
                                    else:
                                        ja, nclaimed, at, arb, _ant, _acomb, _agt, _agl, _aut, _aul = (
                                            self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                                        )
                                        if at < total_tiles and arb != prev_arb:
                                            self._ws_load_rows_int8(
                                                is_fc1, rows, packed_route_indices, arb, ptid, live
                                            )
                                            avalid = self._ws_valid_rows(packed_route_indices, arb, live, lane)
                                            prev_arb = arb
                            if ct < total_tiles:
                                fill = bc_issued % Int32(nc)
                                if ptid == Int32(0):
                                    _mbar_wait(
                                        base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                        ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                    )
                                    self._ws_issue_bc(
                                        base, fill, cu, cwrow0, cwstride, crow_bytes, clast
                                    )
                                bc_issued += Int32(1)
                                cu += Int32(1)
                                if cu == c_units:
                                    cu = Int32(0)
                                    if cutlass.const_expr(fc1_gated):
                                        if cproj == Int32(0):
                                            cproj = Int32(1)
                                            if ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(1), cul, cut,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                        else:
                                            cproj = Int32(0)
                                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                            )
                                            if ct < total_tiles and ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                                clast = self._ws_last_block(
                                                    block_expert_ids, crb, route_blocks
                                                )
                                    else:
                                        jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                            self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                        )
                                        if ct < total_tiles and ptid == Int32(0):
                                            cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            )
                                            clast = self._ws_last_block(
                                                block_expert_ids, crb, route_blocks
                                            )
                        blk += Int32(1)
                        b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )
        else:
            # Mode B (SM121): coalesced 128B+128B L2::128B double-buffered cp.async raw BF16
            # + _a8_rot16_h2 (prefetched prescaled suh, zero drain across gate->up)!
            a_src_base = get_ptr_as_int64(a_src, Int64(0))
            raw_base0 = base + Int32(self.ws_raw_off)
            raw_base1 = raw_base0 + Int32(_RAW_SLAB_BYTES)
            r_loc = ptid >> Int32(3)
            chunk = ptid & Int32(7)
            toks = cute.make_rmem_tensor((self.ws_mb,), Int32)
            jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                is_fc1, Int32(0), nclaimed, *claim, *meta
            )
            prev_drb = Int32(-1)
            prev_v = Int32(0)
            blk = Int32(0)
            ti = Int32(0)
            while _warp_all_i32((dt < total_tiles).to(Int32)) != Int32(0):
                if _warp_all_i32((drb != prev_drb).to(Int32)) != Int32(0):
                    prev_v = self._ws_valid_rows(packed_route_indices, drb, live, lane)
                    self._ws_load_toks_slab16(toks, packed_route_indices, drb, r_loc, live)
                    prev_drb = drb
                dvalid = prev_v
                gtier0_u = _warp_all_i32((dgt == Int32(0)).to(Int32))
                utier0_u = _warp_all_i32((dut == Int32(0)).to(Int32))
                gscale = cutlass.select_(dgt == Int32(1), Float32(t1_unit), Float32(t0_unit))
                uscale = cutlass.select_(dut == Int32(1), Float32(t1_unit), Float32(t0_unit))
                grs = Int64(0)
                urs = Int64(0)
                if ptid == Int32(0):
                    grs = cutlass.select_(
                        dgt == Int32(1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dgl, dnt, 0),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dgl, dnt, 0),
                    )
                    urs = cutlass.select_(
                        dut == Int32(1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t1_global, dul, dnt, 1),
                        self._ws_fitq_row_scales_proj(is_fc1, n_total, t0_global, dul, dnt, 1),
                    )
                self._ws_publish_tile(
                    base, ti, dvalid, drb, dnt, dgt, dut, gscale, uscale, grs, urs,
                    packed_route_indices, live, ptid, dcomb, False,
                )
                ti += Int32(1)
                suh_off = Int64(dcomb) * Int64(k_size) + Int64(chunk * Int32(16))
                gsuh_addr = get_ptr_as_int64(gate_suh, suh_off)
                usuh_addr = get_ptr_as_int64(up_suh, suh_off)
                # Prologue: prefetch slab 0 of kblock 0 AND first suh before K-loop!
                self._ws_cp_async_raw_slab16(
                    raw_base0, a_src_base, toks[0], Int32(0), r_loc, chunk
                )
                cur_buf = Int32(0)
                init_suh_addr = gsuh_addr if cutlass.const_expr(fc1_gated) else usuh_addr
                s0, s1, s2, s3 = ld_global_nc_v4_u32(init_suh_addr)
                s4, s5, s6, s7 = ld_global_nc_v4_u32(init_suh_addr + Int64(16))

                for p_idx in cutlass.range_constexpr(n_projs):
                    suh_base = gsuh_addr if cutlass.const_expr(fc1_gated and p_idx == 0) else usuh_addr
                    ptier0_u = gtier0_u if cutlass.const_expr(fc1_gated and p_idx == 0) else utier0_u
                    b = Int32(0)
                    while b < blocks_per_tile:
                        sw_p = (s0, s1, s2, s3, s4, s5, s6, s7)
                        # Prefetch next kblock's suh (hidden behind mbar_wait + 4 slab rotations!).
                        ns0, ns1, ns2, ns3 = s0, s1, s2, s3
                        ns4, ns5, ns6, ns7 = s4, s5, s6, s7
                        if b + Int32(1) < blocks_per_tile:
                            nxt_addr = suh_base + Int64(b + Int32(1)) * Int64(256)
                            ns0, ns1, ns2, ns3 = ld_global_nc_v4_u32(nxt_addr)
                            ns4, ns5, ns6, ns7 = ld_global_nc_v4_u32(nxt_addr + Int64(16))
                        elif cutlass.const_expr(fc1_gated and p_idx == 0):
                            ns0, ns1, ns2, ns3 = ld_global_nc_v4_u32(usuh_addr)
                            ns4, ns5, ns6, ns7 = ld_global_nc_v4_u32(usuh_addr + Int64(16))

                        a_slot = blk % Int32(na)
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES),
                            ((blk // Int32(na)) & Int32(1)) ^ Int32(1),
                        )
                        a_dst = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
                        for s in cutlass.range_constexpr(self.ws_mb):
                            if cutlass.const_expr(s == 0) or _warp_all_i32(
                                (Int32(16 * s) < dvalid).to(Int32)
                            ) != Int32(0):
                                next_buf_addr = cutlass.select_(
                                    cur_buf == Int32(0), raw_base1, raw_base0
                                )
                                cur_buf_addr = cutlass.select_(
                                    cur_buf == Int32(0), raw_base0, raw_base1
                                )
                                issued_next = Int32(0)
                                if cutlass.const_expr(s + 1 < self.ws_mb):
                                    if _warp_all_i32((Int32(16 * (s + 1)) < dvalid).to(Int32)) != Int32(0):
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[s + 1], b, r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                    elif b + Int32(1) < blocks_per_tile:
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], b + Int32(1), r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                    elif cutlass.const_expr(fc1_gated and p_idx == 0):
                                        # Seamless gate->up prefetch (zero drain!)
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], Int32(0), r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                else:
                                    if b + Int32(1) < blocks_per_tile:
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], b + Int32(1), r_loc, chunk
                                        )
                                        issued_next = Int32(1)
                                    elif cutlass.const_expr(fc1_gated and p_idx == 0):
                                        self._ws_cp_async_raw_slab16(
                                            next_buf_addr, a_src_base, toks[0], Int32(0), r_loc, chunk
                                        )
                                        issued_next = Int32(1)

                                if issued_next != Int32(0):
                                    cute.arch.cp_async_wait_group(1)
                                else:
                                    cute.arch.cp_async_wait_group(0)
                                # Ensure all 8 threads of each row finished cp.async before reading!
                                cute.arch.sync_warp()
                                self._ws_rot_raw_slab16(
                                    cur_buf_addr, a_dst, Int32(16 * s) + r_loc,
                                    r_loc, chunk, lane, sw_p, ptier0_u,
                                )
                                # Ensure all 8 threads of each row finished reading raw_buf before next cp.async!
                                cute.arch.sync_warp()
                                cur_buf = cur_buf ^ Int32(1)

                        s0, s1, s2, s3 = ns0, ns1, ns2, ns3
                        s4, s5, s6, s7 = ns4, ns5, ns6, ns7
                        # Publish A-slot FIRST so consumer NEVER stalls on ptid==0 bc waits!
                        _mbar_arrive(base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES))
                        if blk >= Int32(1):
                            for _u in cutlass.range_constexpr(2):
                                if ct < total_tiles:
                                    fill = bc_issued % Int32(nc)
                                    if ptid == Int32(0):
                                        _mbar_wait(
                                            base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                            ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                        )
                                        self._ws_issue_bc(
                                            base, fill, cu, cwrow0, cwstride, crow_bytes, clast
                                        )
                                    bc_issued += Int32(1)
                                    cu += Int32(1)
                                    if cu == c_units:
                                        cu = Int32(0)
                                        if cutlass.const_expr(fc1_gated):
                                            if cproj == Int32(0):
                                                cproj = Int32(1)
                                                if ptid == Int32(0):
                                                    cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                        is_fc1, n_total, k_size, cnt, Int32(1), cul, cut,
                                                        t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                    )
                                            else:
                                                cproj = Int32(0)
                                                jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                    self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                                )
                                                if ct < total_tiles and ptid == Int32(0):
                                                    cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                        is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                        t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                    )
                                                    clast = self._ws_last_block(
                                                        block_expert_ids, crb, route_blocks
                                                    )
                                        else:
                                            jc, nclaimed, ct, crb, cnt, _ccomb, cgt, cgl, cut, cul = (
                                                self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                            )
                                            if ct < total_tiles and ptid == Int32(0):
                                                cwrow0, cwstride, crow_bytes = self._ws_weight_row(
                                                    is_fc1, n_total, k_size, cnt, Int32(0), cgl, cgt,
                                                    t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                                )
                                                clast = self._ws_last_block(
                                                    block_expert_ids, crb, route_blocks
                                                )
                        blk += Int32(1)
                        b += Int32(1)
                jd, nclaimed, dt, drb, dnt, dcomb, dgt, dgl, dut, dul = self._ws_next_claim(
                    is_fc1, jd, nclaimed, *claim, *meta
                )

        # End sentinel
        self._ws_publish_tile(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), Int32(0), Float32(0.0), Float32(0.0),
            Int64(0), Int64(0), packed_route_indices, live, ptid, Int32(0), True,
        )
        if cutlass.const_expr(self.ws_dynamic):
            if ptid == Int32(0):
                done_addr = self._ws_claim_addr(workspace) + Int64(4)
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(counter_addr, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))

    # ------------------------------------------------------------------
    # Consumer: software-pipelined FITQ INT8 IMMA K-loop
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_load_fitq_pair(
        self,
        bits: cutlass.Constexpr,
        row_addr0: Int32,
        row_addr1: Int32,
        t_off: Int32,
        ci_b: Int32,
        pi_b: Int32,
        fi_b: Int32,
    ):
        t0 = row_addr0 + t_off
        p0 = ld_shared_u32(t0 + pi_b)
        if cutlass.const_expr(bits == 4):
            c0, f0 = ld_shared_v2_u32(t0 + ci_b)
        else:
            c0 = ld_shared_u32(t0 + ci_b)
            f0 = ld_shared_u32(t0 + fi_b)
        t1 = row_addr1 + t_off
        p1 = ld_shared_u32(t1 + pi_b)
        if cutlass.const_expr(bits == 4):
            c1, f1 = ld_shared_v2_u32(t1 + ci_b)
        else:
            c1 = ld_shared_u32(t1 + ci_b)
            f1 = ld_shared_u32(t1 + fi_b)
        return p0, c0, f0, p1, c1, f1

    @cute.jit
    def _ws_load_syav_pair(
        self,
        cross,
        row_addr0: Int32,
        row_addr1: Int32,
        t_off: Int32,
        w0_b: Int32,
        w1_b: Int32,
        w2_b: Int32,
    ):
        """The lane's SyAv stream words of the same N16 record in two K16 rows."""
        t0 = row_addr0 + t_off
        a0 = ld_shared_u32(t0 + w0_b)
        b0 = ld_shared_u32(t0 + w1_b)
        c0 = b0
        if cutlass.const_expr(cross is not None):
            c0 = ld_shared_u32(t0 + w2_b)
        t1 = row_addr1 + t_off
        a1 = ld_shared_u32(t1 + w0_b)
        b1 = ld_shared_u32(t1 + w1_b)
        c1 = b1
        if cutlass.const_expr(cross is not None):
            c1 = ld_shared_u32(t1 + w2_b)
        return a0, b0, c0, a1, b1, c1

    @cute.jit
    def _ws_kloop_syav_a8(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        facc,
        iacc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        """FITQ SyAv (t2/t3) A8 K loop: the split-trellis loop's schedule with
        SyAv window decode to exact INT8 ``q - 128``. Each row's zero point is
        ``421/256 * sum_b a_sc[b] * rowsum[b]`` over its K128 blocks, where
        ``rowsum[b]`` is the exact INT32 sum of the row's INT8 activations
        (metadata word 1), added after the K loop.

        Narrow native tiers use exact INT8 fragments ``2q - 2*centre`` without a row sum.
        Wide tiers such as fitq_q3k5 (1035) recover the odd centre per K128
        block via ``2 * dot - row_sum`` before applying the activation scale."""
        bits = self.ws_bits[tier_idx]
        kind = self.ws_codes[tier_idx]
        is_q = self.ws_q
        native = bits in FITQ_A16_LAYOUTS
        wide = native and FITQ_A16_LAYOUTS[bits].centre2 > 127
        tile_bytes = 4 * self.ws_tile_words[tier_idx]
        row_bytes = self.ws_n16 * tile_bytes
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)

        if cutlass.const_expr(not native):
            if cutlass.const_expr(is_q):
                # The lane's previous-coarse, coarse and (K = 3) fine words.
                w0, w1, cross = fitq_q_lane_words(lane, kind)
                w2 = w1 if cutlass.const_expr(cross is None) else cross
                mixed = self.ws_codes[0] != self.ws_codes[1]
                qc = fitq_q_lane_consts(lane, kind, lean=mixed and active >= 4)
            else:
                w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
            w0_b = w0 * Int32(4)
            w1_b = w1 * Int32(4)
            w2_b = w2 * Int32(4)
        if cutlass.const_expr(not is_q):
            k0, k1 = fitq_syav_lane_keys(lane)
        t_off0 = (cw * Int32(2)) * Int32(tile_bytes)
        t_off1 = (cw * Int32(2) + Int32(1)) * Int32(tile_bytes)

        if cutlass.const_expr(not is_q):
            zr = [cute.make_rmem_tensor((1,), Float32) for _ in range(2 * active)]
            for i in cutlass.range_constexpr(2 * active):
                zr[i][0] = Float32(0.0)
        s_rows = [cute.make_rmem_tensor((1,), Float32) for _ in range(2 * active)]
        for _b in cutlass.range(k_size // 128, unroll=1):
            a_slot = blk % Int32(na)
            unit0 = step >> Int32(2)
            slot0 = unit0 % Int32(nc)
            slot1 = (unit0 + Int32(1)) % Int32(nc)
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (unit0 // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)

            if cutlass.const_expr(not native):
                a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                    cross, bc0, bc0 + Int32(row_bytes), t_off0, w0_b, w1_b, w2_b
                )
            for ks in cutlass.range_constexpr(4):
                q0 = 2 * ks
                q1 = 2 * ks + 1
                ra0 = (bc0 if cutlass.const_expr(q0 < 4) else bc1) + Int32((q0 % 4) * row_bytes)
                ra1 = (bc0 if cutlass.const_expr(q1 < 4) else bc1) + Int32((q1 % 4) * row_bytes)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    row = Int32(16 * mb) + lrow
                    c = Int32(2 * ks) + lchunk
                    pos = (c ^ row) & Int32(7)
                    a_regs.append(
                        ldmatrix_m8n8x4_b16(a_base + row * Int32(128) + pos * Int32(16))
                    )
                if cutlass.const_expr(native):
                    b0_q0, b1_q0 = fitq_native_s8(ra0 + t_off0, lane, kind)
                    b0_q1, b1_q1 = fitq_native_s8(ra1 + t_off0, lane, kind)
                elif cutlass.const_expr(is_q):
                    b0_q0, b1_q0 = fitq_q_to_s8x4x2(a0, b0, c0, qc, kind)
                    b0_q1, b1_q1 = fitq_q_to_s8x4x2(a1, b1, c1, qc, kind)
                else:
                    x0, x1 = fitq_syav_windows(a0, b0, c0, o0, o1, cross, kind)
                    b0_q0, b1_q0 = fitq_syav_windows_to_s8x4x2(x0, x1, k0, k1)
                    x0, x1 = fitq_syav_windows(a1, b1, c1, o0, o1, cross, kind)
                    b0_q1, b1_q1 = fitq_syav_windows_to_s8x4x2(x0, x1, k0, k1)
                if cutlass.const_expr(not native):
                    na0, nb0, nc0, na1, nb1, nc1 = self._ws_load_syav_pair(
                        cross, ra0, ra1, t_off1, w0_b, w1_b, w2_b
                    )
                for mb in cutlass.range_constexpr(active):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + 0) * 2 + h) * 4
                        if cutlass.const_expr(ks == 0):
                            ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                        else:
                            ic0, ic1, ic2, ic3 = (
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                            )
                        bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                        bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            ic0, ic1, ic2, ic3,
                            a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                            bw0, bw1,
                        )
                        iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = d0, d1, d2, d3
                if cutlass.const_expr(native):
                    b0_q0, b1_q0 = fitq_native_s8(ra0 + t_off1, lane, kind)
                    b0_q1, b1_q1 = fitq_native_s8(ra1 + t_off1, lane, kind)
                elif cutlass.const_expr(is_q):
                    b0_q0, b1_q0 = fitq_q_to_s8x4x2(na0, nb0, nc0, qc, kind)
                    b0_q1, b1_q1 = fitq_q_to_s8x4x2(na1, nb1, nc1, qc, kind)
                else:
                    x0, x1 = fitq_syav_windows(na0, nb0, nc0, o0, o1, cross, kind)
                    b0_q0, b1_q0 = fitq_syav_windows_to_s8x4x2(x0, x1, k0, k1)
                    x0, x1 = fitq_syav_windows(na1, nb1, nc1, o0, o1, cross, kind)
                    b0_q1, b1_q1 = fitq_syav_windows_to_s8x4x2(x0, x1, k0, k1)
                # The second native fragment still reads slot 0 at ks=1.
                # Release only once both N16 records are in registers.
                if cutlass.const_expr(ks == 1):
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                    _mbar_wait(
                        base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                        ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                    )
                if cutlass.const_expr(ks < 3 and not native):
                    nq0 = 2 * (ks + 1)
                    nq1 = nq0 + 1
                    nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32((nq0 % 4) * row_bytes)
                    nra1 = (bc0 if cutlass.const_expr(nq1 < 4) else bc1) + Int32((nq1 % 4) * row_bytes)
                    a0, b0, c0, a1, b1, c1 = self._ws_load_syav_pair(
                        cross, nra0, nra1, t_off0, w0_b, w1_b, w2_b
                    )
                for mb in cutlass.range_constexpr(active):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + 1) * 2 + h) * 4
                        if cutlass.const_expr(ks == 0):
                            ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                        else:
                            ic0, ic1, ic2, ic3 = (
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                            )
                        bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                        bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            ic0, ic1, ic2, ic3,
                            a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                            bw0, bw1,
                        )
                        iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = d0, d1, d2, d3

            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            meta_base = a_base + Int32(self.ws_a_payload_bytes)
            for mb in cutlass.range_constexpr(active):
                r0 = Int32(16 * mb) + (lane >> Int32(2))
                r1 = r0 + Int32(8)
                if cutlass.const_expr(wide):
                    su0, ru0 = ld_shared_v2_u32(meta_base + r0 * Int32(8))
                    su1, ru1 = ld_shared_v2_u32(meta_base + r1 * Int32(8))
                    s_rows[2 * mb][0] = u32_as_f32(su0)
                    s_rows[2 * mb + 1][0] = u32_as_f32(su1)
                    # Recover 2q - 229 from K5's q - 114 before FP32 rescaling.
                    for c in cutlass.range_constexpr(16):
                        o = mb * 16 + c
                        row_sum = ru0 if cutlass.const_expr(c % 4 < 2) else ru1
                        val = iacc[o][0]
                        iacc[o][0] = val + val - magic - row_sum
                elif cutlass.const_expr(is_q):
                    s_rows[2 * mb][0] = ld_shared_f32(meta_base + r0 * Int32(8))
                    s_rows[2 * mb + 1][0] = ld_shared_f32(meta_base + r1 * Int32(8))
                else:
                    su0, ru0 = ld_shared_v2_u32(meta_base + r0 * Int32(8))
                    su1, ru1 = ld_shared_v2_u32(meta_base + r1 * Int32(8))
                    s_rows[2 * mb][0] = u32_as_f32(su0)
                    s_rows[2 * mb + 1][0] = u32_as_f32(su1)
                    zr[2 * mb][0] = zr[2 * mb][0] + _s32_bits_to_f32_rn(ru0) * u32_as_f32(su0)
                    zr[2 * mb + 1][0] = zr[2 * mb + 1][0] + _s32_bits_to_f32_rn(ru1) * u32_as_f32(su1)
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))

            for mb in cutlass.range_constexpr(active):
                s0 = s_rows[2 * mb][0]
                s1 = s_rows[2 * mb + 1][0]
                for jj in cutlass.range_constexpr(2):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + jj) * 2 + h) * 4
                        facc[o][0] = a8_rescale(facc[o][0], iacc[o][0], s0)
                        facc[o + 1][0] = a8_rescale(facc[o + 1][0], iacc[o + 1][0], s0)
                        facc[o + 2][0] = a8_rescale(facc[o + 2][0], iacc[o + 2][0], s1)
                        facc[o + 3][0] = a8_rescale(facc[o + 3][0], iacc[o + 3][0], s1)
            step += Int32(8)
            blk += Int32(1)

        if cutlass.const_expr(not is_q):
            zp = Float32(FITQ_WS_A8_SYAV_ZERO_POINT)
            for mb in cutlass.range_constexpr(active):
                z0 = zr[2 * mb][0] * zp
                z1 = zr[2 * mb + 1][0] * zp
                for jj in cutlass.range_constexpr(2):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + jj) * 2 + h) * 4
                        facc[o][0] = facc[o][0] + z0
                        facc[o + 1][0] = facc[o + 1][0] + z0
                        facc[o + 2][0] = facc[o + 2][0] + z1
                        facc[o + 3][0] = facc[o + 3][0] + z1
        return step, blk

    @cute.jit
    def _ws_kloop_fitq_a8(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        facc,
        iacc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        bits = self.ws_bits[tier_idx]
        if cutlass.const_expr(bits in FITQ_WS_A8_SYAV_BITS or bits in FITQ_A16_LAYOUTS):
            return self._ws_kloop_syav_a8(
                tier_idx, active, k_size, facc, iacc, base, tid, step, blk
            )
        kind = self.ws_codes[tier_idx]
        tile_bytes = 32 * bits
        row_bytes = self.ws_n16 * tile_bytes
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)

        ci, pi, fi = fitq_lane_words(lane, kind)
        ci_b = ci * Int32(4)
        pi_b = pi * Int32(4)
        fi_b = fi * Int32(4)
        _, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh = fitq_lane_decode_consts(lane)
        t_off0 = (cw * Int32(2)) * Int32(tile_bytes)
        t_off1 = (cw * Int32(2) + Int32(1)) * Int32(tile_bytes)

        if cutlass.const_expr(kind == FITQ_T6):
            rb = [cute.make_rmem_tensor((1,), Float32) for _ in range(2 * active)]
            for i in cutlass.range_constexpr(2 * active):
                rb[i][0] = Float32(0.0)

        s_rows = [cute.make_rmem_tensor((1,), Float32) for _ in range(2 * active)]
        for _b in cutlass.range(k_size // 128, unroll=1):
            a_slot = blk % Int32(na)
            unit0 = step >> Int32(2)
            slot0 = unit0 % Int32(nc)
            slot1 = (unit0 + Int32(1)) % Int32(nc)
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (unit0 // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)

            p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                bits, bc0, bc0 + Int32(row_bytes), t_off0, ci_b, pi_b, fi_b
            )
            for ks in cutlass.range_constexpr(4):
                q0 = 2 * ks
                q1 = 2 * ks + 1
                ra0 = (bc0 if cutlass.const_expr(q0 < 4) else bc1) + Int32((q0 % 4) * row_bytes)
                ra1 = (bc0 if cutlass.const_expr(q1 < 4) else bc1) + Int32((q1 % 4) * row_bytes)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    row = Int32(16 * mb) + lrow
                    c = Int32(2 * ks) + lchunk
                    pos = (c ^ row) & Int32(7)
                    a_regs.append(
                        ldmatrix_m8n8x4_b16(a_base + row * Int32(128) + pos * Int32(16))
                    )
                b0_q0, b1_q0 = fitq_split_to_s8x4x2_hoisted(
                    c0, p0, f0, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                b0_q1, b1_q1 = fitq_split_to_s8x4x2_hoisted(
                    c1, p1, f1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                np0, nc0, nf0, np1, nc1, nf1 = self._ws_load_fitq_pair(
                    bits, ra0, ra1, t_off1, ci_b, pi_b, fi_b
                )
                for mb in cutlass.range_constexpr(active):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + 0) * 2 + h) * 4
                        if cutlass.const_expr(ks == 0):
                            ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                        else:
                            ic0, ic1, ic2, ic3 = (
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                            )
                        bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                        bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            ic0, ic1, ic2, ic3,
                            a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                            bw0, bw1,
                        )
                        iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = d0, d1, d2, d3
                if cutlass.const_expr(ks == 1):
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                    _mbar_wait(
                        base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                        ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                    )
                b0_q0, b1_q0 = fitq_split_to_s8x4x2_hoisted(
                    nc0, np0, nf0, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                b0_q1, b1_q1 = fitq_split_to_s8x4x2_hoisted(
                    nc1, np1, nf1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                if cutlass.const_expr(ks < 3):
                    nq0 = 2 * (ks + 1)
                    nq1 = nq0 + 1
                    nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32((nq0 % 4) * row_bytes)
                    nra1 = (bc0 if cutlass.const_expr(nq1 < 4) else bc1) + Int32((nq1 % 4) * row_bytes)
                    p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                        bits, nra0, nra1, t_off0, ci_b, pi_b, fi_b
                    )
                for mb in cutlass.range_constexpr(active):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + 1) * 2 + h) * 4
                        if cutlass.const_expr(ks == 0):
                            ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                        else:
                            ic0, ic1, ic2, ic3 = (
                                iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0]
                            )
                        bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                        bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            ic0, ic1, ic2, ic3,
                            a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                            bw0, bw1,
                        )
                        iacc[o][0], iacc[o + 1][0], iacc[o + 2][0], iacc[o + 3][0] = d0, d1, d2, d3

            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            meta_base = a_base + Int32(self.ws_a_payload_bytes)
            for mb in cutlass.range_constexpr(active):
                r0 = Int32(16 * mb) + (lane >> Int32(2))
                r1 = r0 + Int32(8)
                if cutlass.const_expr(kind == FITQ_T6):
                    su0, bu0 = ld_shared_v2_u32(meta_base + r0 * Int32(8))
                    su1, bu1 = ld_shared_v2_u32(meta_base + r1 * Int32(8))
                    s_rows[2 * mb][0] = u32_as_f32(su0)
                    s_rows[2 * mb + 1][0] = u32_as_f32(su1)
                    rb[2 * mb][0] = rb[2 * mb][0] + u32_as_f32(bu0)
                    rb[2 * mb + 1][0] = rb[2 * mb + 1][0] + u32_as_f32(bu1)
                else:
                    s_rows[2 * mb][0] = ld_shared_f32(meta_base + r0 * Int32(8))
                    s_rows[2 * mb + 1][0] = ld_shared_f32(meta_base + r1 * Int32(8))
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))

            for mb in cutlass.range_constexpr(active):
                s0 = s_rows[2 * mb][0]
                s1 = s_rows[2 * mb + 1][0]
                for jj in cutlass.range_constexpr(2):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + jj) * 2 + h) * 4
                        facc[o][0] = a8_rescale(facc[o][0], iacc[o][0], s0)
                        facc[o + 1][0] = a8_rescale(facc[o + 1][0], iacc[o + 1][0], s0)
                        facc[o + 2][0] = a8_rescale(facc[o + 2][0], iacc[o + 2][0], s1)
                        facc[o + 3][0] = a8_rescale(facc[o + 3][0], iacc[o + 3][0], s1)
            step += Int32(8)
            blk += Int32(1)

        if cutlass.const_expr(kind == FITQ_T6):
            for mb in cutlass.range_constexpr(active):
                rb0 = rb[2 * mb][0]
                rb1 = rb[2 * mb + 1][0]
                for jj in cutlass.range_constexpr(2):
                    for h in cutlass.range_constexpr(2):
                        o = ((mb * 2 + jj) * 2 + h) * 4
                        facc[o][0] = facc[o][0] * Float32(2.0) + rb0
                        facc[o + 1][0] = facc[o + 1][0] * Float32(2.0) + rb0
                        facc[o + 2][0] = facc[o + 2][0] * Float32(2.0) + rb1
                        facc[o + 3][0] = facc[o + 3][0] * Float32(2.0) + rb1
        return step, blk

    # ------------------------------------------------------------------
    # Epilogues: (1) 10-bit Gate SMEM + Fused Act->INT8, (2) 9-bit+FP32 FC2
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_quad_pack_f16_a8(self, acc, fitq_sc, mb: cutlass.Constexpr, rh: cutlass.Constexpr, b0: Int32, b1: Int32):
        w = []
        for jj in cutlass.range_constexpr(2):
            for h in cutlass.range_constexpr(2):
                o = ((mb * 2 + jj) * 2 + h) * 4 + 2 * rh
                sc0, sc1 = fitq_sc[2 * jj + h]
                w.append(Int32(pack_f32x2_to_f16x2(acc[o][0] * sc0, acc[o + 1][0] * sc1)))
        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[0], w[2]), offset=2)
        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[1], w[3]), offset=2)
        w[2] = cutlass.select_(b1 != Int32(0), w[2], t0)
        w[3] = cutlass.select_(b1 != Int32(0), w[3], t1)
        w[0] = cutlass.select_(b1 != Int32(0), t0, w[0])
        w[1] = cutlass.select_(b1 != Int32(0), t1, w[1])
        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[0], w[1]), offset=1)
        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[2], w[3]), offset=1)
        w[1] = cutlass.select_(b0 != Int32(0), w[1], t0)
        w[3] = cutlass.select_(b0 != Int32(0), w[3], t1)
        w[0] = cutlass.select_(b0 != Int32(0), t0, w[0])
        w[2] = cutlass.select_(b0 != Int32(0), t1, w[2])
        return Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3])

    @cute.jit
    def _ws_store_gate_s10_a8(
        self, acc, tid: Int32, base: Int32, valid: Int32
    ):
        """Quantize pre-row-scale gate[0..valid, 0..ws_n] into compact per-32-col signed 10-bit SMEM."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        grps_per_row = self.ws_n // 32
        hi_base = base + Int32(self.ws_gate_hi_off) + cw * Int32(32) + Int32(8) * q
        lo_base = base + Int32(self.ws_gate_lo_off)
        sc_base_s = base + Int32(self.ws_gate_sc_off)

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    x = []
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o = ((mb * 2 + jj) * 2 + h) * 4 + 2 * rh
                            x.append(acc[o][0])
                            x.append(acc[o + 1][0])
                    amax = Float32(0.0)
                    for e in cutlass.range_constexpr(8):
                        amax = _fmax_abs_f32(amax, x[e])
                    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                    sc_u16, sc_f32 = _f32_to_bf16_ceil(amax * Float32(_INV_511))
                    inv = _rcp_approx_div_f32(Float32(0.999996), sc_f32)
                    p0, lo0 = _f32x4_to_s10x4(x[0], x[1], x[2], x[3], inv)
                    p1, lo1 = _f32x4_to_s10x4(x[4], x[5], x[6], x[7], inv)
                    # 2-stage byte-pair transpose for high int8 bytes
                    send1 = cutlass.select_(b1 != Int32(0), p0, p1)
                    recv1 = cute.arch.shuffle_sync_bfly(send1, offset=2)
                    u0 = cutlass.select_(b1 != Int32(0), recv1, p0)
                    u1 = cutlass.select_(b1 != Int32(0), p1, recv1)
                    even_half = prmt_b32(u0, u1, 0x5410)
                    odd_half = prmt_b32(u0, u1, 0x7632)
                    send2 = cutlass.select_(b0 != Int32(0), even_half, odd_half)
                    recv2 = cute.arch.shuffle_sync_bfly(send2, offset=1)
                    pa = cutlass.select_(b0 != Int32(0), recv2, even_half)
                    pb = cutlass.select_(b0 != Int32(0), odd_half, recv2)
                    hi0 = prmt_b32(pa, pb, 0x5410)
                    hi1 = prmt_b32(pa, pb, 0x7632)
                    # 2-shuffle quad OR-reduce for 2-bit LSBs of cols 0..15 (lo0_w) and 16..31 (lo1_w)
                    qsh = Uint32(q * Int32(4))
                    lo0_w = lo0 << qsh
                    lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=1)
                    lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=2)
                    lo1_w = lo1 << qsh
                    lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=1)
                    lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=2)
                    if row < valid:
                        st_shared_v2_u32_a8(hi_base + row * Int32(self.ws_n), hi0, hi1)
                        if q == Int32(0):
                            g_idx = row * Int32(grps_per_row) + cw
                            st_shared_v2_u32_a8(lo_base + g_idx * Int32(8), lo0_w, lo1_w)
                            _st_shared_u16(sc_base_s + g_idx * Int32(2), sc_u16)

    @cute.jit
    def _ws_act_store_s10_a8(
        self,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        gscale: Float32,
        gate_row_scales: Int64,
        scale: Float32,
        row_scales: Int64,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace,
    ):
        """Fuse pre-row-scale 10-bit gate SMEM + register up -> SwiGLU/SiTU -> H128 -> INT8 + tok_exp."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        row_in_8 = lane >> Int32(2)

        half_idx = cw >> Int32(2) if cutlass.const_expr(self.ws_n == 256) else Int32(0)
        w_in_half = cw & Int32(3)
        grps_per_row = self.ws_n // 32
        gate_grp = half_idx * Int32(4) + (lane >> Int32(3))
        gate_lo_sub = (lane >> Int32(2)) & Int32(1)
        gate_lo_sh = Uint32((lane & Int32(3)) * Int32(8))

        act_col0 = nt * Int32(self.ws_n) + half_idx * Int32(128) + lane * Int32(4)
        act_kb = nt * Int32(self.ws_n // 128) + half_idx
        isz_i64 = Int64(self.intermediate_size)
        rot_row = Int64(3 * self.intermediate_size)
        expert = ld_shared_i32_relaxed(hdr + Int32(28))

        s_base = Int64(expert) * rot_row + Int64(act_col0)
        svg_01, svg_23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_base))
        svu_01, svu_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64)
        )
        sd_01, sd_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64 + isz_i64)
        )
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        if cutlass.const_expr(self.driver.activation_is_situ):
            beta = Float32(SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
            inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)

        act_base_ptr = get_ptr_as_int64(c_out, Int64(0))
        act_col0_i64 = Int64(act_col0)
        act_meta_off = isz_i64 + Int64(act_kb) * Int64(8)
        topk_weights_base = get_ptr_as_int64(topk_weights, Int64(0))
        if cutlass.const_expr(self.ws_gather_routes):
            w_lanes, _ = self._ws_route_gather(hdr, tid, topk_weights_base)
        tok_exp_base = self._ws_base(workspace) + self._ws_token_offset(workspace)

        up_tmp = base + Int32(self.ws_fc2_meta_off)
        up_st_col = cw * Int32(32) + Int32(8) * q
        up_st_base = up_tmp + up_st_col * Int32(2)
        up_row_bytes = self.ws_n * 2
        up_ld_addr = up_tmp + w_in_half * Int32(up_row_bytes) + half_idx * Int32(256) + lane * Int32(8)

        gate_hi_col = half_idx * Int32(128) + lane * Int32(4)
        gate_hi_base = base + Int32(self.ws_gate_hi_off) + gate_hi_col
        gate_lo_base = base + Int32(self.ws_gate_lo_off)
        gate_sc_base = base + Int32(self.ws_gate_sc_off)

        gs0, gs1 = self._fitq_load_pair(gate_row_scales, Int64(gate_hi_col))
        gs2, gs3 = self._fitq_load_pair(gate_row_scales, Int64(gate_hi_col) + Int64(2))
        gs0 = gs0 * gscale
        gs1 = gs1 * gscale
        gs2 = gs2 * gscale
        gs3 = gs3 * gscale

        fitq_sc = []
        sc_col = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = self._fitq_load_pair(row_scales, (sc_col + Int32(8 * w_idx)).to(Int64))
            fitq_sc.append((rs0 * scale, rs1 * scale))

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    w0, w1, w2, w3 = self._ws_quad_pack_f16_a8(acc, fitq_sc, mb, rh, b0, b1)
                    sub = Int32(0)
                    while sub < Int32(2):
                        slab_base = Int32(16 * mb + 8 * rh) + sub * Int32(4)
                        if _warp_all_i32((slab_base < valid).to(Int32)) != Int32(0):
                            sub_lo = sub * Int32(4)
                            if row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(4):
                                st_shared_v4_u32(
                                    up_st_base + (row_in_8 - sub_lo) * Int32(up_row_bytes),
                                    w0, w1, w2, w3,
                                )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                            r_full = slab_base + w_in_half
                            if _warp_all_i32((r_full < valid).to(Int32)) != Int32(0):
                                route = ld_shared_i32_relaxed(
                                    hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_full * Int32(4)
                                )
                                if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                                    g_hi = ld_shared_u32(
                                        gate_hi_base + r_full * Int32(self.ws_n)
                                    )
                                    g_idx = r_full * Int32(grps_per_row) + gate_grp
                                    g_lo_w = ld_shared_u32(
                                        gate_lo_base + g_idx * Int32(8) + gate_lo_sub * Int32(4)
                                    )
                                    g_sc = _ld_shared_bf16_as_f32(gate_sc_base + g_idx * Int32(2))
                                    g_lo8 = (g_lo_w >> gate_lo_sh) & Uint32(0xFF)
                                    g0, g1, g2, g3 = _s10x4_scaled_to_f32x4(g_hi, g_lo8, g_sc)
                                    g0 = g0 * gs0
                                    g1 = g1 * gs1
                                    g2 = g2 * gs2
                                    g3 = g3 * gs3
                                    up01, up23 = ld_shared_v2_u32(up_ld_addr)
                                    u0, u1 = f16x2_to_f32x2(up01)
                                    u2, u3 = f16x2_to_f32x2(up23)
                                    gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                        self.driver._had128_quad_pair_branchless(
                                            g0, g1, g2, g3, u0, u1, u2, u3,
                                            sg0, sg1, sg2, sg3, sg4,
                                        )
                                    )
                                    svg0, svg1 = f16x2_to_f32x2(svg_01)
                                    svg2, svg3 = f16x2_to_f32x2(svg_23)
                                    svu0, svu1 = f16x2_to_f32x2(svu_01)
                                    svu2, svu3 = f16x2_to_f32x2(svu_23)
                                    sd0, sd1 = f16x2_to_f32x2(sd_01)
                                    sd2, sd3 = f16x2_to_f32x2(sd_23)
                                    ig0, ig1, ig2, ig3 = gh0 * svg0, gh1 * svg1, gh2 * svg2, gh3 * svg3
                                    iu0, iu1, iu2, iu3 = uh0 * svu0, uh1 * svu1, uh2 * svu2, uh3 * svu3
                                    if cutlass.const_expr(self.driver.activation_is_situ):
                                        a0 = (
                                            beta
                                            * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig0)
                                            * linear_beta
                                            * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd0
                                        )
                                        a1 = (
                                            beta
                                            * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig1)
                                            * linear_beta
                                            * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd1
                                        )
                                        a2 = (
                                            beta
                                            * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig2)
                                            * linear_beta
                                            * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd2
                                        )
                                        a3 = (
                                            beta
                                            * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math)
                                            * _fast_sigmoid_f32(ig3)
                                            * linear_beta
                                            * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd3
                                        )
                                    else:
                                        ig0, iu0 = self.driver._clamp_swiglu_inputs(ig0, iu0)
                                        ig1, iu1 = self.driver._clamp_swiglu_inputs(ig1, iu1)
                                        ig2, iu2 = self.driver._clamp_swiglu_inputs(ig2, iu2)
                                        ig3, iu3 = self.driver._clamp_swiglu_inputs(ig3, iu3)
                                        g0_act = ig0 * _fast_sigmoid_f32(ig0)
                                        g1_act = ig1 * _fast_sigmoid_f32(ig1)
                                        g2_act = ig2 * _fast_sigmoid_f32(ig2)
                                        g3_act = ig3 * _fast_sigmoid_f32(ig3)
                                        if cutlass.const_expr(self.driver.activation_is_post_clamp):
                                            lim = Float32(self.driver.swiglu_limit)
                                            g0_act = cutlass.select_(g0_act > lim, lim, g0_act)
                                            g1_act = cutlass.select_(g1_act > lim, lim, g1_act)
                                            g2_act = cutlass.select_(g2_act > lim, lim, g2_act)
                                            g3_act = cutlass.select_(g3_act > lim, lim, g3_act)
                                        a0 = g0_act * iu0 * sd0
                                        a1 = g1_act * iu1 * sd1
                                        a2 = g2_act * iu2 * sd2
                                        a3 = g3_act * iu3 * sd3
                                    ho0, ho1, ho2, ho3 = _had128_quad_unscaled_branchless(
                                        a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                                    )
                                    row_base = act_base_ptr + Int64(route) * Int64(
                                        (self.intermediate_size + self.intermediate_size // 16 + 15) & ~15
                                    )
                                    route_weight = None
                                    if cutlass.const_expr(self.ws_gather_routes):
                                        route_weight = cute.arch.shuffle_sync(w_lanes, r_full >> Int32(2))
                                    self._quantize_and_store_a8_warp(
                                        ho0, ho1, ho2, ho3, lane, odd, src_lane,
                                        row_base + act_col0_i64,
                                        row_base + act_meta_off,
                                        route,
                                        topk_weights_base,
                                        tok_exp_base,
                                        self.ws_stream_store,
                                        route_weight,
                                    )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                        sub += Int32(1)

    @cute.jit
    def _ws_act_store_ungated_a8(
        self,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        row_scales: Int64,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace,
    ):
        """Ungated FC1 epilogue: register up -> H128 -> relu2/clamped_relu2 -> H128 -> INT8 + tok_exp."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        row_in_8 = lane >> Int32(2)

        half_idx = cw >> Int32(2) if cutlass.const_expr(self.ws_n == 256) else Int32(0)
        w_in_half = cw & Int32(3)
        act_col0 = nt * Int32(self.ws_n) + half_idx * Int32(128) + lane * Int32(4)
        act_kb = nt * Int32(self.ws_n // 128) + half_idx
        isz_i64 = Int64(self.intermediate_size)
        rot_row = Int64(2 * self.intermediate_size)
        expert = ld_shared_i32_relaxed(hdr + Int32(28))

        s_base = Int64(expert) * rot_row + Int64(act_col0)
        svu_01, svu_23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_base))
        sd_01, sd_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64)
        )
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        act_base_ptr = get_ptr_as_int64(c_out, Int64(0))
        act_col0_i64 = Int64(act_col0)
        act_meta_off = isz_i64 + Int64(act_kb) * Int64(8)
        topk_weights_base = get_ptr_as_int64(topk_weights, Int64(0))
        if cutlass.const_expr(self.ws_gather_routes):
            w_lanes, _ = self._ws_route_gather(hdr, tid, topk_weights_base)
        tok_exp_base = self._ws_base(workspace) + self._ws_token_offset(workspace)

        up_tmp = base + Int32(self.ws_fc2_meta_off)
        up_st_col = cw * Int32(32) + Int32(8) * q
        up_st_base = up_tmp + up_st_col * Int32(2)
        up_row_bytes = self.ws_n * 2
        up_ld_addr = up_tmp + w_in_half * Int32(up_row_bytes) + half_idx * Int32(256) + lane * Int32(8)

        fitq_sc = []
        sc_col = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = self._fitq_load_pair(row_scales, (sc_col + Int32(8 * w_idx)).to(Int64))
            fitq_sc.append((rs0 * scale, rs1 * scale))

        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    w0, w1, w2, w3 = self._ws_quad_pack_f16_a8(acc, fitq_sc, mb, rh, b0, b1)
                    sub = Int32(0)
                    while sub < Int32(2):
                        slab_base = Int32(16 * mb + 8 * rh) + sub * Int32(4)
                        if _warp_all_i32((slab_base < valid).to(Int32)) != Int32(0):
                            sub_lo = sub * Int32(4)
                            if row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(4):
                                st_shared_v4_u32(
                                    up_st_base + (row_in_8 - sub_lo) * Int32(up_row_bytes),
                                    w0, w1, w2, w3,
                                )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                            r_full = slab_base + w_in_half
                            if _warp_all_i32((r_full < valid).to(Int32)) != Int32(0):
                                route = ld_shared_i32_relaxed(
                                    hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_full * Int32(4)
                                )
                                if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                                    up01, up23 = ld_shared_v2_u32(up_ld_addr)
                                    u0, u1 = f16x2_to_f32x2(up01)
                                    u2, u3 = f16x2_to_f32x2(up23)
                                    uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(
                                        u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4
                                    )
                                    svu0, svu1 = f16x2_to_f32x2(svu_01)
                                    svu2, svu3 = f16x2_to_f32x2(svu_23)
                                    sd0, sd1 = f16x2_to_f32x2(sd_01)
                                    sd2, sd3 = f16x2_to_f32x2(sd_23)
                                    if cutlass.const_expr(self.driver.activation_is_clamped_relu2):
                                        a0, a1, a2, a3 = self.driver._rotated_clamped_relu2_quad(
                                            uh0, uh1, uh2, uh3, svu0, svu1, svu2, svu3, sd0, sd1, sd2, sd3
                                        )
                                    else:
                                        a0, a1, a2, a3 = self.driver._rotated_relu2_quad(
                                            uh0, uh1, uh2, uh3, svu0, svu1, svu2, svu3, sd0, sd1, sd2, sd3
                                        )
                                    ho0, ho1, ho2, ho3 = _had128_quad_unscaled_branchless(
                                        a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                                    )
                                    row_base = act_base_ptr + Int64(route) * Int64(
                                        (self.intermediate_size + self.intermediate_size // 16 + 15) & ~15
                                    )
                                    route_weight = None
                                    if cutlass.const_expr(self.ws_gather_routes):
                                        route_weight = cute.arch.shuffle_sync(w_lanes, r_full >> Int32(2))
                                    self._quantize_and_store_a8_warp(
                                        ho0, ho1, ho2, ho3, lane, odd, src_lane,
                                        row_base + act_col0_i64,
                                        row_base + act_meta_off,
                                        route,
                                        topk_weights_base,
                                        tok_exp_base,
                                        self.ws_stream_store,
                                        route_weight,
                                    )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                        sub += Int32(1)

    @cute.jit
    def _ws_store_fc2_direct_a8(
        self,
        n_total: cutlass.Constexpr,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        row_scales: Int64,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace,
        accum_shift: Int32,
    ):
        """Zero-bank-conflict FP32 SMEM transpose -> exact H128*svh*wt -> associative fixed-point REDG."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        row_in_8 = lane >> Int32(2)
        half_idx = cw >> Int32(2) if cutlass.const_expr(self.ws_n == 256) else Int32(0)
        w_in_half = cw & Int32(3)
        ep_rows = self.ws_fc2_ep_rows
        ep_row_bytes = self.ws_fc2_ep_row_bytes
        ep_tmp = base + Int32(self.ws_fc2_meta_off)
        ep_st_base = ep_tmp + cw * Int32(128) + q * Int32(8)
        ep_ld_addr = (
            ep_tmp + w_in_half * Int32(ep_row_bytes) + half_idx * Int32(512) + lane * Int32(16)
        )

        # Load down_svh once per tile and fold 1/sqrt(128).
        expert = Int32(0) if cutlass.const_expr(self.broadcast_svh) else ld_shared_i32_relaxed(hdr + Int32(28))
        svh_col = nt * Int32(self.ws_n) + half_idx * Int32(128) + lane * Int32(4)
        svh_addr = get_ptr_as_int64(down_svh, Int64(expert) * Int64(n_total) + Int64(svh_col))
        sv01, sv23 = ld_global_nc_v2_u32(svh_addr)
        sv0, sv1 = f16x2_to_f32x2(sv01)
        sv2, sv3 = f16x2_to_f32x2(sv23)
        rs = Float32(_RS_H128)
        sv0 = sv0 * rs
        sv1 = sv1 * rs
        sv2 = sv2 * rs
        sv3 = sv3 * rs

        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        slice_id = nt // Int32(self.ws_fc2_slice_nt)
        nt_in = nt - slice_id * Int32(self.ws_fc2_slice_nt)
        slot = (
            slice_id % Int32(self.ws_fc2_ring_slots)
            if cutlass.const_expr(self.ws_fc2_in_kernel_finalize)
            else slice_id
        )
        half_in = nt_in * Int32(self.ws_n // 128) + half_idx
        elem_b = 8 if self.ws_accum_bits == 64 else 4
        half_stride_b = Int64(128 * elem_b)
        tok_stride_b = Int64(self.ws_fc2_slice_halves) * half_stride_b
        slot_stride_b = self._ws_capacity(workspace) * tok_stride_b
        ws_base = self._ws_base(workspace)
        accum_slot_base = (
            ws_base
            + Int64(self.WS_ACCUM_BASE_OFF)
            + Int64(slot) * slot_stride_b
            + Int64(half_in) * half_stride_b
            + Int64(lane) * Int64(elem_b)
        )
        sub_step = Int64(32 * elem_b)
        tok_exp_base = ws_base + self._ws_token_offset(workspace)
        if cutlass.const_expr(self._ws_fc2_tok_base is not None):
            tok_exp_base = tok_exp_base + Int64(self._ws_fc2_tok_base) * Int64(4)
        wt_base = get_ptr_as_int64(topk_weights, Int64(0))

        if cutlass.const_expr(self.ws_gather_routes):
            w_lanes, e_lanes = self._ws_route_gather(hdr, tid, wt_base, tok_exp_base)

        fitq_sc = []
        sc_col = cw * Int32(32) + Int32(2) * q
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = self._fitq_load_pair(row_scales, (sc_col + Int32(8 * w_idx)).to(Int64))
            fitq_sc.append((rs0 * scale, rs1 * scale))

        n_subs = 8 // ep_rows
        for mb in cutlass.range_constexpr(self.ws_mb):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(mb == 0 and rh == 0) or _warp_all_i32(
                    (Int32(16 * mb + 8 * rh) < valid).to(Int32)
                ) != Int32(0):
                    for sub in cutlass.range_constexpr(n_subs):
                        slab_base = Int32(16 * mb + 8 * rh + sub * ep_rows)
                        if _warp_all_i32((slab_base < valid).to(Int32)) != Int32(0):
                            sub_lo = Int32(sub * ep_rows)
                            if row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(ep_rows):
                                r_off = (row_in_8 - sub_lo) * Int32(ep_row_bytes)
                                for jj in cutlass.range_constexpr(2):
                                    for h in cutlass.range_constexpr(2):
                                        w_idx = 2 * jj + h
                                        o = ((mb * 2 + jj) * 2 + h) * 4 + 2 * rh
                                        sc0, sc1 = fitq_sc[w_idx]
                                        st_shared_v2_u32_a8(
                                            ep_st_base + r_off + Int32(32 * w_idx),
                                            _f32_as_u32(acc[o][0] * sc0),
                                            _f32_as_u32(acc[o + 1][0] * sc1),
                                        )
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                            do_row = Int32(0)
                            route = Int32(-1)
                            u0 = Uint32(0)
                            u1 = Uint32(0)
                            u2 = Uint32(0)
                            u3 = Uint32(0)
                            if cutlass.const_expr(ep_rows == 4) or w_in_half < Int32(ep_rows):
                                r_full = slab_base + w_in_half
                                if _warp_all_i32((r_full < valid).to(Int32)) != Int32(0):
                                    route = ld_shared_i32_relaxed(
                                        hdr + Int32(4 * _FITQ_TILE_HEADER_WORDS) + r_full * Int32(4)
                                    )
                                    if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                                        u0, u1, u2, u3 = ld_shared_v4_u32(ep_ld_addr)
                                        do_row = Int32(1)
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                            if do_row != Int32(0):
                                tok = (
                                    route >> Int32(int(math.log2(self.top_k)))
                                    if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                    else route // Int32(self.top_k)
                                )
                                if cutlass.const_expr(self.ws_gather_routes):
                                    src = slab_base >> Int32(2)
                                    wt = u32_as_f32(cute.arch.shuffle_sync(w_lanes, src))
                                    e_max = cute.arch.shuffle_sync(e_lanes, src)
                                else:
                                    wt = u32_as_f32(ld_global_nc_u32(wt_base + Int64(route) * Int64(4)))
                                    e_max = ld_global_nc_u32(tok_exp_base + Int64(tok) * Int64(4))
                                h0, h1, h2, h3 = _had128_quad_unscaled_branchless(
                                    u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3),
                                    sg0, sg1, sg2, sg3, sg4,
                                )
                                s0, s1, q0_s, q1_s = _tok_exp_to_int_scales(e_max, accum_shift)
                                if e_max != Uint32(0) and wt != Float32(0.0):
                                    y0 = Float32(0.0)
                                    y1 = Float32(0.0)
                                    y2 = Float32(0.0)
                                    y3 = Float32(0.0)
                                    if q1_s == Int32(0) and (
                                        q0_s <= Int32(0) or _fabs_f32(wt) <= Float32(1.0)
                                    ):
                                        eff_sc = wt * s0
                                        y0 = (h0 * eff_sc) * sv0
                                        y1 = (h1 * eff_sc) * sv1
                                        y2 = (h2 * eff_sc) * sv2
                                        y3 = (h3 * eff_sc) * sv3
                                    elif q1_s == Int32(0):
                                        y0 = ((h0 * s0) * sv0) * wt
                                        y1 = ((h1 * s0) * sv1) * wt
                                        y2 = ((h2 * s0) * sv2) * wt
                                        y3 = ((h3 * s0) * sv3) * wt
                                    else:
                                        eff_wt = wt * s1
                                        y0 = ((h0 * s0) * eff_wt) * sv0
                                        y1 = ((h1 * s0) * eff_wt) * sv1
                                        y2 = ((h2 * s0) * eff_wt) * sv2
                                        y3 = ((h3 * s0) * eff_wt) * sv3
                                    if cutlass.const_expr(self.ws_accum_bits == 64):
                                        y0 = cutlass.select_(sv0 != Float32(0.0), y0, Float32(0.0))
                                        y1 = cutlass.select_(sv1 != Float32(0.0), y1, Float32(0.0))
                                        y2 = cutlass.select_(sv2 != Float32(0.0), y2, Float32(0.0))
                                        y3 = cutlass.select_(sv3 != Float32(0.0), y3, Float32(0.0))
                                    a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                                    if cutlass.const_expr(self.ws_accum_bits == 64):
                                        _red_add_s64(a_ptr, _f32_to_s64_rni(y0))
                                        _red_add_s64(a_ptr + sub_step, _f32_to_s64_rni(y1))
                                        _red_add_s64(a_ptr + Int64(2) * sub_step, _f32_to_s64_rni(y2))
                                        _red_add_s64(a_ptr + Int64(3) * sub_step, _f32_to_s64_rni(y3))
                                    else:
                                        keep_ring = self.row_addresses and self.ws_fc2_in_kernel_finalize
                                        _red_add_s32(a_ptr, _f32_to_s32_rni(y0), retain=keep_ring)
                                        _red_add_s32(a_ptr + sub_step, _f32_to_s32_rni(y1), retain=keep_ring)
                                        _red_add_s32(a_ptr + Int64(2) * sub_step, _f32_to_s32_rni(y2), retain=keep_ring)
                                        _red_add_s32(a_ptr + Int64(3) * sub_step, _f32_to_s32_rni(y3), retain=keep_ring)

    @cute.jit
    def _ws_help_finalize_slice_a8(
        self,
        n_total: cutlass.Constexpr,
        slice_id: Int32,
        slot: Int32,
        target_ep: Int32,
        tid: Int32,
        base: Int32,
        active_m: Int32,
        c_out: cute.Tensor,
        workspace,
        accum_shift: Int32,
    ):
        """Multi-CTA cooperative finalize: claim 64-unit chunks, store output, zero accum, release slot."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        slice_halves = self.ws_fc2_slice_halves
        elem_b = 8 if self.ws_accum_bits == 64 else 4
        half_stride_b = Int64(128 * elem_b)
        tok_stride_b = Int64(slice_halves) * half_stride_b
        slot_stride_b = self._ws_capacity(workspace) * tok_stride_b
        ws_base = self._ws_base(workspace)
        accum_slot_base = (
            ws_base
            + Int64(self.WS_ACCUM_BASE_OFF)
            + Int64(slot) * slot_stride_b
            + Int64(lane) * Int64(elem_b)
        )
        sub_step = Int64(32 * elem_b)
        tok_exp_base = ws_base + self._ws_token_offset(workspace)
        if cutlass.const_expr(self._ws_fc2_tok_base is not None):
            tok_exp_base = tok_exp_base + Int64(self._ws_fc2_tok_base) * Int64(4)
        fin_cursor_addr = ws_base + Int64(self.WS_FIN_CURSOR_OFF) + Int64(slice_id) * Int64(4)
        fin_done_addr = ws_base + Int64(self.WS_FIN_DONE_OFF) + Int64(slice_id) * Int64(4)
        slot_epoch_addr = ws_base + Int64(self.WS_SLOT_EPOCH_OFF) + Int64(slot) * Int64(4)
        out_base = get_ptr_as_int64(c_out, Int64(0))
        h_i64 = Int64(n_total)
        policy = create_l2_evict_first_policy()

        total_units = active_m * Int32(slice_halves)
        num_chunks = (total_units + Int32(31)) >> Int32(5)
        if num_chunks < Int32(1):
            num_chunks = Int32(1)

        done_help = Int32(0)
        while done_help == Int32(0):
            if tid == Int32(0):
                cur = Int32(_ld_relaxed_gpu_u32(fin_cursor_addr))
                c = num_chunks
                if cur < num_chunks:
                    c = _atom_add_relaxed_gpu(fin_cursor_addr, Int32(1))
                st_shared_i32(base + Int32(self.ws_cons_flag_off), c)
            if cutlass.const_expr(self.ws_n == 256):
                _consumer_bar_sync()
            else:
                _consumer_bar_sync_128()
            c = ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off))
            if cutlass.const_expr(self.ws_n == 256):
                _consumer_bar_sync()
            else:
                _consumer_bar_sync_128()
            if c >= num_chunks:
                done_help = Int32(1)
            else:
                u_end = (c + Int32(1)) * Int32(32)
                if u_end > total_units:
                    u_end = total_units
                unit = c * Int32(32) + cw
                while unit < u_end:
                    tok = unit // Int32(slice_halves)
                    h_in = unit - tok * Int32(slice_halves)
                    blk = slice_id * Int32(slice_halves) + h_in
                    e_max = ld_global_nc_u32(tok_exp_base + Int64(tok) * Int64(4))
                    r0, r1, q1_s = _tok_exp_from_int_scales(e_max, accum_shift)
                    a_ptr = accum_slot_base + Int64(tok) * tok_stride_b + Int64(h_in) * half_stride_b
                    if cutlass.const_expr(self.ws_accum_bits == 64):
                        q0 = _ld_global_s64(a_ptr)
                        q1 = _ld_global_s64(a_ptr + sub_step)
                        q2 = _ld_global_s64(a_ptr + Int64(2) * sub_step)
                        q3 = _ld_global_s64(a_ptr + Int64(3) * sub_step)
                        _st_global_s64(a_ptr, Int64(0))
                        _st_global_s64(a_ptr + sub_step, Int64(0))
                        _st_global_s64(a_ptr + Int64(2) * sub_step, Int64(0))
                        _st_global_s64(a_ptr + Int64(3) * sub_step, Int64(0))
                        f0 = _s64_to_f32_rn(q0) * r0
                        f1 = _s64_to_f32_rn(q1) * r0
                        f2 = _s64_to_f32_rn(q2) * r0
                        f3 = _s64_to_f32_rn(q3) * r0
                    else:
                        q0 = _ld_global_s32(a_ptr)
                        q1 = _ld_global_s32(a_ptr + sub_step)
                        q2 = _ld_global_s32(a_ptr + Int64(2) * sub_step)
                        q3 = _ld_global_s32(a_ptr + Int64(3) * sub_step)
                        _st_global_s32(a_ptr, Int32(0))
                        _st_global_s32(a_ptr + sub_step, Int32(0))
                        _st_global_s32(a_ptr + Int64(2) * sub_step, Int32(0))
                        _st_global_s32(a_ptr + Int64(3) * sub_step, Int32(0))
                        f0 = _s32_to_f32_rn(q0) * r0
                        f1 = _s32_to_f32_rn(q1) * r0
                        f2 = _s32_to_f32_rn(q2) * r0
                        f3 = _s32_to_f32_rn(q3) * r0
                    if q1_s != Int32(0):
                        f0 = f0 * r1
                        f1 = f1 * r1
                        f2 = f2 * r1
                        f3 = f3 * r1
                    col0 = Int64(blk * Int32(128) + lane * Int32(4))
                    out_el = 2 if self.full_rotation_output_bf16 else 4
                    out_addr = out_base + (Int64(tok) * h_i64 + col0) * Int64(out_el)
                    if cutlass.const_expr(self.row_addresses):
                        out_addr = c_out[tok].to(Int64) + col0 * Int64(out_el)
                    if cutlass.const_expr(self.full_rotation_output_bf16):
                        st_global_v2_u32_l2hint(
                            out_addr,
                            _pack_f32x2_to_bf16x2_exact(f0, f1),
                            _pack_f32x2_to_bf16x2_exact(f2, f3),
                            policy,
                        )
                    else:
                        _st_global_v4_f32_l2hint(out_addr, f0, f1, f2, f3, policy)
                    unit += Int32(self.ws_consumer_warps)
                if cutlass.const_expr(self.ws_n == 256):
                    _consumer_bar_sync()
                else:
                    _consumer_bar_sync_128()
                if tid == Int32(0):
                    prev_d = _atom_add_acq_rel_gpu(fin_done_addr, Int32(1))
                    if prev_d == num_chunks - Int32(1):
                        _st_release_gpu_u32(slot_epoch_addr, Uint32(target_ep + Int32(1)))

    @cute.jit
    def _ws_wait_and_help_slot_a8(
        self,
        n_total: cutlass.Constexpr,
        ring_slot: Int32,
        target_ep: Int32,
        tid: Int32,
        base: Int32,
        active_m: Int32,
        c_out: cute.Tensor,
        workspace,
        accum_shift: Int32,
    ):
        """Wait until slot_epoch[ring_slot] >= target_ep, helping finalize whenever ready."""
        ws_base = self._ws_base(workspace)
        slot_epoch_addr = ws_base + Int64(self.WS_SLOT_EPOCH_OFF) + Int64(ring_slot) * Int64(4)
        slot_ready_addr = ws_base + Int64(self.WS_SLOT_READY_OFF) + Int64(ring_slot) * Int64(4)
        waiting = Int32(1)
        while waiting != Int32(0):
            if tid == Int32(0):
                ep_now = _ld_acquire_gpu_u32(slot_epoch_addr)
                act = Int32(0)
                if ep_now < Uint32(target_ep):
                    ready_now = _ld_acquire_gpu_u32(slot_ready_addr)
                    act = Int32(1) if ready_now > ep_now else Int32(2)
                st_shared_i32(base + Int32(self.ws_cons_flag_off), act)
                st_shared_i32(base + Int32(self.ws_cons_flag_off + 4), Int32(ep_now))
            if cutlass.const_expr(self.ws_n == 256):
                _consumer_bar_sync()
            else:
                _consumer_bar_sync_128()
            act = ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off))
            ep_help = ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off + 4))
            if cutlass.const_expr(self.ws_n == 256):
                _consumer_bar_sync()
            else:
                _consumer_bar_sync_128()
            if act == Int32(0):
                waiting = Int32(0)
            elif act == Int32(1):
                s_help = ep_help * Int32(self.ws_fc2_ring_slots) + ring_slot
                self._ws_help_finalize_slice_a8(
                    n_total, s_help, ring_slot, ep_help, tid, base, active_m, c_out, workspace,
                    accum_shift,
                )

    @cute.jit
    def _ws_zero_output_a8(
        self,
        n_total: cutlass.Constexpr,
        tid: Int32,
        cta: Int32,
        grid: Int32,
        active_m: Int32,
        c_out: cute.Tensor,
    ):
        """Zero output[0..active_m, :] in parallel across grid when valid_rbs == 0."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        nblk = Int32(n_total // 128)
        total = active_m * nblk
        unit = cta * Int32(self.ws_consumer_warps) + cw
        stride = grid * Int32(self.ws_consumer_warps)
        out_base = get_ptr_as_int64(c_out, Int64(0))
        h_i64 = Int64(n_total)
        z = Float32(0.0)
        while unit < total:
            tok = unit // nblk
            blk = unit - tok * nblk
            col0 = Int64(blk * Int32(128) + lane * Int32(4))
            out_el = 2 if self.full_rotation_output_bf16 else 4
            out_addr = out_base + (Int64(tok) * h_i64 + col0) * Int64(out_el)
            if cutlass.const_expr(self.row_addresses):
                out_addr = c_out[tok].to(Int64) + col0 * Int64(out_el)
            if cutlass.const_expr(self.full_rotation_output_bf16):
                st_global_v2_u32(out_addr, Uint32(0), Uint32(0))
            else:
                st_global_v4_f32(out_addr, z, z, z, z)
            unit += stride

    @cute.jit
    def _ws_consumer_a8(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        tid: Int32,
        cta: Int32,
        grid: Int32,
        active_m: Int32,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace,
        accum_shift: Int32,
    ):
        n_acc = self.ws_mb * 2 * 2 * 4
        iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(n_acc)]
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
        valid_rbs = Int32(0)
        if cutlass.const_expr((not is_fc1) and self.ws_fc2_in_kernel_finalize):
            valid_rbs = ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off + 8))
        ws_base = self._ws_base(workspace)
        slice_done_base = ws_base + Int64(self.WS_SLICE_DONE_OFF)
        fin_cursor_base = ws_base + Int64(self.WS_FIN_CURSOR_OFF)
        fin_done_base = ws_base + Int64(self.WS_FIN_DONE_OFF)
        slot_epoch_base = ws_base + Int64(self.WS_SLOT_EPOCH_OFF)
        slot_ready_base = ws_base + Int64(self.WS_SLOT_READY_OFF)
        tok_exp_base = ws_base + self._ws_token_offset(workspace)
        if cutlass.const_expr(self._ws_fc2_tok_base is not None):
            tok_exp_base = tok_exp_base + Int64(self._ws_fc2_tok_base) * Int64(4)
        cons_done_addr = ws_base + Int64(8)
        expected_slice_tiles = valid_rbs * Int32(self.ws_fc2_slice_nt)
        step = Int32(0)
        blk = Int32(0)
        ti = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            slot = ti % Int32(_TILE_STAGES)
            _mbar_wait(
                base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES),
                (ti // Int32(_TILE_STAGES)) & Int32(1),
            )
            hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_tile_slot)
            valid = ld_shared_i32_relaxed(hdr)
            if valid < Int32(0):
                done = Int32(1)
            else:
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)

                if cutlass.const_expr(is_fc1):
                    if cutlass.const_expr(self.driver.activation_is_gated):
                        # Pass 0: Gate -> pre-row-scale compact 10-bit SMEM
                        gtier = ld_shared_i32_relaxed(hdr + Int32(12))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                            if occupied == Int32(active):
                                if gtier == Int32(0):
                                    step, blk = self._ws_kloop_fitq_a8(
                                        0, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                                else:
                                    step, blk = self._ws_kloop_fitq_a8(
                                        1, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                        valid = ld_shared_i32_relaxed(hdr)
                        self._ws_store_gate_s10_a8(acc, tid, base, valid)
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()

                        # Pass 1: Up -> fuse with 10-bit gate SMEM -> SwiGLU/SiTU -> H128 -> INT8 + tok_exp
                        utier = ld_shared_i32_relaxed(hdr + Int32(32))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                            if occupied == Int32(active):
                                if utier == Int32(0):
                                    step, blk = self._ws_kloop_fitq_a8(
                                        0, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                                else:
                                    step, blk = self._ws_kloop_fitq_a8(
                                        1, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                        valid = ld_shared_i32_relaxed(hdr)
                        nt = ld_shared_i32_relaxed(hdr + Int32(8))
                        gscale = ld_shared_f32(hdr + Int32(16))
                        lo_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                        hi_grs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                        grs = lo_grs | (hi_grs << Int64(32))
                        uscale = ld_shared_f32(hdr + Int32(36))
                        lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                        hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                        urs = lo_urs | (hi_urs << Int64(32))
                        self._ws_act_store_s10_a8(
                            acc, tid, base, hdr, nt, valid, gscale, grs, uscale, urs,
                            c_out, intermediate_rotations, topk_weights, workspace,
                        )
                    else:
                        utier = ld_shared_i32_relaxed(hdr + Int32(32))
                        for i in cutlass.range_constexpr(n_acc):
                            acc[i][0] = Float32(0.0)
                        for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                            if occupied == Int32(active):
                                if utier == Int32(0):
                                    step, blk = self._ws_kloop_fitq_a8(
                                        0, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                                else:
                                    step, blk = self._ws_kloop_fitq_a8(
                                        1, active, k_size, acc, iacc, base, tid, step, blk
                                    )
                        valid = ld_shared_i32_relaxed(hdr)
                        nt = ld_shared_i32_relaxed(hdr + Int32(8))
                        uscale = ld_shared_f32(hdr + Int32(36))
                        lo_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(40))) & Int64(0xFFFFFFFF)
                        hi_urs = Int64(ld_shared_i32_relaxed(hdr + Int32(44)))
                        urs = lo_urs | (hi_urs << Int64(32))
                        self._ws_act_store_ungated_a8(
                            acc, tid, base, hdr, nt, valid, uscale, urs,
                            c_out, intermediate_rotations, topk_weights, workspace,
                        )
                else:
                    dtier = ld_shared_i32_relaxed(hdr + Int32(12))
                    for i in cutlass.range_constexpr(n_acc):
                        acc[i][0] = Float32(0.0)
                    for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                        if occupied == Int32(active):
                            if dtier == Int32(0):
                                step, blk = self._ws_kloop_fitq_a8(
                                    0, active, k_size, acc, iacc, base, tid, step, blk
                                )
                            else:
                                step, blk = self._ws_kloop_fitq_a8(
                                    1, active, k_size, acc, iacc, base, tid, step, blk
                                )
                    valid = ld_shared_i32_relaxed(hdr)
                    nt = ld_shared_i32_relaxed(hdr + Int32(8))
                    dscale = ld_shared_f32(hdr + Int32(16))
                    lo_drs = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
                    hi_drs = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
                    drs = lo_drs | (hi_drs << Int64(32))
                    if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
                        slice_id = nt // Int32(self.ws_fc2_slice_nt)
                        ring_slot = slice_id % Int32(self.ws_fc2_ring_slots)
                        need_epoch = slice_id // Int32(self.ws_fc2_ring_slots)
                        if need_epoch > Int32(0):
                            self._ws_wait_and_help_slot_a8(
                                n_total, ring_slot, need_epoch, tid, base, active_m, c_out, workspace,
                                accum_shift,
                            )
                    self._ws_store_fc2_direct_a8(
                        n_total, acc, tid, base, hdr, nt, valid, dscale, drs,
                        down_svh, topk_weights, workspace, accum_shift,
                    )
                    if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()
                        if tid == Int32(0):
                            prev = _atom_add_acq_rel_gpu(
                                slice_done_base + Int64(slice_id) * Int64(4), Int32(1)
                            )
                            is_last = (prev == expected_slice_tiles - Int32(1)).to(Int32)
                            if is_last != Int32(0):
                                _st_release_gpu_u32(
                                    slot_ready_base + Int64(ring_slot) * Int64(4),
                                    Uint32(need_epoch + Int32(1)),
                                )
                            st_shared_i32(base + Int32(self.ws_cons_flag_off), is_last)
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()
                        is_last_r = ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off))
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()
                        if is_last_r != Int32(0):
                            self._ws_help_finalize_slice_a8(
                                n_total, slice_id, ring_slot, need_epoch, tid, base, active_m,
                                c_out, workspace, accum_shift,
                            )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)

        if cutlass.const_expr((not is_fc1) and self.ws_fc2_in_kernel_finalize):
            if valid_rbs == Int32(0):
                self._ws_zero_output_a8(n_total, tid, cta, grid, active_m, c_out)
            else:
                for rs_idx in cutlass.range_constexpr(self.ws_fc2_ring_slots):
                    n_for_slot = (
                        self.ws_fc2_n_slices - rs_idx + self.ws_fc2_ring_slots - 1
                    ) // self.ws_fc2_ring_slots
                    self._ws_wait_and_help_slot_a8(
                        n_total, Int32(rs_idx), Int32(n_for_slot), tid, base, active_m, c_out,
                        workspace, accum_shift,
                    )
            if cutlass.const_expr(self.ws_n == 256):
                _consumer_bar_sync()
            else:
                _consumer_bar_sync_128()
            if tid == Int32(0):
                cd = _atom_add_acq_rel_gpu(cons_done_addr, Int32(1))
                st_shared_i32(
                    base + Int32(self.ws_cons_flag_off),
                    (cd == grid - Int32(1)).to(Int32),
                )
            if cutlass.const_expr(self.ws_n == 256):
                _consumer_bar_sync()
            else:
                _consumer_bar_sync_128()
            if ld_shared_i32_relaxed(base + Int32(self.ws_cons_flag_off)) != Int32(0):
                i_tok = tid
                while i_tok < active_m:
                    _st_global_s32(tok_exp_base + Int64(i_tok) * Int64(4), Int32(0))
                    i_tok += Int32(self.ws_consumer_threads)
                if tid < Int32(self.ws_fc2_n_slices):
                    _st_global_s32(slice_done_base + Int64(tid) * Int64(4), Int32(0))
                    _st_global_s32(fin_cursor_base + Int64(tid) * Int64(4), Int32(0))
                    _st_global_s32(fin_done_base + Int64(tid) * Int64(4), Int32(0))
                if tid < Int32(self.ws_fc2_ring_slots):
                    _st_global_s32(slot_epoch_base + Int64(tid) * Int64(4), Int32(0))
                    _st_global_s32(slot_ready_base + Int64(tid) * Int64(4), Int32(0))
                if tid == Int32(0):
                    _st_global_s32(cons_done_addr, Int32(0))


class FitqMixedTrellisWSA8SegmentsKernel(FitqMixedTrellisWSA8Kernel):
    """The row-address (merged-wave) program entry (#623, #659): the base host ABI plus
    the FC2 route tables and rows, then the optional second FC2 token range. Its own
    entry keeps every contiguous FITQ WS A8 program (and the SyAv subclasses, which
    override or inherit the base entry) on the unchanged base host ABI."""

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
        down_svh_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        accum_shift: cutlass.Int32,
        fc2_routes_ptr: cute.Pointer,
        fc2_blocks_ptr: cute.Pointer,
        fc2_count_ptr: cute.Pointer,
        fc2_rows: cutlass.Int32,
        tail_routes_ptr: cute.Pointer,
        tail_blocks_ptr: cute.Pointer,
        tail_count_ptr: cute.Pointer,
        tail_activated_ptr: cute.Pointer,
        tail_topk_weights_ptr: cute.Pointer,
        tail_output_ptr: cute.Pointer,
    ):
        self._launch(
            rotation_input_ptr,
            rotation_gate,
            rotation_up,
            t0_w13_ptr,
            t0_w2_ptr,
            t0_w13_scales_ptr,
            t0_w2_scales_ptr,
            t0_w13_global_ptr,
            t0_w2_global_ptr,
            t1_w13_ptr,
            t1_w2_ptr,
            t1_w13_scales_ptr,
            t1_w2_scales_ptr,
            t1_w13_global_ptr,
            t1_w2_global_ptr,
            fc1,
            activated,
            fc2,
            packed_route_indices,
            raw_topk_ids,
            block_expert_ids,
            packed_route_count,
            descriptor_map_ptr,
            global_to_combined_ptr,
            topk_weights_ptr,
            fc1_scratch,
            fc2_scratch,
            workspace,
            intermediate_rotations_ptr,
            gate_suh_ptr,
            up_suh_ptr,
            trellis_lut_ptr,
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            grid_x,
            stream,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            route_num_experts,
            down_svh_ptr,
            output_ptr,
            accum_shift,
            fc2_routes_ptr,
            fc2_blocks_ptr,
            fc2_count_ptr,
            fc2_rows,
            tail_routes_ptr,
            tail_blocks_ptr,
            tail_count_ptr,
            tail_activated_ptr,
            tail_topk_weights_ptr,
            tail_output_ptr,
        )
