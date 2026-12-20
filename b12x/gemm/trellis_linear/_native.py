"""Native trellis linear on pre-rotated inputs; fixed-order FP32 partials.

Both native output-unit and input-unit storage are consumed without repacking.
Rotations and channel scales belong to the caller, allowing several operands to
share one input rotation. A block scale multiplies each K128 accumulator, never
the E4M3/F16 decoded fragments. Live rows never select a different arithmetic.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.live_rows import exit_thread, load_live_rows
from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32, _f16x2_to_bf16x2,
    f16_mma_m16n8k16_f32, ld_global_nc_u32, ld_global_nc_u32_l2hint, ld_global_nc_v4_u32,
    weight_stream_policy, ldmatrix_m8n8x2_b16,
    ld_shared_u32, ld_shared_f32, st_shared_f32, packed_dequant_trellis_to_half2x4,
    packed_dequant_trellis_stream_to_half2x4,
    packed_dequant_trellis_highrate_to_half2x4,
    packed_dequant_trellis_mul1_to_half2x4,
    shared_ptr_to_u32, st_global_v2_f32, st_global_v4_f32, st_shared_v4_u32,
    trellis_align_stream_u32x2, u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.moe._shared.kernels.trellis_ring import trellis256_lane_geom_bits
from ._fitq import (
    FITQ_CODEBOOKS, FITQ_PLAIN8, FITQ_PLANAR,
    fitq_q_codes_to_half2x4, fitq_tile_bytes,
    fitq_plain8_to_bf16x2x4, fitq_plain8_to_half2x4, is_fitq,
)
from ._fitq2 import fitq2_a16_codes, fitq2_lane_consts, fitq2_lane_word_offsets, fitq2_split_decode
from b12x.moe._shared.kernels.w4a16.exlr8 import _e4m3_round_half2, _side_value
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import (
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait,
)


# Gemini's consumer; E4M3 weights are exact in both F16 and BF16.
_WS_CONSUMER_THREADS = 256
_WS_PRODUCER_THREADS = 128
_WS_CONSUMER_REGS = 192
_WS_PRODUCER_REGS = 120
_WS_STAGES = 4
_WS_A_STAGE_BYTES = 8192
_WS_MIN_ROWS = 130
_PREFILL_MIN_ROWS = 130
_E4M3_DECODE_ROWS = 64
_FOLDED_DECODE_ROWS = 16
_GEMINI_NARROW_ROWS = 8
_K6_NARROW_ROWS = 8
_K6_DECODE_ROWS = 16
_K6_WIDE2_ROWS = 32
_K6_WIDE3_ROWS = 48
_GROUPED_DECODE_ROWS = 16
_GROUPED_WIDE2_ROWS = 32


# FITQ can keep decoding a second 64-row tile with live masks. The other
# codebooks enter an unmasked wide-prefill planner above 64 rows.
LIVE_DECODE_MAX_ROWS = 64
FITQ_LIVE_DECODE_MAX_ROWS = 128


def live_rows_unsupported(g):
    """Why a geometry has no ``*_live`` decode program, or ``None`` when it has one."""
    from ._glmf_k8 import is_glmf_k8_mcg
    if g.get("groups", 1) != 1 and g.get("sharded_side", 1) != 1:
        return "grouped live trellis decode requires sharded_side == 1"
    if g["codebook"] not in ("mcg", "mul1", *FITQ_CODEBOOKS):
        return "live trellis decode requires the mcg, mul1 or a fitq codebook"
    limit = FITQ_LIVE_DECODE_MAX_ROWS if is_fitq(g["codebook"]) else LIVE_DECODE_MAX_ROWS
    if g["max_rows"] > limit:
        return f"live trellis decode supports max_rows <= {limit}"
    if g.get("compact_head_shard") or (
            (g["input_features"], g["output_features"], g["sharded_side"]) == (4608, 201088, 1)
            and g["bits"] in (6, 8) and g.get("input_dtype") == "bf16" and g["codebook"] == "mcg"):
        return "compact vocabulary heads have no live-rows route"
    if is_glmf_k8_mcg(g):
        return "GLM Flash K8 shapes use the fused K8 live program"
    return None


def _kernel_rows(rows, live_rows_ptr):
    """Row bound inside a decode kernel.

    Exact-row programs (``live_rows_ptr`` None) keep ``rows`` unchanged at
    compile time. Live programs bound every loop trip count, row clamp and
    masked store by ``*live_rows_ptr`` (clamped to the bucket ``rows``) and
    exit an empty step before touching memory. The host route, grid, split-K
    and K fold stay those of the bucket ``rows``: rows are independent MMA
    rows, so live rows get the bucket route's bits and padded rows are never
    stored. The leading 16-row blocks that the 2/3-block wide kernels store
    unconditionally in exact programs are bounded by the live rows as well.
    """
    if live_rows_ptr is None:
        return rows
    return _live_rows_or_exit(rows, live_rows_ptr)


@cute.jit
def _live_rows_or_exit(rows: Int32, live_rows_ptr: cute.Pointer) -> Int32:
    live = load_live_rows(rows, live_rows_ptr)
    if live <= Int32(0):
        exit_thread()
    return live


def _store_rows(rows, live_rows_ptr):
    """Live row bound re-read just before a register-capped kernel's stores.

    Exact rows stay a launch parameter (constant bank). A live bound read once
    at entry would occupy a register across the K loop; a fresh read at the
    store phase keeps the K loop at the exact program's register count.
    """
    if live_rows_ptr is None:
        return rows
    return _reload_live_rows(rows, live_rows_ptr)


@dsl_user_op
def _ld_live_rows_again(addr: Int64, *, loc=None, ip=None) -> Uint32:
    # Side effects keep LLVM from merging this with the entry load or hoisting it.
    return Uint32(llvm.inline_asm(
        T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.u32 $0, [$1];", "=r,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def _reload_live_rows(rows: Int32, live_rows_ptr: cute.Pointer) -> Int32:
    addr = Int64(live_rows_ptr.toint())
    live = rows
    if addr != Int64(0):
        v = Int32(_ld_live_rows_again(addr))
        if v < Int32(0):
            live = Int32(0)
        elif v < rows:
            live = v
    return cute.arch.make_warp_uniform(live)


def validate_grouped_route_thresholds(decode_rows, wide2_rows):
    # Earlier active blocks store whole 16-row tiles at a runtime-rows stride.
    assert decode_rows >= 16, "grouped wide2 below row 17 overlaps the next projection's partial plane"
    assert wide2_rows >= 32, "grouped wide3 below row 33 overlaps the next projection's partial plane"


# Cold-L2, 50 alternating samples at rows 12/16 on SM170 and SM188 exports.
# Only standalone MCG with BF16 inputs and the listed storage sides qualified.
DECODE_ROWS_BY_SHAPE = {
    (6, 6144, 7168): (8, (1,)),
    (6, 7168, 6144): (8, (1, 2)),
    (6, 3584, 7168): (8, (1,)),
    (6, 640, 7168): (8, (1,)),
    (6, 18432, 1536): (8, (1,)),
    (6, 9216, 1536): (8, (1,)),
    (6, 12288, 7168): (8, (1,)),
    (6, 7168, 12288): (8, (1,)),
    (6, 6144, 8192): (8, (1, 2)),
    (6, 6144, 6144): (8, (1, 2)),
    (6, 16384, 1536): (8, (1,)),
    (6, 4096, 16384): (8, (1,)),
    (6, 12288, 4096): (8, (1,)),
    (6, 4096, 12288): (8, (1,)),
    (6, 8192, 8192): (8, (1,)),
    (6, 8192, 6144): (8, (1,)),
    (6, 13824, 4096): (8, (1,)),
    (6, 4096, 13824): (8, (1,)),
    (8, 6144, 7168): (8, (1,)),
    (8, 7168, 6144): (8, (1, 2)),
    (8, 3072, 7168): (8, (1,)),
    (8, 3584, 7168): (8, (1,)),
    (8, 9216, 1536): (8, (1,)),
    (8, 12288, 7168): (8, (1,)),
    (8, 7168, 12288): (8, (1,)),
    (8, 16384, 2048): (8, (1,)),
    (8, 6144, 8192): (8, (1, 2)),
    (8, 12288, 6144): (8, (1,)),
    (8, 6144, 6144): (8, (1, 2)),
    (8, 6144, 12288): (8, (1, 2)),
    (8, 6144, 2048): (8, (1,)),
    (8, 6144, 1024): (8, (2,)),
    (8, 8192, 4096): (8, (1, 2)),
    (8, 4096, 4096): (8, (1, 2)),
    (8, 4096, 8192): (8, (1, 2)),
    (8, 16384, 1536): (8, (1,)),
    (8, 8192, 1536): (8, (1,)),
    (8, 4096, 16384): (8, (1,)),
    (8, 12288, 4096): (8, (1,)),
    (8, 6144, 4096): (8, (1, 2)),
    (8, 4096, 6144): (8, (1, 2)),
    (8, 4096, 2048): (8, (1,)),
    (8, 4096, 1024): (8, (2,)),
    (8, 8192, 8192): (8, (1,)),
    (8, 2048, 8192): (8, (1,)),
    (8, 8192, 6144): (8, (1,)),
    (8, 3072, 6144): (8, (1,)),
    (8, 13824, 4096): (8, (1,)),
    (8, 4096, 13824): (8, (1,)),
}


_K6_VERIFY_WIDE1 = {(3584, 7168, 1), (7168, 1536, 1)}  # K, N, storage side


def _uses_parallel_k128(g):
    # Standalone Kimi shared projections and the similarly underfilled latent down.
    return (g.get("groups", 1) == 1 and g["bits"] in (6, 8)
            and g["codebook"] in ("mcg", "mul1") and g.get("input_dtype") == "bf16"
            and (g["input_features"], g["output_features"], g["sharded_side"]) in
            ((7168, 3072, 1), (3072, 7168, 2), (7168, 3584, 1)))


def _k6_selective_routes(g):
    # Only TP2 geometries that won the paired Kimi screen. Keep the existing
    # route at every other geometry, including the compact vocabulary heads.
    if (g["bits"] != 6 or g.get("groups", 1) != 1 or g.get("input_dtype") != "bf16"
            or g["codebook"] not in ("mcg", "mul1")):
        return "", False
    shape = (g["input_features"], g["output_features"], g["sharded_side"])
    gate_up = shape == (7168, 3072, 1)
    if shape in ((7168, 1536, 1), (7168, 640, 1), (7168, 3072, 1), (7168, 3584, 1)):
        return "fused_narrow", gate_up
    if shape == (3072, 7168, 2):
        return "folded_three", False
    if shape == (1536, 18432, 1):
        return "wide_one", False
    return "", gate_up


def decode_rows(g):
    measured = DECODE_ROWS_BY_SHAPE.get((g["bits"], g["output_features"], g["input_features"]))
    if (measured is not None and g.get("groups", 1) == 1 and g["codebook"] in ("mcg", "mul1")
            and (g.get("input_dtype", "f16") == "bf16"
                 or (g["bits"] == 8 and g.get("input_dtype", "f16") == "f16"))
            and g["sharded_side"] in measured[1]):
        return measured[0]
    return _K6_DECODE_ROWS


def decode_route_thresholds(g):
    """Actual arithmetic edges below row 64, not a cross-program superset."""
    from ._glmf_k8 import glmf_k8_route_thresholds, is_glmf_k8_mcg
    if is_glmf_k8_mcg(g):
        return glmf_k8_route_thresholds(g)
    bits, k, n, splits = (g[key] for key in ("bits", "input_features", "output_features", "splits"))
    if g.get("groups", 1) == 4:
        edges = [] if bits < 5 else [_GROUPED_DECODE_ROWS, _GROUPED_WIDE2_ROWS, 48]
    elif is_fitq(g["codebook"]) and bits != 8 and g["codebook"] not in FITQ_PLANAR:
        # FitqTrellisLinear uses dedicated FitqDecode buckets (8, 16, 32, 48) for K4/K6.
        edges = [8, 16, 32, 48]
    elif bits == 6:
        folded = k & (k - 1) != 0 and ((2 < splits <= 6 and n <= 4096) or (2 < splits <= 8 and n <= 1536))
        narrow = False
        if not folded and n <= 65536:
            if splits == 1 or n <= 1536:
                narrow = True
            elif k & (k - 1):
                if splits == 2 and n <= 9216:
                    narrow = not (k == 1536 and n == 8192)
                else:
                    narrow = (splits == 4 and n <= 8192) or (8 < splits <= 12 and n <= 4096)
            else:
                narrow = splits in (2, 4, 8)
        edge = decode_rows(g)
        edges = [edge, _K6_WIDE2_ROWS, _K6_WIDE3_ROWS]
        if (g["codebook"] in ("mcg", "mul1") and g.get("input_dtype") == "bf16" and
                (k, n, g["sharded_side"]) in _K6_VERIFY_WIDE1):
            narrow = True
        if (g.get("compact_head_shard") or
                ((k, n, g["sharded_side"]) == (4608, 201088, 1) and
                 g["codebook"] == "mcg" and g.get("input_dtype") == "bf16")):
            edges.append(56)
        low_route, wide_verify = _k6_selective_routes(g)
        if (narrow or low_route or wide_verify) and _K6_NARROW_ROWS < edge:
            edges.append(_K6_NARROW_ROWS)
    elif bits == 8 and g["codebook"] != "e4m3":
        narrow = (splits == 1) or (n <= 2048 and splits <= 8) or (splits in (2, 4) and n <= 8192)
        edge = decode_rows(g)
        edges = [edge, _K6_WIDE2_ROWS, _K6_WIDE3_ROWS]
        if narrow and _K6_NARROW_ROWS < edge:
            edges.append(_K6_NARROW_ROWS)
        if splits == 1 and edge < 16:
            edges.append(16)
    elif bits == 4 and g["codebook"] == "e4m3":
        if g.get("input_dtype", "f16") == "f16":
            edges = [16, 32, 48] if splits <= 2 else [_GEMINI_NARROW_ROWS, 16, 32, 48]
        else:
            edges = [_FOLDED_DECODE_ROWS, 48] if splits <= 2 else ([48] if splits <= 16 else [])
    else:
        edges = [] if bits < 5 else [decode_rows(g), 32, 48]
    return tuple(sorted({edge for edge in edges if 0 < edge < min(64, g["max_rows"])}))
_PREFILL_STAGES = 2
_K8_PREFILL_STAGES = 4
_K8_TRELLIS_MCG = 0xCBAC1FED
_K8_TRELLIS_MASK = 0x8FFF8FFF
_K8_TRELLIS_OR = 0x3B603B60
_K8_TRELLIS_MUL1 = 0x83DCD12D
_PREFILL_PRODUCER_REGS = 104
_PREFILL_CONSUMER_REGS = 192
_PREFILL_BM = 128
_PREFILL_BN = 64
_PREFILL_CONSUMER_THREADS = _WS_CONSUMER_THREADS
_PREFILL_PRODUCER_THREADS = _WS_PRODUCER_THREADS


@dsl_user_op
def _mbar_init(addr: Int32, count: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(count).ir_value(loc=loc, ip=ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _fence_mbar_init(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [],
        "fence.mbarrier_init.release.cluster;",
        "",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _mbar_arrive(addr: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "mbarrier.arrive.shared::cta.b64 _, [$0];",
        "r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _cp_async_mbar_arrive_noinc(addr: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _cp_async_commit(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "cp.async.commit_group;", "",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _cp_async4_x2_commit(
    smem_base: Int32, smem_off: cutlass.Constexpr,
    x0: Int64, x1: Int64, gmem_off: cutlass.Constexpr,
    sz0: Int32, sz1: Int32, *, loc=None, ip=None,
):
    s0 = int(smem_off)
    s1 = s0 + 2048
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
        f"cp.async.cg.shared.global.L2::128B [$0 + {s1}], [$2 + {go}], 16, $4;\n"
        "cp.async.commit_group;",
        "r,l,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async4_x4_commit(
    smem_base: Int32, smem_off: cutlass.Constexpr,
    x0: Int64, x1: Int64, x2: Int64, x3: Int64,
    gmem_off: cutlass.Constexpr,
    sz0: Int32, sz1: Int32, sz2: Int32, sz3: Int32, *, loc=None, ip=None,
):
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
        f"cp.async.cg.shared.global.L2::128B [$0 + {s0 + 6144}], [$4 + {go}], 16, $8;\n"
        "cp.async.commit_group;",
        "r,l,l,l,l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_n(n: cutlass.Constexpr, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [], f"cp.async.wait_group {int(n)};", "",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _mbar_wait(addr: Int32, parity: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; WS_WAIT: "
        "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; "
        "@!p bra WS_WAIT; }",
        "r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _mbar_wait_ticks(addr: Int32, parity: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; WS_WAIT: "
        "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1, 0x989680; "
        "@!p bra WS_WAIT; }",
        "r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def ld_global_nc_u32_offset(base_ptr: Int64, offset: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            f"ld.global.nc.u32 $0, [$1 + {int(offset)}];",
            "=r,l",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def cp_async4_zfill_shared_global_offset(
    smem_base: Int32, smem_off: int, gmem_base: Int64, gmem_off: int, src_size: Int32,
    *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(smem_base).ir_value(loc=loc, ip=ip),
            Int64(gmem_base).ir_value(loc=loc, ip=ip),
            Int32(src_size).ir_value(loc=loc, ip=ip),
        ],
        f"cp.async.cg.shared.global [$0 + {int(smem_off)}], [$1 + {int(gmem_off)}], 16, $2;",
        "r,l,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def st_shared_v2_f32_offset(
    smem_base: Int32, offset: int, v0: Float32, v1: Float32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(smem_base).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        f"st.shared.v2.f32 [$0 + {int(offset)}], {{$1, $2}};",
        "r,f,f",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def ld_shared_v2_f32_offset(
    smem_base: Int32, offset: int, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int32(smem_base).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v2.f32 {{$0, $1}}, [$2 + {int(offset)}];",
        "=f,=f,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def st_shared_v2_u32_offset(
    smem_base: Int32, offset: int, v0: Uint32, v1: Uint32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(smem_base).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        f"st.shared.v2.u32 [$0 + {int(offset)}], {{$1, $2}};",
        "r,r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def ld_shared_v2_u32_offset(
    smem_base: Int32, offset: int, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(smem_base).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v2.u32 {{$0, $1}}, [$2 + {int(offset)}];",
        "=r,=r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def ldmatrix_m8n8x4_b16_offset(base_addr: Int32, offset: int, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(base_addr).ir_value(loc=loc, ip=ip)],
        f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$0, $1, $2, $3}}, [$4 + {int(offset)}];",
        "=r,=r,=r,=r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def pack_f16x2_pair_to_e4m3x4(v0: Uint32, v1: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(v0).ir_value(loc=loc, ip=ip), Uint32(v1).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 lo, hi; "
            "cvt.rn.satfinite.e4m3x2.f16x2 lo, $1; "
            "cvt.rn.satfinite.e4m3x2.f16x2 hi, $2; "
            "mov.b32 $0, {lo, hi}; }",
            "=r,r,r",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def unpack_e4m3x4_to_f16x2_pair(packed: Uint32, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; "
        "mov.b32 {lo, hi}, $2; "
        "cvt.rn.f16x2.e4m3x2 $0, lo; "
        "cvt.rn.f16x2.e4m3x2 $1, hi; }",
        "=r,=r,r",
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def add_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def fma_rn_f32(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip),
             Float32(b).ir_value(loc=loc, ip=ip),
             Float32(c).ir_value(loc=loc, ip=ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def ld_global_v2_f32(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def st_global_v2_f32(addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )



@dsl_user_op
def _ld_global_nc_u32_offset(base_ptr: Int64, offset: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        f"{{ .reg .b64 p; createpolicy.fractional.L2::evict_last.b64 p, 1.0; "
        f"ld.global.nc.L2::cache_hint.u32 $0, [$1 + {int(offset)}], p; }}",
        "=r,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _st_global_cs_v2_f32_offset(base_ptr: Int64, offset: int, v0: Float32, v1: Float32,
                                *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip),
         Float32(v0).ir_value(loc=loc, ip=ip),
         Float32(v1).ir_value(loc=loc, ip=ip)],
        f"st.global.cs.v2.f32 [$0 + {int(offset)}], {{$1, $2}};",
        "l,f,f", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _st_global_cs_v4_f32_offset(base_ptr: Int64, offset: int, v0: Float32, v1: Float32, v2: Float32, v3: Float32,
                                *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Float32(v0).ir_value(loc=loc, ip=ip),
         Float32(v1).ir_value(loc=loc, ip=ip), Float32(v2).ir_value(loc=loc, ip=ip),
         Float32(v3).ir_value(loc=loc, ip=ip)],
        f"st.global.cs.v4.f32 [$0 + {int(offset)}], {{$1, $2, $3, $4}};",
        "l,f,f,f,f", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _st_global_v2_f32_offset(base_ptr: Int64, offset: int, v0: Float32, v1: Float32,
                             *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip),
         Float32(v0).ir_value(loc=loc, ip=ip),
         Float32(v1).ir_value(loc=loc, ip=ip)],
        f"st.global.v2.f32 [$0 + {int(offset)}], {{$1, $2}};",
        "l,f,f", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _f16x2x2_to_e4m3x4(b0: Uint32, b1: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Uint32(b0).ir_value(loc=loc, ip=ip), Uint32(b1).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f16x2 lo, $1; "
        "cvt.rn.satfinite.e4m3x2.f16x2 hi, $2; mov.b32 $0, {lo, hi}; }",
        "=r,r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _e4m3x4_to_f16x2x2(word: Uint32, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $2; "
        "cvt.rn.f16x2.e4m3x2 $0, lo; cvt.rn.f16x2.e4m3x2 $1, hi; }",
        "=r,=r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _cp_async4_zfill_offset(smem_addr: Int32, smem_offset: int,
                            gmem_addr: Int64, gmem_offset: int,
                            rem_rows: Int32, row_off: int,
                            *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip),
         Int64(gmem_addr).ir_value(loc=loc, ip=ip),
         Int32(rem_rows).ir_value(loc=loc, ip=ip)],
        f"{{ .reg .pred p; .reg .b32 sz; setp.gt.s32 p, $2, {int(row_off)}; selp.b32 sz, 16, 0, p; "
        f"cp.async.cg.shared.global [$0 + {int(smem_offset)}], [$1 + {int(gmem_offset)}], 16, sz; }}",
        "r,l,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@cute.jit
def _swizzle_m_nb(task: Int32, m_tiles: Int32, n_tiles: Int32, group_m: Int32):
    """Serpentine M-grouped L2 swizzle mapping 1D task -> (m_block, nb)."""
    g_size = group_m * n_tiles
    g_idx = task // g_size
    g_m_base = g_idx * group_m
    rem = task - g_m_base * n_tiles
    tile_m = min(group_m, m_tiles - g_m_base)
    nb_raw = rem // tile_m
    nb = (n_tiles - Int32(1) - nb_raw) if (g_idx & Int32(1)) != Int32(0) else nb_raw
    m_block = g_m_base + (rem - nb_raw * tile_m)
    return m_block, nb


@cute.jit
def _swizzle_tile(task: Int32, m_tiles: Int32, n_tiles: Int32, swizzle_cfg: Int32):
    """Signed swizzle: >0 is M-grouped serpentine, <0 is N-grouped serpentine."""
    m_block = Int32(0)
    nb = Int32(0)
    if swizzle_cfg > Int32(0):
        m_block, nb = _swizzle_m_nb(task, m_tiles, n_tiles, swizzle_cfg)
    else:
        nb, m_block = _swizzle_m_nb(task, n_tiles, m_tiles, Int32(0) - swizzle_cfg)
    return m_block, nb


@dsl_user_op
def _st_shared_v2_u32_offset(smem_addr: Int32, offset: int, v0: Uint32, v1: Uint32,
                             *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip),
         Uint32(v0).ir_value(loc=loc, ip=ip),
         Uint32(v1).ir_value(loc=loc, ip=ip)],
        f"st.shared.v2.b32 [$0 + {int(offset)}], {{$1, $2}};",
        "r,r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _st_shared_v4_u32_offset(smem_addr: Int32, offset: int, v0: Uint32, v1: Uint32,
                             v2: Uint32, v3: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip),
         Uint32(v0).ir_value(loc=loc, ip=ip),
         Uint32(v1).ir_value(loc=loc, ip=ip),
         Uint32(v2).ir_value(loc=loc, ip=ip),
         Uint32(v3).ir_value(loc=loc, ip=ip)],
        f"st.shared.v4.b32 [$0 + {int(offset)}], {{$1, $2, $3, $4}};",
        "r,r,r,r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _ld_ring_v2_u32_offset(smem_addr: Int32, offset: int, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v2.b32 {{$0, $1}}, [$2 + {int(offset)}];",
        "=r,=r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _ld_ring_v4_u32_offset(smem_addr: Int32, offset: int,
                           *, loc=None, ip=None) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v4.b32 {{$0, $1, $2, $3}}, [$4 + {int(offset)}];",
        "=r,=r,=r,=r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)))


@dsl_user_op
def _ldmatrix_m8n8x4_b16_offset(base_addr: Int32, offset: int,
                                *, loc=None, ip=None) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(base_addr).ir_value(loc=loc, ip=ip)],
        f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$0, $1, $2, $3}}, [$4 + {int(offset)}];",
        "=r,=r,=r,=r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)))


def _load_word(address, policy):
    """A trellis payload word, with ``policy`` as its L2 cache policy when given."""
    if policy is None:
        return ld_global_nc_u32(address)
    return ld_global_nc_u32_l2hint(address, policy)


@dsl_user_op
def _ld_global_nc_v2_u32(address: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _ld_global_nc_v2_u32_l2hint(address: Int64, policy: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(address).ir_value(loc=loc, ip=ip), Int64(policy).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::cache_hint.v2.u32 {$0, $1}, [$2], $3;",
        "=r,=r,l,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _ld_global_nc_v2_u32_offset(base_ptr: Int64, offset: int, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.v2.u32 {{$0, $1}}, [$2 + {int(offset)}];",
        "=r,=r,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _ld_l2_v2_off_pf(base_ptr: Int64, offset: int, policy: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Int64(policy).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.L2::cache_hint.v2.u32 {{$0, $1}}, [$2 + {int(offset)}], $3;",
        "=r,=r,l,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _ld_l2_v4_off_pf(base_ptr: Int64, offset: int, policy: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Int64(policy).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.L2::cache_hint.v4.u32 {{$0, $1, $2, $3}}, [$4 + {int(offset)}], $5;",
        "=r,=r,=r,=r,l,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


def _load_word_v2(address, policy):
    if policy is None:
        return _ld_global_nc_v2_u32(address)
    return _ld_global_nc_v2_u32_l2hint(address, policy)


@dsl_user_op
def _k8_shfl_prev(u1: Uint32, prev_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Uint32(u1).ir_value(loc=loc, ip=ip), Int32(prev_lane).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=r,r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _k8_shfl_prev_pure(u1: Uint32, prev_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Uint32(u1).ir_value(loc=loc, ip=ip), Int32(prev_lane).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=r,r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _dequant_k8_words_to_half2x4(
    z0: Uint32, u0: Uint32, u1: Uint32, mul1: bool = False, *, loc=None, ip=None
):
    if is_fitq(mul1):
        return fitq_plain8_to_half2x4(u0, u1, loc=loc, ip=ip)
    lines = [
        "shf.r.wrap.b32 w0, $5, $4, 24; and.b32 w0, w0, 0xffff;",
        "shr.u32 w1, $5, 16;",
        "bfe.u32 w2, $5, 8, 16;",
        "and.b32 w3, $5, 0xffff;",
        "shf.r.wrap.b32 w4, $6, $5, 24; and.b32 w4, w4, 0xffff;",
        "shr.u32 w5, $6, 16;",
        "bfe.u32 w6, $6, 8, 16;",
        "and.b32 w7, $6, 0xffff;",
    ]
    for index in range(8):
        if mul1:
            lines.extend((f"mul.lo.u32 w{index}, w{index}, {_K8_TRELLIS_MUL1:#x};",
                          f"dp4a.u32.u32 w{index}, w{index}, ones, acc;"))
        else:
            lines.extend((f"mul.lo.u32 w{index}, w{index}, {_K8_TRELLIS_MCG:#x};",
                          f"lop3.b32 w{index}, w{index}, {_K8_TRELLIS_MASK:#x}, {_K8_TRELLIS_OR:#x}, 0x6a;"))
    for pair in range(4):
        lines.append(f"prmt.b32 low, w{2*pair}, w{2*pair+1}, 0x5410;")
        if mul1:
            lines.append(f"fma.rn.f16x2 ${pair}, low, kinv, kbias;")
        else:
            lines.extend((f"prmt.b32 high, w{2*pair}, w{2*pair+1}, 0x7632;",
                          f"add.rn.f16x2 ${pair}, low, high;"))
    if mul1:
        header = """{
        .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7,low,ones,acc,kinv,kbias;
        mov.b32 ones, 0x01010101;
        mov.b32 acc, 0x00006400;
        mov.b32 kinv, 0x1eee1eee;
        mov.b32 kbias, 0xc931c931;
        """
    else:
        header = """{
        .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7,low,high;
        """
    asm = header + "\n".join(lines) + "\n}"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(value).ir_value(loc=loc, ip=ip) for value in (z0, u0, u1)],
        asm, "=r,=r,=r,=r,r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
                 for i in range(4))


@dsl_user_op
def _head_mcg_four(lo: Uint32, hi: Uint32, bits: int, *, loc=None, ip=None):
    """Four bitrate-strided MCG windows, in MMA order (highest first)."""
    bits = int(bits)
    asm = ["{ .reg .b32 w0,w1,w2,w3,a,b;"]
    for i in range(4):
        shift = bits * (3 - i)
        if shift + 16 > 32:
            asm.append(f"shf.r.wrap.b32 w{i}, $2, $3, {shift}; and.b32 w{i}, w{i}, 0xffff;")
        else:
            asm.append(f"bfe.u32 w{i}, $2, {shift}, 16;")
        asm.extend((f"mul.lo.u32 w{i}, w{i}, {_K8_TRELLIS_MCG:#x};",
                    f"lop3.b32 w{i}, w{i}, {_K8_TRELLIS_MASK:#x}, {_K8_TRELLIS_OR:#x}, 0x6a;"))
    for i in range(2):
        asm.extend((f"prmt.b32 a, w{2*i}, w{2*i+1}, 0x5410;",
                    f"prmt.b32 b, w{2*i}, w{2*i+1}, 0x7632;",
                    f"add.rn.f16x2 ${i}, a, b;"))
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.i32()]),
        [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
        "\n".join(asm + ["}"]), "=r,=r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@cute.jit
def _head_decode_n8(u0: Uint32, u1: Uint32, prev: Int32, shift: Int32, half: Int32,
                    bits: cutlass.Constexpr):
    if cutlass.const_expr(bits == 6):
        lo, hi = _k6_align_shfl(u0, u1, prev, shift)
        if half == Int32(0):
            lo = (lo >> Uint32(24)) | (hi << Uint32(8))
            hi = hi >> Uint32(24)
    else:
        preceding = _k8_shfl_prev_pure(u1, prev)
        lo, hi = u1, u0
        if half == Int32(0):
            lo, hi = u0, preceding
    b0, b1 = _head_mcg_four(lo, hi, bits)
    return _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)


@cute.jit
def _decode_k8_words_shfl(
    u0: Uint32, u1: Uint32, prev_lane: Int32,
    e4m3: cutlass.Constexpr, mul1: cutlass.Constexpr, input_bf16: cutlass.Constexpr,
):
    # fitq_plain8 bytes need no neighbour word (``mul1`` is the fitq id there);
    # decode directly to BF16x2 when input_bf16=True (zero F2F/F2FP).
    if cutlass.const_expr(is_fitq(mul1)):
        if cutlass.const_expr(input_bf16):
            return fitq_plain8_to_bf16x2x4(u0, u1)
        return fitq_plain8_to_half2x4(u0, u1)
    z0 = _k8_shfl_prev(u1, prev_lane)
    b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(z0, u0, u1, mul1)
    if cutlass.const_expr(e4m3):
        b0, b1 = _e4m3_round_half2(b0), _e4m3_round_half2(b1)
        b2, b3 = _e4m3_round_half2(b2), _e4m3_round_half2(b3)
    if cutlass.const_expr(input_bf16):
        b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
        b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
    return b0, b1, b2, b3


@cute.jit
def decode_tile_k8(address: Int64, tile: Int32, lane: Int32,
                   e4m3: cutlass.Constexpr, mul1: cutlass.Constexpr = False, policy=None):
    base = address + tile.to(Int64) * Int64(256)
    u0, u1 = _load_word_v2(base + lane.to(Int64) * Int64(8), policy)
    z0 = _k8_shfl_prev_pure(u1, (lane + Int32(31)) & Int32(31))
    b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(z0, u0, u1, mul1)
    if cutlass.const_expr(e4m3):
        b0, b1 = _e4m3_round_half2(b0), _e4m3_round_half2(b1)
        b2, b3 = _e4m3_round_half2(b2), _e4m3_round_half2(b3)
    return b0, b1, b2, b3


@cute.jit
def _decode_fitq_from_base(base: Int64, lane: Int32, kind: cutlass.Constexpr, policy):
    """One lane of a staged FITQ 2.0 tile as exact integer FP16 fragments (option-C lanes, ``_fitq2``):
    plain8 one 8-byte load of the lane-order bytes; fq4 / fq6 two 8-byte loads ``(c0, c1)``, ``(f0, f1)``."""
    if cutlass.const_expr(kind == FITQ_PLAIN8):
        u0, u1 = _load_word_v2(base + lane.to(Int64) * Int64(8), policy)
        return fitq_plain8_to_half2x4(u0, u1)
    first, second = fitq2_lane_word_offsets(lane, kind)
    c0, c1 = _load_word_v2(base + first.to(Int64), policy)
    f0, f1 = _load_word_v2(base + second.to(Int64), policy)
    return fitq2_split_decode(c0, c1, f0, f1, fitq2_lane_consts(lane, kind), kind, "f16")


@cute.jit
def decode_tile_raw(address: Int64, tile: Int32, lane: Int32,
                    bits: cutlass.Constexpr, mul1: cutlass.Constexpr = False, policy=None):
    """Decode exact FP16 weights, retaining the caller's L2 payload policy."""
    if cutlass.const_expr(mul1 in FITQ_PLANAR):
        base = address + tile.to(Int64) * Int64(fitq_tile_bytes(mul1))
        r0, r1 = fitq2_a16_codes(base, lane, mul1, global_tile=True)
        return fitq_q_codes_to_half2x4(r0, r1, mul1)
    base = address + tile.to(Int64) * Int64(32 * bits)
    if cutlass.const_expr(is_fitq(mul1)):
        return _decode_fitq_from_base(base, lane, mul1, policy)

    if cutlass.const_expr(bits == 4):
        b = _load_word(base + lane.to(Int64) * Int64(4), policy)
        a = cute.arch.shuffle_sync(b, (lane + Int32(31)) & Int32(31))
        wa, wb = b, (a << Uint32(16)) | (b >> Uint32(16))
    elif cutlass.const_expr(bits <= 4):
        ia, ib, shift, _ = trellis256_lane_geom_bits(lane, 0, 8, bits)
        a = _load_word(base + ia.to(Int64) * Int64(4), policy)
        b = _load_word(base + ib.to(Int64) * Int64(4), policy)
        window = (a.to(Int64) << Int64(32)) | b.to(Int64)
        wa = (window >> shift.to(Int64)).to(Uint32)
        wb = (window >> (shift + Int32(4 * bits)).to(Int64)).to(Uint32)
    elif cutlass.const_expr(bits == 5):
        # Four K5 windows span 31 bits; all eight may span three ring words.
        ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, bits)
        ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, bits)
        b0 = _load_word(base + ib0.to(Int64) * Int64(4), policy)
        b1 = _load_word(base + ib1.to(Int64) * Int64(4), policy)
        a0 = _load_word(base + ia0.to(Int64) * Int64(4), policy)
        a1 = _load_word(base + ia1.to(Int64) * Int64(4), policy)
        wa = (((a0.to(Int64) << Int64(32)) | a1.to(Int64)) >> sa.to(Int64)).to(Uint32)
        wb = (((b0.to(Int64) << Int64(32)) | b1.to(Int64)) >> sb.to(Int64)).to(Uint32)
    else:
        # Even four K6 windows need 34 bits. Retain the aligned 64-bit stream.
        i0, i2, shift, delta = trellis256_lane_geom_bits(lane, 0, 8, bits)
        i1 = i0 + Int32(1)
        i1 -= Int32(8 * bits) * (i1 >= Int32(8 * bits)).to(Int32)
        z0 = _load_word(base + i0.to(Int64) * Int64(4), policy)
        z1 = _load_word(base + i1.to(Int64) * Int64(4), policy)
        z2 = _load_word(base + i2.to(Int64) * Int64(4), policy)
        wa, wb = trellis_align_stream_u32x2(z0, z1, z2, shift, delta)
    if cutlass.const_expr(bits >= 7):
        b0, b1, b2, b3 = packed_dequant_trellis_highrate_to_half2x4(z0, z1, z2, shift, bits, mul1)
    elif cutlass.const_expr(mul1):
        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, bits)
    elif cutlass.const_expr(bits == 6):
        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, bits)
    else:
        b0, b1, b2, b3 = packed_dequant_trellis_to_half2x4(wa, wb, bits)
    return b0, b1, b2, b3


@cute.jit
def decode_tile(address: Int64, tile: Int32, lane: Int32,
                bits: cutlass.Constexpr, e4m3: cutlass.Constexpr,
                mul1: cutlass.Constexpr = False, policy=None):
    b0, b1, b2, b3 = decode_tile_raw(address, tile, lane, bits, mul1, policy)
    if cutlass.const_expr(e4m3):
        b0, b1 = _e4m3_round_half2(b0), _e4m3_round_half2(b1)
        b2, b3 = _e4m3_round_half2(b2), _e4m3_round_half2(b3)
    return b0, b1, b2, b3


@cute.jit
def decode_tile_from_base(base: Int64, lane: Int32,
                          bits: cutlass.Constexpr, e4m3: cutlass.Constexpr,
                          mul1: cutlass.Constexpr = False, policy=None,
                          lane_preadded: cutlass.Constexpr = False):
    """One warp's 16x16 trellis tile from a pre-computed 64-bit tile base pointer."""
    if cutlass.const_expr(bits == 8):
        addr = base if cutlass.const_expr(lane_preadded) else base + lane.to(Int64) * Int64(8)
        u0, u1 = _load_word_v2(addr, policy)
        z0 = _k8_shfl_prev_pure(u1, (lane + Int32(31)) & Int32(31))
        b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(z0, u0, u1, mul1)
        if cutlass.const_expr(e4m3):
            b0, b1 = _e4m3_round_half2(b0), _e4m3_round_half2(b1)
            b2, b3 = _e4m3_round_half2(b2), _e4m3_round_half2(b3)
        return b0, b1, b2, b3
    if cutlass.const_expr(bits == 4):
        addr = base if cutlass.const_expr(lane_preadded) else base + lane.to(Int64) * Int64(4)
        b = _load_word(addr, policy)
        a = cute.arch.shuffle_sync(b, (lane + Int32(31)) & Int32(31))
        wa, wb = b, (a << Uint32(16)) | (b >> Uint32(16))
    elif cutlass.const_expr(bits <= 4):
        ia, ib, shift, _ = trellis256_lane_geom_bits(lane, 0, 8, bits)
        a = _load_word(base + ia.to(Int64) * Int64(4), policy)
        b = _load_word(base + ib.to(Int64) * Int64(4), policy)
        window = (a.to(Int64) << Int64(32)) | b.to(Int64)
        wa = (window >> shift.to(Int64)).to(Uint32)
        wb = (window >> (shift + Int32(4 * bits)).to(Int64)).to(Uint32)
    elif cutlass.const_expr(bits == 5):
        # Four K5 windows span 31 bits; all eight may span three ring words.
        ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, bits)
        ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, bits)
        b0 = _load_word(base + ib0.to(Int64) * Int64(4), policy)
        b1 = _load_word(base + ib1.to(Int64) * Int64(4), policy)
        a0 = _load_word(base + ia0.to(Int64) * Int64(4), policy)
        a1 = _load_word(base + ia1.to(Int64) * Int64(4), policy)
        wa = (((a0.to(Int64) << Int64(32)) | a1.to(Int64)) >> sa.to(Int64)).to(Uint32)
        wb = (((b0.to(Int64) << Int64(32)) | b1.to(Int64)) >> sb.to(Int64)).to(Uint32)
    else:
        # Even four K6 windows need 34 bits. Retain the aligned 64-bit stream.
        i0, i2, shift, delta = trellis256_lane_geom_bits(lane, 0, 8, bits)
        i1 = i0 + Int32(1)
        i1 -= Int32(8 * bits) * (i1 >= Int32(8 * bits)).to(Int32)
        z0 = _load_word(base + i0.to(Int64) * Int64(4), policy)
        z1 = _load_word(base + i1.to(Int64) * Int64(4), policy)
        z2 = _load_word(base + i2.to(Int64) * Int64(4), policy)
        wa, wb = trellis_align_stream_u32x2(z0, z1, z2, shift, delta)
    if cutlass.const_expr(bits >= 7):
        b0, b1, b2, b3 = packed_dequant_trellis_highrate_to_half2x4(z0, z1, z2, shift, bits, mul1)
    elif cutlass.const_expr(mul1):
        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, bits)
    elif cutlass.const_expr(bits == 6):
        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, bits)
    else:
        b0, b1, b2, b3 = packed_dequant_trellis_to_half2x4(wa, wb, bits)
    if cutlass.const_expr(e4m3):
        b0, b1 = _e4m3_round_half2(b0), _e4m3_round_half2(b1)
        b2, b3 = _e4m3_round_half2(b2), _e4m3_round_half2(b3)
    return b0, b1, b2, b3


class NativeTrellisLinear:
    # Only the legacy M16 multiply supports reading unpermuted checkpoint tiles.
    legacy_k16_n16 = False
    ABI_VERSION = 1
    CTAS_PER_SM = 4

    @property
    def exact_row_cap(self):
        """First arithmetic route; K6 row tiles retain the same K fold."""
        if self.bits == 4 and self.e4m3:
            if self.splits <= 2:
                return _FOLDED_DECODE_ROWS
            if not self.input_bf16:
                return _GEMINI_NARROW_ROWS
        return _E4M3_DECODE_ROWS if self.e4m3 else _PREFILL_MIN_ROWS - 1

    def __init__(self, g):
        if g.get("groups", 1) == 4:
            validate_grouped_route_thresholds(_GROUPED_DECODE_ROWS, _GROUPED_WIDE2_ROWS)
        self.k, self.n = g["input_features"], g["output_features"]
        self.bits, self.e4m3 = g["bits"], g["codebook"] == "e4m3"
        self.mul1 = g["codebook"] == "mul1"
        # Decode selector of the FITQ-capable routes: the fitq id, else the mul1 flag.
        self.fitq = g["codebook"] if is_fitq(g["codebook"]) else None
        # FITQ 2.0 quad epilogues (fq4 / fq6, option C); plain8's loader re-tile keeps MC's n order and epilogues.
        self.fitq_quad = self.fitq is not None and self.fitq != FITQ_PLAIN8
        self.fitq_srow_bytes = g.get("fitq_srow_bytes", 2)
        self.codec = self.fitq or self.mul1
        self.input_bf16 = g.get("input_dtype", "f16") == "bf16"
        self.decode_rows = decode_rows(g)
        from ._glmf_k8 import GlmfK8Decode, is_glmf_k8_mcg
        self.glmf_k8 = GlmfK8Decode(g) if is_glmf_k8_mcg(g) else None
        self.parallel_k128 = _uses_parallel_k128(g)
        self.k6_low_route, self.k6_wide_verify = _k6_selective_routes(g)
        self.compact_head_shard = g.get("compact_head_shard", False)
        self.compact_head = self.compact_head_shard or (self.k == 4608 and self.n == 201088 and self.bits in (6, 8)
                             and self.input_bf16 and g["codebook"] == "mcg"
                             and g["sharded_side"] == 1 and g.get("groups", 1) == 1)
        self.verify_wide1 = (self.input_bf16 and g["codebook"] in ("mcg", "mul1") and
                             (self.k, self.n, g["sharded_side"]) in _K6_VERIFY_WIDE1)
        # High-rate windows need more live registers than the frozen K2--K4 path.
        self.min_blocks_per_mp = 2 if self.bits >= 5 else self.CTAS_PER_SM
        self.input_units = g["sharded_side"] == 2
        self.rotations, self.max_rows = g["rotation_count"], g["max_rows"]
        self.live_unsupported = live_rows_unsupported(g)
        self.splits = g["splits"]
        self.decode_cta_warps = 2
        self.prefill_stages = _K8_PREFILL_STAGES if self.bits in (6, 8) else _PREFILL_STAGES
        # Cover all standalone K4/K5/K6/K8 BF16 MCG/MUL1 projections (except compact heads).
        self.prefill_128_body = (
            self.bits in (4, 5, 6, 8) and self.input_bf16
            and g["codebook"] in ("mcg", "mul1")
            and g.get("groups", 1) == 1
            and not self.compact_head
        )
        from ._sm120_decode import resolve_target_cc
        self.is_sm120 = resolve_target_cc() == (12, 0)
        self.wide_prefill = None
        if self.prefill_128_body and self.max_rows > 64:
            from ._prefill_wide import WidePrefillK8K6
            self.wide_prefill = WidePrefillK8K6(self)
        self.sm120_decode = None
        if self.glmf_k8 is None and self.fitq is None:
            from ._sm120_decode import Sm120Decode, supports_sm120_decode
            if supports_sm120_decode(g):
                self.sm120_decode = Sm120Decode(g)
        self.ws_b_stage_bytes = 4096 if self.e4m3 else 8192
        self.ws_stage_bytes = _WS_A_STAGE_BYTES + self.ws_b_stage_bytes
        self.ws_bar_off = _WS_STAGES * self.ws_stage_bytes
        self.ws_sc_m_start = 4 if self.splits <= 1 else (1 if self.e4m3 else 2)
        self.ws_sc_off = self.ws_bar_off + 128
        self.ws_smem_bytes = (
            self.ws_bar_off + 2 * _WS_STAGES * 8
            if self.splits <= 1
            else self.ws_sc_off + (4 - self.ws_sc_m_start) * 16384
        )
        # [4 x (A + B)][full + empty mbarriers][pad][split carry]: the carry starts past the pad
        # and the epilogue otherwise writes global memory only (CuteAFD #589).
        check_mbarriers_clear_of_data(
            "native trellis WS", [("full+empty", self.ws_bar_off, self.ws_bar_off + 16 * _WS_STAGES)],
            [("stage ring", 0, _WS_STAGES * self.ws_stage_bytes)]
            + ([("split carry", self.ws_sc_off, self.ws_smem_bytes)] if self.splits > 1 else []),
            total=self.ws_smem_bytes,
        )


    @cute.jit
    def mma(self, d0: Float32, d1: Float32, d2: Float32, d3: Float32,
            a0: Uint32, a1: Uint32, a2: Uint32, a3: Uint32,
            b0: Uint32, b1: Uint32):
        # Decoders retain their native half2 contract. E4M3 is exact in BF16;
        # other codebooks round once here, before the BF16 MMA.
        if cutlass.const_expr(self.input_bf16):
            b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
            return bf16_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)
        else:
            return f16_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)

    def _storage(self, active: int):
        class Storage:
            pass
        Storage.__annotations__ = {
            "x": cute.struct.Align[cute.struct.MemRange[Uint32, 16 * (16 * active + 1) * 4], 16],
        }
        return cute.struct(Storage)

    def _ws_storage(self):
        class Storage:
            pass
        Storage.__annotations__ = {
            "words": cute.struct.Align[
                cute.struct.MemRange[Uint32, (self.ws_smem_bytes + 3) // 4], 1024
            ],
        }
        return cute.struct(Storage)


    def _prefill_storage(self):
        w_tile_bytes = 256 if self.e4m3 else 512
        stage_bytes = _PREFILL_BM * 64 * 2 + 16 * w_tile_bytes
        total_bytes = self.prefill_stages * stage_bytes + 128
        bar_off = self.prefill_stages * stage_bytes
        check_mbarriers_clear_of_data(
            "native trellis prefill", [("full+empty", bar_off, bar_off + 16 * self.prefill_stages)],
            [("stage ring", 0, bar_off)], total=total_bytes,
        )
        class Storage:
            pass
        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, total_bytes], 128],
        }
        return cute.struct(Storage)

    def _prefill_128_storage(self):
        stage_bytes = _WS_A_STAGE_BYTES + 8192
        total_bytes = 2 * stage_bytes + 128 + (65536 if self.splits > 1 else 0)
        check_mbarriers_clear_of_data(
            "native trellis prefill 128x64", [("full+empty", 2 * stage_bytes, 2 * stage_bytes + 32)],
            [("stage ring", 0, 2 * stage_bytes)]
            + ([("split carry", 2 * stage_bytes + 128, total_bytes)] if self.splits > 1 else []),
            total=total_bytes,
        )
        class Storage:
            pass
        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, total_bytes], 128],
        }
        return cute.struct(Storage)

    def _prefill_x64_storage(self, half_m: bool):
        a_stage_bytes = (_WS_A_STAGE_BYTES // 2) if half_m else _WS_A_STAGE_BYTES
        stage_bytes = a_stage_bytes + 4096
        total_bytes = 4 * stage_bytes + 128
        check_mbarriers_clear_of_data(
            "native trellis prefill x64", [("full+empty", 4 * stage_bytes, 4 * stage_bytes + 64)],
            [("stage ring", 0, 4 * stage_bytes)], total=total_bytes,
        )
        class Storage:
            pass
        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, total_bytes], 128],
        }
        return cute.struct(Storage)

    def _prefill_128x96_storage(self):
        stage_bytes = _WS_A_STAGE_BYTES + 6144
        total_bytes = 2 * stage_bytes + 128 + (49152 if self.splits > 1 else 0)
        check_mbarriers_clear_of_data(
            "native trellis prefill 128x96", [("full+empty", 2 * stage_bytes, 2 * stage_bytes + 32)],
            [("stage ring", 0, 2 * stage_bytes)]
            + ([("split carry", 2 * stage_bytes + 128, total_bytes)] if self.splits > 1 else []),
            total=total_bytes,
        )
        class Storage:
            pass
        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, total_bytes], 128],
        }
        return cute.struct(Storage)


    @cute.jit
    def __call__(self, inputs: cute.Tensor, payload: cute.Tensor,
                 scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                 rows: Int32, rotation_id: Int32, cta_limit: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None and self.live_unsupported is not None):
            raise ValueError(f"NativeTrellisLinear live_rows_ptr: {self.live_unsupported}")
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) and rotation_id < Int32(self.rotations) and cta_limit > Int32(0):
            if cutlass.const_expr(self.e4m3 and self.max_rows > _E4M3_DECODE_ROWS):
                if rows > Int32(_E4M3_DECODE_ROWS):
                    tiles = ((rows + Int32(127)) // Int32(128)) * Int32(1 * (self.n // 128))
                    self.multiply_prefill_ws(inputs, payload, scales, output, rows, rotation_id).launch(
                        grid=(min(tiles, max(Int32(1), cta_limit // Int32(self.CTAS_PER_SM))), 1, 1),
                        block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
                        min_blocks_per_mp=1, stream=stream)
                else:
                    self._generic_call(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                self._generic_call(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def _launch_multiply_prefill(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
        total_tiles: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.multiply_prefill(
            inputs, payload, scales, output, rows, rotation_id,
            prefix_128, m_main, swizzle_128, total_tiles,
        ).launch(
            grid=(min(total_tiles, max(Int32(1), cta_limit // Int32(4))), 1, 1),
            block=(_PREFILL_CONSUMER_THREADS + _PREFILL_PRODUCER_THREADS, 1, 1),
            min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def _swizzle_128_cfg(self, m_tiles: Int32, sms: Int32) -> Int32:
        """Select L2-aware signed swizzle factor (>0: M-grouped, <0: N-grouped)."""
        cfg = min(m_tiles, Int32(8))
        if sms <= Int32(64):
            if cutlass.const_expr(self.k <= 2048 and self.n >= 8192):
                # Small-K wide-N: N-grouped coprime stripe keeps B L2-hot and avoids 48-SM/bank harmonics.
                cfg = Int32(0) - min(Int32(self.n // 128), Int32(5))
            elif cutlass.const_expr(self.k >= 8192 and self.n <= 4096):
                # Large-K narrow-N: 4-row M-stripe at small M, 8-col N-stripe at wide M (<=16 MiB on 24 MiB L2).
                if m_tiles > Int32(8):
                    cfg = Int32(0) - min(Int32(self.n // 128), Int32(8))
                else:
                    cfg = min(m_tiles, Int32(4))
            else:
                # Mid-K: 5-row M-stripe stays within L2 budget and coprime to 48 SMs.
                cfg = min(m_tiles, Int32(5))
        return cfg

    @cute.jit
    def _launch_p128_swizzled(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        swizzle_cfg: Int32, m_tiles_lim: Int32, task_limit: Int32,
        cut_row_tiles: Int32, m_split: Int32,
        sms: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.wide_prefill.prefill_128_swizzled(
            inputs, payload, scales, output, rows, rotation_id,
            swizzle_cfg, m_tiles_lim, task_limit, cut_row_tiles, m_split,
        ).launch(
            grid=(min(task_limit, min(sms, cta_limit)), 1, 1),
            block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
            min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def _launch_p128x96_swizzled(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        m_split: Int32, part_96_groups: Int32, n96_full: Int32, m_main: Int32,
        total_tasks: Int32, sms: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.wide_prefill.prefill_128x96_swizzled(
            inputs, payload, scales, output, rows, rotation_id,
            m_split, part_96_groups, n96_full, m_main, total_tasks,
        ).launch(
            grid=(min(total_tasks, min(sms, cta_limit)), 1, 1),
            block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
            min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def _launch_p64_swizzled(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        group_m: Int32, prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
        grid_tasks: Int32, sms: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.wide_prefill.prefill_64_swizzled(
            inputs, payload, scales, output, rows, rotation_id,
            group_m, prefix_128, m_main, swizzle_128,
        ).launch(
            grid=(min(grid_tasks, min(sms * Int32(2), cta_limit)), 1, 1),
            block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)

    @cute.jit
    def _generic_call(self, inputs: cute.Tensor, payload: cute.Tensor,
                 scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                 rows: Int32, rotation_id: Int32, cta_limit: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) and rotation_id < Int32(self.rotations) and cta_limit > Int32(0):
            if cutlass.const_expr(self.prefill_128_body and self.wide_prefill is not None):
                if rows > Int32(64):
                    sms = max(Int32(1), cta_limit // Int32(4))
                    m128 = (rows + Int32(127)) // Int32(128)
                    m_main = rows // Int32(128)
                    m64 = (rows + Int32(63)) // Int32(64)
                    n128 = Int32(self.n // 128)
                    n64 = Int32(self.n // 64)
                    tiles128 = m128 * n128
                    tiles64 = m64 * n64
                    wave_64 = m128 * n64
                    w_bits = self.k * self.n * self.bits
                    # mode: 0=p128 (+optional tail), 1=p128x64, 2=p64_only, 3=p128x96, 4=p64_splitk
                    # tail_mode (when mode==0): 0=none, 1=p64, 2=p128x64, 3=p128x96
                    mode = Int32(0)
                    tail_mode = Int32(0)
                    p128_mlim = m128
                    p128_tasks = tiles128
                    p128_sw = Int32(0)
                    p128_cut = Int32(-1)
                    p128_msplit = Int32(0)
                    p64_prefix = Int32(0)
                    p64_tasks = tiles64
                    p128x64_prefix = Int32(0)
                    p128x64_tasks = wave_64
                    p96_msplit = Int32(-1)
                    p96_part = Int32(0)
                    p96_nfull = Int32(0)
                    p96_mmain = m128
                    p96_tasks = Int32(0)
                    if rows < Int32(_PREFILL_MIN_ROWS):
                        use_splitk = Int32(0)
                        if cutlass.const_expr(self.splits > 1):
                            if tiles64 < sms:
                                use_splitk = Int32(1)
                            elif sms > Int32(64) and tiles64 <= sms * Int32(2):
                                sk_per_cta = (tiles64 * Int32(self.splits) + sms * Int32(2) - Int32(1)) // (sms * Int32(2))
                                if sk_per_cta < Int32(self.splits):
                                    use_splitk = Int32(1)
                        if use_splitk > Int32(0):
                            mode = Int32(4)
                        elif rows <= Int32(128):
                            if sms > Int32(64):
                                if tiles64 > sms * Int32(2):
                                    if cutlass.const_expr(self.n % 384 == 0) and Int32(self.n // 96) <= sms:
                                        mode = Int32(3)
                                    else:
                                        mode = Int32(0)
                                else:
                                    mode = Int32(2)
                            else:
                                if cutlass.const_expr(w_bits >= 12 * 1024 * 1024 * 8 and self.n >= 4096):
                                    mode = Int32(0)
                                elif cutlass.const_expr(w_bits >= 12 * 1024 * 1024 * 8) and n64 <= sms:
                                    mode = Int32(1)
                                else:
                                    mode = Int32(2)
                        else:
                            mode = Int32(2)
                    else:
                        if tiles64 <= sms and (
                            (sms > Int32(64) and cutlass.const_expr(w_bits <= 24 * 1024 * 1024 * 8))
                            or (sms <= Int32(64) and cutlass.const_expr(w_bits <= 6 * 1024 * 1024 * 8))
                        ):
                            # Narrow one-wave shapes fitting 1 CTA/SM of 64x64 double SM utilization.
                            mode = Int32(2)
                        elif wave_64 <= sms:
                            # One-wave rule: a problem fitting one wave of 128x64 tiles runs directly.
                            mode = Int32(1)
                        elif tiles128 < sms and tiles128 * Int32(10) <= sms * Int32(6) and tiles64 <= sms * Int32(2):
                            # Strongly underfilled 128x128 wave that fits in one 2-CTA/SM 64x64 wave.
                            mode = Int32(2)
                        elif cutlass.const_expr(self.n % 384 == 0) and tiles128 < sms and m128 * Int32(self.n // 96) <= sms:
                            # Underfilled 128x128 wave fitting cleanly in one 128x96 wave.
                            mode = Int32(3)
                        elif sms <= Int32(64) and cutlass.const_expr(w_bits <= 10 * 1024 * 1024 * 8):
                            # L2-resident small projections (<=10 MiB weights) on compact-SM parts run best on 128x64.
                            mode = Int32(1)
                        else:
                            mode = Int32(0)
                    if mode == Int32(0):
                        full_tiles = m_main * n128
                        prefix_128 = (full_tiles // sms) * sms
                        rem_full = full_tiles - prefix_128
                        m_tail64 = m64 - m_main * Int32(2)
                        has_tail_row = (rows > m_main * Int32(128)).to(Int32)
                        need_q = rem_full * Int32(4) + m_tail64 * n64
                        need_64 = rem_full * Int32(2) + has_tail_row * n64
                        w128 = (tiles128 + sms - Int32(1)) // sms
                        q_two = sms * Int32(2)
                        q_full = need_q // q_two
                        q_rem = need_q - q_full * q_two
                        if prefix_128 > Int32(0) and (rem_full > Int32(0) or has_tail_row > Int32(0)):
                            fw_cost = (prefix_128 // sms) * Int32(100)
                            if sms <= Int32(64):
                                if need_q <= sms and fw_cost + Int32(28 + 5 + 8) < w128 * Int32(100):
                                    tail_mode = Int32(1)
                                elif need_64 <= sms and fw_cost + Int32(52 + 5 + 8) < w128 * Int32(100):
                                    tail_mode = Int32(2)
                                else:
                                    q_rem_c = Int32(54) if q_rem > sms else (Int32(28) if q_rem > Int32(0) else Int32(0))
                                    cost_sp = fw_cost + q_full * Int32(54) + q_rem_c + Int32(5)
                                    if need_q <= q_two and rem_full * Int32(2) <= sms and cost_sp + Int32(10) < w128 * Int32(100):
                                        tail_mode = Int32(1)
                            else:
                                if need_q <= sms and fw_cost + Int32(42 + 6 + 8) < w128 * Int32(100):
                                    tail_mode = Int32(1)
                                elif need_64 <= sms and fw_cost + Int32(54 + 6 + 8) < w128 * Int32(100):
                                    tail_mode = Int32(2)
                                else:
                                    picked_96 = Int32(0)
                                    if cutlass.const_expr(self.n >= 384):
                                        g_per_row = Int32(self.n // 384)
                                        max_groups = m_main * g_per_row
                                        need_groups = (rem_full + Int32(2)) // Int32(3)
                                        t128_96 = full_tiles - need_groups * Int32(3)
                                        n96_full = need_groups * Int32(4)
                                        need_96 = n96_full + has_tail_row * Int32((self.n + 95) // 96)
                                        w128_96 = (t128_96 + sms - Int32(1)) // sms
                                        if (
                                            need_groups <= max_groups
                                            and need_96 <= sms
                                            and t128_96 <= prefix_128
                                            and w128_96 * Int32(100) + Int32(76 + 6 + 8) < w128 * Int32(100)
                                        ):
                                            picked_96 = Int32(1)
                                            tail_mode = Int32(3)
                                            p128_tasks = t128_96
                                            p128_mlim = m_main
                                            if need_groups > Int32(0):
                                                full_96_rows = need_groups // g_per_row
                                                part_96_groups = need_groups - full_96_rows * g_per_row
                                                m_split = m_main - Int32(1) - full_96_rows
                                                p128_cut = m_split * n128 + n128 - part_96_groups * Int32(3)
                                                p128_msplit = m_split
                                                p96_msplit = m_split
                                                p96_part = part_96_groups
                                            else:
                                                p128_cut = Int32(-1)
                                                p96_msplit = m_main
                                                p96_part = Int32(0)
                                            p96_nfull = n96_full
                                            p96_mmain = m_main
                                            p96_tasks = need_96
                                    if picked_96 == Int32(0):
                                        q_rem_c = Int32(72) if q_rem > sms else (Int32(42) if q_rem > Int32(0) else Int32(0))
                                        cost_sp = fw_cost + q_full * Int32(72) + q_rem_c + Int32(6)
                                        if cost_sp + Int32(8) < w128 * Int32(100):
                                            tail_mode = Int32(1)
                        if tail_mode == Int32(1):
                            p128_mlim = m_main
                            p128_tasks = prefix_128
                            p64_prefix = prefix_128
                            p64_tasks = need_q
                        elif tail_mode == Int32(2):
                            p128_mlim = m_main
                            p128_tasks = prefix_128
                            p128x64_prefix = prefix_128
                            p128x64_tasks = need_64
                        p128_sw = self._swizzle_128_cfg(p128_mlim, sms)
                        if p128_tasks > Int32(0):
                            self._launch_p128_swizzled(
                                inputs, payload, scales, output, rows, rotation_id,
                                p128_sw, p128_mlim, p128_tasks, p128_cut, p128_msplit,
                                sms, cta_limit, stream,
                            )
                    elif mode == Int32(3):
                        if cutlass.const_expr(self.n % 384 == 0):
                            p96_msplit = Int32(-1)
                            p96_part = Int32(0)
                            p96_nfull = m128 * Int32(self.n // 96)
                            p96_mmain = m128
                            p96_tasks = p96_nfull
                    elif mode == Int32(4):
                        if cutlass.const_expr(self.splits > 1):
                            gm64 = min(m64, Int32(8))
                            self.wide_prefill.prefill_64_splitk(
                                inputs, payload, scales, partial, rows, rotation_id, gm64,
                            ).launch(
                                grid=(min(tiles64 * Int32(self.splits), min(sms * Int32(2), cta_limit)), 1, 1),
                                block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)
                            r_blocks = Int32(self.n // 512) if cutlass.const_expr(self.n % 512 == 0) else Int32(self.n // 128)
                            self.reduce_gemini(partial, output, rows).launch(
                                grid=(min(rows * r_blocks, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)
                    if mode == Int32(1) or tail_mode == Int32(2):
                        self._launch_multiply_prefill(
                            inputs, payload, scales, output, rows, rotation_id,
                            p128x64_prefix, m_main, p128_sw, p128x64_tasks, cta_limit, stream,
                        )
                    if cutlass.const_expr(self.n >= 384):
                        if mode == Int32(3) or tail_mode == Int32(3):
                            self._launch_p128x96_swizzled(
                                inputs, payload, scales, output, rows, rotation_id,
                                p96_msplit, p96_part, p96_nfull, p96_mmain,
                                p96_tasks, sms, cta_limit, stream,
                            )
                    if mode == Int32(2) or tail_mode == Int32(1):
                        gm64 = min(m64, Int32(8))
                        self._launch_p64_swizzled(
                            inputs, payload, scales, output, rows, rotation_id,
                            gm64, p64_prefix, m_main, p128_sw,
                            p64_tasks, sms, cta_limit, stream,
                        )
                else:
                    self._decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.max_rows >= _PREFILL_MIN_ROWS):
                if rows >= Int32(_PREFILL_MIN_ROWS):
                    if cutlass.const_expr(
                        self.bits == 8 and not self.e4m3
                        and (self.compact_head_shard or self.k * self.n * self.bits > 256 * 1024 * 1024 * 8)
                        and self.n % 128 == 0
                    ):
                        prefill_tiles_128 = ((rows + Int32(127)) // Int32(128)) * Int32(self.n // 128)
                        self.multiply_prefill_128(inputs, payload, scales, output, rows, rotation_id).launch(
                            grid=(min(prefill_tiles_128, max(Int32(1), cta_limit // Int32(4))), 1, 1),
                            block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
                            min_blocks_per_mp=1, stream=stream)
                    else:
                        prefill_tiles = ((rows + Int32(_PREFILL_BM - 1)) // Int32(_PREFILL_BM)) * Int32(self.n // _PREFILL_BN)
                        self._launch_multiply_prefill(
                            inputs, payload, scales, output, rows, rotation_id,
                            Int32(0), Int32(0), Int32(0), prefill_tiles, cta_limit, stream)
                else:
                    self._decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                self._decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def call_static_prefill(self, inputs: cute.Tensor, payload: cute.Tensor,
                            scales: cute.Tensor, output: cute.Tensor,
                            rows: Int32, rotation_id: Int32, cta_limit: Int32,
                            stream: cuda.CUstream):
        # A single 128x64 K128-fold arithmetic path for every admitted row.
        # Grid size, masks, and tile ownership may vary; the K fold never does.
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id == Int32(0) and cta_limit > Int32(0):
            tiles = ((rows + Int32(_PREFILL_BM - 1)) // Int32(_PREFILL_BM)) * Int32(self.n // _PREFILL_BN)
            # Zero prefix selects the complete unsplit 128x64 grid at every row count.
            self._launch_multiply_prefill(
                inputs, payload, scales, output, rows, rotation_id,
                Int32(0), Int32(0), Int32(0), tiles, cta_limit, stream,
            )

    @cute.jit
    def _decode(self, inputs: cute.Tensor, payload: cute.Tensor,
                scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.compact_head):
            if rows <= Int32(16):
                # Shard width affects grid and addressing, not the K fold.
                if cutlass.const_expr(self.compact_head_shard and self.bits == 6):
                    self._legacy(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                elif cutlass.const_expr(self.compact_head_shard and self.bits == 8):
                    self._launch_k8_mult(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                elif cutlass.const_expr(self.bits == 8):
                    self._decode_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                else:
                    self._decode_k6(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(32):
                self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 2)
            elif rows <= Int32(48):
                self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 3)
            elif rows <= Int32(64):
                if cutlass.const_expr(self.bits == 6):
                    if rows <= Int32(56):
                        self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 4, True)
                    else:
                        self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 4)
                else:
                    self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 4)
            elif rows <= Int32(80):
                self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 5)
            elif rows <= Int32(96):
                self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 6)
            elif rows <= Int32(112):
                self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 7)
            elif rows <= Int32(128):
                self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 8)
            else:
                self._launch_head_tile(inputs, payload, scales, output, rows, rotation_id, cta_limit, stream, 9)
        elif cutlass.const_expr(self.glmf_k8 is not None):
            if rows <= Int32(64):
                if cutlass.const_expr(self.glmf_k8.stock_narrow):
                    if rows <= Int32(8):
                        self._decode_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                    else:
                        self.glmf_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream)
                else:
                    self.glmf_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream)
            else:
                self._decode_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        elif cutlass.const_expr(self.sm120_decode is not None):
            if cutlass.const_expr(self.max_rows <= 64 or self.wide_prefill is not None):
                self.sm120_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(64):
                self.sm120_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.bits == 8 and not self.e4m3):
                self._decode_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.bits == 6):
                self._decode_k6(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                self._decode_existing(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        elif cutlass.const_expr(self.bits == 8 and not self.e4m3):
            self._decode_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        elif cutlass.const_expr(self.bits == 6):
            self._decode_k6(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        elif cutlass.const_expr(self.bits == 4 and self.e4m3 and not self.input_bf16):
            # Same-session overlap: folded short-K wins <=16; Gemini wins the rest.
            if cutlass.const_expr(self.splits <= 2):
                if rows <= Int32(_FOLDED_DECODE_ROWS):
                    self.multiply_folded(inputs, payload, scales, output, rows, rotation_id, live_rows_ptr).launch(
                        grid=(min(Int32(self.n // 32), cta_limit), 1, 1),
                        block=(32 * self.splits, 1, 1), min_blocks_per_mp=1, stream=stream)
                else:
                    self._gemini_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                self._gemini_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        else:
            self._decode_existing(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def _gemini_decode(self, inputs: cute.Tensor, payload: cute.Tensor,
                       scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                       rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        tiles = Int32(self.n // 128 * self.splits)
        if rows <= Int32(_GEMINI_NARROW_ROWS):
            self.multiply_narrow(inputs, payload, scales, partial, rows, rotation_id, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(128, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        elif rows <= Int32(16):
            self.multiply_gemini(inputs, payload, scales, partial, rows, rotation_id, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(128, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        elif rows <= Int32(32):
            self.multiply_wide_gemini(inputs, payload, scales, partial, rows, rotation_id, 2, 8, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(128, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        elif rows <= Int32(48):
            self.multiply_wide_gemini(inputs, payload, scales, partial, rows, rotation_id, 3, 4, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(128, 1, 1),
                min_blocks_per_mp=2, stream=stream)
        else:
            self.multiply_wide_gemini(inputs, payload, scales, partial, rows, rotation_id, 4, 4, live_rows_ptr).launch(
                grid=(min(((rows + Int32(63)) // Int32(64)) * tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=2, stream=stream)
        r_blocks = Int32(self.n // 512) if cutlass.const_expr(self.n % 512 == 0) else Int32(self.n // 128)
        self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
            grid=(min(rows * r_blocks, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def reduce_gemini(self, partial: cute.Tensor, output: cute.Tensor, rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.n % 512 == 0):
            n_blocks = Int32(self.n // 512)
            p_ptr = partial.iterator.toint()
            o_ptr = output.iterator.toint()
            while task < rows * n_blocks:
                row = task // n_blocks
                col = (task % n_blocks) * Int32(512) + Int32(tid) * Int32(4)
                t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
                for split in cutlass.range_constexpr(self.splits):
                    v0, v1, v2, v3 = ld_global_nc_v4_u32(row_base + Int64(split * self.n * 4))
                    t0 = t0 + u32_as_f32(v0)
                    t1 = t1 + u32_as_f32(v1)
                    t2 = t2 + u32_as_f32(v2)
                    t3 = t3 + u32_as_f32(v3)
                out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
                st_global_v4_f32(out_addr, t0, t1, t2, t3)
                task += step
        else:
            n_blocks = Int32(self.n // 128)
            p_ptr = partial.iterator.toint()
            o_ptr = output.iterator.toint()
            while task < rows * n_blocks:
                row = task // n_blocks
                if Int32(tid) < Int32(32):
                    col = (task % n_blocks) * Int32(128) + Int32(tid) * Int32(4)
                    t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
                    for split in cutlass.range_constexpr(self.splits):
                        v0, v1, v2, v3 = ld_global_nc_v4_u32(row_base + Int64(split * self.n * 4))
                        t0 = t0 + u32_as_f32(v0)
                        t1 = t1 + u32_as_f32(v1)
                        t2 = t2 + u32_as_f32(v2)
                        t3 = t3 + u32_as_f32(v3)
                    out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
                    st_global_v4_f32(out_addr, t0, t1, t2, t3)
                task += step

    @cute.kernel
    def reduce_nc_128(self, partial: cute.Tensor, output: cute.Tensor, rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        n_blocks = Int32(self.n // 128)
        p_ptr = partial.iterator.toint()
        while task < rows * n_blocks:
            row = task // n_blocks
            col = (task % n_blocks) * Int32(128) + Int32(tid)
            total = Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
            for split in cutlass.range_constexpr(self.splits):
                total = total + u32_as_f32(ld_global_nc_u32_offset(row_base, split * self.n * 4))
            output[row.to(Int64) * Int64(self.n) + col.to(Int64)] = total
            task += step


    @cute.jit
    def _decode_existing(self, inputs: cute.Tensor, payload: cute.Tensor,
                         scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                         rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.bits == 4 and self.e4m3 and self.splits <= 16):
            if rows <= Int32(_FOLDED_DECODE_ROWS):
                if cutlass.const_expr(self.splits <= 2):
                    self.multiply_folded(inputs, payload, scales, output, rows, rotation_id, live_rows_ptr).launch(
                        grid=(min(Int32(self.n // 32), cta_limit), 1, 1),
                        block=(32 * self.splits, 1, 1), min_blocks_per_mp=1, stream=stream)
                else:
                    self._legacy(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif rows > Int32(48) and rows <= Int32(64):
                self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 4, 4, live_rows_ptr).launch(
                    grid=(min(Int32(self.n // 128 * self.splits), cta_limit), 1, 1),
                    block=(128, 1, 1), min_blocks_per_mp=1, stream=stream)
                self.reduce(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)
            else:
                self._legacy(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        else:
            self._legacy(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def _legacy(self, inputs: cute.Tensor, payload: cute.Tensor,
                scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        tiles = Int32(self.n // 128 * self.splits)
        if cutlass.const_expr(self.bits < 5):
            live_fitq = self.fitq is not None and live_rows_ptr is not None and self.max_rows > LIVE_DECODE_MAX_ROWS
            self.multiply(inputs, payload, scales, partial, rows, rotation_id, False, live_rows_ptr).launch(
                grid=(min(((rows + Int32(15)) // Int32(16)) * tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=2 if live_fitq else self.min_blocks_per_mp, stream=stream)
        elif rows <= Int32(16 if self.compact_head_shard else self.decode_rows):
            self.multiply(inputs, payload, scales, partial, rows, rotation_id, False, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        elif rows <= Int32(32):
            self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 2, 8, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        elif rows <= Int32(48):
            self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 3, 8, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        else:
            self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 4, 4, live_rows_ptr).launch(
                grid=(min(((rows + Int32(63)) // Int32(64)) * tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        self.reduce(partial, output, rows, live_rows_ptr).launch(
            grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
            block=(128, 1, 1), stream=stream)

    @cute.kernel
    def multiply_narrow(self, inputs: cute.Tensor, payload: cute.Tensor,
                        scales: cute.Tensor, partial: cute.Tensor,
                        rows: Int32, rotation_id: Int32, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        lane, warp = Int32(tid) & Int32(31), Int32(tid) >> Int32(5)
        x = inputs[rotation_id]
        row0 = lane >> Int32(2)
        r0c = min(row0, rows - Int32(1))
        x_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)
        w_base_ptr = payload.iterator.toint() + (lane.to(Int64) * Int64(4) if cutlass.const_expr(self.bits == 4) else Int64(0))
        policy = weight_stream_policy(Int32(1))
        tiles = Int32(self.n // 128 * self.splits)
        while task < tiles:
            split = task % Int32(self.splits)
            nb = task // Int32(self.splits)
            total = cute.make_rmem_tensor((4, 2), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((4, 2), Float32)
                    acc.fill(Float32(0.0))
                    x0_kb = x_row + kb.to(Int64) * Int64(256)
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + warp * Int32(2)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + warp * Int32(2)
                    w_kb = w_base_ptr + tile_kb.to(Int64) * Int64(32 * self.bits)
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_global_nc_u32(x0_kb + Int64(k16 * 32))
                        a2 = ld_global_nc_u32(x0_kb + Int64(k16 * 32 + 16))
                        for n16 in cutlass.range_constexpr(2):
                            w_addr = w_kb + Int64((k16 * 8 + n16) * (32 * self.bits))
                            b0, b1, b2, b3 = decode_tile_from_base(
                                w_addr, lane, self.bits, self.e4m3, self.mul1, policy, self.bits == 4)
                            d0, d1, _, _ = f16_mma_m16n8k16_f32(
                                acc[2*n16, 0], acc[2*n16, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1)
                            acc[2*n16, 0], acc[2*n16, 1] = d0, d1
                            d0, d1, _, _ = f16_mma_m16n8k16_f32(
                                acc[2*n16+1, 0], acc[2*n16+1, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b2, b3)
                            acc[2*n16+1, 0], acc[2*n16+1, 1] = d0, d1
                    scale = _side_value(scales.iterator.toint(), kb)
                    for n in cutlass.range_constexpr(4):
                        for v in cutlass.range_constexpr(2):
                            total[n, v] = total[n, v] + acc[n, v] * scale
            if row0 < rows:
                col_base = nb * Int32(128) + warp * Int32(32) + (lane & Int32(3)) * Int32(2)
                p_row = partial.iterator.toint() + ((row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                for n in cutlass.range_constexpr(4):
                    st_global_v2_f32(p_row + Int64(n * 32), total[n, 0], total[n, 1])
            task += step

    @cute.kernel
    def multiply_gemini(self, inputs: cute.Tensor, payload: cute.Tensor,
                 scales: cute.Tensor, partial: cute.Tensor,
                 rows: Int32, rotation_id: Int32, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        lane, warp = Int32(tid) & Int32(31), Int32(tid) >> Int32(5)
        x = inputs[rotation_id]
        w_base_ptr = payload.iterator.toint() + (lane.to(Int64) * Int64(4) if cutlass.const_expr(self.bits == 4) else Int64(0))
        while task < ((rows + Int32(15)) // Int32(16)) * Int32(self.n // 128 * self.splits):
            split = task % Int32(self.splits)
            nb = (task // Int32(self.splits)) % Int32(self.n // 128)
            group = task // Int32(self.splits * (self.n // 128))
            # Each 16-row group re-reads the weights; the last one evicts them first.
            policy = weight_stream_policy((group + Int32(1) == (rows + Int32(15)) // Int32(16)).to(Int32))
            row0 = group * Int32(16) + lane // Int32(4)
            row1 = row0 + Int32(8)
            r0c = min(row0, rows - Int32(1))
            r1c = min(row1, rows - Int32(1))
            x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)
            x1_row = x + (r1c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)
            has_r1 = row1 < rows
            total = cute.make_rmem_tensor((4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((4, 4), Float32)
                    acc.fill(Float32(0.0))
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    x1_kb = x1_row + kb.to(Int64) * Int64(256)
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + warp * Int32(2)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + warp * Int32(2)
                    w_kb = w_base_ptr + tile_kb.to(Int64) * Int64(32 * self.bits)
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_global_nc_u32(x0_kb + Int64(k16 * 32))
                        a2 = ld_global_nc_u32(x0_kb + Int64(k16 * 32 + 16))
                        a1, a3 = Uint32(0), Uint32(0)
                        if has_r1:
                            a1 = ld_global_nc_u32(x1_kb + Int64(k16 * 32))
                            a3 = ld_global_nc_u32(x1_kb + Int64(k16 * 32 + 16))
                        for n16 in cutlass.range_constexpr(2):
                            w_addr = w_kb + Int64((k16 * 8 + n16) * (32 * self.bits))
                            b0, b1, b2, b3 = decode_tile_from_base(
                                w_addr, lane, self.bits, self.e4m3, self.mul1, policy, self.bits == 4)
                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3],
                                a0, a1, a2, a3, b0, b1)
                            acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3],
                                a0, a1, a2, a3, b2, b3)
                            acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3] = d0, d1, d2, d3
                    scale = _side_value(scales.iterator.toint(), kb)
                    for n in cutlass.range_constexpr(4):
                        for v in cutlass.range_constexpr(4):
                            total[n, v] = total[n, v] + acc[n, v] * scale
            for n in cutlass.range_constexpr(4):
                col = nb * Int32(128) + warp * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                base = partial.iterator.toint() + ((row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)) * Int64(4)
                if row0 < rows:
                    st_global_v2_f32(base, total[n, 0], total[n, 1])
                if row1 < rows:
                    st_global_v2_f32(base + Int64(8 * self.splits * self.n * 4), total[n, 2], total[n, 3])
            task += step

    @cute.kernel
    def multiply_wide_gemini(self, inputs: cute.Tensor, payload: cute.Tensor,
                      scales: cute.Tensor, partial: cute.Tensor,
                      rows: Int32, rotation_id: Int32,
                      active: cutlass.Constexpr, unroll_k16: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)
        x = inputs[rotation_id]
        M = 16 * active
        M_PAD = M + 1
        tiles = Int32(self.n // 128 * self.splits)
        limit = tiles if cutlass.const_expr(active < 4) else ((rows + Int32(M - 1)) // Int32(M)) * tiles
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(active))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)
        w_base_ptr = payload.iterator.toint() + (lane.to(Int64) * Int64(4) if cutlass.const_expr(self.bits == 4) else Int64(0))
        while task < limit:
            split = task % Int32(self.splits)
            nb = (task // Int32(self.splits)) % Int32(self.n // 128)
            group = Int32(0) if cutlass.const_expr(active < 4) else task // tiles
            # One pass over the weights below 49 rows; else the last 64-row group evicts.
            last_reader = Int32(1)
            if cutlass.const_expr(active == 4):
                last_reader = (group + Int32(1) == (rows + Int32(M - 1)) // Int32(M)).to(Int32)
            policy = weight_stream_policy(last_reader)
            row_base = (lane >> Int32(2)) if cutlass.const_expr(active < 4) else group * Int32(M) + (lane >> Int32(2))
            total = cute.make_rmem_tensor((active, 4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    k_col = (kb * Int32(128) + c * Int32(8)).to(Int64)
                    for s in cutlass.range_constexpr(2 * active):
                        row = r_grp + Int32(s * 8) if cutlass.const_expr(active < 4) else group * Int32(M) + r_grp + Int32(s * 8)
                        row_c = row if cutlass.const_expr(active in (2, 3) and s < 2 * (active - 1)) else min(row, rows - Int32(1))
                        v0, v1, v2, v3 = ld_global_nc_v4_u32(
                            x + (row_c.to(Int64) * Int64(self.k) + k_col) * Int64(2))
                        st_shared_v4_u32(sx_store + Int32(s * 8 * 16), v0, v1, v2, v3)
                    cute.arch.sync_threads()
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + warp * Int32(2)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + warp * Int32(2)
                    w_kb = w_base_ptr + tile_kb.to(Int64) * Int64(32 * self.bits)
                    if cutlass.const_expr(active <= 2):
                        acc = cute.make_rmem_tensor((active, 4, 4), Float32)
                        acc.fill(Float32(0.0))
                        for k16 in cutlass.range_constexpr(8):
                            a = cute.make_rmem_tensor((active, 4), Uint32)
                            for mb in cutlass.range_constexpr(active):
                                a[mb, 0] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                a[mb, 1] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                a[mb, 2] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                a[mb, 3] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                            for n16 in cutlass.range_constexpr(2):
                                w_addr = w_kb + Int64((k16 * 8 + n16) * (32 * self.bits))
                                b0, b1, b2, b3 = decode_tile_from_base(
                                    w_addr, lane, self.bits, self.e4m3, self.mul1, policy, self.bits == 4)
                                for mb in cutlass.range_constexpr(active):
                                    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                        acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3],
                                        a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b0, b1)
                                    acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                        acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3],
                                        a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b2, b3)
                                    acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3] = d0, d1, d2, d3
                        scale = _side_value(scales.iterator.toint(), kb)
                        for mb in cutlass.range_constexpr(active):
                            for n in cutlass.range_constexpr(4):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, n, v] = total[mb, n, v] + acc[mb, n, v] * scale
                    else:
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n16 in cutlass.range_constexpr(2):
                            acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                            acc.fill(Float32(0.0))
                            if cutlass.const_expr(unroll_k16 == 8):
                                for k16 in cutlass.range_constexpr(8):
                                    w_addr = w_kb + Int64((k16 * 8 + n16) * (32 * self.bits))
                                    b0, b1, b2, b3 = decode_tile_from_base(
                                        w_addr, lane, self.bits, self.e4m3, self.mul1, policy, self.bits == 4)
                                    for mb in cutlass.range_constexpr(active):
                                        a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                        a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                        a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                        a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                        d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1)
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3)
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            else:
                                for ko in cutlass.range(8 // unroll_k16, unroll=1):
                                    sx_k = sx_read + ko * Int32(2 * unroll_k16 * M_PAD * 16)
                                    w_ko = w_kb + ko.to(Int64) * Int64(unroll_k16 * 8 * (32 * self.bits))
                                    for ki in cutlass.range_constexpr(unroll_k16):
                                        w_addr = w_ko + Int64((ki * 8 + n16) * (32 * self.bits))
                                        b0, b1, b2, b3 = decode_tile_from_base(
                                            w_addr, lane, self.bits, self.e4m3, self.mul1, policy, self.bits == 4)
                                        for mb in cutlass.range_constexpr(active):
                                            a0 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16) * 16))
                                            a1 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16 + 8) * 16))
                                            a2 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16) * 16))
                                            a3 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16 + 8) * 16))
                                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                                acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                                a0, a1, a2, a3, b0, b1)
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                                acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                                a0, a1, a2, a3, b2, b3)
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            for mb in cutlass.range_constexpr(active):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, 2 * n16, v] = total[mb, 2 * n16, v] + acc[mb, 0, v] * scale
                                    total[mb, 2 * n16 + 1, v] = total[mb, 2 * n16 + 1, v] + acc[mb, 1, v] * scale
                    cute.arch.sync_threads()
            for mb in cutlass.range_constexpr(active):
                row0 = row_base + Int32(mb * 16)
                row1 = row0 + Int32(8)
                for n in cutlass.range_constexpr(4):
                    col = nb * Int32(128) + warp * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                    base = partial.iterator.toint() + ((row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)) * Int64(4)
                    t0, t1, t2, t3 = total[mb, n, 0], total[mb, n, 1], total[mb, n, 2], total[mb, n, 3]
                    if cutlass.const_expr(active < 4 and mb < active - 1 and live_rows_ptr is None):
                        st_global_v2_f32(base, t0, t1)
                        st_global_v2_f32(base + Int64(8 * self.splits * self.n * 4), t2, t3)
                    else:
                        if row0 < rows:
                            st_global_v2_f32(base, t0, t1)
                        if row1 < rows:
                            st_global_v2_f32(base + Int64(8 * self.splits * self.n * 4), t2, t3)
            task += step

    def _fold_storage(self):
        class Storage:
            pass
        Storage.__annotations__ = {
            "fold": cute.struct.Align[cute.struct.MemRange[Float32, self.splits * 512], 16],
        }
        return cute.struct(Storage)

    @cute.kernel
    def multiply_folded(self, inputs: cute.Tensor, payload: cute.Tensor,
                        scales: cute.Tensor, output: cute.Tensor,
                        rows: Int32, rotation_id: Int32, live_rows_ptr: cute.Pointer | None = None):
        """Warp per original K split; preserve its fold order inside one CTA."""
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        lane, split = Int32(tid) & Int32(31), Int32(tid) >> Int32(5)
        storage = cutlass_utils.SmemAllocator().allocate(self._fold_storage())
        fold = shared_ptr_to_u32(storage.fold.data_ptr())
        x = inputs[rotation_id]
        while task < ((rows + Int32(15)) // Int32(16)) * Int32(self.n // 32):
            nb = task % Int32(self.n // 32)
            group = task // Int32(self.n // 32)
            policy = weight_stream_policy((group + Int32(1) == (rows + Int32(15)) // Int32(16)).to(Int32))
            row0 = group * Int32(16) + lane // Int32(4)
            row1 = row0 + Int32(8)
            total = cute.make_rmem_tensor((4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((4, 4), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        k = kb * Int32(128) + Int32(k16 * 16) + (lane & Int32(3)) * Int32(2)
                        a0, a1, a2, a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if row0 < rows:
                            addr = x + (row0.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a0, a2 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        if row1 < rows:
                            addr = x + (row1.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a1, a3 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        for n16 in cutlass.range_constexpr(2):
                            tile = (nb // Int32(4)) * Int32(self.k // 16 * 8) + (kb * Int32(8) + Int32(k16)) * Int32(8) + (nb % Int32(4)) * Int32(2) + Int32(n16)
                            if cutlass.const_expr(self.input_units):
                                tile = kb * Int32(self.n // 16 * 8) + (nb // Int32(4)) * Int32(64) + Int32(k16 * 8) + (nb % Int32(4)) * Int32(2) + Int32(n16)
                            b0, b1, b2, b3 = decode_tile(payload.iterator.toint(), tile, lane, self.bits, self.e4m3, self.mul1, policy)
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3],
                                a0, a1, a2, a3, b0, b1)
                            acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3],
                                a0, a1, a2, a3, b2, b3)
                            acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3] = d0, d1, d2, d3
                    scale = _side_value(scales.iterator.toint(), kb)
                    for n in cutlass.range_constexpr(4):
                        for v in cutlass.range_constexpr(4):
                            total[n, v] = total[n, v] + acc[n, v] * scale
            for n in cutlass.range_constexpr(4):
                for v in cutlass.range_constexpr(4):
                    st_shared_f32(fold + (split * Int32(512) + Int32(n*128+v*32) + lane) * Int32(4), total[n,v])
            cute.arch.sync_threads()
            if split == Int32(0):
                for n in cutlass.range_constexpr(4):
                    result = cute.make_rmem_tensor((4,), Float32)
                    result.fill(Float32(0.0))
                    for sp in cutlass.range_constexpr(self.splits):
                        for v in cutlass.range_constexpr(4):
                            result[v] += ld_shared_f32(fold + (Int32(sp*512+n*128+v*32) + lane) * Int32(4))
                    col = nb * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                    if row0 < rows:
                        base = row0.to(Int64) * Int64(self.n) + col.to(Int64)
                        output[base], output[base+Int64(1)] = result[0], result[1]
                    if row1 < rows:
                        base = row1.to(Int64) * Int64(self.n) + col.to(Int64)
                        output[base], output[base+Int64(1)] = result[2], result[3]
            cute.arch.sync_threads()
            task += step

    @cute.kernel
    def multiply_k6_folded(self, inputs: cute.Tensor, payload: cute.Tensor,
                        scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                        rows: Int32, rotation_id: Int32, live_rows_ptr: cute.Pointer | None = None):
        """Keep original split partials, then fold them in-CTA in split order.

        Each warp owns one K split. One K128 block's payload and activation
        words are prefetched before any of that block decodes, so the eight
        K16 decodes overlap a single payload latency instead of serializing
        eight dependent loads.
        """
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        lane, split = Int32(tid) & Int32(31), Int32(tid) >> Int32(5)
        storage = cutlass_utils.SmemAllocator().allocate(self._fold_storage())
        fold = shared_ptr_to_u32(storage.fold.data_ptr())
        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        scales_ptr = scales.iterator.toint()
        # The pair-ring geometry depends only on the lane. Hoisting it keeps the
        # per-block prefetch a pure address add.
        i0, i2, shift, delta = trellis256_lane_geom_bits(lane, 0, 8, 6)
        i1 = i0 + Int32(1)
        i1 -= Int32(48) * (i1 >= Int32(48)).to(Int32)
        i0_off = i0.to(Int64) * Int64(4)
        i1_off = i1.to(Int64) * Int64(4)
        while task < ((rows + Int32(15)) // Int32(16)) * Int32(self.n // 16):
            nb = task % Int32(self.n // 16)
            group = task // Int32(self.n // 16)
            policy = weight_stream_policy((group + Int32(1) == (rows + Int32(15)) // Int32(16)).to(Int32))
            row0 = group * Int32(16) + lane // Int32(4)
            row1 = row0 + Int32(8)
            # Dead rows clamp to the last live row; their fragment registers
            # feed only the accumulators the stores skip.
            r0c = min(row0, rows - Int32(1))
            r1c = min(row1, rows - Int32(1))
            x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)
            x1_row = x + (r1c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)
            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    # One K128 block's payload and activation words are
                    # independent: issue the block's sixteen payload words and
                    # both activation fragments before decoding any of them so
                    # the decodes pipeline over one payload latency instead of
                    # paying that latency once per K16.
                    tile_kb = (nb // Int32(8)) * Int32(self.k // 16 * 8) + (kb * Int32(8)) * Int32(8) + (nb % Int32(8))
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + (nb // Int32(8)) * Int32(64) + (nb % Int32(8))
                    w_kb = payload_ptr + tile_kb.to(Int64) * Int64(192)
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    x1_kb = x1_row + kb.to(Int64) * Int64(256)
                    a0_buf = cute.make_rmem_tensor((8,), Uint32)
                    a1_buf = cute.make_rmem_tensor((8,), Uint32)
                    a2_buf = cute.make_rmem_tensor((8,), Uint32)
                    a3_buf = cute.make_rmem_tensor((8,), Uint32)
                    w0_buf = cute.make_rmem_tensor((8,), Uint32)
                    w1_buf = cute.make_rmem_tensor((8,), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        w_addr = w_kb + Int64(k16 * 1536)
                        w0_buf[k16] = _load_word(w_addr + i0_off, policy)
                        w1_buf[k16] = _load_word(w_addr + i1_off, policy)
                        a0_buf[k16] = ld_global_nc_u32(x0_kb + Int64(k16 * 32))
                        a2_buf[k16] = ld_global_nc_u32(x0_kb + Int64(k16 * 32 + 16))
                        a1_buf[k16] = ld_global_nc_u32(x1_kb + Int64(k16 * 32))
                        a3_buf[k16] = ld_global_nc_u32(x1_kb + Int64(k16 * 32 + 16))
                    acc = cute.make_rmem_tensor((2, 4), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        b0, b1, b2, b3 = _decode_k6_pair_words(
                            w0_buf[k16], w1_buf[k16], lane, shift, delta,
                            self.e4m3, self.mul1)
                        d0, d1, d2, d3 = self.mma(
                            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                            a0_buf[k16], a1_buf[k16], a2_buf[k16], a3_buf[k16], b0, b1)
                        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = self.mma(
                            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                            a0_buf[k16], a1_buf[k16], a2_buf[k16], a3_buf[k16], b2, b3)
                        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = d0, d1, d2, d3
                    scale = _side_value(scales_ptr, kb)
                    for n in cutlass.range_constexpr(2):
                        for v in cutlass.range_constexpr(4):
                            total[n, v] = total[n, v] + acc[n, v] * scale
            for n in cutlass.range_constexpr(2):
                for v in cutlass.range_constexpr(4):
                    st_shared_f32(fold + (split * Int32(512) + Int32(n*128+v*32) + lane) * Int32(4), total[n,v])
            for n in cutlass.range_constexpr(2):
                col = nb * Int32(16) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                base = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                if row0 < rows:
                    partial[base], partial[base+Int64(1)] = total[n, 0], total[n, 1]
                if row1 < rows:
                    base += Int64(8 * self.splits * self.n)
                    partial[base], partial[base+Int64(1)] = total[n, 2], total[n, 3]
            cute.arch.sync_threads()
            if split == Int32(0):
                for n in cutlass.range_constexpr(2):
                    result = cute.make_rmem_tensor((4,), Float32)
                    result.fill(Float32(0.0))
                    for sp in cutlass.range_constexpr(self.splits):
                        for v in cutlass.range_constexpr(4):
                            result[v] += ld_shared_f32(fold + (Int32(sp*512+n*128+v*32) + lane) * Int32(4))
                    col = nb * Int32(16) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                    if row0 < rows:
                        base = row0.to(Int64) * Int64(self.n) + col.to(Int64)
                        output[base], output[base+Int64(1)] = result[0], result[1]
                    if row1 < rows:
                        base = row1.to(Int64) * Int64(self.n) + col.to(Int64)
                        output[base], output[base+Int64(1)] = result[2], result[3]
            cute.arch.sync_threads()
            task += step

    @cute.kernel
    def multiply(self, inputs: cute.Tensor, payload: cute.Tensor,
                 scales: cute.Tensor, partial: cute.Tensor,
                 rows: Int32, rotation_id: Int32, use_k8_shfl: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        lane, warp = Int32(tid) & Int32(31), Int32(tid) >> Int32(5)
        x = inputs[rotation_id]
        while task < ((rows + Int32(15)) // Int32(16)) * Int32(self.n // 128 * self.splits):
            split = task % Int32(self.splits)
            nb = (task // Int32(self.splits)) % Int32(self.n // 128)
            group = task // Int32(self.splits * (self.n // 128))
            # Each 16-row group re-reads the weights; the last one evicts them first.
            policy = weight_stream_policy((group + Int32(1) == (rows + Int32(15)) // Int32(16)).to(Int32))
            row0 = group * Int32(16) + lane // Int32(4)
            row1 = row0 + Int32(8)
            total = cute.make_rmem_tensor((4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((4, 4), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        k = kb * Int32(128) + Int32(k16 * 16) + (lane & Int32(3)) * Int32(2)
                        a0, a1, a2, a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if row0 < rows:
                            addr = x + (row0.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a0, a2 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        if row1 < rows:
                            addr = x + (row1.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a1, a3 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        for n16 in cutlass.range_constexpr(2):
                            tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + Int32(k16)) * Int32(8) + warp * Int32(2) + Int32(n16)
                            if cutlass.const_expr(self.legacy_k16_n16):
                                tile = (kb * Int32(8) + Int32(k16)) * Int32(self.n // 16) + nb * Int32(8) + warp * Int32(2) + Int32(n16)
                            elif cutlass.const_expr(self.input_units):
                                tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + Int32(k16 * 8) + warp * Int32(2) + Int32(n16)
                            if cutlass.const_expr(self.bits == 8 and use_k8_shfl):
                                b0, b1, b2, b3 = decode_tile_k8(payload.iterator.toint(), tile, lane, self.e4m3, self.codec, policy)
                            else:
                                b0, b1, b2, b3 = decode_tile(payload.iterator.toint(), tile, lane, self.bits, self.e4m3, self.codec, policy)
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3],
                                a0, a1, a2, a3, b0, b1)
                            acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3],
                                a0, a1, a2, a3, b2, b3)
                            acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3] = d0, d1, d2, d3
                    scale = _side_value(scales.iterator.toint(), kb)
                    for n in cutlass.range_constexpr(4):
                        for v in cutlass.range_constexpr(4):
                            total[n, v] = total[n, v] + acc[n, v] * scale
            if cutlass.const_expr(self.fitq_quad):
                # FITQ 2.0 option C: n-half h column j is output 2j + h, so the lane's outputs of an n16 tile
                # are 4c .. 4c+3, stored as one quad (h0 v0, h1 v0, h0 v1, h1 v1) per row.
                for n16 in cutlass.range_constexpr(2):
                    col = nb * Int32(128) + warp * Int32(32) + Int32(n16 * 16) + (lane & Int32(3)) * Int32(4)
                    base = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                    p_addr = partial.iterator.toint() + base * Int64(4)
                    if row0 < rows:
                        st_global_v4_f32(p_addr, total[2 * n16, 0], total[2 * n16 + 1, 0],
                                         total[2 * n16, 1], total[2 * n16 + 1, 1])
                    if row1 < rows:
                        st_global_v4_f32(p_addr + Int64(8 * self.splits * self.n * 4), total[2 * n16, 2],
                                         total[2 * n16 + 1, 2], total[2 * n16, 3], total[2 * n16 + 1, 3])
            else:
                for n in cutlass.range_constexpr(4):
                    col = nb * Int32(128) + warp * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                    base = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                    if row0 < rows:
                        partial[base], partial[base + Int64(1)] = total[n, 0], total[n, 1]
                    if row1 < rows:
                        base += Int64(8 * self.splits * self.n)
                        partial[base], partial[base + Int64(1)] = total[n, 2], total[n, 3]
            task += step

    @cute.kernel
    def multiply_wide(self, inputs: cute.Tensor, payload: cute.Tensor,
                      scales: cute.Tensor, partial: cute.Tensor,
                      rows: Int32, rotation_id: Int32,
                      active: cutlass.Constexpr, unroll_k16: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None):
        # Stage padded rows of the bucket (in bounds, discarded) so the K loop
        # holds no live bound; stores re-read it.
        bucket_rows = rows
        rows = _kernel_rows(rows, live_rows_ptr)
        unroll_k16 = 4 if self.fitq in FITQ_PLANAR else unroll_k16
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)
        x = inputs[rotation_id]
        M = 16 * active
        M_PAD = M + 1
        tiles = Int32(self.n // 128 * self.splits)
        limit = tiles if cutlass.const_expr(active < 4) else ((rows + Int32(M - 1)) // Int32(M)) * tiles
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(active))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)
        while task < limit:
            split = task % Int32(self.splits)
            nb = (task // Int32(self.splits)) % Int32(self.n // 128)
            group = Int32(0) if cutlass.const_expr(active < 4) else task // tiles
            # One pass over the weights below 49 rows; else the last 64-row group evicts.
            last_reader = Int32(1)
            if cutlass.const_expr(active == 4):
                last_reader = (group + Int32(1) == (rows + Int32(M - 1)) // Int32(M)).to(Int32)
            policy = weight_stream_policy(last_reader)
            row_base = (lane >> Int32(2)) if cutlass.const_expr(active < 4) else group * Int32(M) + (lane >> Int32(2))
            total = cute.make_rmem_tensor((active, 4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    k_col = kb * Int32(128) + c * Int32(8)
                    for s in cutlass.range_constexpr(2 * active):
                        row = r_grp + Int32(s * 8) if cutlass.const_expr(active < 4) else group * Int32(M) + r_grp + Int32(s * 8)
                        v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if cutlass.const_expr(active in (2, 3) and s < 2 * (active - 1)):
                            v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2))
                        else:
                            if row < bucket_rows:
                                v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                    x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2))
                        st_shared_v4_u32(sx_store + Int32(s * 8 * 16), v0, v1, v2, v3)
                    cute.arch.sync_threads()
                    if cutlass.const_expr(active <= 2 and self.fitq not in FITQ_PLANAR):
                        acc = cute.make_rmem_tensor((active, 4, 4), Float32)
                        acc.fill(Float32(0.0))
                        for k16 in cutlass.range_constexpr(8):
                            a = cute.make_rmem_tensor((active, 4), Uint32)
                            for mb in cutlass.range_constexpr(active):
                                a[mb, 0] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                a[mb, 1] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                a[mb, 2] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                a[mb, 3] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                            for n16 in cutlass.range_constexpr(2):
                                tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + Int32(k16)) * Int32(8) + warp * Int32(2) + Int32(n16)
                                if cutlass.const_expr(self.input_units):
                                    tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + Int32(k16 * 8) + warp * Int32(2) + Int32(n16)
                                b0, b1, b2, b3 = decode_tile(payload.iterator.toint(), tile, lane, self.bits, self.e4m3, self.codec, policy)
                                for mb in cutlass.range_constexpr(active):
                                    d0, d1, d2, d3 = self.mma(
                                        acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3],
                                        a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b0, b1)
                                    acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = self.mma(
                                        acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3],
                                        a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b2, b3)
                                    acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3] = d0, d1, d2, d3
                        scale = _side_value(scales.iterator.toint(), kb)
                        for mb in cutlass.range_constexpr(active):
                            for n in cutlass.range_constexpr(4):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, n, v] = total[mb, n, v] + acc[mb, n, v] * scale
                    # GLM K8's stock fallback requests four K16s per iteration.
                    # Fully unrolling M48 here spills even at 255 registers.
                    elif cutlass.const_expr(active == 3 and self.fitq not in FITQ_PLANAR
                                            and not (self.glmf_k8 is not None and self.mul1)):
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n16 in cutlass.range_constexpr(2):
                            acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                            acc.fill(Float32(0.0))
                            for k16 in cutlass.range_constexpr(8):
                                tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + Int32(k16)) * Int32(8) + warp * Int32(2) + Int32(n16)
                                if cutlass.const_expr(self.input_units):
                                    tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + Int32(k16 * 8) + warp * Int32(2) + Int32(n16)
                                b0, b1, b2, b3 = decode_tile(payload.iterator.toint(), tile, lane, self.bits, self.e4m3, self.codec, policy)
                                for mb in cutlass.range_constexpr(active):
                                    a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                    a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                    a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                    a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                    d0, d1, d2, d3 = self.mma(
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                        a0, a1, a2, a3, b0, b1)
                                    acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = self.mma(
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                        a0, a1, a2, a3, b2, b3)
                                    acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            for mb in cutlass.range_constexpr(active):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, 2 * n16, v] = total[mb, 2 * n16, v] + acc[mb, 0, v] * scale
                                    total[mb, 2 * n16 + 1, v] = total[mb, 2 * n16 + 1, v] + acc[mb, 1, v] * scale
                    else:
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n16 in cutlass.range_constexpr(2):
                            acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                            acc.fill(Float32(0.0))
                            for ko in cutlass.range(8 // unroll_k16, unroll=1):
                                sx_k = sx_read + ko * Int32(2 * unroll_k16 * M_PAD * 16)
                                for ki in cutlass.range_constexpr(unroll_k16):
                                    k16 = ko * Int32(unroll_k16) + Int32(ki)
                                    tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + k16) * Int32(8) + warp * Int32(2) + Int32(n16)
                                    if cutlass.const_expr(self.input_units):
                                        tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + k16 * Int32(8) + warp * Int32(2) + Int32(n16)
                                    b0, b1, b2, b3 = decode_tile(payload.iterator.toint(), tile, lane, self.bits, self.e4m3, self.codec, policy)
                                    for mb in cutlass.range_constexpr(active):
                                        a0 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16) * 16))
                                        a1 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16 + 8) * 16))
                                        a2 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16) * 16))
                                        a3 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16 + 8) * 16))
                                        d0, d1, d2, d3 = self.mma(
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1)
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = self.mma(
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3)
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            for mb in cutlass.range_constexpr(active):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, 2 * n16, v] = total[mb, 2 * n16, v] + acc[mb, 0, v] * scale
                                    total[mb, 2 * n16 + 1, v] = total[mb, 2 * n16 + 1, v] + acc[mb, 1, v] * scale
                    cute.arch.sync_threads()
            store_rows = _store_rows(bucket_rows, live_rows_ptr)
            for mb in cutlass.range_constexpr(active):
                row0 = row_base + Int32(mb * 16)
                row1 = row0 + Int32(8)
                if cutlass.const_expr(self.fitq_quad):
                    # FITQ 2.0 option C: the lane's outputs of an n16 tile are 4c .. 4c+3 (one quad per row).
                    for n16 in cutlass.range_constexpr(2):
                        col = nb * Int32(128) + warp * Int32(32) + Int32(n16 * 16) + (lane & Int32(3)) * Int32(4)
                        base = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                        p_addr = partial.iterator.toint() + base * Int64(4)
                        p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                        i0, i1 = 2 * n16, 2 * n16 + 1
                        if cutlass.const_expr(active < 4 and mb < active - 1 and live_rows_ptr is None):
                            st_global_v4_f32(p_addr, total[mb, i0, 0], total[mb, i1, 0], total[mb, i0, 1], total[mb, i1, 1])
                            st_global_v4_f32(p_addr1, total[mb, i0, 2], total[mb, i1, 2], total[mb, i0, 3], total[mb, i1, 3])
                        else:
                            if row0 < store_rows:
                                st_global_v4_f32(p_addr, total[mb, i0, 0], total[mb, i1, 0],
                                                 total[mb, i0, 1], total[mb, i1, 1])
                            if row1 < store_rows:
                                st_global_v4_f32(p_addr1, total[mb, i0, 2], total[mb, i1, 2],
                                                 total[mb, i0, 3], total[mb, i1, 3])
                else:
                    for n in cutlass.range_constexpr(4):
                        col = nb * Int32(128) + warp * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                        base = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                        t0, t1, t2, t3 = total[mb, n, 0], total[mb, n, 1], total[mb, n, 2], total[mb, n, 3]
                        if cutlass.const_expr(active < 4 and mb < active - 1 and live_rows_ptr is None):
                            partial[base], partial[base + Int64(1)] = t0, t1
                            base += Int64(8 * self.splits * self.n)
                            partial[base], partial[base + Int64(1)] = t2, t3
                        else:
                            if row0 < store_rows:
                                partial[base], partial[base + Int64(1)] = t0, t1
                            if row1 < store_rows:
                                base += Int64(8 * self.splits * self.n)
                                partial[base], partial[base + Int64(1)] = t2, t3
            task += step

    @cute.kernel
    def reduce(self, partial: cute.Tensor, output: cute.Tensor, rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        while task < rows * Int32(self.n // 128):
            row, col = task // Int32(self.n // 128), (task % Int32(self.n // 128)) * Int32(128) + Int32(tid)
            total = Float32(0.0)
            for split in cutlass.range(self.splits):
                total += partial[(row.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)]
            output[row.to(Int64) * Int64(self.n) + col.to(Int64)] = total
            task += step

    @cute.jit
    def _prefill_produce_tile(self, p_tid: Int32, base: Int32, x_ptr: Int64, payload_ptr: Int64, rows: Int32, m0: Int32, nb64: Int32, stage_cnt: Int32) -> Int32:
        if cutlass.const_expr(self.bits == 8):
            return self._prefill_produce_tile_k8(p_tid, base, x_ptr, payload_ptr, rows, m0, nb64, stage_cnt)
        elif cutlass.const_expr(self.bits == 6):
            return self._prefill_produce_tile_k6(p_tid, base, x_ptr, payload_ptr, rows, m0, nb64, stage_cnt)
        elif cutlass.const_expr(self.fitq in FITQ_PLANAR):
            return self._prefill_produce_planar(p_tid, base, x_ptr, payload_ptr, rows, m0, nb64, stage_cnt)
        else:
            return self._prefill_produce_tile_generic(p_tid, base, x_ptr, payload_ptr, rows, m0, nb64, stage_cnt)

    @cute.jit
    def _prefill_produce_planar(self, p_tid: Int32, base: Int32, x_ptr: Int64, payload_ptr: Int64,
                                rows: Int32, m0: Int32, nb64: Int32, stage_cnt: Int32) -> Int32:
        """Feed the existing two-stage tensor-core consumer directly from planar Q tiles."""
        a_bytes = _PREFILL_BM * 64 * 2
        stage_bytes = a_bytes + 16 * 512
        full = base + Int32(_PREFILL_STAGES * stage_bytes)
        empty = full + Int32(8 * _PREFILL_STAGES)
        lane, warp = p_tid & Int32(31), p_tid >> Int32(5)
        r, c = p_tid >> Int32(3), p_tid & Int32(7)
        a = base + r * Int32(128) + ((c ^ (r & Int32(7))) << Int32(4))
        b = base + Int32(a_bytes) + warp * Int32(512) + lane * Int32(16)
        x = x_ptr + (m0 + r).to(Int64) * Int64(self.k * 2) + c.to(Int64) * Int64(16)
        tile = (nb64 >> Int32(1)) * Int32(64 if self.input_units else self.k // 2)
        tile = tile + (nb64 & Int32(1)) * Int32(4) + warp
        w = payload_ptr + tile.to(Int64) * Int64(self.tile_bytes)
        stride = (self.n // 2 if self.input_units else 64) * self.tile_bytes
        for kb in cutlass.range(self.k // 128, unroll=1):
            phase = (stage_cnt & Int32(1)) ^ Int32(1)
            for stage in cutlass.range_constexpr(2):
                _mbar_wait(empty + Int32(8 * stage), phase)
                for i in cutlass.range_constexpr(8):
                    _cp_async4_zfill_offset(a, stage * stage_bytes + i * 2048,
                                            x, stage * 128 + i * 32 * self.k, rows - (m0 + r), i * 16)
                _cp_async_commit()
                for dk in cutlass.range_constexpr(4):
                    ptr = w + Int64((stage * 4 + dk) * 8 * self.tile_bytes)
                    r0, r1 = fitq2_a16_codes(ptr, lane, self.fitq, global_tile=True)
                    b0, b1, b2, b3 = fitq_q_codes_to_half2x4(r0, r1, self.fitq)
                    _st_shared_v4_u32_offset(b, stage * stage_bytes + dk * 2048, b0, b1, b2, b3)
                _cp_async_wait_n(0)
                _mbar_arrive(full + Int32(8 * stage))
            x = x + Int64(256)
            w = w + Int64(stride)
            stage_cnt = stage_cnt + Int32(1)
        return stage_cnt

    @cute.jit
    def _prefill_produce_tile_generic(self, p_tid: Int32, base: Int32,
                              x_ptr: Int64, payload_ptr: Int64,
                              rows: Int32, m0: Int32, nb64: Int32,
                              stage_cnt: Int32) -> Int32:
        w_tile_bytes = 256 if self.e4m3 else 512
        a_stage_bytes = _PREFILL_BM * 64 * 2
        stage_bytes = a_stage_bytes + 16 * w_tile_bytes
        bar_full = base + Int32(_PREFILL_STAGES * stage_bytes)
        bar_empty = bar_full + Int32(8 * _PREFILL_STAGES)
        lane, pw = p_tid & Int32(31), p_tid >> Int32(5)
        r0, c = p_tid >> Int32(3), p_tid & Int32(7)
        sa_lane_off = r0 * Int32(128) + ((c ^ (r0 & Int32(7))) << Int32(4))
        sw_pw_off = Int32(a_stage_bytes) + pw * Int32(w_tile_bytes) + lane * Int32(8 if self.e4m3 else 16)
        nb128 = nb64 >> Int32(1)
        n16_in_128 = (nb64 & Int32(1)) * Int32(4) + pw
        tile_init = nb128 * Int32(64 if self.input_units else (self.k // 16 * 8)) + n16_in_128
        kb_w_stride = Int64((self.n // 2 if self.input_units else 64) * 32 * self.bits)
        w_tile_base = payload_ptr + tile_init.to(Int64) * Int64(32 * self.bits)
        prev_lane = (lane + Int32(31)) & Int32(31)
        i0, i2, shift, delta = trellis256_lane_geom_bits(lane, 0, 8, self.bits)
        i1 = i0 + Int32(1)
        i1 -= Int32(8 * self.bits) * (i1 >= Int32(8 * self.bits)).to(Int32)
        p0_cur = w_tile_base + (lane if self.bits == 4 else i0).to(Int64) * Int64(4)
        p1_cur = w_tile_base + i1.to(Int64) * Int64(4)
        p2_cur = w_tile_base + i2.to(Int64) * Int64(4)
        fq_consts = None
        if cutlass.const_expr(self.fitq is not None):
            # FITQ 2.0 fq4: the lane's staged (c0, c1) pair at p0 and (f0, f1) pair at p1 (option-C lanes).
            fq_first, fq_second = fitq2_lane_word_offsets(lane, self.fitq)
            p0_cur = w_tile_base + fq_first.to(Int64)
            p1_cur = w_tile_base + fq_second.to(Int64)
            fq_consts = fitq2_lane_consts(lane, self.fitq)
        rem_rows = rows - (m0 + r0)
        x_cur = x_ptr + (m0 + r0).to(Int64) * Int64(self.k * 2) + (c * Int32(8)).to(Int64) * Int64(2)
        w_words = 4 if self.fitq is not None else (1 if self.bits == 4 else 3)
        w_s0 = cute.make_rmem_tensor((4, w_words), Uint32)
        w_s1 = cute.make_rmem_tensor((4, w_words), Uint32)
        for k16_in_64 in cutlass.range_constexpr(4):
            off0 = k16_in_64 * 256 * self.bits
            off1 = (4 + k16_in_64) * 256 * self.bits
            if cutlass.const_expr(self.fitq is not None):
                w_s0[k16_in_64, 0], w_s0[k16_in_64, 1] = _ld_global_nc_v2_u32_offset(p0_cur, off0)
                w_s0[k16_in_64, 2], w_s0[k16_in_64, 3] = _ld_global_nc_v2_u32_offset(p1_cur, off0)
                w_s1[k16_in_64, 0], w_s1[k16_in_64, 1] = _ld_global_nc_v2_u32_offset(p0_cur, off1)
                w_s1[k16_in_64, 2], w_s1[k16_in_64, 3] = _ld_global_nc_v2_u32_offset(p1_cur, off1)
            else:
                w_s0[k16_in_64, 0] = _ld_global_nc_u32_offset(p0_cur, off0)
                w_s1[k16_in_64, 0] = _ld_global_nc_u32_offset(p0_cur, off1)
            if cutlass.const_expr(self.bits != 4):
                w_s0[k16_in_64, 1] = _ld_global_nc_u32_offset(p1_cur, off0)
                w_s0[k16_in_64, 2] = _ld_global_nc_u32_offset(p2_cur, off0)
                w_s1[k16_in_64, 1] = _ld_global_nc_u32_offset(p1_cur, off1)
                w_s1[k16_in_64, 2] = _ld_global_nc_u32_offset(p2_cur, off1)
        sa_base0 = base + sa_lane_off
        sw_base0 = base + sw_pw_off
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            phase = (stage_cnt & Int32(1)) ^ Int32(1)
            # Stage s = 0 (slot = 0)
            _mbar_wait(bar_empty, phase)
            for i in cutlass.range_constexpr(8):
                _cp_async4_zfill_offset(
                    sa_base0, i * 2048,
                    x_cur, i * 32 * self.k, rem_rows, i * 16)
            _cp_async_commit()
            for k16_in_64 in cutlass.range_constexpr(4):
                if cutlass.const_expr(self.fitq is not None):
                    b0, b1, b2, b3 = fitq2_split_decode(
                        w_s0[k16_in_64, 0], w_s0[k16_in_64, 1], w_s0[k16_in_64, 2], w_s0[k16_in_64, 3],
                        fq_consts, self.fitq, "f16")
                elif cutlass.const_expr(self.bits == 4):
                    b = w_s0[k16_in_64, 0]
                    a = cute.arch.shuffle_sync(b, prev_lane)
                    wa, wb = b, (a << Uint32(16)) | (b >> Uint32(16))
                    if cutlass.const_expr(self.mul1):
                        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, 4)
                    else:
                        b0, b1, b2, b3 = packed_dequant_trellis_to_half2x4(wa, wb, 4)
                elif cutlass.const_expr(self.bits >= 7):
                    b0, b1, b2, b3 = packed_dequant_trellis_highrate_to_half2x4(
                        w_s0[k16_in_64, 0], w_s0[k16_in_64, 1], w_s0[k16_in_64, 2], shift, self.bits, self.mul1)
                else:
                    wa, wb = trellis_align_stream_u32x2(
                        w_s0[k16_in_64, 0], w_s0[k16_in_64, 1], w_s0[k16_in_64, 2], shift, delta)
                    if cutlass.const_expr(self.mul1):
                        # K2--K5 MUL1 consumes two four-window words, not lo/hi.
                        if cutlass.const_expr(self.bits < 6):
                            wb = (wa >> Uint32(4 * self.bits)) | (wb << Uint32(32 - 4 * self.bits))
                        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, self.bits)
                    else:
                        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, self.bits)
                if cutlass.const_expr(self.e4m3):
                    e01 = _f16x2x2_to_e4m3x4(b0, b1)
                    e23 = _f16x2x2_to_e4m3x4(b2, b3)
                    _st_shared_v2_u32_offset(sw_base0, k16_in_64 * 4 * w_tile_bytes, e01, e23)
                else:
                    _st_shared_v4_u32_offset(sw_base0, k16_in_64 * 4 * w_tile_bytes, b0, b1, b2, b3)
            if kb + Int32(1) < num_kb:
                p0_cur = p0_cur + kb_w_stride
                p1_cur = p1_cur + kb_w_stride
                p2_cur = p2_cur + kb_w_stride
            for k16_in_64 in cutlass.range_constexpr(4):
                off0 = k16_in_64 * 256 * self.bits
                if cutlass.const_expr(self.fitq is not None):
                    w_s0[k16_in_64, 0], w_s0[k16_in_64, 1] = _ld_global_nc_v2_u32_offset(p0_cur, off0)
                    w_s0[k16_in_64, 2], w_s0[k16_in_64, 3] = _ld_global_nc_v2_u32_offset(p1_cur, off0)
                else:
                    w_s0[k16_in_64, 0] = _ld_global_nc_u32_offset(p0_cur, off0)
                if cutlass.const_expr(self.bits != 4):
                    w_s0[k16_in_64, 1] = _ld_global_nc_u32_offset(p1_cur, off0)
                    w_s0[k16_in_64, 2] = _ld_global_nc_u32_offset(p2_cur, off0)
            _cp_async_wait_n(0)
            _mbar_arrive(bar_full)

            # Stage s = 1 (slot = 1)
            _mbar_wait(bar_empty + Int32(8), phase)
            for i in cutlass.range_constexpr(8):
                _cp_async4_zfill_offset(
                    sa_base0, stage_bytes + i * 2048,
                    x_cur, 128 + i * 32 * self.k, rem_rows, i * 16)
            _cp_async_commit()
            x_cur = x_cur + Int64(256)
            for k16_in_64 in cutlass.range_constexpr(4):
                if cutlass.const_expr(self.fitq is not None):
                    b0, b1, b2, b3 = fitq2_split_decode(
                        w_s1[k16_in_64, 0], w_s1[k16_in_64, 1], w_s1[k16_in_64, 2], w_s1[k16_in_64, 3],
                        fq_consts, self.fitq, "f16")
                elif cutlass.const_expr(self.bits == 4):
                    b = w_s1[k16_in_64, 0]
                    a = cute.arch.shuffle_sync(b, prev_lane)
                    wa, wb = b, (a << Uint32(16)) | (b >> Uint32(16))
                    if cutlass.const_expr(self.mul1):
                        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, 4)
                    else:
                        b0, b1, b2, b3 = packed_dequant_trellis_to_half2x4(wa, wb, 4)
                elif cutlass.const_expr(self.bits >= 7):
                    b0, b1, b2, b3 = packed_dequant_trellis_highrate_to_half2x4(
                        w_s1[k16_in_64, 0], w_s1[k16_in_64, 1], w_s1[k16_in_64, 2], shift, self.bits, self.mul1)
                else:
                    wa, wb = trellis_align_stream_u32x2(
                        w_s1[k16_in_64, 0], w_s1[k16_in_64, 1], w_s1[k16_in_64, 2], shift, delta)
                    if cutlass.const_expr(self.mul1):
                        # K2--K5 MUL1 consumes two four-window words, not lo/hi.
                        if cutlass.const_expr(self.bits < 6):
                            wb = (wa >> Uint32(4 * self.bits)) | (wb << Uint32(32 - 4 * self.bits))
                        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, self.bits)
                    else:
                        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, self.bits)
                if cutlass.const_expr(self.e4m3):
                    e01 = _f16x2x2_to_e4m3x4(b0, b1)
                    e23 = _f16x2x2_to_e4m3x4(b2, b3)
                    _st_shared_v2_u32_offset(sw_base0, stage_bytes + k16_in_64 * 4 * w_tile_bytes, e01, e23)
                else:
                    _st_shared_v4_u32_offset(sw_base0, stage_bytes + k16_in_64 * 4 * w_tile_bytes, b0, b1, b2, b3)
            for k16_in_64 in cutlass.range_constexpr(4):
                off1 = (4 + k16_in_64) * 256 * self.bits
                if cutlass.const_expr(self.fitq is not None):
                    w_s1[k16_in_64, 0], w_s1[k16_in_64, 1] = _ld_global_nc_v2_u32_offset(p0_cur, off1)
                    w_s1[k16_in_64, 2], w_s1[k16_in_64, 3] = _ld_global_nc_v2_u32_offset(p1_cur, off1)
                else:
                    w_s1[k16_in_64, 0] = _ld_global_nc_u32_offset(p0_cur, off1)
                if cutlass.const_expr(self.bits != 4):
                    w_s1[k16_in_64, 1] = _ld_global_nc_u32_offset(p1_cur, off1)
                    w_s1[k16_in_64, 2] = _ld_global_nc_u32_offset(p2_cur, off1)
            _cp_async_wait_n(0)
            _mbar_arrive(bar_full + Int32(8))
            stage_cnt = stage_cnt + Int32(1)
        return stage_cnt


    @cute.jit
    def _prefill_consume_tile(self, tid: Int32, base: Int32, scales_ptr: Int64, output_ptr: Int64, rows: Int32, m0: Int32, nb64: Int32, stage_cnt: Int32) -> Int32:
        if cutlass.const_expr(self.bits == 8):
            return self._prefill_consume_tile_k8(tid, base, scales_ptr, output_ptr, rows, m0, nb64, stage_cnt)
        elif cutlass.const_expr(self.bits == 6):
            return self._prefill_consume_tile_k6(tid, base, scales_ptr, output_ptr, rows, m0, nb64, stage_cnt)
        else:
            return self._prefill_consume_tile_generic(tid, base, scales_ptr, output_ptr, rows, m0, nb64, stage_cnt)

    @cute.jit
    def _prefill_consume_tile_generic(self, tid: Int32, base: Int32,
                              scales_ptr: Int64, output_ptr: Int64,
                              rows: Int32, m0: Int32, nb64: Int32,
                              stage_cnt: Int32) -> Int32:
        w_tile_bytes = 256 if self.e4m3 else 512
        a_stage_bytes = _PREFILL_BM * 64 * 2
        stage_bytes = a_stage_bytes + 16 * w_tile_bytes
        bar_full = base + Int32(_PREFILL_STAGES * stage_bytes)
        bar_empty = bar_full + Int32(8 * _PREFILL_STAGES)
        lane, cw = tid & Int32(31), tid >> Int32(5)
        cw_m, cw_n = cw >> Int32(1), cw & Int32(1)
        l7, l15, l_sh4 = lane & Int32(7), lane & Int32(15), lane >> Int32(4)
        a_lane_off = (cw_m * Int32(32) + l15) * Int32(128) + ((l_sh4 ^ l7) << Int32(4))
        sw0 = base + Int32(a_stage_bytes) + cw_n * Int32(2 * w_tile_bytes) + lane * Int32(8 if self.e4m3 else 16)
        grand_total = cute.make_rmem_tensor((8, 4), Float32)
        grand_total.fill(Float32(0.0))
        for split in cutlass.range(self.splits, unroll=1):
            split_total = cute.make_rmem_tensor((8, 4), Float32)
            split_total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    scale = _side_value(scales_ptr, kb)
                    acc = cute.make_rmem_tensor((8, 4), Float32)
                    acc.fill(Float32(0.0))
                    phase = stage_cnt & Int32(1)
                    for s in cutlass.range_constexpr(2):
                        s_off = s * stage_bytes
                        _mbar_wait(bar_full + Int32(8 * s), phase)
                        for k16_in_64 in cutlass.range_constexpr(4):
                            a_addr = base + (a_lane_off ^ Int32(k16_in_64 * 32))
                            a0_0, a1_0, a2_0, a3_0 = _ldmatrix_m8n8x4_b16_offset(a_addr, s_off)
                            a0_1, a1_1, a2_1, a3_1 = _ldmatrix_m8n8x4_b16_offset(a_addr, s_off + 2048)
                            for n_local in cutlass.range_constexpr(2):
                                w_off = s_off + (k16_in_64 * 4 + n_local) * w_tile_bytes
                                if cutlass.const_expr(self.e4m3):
                                    e01, e23 = _ld_ring_v2_u32_offset(sw0, w_off)
                                    b0, b1 = _e4m3x4_to_f16x2x2(e01)
                                    b2, b3 = _e4m3x4_to_f16x2x2(e23)
                                else:
                                    b0, b1, b2, b3 = _ld_ring_v4_u32_offset(sw0, w_off)
                                i0 = 2 * n_local
                                i1 = 2 * n_local + 1
                                d0, d1, d2, d3 = self.mma(
                                    acc[i0, 0], acc[i0, 1], acc[i0, 2], acc[i0, 3],
                                    a0_0, a1_0, a2_0, a3_0, b0, b1)
                                acc[i0, 0], acc[i0, 1], acc[i0, 2], acc[i0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = self.mma(
                                    acc[i1, 0], acc[i1, 1], acc[i1, 2], acc[i1, 3],
                                    a0_0, a1_0, a2_0, a3_0, b2, b3)
                                acc[i1, 0], acc[i1, 1], acc[i1, 2], acc[i1, 3] = d0, d1, d2, d3
                                j0 = 4 + 2 * n_local
                                j1 = 4 + 2 * n_local + 1
                                d0, d1, d2, d3 = self.mma(
                                    acc[j0, 0], acc[j0, 1], acc[j0, 2], acc[j0, 3],
                                    a0_1, a1_1, a2_1, a3_1, b0, b1)
                                acc[j0, 0], acc[j0, 1], acc[j0, 2], acc[j0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = self.mma(
                                    acc[j1, 0], acc[j1, 1], acc[j1, 2], acc[j1, 3],
                                    a0_1, a1_1, a2_1, a3_1, b2, b3)
                                acc[j1, 0], acc[j1, 1], acc[j1, 2], acc[j1, 3] = d0, d1, d2, d3
                        _mbar_arrive(bar_empty + Int32(8 * s))
                    for n8 in cutlass.range_constexpr(8):
                        for v in cutlass.range_constexpr(4):
                            split_total[n8, v] = split_total[n8, v] + acc[n8, v] * scale
                    stage_cnt = stage_cnt + Int32(1)
            for n8 in cutlass.range_constexpr(8):
                for v in cutlass.range_constexpr(4):
                    grand_total[n8, v] = grand_total[n8, v] + split_total[n8, v]
        if cutlass.const_expr(self.fitq_quad):
            # FITQ 2.0 option C: n8 = 2 * n_local + h, and n-half h column j is output 2j + h, so the lane's
            # outputs of n16 tile n_local are 4c .. 4c+3 = (h0 v0, h1 v0, h0 v1, h1 v1), one 16-byte store.
            col_q = nb64 * Int32(64) + cw_n * Int32(32) + (lane & Int32(3)) * Int32(4)
            for m_sub in cutlass.range_constexpr(2):
                row0 = m0 + cw_m * Int32(32) + Int32(m_sub * 16) + (lane >> Int32(2))
                row1 = row0 + Int32(8)
                if row0 < rows:
                    addr0 = output_ptr + (row0.to(Int64) * Int64(self.n) + col_q.to(Int64)) * Int64(4)
                    for n_local in cutlass.range_constexpr(2):
                        i0, i1 = m_sub * 4 + 2 * n_local, m_sub * 4 + 2 * n_local + 1
                        _st_global_cs_v4_f32_offset(addr0, n_local * 64, grand_total[i0, 0], grand_total[i1, 0],
                                                    grand_total[i0, 1], grand_total[i1, 1])
                if row1 < rows:
                    addr1 = output_ptr + (row1.to(Int64) * Int64(self.n) + col_q.to(Int64)) * Int64(4)
                    for n_local in cutlass.range_constexpr(2):
                        i0, i1 = m_sub * 4 + 2 * n_local, m_sub * 4 + 2 * n_local + 1
                        _st_global_cs_v4_f32_offset(addr1, n_local * 64, grand_total[i0, 2], grand_total[i1, 2],
                                                    grand_total[i0, 3], grand_total[i1, 3])
        else:
            col_base = nb64 * Int32(64) + cw_n * Int32(32) + (lane & Int32(3)) * Int32(2)
            for m_sub in cutlass.range_constexpr(2):
                row0 = m0 + cw_m * Int32(32) + Int32(m_sub * 16) + (lane >> Int32(2))
                row1 = row0 + Int32(8)
                if row0 < rows:
                    addr0 = output_ptr + (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    for n8 in cutlass.range_constexpr(4):
                        idx = m_sub * 4 + n8
                        _st_global_cs_v2_f32_offset(addr0, n8 * 32, grand_total[idx, 0], grand_total[idx, 1])
                if row1 < rows:
                    addr1 = output_ptr + (row1.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    for n8 in cutlass.range_constexpr(4):
                        idx = m_sub * 4 + n8
                        _st_global_cs_v2_f32_offset(addr1, n8 * 32, grand_total[idx, 2], grand_total[idx, 3])
        return stage_cnt


    @cute.jit
    def _prefill_128x64_tile_coords(
        self, task: Int32, m_tiles: Int32, n_tiles: Int32,
        prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
        band_major: cutlass.Constexpr,
    ):
        m0 = Int32(0)
        nb64 = Int32(0)
        if prefix_128 <= Int32(0):
            if cutlass.const_expr(band_major):
                m0 = (task % m_tiles) * Int32(_PREFILL_BM)
                nb64 = task // m_tiles
            else:
                m0 = (task // n_tiles) * Int32(_PREFILL_BM)
                nb64 = task % n_tiles
        else:
            n128 = n_tiles >> Int32(1)
            rem_h = (m_main * n128 - prefix_128) * Int32(2)
            if task < rem_h:
                orig_t = prefix_128 + (task >> Int32(1))
                m_block, n128_b = _swizzle_tile(orig_t, m_main, n128, swizzle_128)
                m0 = m_block * Int32(_PREFILL_BM)
                nb64 = n128_b * Int32(2) + (task & Int32(1))
            else:
                m0 = m_main * Int32(_PREFILL_BM)
                nb64 = task - rem_h
        return m0, nb64

    @cute.kernel
    def multiply_prefill(self, inputs: cute.Tensor, payload: cute.Tensor,
                         scales: cute.Tensor, output: cute.Tensor,
                         rows: Int32, rotation_id: Int32,
                         prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
                         total_tiles: Int32):
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._prefill_storage())
        base = shared_ptr_to_u32(storage.buf.data_ptr())
        w_tile_bytes = 256 if self.e4m3 else 512
        stage_bytes = _PREFILL_BM * 64 * 2 + 16 * w_tile_bytes
        bar_full = base + Int32(self.prefill_stages * stage_bytes)
        bar_empty = bar_full + Int32(8 * self.prefill_stages)
        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.prefill_stages):
                _mbar_init(bar_full + Int32(8 * s), Int32(_PREFILL_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_PREFILL_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        n_tiles = Int32(self.n // _PREFILL_BN)
        m_tiles = (rows + Int32(_PREFILL_BM - 1)) // Int32(_PREFILL_BM)
        tile_bytes = fitq_tile_bytes(self.fitq) if self.fitq in FITQ_PLANAR else 32 * self.bits
        band_major = (self.k * self.n // 256) * tile_bytes > 256 * 1024 * 1024
        x_ptr = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        scales_ptr = scales.iterator.toint()
        output_ptr = output.iterator.toint()
        if tid >= Int32(_PREFILL_CONSUMER_THREADS):
            if cutlass.const_expr(self.bits in (6, 8)):
                cute.arch.warpgroup_reg_dealloc(_PREFILL_PRODUCER_REGS)
            p_tid = tid - Int32(_PREFILL_CONSUMER_THREADS)
            stage_cnt = Int32(0)
            while task < total_tiles:
                m0, nb64 = self._prefill_128x64_tile_coords(
                    task, m_tiles, n_tiles, prefix_128, m_main, swizzle_128, band_major,
                )
                stage_cnt = self._prefill_produce_tile(p_tid, base, x_ptr, payload_ptr, rows, m0, nb64, stage_cnt)
                task += step
            if cutlass.const_expr(self.bits in (6, 8)):
                if stage_cnt > Int32(0):
                    _cp_async_wait_n(0)
                    last_pair = (stage_cnt - Int32(1)) & Int32(1)
                    _mbar_arrive(bar_full + last_pair * Int32(16) + Int32(8))
        else:
            if cutlass.const_expr(self.bits in (6, 8)):
                cute.arch.warpgroup_reg_alloc(_PREFILL_CONSUMER_REGS)
            stage_cnt = Int32(0)
            while task < total_tiles:
                m0, nb64 = self._prefill_128x64_tile_coords(
                    task, m_tiles, n_tiles, prefix_128, m_main, swizzle_128, band_major,
                )
                stage_cnt = self._prefill_consume_tile(tid, base, scales_ptr, output_ptr, rows, m0, nb64, stage_cnt)
                task += step


    @cute.kernel
    def multiply_prefill_grouped(self, inputs: cute.Tensor,
                                 payloads: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                                 scales: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                                 outputs: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                                 rows: Int32, rotation_id: Int32):
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._prefill_storage())
        base = shared_ptr_to_u32(storage.buf.data_ptr())
        w_tile_bytes = 256 if self.e4m3 else 512
        stage_bytes = _PREFILL_BM * 64 * 2 + 16 * w_tile_bytes
        bar_full = base + Int32(self.prefill_stages * stage_bytes)
        bar_empty = bar_full + Int32(8 * self.prefill_stages)
        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.prefill_stages):
                _mbar_init(bar_full + Int32(8 * s), Int32(_PREFILL_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_PREFILL_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        n_tiles = Int32(self.n // _PREFILL_BN)
        proj_tiles = ((rows + Int32(_PREFILL_BM - 1)) // Int32(_PREFILL_BM)) * n_tiles
        total_tiles = Int32(4) * proj_tiles
        if tid >= Int32(_PREFILL_CONSUMER_THREADS):
            if cutlass.const_expr(self.bits in (6, 8)):
                cute.arch.warpgroup_reg_dealloc(_PREFILL_PRODUCER_REGS)
            p_tid = tid - Int32(_PREFILL_CONSUMER_THREADS)
            stage_cnt = Int32(0)
            while task < total_tiles:
                proj = task // proj_tiles
                rem = task % proj_tiles
                m0 = (rem // n_tiles) * Int32(_PREFILL_BM)
                nb64 = rem % n_tiles
                x_ptr = inputs[rotation_id + proj]
                payload_ptr = select4(
                    proj, payloads[0].iterator.toint(), payloads[1].iterator.toint(),
                    payloads[2].iterator.toint(), payloads[3].iterator.toint())
                stage_cnt = self._prefill_produce_tile(p_tid, base, x_ptr, payload_ptr, rows, m0, nb64, stage_cnt)
                task += step
            if cutlass.const_expr(self.bits in (6, 8)):
                if stage_cnt > Int32(0):
                    _cp_async_wait_n(0)
                    last_pair = (stage_cnt - Int32(1)) & Int32(1)
                    _mbar_arrive(bar_full + last_pair * Int32(16) + Int32(8))
        else:
            if cutlass.const_expr(self.bits in (6, 8)):
                cute.arch.warpgroup_reg_alloc(_PREFILL_CONSUMER_REGS)
            stage_cnt = Int32(0)
            while task < total_tiles:
                proj = task // proj_tiles
                rem = task % proj_tiles
                m0 = (rem // n_tiles) * Int32(_PREFILL_BM)
                nb64 = rem % n_tiles
                scales_ptr = select4(
                    proj, scales[0].iterator.toint(), scales[1].iterator.toint(),
                    scales[2].iterator.toint(), scales[3].iterator.toint())
                output_ptr = select4(
                    proj, outputs[0].iterator.toint(), outputs[1].iterator.toint(),
                    outputs[2].iterator.toint(), outputs[3].iterator.toint())
                stage_cnt = self._prefill_consume_tile(tid, base, scales_ptr, output_ptr, rows, m0, nb64, stage_cnt)
                task += step


    @cute.jit
    def ws_produce_tile(
        self,
        m_block: Int32,
        nb: Int32,
        x_addr: Int64,
        payload_ptr: Int64,
        rows: Int32,
        pw: Int32,
        r_p: Int32,
        c_p: Int32,
        smem_a_base: Int32,
        prod_b_base: Int32,
        bar_full: Int32,
        bar_empty: Int32,
        off0: Int64,
        off1: Int64,
        off2: Int64,
        off3: Int64,
        shift0: Int32,
        shift1: Int32,
        step_k128: Int32,
        started: Int32,
    ):
        m_row0 = m_block * Int32(128) + r_p
        row_step32 = Int64(32 * self.k * 2)
        x0 = x_addr + (m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(8)).to(Int64)) * Int64(2)
        x1 = x0 + row_step32
        x2 = x1 + row_step32
        x3 = x2 + row_step32
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
        sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
        kb_byte_stride = (
            (self.n // 16 * 8) * 32 * self.bits
            if self.input_units
            else 64 * 32 * self.bits
        )
        base_unit_tile = (
            nb * Int32(64)
            if cutlass.const_expr(self.input_units)
            else nb * Int32(self.k // 16 * 8)
        )
        pay_kb_base = payload_ptr + (base_unit_tile + pw * Int32(2)).to(Int64) * Int64(32 * self.bits)
        p0 = pay_kb_base + off0
        p1 = pay_kb_base + off1
        p2 = pay_kb_base + off2
        p3 = pay_kb_base + off3
        raw0 = cute.make_rmem_tensor(4, Uint32)
        raw1 = cute.make_rmem_tensor(4, Uint32)
        raw2 = cute.make_rmem_tensor(4, Uint32)
        raw3 = cute.make_rmem_tensor(4, Uint32)
        cur0 = cute.make_rmem_tensor(4, Uint32)
        cur1 = cute.make_rmem_tensor(4, Uint32)
        cur2 = cute.make_rmem_tensor(4, Uint32)
        cur3 = cute.make_rmem_tensor(4, Uint32)
        out_b0 = cute.make_rmem_tensor(4, Uint32)
        out_b1 = cute.make_rmem_tensor(4, Uint32)
        out_b2 = cute.make_rmem_tensor(4, Uint32)
        out_b3 = cute.make_rmem_tensor(4, Uint32)
        for t in cutlass.range_constexpr(4):
            dk = t // 2
            j = t % 2
            tile_off = (dk * 8 + j) * 32 * self.bits
            if cutlass.const_expr(self.bits == 4):
                raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
            elif cutlass.const_expr(self.bits < 4):
                raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                raw1[t] = ld_global_nc_u32_offset(p1, tile_off)
            elif cutlass.const_expr(self.bits == 5):
                raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                raw1[t] = ld_global_nc_u32_offset(p1, tile_off)
                raw2[t] = ld_global_nc_u32_offset(p2, tile_off)
                raw3[t] = ld_global_nc_u32_offset(p3, tile_off)
            else:
                raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                raw1[t] = ld_global_nc_u32_offset(p1, tile_off)
                raw2[t] = ld_global_nc_u32_offset(p2, tile_off)
        for kb in cutlass.range(self.k // 128, unroll=1):
            prod_parity = (step_k128 & Int32(1)) ^ Int32(1)
            for sub in cutlass.range_constexpr(4):
                for t in cutlass.range_constexpr(4):
                    cur0[t] = raw0[t]
                    if cutlass.const_expr(self.bits < 4):
                        cur1[t] = raw1[t]
                    elif cutlass.const_expr(self.bits == 5):
                        cur1[t] = raw1[t]
                        cur2[t] = raw2[t]
                        cur3[t] = raw3[t]
                    elif cutlass.const_expr(self.bits > 4):
                        cur1[t] = raw1[t]
                        cur2[t] = raw2[t]
                if cutlass.const_expr(sub < 3):
                    for t in cutlass.range_constexpr(4):
                        dk = t // 2
                        j = t % 2
                        tile_off = ((2 * (sub + 1) + dk) * 8 + j) * 32 * self.bits
                        if cutlass.const_expr(self.bits == 4):
                            raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                        elif cutlass.const_expr(self.bits < 4):
                            raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                            raw1[t] = ld_global_nc_u32_offset(p1, tile_off)
                        elif cutlass.const_expr(self.bits == 5):
                            raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                            raw1[t] = ld_global_nc_u32_offset(p1, tile_off)
                            raw2[t] = ld_global_nc_u32_offset(p2, tile_off)
                            raw3[t] = ld_global_nc_u32_offset(p3, tile_off)
                        else:
                            raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                            raw1[t] = ld_global_nc_u32_offset(p1, tile_off)
                            raw2[t] = ld_global_nc_u32_offset(p2, tile_off)
                else:
                    p0 += Int64(kb_byte_stride)
                    p1 += Int64(kb_byte_stride)
                    p2 += Int64(kb_byte_stride)
                    p3 += Int64(kb_byte_stride)
                    if kb + Int32(1) < Int32(self.k // 128):
                        for t in cutlass.range_constexpr(4):
                            dk = t // 2
                            j = t % 2
                            tile_off = (dk * 8 + j) * 32 * self.bits
                            if cutlass.const_expr(self.bits == 4):
                                raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                            elif cutlass.const_expr(self.bits < 4):
                                raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                                raw1[t] = ld_global_nc_u32_offset(p1, tile_off)
                            elif cutlass.const_expr(self.bits == 5):
                                raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                                raw1[t] = ld_global_nc_u32_offset(p1, tile_off)
                                raw2[t] = ld_global_nc_u32_offset(p2, tile_off)
                                raw3[t] = ld_global_nc_u32_offset(p3, tile_off)
                            else:
                                raw0[t] = ld_global_nc_u32_offset(p0, tile_off)
                                raw1[t] = ld_global_nc_u32_offset(p1, tile_off)
                                raw2[t] = ld_global_nc_u32_offset(p2, tile_off)
                _mbar_wait(bar_empty + Int32(sub * 8), prod_parity)
                _cp_async4_x4_commit(
                    smem_a_base, sub * self.ws_stage_bytes,
                    x0, x1, x2, x3, sub * 64, sz0, sz1, sz2, sz3,
                )
                prev_bar = Int32(((sub - 1) & 3) * 8)
                if cutlass.const_expr(sub == 0):
                    if started > Int32(0):
                        _cp_async_wait_n(1)
                        _mbar_arrive(bar_full + prev_bar)
                    started = Int32(1)
                else:
                    _cp_async_wait_n(1)
                    _mbar_arrive(bar_full + prev_bar)
                for t in cutlass.range_constexpr(4):
                    wa = Uint32(0)
                    wb = Uint32(0)
                    if cutlass.const_expr(self.bits == 4):
                        b = cur0[t]
                        a = cute.arch.shuffle_sync(b, shift0)
                        wa = b
                        wb = (a << Uint32(16)) | (b >> Uint32(16))
                    elif cutlass.const_expr(self.bits < 4):
                        window = (cur0[t].to(Int64) << Int64(32)) | cur1[t].to(Int64)
                        wa = (window >> shift0.to(Int64)).to(Uint32)
                        wb = (window >> shift1.to(Int64)).to(Uint32)
                    elif cutlass.const_expr(self.bits == 5):
                        wa = (((cur0[t].to(Int64) << Int64(32)) | cur1[t].to(Int64)) >> shift0.to(Int64)).to(Uint32)
                        wb = (((cur2[t].to(Int64) << Int64(32)) | cur3[t].to(Int64)) >> shift1.to(Int64)).to(Uint32)
                    else:
                        wa, wb = trellis_align_stream_u32x2(cur0[t], cur1[t], cur2[t], shift0, shift1)
                    if cutlass.const_expr(self.bits >= 7):
                        b0, b1, b2, b3 = packed_dequant_trellis_highrate_to_half2x4(cur0[t], cur1[t], cur2[t], shift0, self.bits, self.mul1)
                    elif cutlass.const_expr(self.mul1):
                        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, self.bits)
                    elif cutlass.const_expr(self.bits == 6):
                        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, self.bits)
                    else:
                        b0, b1, b2, b3 = packed_dequant_trellis_to_half2x4(wa, wb, self.bits)
                    if cutlass.const_expr(self.e4m3):
                        out_b0[t] = pack_f16x2_pair_to_e4m3x4(b0, b1)
                        out_b1[t] = pack_f16x2_pair_to_e4m3x4(b2, b3)
                    else:
                        out_b0[t], out_b1[t], out_b2[t], out_b3[t] = b0, b1, b2, b3
                if cutlass.const_expr(self.e4m3):
                    for dk in cutlass.range_constexpr(2):
                        for j in cutlass.range_constexpr(2):
                            t = 2 * dk + j
                            st_shared_v2_u32_offset(
                                prod_b_base,
                                sub * self.ws_stage_bytes + dk * 2048 + j * 256,
                                out_b0[t],
                                out_b1[t],
                            )
                else:
                    for dk in cutlass.range_constexpr(2):
                        for j in cutlass.range_constexpr(2):
                            t = 2 * dk + j
                            st_shared_v2_u32_offset(
                                prod_b_base,
                                sub * self.ws_stage_bytes + dk * 4096 + j * 512,
                                out_b0[t],
                                out_b1[t],
                            )
                            st_shared_v2_u32_offset(
                                prod_b_base,
                                sub * self.ws_stage_bytes + dk * 4096 + j * 512 + 256,
                                out_b2[t],
                                out_b3[t],
                            )
            x0 = x0 + Int64(256)
            x1 = x1 + Int64(256)
            x2 = x2 + Int64(256)
            x3 = x3 + Int64(256)
            step_k128 += Int32(1)
        return step_k128, started


    @cute.jit
    def ws_consume_tile(
        self,
        total: cute.Tensor,
        out_lo: cute.Tensor,
        m_block: Int32,
        nb: Int32,
        scales_ptr: Int64,
        output_ptr: Int64,
        rows: Int32,
        ring: Int32,
        cons_a_base0: Int32,
        cons_a_base1: Int32,
        cons_b_base: Int32,
        bar_full: Int32,
        step_k128: Int32,
    ) -> Int32:
        for split in cutlass.range(self.splits, unroll=1):
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    scale = _side_value(scales_ptr, kb)
                    acc = cute.make_rmem_tensor((4, 4, 4), Float32)
                    acc.fill(Float32(0.0))
                    cons_parity = step_k128 & Int32(1)
                    a0_frag = cute.make_rmem_tensor((4, 4), Uint32)
                    a1_frag = cute.make_rmem_tensor((4, 4), Uint32)
                    e0_frag = cute.make_rmem_tensor((2, 2), Uint32)
                    e1_frag = cute.make_rmem_tensor((2, 2), Uint32)
                    b0_frag = cute.make_rmem_tensor((2, 4), Uint32)
                    b1_frag = cute.make_rmem_tensor((2, 4), Uint32)
                    _mbar_wait(bar_full + Int32(0), cons_parity)
                    for m_local in cutlass.range_constexpr(4):
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(
                            cons_a_base0, m_local * 1024
                        )
                        a0_frag[m_local, 0] = a0
                        a0_frag[m_local, 1] = a1
                        a0_frag[m_local, 2] = a2
                        a0_frag[m_local, 3] = a3
                    for j in cutlass.range_constexpr(2):
                        if cutlass.const_expr(self.e4m3):
                            e01, e23 = ld_shared_v2_u32_offset(
                                cons_b_base, j * 256
                            )
                            e0_frag[j, 0] = e01
                            e0_frag[j, 1] = e23
                        else:
                            b0, b1 = ld_shared_v2_u32_offset(
                                cons_b_base, j * 512
                            )
                            b2, b3 = ld_shared_v2_u32_offset(
                                cons_b_base, j * 512 + 256
                            )
                            b0_frag[j, 0] = b0
                            b0_frag[j, 1] = b1
                            b0_frag[j, 2] = b2
                            b0_frag[j, 3] = b3
                    for sub in cutlass.range_constexpr(4):
                        for m_local in cutlass.range_constexpr(4):
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(
                                cons_a_base1, sub * self.ws_stage_bytes + m_local * 1024
                            )
                            a1_frag[m_local, 0] = a0
                            a1_frag[m_local, 1] = a1
                            a1_frag[m_local, 2] = a2
                            a1_frag[m_local, 3] = a3
                        for j in cutlass.range_constexpr(2):
                            if cutlass.const_expr(self.e4m3):
                                e01, e23 = ld_shared_v2_u32_offset(
                                    cons_b_base, sub * self.ws_stage_bytes + 2048 + j * 256
                                )
                                e1_frag[j, 0] = e01
                                e1_frag[j, 1] = e23
                            else:
                                b0, b1 = ld_shared_v2_u32_offset(
                                    cons_b_base, sub * self.ws_stage_bytes + 4096 + j * 512
                                )
                                b2, b3 = ld_shared_v2_u32_offset(
                                    cons_b_base, sub * self.ws_stage_bytes + 4096 + j * 512 + 256
                                )
                                b1_frag[j, 0] = b0
                                b1_frag[j, 1] = b1
                                b1_frag[j, 2] = b2
                                b1_frag[j, 3] = b3
                        for j in cutlass.range_constexpr(2):
                            if cutlass.const_expr(self.e4m3):
                                b0, b1 = unpack_e4m3x4_to_f16x2_pair(e0_frag[j, 0])
                                b2, b3 = unpack_e4m3x4_to_f16x2_pair(e0_frag[j, 1])
                            else:
                                b0, b1 = b0_frag[j, 0], b0_frag[j, 1]
                                b2, b3 = b0_frag[j, 2], b0_frag[j, 3]
                            for m_local in cutlass.range_constexpr(4):
                                a0 = a0_frag[m_local, 0]
                                a1 = a0_frag[m_local, 1]
                                a2 = a0_frag[m_local, 2]
                                a3 = a0_frag[m_local, 3]
                                d0, d1, d2, d3 = self.mma(
                                    acc[m_local, 2 * j, 0],
                                    acc[m_local, 2 * j, 1],
                                    acc[m_local, 2 * j, 2],
                                    acc[m_local, 2 * j, 3],
                                    a0, a1, a2, a3, b0, b1,
                                )
                                acc[m_local, 2 * j, 0], acc[m_local, 2 * j, 1], acc[m_local, 2 * j, 2], acc[m_local, 2 * j, 3] = d0, d1, d2, d3
                                d4, d5, d6, d7 = self.mma(
                                    acc[m_local, 2 * j + 1, 0],
                                    acc[m_local, 2 * j + 1, 1],
                                    acc[m_local, 2 * j + 1, 2],
                                    acc[m_local, 2 * j + 1, 3],
                                    a0, a1, a2, a3, b2, b3,
                                )
                                acc[m_local, 2 * j + 1, 0], acc[m_local, 2 * j + 1, 1], acc[m_local, 2 * j + 1, 2], acc[m_local, 2 * j + 1, 3] = d4, d5, d6, d7
                        _mbar_arrive(bar_full + Int32(sub * 8 + 8 * _WS_STAGES))
                        if cutlass.const_expr(sub < 3):
                            _mbar_wait(bar_full + Int32((sub + 1) * 8), cons_parity)
                            for m_local in cutlass.range_constexpr(4):
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(
                                    cons_a_base0, (sub + 1) * self.ws_stage_bytes + m_local * 1024
                                )
                                a0_frag[m_local, 0] = a0
                                a0_frag[m_local, 1] = a1
                                a0_frag[m_local, 2] = a2
                                a0_frag[m_local, 3] = a3
                            for j in cutlass.range_constexpr(2):
                                if cutlass.const_expr(self.e4m3):
                                    e01, e23 = ld_shared_v2_u32_offset(
                                        cons_b_base, (sub + 1) * self.ws_stage_bytes + j * 256
                                    )
                                    e0_frag[j, 0] = e01
                                    e0_frag[j, 1] = e23
                                else:
                                    b0, b1 = ld_shared_v2_u32_offset(
                                        cons_b_base, (sub + 1) * self.ws_stage_bytes + j * 512
                                    )
                                    b2, b3 = ld_shared_v2_u32_offset(
                                        cons_b_base, (sub + 1) * self.ws_stage_bytes + j * 512 + 256
                                    )
                                    b0_frag[j, 0] = b0
                                    b0_frag[j, 1] = b1
                                    b0_frag[j, 2] = b2
                                    b0_frag[j, 3] = b3
                        for j in cutlass.range_constexpr(2):
                            if cutlass.const_expr(self.e4m3):
                                b0, b1 = unpack_e4m3x4_to_f16x2_pair(e1_frag[j, 0])
                                b2, b3 = unpack_e4m3x4_to_f16x2_pair(e1_frag[j, 1])
                            else:
                                b0, b1 = b1_frag[j, 0], b1_frag[j, 1]
                                b2, b3 = b1_frag[j, 2], b1_frag[j, 3]
                            for m_local in cutlass.range_constexpr(4):
                                a0 = a1_frag[m_local, 0]
                                a1 = a1_frag[m_local, 1]
                                a2 = a1_frag[m_local, 2]
                                a3 = a1_frag[m_local, 3]
                                d0, d1, d2, d3 = self.mma(
                                    acc[m_local, 2 * j, 0],
                                    acc[m_local, 2 * j, 1],
                                    acc[m_local, 2 * j, 2],
                                    acc[m_local, 2 * j, 3],
                                    a0, a1, a2, a3, b0, b1,
                                )
                                acc[m_local, 2 * j, 0], acc[m_local, 2 * j, 1], acc[m_local, 2 * j, 2], acc[m_local, 2 * j, 3] = d0, d1, d2, d3
                                d4, d5, d6, d7 = self.mma(
                                    acc[m_local, 2 * j + 1, 0],
                                    acc[m_local, 2 * j + 1, 1],
                                    acc[m_local, 2 * j + 1, 2],
                                    acc[m_local, 2 * j + 1, 3],
                                    a0, a1, a2, a3, b2, b3,
                                )
                                acc[m_local, 2 * j + 1, 0], acc[m_local, 2 * j + 1, 1], acc[m_local, 2 * j + 1, 2], acc[m_local, 2 * j + 1, 3] = d4, d5, d6, d7
                    for m_local in cutlass.range_constexpr(4):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
                    step_k128 += Int32(1)
            if cutlass.const_expr(self.splits > 1):
                cons_sc_base = ring + Int32(self.ws_sc_off) + Int32(cute.arch.thread_idx()[0]) * Int32(8)
                if split == Int32(0):
                    for m_local in cutlass.range_constexpr(self.ws_sc_m_start):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(Float32(0.0), total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - self.ws_sc_m_start):
                        m_idx = self.ws_sc_m_start + sc_idx
                        for n in cutlass.range_constexpr(4):
                            st_shared_v2_f32_offset(
                                cons_sc_base,
                                (sc_idx * 8 + n * 2) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 0]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base,
                                (sc_idx * 8 + n * 2 + 1) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 2]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 3]),
                            )
                else:
                    for m_local in cutlass.range_constexpr(self.ws_sc_m_start):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(out_lo[m_local, n, v], total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - self.ws_sc_m_start):
                        m_idx = self.ws_sc_m_start + sc_idx
                        sc_frag = cute.make_rmem_tensor((4, 4), Float32)
                        for n in cutlass.range_constexpr(4):
                            sc_frag[n, 0], sc_frag[n, 1] = ld_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2) * 2048
                            )
                            sc_frag[n, 2], sc_frag[n, 3] = ld_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048
                            )
                        for n in cutlass.range_constexpr(4):
                            st_shared_v2_f32_offset(
                                cons_sc_base,
                                (sc_idx * 8 + n * 2) * 2048,
                                add_rn_f32(sc_frag[n, 0], total[m_idx, n, 0]),
                                add_rn_f32(sc_frag[n, 1], total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base,
                                (sc_idx * 8 + n * 2 + 1) * 2048,
                                add_rn_f32(sc_frag[n, 2], total[m_idx, n, 2]),
                                add_rn_f32(sc_frag[n, 3], total[m_idx, n, 3]),
                            )
        tid_out = Int32(cute.arch.thread_idx()[0])
        lane_out = tid_out & Int32(31)
        cw_out = tid_out >> Int32(5)
        row_base = m_block * Int32(128) + (cw_out >> Int32(2)) * Int32(64) + (lane_out >> Int32(2))
        col_base = nb * Int32(128) + (cw_out & Int32(3)) * Int32(32) + (lane_out & Int32(3)) * Int32(2)
        out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
        cons_sc_base = ring + Int32(self.ws_sc_off) + tid_out * Int32(8)
        for m_local in cutlass.range_constexpr(4):
            row0 = row_base + Int32(m_local * 16)
            row1 = row0 + Int32(8)
            if cutlass.const_expr(self.splits <= 1):
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        st_global_v2_f32(
                            r0_addr + Int64(n * 32),
                            add_rn_f32(Float32(0.0), total[m_local, n, 0]),
                            add_rn_f32(Float32(0.0), total[m_local, n, 1]),
                        )
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        st_global_v2_f32(
                            r1_addr + Int64(n * 32),
                            add_rn_f32(Float32(0.0), total[m_local, n, 2]),
                            add_rn_f32(Float32(0.0), total[m_local, n, 3]),
                        )
            elif cutlass.const_expr(m_local < self.ws_sc_m_start):
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        st_global_v2_f32(
                            r0_addr + Int64(n * 32),
                            out_lo[m_local, n, 0],
                            out_lo[m_local, n, 1],
                        )
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(4):
                        st_global_v2_f32(
                            r1_addr + Int64(n * 32),
                            out_lo[m_local, n, 2],
                            out_lo[m_local, n, 3],
                        )
            else:
                sc_idx = m_local - self.ws_sc_m_start
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    sc0 = cute.make_rmem_tensor((4, 2), Float32)
                    for n in cutlass.range_constexpr(4):
                        sc0[n, 0], sc0[n, 1] = ld_shared_v2_f32_offset(
                            cons_sc_base, (sc_idx * 8 + n * 2) * 2048
                        )
                    for n in cutlass.range_constexpr(4):
                        st_global_v2_f32(r0_addr + Int64(n * 32), sc0[n, 0], sc0[n, 1])
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    sc1 = cute.make_rmem_tensor((4, 2), Float32)
                    for n in cutlass.range_constexpr(4):
                        sc1[n, 0], sc1[n, 1] = ld_shared_v2_f32_offset(
                            cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048
                        )
                    for n in cutlass.range_constexpr(4):
                        st_global_v2_f32(r1_addr + Int64(n * 32), sc1[n, 0], sc1[n, 1])
        return step_k128


    @cute.kernel
    def multiply_prefill_ws(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._ws_storage())
        ring = shared_ptr_to_u32(storage.words.data_ptr())
        bar_full = ring + Int32(self.ws_bar_off)
        bar_empty = bar_full + Int32(8 * _WS_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_WS_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        m_tiles = (rows + Int32(127)) // Int32(128)
        n_tiles = Int32(self.n // 128)
        total_tasks = m_tiles * n_tiles
        step_k128 = Int32(0)
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_WS_PRODUCER_REGS)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = (
                ring + Int32(_WS_A_STAGE_BYTES) + pw * Int32(512) + lane * Int32(8)
                if cutlass.const_expr(self.e4m3)
                else ring + Int32(_WS_A_STAGE_BYTES) + pw * Int32(1024) + lane * Int32(8)
            )
            off0 = Int64(0)
            off1 = Int64(0)
            off2 = Int64(0)
            off3 = Int64(0)
            shift0 = Int32(0)
            shift1 = Int32(0)
            if cutlass.const_expr(self.bits == 4):
                off0 = lane.to(Int64) * Int64(4)
                shift0 = (lane + Int32(31)) & Int32(31)
            elif cutlass.const_expr(self.bits < 4):
                ia, ib, shift0, _ = trellis256_lane_geom_bits(lane, 0, 8, self.bits)
                off0 = ia.to(Int64) * Int64(4)
                off1 = ib.to(Int64) * Int64(4)
                shift1 = shift0 + Int32(4 * self.bits)
            elif cutlass.const_expr(self.bits == 5):
                ib0, ib1, shift1, _ = trellis256_lane_geom_bits(lane, 0, 4, self.bits)
                ia0, ia1, shift0, _ = trellis256_lane_geom_bits(lane, 4, 4, self.bits)
                off0 = ia0.to(Int64) * Int64(4)
                off1 = ia1.to(Int64) * Int64(4)
                off2 = ib0.to(Int64) * Int64(4)
                off3 = ib1.to(Int64) * Int64(4)
            else:
                i0, i2, shift0, shift1 = trellis256_lane_geom_bits(lane, 0, 8, self.bits)
                i1 = i0 + Int32(1)
                i1 -= Int32(8 * self.bits) * (i1 >= Int32(8 * self.bits)).to(Int32)
                off0 = i0.to(Int64) * Int64(4)
                off1 = i1.to(Int64) * Int64(4)
                off2 = i2.to(Int64) * Int64(4)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            started = Int32(0)
            while task < total_tasks:
                g_m_base = (task // (n_tiles * Int32(4))) * Int32(4)
                rem = task - g_m_base * n_tiles
                nb = rem >> Int32(2)
                m_block = g_m_base + (rem & Int32(3))
                if g_m_base + Int32(4) > m_tiles:
                    tile_m = m_tiles - g_m_base
                    nb = rem // tile_m
                    m_block = g_m_base + (rem % tile_m)
                step_k128, started = self.ws_produce_tile(
                    m_block, nb, x_addr, payload_ptr, rows, pw, r_p, c_p,
                    smem_a_base, prod_b_base, bar_full, bar_empty,
                    off0, off1, off2, off3, shift0, shift1, step_k128, started,
                )
                task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(_WS_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = ring + m_warp * Int32(4096) + r_m * Int32(64) + ((Int32(2) + c_half) ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_b_base = (
                ring + Int32(_WS_A_STAGE_BYTES) + n_warp * Int32(512) + lane * Int32(8)
                if cutlass.const_expr(self.e4m3)
                else ring + Int32(_WS_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(8)
            )
            scales_ptr = scales.iterator.toint()
            output_ptr = output.iterator.toint()
            total = cute.make_rmem_tensor((4, 4, 4), Float32)
            out_lo = cute.make_rmem_tensor((max(1, self.ws_sc_m_start), 4, 4), Float32)
            while task < total_tasks:
                g_m_base = (task // (n_tiles * Int32(4))) * Int32(4)
                rem = task - g_m_base * n_tiles
                nb = rem >> Int32(2)
                m_block = g_m_base + (rem & Int32(3))
                if g_m_base + Int32(4) > m_tiles:
                    tile_m = m_tiles - g_m_base
                    nb = rem // tile_m
                    m_block = g_m_base + (rem % tile_m)
                step_k128 = self.ws_consume_tile(
                    total, out_lo, m_block, nb, scales_ptr, output_ptr, rows,
                    ring, cons_a_base0, cons_a_base1, cons_b_base,
                    bar_full, step_k128,
                )
                task += step


    @cute.kernel
    def multiply_prefill_ws_grouped(
        self,
        inputs: cute.Tensor,
        payloads: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
        scales: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
        outputs: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
        rows: Int32,
        rotation_id: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._ws_storage())
        ring = shared_ptr_to_u32(storage.words.data_ptr())
        bar_full = ring + Int32(self.ws_bar_off)
        bar_empty = bar_full + Int32(8 * _WS_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_WS_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        m_tiles = (rows + Int32(127)) // Int32(128)
        n_per_proj = Int32(self.n // 128)
        group_n_tiles = Int32(4 * (self.n // 128))
        total_tasks = m_tiles * group_n_tiles
        step_k128 = Int32(0)
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_WS_PRODUCER_REGS)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = (
                ring + Int32(_WS_A_STAGE_BYTES) + pw * Int32(512) + lane * Int32(8)
                if cutlass.const_expr(self.e4m3)
                else ring + Int32(_WS_A_STAGE_BYTES) + pw * Int32(1024) + lane * Int32(8)
            )
            off0 = Int64(0)
            off1 = Int64(0)
            off2 = Int64(0)
            off3 = Int64(0)
            shift0 = Int32(0)
            shift1 = Int32(0)
            if cutlass.const_expr(self.bits == 4):
                off0 = lane.to(Int64) * Int64(4)
                shift0 = (lane + Int32(31)) & Int32(31)
            elif cutlass.const_expr(self.bits < 4):
                ia, ib, shift0, _ = trellis256_lane_geom_bits(lane, 0, 8, self.bits)
                off0 = ia.to(Int64) * Int64(4)
                off1 = ib.to(Int64) * Int64(4)
                shift1 = shift0 + Int32(4 * self.bits)
            elif cutlass.const_expr(self.bits == 5):
                ib0, ib1, shift1, _ = trellis256_lane_geom_bits(lane, 0, 4, self.bits)
                ia0, ia1, shift0, _ = trellis256_lane_geom_bits(lane, 4, 4, self.bits)
                off0 = ia0.to(Int64) * Int64(4)
                off1 = ia1.to(Int64) * Int64(4)
                off2 = ib0.to(Int64) * Int64(4)
                off3 = ib1.to(Int64) * Int64(4)
            else:
                i0, i2, shift0, shift1 = trellis256_lane_geom_bits(lane, 0, 8, self.bits)
                i1 = i0 + Int32(1)
                i1 -= Int32(8 * self.bits) * (i1 >= Int32(8 * self.bits)).to(Int32)
                off0 = i0.to(Int64) * Int64(4)
                off1 = i1.to(Int64) * Int64(4)
                off2 = i2.to(Int64) * Int64(4)
            started = Int32(0)
            while task < total_tasks:
                g_m_base = (task // (group_n_tiles * Int32(4))) * Int32(4)
                rem = task - g_m_base * group_n_tiles
                global_nb = rem >> Int32(2)
                m_block = g_m_base + (rem & Int32(3))
                if g_m_base + Int32(4) > m_tiles:
                    tile_m = m_tiles - g_m_base
                    global_nb = rem // tile_m
                    m_block = g_m_base + (rem % tile_m)
                proj = global_nb // n_per_proj
                nb = global_nb % n_per_proj
                x_addr = inputs[rotation_id + proj]
                payload_ptr = select4(
                    proj, payloads[0].iterator.toint(), payloads[1].iterator.toint(),
                    payloads[2].iterator.toint(), payloads[3].iterator.toint(),
                )
                step_k128, started = self.ws_produce_tile(
                    m_block, nb, x_addr, payload_ptr, rows, pw, r_p, c_p,
                    smem_a_base, prod_b_base, bar_full, bar_empty,
                    off0, off1, off2, off3, shift0, shift1, step_k128, started,
                )
                task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(_WS_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = ring + m_warp * Int32(4096) + r_m * Int32(64) + ((Int32(2) + c_half) ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_b_base = (
                ring + Int32(_WS_A_STAGE_BYTES) + n_warp * Int32(512) + lane * Int32(8)
                if cutlass.const_expr(self.e4m3)
                else ring + Int32(_WS_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(8)
            )
            total = cute.make_rmem_tensor((4, 4, 4), Float32)
            out_lo = cute.make_rmem_tensor((max(1, self.ws_sc_m_start), 4, 4), Float32)
            while task < total_tasks:
                g_m_base = (task // (group_n_tiles * Int32(4))) * Int32(4)
                rem = task - g_m_base * group_n_tiles
                global_nb = rem >> Int32(2)
                m_block = g_m_base + (rem & Int32(3))
                if g_m_base + Int32(4) > m_tiles:
                    tile_m = m_tiles - g_m_base
                    global_nb = rem // tile_m
                    m_block = g_m_base + (rem % tile_m)
                proj = global_nb // n_per_proj
                nb = global_nb % n_per_proj
                scales_ptr = select4(
                    proj, scales[0].iterator.toint(), scales[1].iterator.toint(),
                    scales[2].iterator.toint(), scales[3].iterator.toint(),
                )
                output_ptr = select4(
                    proj, outputs[0].iterator.toint(), outputs[1].iterator.toint(),
                    outputs[2].iterator.toint(), outputs[3].iterator.toint(),
                )
                step_k128 = self.ws_consume_tile(
                    total, out_lo, m_block, nb, scales_ptr, output_ptr, rows,
                    ring, cons_a_base0, cons_a_base1, cons_b_base,
                    bar_full, step_k128,
                )
                task += step


    @cute.jit
    def call_grouped(self, inputs: cute.Tensor,
                     payloads: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                     scales: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                     partial: cute.Tensor,
                     outputs: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                     rows: Int32, rotation_id: Int32, cta_limit: Int32,
                     stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None and self.live_unsupported is not None):
            raise ValueError(f"NativeTrellisLinear live_rows_ptr: {self.live_unsupported}")
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) and rotation_id + Int32(3) < Int32(self.rotations) and cta_limit > Int32(0):
            if cutlass.const_expr(self.e4m3 and self.max_rows > _E4M3_DECODE_ROWS):
                if rows > Int32(_E4M3_DECODE_ROWS):
                    tiles = ((rows + Int32(127)) // Int32(128)) * Int32(4 * (self.n // 128))
                    self.multiply_prefill_ws_grouped(inputs, payloads, scales, outputs, rows, rotation_id).launch(
                        grid=(min(tiles, max(Int32(1), cta_limit // Int32(self.CTAS_PER_SM))), 1, 1),
                        block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
                        min_blocks_per_mp=1, stream=stream)
                else:
                    self._generic_grouped(inputs, payloads, scales, partial, outputs, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                self._generic_grouped(inputs, payloads, scales, partial, outputs, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def _generic_grouped(self, inputs: cute.Tensor,
                     payloads: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                     scales: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                     partial: cute.Tensor,
                     outputs: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                     rows: Int32, rotation_id: Int32, cta_limit: Int32,
                     stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) and rotation_id + Int32(3) < Int32(self.rotations) and cta_limit > Int32(0):
            group_tiles = Int32(4 * (self.n // 128) * self.splits)
            if cutlass.const_expr(self.max_rows >= _PREFILL_MIN_ROWS):
                if rows >= Int32(_PREFILL_MIN_ROWS):
                    prefill_tiles = Int32(4) * ((rows + Int32(_PREFILL_BM - 1)) // Int32(_PREFILL_BM)) * Int32(self.n // _PREFILL_BN)
                    self.multiply_prefill_grouped(inputs, payloads, scales, outputs, rows, rotation_id).launch(
                        grid=(min(prefill_tiles, max(Int32(1), cta_limit // Int32(4))), 1, 1),
                        block=(_PREFILL_CONSUMER_THREADS + _PREFILL_PRODUCER_THREADS, 1, 1),
                        min_blocks_per_mp=1, stream=stream)
                else:
                    if cutlass.const_expr(self.bits < 5):
                        self.multiply_grouped(inputs, payloads, scales, partial, rows, rotation_id, live_rows_ptr).launch(
                            grid=(min(((rows + Int32(15)) // Int32(16)) * group_tiles, cta_limit), 1, 1),
                            block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
                    elif rows <= Int32(_GROUPED_DECODE_ROWS):
                        self.multiply_wide_grouped(inputs, payloads, scales, partial, rows, rotation_id, 1, 8, live_rows_ptr).launch(
                            grid=(min(group_tiles, cta_limit), 1, 1),
                            block=(128, 1, 1), min_blocks_per_mp=4, stream=stream)
                    elif rows <= Int32(_GROUPED_WIDE2_ROWS):
                        self.multiply_wide_grouped(inputs, payloads, scales, partial, rows, rotation_id, 2, 4, live_rows_ptr).launch(
                            grid=(min(group_tiles, cta_limit), 1, 1),
                            block=(128, 1, 1), min_blocks_per_mp=4, stream=stream)
                    elif rows <= Int32(48):
                        self.multiply_wide_grouped(inputs, payloads, scales, partial, rows, rotation_id, 3, 8 if self.mul1 else 4, live_rows_ptr).launch(
                            grid=(min(group_tiles, cta_limit), 1, 1),
                            block=(128, 1, 1), min_blocks_per_mp=2 if self.mul1 else 3, stream=stream)
                    else:
                        self.multiply_wide_grouped(inputs, payloads, scales, partial, rows, rotation_id, 4, 4, live_rows_ptr).launch(
                            grid=(min(((rows + Int32(63)) // Int32(64)) * group_tiles, cta_limit), 1, 1),
                            block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
                    self.reduce_grouped(partial, outputs, rows, live_rows_ptr).launch(
                        grid=(min(rows * Int32(4 * (self.n // 128)), cta_limit), 1, 1),
                        block=(128, 1, 1), stream=stream)
            else:
                # Four resident CTAs cap each thread at 128 registers and
                # spill the live FITQ decoder's extra mask and tile state.
                live_fitq = self.fitq is not None and live_rows_ptr is not None and self.max_rows > LIVE_DECODE_MAX_ROWS
                if cutlass.const_expr(self.bits < 5):
                    self.multiply_grouped(inputs, payloads, scales, partial, rows, rotation_id, live_rows_ptr).launch(
                        grid=(min(((rows + Int32(15)) // Int32(16)) * group_tiles, cta_limit), 1, 1),
                        block=(128, 1, 1), min_blocks_per_mp=2 if live_fitq else self.min_blocks_per_mp, stream=stream)
                elif rows <= Int32(_GROUPED_DECODE_ROWS):
                    self.multiply_wide_grouped(inputs, payloads, scales, partial, rows, rotation_id, 1, 8, live_rows_ptr).launch(
                        grid=(min(group_tiles, cta_limit), 1, 1),
                        block=(128, 1, 1), min_blocks_per_mp=2 if live_fitq else 4, stream=stream)
                elif rows <= Int32(_GROUPED_WIDE2_ROWS):
                    self.multiply_wide_grouped(inputs, payloads, scales, partial, rows, rotation_id, 2, 4, live_rows_ptr).launch(
                        grid=(min(group_tiles, cta_limit), 1, 1),
                        block=(128, 1, 1), min_blocks_per_mp=2 if live_fitq else 4, stream=stream)
                elif rows <= Int32(48):
                    self.multiply_wide_grouped(inputs, payloads, scales, partial, rows, rotation_id, 3, 8 if self.mul1 else 4, live_rows_ptr).launch(
                        grid=(min(group_tiles, cta_limit), 1, 1),
                        block=(128, 1, 1), min_blocks_per_mp=2 if self.mul1 else 3, stream=stream)
                else:
                    self.multiply_wide_grouped(inputs, payloads, scales, partial, rows, rotation_id, 4, 4, live_rows_ptr).launch(
                        grid=(min(((rows + Int32(63)) // Int32(64)) * group_tiles, cta_limit), 1, 1),
                        block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
                self.reduce_grouped(partial, outputs, rows, live_rows_ptr).launch(
                    grid=(min(rows * Int32(4 * (self.n // 128)), cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)

    @cute.kernel
    def multiply_grouped(self, inputs: cute.Tensor,
                         payloads: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                         scales: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                         partial: cute.Tensor, rows: Int32, rotation_id: Int32,
                         live_rows_ptr: cute.Pointer | None = None):
        bucket_rows = rows
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        lane, warp = Int32(tid) & Int32(31), Int32(tid) >> Int32(5)
        tiles = Int32(self.n // 128 * self.splits)
        group_tiles = Int32(4 * (self.n // 128) * self.splits)
        while task < ((rows + Int32(15)) // Int32(16)) * group_tiles:
            group = task // group_tiles
            policy = weight_stream_policy((group + Int32(1) == (rows + Int32(15)) // Int32(16)).to(Int32))
            rem = task % group_tiles
            proj = rem // tiles
            tile_in_proj = rem % tiles
            split = tile_in_proj % Int32(self.splits)
            nb = tile_in_proj // Int32(self.splits)
            x = inputs[rotation_id + proj]
            payload_ptr = select4(
                proj, payloads[0].iterator.toint(), payloads[1].iterator.toint(),
                payloads[2].iterator.toint(), payloads[3].iterator.toint(),
            )
            scales_ptr = select4(
                proj, scales[0].iterator.toint(), scales[1].iterator.toint(),
                scales[2].iterator.toint(), scales[3].iterator.toint(),
            )
            proj_partial = proj.to(Int64) * (bucket_rows.to(Int64) * Int64(self.splits * self.n))
            row0 = group * Int32(16) + lane // Int32(4)
            row1 = row0 + Int32(8)
            total = cute.make_rmem_tensor((4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((4, 4), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        k = kb * Int32(128) + Int32(k16 * 16) + (lane & Int32(3)) * Int32(2)
                        a0, a1, a2, a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if row0 < rows:
                            addr = x + (row0.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a0, a2 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        if row1 < rows:
                            addr = x + (row1.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a1, a3 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        for n16 in cutlass.range_constexpr(2):
                            tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + Int32(k16)) * Int32(8) + warp * Int32(2) + Int32(n16)
                            if cutlass.const_expr(self.input_units):
                                tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + Int32(k16 * 8) + warp * Int32(2) + Int32(n16)
                            b0, b1, b2, b3 = decode_tile(payload_ptr, tile, lane, self.bits, self.e4m3, self.codec, policy)
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3],
                                a0, a1, a2, a3, b0, b1)
                            acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3],
                                a0, a1, a2, a3, b2, b3)
                            acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3] = d0, d1, d2, d3
                    scale = _side_value(scales_ptr, kb)
                    for n in cutlass.range_constexpr(4):
                        for v in cutlass.range_constexpr(4):
                            total[n, v] = total[n, v] + acc[n, v] * scale
            if cutlass.const_expr(self.fitq_quad):
                # FITQ 2.0 option C: the lane's outputs of an n16 tile are 4c .. 4c+3 (one quad per row).
                for n16 in cutlass.range_constexpr(2):
                    col = nb * Int32(128) + warp * Int32(32) + Int32(n16 * 16) + (lane & Int32(3)) * Int32(4)
                    base = proj_partial + (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                    p_addr = partial.iterator.toint() + base * Int64(4)
                    if row0 < rows:
                        st_global_v4_f32(p_addr, total[2 * n16, 0], total[2 * n16 + 1, 0],
                                         total[2 * n16, 1], total[2 * n16 + 1, 1])
                    if row1 < rows:
                        st_global_v4_f32(p_addr + Int64(8 * self.splits * self.n * 4), total[2 * n16, 2],
                                         total[2 * n16 + 1, 2], total[2 * n16, 3], total[2 * n16 + 1, 3])
            else:
                for n in cutlass.range_constexpr(4):
                    col = nb * Int32(128) + warp * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                    base = proj_partial + (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                    if row0 < rows:
                        partial[base], partial[base + Int64(1)] = total[n, 0], total[n, 1]
                    if row1 < rows:
                        base += Int64(8 * self.splits * self.n)
                        partial[base], partial[base + Int64(1)] = total[n, 2], total[n, 3]
            task += step

    @cute.kernel
    def multiply_wide_grouped(self, inputs: cute.Tensor,
                              payloads: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                              scales: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                              partial: cute.Tensor, rows: Int32, rotation_id: Int32,
                              active: cutlass.Constexpr, unroll_k16: cutlass.Constexpr,
                              live_rows_ptr: cute.Pointer | None = None):
        bucket_rows = rows
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)
        M = 16 * active
        M_PAD = M + 1
        tiles = Int32(self.n // 128 * self.splits)
        group_tiles = Int32(4 * (self.n // 128) * self.splits)
        limit = group_tiles if cutlass.const_expr(active < 4) else ((rows + Int32(M - 1)) // Int32(M)) * group_tiles
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(active))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)
        while task < limit:
            group = Int32(0) if cutlass.const_expr(active < 4) else task // group_tiles
            last_reader = Int32(1)
            if cutlass.const_expr(active == 4):
                last_reader = (group + Int32(1) == (rows + Int32(M - 1)) // Int32(M)).to(Int32)
            policy = weight_stream_policy(last_reader)
            rem = task if cutlass.const_expr(active < 4) else task % group_tiles
            proj = rem // tiles
            tile_in_proj = rem % tiles
            split = tile_in_proj % Int32(self.splits)
            nb = tile_in_proj // Int32(self.splits)
            total = cute.make_rmem_tensor((active, 4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    x = inputs[rotation_id + proj]
                    k_col = kb * Int32(128) + c * Int32(8)
                    for s in cutlass.range_constexpr(2 * active):
                        row = r_grp + Int32(s * 8) if cutlass.const_expr(active < 4) else group * Int32(M) + r_grp + Int32(s * 8)
                        v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if cutlass.const_expr(active in (2, 3) and s < 2 * (active - 1) and live_rows_ptr is None):
                            v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2))
                        else:
                            if row < rows:
                                v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                    x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2))
                        st_shared_v4_u32(sx_store + Int32(s * 8 * 16), v0, v1, v2, v3)
                    cute.arch.sync_threads()
                    scale = _side_value(select4(
                        proj, scales[0].iterator.toint(), scales[1].iterator.toint(),
                        scales[2].iterator.toint(), scales[3].iterator.toint(),
                    ), kb)
                    payload_ptr = select4(
                        proj, payloads[0].iterator.toint(), payloads[1].iterator.toint(),
                        payloads[2].iterator.toint(), payloads[3].iterator.toint(),
                    )
                    if cutlass.const_expr(live_rows_ptr is not None and self.bits in (6, 8)):
                        # Grouped live decode rejects sharded_side != 1 in live_rows_unsupported.
                        prev_lane = (lane + Int32(31)) & Int32(31)
                        tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + warp * Int32(2)
                        if cutlass.const_expr(self.bits == 6 and self.fitq is not None):
                            # FITQ 2.0 fq6: _decode_k6_pair_shfl adds the lane's staged word offsets.
                            shift = Int32(0)
                            w_kb = payload_ptr + tile_kb.to(Int64) * Int64(192)
                        elif cutlass.const_expr(self.bits == 6):
                            idx0 = (lane >> Int32(1)) * Int32(3) + (lane & Int32(1))
                            shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
                            w_kb = payload_ptr + idx0.to(Int64) * Int64(4) + tile_kb.to(Int64) * Int64(192)
                        else:
                            w_kb = payload_ptr + lane.to(Int64) * Int64(8) + tile_kb.to(Int64) * Int64(256)
                        for n16 in cutlass.range_constexpr(2):
                            acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                            acc.fill(Float32(0.0))
                            if cutlass.const_expr(unroll_k16 == 8):
                                for k16 in cutlass.range_constexpr(8):
                                    if cutlass.const_expr(self.bits == 6):
                                        b0, b1, b2, b3 = _decode_k6_pair_shfl(
                                            w_kb, (k16 * 8 + n16) * 192, prev_lane, shift,
                                            self.e4m3, self.codec, self.input_bf16, policy)
                                    else:
                                        u0, u1 = _ld_l2_v2_off_pf(w_kb, (k16 * 8 + n16) * 256, policy)
                                        b0, b1, b2, b3 = _decode_k8_words_shfl(
                                            u0, u1, prev_lane, self.e4m3, self.codec, self.input_bf16)
                                    for mb in cutlass.range_constexpr(active):
                                        a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                        a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                        a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                        a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1)
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3)
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            else:
                                for ko in cutlass.range(8 // unroll_k16, unroll=1):
                                    sx_k = sx_read + ko * Int32(2 * unroll_k16 * M_PAD * 16)
                                    w_ko = w_kb + (ko * Int32(unroll_k16 * 8) + Int32(n16)).to(Int64) * Int64(32 * self.bits)
                                    for ki in cutlass.range_constexpr(unroll_k16):
                                        if cutlass.const_expr(self.bits == 6):
                                            b0, b1, b2, b3 = _decode_k6_pair_shfl(
                                                w_ko, ki * 8 * 192, prev_lane, shift,
                                                self.e4m3, self.codec, self.input_bf16, policy)
                                        else:
                                            u0, u1 = _ld_l2_v2_off_pf(w_ko, ki * 2048, policy)
                                            b0, b1, b2, b3 = _decode_k8_words_shfl(
                                                u0, u1, prev_lane, self.e4m3, self.codec, self.input_bf16)
                                        for mb in cutlass.range_constexpr(active):
                                            a0 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16) * 16))
                                            a1 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16 + 8) * 16))
                                            a2 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16) * 16))
                                            a3 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16 + 8) * 16))
                                            d0, d1, d2, d3 = self.mma_ready(
                                                acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                                a0, a1, a2, a3, b0, b1)
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                            d0, d1, d2, d3 = self.mma_ready(
                                                acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                                a0, a1, a2, a3, b2, b3)
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            for mb in cutlass.range_constexpr(active):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, 2 * n16, v] = total[mb, 2 * n16, v] + acc[mb, 0, v] * scale
                                    total[mb, 2 * n16 + 1, v] = total[mb, 2 * n16 + 1, v] + acc[mb, 1, v] * scale
                    else:
                        for n16 in cutlass.range_constexpr(2):
                            acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                            acc.fill(Float32(0.0))
                            if cutlass.const_expr(unroll_k16 == 8):
                                for k16 in cutlass.range_constexpr(8):
                                    tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + Int32(k16)) * Int32(8) + warp * Int32(2) + Int32(n16)
                                    if cutlass.const_expr(self.input_units):
                                        tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + Int32(k16 * 8) + warp * Int32(2) + Int32(n16)
                                    b0, b1, b2, b3 = decode_tile(payload_ptr, tile, lane, self.bits, self.e4m3, self.codec, policy)
                                    for mb in cutlass.range_constexpr(active):
                                        a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                        a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                        a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                        a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                        d0, d1, d2, d3 = self.mma(
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1)
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = self.mma(
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3)
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            else:
                                for ko in cutlass.range(8 // unroll_k16, unroll=1):
                                    sx_k = sx_read + ko * Int32(2 * unroll_k16 * M_PAD * 16)
                                    for ki in cutlass.range_constexpr(unroll_k16):
                                        k16 = ko * Int32(unroll_k16) + Int32(ki)
                                        tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + k16) * Int32(8) + warp * Int32(2) + Int32(n16)
                                        if cutlass.const_expr(self.input_units):
                                            tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + k16 * Int32(8) + warp * Int32(2) + Int32(n16)
                                        b0, b1, b2, b3 = decode_tile(payload_ptr, tile, lane, self.bits, self.e4m3, self.codec, policy)
                                        for mb in cutlass.range_constexpr(active):
                                            a0 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16) * 16))
                                            a1 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16 + 8) * 16))
                                            a2 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16) * 16))
                                            a3 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16 + 8) * 16))
                                            d0, d1, d2, d3 = self.mma(
                                                acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                                a0, a1, a2, a3, b0, b1)
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                            d0, d1, d2, d3 = self.mma(
                                                acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                                a0, a1, a2, a3, b2, b3)
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            for mb in cutlass.range_constexpr(active):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, 2 * n16, v] = total[mb, 2 * n16, v] + acc[mb, 0, v] * scale
                                    total[mb, 2 * n16 + 1, v] = total[mb, 2 * n16 + 1, v] + acc[mb, 1, v] * scale
                    cute.arch.sync_threads()
            proj_partial = proj.to(Int64) * (bucket_rows.to(Int64) * Int64(self.splits * self.n))
            row_base = (lane >> Int32(2)) if cutlass.const_expr(active < 4) else group * Int32(M) + (lane >> Int32(2))
            for mb in cutlass.range_constexpr(active):
                row0 = row_base + Int32(mb * 16)
                row1 = row0 + Int32(8)
                if cutlass.const_expr(self.fitq_quad):
                    # FITQ 2.0 option C: the lane's outputs of an n16 tile are 4c .. 4c+3 (one quad per row).
                    for n16 in cutlass.range_constexpr(2):
                        col = nb * Int32(128) + warp * Int32(32) + Int32(n16 * 16) + (lane & Int32(3)) * Int32(4)
                        base = proj_partial + (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                        p_addr = partial.iterator.toint() + base * Int64(4)
                        p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                        i0, i1 = 2 * n16, 2 * n16 + 1
                        if cutlass.const_expr(active < 4 and mb < active - 1 and live_rows_ptr is None):
                            st_global_v4_f32(p_addr, total[mb, i0, 0], total[mb, i1, 0], total[mb, i0, 1], total[mb, i1, 1])
                            st_global_v4_f32(p_addr1, total[mb, i0, 2], total[mb, i1, 2], total[mb, i0, 3], total[mb, i1, 3])
                        else:
                            if row0 < rows:
                                st_global_v4_f32(p_addr, total[mb, i0, 0], total[mb, i1, 0],
                                                 total[mb, i0, 1], total[mb, i1, 1])
                            if row1 < rows:
                                st_global_v4_f32(p_addr1, total[mb, i0, 2], total[mb, i1, 2],
                                                 total[mb, i0, 3], total[mb, i1, 3])
                else:
                    for n in cutlass.range_constexpr(4):
                        col = nb * Int32(128) + warp * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                        base = proj_partial + (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                        if cutlass.const_expr(active < 4 and mb < active - 1 and live_rows_ptr is None):
                            partial[base], partial[base + Int64(1)] = total[mb, n, 0], total[mb, n, 1]
                            base += Int64(8 * self.splits * self.n)
                            partial[base], partial[base + Int64(1)] = total[mb, n, 2], total[mb, n, 3]
                        else:
                            if row0 < rows:
                                partial[base], partial[base + Int64(1)] = total[mb, n, 0], total[mb, n, 1]
                            if row1 < rows:
                                base += Int64(8 * self.splits * self.n)
                                partial[base], partial[base + Int64(1)] = total[mb, n, 2], total[mb, n, 3]
            task += step

    @cute.kernel
    def reduce_grouped(self, partial: cute.Tensor,
                       outputs: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                       rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        bucket_rows = rows
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        n_blocks = Int32(self.n // 128)
        group_blocks = Int32(4 * (self.n // 128))
        while task < rows * group_blocks:
            row = task // group_blocks
            rem = task % group_blocks
            proj = rem // n_blocks
            col = (rem % n_blocks) * Int32(128) + Int32(tid)
            proj_partial = proj.to(Int64) * (bucket_rows.to(Int64) * Int64(self.splits * self.n))
            total = Float32(0.0)
            for split in cutlass.range_constexpr(self.splits):
                total += partial[proj_partial + (row.to(Int64) * Int64(self.splits) + Int64(split)) * Int64(self.n) + col.to(Int64)]
            out_idx = row.to(Int64) * Int64(self.n) + col.to(Int64)
            if proj == Int32(0):
                outputs[0][out_idx] = total
            elif proj == Int32(1):
                outputs[1][out_idx] = total
            elif proj == Int32(2):
                outputs[2][out_idx] = total
            else:
                outputs[3][out_idx] = total
            task += step


    @cute.jit
    def mma_ready(self, d0: Float32, d1: Float32, d2: Float32, d3: Float32,
                  a0: Uint32, a1: Uint32, a2: Uint32, a3: Uint32,
                  b0: Uint32, b1: Uint32):
        if cutlass.const_expr(self.input_bf16):
            return bf16_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)
        else:
            return f16_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)

    @cute.kernel
    def multiply_k6_pair(self, inputs: cute.Tensor, payload: cute.Tensor,
                            scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                            rows: Int32, rotation_id: Int32, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        lane, warp = Int32(tid) & Int32(31), Int32(tid) >> Int32(5)
        x = inputs[rotation_id]
        while task < ((rows + Int32(15)) // Int32(16)) * Int32(self.n // (32 * self.decode_cta_warps) * self.splits):
            split = task % Int32(self.splits)
            tile_n = (task // Int32(self.splits)) % Int32(self.n // (32 * self.decode_cta_warps))
            nb = tile_n // Int32(4 // self.decode_cta_warps)
            warp_n = warp + (tile_n % Int32(4 // self.decode_cta_warps)) * Int32(self.decode_cta_warps)
            group = task // Int32(self.splits * (self.n // (32 * self.decode_cta_warps)))
            policy = weight_stream_policy((group + Int32(1) == (rows + Int32(15)) // Int32(16)).to(Int32))
            row0 = group * Int32(16) + lane // Int32(4)
            row1 = row0 + Int32(8)
            total = cute.make_rmem_tensor((4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((4, 4), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        k = kb * Int32(128) + Int32(k16 * 16) + (lane & Int32(3)) * Int32(2)
                        a0, a1, a2, a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if row0 < rows:
                            addr = x + (row0.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a0, a2 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        if row1 < rows:
                            addr = x + (row1.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a1, a3 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        for n16 in cutlass.range_constexpr(2):
                            tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + Int32(k16)) * Int32(8) + warp_n * Int32(2) + Int32(n16)
                            if cutlass.const_expr(self.input_units):
                                tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + Int32(k16 * 8) + warp_n * Int32(2) + Int32(n16)
                            b0, b1, b2, b3 = decode_k6_pair(payload.iterator.toint(), tile, lane, self.e4m3, self.mul1, policy)
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3],
                                a0, a1, a2, a3, b0, b1)
                            acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3],
                                a0, a1, a2, a3, b2, b3)
                            acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3] = d0, d1, d2, d3
                    scale = _side_value(scales.iterator.toint(), kb)
                    for n in cutlass.range_constexpr(4):
                        for v in cutlass.range_constexpr(4):
                            total[n, v] = total[n, v] + acc[n, v] * scale
            for n in cutlass.range_constexpr(4):
                col = nb * Int32(128) + warp_n * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                base = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                if row0 < rows:
                    partial[base], partial[base + Int64(1)] = total[n, 0], total[n, 1]
                    if cutlass.const_expr(self.splits == 1):
                        output[base], output[base + Int64(1)] = Float32(0.0) + total[n, 0], Float32(0.0) + total[n, 1]
                if row1 < rows:
                    base += Int64(8 * self.splits * self.n)
                    partial[base], partial[base + Int64(1)] = total[n, 2], total[n, 3]
                    if cutlass.const_expr(self.splits == 1):
                        output[base], output[base + Int64(1)] = Float32(0.0) + total[n, 2], Float32(0.0) + total[n, 3]
            task += step

    @cute.kernel
    def multiply_k6_wide(self, inputs: cute.Tensor, payload: cute.Tensor,
                          scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                          rows: Int32, rotation_id: Int32,
                          active: cutlass.Constexpr, unroll_k16: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)
        x = inputs[rotation_id]
        idx0 = (lane >> Int32(1)) * Int32(3) + (lane & Int32(1))
        w_base = payload.iterator.toint() + idx0.to(Int64) * Int64(4)
        prev_lane = (lane + Int32(31)) & Int32(31)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        M = 16 * active
        M_PAD = M + 1
        tiles = Int32(self.n // 128 * self.splits)
        limit = tiles if cutlass.const_expr(active < 4) else ((rows + Int32(M - 1)) // Int32(M)) * tiles
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(active))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)
        while task < limit:
            split = task % Int32(self.splits)
            nb = (task // Int32(self.splits)) % Int32(self.n // 128)
            group = Int32(0) if cutlass.const_expr(active < 4) else task // tiles
            last_reader = Int32(1)
            if cutlass.const_expr(active == 4):
                last_reader = (group + Int32(1) == (rows + Int32(M - 1)) // Int32(M)).to(Int32)
            policy = weight_stream_policy(last_reader)
            row_base = (lane >> Int32(2)) if cutlass.const_expr(active < 4) else group * Int32(M) + (lane >> Int32(2))
            total = cute.make_rmem_tensor((active, 4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    k_col = kb * Int32(128) + c * Int32(8)
                    for s in cutlass.range_constexpr(2 * active):
                        row = r_grp + Int32(s * 8) if cutlass.const_expr(active < 4) else group * Int32(M) + r_grp + Int32(s * 8)
                        v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if cutlass.const_expr(active in (2, 3) and s < 2 * (active - 1)):
                            v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2))
                        else:
                            if row < rows:
                                v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                    x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2))
                        st_shared_v4_u32(sx_store + Int32(s * 8 * 16), v0, v1, v2, v3)
                    cute.arch.sync_threads()
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + warp * Int32(2)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + warp * Int32(2)
                    w_kb = w_base + tile_kb.to(Int64) * Int64(192)
                    if cutlass.const_expr(active <= 2):
                        acc = cute.make_rmem_tensor((active, 4, 4), Float32)
                        acc.fill(Float32(0.0))
                        for k16 in cutlass.range_constexpr(8):
                            a = cute.make_rmem_tensor((active, 4), Uint32)
                            for mb in cutlass.range_constexpr(active):
                                a[mb, 0] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                a[mb, 1] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                a[mb, 2] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                a[mb, 3] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                            for n16 in cutlass.range_constexpr(2):
                                if cutlass.const_expr(self.splits >= 16):
                                    b0, b1, b2, b3 = _decode_k6_pair_shfl(
                                        w_kb, (k16 * 8 + n16) * 192, prev_lane, shift,
                                        self.e4m3, self.mul1, self.input_bf16, policy)
                                    for mb in cutlass.range_constexpr(active):
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3],
                                            a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b0, b1)
                                        acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3],
                                            a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b2, b3)
                                        acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3] = d0, d1, d2, d3
                                else:
                                    tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + Int32(k16)) * Int32(8) + warp * Int32(2) + Int32(n16)
                                    if cutlass.const_expr(self.input_units):
                                        tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + Int32(k16 * 8) + warp * Int32(2) + Int32(n16)
                                    b0, b1, b2, b3 = decode_k6_pair(payload.iterator.toint(), tile, lane, self.e4m3, self.mul1, policy)
                                    if cutlass.const_expr(self.input_bf16):
                                        b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
                                        b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
                                    for mb in cutlass.range_constexpr(active):
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3],
                                            a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b0, b1)
                                        acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3],
                                            a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b2, b3)
                                        acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3] = d0, d1, d2, d3
                        scale = _side_value(scales.iterator.toint(), kb)
                        for mb in cutlass.range_constexpr(active):
                            for n in cutlass.range_constexpr(4):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, n, v] = total[mb, n, v] + acc[mb, n, v] * scale
                    elif cutlass.const_expr(active == 3):
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n16 in cutlass.range_constexpr(2):
                            acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                            acc.fill(Float32(0.0))
                            for k16 in cutlass.range_constexpr(8):
                                b0, b1, b2, b3 = _decode_k6_pair_shfl(
                                    w_kb, (k16 * 8 + n16) * 192, prev_lane, shift,
                                    self.e4m3, self.mul1, self.input_bf16, policy)
                                for mb in cutlass.range_constexpr(active):
                                    a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                    a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                    a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                    a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                                    d0, d1, d2, d3 = self.mma_ready(
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                        a0, a1, a2, a3, b0, b1)
                                    acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = self.mma_ready(
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                        a0, a1, a2, a3, b2, b3)
                                    acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            for mb in cutlass.range_constexpr(active):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, 2 * n16, v] = total[mb, 2 * n16, v] + acc[mb, 0, v] * scale
                                    total[mb, 2 * n16 + 1, v] = total[mb, 2 * n16 + 1, v] + acc[mb, 1, v] * scale
                    else:
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n16 in cutlass.range_constexpr(2):
                            acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                            acc.fill(Float32(0.0))
                            for ko in cutlass.range(8 // unroll_k16, unroll=1):
                                sx_k = sx_read + ko * Int32(2 * unroll_k16 * M_PAD * 16)
                                w_ko = w_kb + (ko * Int32(unroll_k16 * 8) + Int32(n16)).to(Int64) * Int64(192)
                                for ki in cutlass.range_constexpr(unroll_k16):
                                    b0, b1, b2, b3 = _decode_k6_pair_shfl(
                                        w_ko, ki * 8 * 192, prev_lane, shift,
                                        self.e4m3, self.mul1, self.input_bf16, policy)
                                    for mb in cutlass.range_constexpr(active):
                                        a0 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16) * 16))
                                        a1 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16 + 8) * 16))
                                        a2 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16) * 16))
                                        a3 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16 + 8) * 16))
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1)
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3)
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            for mb in cutlass.range_constexpr(active):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, 2 * n16, v] = total[mb, 2 * n16, v] + acc[mb, 0, v] * scale
                                    total[mb, 2 * n16 + 1, v] = total[mb, 2 * n16 + 1, v] + acc[mb, 1, v] * scale
                    cute.arch.sync_threads()
            for mb in cutlass.range_constexpr(active):
                row0 = row_base + Int32(mb * 16)
                row1 = row0 + Int32(8)
                for n in cutlass.range_constexpr(4):
                    col = nb * Int32(128) + warp * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                    base = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                    t0, t1, t2, t3 = total[mb, n, 0], total[mb, n, 1], total[mb, n, 2], total[mb, n, 3]
                    if cutlass.const_expr(active < 4 and mb < active - 1 and live_rows_ptr is None):
                        partial[base], partial[base + Int64(1)] = t0, t1
                        if cutlass.const_expr(self.splits == 1 and active != 2):
                            output[base], output[base + Int64(1)] = Float32(0.0) + t0, Float32(0.0) + t1
                        base += Int64(8 * self.splits * self.n)
                        partial[base], partial[base + Int64(1)] = t2, t3
                        if cutlass.const_expr(self.splits == 1 and active != 2):
                            output[base], output[base + Int64(1)] = Float32(0.0) + t2, Float32(0.0) + t3
                    else:
                        if row0 < rows:
                            partial[base], partial[base + Int64(1)] = t0, t1
                            if cutlass.const_expr(self.splits == 1 and active != 2):
                                output[base], output[base + Int64(1)] = Float32(0.0) + t0, Float32(0.0) + t1
                        if row1 < rows:
                            base += Int64(8 * self.splits * self.n)
                            partial[base], partial[base + Int64(1)] = t2, t3
                            if cutlass.const_expr(self.splits == 1 and active != 2):
                                output[base], output[base + Int64(1)] = Float32(0.0) + t2, Float32(0.0) + t3
            task += step

    @cute.jit
    def _prefill_produce_tile_k6(self, p_tid: Int32, base: Int32,
                              x_ptr: Int64, payload_ptr: Int64,
                              rows: Int32, m0: Int32, nb64: Int32,
                              stage_cnt: Int32) -> Int32:
        w_tile_bytes = 256 if self.e4m3 else 512
        a_stage_bytes = _PREFILL_BM * 64 * 2
        stage_bytes = a_stage_bytes + 16 * w_tile_bytes
        bar_full = base + Int32(_K8_PREFILL_STAGES * stage_bytes)
        bar_empty = bar_full + Int32(8 * _K8_PREFILL_STAGES)
        lane, pw = p_tid & Int32(31), p_tid >> Int32(5)
        r0, c = p_tid >> Int32(3), p_tid & Int32(7)
        sa_lane_off = r0 * Int32(128) + ((c ^ (r0 & Int32(7))) << Int32(4))
        sw_pw_off = Int32(a_stage_bytes) + pw * Int32(w_tile_bytes) + lane * Int32(8 if self.e4m3 else 16)
        nb128 = nb64 >> Int32(1)
        n16_in_128 = (nb64 & Int32(1)) * Int32(4) + pw
        tile_init = nb128 * Int32(64 if self.input_units else (self.k // 16 * 8)) + n16_in_128
        kb_w_stride = Int64((self.n // 2 if self.input_units else 64) * 32 * 6)
        w_tile_base = payload_ptr + tile_init.to(Int64) * Int64(192)
        prev_lane = (lane + Int32(31)) & Int32(31)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        idx0 = (lane >> Int32(1)) * Int32(3) + (lane & Int32(1))
        p0_cur = w_tile_base + idx0.to(Int64) * Int64(4)
        fq_consts = fq_delta = None
        if cutlass.const_expr(self.fitq is not None):
            # FITQ 2.0 fq6: the lane's staged (c0, c1) pair at p0 and (f0, f1) pair at p0 + fq_delta (option C).
            fq_first, fq_second = fitq2_lane_word_offsets(lane, self.fitq)
            p0_cur = w_tile_base + fq_first.to(Int64)
            fq_delta = (fq_second - fq_first).to(Int64)
            fq_consts = fitq2_lane_consts(lane, self.fitq)
        rem_rows = rows - (m0 + r0)
        x_cur = x_ptr + (m0 + r0).to(Int64) * Int64(self.k * 2) + (c * Int32(8)).to(Int64) * Int64(2)
        w_words = 4 if self.fitq is not None else 2
        w_s0 = cute.make_rmem_tensor((4, w_words), Uint32)
        w_s1 = cute.make_rmem_tensor((4, w_words), Uint32)
        for k16_in_64 in cutlass.range_constexpr(4):
            off0 = k16_in_64 * 1536
            off1 = (4 + k16_in_64) * 1536
            if cutlass.const_expr(self.fitq is not None):
                w_s0[k16_in_64, 0], w_s0[k16_in_64, 1] = _ld_global_nc_v2_u32_offset(p0_cur, off0)
                w_s0[k16_in_64, 2], w_s0[k16_in_64, 3] = _ld_global_nc_v2_u32_offset(p0_cur + fq_delta, off0)
                w_s1[k16_in_64, 0], w_s1[k16_in_64, 1] = _ld_global_nc_v2_u32_offset(p0_cur, off1)
                w_s1[k16_in_64, 2], w_s1[k16_in_64, 3] = _ld_global_nc_v2_u32_offset(p0_cur + fq_delta, off1)
            else:
                w_s0[k16_in_64, 0] = _ld_global_nc_u32_offset(p0_cur, off0)
                w_s0[k16_in_64, 1] = _ld_global_nc_u32_offset(p0_cur, off0 + 4)
                w_s1[k16_in_64, 0] = _ld_global_nc_u32_offset(p0_cur, off1)
                w_s1[k16_in_64, 1] = _ld_global_nc_u32_offset(p0_cur, off1 + 4)
        sa_base0 = base + sa_lane_off
        sw_base0 = base + sw_pw_off
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            pair_idx = stage_cnt & Int32(1)
            phase = ((stage_cnt >> Int32(1)) & Int32(1)) ^ Int32(1)
            pair_bytes = pair_idx * Int32(2 * stage_bytes)
            pair_bar = pair_idx * Int32(16)
            sa_pair = sa_base0 + pair_bytes
            sw_pair = sw_base0 + pair_bytes
            bf_pair = bar_full + pair_bar
            be_pair = bar_empty + pair_bar
            prev_pair_bf = bar_full + (pair_idx ^ Int32(1)) * Int32(16) + Int32(8)
            _mbar_wait(be_pair, phase)
            for i in cutlass.range_constexpr(8):
                _cp_async4_zfill_offset(
                    sa_pair, i * 2048,
                    x_cur, i * 32 * self.k, rem_rows, i * 16)
            _cp_async_commit()
            for k16_in_64 in cutlass.range_constexpr(4):
                if cutlass.const_expr(self.fitq is not None):
                    b0, b1, b2, b3 = fitq2_split_decode(
                        w_s0[k16_in_64, 0], w_s0[k16_in_64, 1], w_s0[k16_in_64, 2], w_s0[k16_in_64, 3],
                        fq_consts, self.fitq, "f16")
                else:
                    wa, wb = _k6_align_shfl(w_s0[k16_in_64, 0], w_s0[k16_in_64, 1], prev_lane, shift)
                    if cutlass.const_expr(self.mul1):
                        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, 6)
                    else:
                        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, 6)
                if cutlass.const_expr(self.e4m3):
                    e01 = _f16x2x2_to_e4m3x4(b0, b1)
                    e23 = _f16x2x2_to_e4m3x4(b2, b3)
                    _st_shared_v2_u32_offset(sw_pair, k16_in_64 * 4 * w_tile_bytes, e01, e23)
                else:
                    if cutlass.const_expr(self.input_bf16):
                        b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
                        b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
                    _st_shared_v4_u32_offset(sw_pair, k16_in_64 * 4 * w_tile_bytes, b0, b1, b2, b3)
            if stage_cnt > Int32(0):
                _cp_async_wait_n(1)
                _mbar_arrive(prev_pair_bf)
            if kb + Int32(1) < num_kb:
                p0_cur = p0_cur + kb_w_stride
            for k16_in_64 in cutlass.range_constexpr(4):
                off0 = k16_in_64 * 1536
                if cutlass.const_expr(self.fitq is not None):
                    w_s0[k16_in_64, 0], w_s0[k16_in_64, 1] = _ld_global_nc_v2_u32_offset(p0_cur, off0)
                    w_s0[k16_in_64, 2], w_s0[k16_in_64, 3] = _ld_global_nc_v2_u32_offset(p0_cur + fq_delta, off0)
                else:
                    w_s0[k16_in_64, 0] = _ld_global_nc_u32_offset(p0_cur, off0)
                    w_s0[k16_in_64, 1] = _ld_global_nc_u32_offset(p0_cur, off0 + 4)

            _mbar_wait(be_pair + Int32(8), phase)
            for i in cutlass.range_constexpr(8):
                _cp_async4_zfill_offset(
                    sa_pair, stage_bytes + i * 2048,
                    x_cur, 128 + i * 32 * self.k, rem_rows, i * 16)
            _cp_async_commit()
            x_cur = x_cur + Int64(256)
            for k16_in_64 in cutlass.range_constexpr(4):
                if cutlass.const_expr(self.fitq is not None):
                    b0, b1, b2, b3 = fitq2_split_decode(
                        w_s1[k16_in_64, 0], w_s1[k16_in_64, 1], w_s1[k16_in_64, 2], w_s1[k16_in_64, 3],
                        fq_consts, self.fitq, "f16")
                else:
                    wa, wb = _k6_align_shfl(w_s1[k16_in_64, 0], w_s1[k16_in_64, 1], prev_lane, shift)
                    if cutlass.const_expr(self.mul1):
                        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, 6)
                    else:
                        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, 6)
                if cutlass.const_expr(self.e4m3):
                    e01 = _f16x2x2_to_e4m3x4(b0, b1)
                    e23 = _f16x2x2_to_e4m3x4(b2, b3)
                    _st_shared_v2_u32_offset(sw_pair, stage_bytes + k16_in_64 * 4 * w_tile_bytes, e01, e23)
                else:
                    if cutlass.const_expr(self.input_bf16):
                        b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
                        b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
                    _st_shared_v4_u32_offset(sw_pair, stage_bytes + k16_in_64 * 4 * w_tile_bytes, b0, b1, b2, b3)
            _cp_async_wait_n(1)
            _mbar_arrive(bf_pair)
            for k16_in_64 in cutlass.range_constexpr(4):
                off1 = (4 + k16_in_64) * 1536
                if cutlass.const_expr(self.fitq is not None):
                    w_s1[k16_in_64, 0], w_s1[k16_in_64, 1] = _ld_global_nc_v2_u32_offset(p0_cur, off1)
                    w_s1[k16_in_64, 2], w_s1[k16_in_64, 3] = _ld_global_nc_v2_u32_offset(p0_cur + fq_delta, off1)
                else:
                    w_s1[k16_in_64, 0] = _ld_global_nc_u32_offset(p0_cur, off1)
                    w_s1[k16_in_64, 1] = _ld_global_nc_u32_offset(p0_cur, off1 + 4)
            stage_cnt = stage_cnt + Int32(1)
        return stage_cnt

    @cute.jit
    def _prefill_consume_tile_k6(self, tid: Int32, base: Int32,
                              scales_ptr: Int64, output_ptr: Int64,
                              rows: Int32, m0: Int32, nb64: Int32,
                              stage_cnt: Int32) -> Int32:
        return self._prefill_consume_tile_k8(
            tid, base, scales_ptr, output_ptr, rows, m0, nb64, stage_cnt
        )

    @cute.jit
    def _prefill_produce_tile_k8(self, p_tid: Int32, base: Int32,
                              x_ptr: Int64, payload_ptr: Int64,
                              rows: Int32, m0: Int32, nb64: Int32,
                              stage_cnt: Int32) -> Int32:
        w_tile_bytes = 256 if self.e4m3 else 512
        a_stage_bytes = _PREFILL_BM * 64 * 2
        stage_bytes = a_stage_bytes + 16 * w_tile_bytes
        bar_full = base + Int32(_K8_PREFILL_STAGES * stage_bytes)
        bar_empty = bar_full + Int32(8 * _K8_PREFILL_STAGES)
        lane, pw = p_tid & Int32(31), p_tid >> Int32(5)
        r0, c = p_tid >> Int32(3), p_tid & Int32(7)
        sa_lane_off = r0 * Int32(128) + ((c ^ (r0 & Int32(7))) << Int32(4))
        sw_pw_off = Int32(a_stage_bytes) + pw * Int32(w_tile_bytes) + lane * Int32(8 if self.e4m3 else 16)
        nb128 = nb64 >> Int32(1)
        n16_in_128 = (nb64 & Int32(1)) * Int32(4) + pw
        tile_init = nb128 * Int32(64 if self.input_units else (self.k // 16 * 8)) + n16_in_128
        kb_w_stride = Int64((self.n // 2 if self.input_units else 64) * 256)
        p0_cur = payload_ptr + tile_init.to(Int64) * Int64(256) + lane.to(Int64) * Int64(8)
        prev_lane = (lane + Int32(31)) & Int32(31)
        rem_rows = rows - (m0 + r0)
        x_cur = x_ptr + (m0 + r0).to(Int64) * Int64(self.k * 2) + (c * Int32(8)).to(Int64) * Int64(2)
        w_s0 = cute.make_rmem_tensor((4, 2), Uint32)
        w_s1 = cute.make_rmem_tensor((4, 2), Uint32)
        for k16_in_64 in cutlass.range_constexpr(4):
            u0, u1 = _ld_global_nc_v2_u32_offset(p0_cur, k16_in_64 * 2048)
            v0, v1 = _ld_global_nc_v2_u32_offset(p0_cur, (4 + k16_in_64) * 2048)
            w_s0[k16_in_64, 0], w_s0[k16_in_64, 1] = u0, u1
            w_s1[k16_in_64, 0], w_s1[k16_in_64, 1] = v0, v1
        sa_base0 = base + sa_lane_off
        sw_base0 = base + sw_pw_off
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            pair_idx = stage_cnt & Int32(1)
            phase = ((stage_cnt >> Int32(1)) & Int32(1)) ^ Int32(1)
            pair_bytes = pair_idx * Int32(2 * stage_bytes)
            pair_bar = pair_idx * Int32(16)
            sa_pair = sa_base0 + pair_bytes
            sw_pair = sw_base0 + pair_bytes
            bf_pair = bar_full + pair_bar
            be_pair = bar_empty + pair_bar
            prev_pair_bf = bar_full + (pair_idx ^ Int32(1)) * Int32(16) + Int32(8)
            _mbar_wait(be_pair, phase)
            for i in cutlass.range_constexpr(8):
                _cp_async4_zfill_offset(
                    sa_pair, i * 2048,
                    x_cur, i * 32 * self.k, rem_rows, i * 16)
            _cp_async_commit()
            for k16_in_64 in cutlass.range_constexpr(4):
                z0 = _k8_shfl_prev(w_s0[k16_in_64, 1], prev_lane)
                b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(
                    z0, w_s0[k16_in_64, 0], w_s0[k16_in_64, 1], self.codec)
                if cutlass.const_expr(self.e4m3):
                    e01 = _f16x2x2_to_e4m3x4(b0, b1)
                    e23 = _f16x2x2_to_e4m3x4(b2, b3)
                    _st_shared_v2_u32_offset(sw_pair, k16_in_64 * 4 * w_tile_bytes, e01, e23)
                else:
                    if cutlass.const_expr(self.input_bf16):
                        b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
                        b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
                    _st_shared_v4_u32_offset(sw_pair, k16_in_64 * 4 * w_tile_bytes, b0, b1, b2, b3)
            if stage_cnt > Int32(0):
                _cp_async_wait_n(1)
                _mbar_arrive(prev_pair_bf)
            if kb + Int32(1) < num_kb:
                p0_cur = p0_cur + kb_w_stride
            for k16_in_64 in cutlass.range_constexpr(4):
                u0, u1 = _ld_global_nc_v2_u32_offset(p0_cur, k16_in_64 * 2048)
                w_s0[k16_in_64, 0], w_s0[k16_in_64, 1] = u0, u1

            _mbar_wait(be_pair + Int32(8), phase)
            for i in cutlass.range_constexpr(8):
                _cp_async4_zfill_offset(
                    sa_pair, stage_bytes + i * 2048,
                    x_cur, 128 + i * 32 * self.k, rem_rows, i * 16)
            _cp_async_commit()
            x_cur = x_cur + Int64(256)
            for k16_in_64 in cutlass.range_constexpr(4):
                z0 = _k8_shfl_prev(w_s1[k16_in_64, 1], prev_lane)
                b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(
                    z0, w_s1[k16_in_64, 0], w_s1[k16_in_64, 1], self.codec)
                if cutlass.const_expr(self.e4m3):
                    e01 = _f16x2x2_to_e4m3x4(b0, b1)
                    e23 = _f16x2x2_to_e4m3x4(b2, b3)
                    _st_shared_v2_u32_offset(sw_pair, stage_bytes + k16_in_64 * 4 * w_tile_bytes, e01, e23)
                else:
                    if cutlass.const_expr(self.input_bf16):
                        b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
                        b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
                    _st_shared_v4_u32_offset(sw_pair, stage_bytes + k16_in_64 * 4 * w_tile_bytes, b0, b1, b2, b3)
            _cp_async_wait_n(1)
            _mbar_arrive(bf_pair)
            for k16_in_64 in cutlass.range_constexpr(4):
                v0, v1 = _ld_global_nc_v2_u32_offset(p0_cur, (4 + k16_in_64) * 2048)
                w_s1[k16_in_64, 0], w_s1[k16_in_64, 1] = v0, v1
            stage_cnt = stage_cnt + Int32(1)
        return stage_cnt

    @cute.jit
    def _prefill_consume_tile_k8(self, tid: Int32, base: Int32,
                              scales_ptr: Int64, output_ptr: Int64,
                              rows: Int32, m0: Int32, nb64: Int32,
                              stage_cnt: Int32) -> Int32:
        w_tile_bytes = 256 if self.e4m3 else 512
        a_stage_bytes = _PREFILL_BM * 64 * 2
        stage_bytes = a_stage_bytes + 16 * w_tile_bytes
        bar_full = base + Int32(_K8_PREFILL_STAGES * stage_bytes)
        bar_empty = bar_full + Int32(8 * _K8_PREFILL_STAGES)
        lane, cw = tid & Int32(31), tid >> Int32(5)
        cw_m, cw_n = cw >> Int32(1), cw & Int32(1)
        l7, l15, l_sh4 = lane & Int32(7), lane & Int32(15), lane >> Int32(4)
        a_lane_off = (cw_m * Int32(32) + l15) * Int32(128) + ((l_sh4 ^ l7) << Int32(4))
        sw0 = base + Int32(a_stage_bytes) + cw_n * Int32(2 * w_tile_bytes) + lane * Int32(8 if self.e4m3 else 16)
        grand_total = cute.make_rmem_tensor((8, 4), Float32)
        grand_total.fill(Float32(0.0))
        for split in cutlass.range(self.splits, unroll=1):
            split_total = cute.make_rmem_tensor((8, 4), Float32)
            split_total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    scale = _side_value(scales_ptr, kb)
                    acc = cute.make_rmem_tensor((8, 4), Float32)
                    acc.fill(Float32(0.0))
                    pair_idx = stage_cnt & Int32(1)
                    phase = (stage_cnt >> Int32(1)) & Int32(1)
                    pair_bytes = pair_idx * Int32(2 * stage_bytes)
                    pair_bar = pair_idx * Int32(16)
                    pair_base = base + pair_bytes
                    sw_pair = sw0 + pair_bytes
                    bf_pair = bar_full + pair_bar
                    be_pair = bar_empty + pair_bar
                    for s in cutlass.range_constexpr(2):
                        s_off = s * stage_bytes
                        _mbar_wait(bf_pair + Int32(8 * s), phase)
                        for k16_in_64 in cutlass.range_constexpr(4):
                            a_addr = pair_base + (a_lane_off ^ Int32(k16_in_64 * 32))
                            a0_0, a1_0, a2_0, a3_0 = _ldmatrix_m8n8x4_b16_offset(a_addr, s_off)
                            a0_1, a1_1, a2_1, a3_1 = _ldmatrix_m8n8x4_b16_offset(a_addr, s_off + 2048)
                            for n_local in cutlass.range_constexpr(2):
                                w_off = s_off + (k16_in_64 * 4 + n_local) * w_tile_bytes
                                if cutlass.const_expr(self.e4m3):
                                    e01, e23 = _ld_ring_v2_u32_offset(sw_pair, w_off)
                                    b0, b1 = _e4m3x4_to_f16x2x2(e01)
                                    b2, b3 = _e4m3x4_to_f16x2x2(e23)
                                    if cutlass.const_expr(self.input_bf16):
                                        b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
                                        b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
                                else:
                                    b0, b1, b2, b3 = _ld_ring_v4_u32_offset(sw_pair, w_off)
                                i0 = 2 * n_local
                                i1 = 2 * n_local + 1
                                d0, d1, d2, d3 = self.mma_ready(
                                    acc[i0, 0], acc[i0, 1], acc[i0, 2], acc[i0, 3],
                                    a0_0, a1_0, a2_0, a3_0, b0, b1)
                                acc[i0, 0], acc[i0, 1], acc[i0, 2], acc[i0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = self.mma_ready(
                                    acc[i1, 0], acc[i1, 1], acc[i1, 2], acc[i1, 3],
                                    a0_0, a1_0, a2_0, a3_0, b2, b3)
                                acc[i1, 0], acc[i1, 1], acc[i1, 2], acc[i1, 3] = d0, d1, d2, d3
                                j0 = 4 + 2 * n_local
                                j1 = 4 + 2 * n_local + 1
                                d0, d1, d2, d3 = self.mma_ready(
                                    acc[j0, 0], acc[j0, 1], acc[j0, 2], acc[j0, 3],
                                    a0_1, a1_1, a2_1, a3_1, b0, b1)
                                acc[j0, 0], acc[j0, 1], acc[j0, 2], acc[j0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = self.mma_ready(
                                    acc[j1, 0], acc[j1, 1], acc[j1, 2], acc[j1, 3],
                                    a0_1, a1_1, a2_1, a3_1, b2, b3)
                                acc[j1, 0], acc[j1, 1], acc[j1, 2], acc[j1, 3] = d0, d1, d2, d3
                        _mbar_arrive(be_pair + Int32(8 * s))
                    for n8 in cutlass.range_constexpr(8):
                        for v in cutlass.range_constexpr(4):
                            split_total[n8, v] = split_total[n8, v] + acc[n8, v] * scale
                    stage_cnt = stage_cnt + Int32(1)
            for n8 in cutlass.range_constexpr(8):
                for v in cutlass.range_constexpr(4):
                    grand_total[n8, v] = grand_total[n8, v] + split_total[n8, v]
        if cutlass.const_expr(self.fitq_quad):
            # FITQ 2.0 option C: n8 = 2 * n_local + h, and n-half h column j is output 2j + h, so the lane's
            # outputs of n16 tile n_local are 4c .. 4c+3 = (h0 v0, h1 v0, h0 v1, h1 v1), one 16-byte store.
            col_q = nb64 * Int32(64) + cw_n * Int32(32) + (lane & Int32(3)) * Int32(4)
            for m_sub in cutlass.range_constexpr(2):
                row0 = m0 + cw_m * Int32(32) + Int32(m_sub * 16) + (lane >> Int32(2))
                row1 = row0 + Int32(8)
                if row0 < rows:
                    addr0 = output_ptr + (row0.to(Int64) * Int64(self.n) + col_q.to(Int64)) * Int64(4)
                    for n_local in cutlass.range_constexpr(2):
                        i0, i1 = m_sub * 4 + 2 * n_local, m_sub * 4 + 2 * n_local + 1
                        _st_global_cs_v4_f32_offset(addr0, n_local * 64, grand_total[i0, 0], grand_total[i1, 0],
                                                    grand_total[i0, 1], grand_total[i1, 1])
                if row1 < rows:
                    addr1 = output_ptr + (row1.to(Int64) * Int64(self.n) + col_q.to(Int64)) * Int64(4)
                    for n_local in cutlass.range_constexpr(2):
                        i0, i1 = m_sub * 4 + 2 * n_local, m_sub * 4 + 2 * n_local + 1
                        _st_global_cs_v4_f32_offset(addr1, n_local * 64, grand_total[i0, 2], grand_total[i1, 2],
                                                    grand_total[i0, 3], grand_total[i1, 3])
        else:
            col_base = nb64 * Int32(64) + cw_n * Int32(32) + (lane & Int32(3)) * Int32(2)
            for m_sub in cutlass.range_constexpr(2):
                row0 = m0 + cw_m * Int32(32) + Int32(m_sub * 16) + (lane >> Int32(2))
                row1 = row0 + Int32(8)
                if row0 < rows:
                    addr0 = output_ptr + (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    for n8 in cutlass.range_constexpr(4):
                        idx = m_sub * 4 + n8
                        _st_global_cs_v2_f32_offset(addr0, n8 * 32, grand_total[idx, 0], grand_total[idx, 1])
                if row1 < rows:
                    addr1 = output_ptr + (row1.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    for n8 in cutlass.range_constexpr(4):
                        idx = m_sub * 4 + n8
                        _st_global_cs_v2_f32_offset(addr1, n8 * 32, grand_total[idx, 2], grand_total[idx, 3])
        return stage_cnt

    @cute.jit
    def _prefill_128_words(self, ptr: Int64, offset: cutlass.Constexpr):
        if cutlass.const_expr(self.bits == 6):
            # A K6 lane can start on an odd word; vector loads need alignment.
            return _ld_global_nc_u32_offset(ptr, offset), _ld_global_nc_u32_offset(ptr, offset + 4)
        return _ld_global_nc_v2_u32_offset(ptr, offset)

    @cute.jit
    def _prefill_produce_tile_128(
        self,
        m_block: Int32,
        nb: Int32,
        x_addr: Int64,
        payload_ptr: Int64,
        rows: Int32,
        pw: Int32,
        lane: Int32,
        r_p: Int32,
        c_p: Int32,
        smem_a_base: Int32,
        prod_b_base: Int32,
        bar_full: Int32,
        bar_empty: Int32,
    ):
        stage_bytes = _WS_A_STAGE_BYTES + 8192
        m_row0 = m_block * Int32(128) + r_p
        x_tile_base = x_addr + (m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(8)).to(Int64)) * Int64(2)
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
        sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
        tile_bytes = 32 * self.bits
        kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
        base_unit_tile = (
            nb * Int32(64)
            if cutlass.const_expr(self.input_units)
            else nb * Int32(self.k // 16 * 8)
        )
        lane_byte = lane * Int32(8)
        if cutlass.const_expr(self.bits == 6):
            lane_byte = ((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))) * Int32(4)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        p0 = payload_ptr + (base_unit_tile + pw * Int32(2)).to(Int64) * Int64(tile_bytes) + lane_byte.to(Int64)
        prev_lane = (lane + Int32(31)) & Int32(31)
        raw_u0 = cute.make_rmem_tensor(4, Uint32)
        raw_u1 = cute.make_rmem_tensor(4, Uint32)
        cur_u0 = cute.make_rmem_tensor(4, Uint32)
        cur_u1 = cute.make_rmem_tensor(4, Uint32)
        for t in cutlass.range_constexpr(4):
            dk = t // 2
            j = t % 2
            u0, u1 = self._prefill_128_words(p0, (dk * 8 + j) * tile_bytes)
            raw_u0[t], raw_u1[t] = u0, u1
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            x_kb_base = x_tile_base + kb.to(Int64) * Int64(256)
            for sub in cutlass.range_constexpr(4):
                s = sub & 1
                prod_parity = Int32(1 if sub < 2 else 0)
                for t in cutlass.range_constexpr(4):
                    cur_u0[t] = raw_u0[t]
                    cur_u1[t] = raw_u1[t]
                if cutlass.const_expr(sub < 3):
                    for t in cutlass.range_constexpr(4):
                        dk = t // 2
                        j = t % 2
                        u0, u1 = self._prefill_128_words(
                            p0, ((2 * (sub + 1) + dk) * 8 + j) * tile_bytes
                        )
                        raw_u0[t], raw_u1[t] = u0, u1
                else:
                    p0 = p0 + kb_byte_stride
                    if kb + Int32(1) < num_kb:
                        for t in cutlass.range_constexpr(4):
                            dk = t // 2
                            j = t % 2
                            u0, u1 = self._prefill_128_words(p0, (dk * 8 + j) * tile_bytes)
                            raw_u0[t], raw_u1[t] = u0, u1
                _mbar_wait_ticks(bar_empty + Int32(s * 8), prod_parity)
                cp_async4_zfill_shared_global_offset(
                    smem_a_base, s * stage_bytes + 0 * 2048,
                    x_kb_base, 0 * 32 * self.k * 2 + sub * 64, sz0,
                )
                cp_async4_zfill_shared_global_offset(
                    smem_a_base, s * stage_bytes + 1 * 2048,
                    x_kb_base, 1 * 32 * self.k * 2 + sub * 64, sz1,
                )
                cp_async4_zfill_shared_global_offset(
                    smem_a_base, s * stage_bytes + 2 * 2048,
                    x_kb_base, 2 * 32 * self.k * 2 + sub * 64, sz2,
                )
                cp_async4_zfill_shared_global_offset(
                    smem_a_base, s * stage_bytes + 3 * 2048,
                    x_kb_base, 3 * 32 * self.k * 2 + sub * 64, sz3,
                )
                _cp_async_mbar_arrive_noinc(bar_full + Int32(s * 8))
                for dk in cutlass.range_constexpr(2):
                    for j in cutlass.range_constexpr(2):
                        t = 2 * dk + j
                        if cutlass.const_expr(self.bits == 6):
                            lo, hi = _k6_align_shfl(cur_u0[t], cur_u1[t], prev_lane, shift)
                            if cutlass.const_expr(self.mul1):
                                b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(lo, hi, 6)
                            else:
                                b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(lo, hi, 6)
                        else:
                            z0 = _k8_shfl_prev(cur_u1[t], prev_lane)
                            b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(
                                z0, cur_u0[t], cur_u1[t], self.mul1
                            )
                        if cutlass.const_expr(self.input_bf16):
                            b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
                            b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
                        _st_shared_v4_u32_offset(
                            prod_b_base,
                            s * stage_bytes + dk * 4096 + j * 512,
                            b0, b1, b2, b3,
                        )
                _mbar_arrive(bar_full + Int32(s * 8))

    @cute.jit
    def _prefill_consume_tile_128(
        self,
        total: cute.Tensor,
        tid: Int32,
        m_block: Int32,
        nb: Int32,
        scales_ptr: Int64,
        output_ptr: Int64,
        rows: Int32,
        ring: Int32,
        cons_a_base0: Int32,
        cons_a_base1: Int32,
        cons_b_base: Int32,
        bar_full: Int32,
        bar_empty: Int32,
    ):
        stage_bytes = _WS_A_STAGE_BYTES + 8192
        sc_off = 2 * stage_bytes + 128
        for split in cutlass.range(self.splits, unroll=1):
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    scale = _side_value(scales_ptr, kb)
                    acc = cute.make_rmem_tensor((4, 4, 4), Float32)
                    acc.fill(Float32(0.0))
                    for sub in cutlass.range_constexpr(4):
                        s = sub & 1
                        s_off = s * stage_bytes
                        cons_parity = Int32(0 if sub < 2 else 1)
                        _mbar_wait_ticks(bar_full + Int32(s * 8), cons_parity)
                        for dk in cutlass.range_constexpr(2):
                            a_base = cons_a_base0 if cutlass.const_expr(dk == 0) else cons_a_base1
                            b0_0, b1_0, b2_0, b3_0 = _ld_ring_v4_u32_offset(
                                cons_b_base, s_off + dk * 4096
                            )
                            b0_1, b1_1, b2_1, b3_1 = _ld_ring_v4_u32_offset(
                                cons_b_base, s_off + dk * 4096 + 512
                            )
                            for m_local in cutlass.range_constexpr(4):
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(
                                    a_base, s_off + m_local * 1024
                                )
                                if cutlass.const_expr(dk == 1 and m_local == 3):
                                    _mbar_arrive(bar_empty + Int32(s * 8))
                                d0, d1, d2, d3 = self.mma_ready(
                                    acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3],
                                    a0, a1, a2, a3, b0_0, b1_0,
                                )
                                acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = self.mma_ready(
                                    acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3],
                                    a0, a1, a2, a3, b2_0, b3_0,
                                )
                                acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = self.mma_ready(
                                    acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3],
                                    a0, a1, a2, a3, b0_1, b1_1,
                                )
                                acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = self.mma_ready(
                                    acc[m_local, 3, 0], acc[m_local, 3, 1], acc[m_local, 3, 2], acc[m_local, 3, 3],
                                    a0, a1, a2, a3, b2_1, b3_1,
                                )
                                acc[m_local, 3, 0], acc[m_local, 3, 1], acc[m_local, 3, 2], acc[m_local, 3, 3] = d0, d1, d2, d3
                    for m_local in cutlass.range_constexpr(4):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            if cutlass.const_expr(self.splits > 1):
                cons_sc_base = ring + Int32(sc_off) + tid * Int32(8)
                if split == Int32(0):
                    for m_local in cutlass.range_constexpr(4):
                        for n in cutlass.range_constexpr(4):
                            st_shared_v2_f32_offset(
                                cons_sc_base,
                                (m_local * 8 + n * 2) * 2048,
                                add_rn_f32(Float32(0.0), total[m_local, n, 0]),
                                add_rn_f32(Float32(0.0), total[m_local, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base,
                                (m_local * 8 + n * 2 + 1) * 2048,
                                add_rn_f32(Float32(0.0), total[m_local, n, 2]),
                                add_rn_f32(Float32(0.0), total[m_local, n, 3]),
                            )
                elif split < Int32(self.splits - 1):
                    for m_local in cutlass.range_constexpr(4):
                        for n in cutlass.range_constexpr(4):
                            s0, s1 = ld_shared_v2_f32_offset(
                                cons_sc_base, (m_local * 8 + n * 2) * 2048
                            )
                            s2, s3 = ld_shared_v2_f32_offset(
                                cons_sc_base, (m_local * 8 + n * 2 + 1) * 2048
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base,
                                (m_local * 8 + n * 2) * 2048,
                                add_rn_f32(s0, total[m_local, n, 0]),
                                add_rn_f32(s1, total[m_local, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base,
                                (m_local * 8 + n * 2 + 1) * 2048,
                                add_rn_f32(s2, total[m_local, n, 2]),
                                add_rn_f32(s3, total[m_local, n, 3]),
                            )
                else:
                    for m_local in cutlass.range_constexpr(4):
                        for n in cutlass.range_constexpr(4):
                            s0, s1 = ld_shared_v2_f32_offset(
                                cons_sc_base, (m_local * 8 + n * 2) * 2048
                            )
                            s2, s3 = ld_shared_v2_f32_offset(
                                cons_sc_base, (m_local * 8 + n * 2 + 1) * 2048
                            )
                            total[m_local, n, 0] = add_rn_f32(s0, total[m_local, n, 0])
                            total[m_local, n, 1] = add_rn_f32(s1, total[m_local, n, 1])
                            total[m_local, n, 2] = add_rn_f32(s2, total[m_local, n, 2])
                            total[m_local, n, 3] = add_rn_f32(s3, total[m_local, n, 3])
        lane_out = tid & Int32(31)
        cw_out = tid >> Int32(5)
        row_base = m_block * Int32(128) + (cw_out >> Int32(2)) * Int32(64) + (lane_out >> Int32(2))
        col_base = nb * Int32(128) + (cw_out & Int32(3)) * Int32(32) + (lane_out & Int32(3)) * Int32(2)
        out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
        for m_local in cutlass.range_constexpr(4):
            row0 = row_base + Int32(m_local * 16)
            row1 = row0 + Int32(8)
            if row0 < rows:
                r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                for n in cutlass.range_constexpr(4):
                    v0 = total[m_local, n, 0] if cutlass.const_expr(self.splits > 1) else add_rn_f32(Float32(0.0), total[m_local, n, 0])
                    v1 = total[m_local, n, 1] if cutlass.const_expr(self.splits > 1) else add_rn_f32(Float32(0.0), total[m_local, n, 1])
                    _st_global_cs_v2_f32_offset(r0_addr, n * 32, v0, v1)
            if row1 < rows:
                r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                for n in cutlass.range_constexpr(4):
                    v2 = total[m_local, n, 2] if cutlass.const_expr(self.splits > 1) else add_rn_f32(Float32(0.0), total[m_local, n, 2])
                    v3 = total[m_local, n, 3] if cutlass.const_expr(self.splits > 1) else add_rn_f32(Float32(0.0), total[m_local, n, 3])
                    _st_global_cs_v2_f32_offset(r1_addr, n * 32, v2, v3)

    @cute.kernel
    def multiply_prefill_128(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._prefill_128_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        stage_bytes = _WS_A_STAGE_BYTES + 8192
        bar_full = ring + Int32(2 * stage_bytes)
        bar_empty = bar_full + Int32(16)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(2):
                _mbar_init(bar_full + Int32(8 * s), Int32(2 * _WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        m_tiles = (rows + Int32(127)) // Int32(128)
        n_tiles = Int32(self.n // 128)
        total_tasks = m_tiles * n_tiles
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_PREFILL_PRODUCER_REGS)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_WS_A_STAGE_BYTES) + pw * Int32(1024) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            while task < total_tasks:
                if cutlass.const_expr(self.prefill_128_body):
                    m_block = task // n_tiles
                    nb = task % n_tiles
                else:
                    m_block = task % m_tiles
                    nb = task // m_tiles
                self._prefill_produce_tile_128(
                    m_block, nb, x_addr, payload_ptr, rows,
                    pw, lane, r_p, c_p, smem_a_base, prod_b_base, bar_full, bar_empty,
                )
                task += step
        else:
            cute.arch.warpgroup_reg_alloc(_PREFILL_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = ring + m_warp * Int32(4096) + r_m * Int32(64) + ((Int32(2) + c_half) ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_b_base = ring + Int32(_WS_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            scales_ptr = scales.iterator.toint()
            output_ptr = output.iterator.toint()
            total = cute.make_rmem_tensor((4, 4, 4), Float32)
            while task < total_tasks:
                if cutlass.const_expr(self.prefill_128_body):
                    m_block = task // n_tiles
                    nb = task % n_tiles
                else:
                    m_block = task % m_tiles
                    nb = task // m_tiles
                self._prefill_consume_tile_128(
                    total, tid, m_block, nb, scales_ptr, output_ptr, rows,
                    ring, cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty,
                )
                task += step

    @cute.kernel
    def multiply_prefill_128_prefix(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
        task_limit: Int32,
        cut_row_tiles: Int32,
        m_split: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._prefill_128_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        stage_bytes = _WS_A_STAGE_BYTES + 8192
        bar_full = ring + Int32(2 * stage_bytes)
        bar_empty = bar_full + Int32(16)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(2):
                _mbar_init(bar_full + Int32(8 * s), Int32(2 * _WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        n_tiles = Int32(self.n // 128)
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_PREFILL_PRODUCER_REGS)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_WS_A_STAGE_BYTES) + pw * Int32(1024) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            while task < task_limit:
                m_block = task // n_tiles
                nb = task % n_tiles
                if cutlass.const_expr((self.n // 128) % 3 != 0):
                    if task >= cut_row_tiles:
                        e = task - cut_row_tiles
                        m_block = m_split + Int32(1) + e // Int32((self.n // 128) % 3)
                        nb = e % Int32((self.n // 128) % 3)
                self._prefill_produce_tile_128(
                    m_block, nb, x_addr, payload_ptr, rows,
                    pw, lane, r_p, c_p, smem_a_base, prod_b_base, bar_full, bar_empty,
                )
                task += step
        else:
            cute.arch.warpgroup_reg_alloc(_PREFILL_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = ring + m_warp * Int32(4096) + r_m * Int32(64) + ((Int32(2) + c_half) ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_b_base = ring + Int32(_WS_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            scales_ptr = scales.iterator.toint()
            output_ptr = output.iterator.toint()
            total = cute.make_rmem_tensor((4, 4, 4), Float32)
            while task < task_limit:
                m_block = task // n_tiles
                nb = task % n_tiles
                if cutlass.const_expr((self.n // 128) % 3 != 0):
                    if task >= cut_row_tiles:
                        e = task - cut_row_tiles
                        m_block = m_split + Int32(1) + e // Int32((self.n // 128) % 3)
                        nb = e % Int32((self.n // 128) % 3)
                self._prefill_consume_tile_128(
                    total, tid, m_block, nb, scales_ptr, output_ptr, rows,
                    ring, cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty,
                )
                task += step

    @cute.kernel
    def multiply_prefill_x64(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
        prefix_128: Int32,
        rem_full: Int32,
        m_main: Int32,
        half_m: cutlass.Constexpr,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._prefill_x64_storage(half_m))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        a_stage_bytes = (_WS_A_STAGE_BYTES // 2) if cutlass.const_expr(half_m) else _WS_A_STAGE_BYTES
        stage_bytes = a_stage_bytes + 4096
        bar_full = ring + Int32(4 * stage_bytes)
        bar_empty = bar_full + Int32(32)
        tid = Int32(cute.arch.thread_idx()[0])
        k = Int32(cute.arch.block_idx()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(4):
                _mbar_init(bar_full + Int32(8 * s), Int32(2 * _WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        n128 = Int32(self.n // 128)
        rem_64 = rem_full * Int32(2)
        m0 = m_main * Int32(128)
        nb64 = k - rem_64
        if cutlass.const_expr(not half_m):
            if k < rem_64:
                orig_task = prefix_128 + (k >> Int32(1))
                m0 = (orig_task // n128) * Int32(128)
                nb64 = (orig_task % n128) * Int32(2) + (k & Int32(1))
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_WS_PRODUCER_REGS)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(a_stage_bytes) + pw * Int32(512) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            m_row0 = m0 + r_p
            x_tile_base = x_addr + (m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(8)).to(Int64)) * Int64(2)
            sz0 = (m_row0 < rows).to(Int32) * Int32(16)
            sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
            sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
            sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
            tile_bytes = 32 * self.bits
            kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
            nb = nb64 >> Int32(1)
            half_n = nb64 & Int32(1)
            unit_stride = 64 if self.input_units else (self.k // 16 * 8)
            lane_byte = lane * Int32(8)
            if cutlass.const_expr(self.bits == 6):
                lane_byte = ((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))) * Int32(4)
            shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
            p0 = (
                payload_ptr
                + (nb.to(Int64) * Int64(unit_stride) + (half_n * Int32(4) + pw).to(Int64)) * Int64(tile_bytes)
                + lane_byte.to(Int64)
            )
            prev_lane = (lane + Int32(31)) & Int32(31)
            raw_u0 = cute.make_rmem_tensor(2, Uint32)
            raw_u1 = cute.make_rmem_tensor(2, Uint32)
            cur_u0 = cute.make_rmem_tensor(2, Uint32)
            cur_u1 = cute.make_rmem_tensor(2, Uint32)
            for dk in cutlass.range_constexpr(2):
                u0, u1 = self._prefill_128_words(p0, (dk * 8) * tile_bytes)
                raw_u0[dk], raw_u1[dk] = u0, u1
            num_kb = Int32(self.k // 128)
            for kb in cutlass.range(self.k // 128, unroll=1):
                x_kb_base = x_tile_base + kb.to(Int64) * Int64(256)
                prod_parity = (kb & Int32(1)) ^ Int32(1)
                for sub in cutlass.range_constexpr(4):
                    s_off = sub * stage_bytes
                    for dk in cutlass.range_constexpr(2):
                        cur_u0[dk] = raw_u0[dk]
                        cur_u1[dk] = raw_u1[dk]
                    if cutlass.const_expr(sub < 3):
                        for dk in cutlass.range_constexpr(2):
                            u0, u1 = self._prefill_128_words(
                                p0, ((2 * (sub + 1) + dk) * 8) * tile_bytes
                            )
                            raw_u0[dk], raw_u1[dk] = u0, u1
                    else:
                        p0 = p0 + kb_byte_stride
                        if kb + Int32(1) < num_kb:
                            for dk in cutlass.range_constexpr(2):
                                u0, u1 = self._prefill_128_words(p0, (dk * 8) * tile_bytes)
                                raw_u0[dk], raw_u1[dk] = u0, u1
                    _mbar_wait_ticks(bar_empty + Int32(sub * 8), prod_parity)
                    cp_async4_zfill_shared_global_offset(
                        smem_a_base, s_off + 0 * 2048,
                        x_kb_base, 0 * 32 * self.k * 2 + sub * 64, sz0,
                    )
                    cp_async4_zfill_shared_global_offset(
                        smem_a_base, s_off + 1 * 2048,
                        x_kb_base, 1 * 32 * self.k * 2 + sub * 64, sz1,
                    )
                    if cutlass.const_expr(not half_m):
                        cp_async4_zfill_shared_global_offset(
                            smem_a_base, s_off + 2 * 2048,
                            x_kb_base, 2 * 32 * self.k * 2 + sub * 64, sz2,
                        )
                        cp_async4_zfill_shared_global_offset(
                            smem_a_base, s_off + 3 * 2048,
                            x_kb_base, 3 * 32 * self.k * 2 + sub * 64, sz3,
                        )
                    _cp_async_mbar_arrive_noinc(bar_full + Int32(sub * 8))
                    for dk in cutlass.range_constexpr(2):
                        if cutlass.const_expr(self.bits == 6):
                            lo, hi = _k6_align_shfl(cur_u0[dk], cur_u1[dk], prev_lane, shift)
                            if cutlass.const_expr(self.mul1):
                                b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(lo, hi, 6)
                            else:
                                b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(lo, hi, 6)
                        else:
                            z0 = _k8_shfl_prev(cur_u1[dk], prev_lane)
                            b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(
                                z0, cur_u0[dk], cur_u1[dk], self.mul1
                            )
                        if cutlass.const_expr(self.input_bf16):
                            b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
                            b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
                        _st_shared_v4_u32_offset(
                            prod_b_base,
                            s_off + dk * 2048,
                            b0, b1, b2, b3,
                        )
                    _mbar_arrive(bar_full + Int32(sub * 8))
        else:
            cute.arch.warpgroup_reg_alloc(_WS_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            m_warp_bytes = 2048 if cutlass.const_expr(half_m) else 4096
            m_iters = 2 if cutlass.const_expr(half_m) else 4
            cons_a_base0 = ring + m_warp * Int32(m_warp_bytes) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = ring + m_warp * Int32(m_warp_bytes) + r_m * Int32(64) + ((Int32(2) + c_half) ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_b_base = ring + Int32(a_stage_bytes) + n_warp * Int32(512) + lane * Int32(16)
            scales_ptr = scales.iterator.toint()
            output_ptr = output.iterator.toint()
            total = cute.make_rmem_tensor((m_iters, 2, 4), Float32)
            grand = cute.make_rmem_tensor((m_iters, 2, 4), Float32)
            grand.fill(Float32(0.0))
            for split in cutlass.range(self.splits, unroll=1):
                total.fill(Float32(0.0))
                for block in cutlass.range(8, unroll=1):
                    kb = split * Int32(8) + block
                    if kb < Int32(self.k // 128):
                        scale = _side_value(scales_ptr, kb)
                        acc = cute.make_rmem_tensor((m_iters, 2, 4), Float32)
                        acc.fill(Float32(0.0))
                        cons_parity = kb & Int32(1)
                        for sub in cutlass.range_constexpr(4):
                            s_off = sub * stage_bytes
                            _mbar_wait_ticks(bar_full + Int32(sub * 8), cons_parity)
                            for dk in cutlass.range_constexpr(2):
                                a_base = cons_a_base0 if cutlass.const_expr(dk == 0) else cons_a_base1
                                b0, b1, b2, b3 = _ld_ring_v4_u32_offset(
                                    cons_b_base, s_off + dk * 2048
                                )
                                for m_local in cutlass.range_constexpr(m_iters):
                                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(
                                        a_base, s_off + m_local * 1024
                                    )
                                    if cutlass.const_expr(dk == 1 and m_local == m_iters - 1):
                                        _mbar_arrive(bar_empty + Int32(sub * 8))
                                    d0, d1, d2, d3 = self.mma_ready(
                                        acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3],
                                        a0, a1, a2, a3, b0, b1,
                                    )
                                    acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = self.mma_ready(
                                        acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3],
                                        a0, a1, a2, a3, b2, b3,
                                    )
                                    acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3] = d0, d1, d2, d3
                        for m_local in cutlass.range_constexpr(m_iters):
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(4):
                                    total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
                for m_local in cutlass.range_constexpr(m_iters):
                    for n in cutlass.range_constexpr(2):
                        for v in cutlass.range_constexpr(4):
                            grand[m_local, n, v] = add_rn_f32(grand[m_local, n, v], total[m_local, n, v])
            lane_out = tid & Int32(31)
            cw_out = tid >> Int32(5)
            m_warp_rows = 32 if cutlass.const_expr(half_m) else 64
            row_base = m0 + (cw_out >> Int32(2)) * Int32(m_warp_rows) + (lane_out >> Int32(2))
            col_base = nb64 * Int32(64) + (cw_out & Int32(3)) * Int32(16) + (lane_out & Int32(3)) * Int32(2)
            out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
            for m_local in cutlass.range_constexpr(m_iters):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(2):
                        _st_global_cs_v2_f32_offset(
                            r0_addr, n * 32, grand[m_local, n, 0], grand[m_local, n, 1],
                        )
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(2):
                        _st_global_cs_v2_f32_offset(
                            r1_addr, n * 32, grand[m_local, n, 2], grand[m_local, n, 3],
                        )

    @cute.jit
    def _prefill_128x96_origin(
        self, k: Int32, m_split: Int32, part_96_groups: Int32,
        n96_full: Int32, m_main: Int32,
    ):
        """Compute (m0, col0) arithmetically where used so consumers need no stack slot."""
        n128 = self.n // 128
        g_per_row = n128 // 3
        n_rem = n128 - 3 * g_per_row
        row_96_tiles = max(4 * g_per_row, 1)
        part_96_tiles = part_96_groups * Int32(4)
        in_part = (k < part_96_tiles).to(Int32)
        in_full = (k < n96_full).to(Int32) - in_part
        in_tail = Int32(1) - in_part - in_full
        j = k - part_96_tiles
        m0 = (
            in_part * m_split
            + in_full * (m_split + Int32(1) + j // Int32(row_96_tiles))
            + in_tail * m_main
        ) * Int32(128)
        col0 = (
            in_part * ((Int32(n128) - part_96_groups * Int32(3)) * Int32(128) + k * Int32(96))
            + in_full * (Int32(n_rem * 128) + (j % Int32(row_96_tiles)) * Int32(96))
            + in_tail * ((k - n96_full) * Int32(96))
        )
        return m0, col0

    @cute.kernel
    def multiply_prefill_128x96(
        self,
        inputs: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        rotation_id: Int32,
        m_split: Int32,
        part_96_groups: Int32,
        n96_full: Int32,
        m_main: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._prefill_128x96_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        stage_bytes = _WS_A_STAGE_BYTES + 6144
        bar_full = ring + Int32(2 * stage_bytes)
        bar_empty = bar_full + Int32(16)
        tid = Int32(cute.arch.thread_idx()[0])
        k = Int32(cute.arch.block_idx()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(2):
                _mbar_init(bar_full + Int32(8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_WS_PRODUCER_REGS)
            m0, col0 = self._prefill_128x96_origin(k, m_split, part_96_groups, n96_full, m_main)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            dk_w = pw >> Int32(1)
            c_base = (pw & Int32(1)) * Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_WS_A_STAGE_BYTES) + dk_w * Int32(3072) + c_base * Int32(512) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            m_row0 = m0 + r_p
            x_tile_base = x_addr + (m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(8)).to(Int64)) * Int64(2)
            sz0 = (m_row0 < rows).to(Int32) * Int32(16)
            sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
            sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
            sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
            tile_bytes = 32 * self.bits
            kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
            unit_stride = 64 if self.input_units else (self.k // 16 * 8)
            lane_byte = lane * Int32(8)
            if cutlass.const_expr(self.bits == 6):
                lane_byte = ((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))) * Int32(4)
            shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
            max_col16 = Int32(self.n // 16 - 1)
            col16_0 = min((col0 >> Int32(4)) + c_base, max_col16)
            col16_1 = min((col0 >> Int32(4)) + c_base + Int32(1), max_col16)
            col16_2 = min((col0 >> Int32(4)) + c_base + Int32(2), max_col16)
            nb0, in0 = col16_0 >> Int32(3), col16_0 & Int32(7)
            nb1, in1 = col16_1 >> Int32(3), col16_1 & Int32(7)
            nb2, in2 = col16_2 >> Int32(3), col16_2 & Int32(7)
            dk_off = dk_w * Int32(8)
            p0 = payload_ptr + (nb0.to(Int64) * Int64(unit_stride) + (in0 + dk_off).to(Int64)) * Int64(tile_bytes) + lane_byte.to(Int64)
            p1 = payload_ptr + (nb1.to(Int64) * Int64(unit_stride) + (in1 + dk_off).to(Int64)) * Int64(tile_bytes) + lane_byte.to(Int64)
            p2 = payload_ptr + (nb2.to(Int64) * Int64(unit_stride) + (in2 + dk_off).to(Int64)) * Int64(tile_bytes) + lane_byte.to(Int64)
            prev_lane = (lane + Int32(31)) & Int32(31)
            raw_u0 = cute.make_rmem_tensor(3, Uint32)
            raw_u1 = cute.make_rmem_tensor(3, Uint32)
            cur_u0 = cute.make_rmem_tensor(3, Uint32)
            cur_u1 = cute.make_rmem_tensor(3, Uint32)
            raw_u0[0], raw_u1[0] = self._prefill_128_words(p0, 0)
            raw_u0[1], raw_u1[1] = self._prefill_128_words(p1, 0)
            raw_u0[2], raw_u1[2] = self._prefill_128_words(p2, 0)
            num_kb = Int32(self.k // 128)
            for kb in cutlass.range(self.k // 128, unroll=1):
                x_kb_base = x_tile_base + kb.to(Int64) * Int64(256)
                for sub in cutlass.range_constexpr(4):
                    s = sub & 1
                    s_off = s * stage_bytes
                    prod_parity = Int32(1 if sub < 2 else 0)
                    for t in cutlass.range_constexpr(3):
                        cur_u0[t] = raw_u0[t]
                        cur_u1[t] = raw_u1[t]
                    if cutlass.const_expr(sub < 3):
                        next_off = (2 * (sub + 1) * 8) * tile_bytes
                        raw_u0[0], raw_u1[0] = self._prefill_128_words(p0, next_off)
                        raw_u0[1], raw_u1[1] = self._prefill_128_words(p1, next_off)
                        raw_u0[2], raw_u1[2] = self._prefill_128_words(p2, next_off)
                    else:
                        p0 = p0 + kb_byte_stride
                        p1 = p1 + kb_byte_stride
                        p2 = p2 + kb_byte_stride
                        if kb + Int32(1) < num_kb:
                            raw_u0[0], raw_u1[0] = self._prefill_128_words(p0, 0)
                            raw_u0[1], raw_u1[1] = self._prefill_128_words(p1, 0)
                            raw_u0[2], raw_u1[2] = self._prefill_128_words(p2, 0)
                    _mbar_wait_ticks(bar_empty + Int32(s * 8), prod_parity)
                    cp_async4_zfill_shared_global_offset(
                        smem_a_base, s_off + 0 * 2048,
                        x_kb_base, 0 * 32 * self.k * 2 + sub * 64, sz0,
                    )
                    cp_async4_zfill_shared_global_offset(
                        smem_a_base, s_off + 1 * 2048,
                        x_kb_base, 1 * 32 * self.k * 2 + sub * 64, sz1,
                    )
                    cp_async4_zfill_shared_global_offset(
                        smem_a_base, s_off + 2 * 2048,
                        x_kb_base, 2 * 32 * self.k * 2 + sub * 64, sz2,
                    )
                    cp_async4_zfill_shared_global_offset(
                        smem_a_base, s_off + 3 * 2048,
                        x_kb_base, 3 * 32 * self.k * 2 + sub * 64, sz3,
                    )
                    _cp_async_commit()
                    for t in cutlass.range_constexpr(3):
                        if cutlass.const_expr(self.bits == 6):
                            lo, hi = _k6_align_shfl(cur_u0[t], cur_u1[t], prev_lane, shift)
                            if cutlass.const_expr(self.mul1):
                                b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(lo, hi, 6)
                            else:
                                b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(lo, hi, 6)
                        else:
                            z0 = _k8_shfl_prev(cur_u1[t], prev_lane)
                            b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(
                                z0, cur_u0[t], cur_u1[t], self.mul1
                            )
                        if cutlass.const_expr(self.input_bf16):
                            b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
                            b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
                        _st_shared_v4_u32_offset(
                            prod_b_base,
                            s_off + t * 512,
                            b0, b1, b2, b3,
                        )
                    _cp_async_wait_n(0)
                    _mbar_arrive(bar_full + Int32(s * 8))
        else:
            cute.arch.warpgroup_reg_alloc(_WS_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = ring + m_warp * Int32(4096) + r_m * Int32(64) + ((Int32(2) + c_half) ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            n8_0 = n_warp * Int32(3)
            n8_1 = n8_0 + Int32(1)
            n8_2 = n8_0 + Int32(2)
            cons_b0 = ring + Int32(_WS_A_STAGE_BYTES) + (n8_0 >> Int32(1)) * Int32(512) + lane * Int32(16) + (n8_0 & Int32(1)) * Int32(8)
            cons_b1 = ring + Int32(_WS_A_STAGE_BYTES) + (n8_1 >> Int32(1)) * Int32(512) + lane * Int32(16) + (n8_1 & Int32(1)) * Int32(8)
            cons_b2 = ring + Int32(_WS_A_STAGE_BYTES) + (n8_2 >> Int32(1)) * Int32(512) + lane * Int32(16) + (n8_2 & Int32(1)) * Int32(8)
            scales_ptr = scales.iterator.toint()
            output_ptr = output.iterator.toint()
            sc_off = 2 * stage_bytes + 128
            total = cute.make_rmem_tensor((4, 3, 4), Float32)
            for split in cutlass.range(self.splits, unroll=1):
                total.fill(Float32(0.0))
                for block in cutlass.range(8, unroll=1):
                    kb = split * Int32(8) + block
                    if kb < Int32(self.k // 128):
                        scale = _side_value(scales_ptr, kb)
                        acc = cute.make_rmem_tensor((4, 3, 4), Float32)
                        acc.fill(Float32(0.0))
                        for sub in cutlass.range_constexpr(4):
                            s = sub & 1
                            s_off = s * stage_bytes
                            cons_parity = Int32(0 if sub < 2 else 1)
                            _mbar_wait_ticks(bar_full + Int32(s * 8), cons_parity)
                            for dk in cutlass.range_constexpr(2):
                                a_base = cons_a_base0 if cutlass.const_expr(dk == 0) else cons_a_base1
                                b0_0, b1_0 = _ld_ring_v2_u32_offset(cons_b0, s_off + dk * 3072)
                                b0_1, b1_1 = _ld_ring_v2_u32_offset(cons_b1, s_off + dk * 3072)
                                b0_2, b1_2 = _ld_ring_v2_u32_offset(cons_b2, s_off + dk * 3072)
                                for m_local in cutlass.range_constexpr(4):
                                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(
                                        a_base, s_off + m_local * 1024
                                    )
                                    if cutlass.const_expr(dk == 1 and m_local == 3):
                                        _mbar_arrive(bar_empty + Int32(s * 8))
                                    d0, d1, d2, d3 = self.mma_ready(
                                        acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3],
                                        a0, a1, a2, a3, b0_0, b1_0,
                                    )
                                    acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = self.mma_ready(
                                        acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3],
                                        a0, a1, a2, a3, b0_1, b1_1,
                                    )
                                    acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = self.mma_ready(
                                        acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3],
                                        a0, a1, a2, a3, b0_2, b1_2,
                                    )
                                    acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3] = d0, d1, d2, d3
                        for m_local in cutlass.range_constexpr(4):
                            for n in cutlass.range_constexpr(3):
                                for v in cutlass.range_constexpr(4):
                                    total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
                if cutlass.const_expr(self.splits > 1):
                    cons_sc_base = ring + Int32(sc_off) + tid * Int32(8)
                    if split == Int32(0):
                        for m_local in cutlass.range_constexpr(4):
                            for n in cutlass.range_constexpr(3):
                                st_shared_v2_f32_offset(
                                    cons_sc_base,
                                    (m_local * 6 + n * 2) * 2048,
                                    add_rn_f32(Float32(0.0), total[m_local, n, 0]),
                                    add_rn_f32(Float32(0.0), total[m_local, n, 1]),
                                )
                                st_shared_v2_f32_offset(
                                    cons_sc_base,
                                    (m_local * 6 + n * 2 + 1) * 2048,
                                    add_rn_f32(Float32(0.0), total[m_local, n, 2]),
                                    add_rn_f32(Float32(0.0), total[m_local, n, 3]),
                                )
                    elif split < Int32(self.splits - 1):
                        for m_local in cutlass.range_constexpr(4):
                            for n in cutlass.range_constexpr(3):
                                s0, s1 = ld_shared_v2_f32_offset(
                                    cons_sc_base, (m_local * 6 + n * 2) * 2048
                                )
                                s2, s3 = ld_shared_v2_f32_offset(
                                    cons_sc_base, (m_local * 6 + n * 2 + 1) * 2048
                                )
                                st_shared_v2_f32_offset(
                                    cons_sc_base,
                                    (m_local * 6 + n * 2) * 2048,
                                    add_rn_f32(s0, total[m_local, n, 0]),
                                    add_rn_f32(s1, total[m_local, n, 1]),
                                )
                                st_shared_v2_f32_offset(
                                    cons_sc_base,
                                    (m_local * 6 + n * 2 + 1) * 2048,
                                    add_rn_f32(s2, total[m_local, n, 2]),
                                    add_rn_f32(s3, total[m_local, n, 3]),
                                )
                    else:
                        for m_local in cutlass.range_constexpr(4):
                            for n in cutlass.range_constexpr(3):
                                s0, s1 = ld_shared_v2_f32_offset(
                                    cons_sc_base, (m_local * 6 + n * 2) * 2048
                                )
                                s2, s3 = ld_shared_v2_f32_offset(
                                    cons_sc_base, (m_local * 6 + n * 2 + 1) * 2048
                                )
                                total[m_local, n, 0] = add_rn_f32(s0, total[m_local, n, 0])
                                total[m_local, n, 1] = add_rn_f32(s1, total[m_local, n, 1])
                                total[m_local, n, 2] = add_rn_f32(s2, total[m_local, n, 2])
                                total[m_local, n, 3] = add_rn_f32(s3, total[m_local, n, 3])
            lane_out = tid & Int32(31)
            cw_out = tid >> Int32(5)
            m0, col0 = self._prefill_128x96_origin(k, m_split, part_96_groups, n96_full, m_main)
            row_base = m0 + (cw_out >> Int32(2)) * Int32(64) + (lane_out >> Int32(2))
            col_base = col0 + (cw_out & Int32(3)) * Int32(24) + (lane_out & Int32(3)) * Int32(2)
            out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
            for m_local in cutlass.range_constexpr(4):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(3):
                        v0 = total[m_local, n, 0] if cutlass.const_expr(self.splits > 1) else add_rn_f32(Float32(0.0), total[m_local, n, 0])
                        v1 = total[m_local, n, 1] if cutlass.const_expr(self.splits > 1) else add_rn_f32(Float32(0.0), total[m_local, n, 1])
                        if cutlass.const_expr(self.n % 96 != 0):
                            if col_base + Int32(n * 8) < Int32(self.n):
                                _st_global_cs_v2_f32_offset(r0_addr, n * 32, v0, v1)
                        else:
                            _st_global_cs_v2_f32_offset(r0_addr, n * 32, v0, v1)
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(3):
                        v2 = total[m_local, n, 2] if cutlass.const_expr(self.splits > 1) else add_rn_f32(Float32(0.0), total[m_local, n, 2])
                        v3 = total[m_local, n, 3] if cutlass.const_expr(self.splits > 1) else add_rn_f32(Float32(0.0), total[m_local, n, 3])
                        if cutlass.const_expr(self.n % 96 != 0):
                            if col_base + Int32(n * 8) < Int32(self.n):
                                _st_global_cs_v2_f32_offset(r1_addr, n * 32, v2, v3)
                        else:
                            _st_global_cs_v2_f32_offset(r1_addr, n * 32, v2, v3)

    @cute.kernel
    def multiply_k8_wide(self, inputs: cute.Tensor, payload: cute.Tensor,
                         scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                         rows: Int32, rotation_id: Int32,
                         active: cutlass.Constexpr, unroll_k16: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)
        x = inputs[rotation_id]
        w_base = payload.iterator.toint() + lane.to(Int64) * Int64(8)
        prev_lane = (lane + Int32(31)) & Int32(31)
        M = 16 * active
        M_PAD = M + 1
        tiles = Int32(self.n // 128 * self.splits)
        limit = tiles if cutlass.const_expr(active < 4) else ((rows + Int32(M - 1)) // Int32(M)) * tiles
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage(active))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)
        while task < limit:
            split = task % Int32(self.splits)
            nb = (task // Int32(self.splits)) % Int32(self.n // 128)
            group = Int32(0) if cutlass.const_expr(active < 4) else task // tiles
            last_reader = Int32(1)
            if cutlass.const_expr(active == 4):
                last_reader = (group + Int32(1) == (rows + Int32(M - 1)) // Int32(M)).to(Int32)
            policy = weight_stream_policy(last_reader)
            row_base = (lane >> Int32(2)) if cutlass.const_expr(active < 4) else group * Int32(M) + (lane >> Int32(2))
            total = cute.make_rmem_tensor((active, 4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    k_col = kb * Int32(128) + c * Int32(8)
                    for s in cutlass.range_constexpr(2 * active):
                        row = r_grp + Int32(s * 8) if cutlass.const_expr(active < 4) else group * Int32(M) + r_grp + Int32(s * 8)
                        v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if cutlass.const_expr(active in (2, 3) and s < 2 * (active - 1)):
                            v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2))
                        else:
                            if row < rows:
                                v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                    x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2))
                        st_shared_v4_u32(sx_store + Int32(s * 8 * 16), v0, v1, v2, v3)
                    cute.arch.sync_threads()
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + warp * Int32(2)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + warp * Int32(2)
                    w_kb = w_base + tile_kb.to(Int64) * Int64(256)
                    if cutlass.const_expr(active <= 2):
                        acc = cute.make_rmem_tensor((active, 4, 4), Float32)
                        acc.fill(Float32(0.0))
                        u0_buf = cute.make_rmem_tensor((8, 2), Uint32)
                        u1_buf = cute.make_rmem_tensor((8, 2), Uint32)
                        for k16 in cutlass.range_constexpr(8):
                            for n16 in cutlass.range_constexpr(2):
                                u0, u1 = _ld_l2_v2_off_pf(w_kb, (k16 * 8 + n16) * 256, policy)
                                u0_buf[k16, n16], u1_buf[k16, n16] = u0, u1
                        for k16 in cutlass.range_constexpr(8):
                            a = cute.make_rmem_tensor((active, 4), Uint32)
                            for mb in cutlass.range_constexpr(active):
                                a[mb, 0] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16) * 16))
                                a[mb, 1] = ld_shared_u32(sx_read + Int32(((2 * k16) * M_PAD + mb * 16 + 8) * 16))
                                a[mb, 2] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16) * 16))
                                a[mb, 3] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * M_PAD + mb * 16 + 8) * 16))
                            for n16 in cutlass.range_constexpr(2):
                                b0, b1, b2, b3 = _decode_k8_words_shfl(
                                    u0_buf[k16, n16], u1_buf[k16, n16], prev_lane,
                                    self.e4m3, self.codec, self.input_bf16)
                                for mb in cutlass.range_constexpr(active):
                                    d0, d1, d2, d3 = self.mma_ready(
                                        acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3],
                                        a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b0, b1)
                                    acc[mb, 2 * n16, 0], acc[mb, 2 * n16, 1], acc[mb, 2 * n16, 2], acc[mb, 2 * n16, 3] = d0, d1, d2, d3
                                    d0, d1, d2, d3 = self.mma_ready(
                                        acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3],
                                        a[mb, 0], a[mb, 1], a[mb, 2], a[mb, 3], b2, b3)
                                    acc[mb, 2 * n16 + 1, 0], acc[mb, 2 * n16 + 1, 1], acc[mb, 2 * n16 + 1, 2], acc[mb, 2 * n16 + 1, 3] = d0, d1, d2, d3
                        scale = _side_value(scales.iterator.toint(), kb)
                        for mb in cutlass.range_constexpr(active):
                            for n in cutlass.range_constexpr(4):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, n, v] = total[mb, n, v] + acc[mb, n, v] * scale
                    else:
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n16 in cutlass.range_constexpr(2):
                            acc = cute.make_rmem_tensor((active, 2, 4), Float32)
                            acc.fill(Float32(0.0))
                            for ko in cutlass.range(8 // unroll_k16, unroll=1):
                                sx_k = sx_read + ko * Int32(2 * unroll_k16 * M_PAD * 16)
                                w_ko = w_kb + (ko * Int32(unroll_k16 * 8) + Int32(n16)).to(Int64) * Int64(256)
                                u0_buf = cute.make_rmem_tensor((unroll_k16,), Uint32)
                                u1_buf = cute.make_rmem_tensor((unroll_k16,), Uint32)
                                for ki in cutlass.range_constexpr(unroll_k16):
                                    u0, u1 = _ld_l2_v2_off_pf(w_ko, ki * 2048, policy)
                                    u0_buf[ki], u1_buf[ki] = u0, u1
                                for ki in cutlass.range_constexpr(unroll_k16):
                                    b0, b1, b2, b3 = _decode_k8_words_shfl(
                                        u0_buf[ki], u1_buf[ki], prev_lane,
                                        self.e4m3, self.codec, self.input_bf16)
                                    for mb in cutlass.range_constexpr(active):
                                        a0 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16) * 16))
                                        a1 = ld_shared_u32(sx_k + Int32(((2 * ki) * M_PAD + mb * 16 + 8) * 16))
                                        a2 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16) * 16))
                                        a3 = ld_shared_u32(sx_k + Int32(((2 * ki + 1) * M_PAD + mb * 16 + 8) * 16))
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1)
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = self.mma_ready(
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3)
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                            for mb in cutlass.range_constexpr(active):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, 2 * n16, v] = total[mb, 2 * n16, v] + acc[mb, 0, v] * scale
                                    total[mb, 2 * n16 + 1, v] = total[mb, 2 * n16 + 1, v] + acc[mb, 1, v] * scale
                    cute.arch.sync_threads()
            for mb in cutlass.range_constexpr(active):
                row0 = row_base + Int32(mb * 16)
                row1 = row0 + Int32(8)
                for n in cutlass.range_constexpr(4):
                    col = nb * Int32(128) + warp * Int32(32) + Int32(n * 8) + (lane & Int32(3)) * Int32(2)
                    base = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                    t0, t1, t2, t3 = total[mb, n, 0], total[mb, n, 1], total[mb, n, 2], total[mb, n, 3]
                    if cutlass.const_expr(active < 4 and mb < active - 1 and live_rows_ptr is None):
                        partial[base], partial[base + Int64(1)] = t0, t1
                        if cutlass.const_expr(self.splits == 1):
                            output[base], output[base + Int64(1)] = Float32(0.0) + t0, Float32(0.0) + t1
                        base += Int64(8 * self.splits * self.n)
                        partial[base], partial[base + Int64(1)] = t2, t3
                        if cutlass.const_expr(self.splits == 1):
                            output[base], output[base + Int64(1)] = Float32(0.0) + t2, Float32(0.0) + t3
                    else:
                        if row0 < rows:
                            partial[base], partial[base + Int64(1)] = t0, t1
                            if cutlass.const_expr(self.splits == 1):
                                output[base], output[base + Int64(1)] = Float32(0.0) + t0, Float32(0.0) + t1
                        if row1 < rows:
                            base += Int64(8 * self.splits * self.n)
                            partial[base], partial[base + Int64(1)] = t2, t3
                            if cutlass.const_expr(self.splits == 1):
                                output[base], output[base + Int64(1)] = Float32(0.0) + t2, Float32(0.0) + t3
            task += step

    @cute.kernel
    def multiply_k8_opt_narrow(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        n16_cta: cutlass.Constexpr, fuse_splits: cutlass.Constexpr, b_sub: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        n16_local = warp % Int32(n16_cta) if cutlass.const_expr(n16_cta > 1) else Int32(0)
        rem = warp // Int32(n16_cta) if cutlass.const_expr(n16_cta > 1) else warp
        sub = rem % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        split_local = rem // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else rem

        blocks_per_sub = 8 // b_sub
        n_groups = n16_cta * (self.splits if fuse_splits else 1)
        phase_a_slots = n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0
        phase_b_slots = n16_cta * (self.splits - 1) if (fuse_splits and self.splits > 1) else 0
        total_f32 = (phase_a_slots + phase_b_slots) * 128
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._k6_opt_storage(total_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        x = inputs[rotation_id]
        w_base = payload.iterator.toint() + lane.to(Int64) * Int64(8)
        prev_lane = (lane + Int32(31)) & Int32(31)
        policy = weight_stream_policy(Int32(1))

        row0 = lane >> Int32(2)
        r0c = min(row0, rows - Int32(1))
        x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)

        n_tiles = self.n // (16 * n16_cta)
        tiles = Int32(n_tiles) if cutlass.const_expr(fuse_splits) else Int32(n_tiles * self.splits)

        while task < tiles:
            if cutlass.const_expr(fuse_splits):
                tile_n = task
                split = split_local
            else:
                if cutlass.const_expr(self.input_units):
                    tile_n = task % Int32(n_tiles)
                    split = task // Int32(n_tiles)
                else:
                    split = task % Int32(self.splits)
                    tile_n = task // Int32(self.splits)

            n16_global = tile_n * Int32(n16_cta) + n16_local
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((2, 2), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = Int32(sub * blocks_per_sub) + b_local
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((2, 2), Float32)
                    acc.fill(Float32(0.0))
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
                    w_kb = w_base + tile_kb.to(Int64) * Int64(256)

                    a0_buf = cute.make_rmem_tensor((8,), Uint32)
                    a2_buf = cute.make_rmem_tensor((8,), Uint32)
                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        a0_buf[k16] = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                        a2_buf[k16] = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                        u0, u1 = _ld_l2_v2_off_pf(w_kb, k16 * 2048, policy)
                        u0_buf[k16], u1_buf[k16] = u0, u1
                    for k16 in cutlass.range_constexpr(8):
                        b0, b1, b2, b3 = _decode_k8_words_shfl(
                            u0_buf[k16], u1_buf[k16], prev_lane,
                            self.e4m3, self.codec, self.input_bf16)
                        d0, d1, _, _ = self.mma_ready(
                            acc[0, 0], acc[0, 1], Float32(0.0), Float32(0.0),
                            a0_buf[k16], Uint32(0), a2_buf[k16], Uint32(0), b0, b1)
                        acc[0, 0], acc[0, 1] = d0, d1
                        d0, d1, _, _ = self.mma_ready(
                            acc[1, 0], acc[1, 1], Float32(0.0), Float32(0.0),
                            a0_buf[k16], Uint32(0), a2_buf[k16], Uint32(0), b2, b3)
                        acc[1, 0], acc[1, 1] = d0, d1
                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(2):
                                total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales.iterator.toint(), kb)
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(2):
                                    total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                        else:
                            group_id = split_local * Int32(n16_cta) + n16_local
                            b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                            slot_addr = smem_lane + (group_id * Int32(8 - blocks_per_sub) + b_rem_dyn) * Int32(512)
                            for n in cutlass.range_constexpr(2):
                                st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])

            if cutlass.const_expr(b_sub > 1):
                cute.arch.sync_threads()
                if sub == Int32(0):
                    group_id = split_local * Int32(n16_cta) + n16_local
                    group_base = smem_lane + group_id * Int32((8 - blocks_per_sub) * 512)
                    for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                        kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                        if cutlass.const_expr(self.k % 1024 == 0):
                            scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                            for n in cutlass.range_constexpr(2):
                                t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 512 + n * 256)
                                total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                        else:
                            if kb_rem < Int32(self.k // 128):
                                scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                for n in cutlass.range_constexpr(2):
                                    t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 512 + n * 256)
                                    total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                    total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
            col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
            if sub == Int32(0):
                if row0 < rows:
                    p_off = ((row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    p_addr = partial.iterator.toint() + p_off
                    for n in cutlass.range_constexpr(2):
                        st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
                    if cutlass.const_expr(self.splits == 1):
                        o_addr = output.iterator.toint() + p_off
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(o_addr + Int64(n * 32), Float32(0.0) + total[n, 0], Float32(0.0) + total[n, 1])
                if cutlass.const_expr(fuse_splits and self.splits > 1):
                    if split_local > Int32(0):
                        pb_addr = smem_lane + Int32(phase_a_slots * 512) + (n16_local * Int32(self.splits - 1) + (split_local - Int32(1))) * Int32(512)
                        for n in cutlass.range_constexpr(2):
                            st_shared_v2_f32_offset(pb_addr, n * 256, total[n, 0], total[n, 1])

            if cutlass.const_expr(fuse_splits and self.splits > 1):
                cute.arch.sync_threads()
                if sub == Int32(0) and split_local == Int32(0) and row0 < rows:
                    pb_base = smem_lane + Int32(phase_a_slots * 512) + n16_local * Int32((self.splits - 1) * 512)
                    o_off = (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    o_addr = output.iterator.toint() + o_off
                    for n in cutlass.range_constexpr(2):
                        s0 = Float32(0.0) + total[n, 0]
                        s1 = Float32(0.0) + total[n, 1]
                        for sp in cutlass.range_constexpr(self.splits - 1):
                            p0, p1 = ld_shared_v2_f32_offset(pb_base, sp * 512 + n * 256)
                            s0 = s0 + p0
                            s1 = s1 + p1
                        st_global_v2_f32(o_addr + Int64(n * 32), s0, s1)

            if task + step < tiles:
                cute.arch.sync_threads()
            task += step

    @cute.kernel
    def multiply_k8_opt_16(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        n16_cta: cutlass.Constexpr, fuse_splits: cutlass.Constexpr, b_sub: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        n16_local = warp % Int32(n16_cta) if cutlass.const_expr(n16_cta > 1) else Int32(0)
        rem = warp // Int32(n16_cta) if cutlass.const_expr(n16_cta > 1) else warp
        sub = rem % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        split_local = rem // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else rem

        blocks_per_sub = 8 // b_sub
        n_groups = n16_cta * (self.splits if fuse_splits else 1)
        phase_a_slots = n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0
        phase_b_slots = n16_cta * (self.splits - 1) if (fuse_splits and self.splits > 1) else 0
        total_f32 = (phase_a_slots + phase_b_slots) * 256
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._k6_opt_storage(total_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        x = inputs[rotation_id]
        w_base = payload.iterator.toint() + lane.to(Int64) * Int64(8)
        prev_lane = (lane + Int32(31)) & Int32(31)
        policy = weight_stream_policy(Int32(1))

        row0 = lane >> Int32(2)
        row1 = row0 + Int32(8)
        r0c = min(row0, rows - Int32(1))
        r1c = min(row1, rows - Int32(1))
        x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)
        x1_row = x + (r1c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)

        n_tiles = self.n // (16 * n16_cta)
        tiles = Int32(n_tiles) if cutlass.const_expr(fuse_splits) else Int32(n_tiles * self.splits)

        while task < tiles:
            if cutlass.const_expr(fuse_splits):
                tile_n = task
                split = split_local
            else:
                if cutlass.const_expr(self.input_units):
                    tile_n = task % Int32(n_tiles)
                    split = task // Int32(n_tiles)
                else:
                    split = task % Int32(self.splits)
                    tile_n = task // Int32(self.splits)

            n16_global = tile_n * Int32(n16_cta) + n16_local
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = Int32(sub * blocks_per_sub) + b_local
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((2, 4), Float32)
                    acc.fill(Float32(0.0))
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    x1_kb = x1_row + kb.to(Int64) * Int64(256)
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
                    w_kb = w_base + tile_kb.to(Int64) * Int64(256)

                    a0_buf = cute.make_rmem_tensor((8,), Uint32)
                    a1_buf = cute.make_rmem_tensor((8,), Uint32)
                    a2_buf = cute.make_rmem_tensor((8,), Uint32)
                    a3_buf = cute.make_rmem_tensor((8,), Uint32)
                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        a0_buf[k16] = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                        a2_buf[k16] = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                        a1_buf[k16] = ld_global_nc_u32_offset(x1_kb, k16 * 32)
                        a3_buf[k16] = ld_global_nc_u32_offset(x1_kb, k16 * 32 + 16)
                        u0, u1 = _ld_l2_v2_off_pf(w_kb, k16 * 2048, policy)
                        u0_buf[k16], u1_buf[k16] = u0, u1
                    for k16 in cutlass.range_constexpr(8):
                        b0, b1, b2, b3 = _decode_k8_words_shfl(
                            u0_buf[k16], u1_buf[k16], prev_lane,
                            self.e4m3, self.codec, self.input_bf16)
                        d0, d1, d2, d3 = self.mma_ready(
                            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                            a0_buf[k16], a1_buf[k16], a2_buf[k16], a3_buf[k16], b0, b1)
                        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = self.mma_ready(
                            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                            a0_buf[k16], a1_buf[k16], a2_buf[k16], a3_buf[k16], b2, b3)
                        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = d0, d1, d2, d3
                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(4):
                                total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales.iterator.toint(), kb)
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(4):
                                    total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                        else:
                            group_id = split_local * Int32(n16_cta) + n16_local
                            b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                            slot_addr = smem_lane + (group_id * Int32(8 - blocks_per_sub) + b_rem_dyn) * Int32(1024)
                            for n in cutlass.range_constexpr(2):
                                st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])
                                st_shared_v2_f32_offset(slot_addr, n * 256 + 512, acc[n, 2], acc[n, 3])

            if cutlass.const_expr(b_sub > 1):
                cute.arch.sync_threads()
                if sub == Int32(0):
                    group_id = split_local * Int32(n16_cta) + n16_local
                    group_base = smem_lane + group_id * Int32((8 - blocks_per_sub) * 1024)
                    for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                        kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                        if cutlass.const_expr(self.k % 1024 == 0):
                            scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                            for n in cutlass.range_constexpr(2):
                                t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 1024 + n * 256)
                                t2, t3 = ld_shared_v2_f32_offset(group_base, b_rem * 1024 + n * 256 + 512)
                                total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                                total[n, 2] = fma_rn_f32(t2, scale_rem, total[n, 2])
                                total[n, 3] = fma_rn_f32(t3, scale_rem, total[n, 3])
                        else:
                            if kb_rem < Int32(self.k // 128):
                                scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                for n in cutlass.range_constexpr(2):
                                    t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 1024 + n * 256)
                                    t2, t3 = ld_shared_v2_f32_offset(group_base, b_rem * 1024 + n * 256 + 512)
                                    total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                    total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                                    total[n, 2] = fma_rn_f32(t2, scale_rem, total[n, 2])
                                    total[n, 3] = fma_rn_f32(t3, scale_rem, total[n, 3])
            col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
            if sub == Int32(0):
                p_off = ((row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                p_addr = partial.iterator.toint() + p_off
                if row0 < rows:
                    for n in cutlass.range_constexpr(2):
                        st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
                    if cutlass.const_expr(self.splits == 1):
                        o_addr = output.iterator.toint() + p_off
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(o_addr + Int64(n * 32), Float32(0.0) + total[n, 0], Float32(0.0) + total[n, 1])
                if row1 < rows:
                    p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                    for n in cutlass.range_constexpr(2):
                        st_global_v2_f32(p_addr1 + Int64(n * 32), total[n, 2], total[n, 3])
                    if cutlass.const_expr(self.splits == 1):
                        o_addr1 = output.iterator.toint() + p_off + Int64(8 * self.n * 4)
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(o_addr1 + Int64(n * 32), Float32(0.0) + total[n, 2], Float32(0.0) + total[n, 3])
                if cutlass.const_expr(fuse_splits and self.splits > 1):
                    if split_local > Int32(0):
                        pb_addr = smem_lane + Int32(phase_a_slots * 1024) + (n16_local * Int32(self.splits - 1) + (split_local - Int32(1))) * Int32(1024)
                        for n in cutlass.range_constexpr(2):
                            st_shared_v2_f32_offset(pb_addr, n * 256, total[n, 0], total[n, 1])
                            st_shared_v2_f32_offset(pb_addr, n * 256 + 512, total[n, 2], total[n, 3])

            if cutlass.const_expr(fuse_splits and self.splits > 1):
                cute.arch.sync_threads()
                if sub == Int32(0) and split_local == Int32(0):
                    pb_base = smem_lane + Int32(phase_a_slots * 1024) + n16_local * Int32((self.splits - 1) * 1024)
                    o_off = (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    o_addr = output.iterator.toint() + o_off
                    if row0 < rows:
                        for n in cutlass.range_constexpr(2):
                            s0 = Float32(0.0) + total[n, 0]
                            s1 = Float32(0.0) + total[n, 1]
                            for sp in cutlass.range_constexpr(self.splits - 1):
                                p0, p1 = ld_shared_v2_f32_offset(pb_base, sp * 1024 + n * 256)
                                s0 = s0 + p0
                                s1 = s1 + p1
                            st_global_v2_f32(o_addr + Int64(n * 32), s0, s1)
                    if row1 < rows:
                        o_addr1 = o_addr + Int64(8 * self.n * 4)
                        for n in cutlass.range_constexpr(2):
                            s2 = Float32(0.0) + total[n, 2]
                            s3 = Float32(0.0) + total[n, 3]
                            for sp in cutlass.range_constexpr(self.splits - 1):
                                p2, p3 = ld_shared_v2_f32_offset(pb_base, sp * 1024 + n * 256 + 512)
                                s2 = s2 + p2
                                s3 = s3 + p3
                            st_global_v2_f32(o_addr1 + Int64(n * 32), s2, s3)

            if task + step < tiles:
                cute.arch.sync_threads()
            task += step

    @cute.jit
    def _launch_k8_opt(self, inputs: cute.Tensor, payload: cute.Tensor,
                       scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                       rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                       n16_narrow: cutlass.Constexpr, fuse_narrow: cutlass.Constexpr, b_sub_narrow: cutlass.Constexpr,
                       n16_16: cutlass.Constexpr, fuse_16: cutlass.Constexpr, b_sub_16: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None):
        if rows <= Int32(_K6_NARROW_ROWS):
            n_tiles = self.n // (16 * n16_narrow)
            tiles = Int32(n_tiles) if cutlass.const_expr(fuse_narrow) else Int32(n_tiles * self.splits)
            warps = n16_narrow * (self.splits if fuse_narrow else 1) * b_sub_narrow
            min_bmp = 2 if warps <= 4 else 1
            self.multiply_k8_opt_narrow(
                inputs, payload, scales, partial, output, rows, rotation_id,
                n16_narrow, fuse_narrow, b_sub_narrow, live_rows_ptr
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(32 * warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream)
            if cutlass.const_expr((not fuse_narrow) and self.splits > 1):
                r_blocks = Int32(self.n // 512) if cutlass.const_expr(self.n % 512 == 0) else Int32(self.n // 128)
                self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * r_blocks, cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)
        else:
            n_tiles = self.n // (16 * n16_16)
            tiles = Int32(n_tiles) if cutlass.const_expr(fuse_16) else Int32(n_tiles * self.splits)
            warps = n16_16 * (self.splits if fuse_16 else 1) * b_sub_16
            min_bmp = 2 if warps <= 4 else 1
            self.multiply_k8_opt_16(
                inputs, payload, scales, partial, output, rows, rotation_id,
                n16_16, fuse_16, b_sub_16, live_rows_ptr
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(32 * warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream)
            if cutlass.const_expr((not fuse_16) and self.splits > 1):
                r_blocks = Int32(self.n // 512) if cutlass.const_expr(self.n % 512 == 0) else Int32(self.n // 128)
                self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * r_blocks, cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)

    @cute.jit
    def _launch_k8_mult(self, inputs: cute.Tensor, payload: cute.Tensor,
                        scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                        rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        tiles = Int32(self.n // 128 * self.splits)
        # 481-672 tiles keep the shuffle-free 2-CTA/SM wave (576 and 672 tiles
        # measured); K1536 x N>=16384 (12 K blocks, wide N) loses 4-7% to shuffles.
        if cutlass.const_expr(self.compact_head_shard or self.n > 65536 or (480 < (self.n // 128) * self.splits <= 672)
                              or (self.k == 1536 and self.n >= 16384)):
            self.multiply(inputs, payload, scales, partial, rows, rotation_id, False, live_rows_ptr).launch(
                grid=(min(((rows + Int32(15)) // Int32(16)) * tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        elif cutlass.const_expr(self.splits >= 16):
            if rows <= Int32(2):
                self.multiply(inputs, payload, scales, partial, rows, rotation_id, False, live_rows_ptr).launch(
                    grid=(min(((rows + Int32(15)) // Int32(16)) * tiles, cta_limit), 1, 1),
                    block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
            else:
                self.multiply(inputs, payload, scales, partial, rows, rotation_id, True, live_rows_ptr).launch(
                    grid=(min(((rows + Int32(15)) // Int32(16)) * tiles, cta_limit), 1, 1),
                    block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        else:
            self.multiply(inputs, payload, scales, partial, rows, rotation_id, True, live_rows_ptr).launch(
                grid=(min(((rows + Int32(15)) // Int32(16)) * tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        if cutlass.const_expr(not self.compact_head_shard and 480 < (self.n // 128) * self.splits <= 672):
            if rows <= Int32(2):
                self.reduce_nc_128(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)
            else:
                self.reduce(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)
        else:
            r_blocks = Int32(self.n // 512) if cutlass.const_expr(self.n % 512 == 0) else Int32(self.n // 128)
            self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                grid=(min(rows * r_blocks, cta_limit), 1, 1),
                block=(128, 1, 1), stream=stream)

    def _k8_wide_wins(self):
        """multiply_k8_wide rows 9-32: measured wins at 257-480 and >672 tiles.

        At <=256 tiles it underfills (8192x4096 0.94x) and at 512-672 it
        loses to multiply_wide(2, 8) (12288x7168 0.85-0.99x), so those keep
        the shipped route."""
        tiles = (self.n // 128) * self.splits
        return 256 < tiles <= 480 or tiles > 672

    @cute.jit
    def _decode_k8(self, inputs: cute.Tensor, payload: cute.Tensor,
                   scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                   rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        r_blocks = Int32(self.n // 512) if cutlass.const_expr(self.n % 512 == 0) else Int32(self.n // 128)
        if rows <= Int32(self.decode_rows):
            if cutlass.const_expr(self.parallel_k128):
                self._launch_parallel_k128(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.splits == 1):
                self._launch_k8_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 4, 1, True, 2, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.n <= 2048 and self.splits <= 8):
                self._launch_k8_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 2, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.splits == 2 and self.n <= 8192):
                self._launch_k8_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 2, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.splits == 4 and self.n <= 8192):
                if rows <= Int32(_K6_NARROW_ROWS):
                    self._launch_k8_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 1, live_rows_ptr=live_rows_ptr)
                else:
                    self._launch_k8_mult(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                self._launch_k8_mult(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        elif rows <= Int32(_K6_WIDE2_ROWS):
            if cutlass.const_expr(self.splits == 1):
                if rows <= Int32(16):
                    self.multiply_k8_opt_16(
                        inputs, payload, scales, partial, output, rows, rotation_id,
                        1, True, 2, live_rows_ptr
                    ).launch(
                        grid=(min(Int32(self.n // 16), cta_limit), 1, 1),
                        block=(64, 1, 1), min_blocks_per_mp=2, stream=stream)
                else:
                    tiles = Int32(self.n // 128 * self.splits)
                    self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 2, 4, live_rows_ptr).launch(
                        grid=(min(tiles, cta_limit), 1, 1),
                        block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
                    self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                        grid=(min(rows * r_blocks, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)
            elif cutlass.const_expr(480 < (self.n // 128) * self.splits <= 640
                                    or (self.splits >= 8 and self.n <= 65536
                                        and not self._k8_wide_wins())):
                tiles = Int32(self.n // 128 * self.splits)
                self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 2, 8, live_rows_ptr).launch(
                    grid=(min(tiles, cta_limit), 1, 1),
                    block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
                self.reduce(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1), block=(128, 1, 1), stream=stream)
            elif cutlass.const_expr(self.splits >= 8 and self.n <= 65536):
                tiles = Int32(self.n // 128 * self.splits)
                self.multiply_k8_wide(inputs, payload, scales, partial, output, rows, rotation_id, 2, 8, live_rows_ptr).launch(
                    grid=(min(tiles, cta_limit), 1, 1),
                    block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
                self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * r_blocks, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)
            else:
                tiles = Int32(self.n // 128 * self.splits)
                self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 2, 4, live_rows_ptr).launch(
                    grid=(min(tiles, cta_limit), 1, 1),
                    block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
                self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * r_blocks, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)
        elif rows <= Int32(_K6_WIDE3_ROWS):
            tiles = Int32(self.n // 128 * self.splits)
            self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 3, 4, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
            self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                grid=(min(rows * r_blocks, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)
        else:
            tiles = Int32(self.n // 128 * self.splits)
            self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 4, 4, live_rows_ptr).launch(
                grid=(min(((rows + Int32(63)) // Int32(64)) * tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
            self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                grid=(min(rows * r_blocks, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)


    @cute.jit
    def _launch_head_tile(self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
                          output: cute.Tensor, rows: Int32, rotation_id: Int32,
                          cta_limit: Int32, stream: cuda.CUstream, frags: cutlass.Constexpr,
                          half_tail: cutlass.Constexpr = False):
        self.multiply_head_tile(inputs, payload, scales, output, rows, rotation_id, frags, half_tail).launch(
            grid=(min(Int32(self.n // (64 if frags >= 5 else 128)), cta_limit), 1, 1), block=(256, 1, 1),
            min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def _head_copy_a(self, stage: Int32, x: Int64, tid: Int32, rows: Int32,
                     frags: cutlass.Constexpr):
        r, vec = tid >> Int32(4), tid & Int32(15)
        dst = stage + r * Int32(256) + (vec ^ (r & Int32(7))) * Int32(16)
        src = x + (r * Int32(self.k * 2) + vec * Int32(16)).to(Int64)
        for m in cutlass.range_constexpr(frags):
            _cp_async4_zfill_offset(dst, m * 4096, src, m * 32 * self.k, rows - r, m * 16)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def multiply_head_tile(self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
                           output: cute.Tensor, rows: Int32, rotation_id: Int32,
                           frags: cutlass.Constexpr, half_tail: cutlass.Constexpr):
        # Many independent vocabulary tiles: keep the K1024 subtotals and the
        # ordered final fold local rather than round-tripping five global planes.
        tid, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        warp, lane = tid >> Int32(5), tid & Int32(31)
        x = inputs[rotation_id]
        # Above 64 rows each warp reconstructs only its own four values (N8).
        # Half as many accumulator columns permit more CTAs to reside per SM.
        n8 = 1 if frags >= 5 else 2
        stage_bytes = frags * 4096
        buf = cutlass_utils.SmemAllocator().allocate(self._k6_opt_storage(2 * stage_bytes // 4))
        sa = shared_ptr_to_u32(buf.smem.data_ptr())
        r = lane & Int32(15)
        a_lane = r * Int32(256) + ((lane >> Int32(4)) ^ (r & Int32(7))) * Int32(16)
        prev = (lane - Int32(1)) & Int32(31)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        lane_byte = lane * Int32(8)
        if cutlass.const_expr(self.bits == 6):
            lane_byte = ((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))) * Int32(4)
        n16 = warp if cutlass.const_expr(n8 == 2) else warp >> Int32(1)
        w_lane = payload.iterator.toint() + (n16 * Int32(32 * self.bits) + lane_byte).to(Int64)
        policy = weight_stream_policy(Int32(1))
        while tile < Int32(self.n // (64 * n8)):
            self._head_copy_a(sa, x, tid, rows, frags)
            grand = cute.make_rmem_tensor((frags, n8, 4), Float32)
            subtotal = cute.make_rmem_tensor((frags, n8, 4), Float32)
            grand.fill(Float32(0.0))
            subtotal.fill(Float32(0.0))
            w_tile = w_lane + tile.to(Int64) * Int64(self.k * 16 * self.bits)
            if cutlass.const_expr(n8 == 1):
                w_tile = (w_lane + (tile >> Int32(1)).to(Int64) * Int64(self.k * 16 * self.bits)
                          + (tile & Int32(1)).to(Int64) * Int64(4 * 32 * self.bits))
            for kb in cutlass.range(self.k // 128, unroll=1):
                w_base = w_tile + kb.to(Int64) * Int64(2048 * self.bits)
                w = cute.make_rmem_tensor((8, 2), Uint32)
                for k16 in cutlass.range_constexpr(8):
                    if cutlass.const_expr(self.bits == 6):
                        w[k16, 0] = _ld_global_nc_u32_l2hint_offset(w_base, k16 * 1536, policy)
                        w[k16, 1] = _ld_global_nc_u32_l2hint_offset(w_base, k16 * 1536 + 4, policy)
                    else:
                        w[k16, 0], w[k16, 1] = _ld_l2_v2_off_pf(w_base, k16 * 2048, policy)
                stage = kb & Int32(1)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if kb + Int32(1) < Int32(self.k // 128):
                    self._head_copy_a(sa + (stage ^ Int32(1)) * Int32(stage_bytes),
                                      x + (kb + Int32(1)).to(Int64) * Int64(256), tid, rows, frags)
                acc = cute.make_rmem_tensor((frags, n8, 4), Float32)
                acc.fill(Float32(0.0))
                for k16 in cutlass.range_constexpr(8):
                    if cutlass.const_expr(n8 == 1):
                        b0, b1 = _head_decode_n8(w[k16, 0], w[k16, 1], prev, shift, warp & Int32(1), self.bits)
                        b2, b3 = Uint32(0), Uint32(0)
                    elif cutlass.const_expr(self.bits == 6):
                        b0, b1, b2, b3 = _decode_k6_words_shfl(w[k16, 0], w[k16, 1], prev, shift,
                                                               False, False, True)
                    else:
                        b0, b1, b2, b3 = _decode_k8_words_shfl(w[k16, 0], w[k16, 1], prev,
                                                               False, False, True)
                    a = sa + stage * Int32(stage_bytes) + (a_lane ^ Int32(k16 * 32))
                    if cutlass.const_expr(half_tail):
                        # W[N16,K16] @ X[M8,K16]^T: use one MMA instead of
                        # padding M49-56 to 64 and executing two N8 MMAs.
                        tr = lane & Int32(7)
                        tc = (lane >> Int32(3)) & Int32(1)
                        ta = tr * Int32(256) + (tc ^ tr) * Int32(16)
                        x0, x1 = ldmatrix_m8n8x2_b16(sa + stage * Int32(stage_bytes) + Int32(3 * 4096)
                                                     + (ta ^ Int32(k16 * 32)))
                        t0, t1, t2, t3 = self.mma_ready(
                            acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3],
                            b0, b2, b1, b3, x0, x1)
                        acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3] = t0, t1, t2, t3
                    for m in cutlass.range_constexpr(frags - (1 if half_tail else 0)):
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(a, m * 4096)
                        for n in cutlass.range_constexpr(n8):
                            u = b0 if cutlass.const_expr(n == 0) else b2
                            v = b1 if cutlass.const_expr(n == 0) else b3
                            d0, d1, d2, d3 = self.mma_ready(
                                acc[m, n, 0], acc[m, n, 1], acc[m, n, 2], acc[m, n, 3],
                                a0, a1, a2, a3, u, v)
                            acc[m, n, 0], acc[m, n, 1], acc[m, n, 2], acc[m, n, 3] = d0, d1, d2, d3
                scale = _side_value(scales.iterator.toint(), kb)
                for i in cutlass.range_constexpr(frags * n8 * 4):
                    subtotal[i] = fma_rn_f32(acc[i], scale, subtotal[i])
                if (kb & Int32(7)) == Int32(7) or kb == Int32(self.k // 128 - 1):
                    for i in cutlass.range_constexpr(frags * n8 * 4):
                        grand[i] = add_rn_f32(grand[i], subtotal[i])
                    subtotal.fill(Float32(0.0))
            col = tile * Int32(64 * n8) + warp * Int32(8 * n8) + (lane & Int32(3)) * Int32(2)
            if cutlass.const_expr(half_tail):
                # The transposed accumulator's row is an output column.
                tail_col = tile * Int32(128) + warp * Int32(16) + (lane >> Int32(2))
                for v in cutlass.range_constexpr(4):
                    tail_row = Int32(48 + v % 2) + (lane & Int32(3)) * Int32(2)
                    if tail_row < rows:
                        output[tail_row * Int32(self.n) + tail_col + Int32(8 * (v // 2))] = grand[3, 0, v]
            for m in cutlass.range_constexpr(frags - (1 if half_tail else 0)):
                for half in cutlass.range_constexpr(2):
                    row = (lane >> Int32(2)) + Int32(16 * m + 8 * half)
                    if row < rows:
                        dst = output.iterator.toint() + (row * Int32(self.n) + col).to(Int64) * Int64(4)
                        for n in cutlass.range_constexpr(n8):
                            _st_global_cs_v2_f32_offset(dst, n * 32, grand[m, n, 2 * half], grand[m, n, 2 * half + 1])
            tile += step

    @cute.jit
    def _launch_parallel_k128(self, inputs: cute.Tensor, payload: cute.Tensor,
                              scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                              rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        # One N16 tile owns its complete reduction. Four warps per split expose
        # independent K128 accumulators, rather than issuing 8 K128s in series.
        # Use the complete MMA fragment even at M1: this is one existing row
        # bucket and the resulting kernel also handles the verification tail.
        tiles = Int32(self.n // 16)
        warps = self.splits * 4
        if cutlass.const_expr(self.bits == 6):
            self.multiply_k6_opt_16(inputs, payload, scales, partial, output, rows, rotation_id,
                                    1, True, 4, live_rows_ptr).launch(grid=(min(tiles, cta_limit), 1, 1),
                                                       block=(32 * warps, 1, 1),
                                                       min_blocks_per_mp=1, stream=stream)
        else:
            self.multiply_k8_opt_16(inputs, payload, scales, partial, output, rows, rotation_id,
                                    1, True, 4, live_rows_ptr).launch(grid=(min(tiles, cta_limit), 1, 1),
                                                       block=(32 * warps, 1, 1),
                                                       min_blocks_per_mp=1, stream=stream)

    def _k6_opt_storage(self, num_f32: int):
        class Storage:
            pass
        Storage.__annotations__ = {
            "smem": cute.struct.Align[cute.struct.MemRange[Float32, max(16, num_f32)], 16],
        }
        return cute.struct(Storage)

    @cute.kernel
    def multiply_k6_opt_narrow(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        n16_cta: cutlass.Constexpr, fuse_splits: cutlass.Constexpr, b_sub: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        n16_local = warp % Int32(n16_cta) if cutlass.const_expr(n16_cta > 1) else Int32(0)
        rem = warp // Int32(n16_cta) if cutlass.const_expr(n16_cta > 1) else warp
        sub = rem % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        split_local = rem // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else rem

        blocks_per_sub = 8 // b_sub
        n_groups = n16_cta * (self.splits if fuse_splits else 1)
        phase_a_slots = n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0
        phase_b_slots = n16_cta * (self.splits - 1) if (fuse_splits and self.splits > 1) else 0
        total_f32 = (phase_a_slots + phase_b_slots) * 128
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._k6_opt_storage(total_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        x = inputs[rotation_id]
        idx0 = (lane >> Int32(1)) * Int32(3) + (lane & Int32(1))
        w_base = payload.iterator.toint() + idx0.to(Int64) * Int64(4)
        prev_lane = (lane + Int32(31)) & Int32(31)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        policy = weight_stream_policy(Int32(1))

        row0 = lane >> Int32(2)
        r0c = min(row0, rows - Int32(1))
        x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)

        n_tiles = self.n // (16 * n16_cta)
        tiles = Int32(n_tiles) if cutlass.const_expr(fuse_splits) else Int32(n_tiles * self.splits)

        while task < tiles:
            if cutlass.const_expr(fuse_splits):
                tile_n = task
                split = split_local
            else:
                if cutlass.const_expr(self.input_units):
                    tile_n = task % Int32(n_tiles)
                    split = task // Int32(n_tiles)
                else:
                    split = task % Int32(self.splits)
                    tile_n = task // Int32(self.splits)

            n16_global = tile_n * Int32(n16_cta) + n16_local
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((2, 2), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = Int32(sub * blocks_per_sub) + b_local
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((2, 2), Float32)
                    acc.fill(Float32(0.0))
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
                    w_kb = w_base + tile_kb.to(Int64) * Int64(192)

                    if cutlass.const_expr(self.splits == 8):
                        for k16 in cutlass.range_constexpr(8):
                            a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                            a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            b0, b1, b2, b3 = _decode_k6_pair_shfl(
                                w_kb, k16 * 1536, prev_lane, shift,
                                self.e4m3, self.mul1, self.input_bf16, policy)
                            d0, d1, _, _ = self.mma_ready(
                                acc[0, 0], acc[0, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1)
                            acc[0, 0], acc[0, 1] = d0, d1
                            d0, d1, _, _ = self.mma_ready(
                                acc[1, 0], acc[1, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b2, b3)
                            acc[1, 0], acc[1, 1] = d0, d1
                    else:
                        a0_buf = cute.make_rmem_tensor((8,), Uint32)
                        a2_buf = cute.make_rmem_tensor((8,), Uint32)
                        w0_buf = cute.make_rmem_tensor((8,), Uint32)
                        w1_buf = cute.make_rmem_tensor((8,), Uint32)
                        for k16 in cutlass.range_constexpr(8):
                            a0_buf[k16] = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                            a2_buf[k16] = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            w0_buf[k16] = _ld_global_nc_u32_l2hint_offset(w_kb, k16 * 1536, policy)
                            w1_buf[k16] = _ld_global_nc_u32_l2hint_offset(w_kb, k16 * 1536 + 4, policy)
                        for k16 in cutlass.range_constexpr(8):
                            b0, b1, b2, b3 = _decode_k6_words_shfl(
                                w0_buf[k16], w1_buf[k16], prev_lane, shift,
                                self.e4m3, self.mul1, self.input_bf16)
                            d0, d1, _, _ = self.mma_ready(
                                acc[0, 0], acc[0, 1], Float32(0.0), Float32(0.0),
                                a0_buf[k16], Uint32(0), a2_buf[k16], Uint32(0), b0, b1)
                            acc[0, 0], acc[0, 1] = d0, d1
                            d0, d1, _, _ = self.mma_ready(
                                acc[1, 0], acc[1, 1], Float32(0.0), Float32(0.0),
                                a0_buf[k16], Uint32(0), a2_buf[k16], Uint32(0), b2, b3)
                            acc[1, 0], acc[1, 1] = d0, d1
                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(2):
                                total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales.iterator.toint(), kb)
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(2):
                                    total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                        else:
                            group_id = split_local * Int32(n16_cta) + n16_local
                            b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                            slot_addr = smem_lane + (group_id * Int32(8 - blocks_per_sub) + b_rem_dyn) * Int32(512)
                            for n in cutlass.range_constexpr(2):
                                st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])

            if cutlass.const_expr(b_sub > 1):
                cute.arch.sync_threads()
                if sub == Int32(0):
                    group_id = split_local * Int32(n16_cta) + n16_local
                    group_base = smem_lane + group_id * Int32((8 - blocks_per_sub) * 512)
                    for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                        kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                        if cutlass.const_expr(self.k % 1024 == 0):
                            scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                            for n in cutlass.range_constexpr(2):
                                t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 512 + n * 256)
                                total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                        else:
                            if kb_rem < Int32(self.k // 128):
                                scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                for n in cutlass.range_constexpr(2):
                                    t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 512 + n * 256)
                                    total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                    total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
            col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
            if sub == Int32(0):
                if row0 < rows:
                    p_off = ((row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    p_addr = partial.iterator.toint() + p_off
                    for n in cutlass.range_constexpr(2):
                        st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
                    if cutlass.const_expr(self.splits == 1):
                        o_addr = output.iterator.toint() + p_off
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(o_addr + Int64(n * 32), Float32(0.0) + total[n, 0], Float32(0.0) + total[n, 1])
                if cutlass.const_expr(fuse_splits and self.splits > 1):
                    if split_local > Int32(0):
                        pb_addr = smem_lane + Int32(phase_a_slots * 512) + (n16_local * Int32(self.splits - 1) + (split_local - Int32(1))) * Int32(512)
                        for n in cutlass.range_constexpr(2):
                            st_shared_v2_f32_offset(pb_addr, n * 256, total[n, 0], total[n, 1])

            if cutlass.const_expr(fuse_splits and self.splits > 1):
                cute.arch.sync_threads()
                if sub == Int32(0) and split_local == Int32(0) and row0 < rows:
                    pb_base = smem_lane + Int32(phase_a_slots * 512) + n16_local * Int32((self.splits - 1) * 512)
                    o_off = (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    o_addr = output.iterator.toint() + o_off
                    for n in cutlass.range_constexpr(2):
                        s0 = Float32(0.0) + total[n, 0]
                        s1 = Float32(0.0) + total[n, 1]
                        for sp in cutlass.range_constexpr(self.splits - 1):
                            p0, p1 = ld_shared_v2_f32_offset(pb_base, sp * 512 + n * 256)
                            s0 = s0 + p0
                            s1 = s1 + p1
                        st_global_v2_f32(o_addr + Int64(n * 32), s0, s1)

            if task + step < tiles:
                cute.arch.sync_threads()
            task += step

    @cute.kernel
    def multiply_k6_opt_16(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        n16_cta: cutlass.Constexpr, fuse_splits: cutlass.Constexpr, b_sub: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None,
    ):
        bucket_rows = rows
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        n16_local = warp % Int32(n16_cta) if cutlass.const_expr(n16_cta > 1) else Int32(0)
        rem = warp // Int32(n16_cta) if cutlass.const_expr(n16_cta > 1) else warp
        sub = rem % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        split_local = rem // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else rem

        blocks_per_sub = 8 // b_sub
        n_groups = n16_cta * (self.splits if fuse_splits else 1)
        phase_a_slots = n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0
        phase_b_slots = n16_cta * (self.splits - 1) if (fuse_splits and self.splits > 1) else 0
        total_f32 = (phase_a_slots + phase_b_slots) * 256
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._k6_opt_storage(total_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        x = inputs[rotation_id]
        idx0 = (lane >> Int32(1)) * Int32(3) + (lane & Int32(1))
        w_base = payload.iterator.toint() + idx0.to(Int64) * Int64(4)
        prev_lane = (lane + Int32(31)) & Int32(31)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        policy = weight_stream_policy(Int32(1))

        row0 = lane >> Int32(2)
        row1 = row0 + Int32(8)
        r0c = min(row0, rows - Int32(1))
        r1c = min(row1, rows - Int32(1))
        x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)
        x1_row = x + (r1c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)

        n_tiles = self.n // (16 * n16_cta)
        tiles = Int32(n_tiles) if cutlass.const_expr(fuse_splits) else Int32(n_tiles * self.splits)

        while task < tiles:
            if cutlass.const_expr(fuse_splits):
                tile_n = task
                split = split_local
            else:
                if cutlass.const_expr(self.input_units):
                    tile_n = task % Int32(n_tiles)
                    split = task // Int32(n_tiles)
                else:
                    split = task % Int32(self.splits)
                    tile_n = task // Int32(self.splits)

            n16_global = tile_n * Int32(n16_cta) + n16_local
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = Int32(sub * blocks_per_sub) + b_local
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((2, 4), Float32)
                    acc.fill(Float32(0.0))
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    x1_kb = x1_row + kb.to(Int64) * Int64(256)
                    tile_kb = nb * Int32(self.k // 16 * 8) + kb * Int32(64) + n16_sub
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + n16_sub
                    w_kb = w_base + tile_kb.to(Int64) * Int64(192)

                    if cutlass.const_expr(self.splits == 8):
                        for k16 in cutlass.range_constexpr(8):
                            a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                            a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            a1 = ld_global_nc_u32_offset(x1_kb, k16 * 32)
                            a3 = ld_global_nc_u32_offset(x1_kb, k16 * 32 + 16)
                            b0, b1, b2, b3 = _decode_k6_pair_shfl(
                                w_kb, k16 * 1536, prev_lane, shift,
                                self.e4m3, self.mul1, self.input_bf16, policy)
                            d0, d1, d2, d3 = self.mma_ready(
                                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                                a0, a1, a2, a3, b0, b1)
                            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = self.mma_ready(
                                acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                                a0, a1, a2, a3, b2, b3)
                            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = d0, d1, d2, d3
                    else:
                        a0_buf = cute.make_rmem_tensor((8,), Uint32)
                        a1_buf = cute.make_rmem_tensor((8,), Uint32)
                        a2_buf = cute.make_rmem_tensor((8,), Uint32)
                        a3_buf = cute.make_rmem_tensor((8,), Uint32)
                        w0_buf = cute.make_rmem_tensor((8,), Uint32)
                        w1_buf = cute.make_rmem_tensor((8,), Uint32)
                        for k16 in cutlass.range_constexpr(8):
                            a0_buf[k16] = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                            a2_buf[k16] = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            a1_buf[k16] = ld_global_nc_u32_offset(x1_kb, k16 * 32)
                            a3_buf[k16] = ld_global_nc_u32_offset(x1_kb, k16 * 32 + 16)
                            w0_buf[k16] = _ld_global_nc_u32_l2hint_offset(w_kb, k16 * 1536, policy)
                            w1_buf[k16] = _ld_global_nc_u32_l2hint_offset(w_kb, k16 * 1536 + 4, policy)
                        for k16 in cutlass.range_constexpr(8):
                            b0, b1, b2, b3 = _decode_k6_words_shfl(
                                w0_buf[k16], w1_buf[k16], prev_lane, shift,
                                self.e4m3, self.mul1, self.input_bf16)
                            d0, d1, d2, d3 = self.mma_ready(
                                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                                a0_buf[k16], a1_buf[k16], a2_buf[k16], a3_buf[k16], b0, b1)
                            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = self.mma_ready(
                                acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                                a0_buf[k16], a1_buf[k16], a2_buf[k16], a3_buf[k16], b2, b3)
                            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = d0, d1, d2, d3
                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales.iterator.toint(), kb)
                        for n in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(4):
                                total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales.iterator.toint(), kb)
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(4):
                                    total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                        else:
                            group_id = split_local * Int32(n16_cta) + n16_local
                            b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                            slot_addr = smem_lane + (group_id * Int32(8 - blocks_per_sub) + b_rem_dyn) * Int32(1024)
                            for n in cutlass.range_constexpr(2):
                                st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])
                                st_shared_v2_f32_offset(slot_addr, n * 256 + 512, acc[n, 2], acc[n, 3])

            if cutlass.const_expr(b_sub > 1):
                cute.arch.sync_threads()
                if sub == Int32(0):
                    group_id = split_local * Int32(n16_cta) + n16_local
                    group_base = smem_lane + group_id * Int32((8 - blocks_per_sub) * 1024)
                    for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                        kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                        if cutlass.const_expr(self.k % 1024 == 0):
                            scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                            for n in cutlass.range_constexpr(2):
                                t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 1024 + n * 256)
                                t2, t3 = ld_shared_v2_f32_offset(group_base, b_rem * 1024 + n * 256 + 512)
                                total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                                total[n, 2] = fma_rn_f32(t2, scale_rem, total[n, 2])
                                total[n, 3] = fma_rn_f32(t3, scale_rem, total[n, 3])
                        else:
                            if kb_rem < Int32(self.k // 128):
                                scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                for n in cutlass.range_constexpr(2):
                                    t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 1024 + n * 256)
                                    t2, t3 = ld_shared_v2_f32_offset(group_base, b_rem * 1024 + n * 256 + 512)
                                    total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                    total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                                    total[n, 2] = fma_rn_f32(t2, scale_rem, total[n, 2])
                                    total[n, 3] = fma_rn_f32(t3, scale_rem, total[n, 3])
            store_rows = _store_rows(bucket_rows, live_rows_ptr)
            col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
            if sub == Int32(0):
                p_off = ((row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                p_addr = partial.iterator.toint() + p_off
                if row0 < store_rows:
                    for n in cutlass.range_constexpr(2):
                        st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
                    if cutlass.const_expr(self.splits == 1):
                        o_addr = output.iterator.toint() + p_off
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(o_addr + Int64(n * 32), Float32(0.0) + total[n, 0], Float32(0.0) + total[n, 1])
                if row1 < store_rows:
                    p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                    for n in cutlass.range_constexpr(2):
                        st_global_v2_f32(p_addr1 + Int64(n * 32), total[n, 2], total[n, 3])
                    if cutlass.const_expr(self.splits == 1):
                        o_addr1 = output.iterator.toint() + p_off + Int64(8 * self.n * 4)
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(o_addr1 + Int64(n * 32), Float32(0.0) + total[n, 2], Float32(0.0) + total[n, 3])
                if cutlass.const_expr(fuse_splits and self.splits > 1):
                    if split_local > Int32(0):
                        pb_addr = smem_lane + Int32(phase_a_slots * 1024) + (n16_local * Int32(self.splits - 1) + (split_local - Int32(1))) * Int32(1024)
                        for n in cutlass.range_constexpr(2):
                            st_shared_v2_f32_offset(pb_addr, n * 256, total[n, 0], total[n, 1])
                            st_shared_v2_f32_offset(pb_addr, n * 256 + 512, total[n, 2], total[n, 3])

            if cutlass.const_expr(fuse_splits and self.splits > 1):
                cute.arch.sync_threads()
                if sub == Int32(0) and split_local == Int32(0):
                    pb_base = smem_lane + Int32(phase_a_slots * 1024) + n16_local * Int32((self.splits - 1) * 1024)
                    o_off = (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    o_addr = output.iterator.toint() + o_off
                    if row0 < store_rows:
                        for n in cutlass.range_constexpr(2):
                            s0 = Float32(0.0) + total[n, 0]
                            s1 = Float32(0.0) + total[n, 1]
                            for sp in cutlass.range_constexpr(self.splits - 1):
                                p0, p1 = ld_shared_v2_f32_offset(pb_base, sp * 1024 + n * 256)
                                s0 = s0 + p0
                                s1 = s1 + p1
                            st_global_v2_f32(o_addr + Int64(n * 32), s0, s1)
                    if row1 < store_rows:
                        o_addr1 = o_addr + Int64(8 * self.n * 4)
                        for n in cutlass.range_constexpr(2):
                            s2 = Float32(0.0) + total[n, 2]
                            s3 = Float32(0.0) + total[n, 3]
                            for sp in cutlass.range_constexpr(self.splits - 1):
                                p2, p3 = ld_shared_v2_f32_offset(pb_base, sp * 1024 + n * 256 + 512)
                                s2 = s2 + p2
                                s3 = s3 + p3
                            st_global_v2_f32(o_addr1 + Int64(n * 32), s2, s3)

            if task + step < tiles:
                cute.arch.sync_threads()
            task += step

    @cute.jit
    def _launch_k6_opt(self, inputs: cute.Tensor, payload: cute.Tensor,
                       scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                       rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                       n16_narrow: cutlass.Constexpr, fuse_narrow: cutlass.Constexpr, b_sub_narrow: cutlass.Constexpr,
                       n16_16: cutlass.Constexpr, fuse_16: cutlass.Constexpr, b_sub_16: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None,
                       ):
        if rows <= Int32(_K6_NARROW_ROWS):
            n_tiles = self.n // (16 * n16_narrow)
            tiles = Int32(n_tiles) if cutlass.const_expr(fuse_narrow) else Int32(n_tiles * self.splits)
            warps = n16_narrow * (self.splits if fuse_narrow else 1) * b_sub_narrow
            min_bmp = 2 if warps <= 4 else 1
            self.multiply_k6_opt_narrow(
                inputs, payload, scales, partial, output, rows, rotation_id,
                n16_narrow, fuse_narrow, b_sub_narrow, live_rows_ptr
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(32 * warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream)
            if cutlass.const_expr((not fuse_narrow) and self.splits > 1):
                r_blocks = Int32(self.n // 512) if cutlass.const_expr(self.n % 512 == 0) else Int32(self.n // 128)
                self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * r_blocks, cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)
        else:
            n_tiles = self.n // (16 * n16_16)
            tiles = Int32(n_tiles) if cutlass.const_expr(fuse_16) else Int32(n_tiles * self.splits)
            warps = n16_16 * (self.splits if fuse_16 else 1) * b_sub_16
            min_bmp = 2 if warps <= 4 else 1
            self.multiply_k6_opt_16(
                inputs, payload, scales, partial, output, rows, rotation_id,
                n16_16, fuse_16, b_sub_16, live_rows_ptr
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(32 * warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream)
            if cutlass.const_expr((not fuse_16) and self.splits > 1):
                r_blocks = Int32(self.n // 512) if cutlass.const_expr(self.n % 512 == 0) else Int32(self.n // 128)
                self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * r_blocks, cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)

    @cute.jit
    def _launch_k6_pair(self, inputs: cute.Tensor, payload: cute.Tensor,
                       scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                       rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        tiles = Int32(self.n // (32 * self.decode_cta_warps) * self.splits)
        self.multiply_k6_pair(inputs, payload, scales, partial, output, rows, rotation_id, live_rows_ptr).launch(
            grid=(min(tiles, cta_limit), 1, 1), block=(32 * self.decode_cta_warps, 1, 1),
            min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        if cutlass.const_expr(self.splits > 1):
            self.reduce(partial, output, rows, live_rows_ptr).launch(
                grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                block=(128, 1, 1), stream=stream)

    @cute.jit
    def _launch_k6_wide_one(self, inputs: cute.Tensor, payload: cute.Tensor,
                            scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                            rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        tiles = Int32(self.n // 128 * self.splits)
        self.multiply_k6_wide(inputs, payload, scales, partial, output, rows, rotation_id, 1, 8, live_rows_ptr).launch(
            grid=(min(tiles, cta_limit), 1, 1), block=(128, 1, 1),
            min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        self.reduce(partial, output, rows, live_rows_ptr).launch(
            grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
            block=(128, 1, 1), stream=stream)

    @cute.jit
    def _decode_k6(self, inputs: cute.Tensor, payload: cute.Tensor,
                scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(bool(self.k6_low_route) or self.k6_wide_verify):
            if rows <= Int32(_K6_NARROW_ROWS):
                if cutlass.const_expr(self.k6_low_route == "fused_narrow"):
                    self.multiply_k6_opt_narrow(
                        inputs, payload, scales, partial, output, rows, rotation_id, 1, True, 2, live_rows_ptr
                    ).launch(grid=(min(Int32(self.n // 16), cta_limit), 1, 1),
                             block=(64 * self.splits, 1, 1),
                             min_blocks_per_mp=1 if self.n <= 2560 else 2, stream=stream)
                elif cutlass.const_expr(self.k6_low_route == "folded_three"):
                    self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id,
                                        cta_limit, stream, 1, True, 2, 1, True, 2, live_rows_ptr=live_rows_ptr)
                elif cutlass.const_expr(self.k6_low_route == "wide_one"):
                    self._launch_k6_wide_one(inputs, payload, scales, partial, output, rows, rotation_id,
                                             cta_limit, stream, live_rows_ptr=live_rows_ptr)
                else:
                    self._decode_k6_astra(inputs, payload, scales, partial, output, rows, rotation_id,
                                          cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.k6_wide_verify):
                if rows <= Int32(16):
                    self._launch_k6_wide_one(inputs, payload, scales, partial, output, rows, rotation_id,
                                             cta_limit, stream, live_rows_ptr=live_rows_ptr)
                else:
                    self._decode_k6_astra(inputs, payload, scales, partial, output, rows, rotation_id,
                                          cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                self._decode_k6_astra(inputs, payload, scales, partial, output, rows, rotation_id,
                                      cta_limit, stream, live_rows_ptr=live_rows_ptr)
        else:
            self._decode_k6_astra(inputs, payload, scales, partial, output, rows, rotation_id,
                                  cta_limit, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def _decode_k6_astra(self, inputs: cute.Tensor, payload: cute.Tensor,
                         scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                         rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows <= Int32(self.decode_rows):
            if cutlass.const_expr(self.parallel_k128):
                self._launch_parallel_k128(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.verify_wide1):
                if rows > Int32(_K6_NARROW_ROWS):
                    # The 2-fragment kernel presumes at least 16 live rows.
                    # One fragment gives M9-16 the wide N tile with safe tails.
                    tiles = Int32(self.n // 128 * self.splits)
                    self.multiply_k6_wide(inputs, payload, scales, partial, output, rows, rotation_id, 1, 8, live_rows_ptr).launch(
                        grid=(min(tiles, cta_limit), 1, 1), block=(128, 1, 1),
                        min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
                    self.reduce(partial, output, rows, live_rows_ptr).launch(
                        grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                        block=(128, 1, 1), stream=stream)
                elif cutlass.const_expr(self.n == 1536):
                    self.multiply_k6_folded(inputs, payload, scales, partial, output, rows, rotation_id, live_rows_ptr).launch(
                        grid=(min(Int32(self.n // 16), cta_limit), 1, 1),
                        block=(32 * self.splits, 1, 1), min_blocks_per_mp=1, stream=stream)
                else:
                    self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 1, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr((self.k & (self.k - 1)) != 0 and
                                  ((2 < self.splits <= 6 and self.n <= 4096) or
                                   (2 < self.splits <= 8 and self.n <= 1536))):
                self.multiply_k6_folded(inputs, payload, scales, partial, output, rows, rotation_id, live_rows_ptr).launch(
                    grid=(min(Int32(self.n // 16), cta_limit), 1, 1),
                    block=(32 * self.splits, 1, 1), min_blocks_per_mp=1, stream=stream)
            elif cutlass.const_expr(self.splits == 1):
                self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 4, 1, True, 2, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.n <= 1536):
                self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 2, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.n > 65536):
                self._decode_existing(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            # Ragged K keeps the existing route outside measured winning classes.
            elif cutlass.const_expr((self.k & (self.k - 1)) != 0):
                if cutlass.const_expr(self.splits == 2 and self.n <= 9216):
                    if cutlass.const_expr(self.k == 1536 and self.n == 8192):
                        # The two-row MMA tile hoists side-scale loads before the barrier.
                        self.multiply_k6_opt_16(
                            inputs, payload, scales, partial, output, rows, rotation_id,
                            1, True, 2, live_rows_ptr
                        ).launch(
                            grid=(min(Int32(self.n // 16), cta_limit), 1, 1),
                            block=(128, 1, 1), min_blocks_per_mp=2, stream=stream)
                    else:
                        self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 2, live_rows_ptr=live_rows_ptr)
                elif cutlass.const_expr((self.splits == 4 and self.n <= 8192) or (8 < self.splits <= 12 and self.n <= 4096)):
                    if rows <= Int32(_K6_NARROW_ROWS):
                        self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2 if self.splits == 4 else 1, 1, True, 1, live_rows_ptr=live_rows_ptr)
                    else:
                        self._decode_existing(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                else:
                    self._decode_existing(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.splits == 2):
                if cutlass.const_expr(self.n > 8192):
                    if rows <= Int32(_K6_NARROW_ROWS):
                        self._launch_k6_pair(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                    else:
                        self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 2, live_rows_ptr=live_rows_ptr)
                else:
                    self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 2, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.splits == 4 and self.n > 1536):
                if rows <= Int32(_K6_NARROW_ROWS):
                    self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 1, live_rows_ptr=live_rows_ptr)
                else:
                    self._launch_k6_pair(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.splits == 4):
                self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 2, 1, True, 1, live_rows_ptr=live_rows_ptr)
            elif cutlass.const_expr(self.splits == 8):
                if rows <= Int32(_K6_NARROW_ROWS):
                    self._launch_k6_opt(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, 1, True, 1, 1, True, 1, live_rows_ptr=live_rows_ptr)
                else:
                    self._launch_k6_pair(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                self._launch_k6_pair(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        elif rows <= Int32(_K6_WIDE2_ROWS):
            if cutlass.const_expr(self.n > 65536 or self.splits == 1):
                self._decode_existing(inputs, payload, scales, partial, output,
                                      rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                tiles = Int32(self.n // 128 * self.splits)
                self.multiply_k6_wide(inputs, payload, scales, partial, output, rows, rotation_id, 2, 8, live_rows_ptr).launch(
                    grid=(min(tiles, cta_limit), 1, 1),
                    block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
                self.reduce(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)
        elif rows <= Int32(_K6_WIDE3_ROWS):
            tiles = Int32(self.n // 128 * self.splits)
            self.multiply_k6_wide(inputs, payload, scales, partial, output, rows, rotation_id, 3, 8, live_rows_ptr).launch(
                grid=(min(tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
            if cutlass.const_expr(self.splits > 1):
                self.reduce(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)
        else:
            tiles = Int32(self.n // 128 * self.splits)
            self.multiply_k6_wide(inputs, payload, scales, partial, output, rows, rotation_id, 4, 4, live_rows_ptr).launch(
                grid=(min(((rows + Int32(63)) // Int32(64)) * tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
            if cutlass.const_expr(self.splits > 1):
                self.reduce(partial, output, rows, live_rows_ptr).launch(
                    grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                    block=(128, 1, 1), stream=stream)


@cute.jit
def select4(index: Int32, v0: Int64, v1: Int64, v2: Int64, v3: Int64) -> Int64:
    out = v3
    if index == Int32(0):
        out = v0
    elif index == Int32(1):
        out = v1
    elif index == Int32(2):
        out = v2
    return out


@dsl_user_op
def _ld_l2_off_pure(base_ptr: Int64, offset: int, policy: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Int64(base_ptr).ir_value(loc=loc, ip=ip), Int64(policy).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.L2::cache_hint.u32 $0, [$1 + {int(offset)}], $2;",
        "=r,l,l", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _k6_align_shfl(w0: Uint32, w1: Uint32, prev_lane: Int32, shift: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(w0).ir_value(loc=loc, ip=ip), Uint32(w1).ir_value(loc=loc, ip=ip),
         Int32(prev_lane).ir_value(loc=loc, ip=ip), Int32(shift).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 wp; shfl.sync.idx.b32 wp, $3, $4, 0x1f, 0xffffffff; "
        "shf.r.wrap.b32 $0, $3, $2, $5; shf.r.wrap.b32 $1, $2, wp, $5; }",
        "=&r,=r,r,r,r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)), Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip))


@cute.jit
def _decode_k6_pair_shfl(
    w_kb: Int64, offset: int, prev_lane: Int32, shift: Int32,
    e4m3: cutlass.Constexpr, mul1: cutlass.Constexpr, input_bf16: cutlass.Constexpr,
    policy: Int64,
):
    if cutlass.const_expr(is_fitq(mul1)):
        # FITQ 2.0 fq6 (``mul1`` is the fitq id): ``w_kb`` is the lane's tile-row base WITHOUT a lane offset;
        # the lane reads its staged (c0, c1) and (f0, f1) pairs (``_fitq2``, option-C lanes).
        lane = (prev_lane + Int32(1)) & Int32(31)
        first, second = fitq2_lane_word_offsets(lane, mul1)
        c0, c1 = _ld_l2_v2_off_pf(w_kb + first.to(Int64), offset, policy)
        f0, f1 = _ld_l2_v2_off_pf(w_kb + second.to(Int64), offset, policy)
        return fitq2_split_decode(c0, c1, f0, f1, fitq2_lane_consts(lane, mul1), mul1,
                                  "bf16" if input_bf16 else "f16")
    w0 = _ld_l2_off_pure(w_kb, offset, policy)
    w1 = _ld_l2_off_pure(w_kb, offset + 4, policy)
    wa, wb = _k6_align_shfl(w0, w1, prev_lane, shift)
    if cutlass.const_expr(mul1):
        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, 6)
    else:
        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, 6)
    if cutlass.const_expr(e4m3):
        b0, b1 = _e4m3_round_half2(b0), _e4m3_round_half2(b1)
        b2, b3 = _e4m3_round_half2(b2), _e4m3_round_half2(b3)
    if cutlass.const_expr(input_bf16):
        b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
        b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
    return b0, b1, b2, b3


@cute.jit
def _decode_k6_pair_words(z0: Uint32, z1: Uint32, lane: Int32, shift: Int32,
                          delta: Int32, e4m3: cutlass.Constexpr,
                          mul1: cutlass.Constexpr):
    """``decode_k6_pair`` from the two ring words a caller already issued.

    ``z0``/``z1`` are the words a ``decode_k6_pair`` call would load for this
    lane; callers that prefetch a whole K128 block pass them from registers.
    """
    next_z0 = cute.arch.shuffle_sync(z0, lane ^ Int32(1))
    z2 = next_z0
    if (lane & Int32(1)) != Int32(0):
        z2 = z1
    wa, wb = trellis_align_stream_u32x2(z0, z1, z2, shift, delta)
    if cutlass.const_expr(mul1):
        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, 6)
    else:
        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, 6)
    if cutlass.const_expr(e4m3):
        b0, b1 = _e4m3_round_half2(b0), _e4m3_round_half2(b1)
        b2, b3 = _e4m3_round_half2(b2), _e4m3_round_half2(b3)
    return b0, b1, b2, b3


@cute.jit
def decode_k6_pair(address: Int64, tile: Int32, lane: Int32,
                   e4m3: cutlass.Constexpr, mul1: cutlass.Constexpr, policy):
    # Even lanes borrow the next lane first word; odd lanes reuse word two.
    # The last even lane is 30, so no active lane reads past the warp.
    base = address + tile.to(Int64) * Int64(192)
    i0, i2, shift, delta = trellis256_lane_geom_bits(lane, 0, 8, 6)
    i1 = i0 + Int32(1)
    i1 -= Int32(48) * (i1 >= Int32(48)).to(Int32)
    z0 = _load_word(base + i0.to(Int64) * Int64(4), policy)
    z1 = _load_word(base + i1.to(Int64) * Int64(4), policy)
    return _decode_k6_pair_words(z0, z1, lane, shift, delta, e4m3, mul1)


@dsl_user_op
def _ld_global_nc_u32_l2hint_offset(
    base_ptr: Int64, offset: int, policy: Int64, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip), Int64(policy).ir_value(loc=loc, ip=ip)],
            f"ld.global.nc.L2::cache_hint.u32 $0, [$1 + {int(offset)}], $2;",
            "=r,l,l",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def _k6_align_shfl_ordered(w0: Uint32, w1: Uint32, prev_lane: Int32, shift: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(w0).ir_value(loc=loc, ip=ip), Uint32(w1).ir_value(loc=loc, ip=ip),
         Int32(prev_lane).ir_value(loc=loc, ip=ip), Int32(shift).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 wp; shfl.sync.idx.b32 wp, $3, $4, 0x1f, 0xffffffff; "
        "shf.r.wrap.b32 $0, $3, $2, $5; shf.r.wrap.b32 $1, $2, wp, $5; }",
        "=&r,=r,r,r,r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)), Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip))


@cute.jit
def _decode_k6_words_shfl(
    w0: Uint32, w1: Uint32, prev_lane: Int32, shift: Int32,
    e4m3: cutlass.Constexpr, mul1: cutlass.Constexpr, input_bf16: cutlass.Constexpr,
):
    wa, wb = _k6_align_shfl_ordered(w0, w1, prev_lane, shift)
    if cutlass.const_expr(mul1):
        b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(wa, wb, 6)
    else:
        b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(wa, wb, 6)
    if cutlass.const_expr(e4m3):
        b0, b1 = _e4m3_round_half2(b0), _e4m3_round_half2(b1)
        b2, b3 = _e4m3_round_half2(b2), _e4m3_round_half2(b3)
    if cutlass.const_expr(input_bf16):
        b0, b1 = _f16x2_to_bf16x2(b0), _f16x2_to_bf16x2(b1)
        b2, b3 = _f16x2_to_bf16x2(b2), _f16x2_to_bf16x2(b3)
    return b0, b1, b2, b3
