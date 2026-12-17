"""Shared SM120 MUL1 (K3/K4/K5/K6) CuTe DSL decode, inverse-RoPE, and H128 primitives.

100% CuTe DSL / inline PTX (zero Triton compute kernels). Self-contained module
that leaves all existing frozen-base programs 100% byte-identical on SM120 & SM121.

Key primitives:
- Shuffle-free SMEM-direct MUL1 bit extraction for K=3, 4, 5, 6 (zero warp shuffles,
  zero branches, zero ``bfe``/``SGXT.U32``).
- Single-FFMA direct-to-BF16x2x4 MUL1 reconstruction (``0x4B000000`` + exact FMA
  ``0x3bddc000`` / ``0xc75dc374`` -> ``cvt.rn.bf16x2.f32``), eliminating 4x PRMT,
  4x HFMA2, and 8x CVT.F32.F16 per 8 weights.
- Bit-exact 2x HFMA2 MUL1 -> packed INT8x4x2 (``round(32*w)``) for ``m16n8k32`` IMMA.
- Global-memory coalesced K3/K4/K5 MUL1 decoders for C1 8-slice ``wo_a`` decode.
- Exact non-mutating inverse RoPE (negated sin on dims 448..511 of each 512-dim head)
  fused with ``suh`` multiply and normalized Sylvester H128.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    _f16x2_to_bf16x2,
    f16x2_to_f32x2,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_u32,
    packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4,
    packed_dequant_trellis_mul1_k5_v1_to_half2x4,
    packed_dequant_trellis_mul1_k5_v2_to_half2x4,
)
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.w4a16.ws_a8 import f16x2_pair_to_s8x4
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad


_TRELLIS_MUL1 = 0x83DCD12D
# Exact FP32 constants for direct-to-BF16 single-FFMA MUL1 reconstruction:
#   w_f32 = fma.rn.f32(float(0x4B000000 + byte_sum), 887/131072, -3633373/64)
# Both 887/131072 (0x3bddc000) and -3633373/64 (0xc75dc374) are 100% exact in FP32.
_MUL1_KINV_F32_HEX = "0f3bddc000"
_MUL1_KBIAS_ADJ_F32_HEX = "0fc75dc374"


# ---------------------------------------------------------------------------
# Basic PTX helpers
# ---------------------------------------------------------------------------

@dsl_user_op
def bf16x2_to_f32x2(u: Uint32, *, loc=None, ip=None):
    """Exact bit-shift unpack of packed bf16x2 ``u`` into ``(lo_f32, hi_f32)``."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(u).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 lo, hi; shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; mov.b32 $0, lo; mov.b32 $1, hi; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def f32x2_to_bf16x2_rn(x0: Float32, x1: Float32, *, loc=None, ip=None) -> Uint32:
    """Round two FP32 values to packed BF16x2 (RNE, matching scalar .to(BFloat16))."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x0).ir_value(loc=loc, ip=ip), Float32(x1).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    """Read-only 64-bit global load (for device pointer tables)."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    """128-bit L1-bypass coherent L2 load of 4 FP32 values (for split-K partial reduction)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def st_global_cg_v2_f32(addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None):
    """64-bit L1-bypass L2-cached global store of 2 FP32 values (for split-K partials)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(v0).ir_value(loc=loc, ip=ip), Float32(v1).ir_value(loc=loc, ip=ip)],
        "st.global.cg.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_v2_u32(addr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    """64-bit shared store of 2 u32 values (e.g. 4 BF16 values)."""
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(v0).ir_value(loc=loc, ip=ip), Uint32(v1).ir_value(loc=loc, ip=ip)],
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_v4_f32(addr: Int64, *, loc=None, ip=None):
    """128-bit coherent global load of 4 FP32 values (for split-K partial reduction)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def ld_global_nc_v4_f32(addr: Int64, *, loc=None, ip=None):
    """128-bit read-only global load of 4 FP32 values (e.g. RoPE frequencies)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def st_global_cs_v2_u32(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    """64-bit streaming global store (for BF16x4 final output writes)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v0).ir_value(loc=loc, ip=ip), Uint32(v1).ir_value(loc=loc, ip=ip)],
        "st.global.cs.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_wb_v2_u32(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    """64-bit L2 write-back global store (keeps rot/intermediate hot in L2 for GEMM!)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v0).ir_value(loc=loc, ip=ip), Uint32(v1).ir_value(loc=loc, ip=ip)],
        "st.global.wb.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_wb_u32(addr: Int64, val: Uint32, *, loc=None, ip=None):
    """32-bit L2 write-back global store (keeps INT8 aq hot in L2 for IMMA GEMM!)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.wb.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async4_b4_pred_nocommit(
    smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None
):
    """Predicated 4-byte cp.async (src_bytes=0 hardware-zero-fills OOB rows, immune to NaNs)."""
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
def st_global_cs_v4_f32(addr: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None):
    """128-bit streaming global store (for FP32 output writes)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_v4_f32(addr: Int32, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_v4_f32(addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def bar_sync_named(bar_id: cutlass.Constexpr, thread_count: cutlass.Constexpr, *, loc=None, ip=None):
    """Named CTA barrier (e.g. consumer-only sync across 256 or 128 threads)."""
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {int(bar_id)}, {int(thread_count)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None):
    """Device-scope acquire-release memory fence."""
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atom_global_acq_rel_add_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    """Device-scope atomic fetch-add with acquire-release semantics."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_global_release_u32(addr: Int64, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_u32_offset(addr: Int32, offset: cutlass.Constexpr, *, loc=None, ip=None) -> Uint32:
    off = int(offset)
    op = f"[$1 + {off}]" if off else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            f"ld.shared.u32 $0, {op};",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_u32(addr: Int32, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# 1. Shuffle-Free SMEM-Direct MUL1 Decode (K = 3, 4, 5, 6)
#    Outputs EITHER BF16x2x4 (direct 1x FFMA) OR INT8x4x2 (bit-exact 2x HFMA2)
# ---------------------------------------------------------------------------

@cute.jit
def mul1_smem_lane_geom(lane: Int32, bits: cutlass.Constexpr):
    """Hoisted SMEM byte offsets (i_lo_b, i_mid_b, i_hi_b) and funnel shift s2.

    Every lane reads its exact 2 (K=3, K=4) or 3 (K=5, K=6) ring words directly
    from a TMA-staged 16x16 tile in shared memory with ZERO warp shuffles and
    ZERO dynamic branches.
    """
    ring = 8 * int(bits)
    t_off = Int32(8) * lane
    b1 = (t_off + Int32(257)) * Int32(int(bits))
    b0 = b1 - Int32(16)
    b2 = b1 + Int32(7 * int(bits))
    i0 = b0 >> Int32(5)
    i2 = (b2 - Int32(1)) >> Int32(5)
    ia = i0 - Int32(ring) * (i0 >= Int32(ring)).to(Int32)
    ib = i2 - Int32(ring) * (i2 >= Int32(ring)).to(Int32)
    im = ib - Int32(1) + Int32(ring) * (ib == Int32(0)).to(Int32)
    s2 = (i2 + Int32(1)) * Int32(32) - b2
    return ib * Int32(4), im * Int32(4), ia * Int32(4), s2


@cute.jit
def mul1_smem_load_words(
    tile_smem: Int32, i_lo_b: Int32, i_mid_b: Int32, i_hi_b: Int32, bits: cutlass.Constexpr,
):
    """Load lane's 2 (K3/K4) or 3 (K5/K6/K8) compressed ring words from SMEM."""
    if cutlass.const_expr(bits == 8):
        # For K=8, i_lo_b == i_mid_b + 4 identically for all 32 lanes (saves 1 live base reg).
        base_mid = tile_smem + i_mid_b
        w_mid = ld_shared_u32(base_mid)
        w_lo = ld_shared_u32_offset(base_mid, 4)
        w_hi = ld_shared_u32(tile_smem + i_hi_b)
        return w_lo, w_mid, w_hi
    w_lo = ld_shared_u32(tile_smem + i_lo_b)
    w_mid = ld_shared_u32(tile_smem + i_mid_b)
    if cutlass.const_expr(bits in (5, 6)):
        w_hi = ld_shared_u32(tile_smem + i_hi_b)
    else:
        w_hi = Uint32(0)
    return w_lo, w_mid, w_hi


@dsl_user_op
def mul1_words_to_bf16x2x4(
    w_lo: Uint32, w_mid: Uint32, w_hi: Uint32, s2: Int32, bits: cutlass.Constexpr,
    *, loc=None, ip=None,
):
    """Decode 8 MUL1 weights from SMEM ring words directly to 4 packed BF16x2 regs.

    Uses the exact single-FFMA FP32 reconstruction (``0x4B000000 + byte_sum`` ->
    ``fma.rn.f32(..., 0f3bddc000, 0fc75dc374)`` -> ``cvt.rn.bf16x2.f32``),
    processing one pair at a time to minimize live register footprint.
    """
    b = int(bits)

    def _emit_pair(out_reg: str, expr_lo: str, expr_hi: str) -> list[str]:
        return [
            expr_lo,
            expr_hi,
            f"mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x};",
            f"mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x};",
            "dp4a.u32.u32 t0, t0, ones, fbase;",
            "dp4a.u32.u32 t1, t1, ones, fbase;",
            "mov.b32 f0, t0;",
            "mov.b32 f1, t1;",
            f"fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};",
            f"fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};",
            f"cvt.rn.bf16x2.f32 {out_reg}, f1, f0;",
        ]

    lines: list[str] = []
    if b == 4:
        lines.append("shr.u32 s4, $4, 4;")
        lines.append("shf.r.wrap.b32 lo, $4, $5, 20;")
        lines.append("shf.r.wrap.b32 wb, $4, $5, 24;")
        lines += _emit_pair("$3", "and.b32 t0, s4, 0xffff;", "and.b32 t1, $4, 0xffff;")
        lines += _emit_pair("$2", "prmt.b32 t0, s4, 0, 0x4421;", "prmt.b32 t1, $4, 0, 0x4421;")
        lines += _emit_pair("$1", "and.b32 t0, lo, 0xffff;", "prmt.b32 t1, $4, 0, 0x4432;")
        lines += _emit_pair("$0", "prmt.b32 t0, lo, 0, 0x4421;", "and.b32 t1, wb, 0xffff;")
    elif b == 3:
        lines += [
            "shf.r.wrap.b32 lo, $4, $5, $7;",
            "shr.u32 hi, $5, $7;",
            "shf.r.wrap.b32 wb, lo, hi, 12;",
        ]
        lines += _emit_pair("$3", "shr.u32 t0, lo, 3; and.b32 t0, t0, 0xffff;", "and.b32 t1, lo, 0xffff;")
        lines += _emit_pair("$2", "shr.u32 t0, lo, 9; and.b32 t0, t0, 0xffff;", "shr.u32 t1, lo, 6; and.b32 t1, t1, 0xffff;")
        lines += _emit_pair("$1", "shr.u32 t0, wb, 3; and.b32 t0, t0, 0xffff;", "and.b32 t1, wb, 0xffff;")
        lines += _emit_pair("$0", "shr.u32 t0, wb, 9; and.b32 t0, t0, 0xffff;", "shr.u32 t1, wb, 6; and.b32 t1, t1, 0xffff;")
    elif b == 5:
        lines += [
            "shf.r.wrap.b32 lo, $4, $5, $7;",
            "shf.r.wrap.b32 hi, $5, $6, $7;",
            "shf.r.wrap.b32 wb, lo, hi, 20;",
        ]
        lines += _emit_pair("$3", "shr.u32 t0, lo, 5; and.b32 t0, t0, 0xffff;", "and.b32 t1, lo, 0xffff;")
        lines += _emit_pair("$2", "shr.u32 t0, lo, 15; and.b32 t0, t0, 0xffff;", "shr.u32 t1, lo, 10; and.b32 t1, t1, 0xffff;")
        lines += _emit_pair("$1", "shr.u32 t0, wb, 5; and.b32 t0, t0, 0xffff;", "and.b32 t1, wb, 0xffff;")
        lines += _emit_pair("$0", "shr.u32 t0, wb, 15; and.b32 t0, t0, 0xffff;", "shr.u32 t1, wb, 10; and.b32 t1, t1, 0xffff;")
    elif b == 6:
        lines += [
            "shf.r.wrap.b32 lo, $4, $5, $7;",
            "shf.r.wrap.b32 hi, $5, $6, $7;",
        ]
        lines += _emit_pair("$3", "shr.u32 t0, lo, 6; and.b32 t0, t0, 0xffff;", "and.b32 t1, lo, 0xffff;")
        lines += _emit_pair("$2", "shf.r.wrap.b32 t0, lo, hi, 18; and.b32 t0, t0, 0xffff;", "shr.u32 t1, lo, 12; and.b32 t1, t1, 0xffff;")
        lines += _emit_pair("$1", "shf.r.wrap.b32 t0, lo, hi, 30; and.b32 t0, t0, 0xffff;", "shf.r.wrap.b32 t1, lo, hi, 24; and.b32 t1, t1, 0xffff;")
        lines += _emit_pair("$0", "shr.u32 t0, hi, 10; and.b32 t0, t0, 0xffff;", "shr.u32 t1, hi, 4; and.b32 t1, t1, 0xffff;")
    elif b == 8:
        # $4=w_lo=u1, $5=w_mid=u0, $6=w_hi=z0 (s2 == 0 identically for K=8)
        lines += _emit_pair("$3", "prmt.b32 t0, $4, 0, 0x4421;", "and.b32 t1, $4, 0xffff;")
        lines += _emit_pair("$2", "shf.r.wrap.b32 t0, $4, $5, 24; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $4, 16;")
        lines += _emit_pair("$1", "prmt.b32 t0, $5, 0, 0x4421;", "and.b32 t1, $5, 0xffff;")
        lines += _emit_pair("$0", "shf.r.wrap.b32 t0, $5, $6, 24; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $5, 16;")
    else:
        raise ValueError(f"Unsupported MUL1 bits={b}")

    asm = (
        "{\n"
        "  .reg .b32 t0,t1,s4,lo,hi,wb,ones,fbase;\n"
        "  .reg .f32 f0,f1;\n"
        "  mov.b32 ones, 0x01010101;\n"
        "  mov.b32 fbase, 0x4b000000;\n"
        + "\n".join(lines)
        + "\n}"
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(w_lo).ir_value(loc=loc, ip=ip),
            Uint32(w_mid).ir_value(loc=loc, ip=ip),
            Uint32(w_hi).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=&r,=&r,=&r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def mul1_bf16_unpack(
    w_lo: Uint32, w_mid: Uint32, w_hi: Uint32, s2: Int32, bits: cutlass.Constexpr,
    *, loc=None, ip=None,
):
    """Unpack SMEM ring words into 2 (K3/K5/K6), 3 (K8), or 4 (K4) aligned bitstreams for interleaved decode."""
    b = int(bits)
    if b == 8:
        return (w_lo, w_mid, w_hi, Uint32(0))
    if b == 4:
        asm = (
            "{\n"
            "  mov.b32 $0, $4;\n"
            "  shr.u32 $1, $4, 4;\n"
            "  shf.r.wrap.b32 $2, $4, $5, 20;\n"
            "  shf.r.wrap.b32 $3, $4, $5, 24;\n"
            "}"
        )
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
            [
                Uint32(w_lo).ir_value(loc=loc, ip=ip),
                Uint32(w_mid).ir_value(loc=loc, ip=ip),
                Uint32(w_hi).ir_value(loc=loc, ip=ip),
                Int32(s2).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,=r,=r,=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))
    if b == 3:
        asm = (
            "{\n"
            "  .reg .b32 hi;\n"
            "  shf.r.wrap.b32 $0, $2, $3, $5;\n"
            "  shr.u32 hi, $3, $5;\n"
            "  shf.r.wrap.b32 $1, $0, hi, 12;\n"
            "}"
        )
    elif b == 5:
        asm = (
            "{\n"
            "  .reg .b32 hi;\n"
            "  shf.r.wrap.b32 $0, $2, $3, $5;\n"
            "  shf.r.wrap.b32 hi, $3, $4, $5;\n"
            "  shf.r.wrap.b32 $1, $0, hi, 20;\n"
            "}"
        )
    elif b == 6:
        asm = (
            "{\n"
            "  shf.r.wrap.b32 $0, $2, $3, $5;\n"
            "  shf.r.wrap.b32 $1, $3, $4, $5;\n"
            "}"
        )
    else:
        raise ValueError(f"Unsupported MUL1 bits={b}")
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(w_lo).ir_value(loc=loc, ip=ip),
            Uint32(w_mid).ir_value(loc=loc, ip=ip),
            Uint32(w_hi).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=&r,=&r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(0),
        Uint32(0),
    )


@dsl_user_op
def mul1_bf16_pair(
    u0: Uint32, u1: Uint32, u2: Uint32, u3: Uint32,
    pair_idx: cutlass.Constexpr, bits: cutlass.Constexpr,
    *, loc=None, ip=None,
) -> Uint32:
    """Decode 1 packed BF16x2 register (pair_idx in 0..3 -> b0..b3) for smooth HMMA interleaving."""
    b = int(bits)
    p = int(pair_idx)
    if b == 4:
        # u0=w_lo, u1=s4, u2=lo, u3=wb
        table = {
            3: ("and.b32 t0, $2, 0xffff;", "and.b32 t1, $1, 0xffff;"),
            2: ("prmt.b32 t0, $2, 0, 0x4421;", "prmt.b32 t1, $1, 0, 0x4421;"),
            1: ("and.b32 t0, $3, 0xffff;", "prmt.b32 t1, $1, 0, 0x4432;"),
            0: ("prmt.b32 t0, $3, 0, 0x4421;", "and.b32 t1, $4, 0xffff;"),
        }
        e_lo, e_hi = table[p]
    elif b == 3:
        # u0=lo, u1=wb
        table = {
            3: ("shr.u32 t0, $1, 3; and.b32 t0, t0, 0xffff;", "and.b32 t1, $1, 0xffff;"),
            2: ("shr.u32 t0, $1, 9; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $1, 6; and.b32 t1, t1, 0xffff;"),
            1: ("shr.u32 t0, $2, 3; and.b32 t0, t0, 0xffff;", "and.b32 t1, $2, 0xffff;"),
            0: ("shr.u32 t0, $2, 9; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $2, 6; and.b32 t1, t1, 0xffff;"),
        }
        e_lo, e_hi = table[p]
    elif b == 5:
        # u0=lo, u1=wb
        table = {
            3: ("shr.u32 t0, $1, 5; and.b32 t0, t0, 0xffff;", "and.b32 t1, $1, 0xffff;"),
            2: ("shr.u32 t0, $1, 15; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $1, 10; and.b32 t1, t1, 0xffff;"),
            1: ("shr.u32 t0, $2, 5; and.b32 t0, t0, 0xffff;", "and.b32 t1, $2, 0xffff;"),
            0: ("shr.u32 t0, $2, 15; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $2, 10; and.b32 t1, t1, 0xffff;"),
        }
        e_lo, e_hi = table[p]
    elif b == 6:
        # u0=lo, u1=hi
        table = {
            3: ("shr.u32 t0, $1, 6; and.b32 t0, t0, 0xffff;", "and.b32 t1, $1, 0xffff;"),
            2: ("shf.r.wrap.b32 t0, $1, $2, 18; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $1, 12; and.b32 t1, t1, 0xffff;"),
            1: ("shf.r.wrap.b32 t0, $1, $2, 30; and.b32 t0, t0, 0xffff;", "shf.r.wrap.b32 t1, $1, $2, 24; and.b32 t1, t1, 0xffff;"),
            0: ("shr.u32 t0, $2, 10; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $2, 4; and.b32 t1, t1, 0xffff;"),
        }
        e_lo, e_hi = table[p]
    elif b == 8:
        # u0=w_lo=u1 ($1), u1=w_mid=u0 ($2), u2=w_hi=z0 ($3)
        table = {
            3: ("prmt.b32 t0, $1, 0, 0x4421;", "and.b32 t1, $1, 0xffff;"),
            2: ("shf.r.wrap.b32 t0, $1, $2, 24; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $1, 16;"),
            1: ("prmt.b32 t0, $2, 0, 0x4421;", "and.b32 t1, $2, 0xffff;"),
            0: ("shf.r.wrap.b32 t0, $2, $3, 24; and.b32 t0, t0, 0xffff;", "shr.u32 t1, $2, 16;"),
        }
        e_lo, e_hi = table[p]
    else:
        raise ValueError(f"Unsupported MUL1 bits={b}")

    asm = (
        "{\n"
        "  .reg .b32 t0, t1, ones, fbase;\n"
        "  .reg .f32 f0, f1;\n"
        "  mov.b32 ones, 0x01010101;\n"
        "  mov.b32 fbase, 0x4b000000;\n"
        f"  {e_lo}\n"
        f"  {e_hi}\n"
        f"  mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x};\n"
        f"  mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x};\n"
        "  dp4a.u32.u32 t0, t0, ones, fbase;\n"
        "  dp4a.u32.u32 t1, t1, ones, fbase;\n"
        "  mov.b32 f0, t0;\n"
        "  mov.b32 f1, t1;\n"
        f"  fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};\n"
        f"  fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};\n"
        "  cvt.rn.bf16x2.f32 $0, f1, f0;\n"
        "}"
    )
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(u0).ir_value(loc=loc, ip=ip),
                Uint32(u1).ir_value(loc=loc, ip=ip),
                Uint32(u2).ir_value(loc=loc, ip=ip),
                Uint32(u3).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mul1_words_to_s8x4x2(
    w_lo: Uint32, w_mid: Uint32, w_hi: Uint32, s2: Int32, bits: cutlass.Constexpr,
    *, loc=None, ip=None,
):
    """Decode 8 MUL1 weights from SMEM ring words directly to 2 packed INT8x4 regs.

    Bit-exact 1021/1021 match to ``round(32 * lut_f16)`` via 2x HFMA2 + PRMT 0x6420:
    returns ``(b0_s8x4, b1_s8x4)`` for the two N8 halves of an N16 tile in native
    ``m16n8k32`` IMMA K-order ``(2t, 2t+1, 2t+8, 2t+9)``.
    """
    b = int(bits)
    if b == 8:
        # Pair-at-a-time K=8 decode ($2=w_lo=u1, $3=w_mid=u0, $4=w_hi=z0; s2==0 identically).
        # Minimizes peak live registers (5 vs 15) so 192x128_sk fits in 232 consumer regs with 0 spills.
        asm = (
            "{\n"
            "  .reg .b32 t0,t1,h0,h1,ones,acc,k32,b32;\n"
            "  mov.b32 ones, 0x01010101;\n"
            "  mov.b32 acc, 0x00006400;\n"
            "  mov.b32 k32, 0x32ed32ed;\n"
            "  mov.b32 b32, 0x63686368;\n"
            "  shf.r.wrap.b32 t0, $3, $4, 24; and.b32 t0, t0, 0xffff;\n"
            "  shr.u32 t1, $3, 16;\n"
            f"  mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x};\n"
            f"  mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x};\n"
            "  dp4a.u32.u32 t0, t0, ones, acc;\n"
            "  dp4a.u32.u32 t1, t1, ones, acc;\n"
            "  prmt.b32 h0, t0, t1, 0x5410;\n"
            "  fma.rn.f16x2 h0, h0, k32, b32;\n"
            "  prmt.b32 t0, $3, 0, 0x4421;\n"
            "  and.b32 t1, $3, 0xffff;\n"
            f"  mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x};\n"
            f"  mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x};\n"
            "  dp4a.u32.u32 t0, t0, ones, acc;\n"
            "  dp4a.u32.u32 t1, t1, ones, acc;\n"
            "  prmt.b32 h1, t0, t1, 0x5410;\n"
            "  fma.rn.f16x2 h1, h1, k32, b32;\n"
            "  prmt.b32 $0, h0, h1, 0x6420;\n"
            "  shf.r.wrap.b32 t0, $2, $3, 24; and.b32 t0, t0, 0xffff;\n"
            "  shr.u32 t1, $2, 16;\n"
            f"  mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x};\n"
            f"  mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x};\n"
            "  dp4a.u32.u32 t0, t0, ones, acc;\n"
            "  dp4a.u32.u32 t1, t1, ones, acc;\n"
            "  prmt.b32 h0, t0, t1, 0x5410;\n"
            "  fma.rn.f16x2 h0, h0, k32, b32;\n"
            "  prmt.b32 t0, $2, 0, 0x4421;\n"
            "  and.b32 t1, $2, 0xffff;\n"
            f"  mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x};\n"
            f"  mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x};\n"
            "  dp4a.u32.u32 t0, t0, ones, acc;\n"
            "  dp4a.u32.u32 t1, t1, ones, acc;\n"
            "  prmt.b32 h1, t0, t1, 0x5410;\n"
            "  fma.rn.f16x2 h1, h1, k32, b32;\n"
            "  prmt.b32 $1, h0, h1, 0x6420;\n"
            "}"
        )
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32(), T.i32()]),
            [
                Uint32(w_lo).ir_value(loc=loc, ip=ip),
                Uint32(w_mid).ir_value(loc=loc, ip=ip),
                Uint32(w_hi).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=&r,=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        )
    lines = []
    if b == 4:
        lines += [
            "shr.u32 s4, $2, 4;",
            "and.b32 w7, $2, 0xffff;",
            "and.b32 w6, s4, 0xffff;",
            "prmt.b32 w5, $2, 0, 0x4421;",
            "prmt.b32 w4, s4, 0, 0x4421;",
            "prmt.b32 w3, $2, 0, 0x4432;",
            "shf.r.wrap.b32 t4, $2, $3, 20;",
            "shf.r.wrap.b32 t8, $2, $3, 24;",
            "and.b32 w2, t4, 0xffff;",
            "and.b32 w1, t8, 0xffff;",
            "prmt.b32 w0, t4, 0, 0x4421;",
        ]
    elif b == 3:
        lines += [
            "shf.r.wrap.b32 lo, $2, $3, $5;",
            "shr.u32 hi, $3, $5;",
            "shf.r.wrap.b32 wb, lo, hi, 12;",
            "and.b32 w7, lo, 0xffff;",
            "shr.u32 w6, lo, 3;  and.b32 w6, w6, 0xffff;",
            "shr.u32 w5, lo, 6;  and.b32 w5, w5, 0xffff;",
            "shr.u32 w4, lo, 9;  and.b32 w4, w4, 0xffff;",
            "and.b32 w3, wb, 0xffff;",
            "shr.u32 w2, wb, 3;  and.b32 w2, w2, 0xffff;",
            "shr.u32 w1, wb, 6;  and.b32 w1, w1, 0xffff;",
            "shr.u32 w0, wb, 9;  and.b32 w0, w0, 0xffff;",
        ]
    elif b == 5:
        lines += [
            "shf.r.wrap.b32 lo, $2, $3, $5;",
            "shf.r.wrap.b32 hi, $3, $4, $5;",
            "shf.r.wrap.b32 wb, lo, hi, 20;",
            "and.b32 w7, lo, 0xffff;",
            "shr.u32 w6, lo, 5;  and.b32 w6, w6, 0xffff;",
            "shr.u32 w5, lo, 10; and.b32 w5, w5, 0xffff;",
            "shr.u32 w4, lo, 15; and.b32 w4, w4, 0xffff;",
            "and.b32 w3, wb, 0xffff;",
            "shr.u32 w2, wb, 5;  and.b32 w2, w2, 0xffff;",
            "shr.u32 w1, wb, 10; and.b32 w1, w1, 0xffff;",
            "shr.u32 w0, wb, 15; and.b32 w0, w0, 0xffff;",
        ]
    elif b == 6:
        lines += [
            "shf.r.wrap.b32 lo, $2, $3, $5;",
            "shf.r.wrap.b32 hi, $3, $4, $5;",
            "and.b32 w7, lo, 0xffff;",
            "shr.u32 w6, lo, 6;  and.b32 w6, w6, 0xffff;",
            "shr.u32 w5, lo, 12; and.b32 w5, w5, 0xffff;",
            "shf.r.wrap.b32 w4, lo, hi, 18; and.b32 w4, w4, 0xffff;",
            "shf.r.wrap.b32 w3, lo, hi, 24; and.b32 w3, w3, 0xffff;",
            "shf.r.wrap.b32 w2, lo, hi, 30; and.b32 w2, w2, 0xffff;",
            "shr.u32 w1, hi, 4;  and.b32 w1, w1, 0xffff;",
            "shr.u32 w0, hi, 10; and.b32 w0, w0, 0xffff;",
        ]
    else:
        raise ValueError(f"Unsupported MUL1 bits={b}")

    for idx in range(8):
        lines.append(f"mul.lo.u32 w{idx}, w{idx}, {_TRELLIS_MUL1:#x};")
        lines.append(f"dp4a.u32.u32 w{idx}, w{idx}, ones, acc;")
    # Single-HFMA2 fused MUL1 -> signed INT8 (q = round(32*w) + 1280 in [1152..1407],
    # exact two's-complement int8 in low byte; lower RMSE vs true MUL1 than 2-HFMA2!).
    for pair in range(4):
        lines.append(f"prmt.b32 h{pair}, w{2 * pair}, w{2 * pair + 1}, 0x5410;")
        lines.append(f"fma.rn.f16x2 h{pair}, h{pair}, k32, b32;")
    lines.append("prmt.b32 $0, h0, h1, 0x6420;")
    lines.append("prmt.b32 $1, h2, h3, 0x6420;")

    asm = (
        "{\n"
        "  .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7,s4,t4,t8,lo,hi,wb;\n"
        "  .reg .b32 h0,h1,h2,h3,ones,acc,k32,b32;\n"
        "  mov.b32 ones, 0x01010101;\n"
        "  mov.b32 acc, 0x00006400;\n"
        "  mov.b32 k32, 0x32ed32ed;\n"
        "  mov.b32 b32, 0x63686368;\n"
        + "\n".join(lines)
        + "\n}"
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(w_lo).ir_value(loc=loc, ip=ip),
            Uint32(w_mid).ir_value(loc=loc, ip=ip),
            Uint32(w_hi).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


# ---------------------------------------------------------------------------
# 2. Global-Memory MUL1 K3/K4/K5 Decode for C1 8-Slice wo_a Decode (0 Spills!)
# ---------------------------------------------------------------------------

@dsl_user_op
def ld_l1_u32_pf(addr: Int64, offset: cutlass.Constexpr, policy: Uint64, *, loc=None, ip=None) -> Uint32:
    off = int(offset)
    op = f"[$1 + {off}]" if off else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(policy).ir_value(loc=loc, ip=ip)],
            f"ld.global.nc.L2::cache_hint.L2::256B.u32 $0, {op}, $2;",
            "=r,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_l2_u32_pf(addr: Int64, offset: cutlass.Constexpr, policy: Uint64, *, loc=None, ip=None) -> Uint32:
    off = int(offset)
    op = f"[$1 + {off}]" if off else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(policy).ir_value(loc=loc, ip=ip)],
            f"ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 $0, {op}, $2;",
            "=r,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_u32(val: Uint32, src_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip), Int32(src_lane).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_l2_u32_pf_pred(
    addr: Int64, offset: cutlass.Constexpr, policy: Uint64, pred: Int32, *, loc=None, ip=None
) -> Uint32:
    off = int(offset)
    op = f"[$1 + {off}]" if off else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint64(policy).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; mov.u32 $0, 0; setp.ne.s32 p, $3, 0; "
            f"@p ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 $0, {op}, $2; }}",
            "=&r,l,l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mul1_k5_v1_to_bf16x2x4(
    u0: Uint32, u1: Uint32, prev_lane: Int32, shift: Int32, is_r0: Int32, *, loc=None, ip=None
):
    """K5 MUL1 global-ring decode directly to BF16x2x4 (1 SHFL + single-FFMA, tight regs)."""
    asm = f"""{{
        .reg .pred p_r0;
        .reg .b32 src, wp, lo, hi, wb, t0, t1, ones, fbase;
        .reg .f32 f0, f1;
        setp.ne.u32 p_r0, $8, 0;
        selp.b32 src, $4, $5, p_r0;
        shfl.sync.idx.b32 wp, src, $6, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, $5, $4, $7;
        shf.r.wrap.b32 hi, $4, wp, $7;
        shf.r.wrap.b32 wb, lo, hi, 20;
        mov.b32 ones, 0x01010101;
        mov.b32 fbase, 0x4b000000;
        shr.u32 t0, lo, 5;  and.b32 t0, t0, 0xffff;
        and.b32 t1, lo, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $3, f1, f0;
        shr.u32 t0, lo, 15; and.b32 t0, t0, 0xffff;
        shr.u32 t1, lo, 10; and.b32 t1, t1, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $2, f1, f0;
        shr.u32 t0, wb, 5;  and.b32 t0, t0, 0xffff;
        and.b32 t1, wb, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $1, f1, f0;
        shr.u32 t0, wb, 15; and.b32 t0, t0, 0xffff;
        shr.u32 t1, wb, 10; and.b32 t1, t1, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $0, f1, f0;
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
            Int32(shift).ir_value(loc=loc, ip=ip),
            Int32(is_r0).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=&r,=&r,=&r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_l2_v2_pf_pred(
    addr: Int64, offset: cutlass.Constexpr, policy: Uint64, pred: Int32, *, loc=None, ip=None
):
    """Predicated 64-bit L1-bypass global load with L2 256B prefetch (0 when pred == 0)."""
    off = int(offset)
    op = f"[$2 + {off}]" if off else "[$2]"
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; mov.u32 $0, 0; mov.u32 $1, 0; setp.ne.s32 p, $4, 0; "
        f"@p ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {{$0, $1}}, {op}, $3; }}",
        "=&r,=&r,l,l,r",
        has_side_effects=False,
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
def st_global_cs_u32(addr: Int64, val: Uint32, *, loc=None, ip=None):
    """32-bit streaming global store (bypasses L2 write-allocate RFO for INT8 A_q)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.cs.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mul1_k5_v2_to_bf16x2x4(
    u0: Uint32, u1: Uint32, idx_a: Int32, idx_b: Int32, prev_lane: Int32,
    shift: Int32, flags: Int32, *, loc=None, ip=None,
):
    """K5 MUL1 20-lane LDG.E.64 coalesced decode directly to BF16x2x4 (tight regs)."""
    asm = f"""{{
        .reg .pred p_sel, p_q;
        .reg .b32 ev, od, w0, w1, src, wp, lo, hi, wb, t0, t1, ones, fbase;
        .reg .f32 f0, f1;
        shfl.sync.idx.b32 ev, $4, $6, 0x1f, 0xffffffff;
        shfl.sync.idx.b32 od, $5, $7, 0x1f, 0xffffffff;
        and.b32 t0, $10, 1;
        setp.ne.u32 p_sel, t0, 0;
        setp.gt.u32 p_q, $10, 1;
        selp.b32 w0, od, ev, p_sel;
        selp.b32 w1, ev, od, p_sel;
        selp.b32 src, od, ev, p_q;
        shfl.sync.idx.b32 wp, src, $8, 0x1f, 0xffffffff;
        shf.r.wrap.b32 lo, w1, w0, $9;
        shf.r.wrap.b32 hi, w0, wp, $9;
        shf.r.wrap.b32 wb, lo, hi, 20;
        mov.b32 ones, 0x01010101;
        mov.b32 fbase, 0x4b000000;
        shr.u32 t0, lo, 5;  and.b32 t0, t0, 0xffff;
        and.b32 t1, lo, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $3, f1, f0;
        shr.u32 t0, lo, 15; and.b32 t0, t0, 0xffff;
        shr.u32 t1, lo, 10; and.b32 t1, t1, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $2, f1, f0;
        shr.u32 t0, wb, 5;  and.b32 t0, t0, 0xffff;
        and.b32 t1, wb, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $1, f1, f0;
        shr.u32 t0, wb, 15; and.b32 t0, t0, 0xffff;
        shr.u32 t1, wb, 10; and.b32 t1, t1, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $0, f1, f0;
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(idx_a).ir_value(loc=loc, ip=ip),
            Int32(idx_b).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
            Int32(shift).ir_value(loc=loc, ip=ip),
            Int32(flags).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=&r,=&r,=&r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def mul1_k3_v2_to_bf16x2x4(
    u0: Uint32, u1: Uint32, idx_ev: Int32, idx_od: Int32,
    shift: Int32, ib_odd: Int32, *, loc=None, ip=None,
):
    """K3 MUL1 12-lane LDG.E.64 coalesced decode directly to BF16x2x4 (2 SHFLs, tight regs)."""
    asm = f"""{{
        .reg .pred p_odd;
        .reg .b32 ev, od, w_lo, w_mid, lo, hi, wb, t0, t1, ones, fbase;
        .reg .f32 f0, f1;
        shfl.sync.idx.b32 ev, $4, $6, 0x1f, 0xffffffff;
        shfl.sync.idx.b32 od, $5, $7, 0x1f, 0xffffffff;
        setp.ne.u32 p_odd, $9, 0;
        selp.b32 w_lo, od, ev, p_odd;
        selp.b32 w_mid, ev, od, p_odd;
        shf.r.wrap.b32 lo, w_lo, w_mid, $8;
        shr.u32 hi, w_mid, $8;
        shf.r.wrap.b32 wb, lo, hi, 12;
        mov.b32 ones, 0x01010101;
        mov.b32 fbase, 0x4b000000;
        shr.u32 t0, lo, 3;  and.b32 t0, t0, 0xffff;
        and.b32 t1, lo, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $3, f1, f0;
        shr.u32 t0, lo, 9;  and.b32 t0, t0, 0xffff;
        shr.u32 t1, lo, 6;  and.b32 t1, t1, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $2, f1, f0;
        shr.u32 t0, wb, 3;  and.b32 t0, t0, 0xffff;
        and.b32 t1, wb, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $1, f1, f0;
        shr.u32 t0, wb, 9;  and.b32 t0, t0, 0xffff;
        shr.u32 t1, wb, 6;  and.b32 t1, t1, 0xffff;
        mul.lo.u32 t0, t0, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t0, t0, ones, fbase;
        mul.lo.u32 t1, t1, {_TRELLIS_MUL1:#x}; dp4a.u32.u32 t1, t1, ones, fbase;
        mov.b32 f0, t0; fma.rn.f32 f0, f0, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        mov.b32 f1, t1; fma.rn.f32 f1, f1, {_MUL1_KINV_F32_HEX}, {_MUL1_KBIAS_ADJ_F32_HEX};
        cvt.rn.bf16x2.f32 $0, f1, f0;
    }}"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(idx_ev).ir_value(loc=loc, ip=ip),
            Int32(idx_od).ir_value(loc=loc, ip=ip),
            Int32(shift).ir_value(loc=loc, ip=ip),
            Int32(ib_odd).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=&r,=&r,=&r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def mul1_gmem_lane_params(lane: Int32, bits: cutlass.Constexpr):
    """Per-lane global load offsets and coalesced shuffle params for K3, K4, K5 decode."""
    prev_lane = (lane + Int32(31)) & Int32(31)
    if cutlass.const_expr(bits == 3):
        # 12-lane coalesced 64-bit loads (12 * 8B = 96B tile) + 2 SHFLs!
        t_off = Int32(8) * lane
        b1 = (t_off + Int32(257)) * Int32(3)
        b0 = b1 - Int32(16)
        b2 = b1 + Int32(21)
        i0 = b0 >> Int32(5)
        i2 = (b2 - Int32(1)) >> Int32(5)
        ia = i0 - Int32(24) * (i0 >= Int32(24)).to(Int32)
        ib = i2 - Int32(24) * (i2 >= Int32(24)).to(Int32)
        s2 = (i2 + Int32(1)) * Int32(32) - b2
        ib_odd = ib & Int32(1)
        idx_ev = ib >> Int32(1)
        idx_od = cutlass.select_(ib_odd != Int32(0), ib >> Int32(1), ia >> Int32(1))
        return lane * Int32(8), (lane < Int32(12)).to(Int32), idx_ev, idx_od, prev_lane, s2, ib_odd
    if cutlass.const_expr(bits == 4):
        return lane * Int32(4), Int32(1), prev_lane, Int32(0), prev_lane, Int32(0), Int32(0)
    # bits == 5: v1 (32-lane LDG.E.32 + 1-SHFL decode; faster than 3-SHFL v2 on SM120 decode!)
    q = lane >> Int32(2)
    lane_r = lane & Int32(3)
    w_idx = q * Int32(5) + lane_r
    shift = (Int32(3) - lane_r) << Int32(3)
    is_r0 = (lane_r == Int32(0)).to(Int32)
    return w_idx * Int32(4), Int32(1), Int32(0), Int32(0), prev_lane, shift, is_r0


@cute.jit
def mul1_gmem_load_tile(
    w_kb: Int64, byte_off: cutlass.Constexpr, policy: Uint64,
    pred: Int32, bits: cutlass.Constexpr,
):
    if cutlass.const_expr(bits == 4):
        return ld_l2_u32_pf(w_kb, byte_off, policy), Uint32(0)
    if cutlass.const_expr(bits == 3):
        return _ld_l2_v2_pf_pred(w_kb, byte_off, policy, pred)
    # bits == 5 v1: u0 = tile[w_idx], u1 = tile[w_idx + 1] (L1 cached for shared word overlap)
    return ld_l1_u32_pf(w_kb, byte_off, policy), ld_l1_u32_pf(w_kb, byte_off + 4, policy)


@cute.jit
def mul1_gmem_decode_bf16(
    u0: Uint32, u1: Uint32, p0: Int32, p1: Int32, prev_lane: Int32,
    shift: Int32, flags: Int32, bits: cutlass.Constexpr,
):
    if cutlass.const_expr(bits == 3):
        return mul1_k3_v2_to_bf16x2x4(u0, u1, p0, p1, shift, flags)
    if cutlass.const_expr(bits == 4):
        aw = _shfl_idx_u32(u0, p0)
        return mul1_words_to_bf16x2x4(u0, aw, Uint32(0), Int32(0), 4)
    return mul1_k5_v1_to_bf16x2x4(u0, u1, prev_lane, shift, flags)


# ---------------------------------------------------------------------------
# 3. Exact Non-Mutating Inverse RoPE + suh + Normalized H128 Quad
# ---------------------------------------------------------------------------

@cute.jit
def inv_rope_suh_h128_quad_bf16(
    x_row_ptr: Int64,
    freq_row_ptr: Int64,
    suh_slice_ptr: Int64,
    slice_g: Int32,
    kb: Int32,
    lane: Int32,
):
    """Compute 4 BF16 rotated elements for (row, slice_g, kb, lane) WITHOUT mutating x.

    Matches `oracle_inv_rope_bf16` + `oracle_had128_f64(x_rot * suh)` bit-for-bit:
    - Each slice `g in 0..7` owns 8 heads of 512 dims (columns `4096*g .. 4096*g+4095`).
    - Inside each head (4 K128 blocks), ONLY `(kb & 3) == 3` and `lane >= 16`
      (dims `448..511`) receive inverse RoPE (`s = -freq[f+1]`), rounded to BF16
      before `suh` multiply + normalized H128.
    Returns `(bf01: Uint32, bf23: Uint32)`.
    """
    col_in_slice = kb * Int32(128) + lane * Int32(4)
    col_in_x = slice_g * Int32(4096) + col_in_slice
    x01, x23 = ld_global_nc_v2_u32(x_row_ptr + col_in_x.to(Int64) * Int64(2))
    s01, s23 = ld_global_nc_v2_u32(suh_slice_ptr + col_in_slice.to(Int64) * Int64(2))
    f0, f1 = bf16x2_to_f32x2(x01)
    f2, f3 = bf16x2_to_f32x2(x23)

    if (kb & Int32(3)) == Int32(3):
        if lane >= Int32(16):
            # 2 complex pairs: freq index = (lane - 16) * 4 .. +3
            f_off = ((lane - Int32(16)) * Int32(4)).to(Int64) * Int64(4)
            c0, s0_pos, c1, s1_pos = ld_global_nc_v4_f32(freq_row_ptr + f_off)
            s0_inv = -s0_pos
            s1_inv = -s1_pos
            rx0 = f0 * c0 - f1 * s0_inv
            ry0 = f1 * c0 + f0 * s0_inv
            rx1 = f2 * c1 - f3 * s1_inv
            ry1 = f3 * c1 + f2 * s1_inv
            # Exact BF16 rounding boundary matching v41_attention_ops.cu::rope_kernel
            r01 = f32x2_to_bf16x2_rn(rx0, ry0)
            r23 = f32x2_to_bf16x2_rn(rx1, ry1)
            f0, f1 = bf16x2_to_f32x2(r01)
            f2, f3 = bf16x2_to_f32x2(r23)

    sh0, sh1 = f16x2_to_f32x2(s01)
    sh2, sh3 = f16x2_to_f32x2(s23)
    h0, h1, h2, h3 = _w4a8_had128_quad(
        _mul(f0, sh0), _mul(f1, sh1), _mul(f2, sh2), _mul(f3, sh3), lane
    )
    return f32x2_to_bf16x2_rn(h0, h1), f32x2_to_bf16x2_rn(h2, h3)


@cute.jit
def inv_rope_suh_h128_quad_f32(
    x_row_ptr: Int64,
    freq_row_ptr: Int64,
    suh_slice_ptr: Int64,
    slice_g: Int32,
    kb: Int32,
    lane: Int32,
):
    """Same as `inv_rope_suh_h128_quad_bf16` but returns FP32 `(h0, h1, h2, h3)` for A8."""
    col_in_slice = kb * Int32(128) + lane * Int32(4)
    col_in_x = slice_g * Int32(4096) + col_in_slice
    x01, x23 = ld_global_nc_v2_u32(x_row_ptr + col_in_x.to(Int64) * Int64(2))
    s01, s23 = ld_global_nc_v2_u32(suh_slice_ptr + col_in_slice.to(Int64) * Int64(2))
    f0, f1 = bf16x2_to_f32x2(x01)
    f2, f3 = bf16x2_to_f32x2(x23)

    if (kb & Int32(3)) == Int32(3):
        if lane >= Int32(16):
            f_off = ((lane - Int32(16)) * Int32(4)).to(Int64) * Int64(4)
            c0, s0_pos, c1, s1_pos = ld_global_nc_v4_f32(freq_row_ptr + f_off)
            s0_inv = -s0_pos
            s1_inv = -s1_pos
            rx0 = f0 * c0 - f1 * s0_inv
            ry0 = f1 * c0 + f0 * s0_inv
            rx1 = f2 * c1 - f3 * s1_inv
            ry1 = f3 * c1 + f2 * s1_inv
            r01 = f32x2_to_bf16x2_rn(rx0, ry0)
            r23 = f32x2_to_bf16x2_rn(rx1, ry1)
            f0, f1 = bf16x2_to_f32x2(r01)
            f2, f3 = bf16x2_to_f32x2(r23)

    sh0, sh1 = f16x2_to_f32x2(s01)
    sh2, sh3 = f16x2_to_f32x2(s23)
    return _w4a8_had128_quad(
        _mul(f0, sh0), _mul(f1, sh1), _mul(f2, sh2), _mul(f3, sh3), lane
    )


@cute.jit
def inv_rope_suh_h128_quad_f32_hoisted(
    x_addr: Int64,
    f_addr: Int64,
    sh0: Float32,
    sh1: Float32,
    sh2: Float32,
    sh3: Float32,
    do_rope: Int32,
    lane: Int32,
):
    """Row-loop-hoisted inverse RoPE + suh + H128 -> FP32 (h0, h1, h2, h3).

    Caller hoists ``suh`` loads (``sh0..sh3``) and ``do_rope = ((kb & 3) == 3 and lane >= 16)``
    outside the row loop to eliminate redundant ``suh`` loads and pointer-table chases.
    """
    x01, x23 = ld_global_nc_v2_u32(x_addr)
    f0, f1 = bf16x2_to_f32x2(x01)
    f2, f3 = bf16x2_to_f32x2(x23)

    if do_rope != Int32(0):
        c0, s0_pos, c1, s1_pos = ld_global_nc_v4_f32(f_addr)
        s0_inv = -s0_pos
        s1_inv = -s1_pos
        rx0 = f0 * c0 - f1 * s0_inv
        ry0 = f1 * c0 + f0 * s0_inv
        rx1 = f2 * c1 - f3 * s1_inv
        ry1 = f3 * c1 + f2 * s1_inv
        r01 = f32x2_to_bf16x2_rn(rx0, ry0)
        r23 = f32x2_to_bf16x2_rn(rx1, ry1)
        f0, f1 = bf16x2_to_f32x2(r01)
        f2, f3 = bf16x2_to_f32x2(r23)

    return _w4a8_had128_quad(
        _mul(f0, sh0), _mul(f1, sh1), _mul(f2, sh2), _mul(f3, sh3), lane
    )


@cute.jit
def inv_rope_suh_h128_quad_bf16_hoisted(
    x_addr: Int64,
    f_addr: Int64,
    sh0: Float32,
    sh1: Float32,
    sh2: Float32,
    sh3: Float32,
    do_rope: Int32,
    lane: Int32,
):
    """Row-loop-hoisted inverse RoPE + suh + H128 -> packed BF16x2 pair."""
    h0, h1, h2, h3 = inv_rope_suh_h128_quad_f32_hoisted(
        x_addr, f_addr, sh0, sh1, sh2, sh3, do_rope, lane
    )
    return f32x2_to_bf16x2_rn(h0, h1), f32x2_to_bf16x2_rn(h2, h3)
