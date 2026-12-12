"""Unweighted EXL3 TP replies, compacted by a request-stable region row map.

The existing weighted-sum kernel is not changed. This epilogue replaces it
only when a worker selects per-route partial replies.
"""
from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    cvt_e4m3_to_f32_via_f16,
    cvt_f32_to_e4m3,
    div_rn_f32,
    ld_global_nc_v4_u32,
    ld_shared_v4_u32,
    pack_f32x2_to_bfloat2_rn,
    shared_ptr_to_u32,
    st_global_v4_u32,
    st_shared_u8,
    st_shared_u16,
    st_shared_u32,
    st_shared_v2_u32,
    u32_as_f32,
)
from b12x.attention._shared.kv_int_quant import (compute_asym_scale_zp, fmax_f32, fmin_f32,
                                                 quantize_value_u_asym, sanitize_f32_for_kv_quant)
from b12x.attention._shared.rht128 import rht128_hash_multipliers, rht128_warp_forward
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _view
from .kernel import W4A16TopKSumKernel


FORMATS = ("bf16", "nvfp4", "fp8", "nvfp4r", "i8", "i8r")

# "nvfp4r": the row-scaled NVFP4 record, for partials that are normalized after
# the reply (per-expert RMS norm), where a row may be arbitrarily small.
#
#   [width/2]   E2M1 values, two per byte, low nibble first
#   [width/16]  one E4M3 scale per 16 values
#   [16]        the row scale as little-endian F32, then 12 zero bytes
#
# value = E2M1 * E4M3 scale * row scale. The plain record has no row scale: E4M3
# has full 3-bit mantissas only down to 2^-6 and nothing below 2^-9, so a block
# whose largest value is under 6 * 2^-6 (0.094) gets a coarse scale and one
# under 6 * 2^-9 (0.012) is crushed.
#
# The row scale is the power of two 2^(e - 10), where 2^e <= row maximum <
# 2^(e + 1): the row divided by it peaks in [1024, 2048), so every block scale is
# at most 352 (E4M3 reaches 448) and keeps a full mantissa down to 2^-13.4 of
# the row maximum. The biased exponent is clamped to 1..253, so the scale and its reciprocal are
# normal F32 numbers; an all-zero row stores 0.0, which makes an all-zero record
# decode to zeros. Scaling by a power of two is exact, so the only rounding is
# NVFP4's own: the relative error of a row does not depend on its magnitude.
# Ceiling: a row maximum in about [3.35e38, FLT_MAX] rounds up past F32's top
# and decodes to +-Inf (3.3e38 still decodes finite); activations never get there.
ROW_SCALE_BYTES = 16

# "i8": the integer record, K1 v1 asymmetric per-64 "i8" groups
# (attention/_shared/kv_int_quant.py):
#
#   [width]      u8 codes
#   [width/32]   one FP16 scale per 64 values, little-endian
#   [width/64]   one u8 zero point per 64 values
#
# value = (code - zero point) * scale.
#
# "i8r": the same record of the row rotated by RHT_128 a 128-column block at a
# time (attention/_shared/rht128.py, table-free signs). The reader sums the
# ranks in the rotated basis and applies the inverse rotation once per row,
# before any per-column weight; an RMS over the row is the same in either basis.
INTEGER_FORMATS = ("i8", "i8r")


def partial_row_bytes(width, format):
    if width <= 0 or width % 128 or format not in FORMATS:
        raise ValueError("expert partials require a positive H128 width and bf16/nvfp4/fp8/nvfp4r/i8/i8r")
    if format == "nvfp4r" and width % 1024:
        raise ValueError("row-scaled NVFP4 partials require an H1024 width")
    if format in INTEGER_FORMATS and width % 1024:
        raise ValueError("i8 partials require an H1024 width")
    stride = {"bf16": width * 2, "nvfp4": width // 2 + width // 16,
              "fp8": width + width // 32,
              "nvfp4r": width // 2 + width // 16 + ROW_SCALE_BYTES,
              "i8": width + width // 32 + width // 64,
              "i8r": width + width // 32 + width // 64}[format]
    if stride % 16:
        raise ValueError(f"expert partial {format} width {width} has a non-16-byte-aligned record ({stride} bytes)")
    return stride


@dsl_user_op
def _fp4_pair(lo, hi, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Float32(lo).ir_value(), Float32(hi).ir_value()],
        "{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, $2, $1; cvt.u32.u8 $0, v; }",
        "=r,f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def fp8_scale(amax, *, loc=None, ip=None):
    # Compare amax's significand to 448 / 256 exactly. Division/log2 can
    # underflow or round across a power-of-two boundary before the ceil.
    result = llvm.inline_asm(llvm.StructType.get_literal([T.f32(), T.i32()]),
        [Float32(amax).ir_value()], """
        { .reg .pred tiny, above; .reg .f32 x; .reg .b32 bits, mant;
          .reg .s32 exponent, adjust;
          mov.f32 x, $2;
          setp.lt.f32 tiny, x, 0f00800000;
          @tiny mul.rn.f32 x, x, 0f4B800000;
          selp.s32 adjust, 24, 0, tiny;
          mov.b32 bits, x;
          bfe.u32 exponent, bits, 23, 8;
          sub.s32 exponent, exponent, 135;
          sub.s32 exponent, exponent, adjust;
          and.b32 mant, bits, 8388607;
          setp.gt.u32 above, mant, 6291456;
          @above add.s32 exponent, exponent, 1;
          max.s32 exponent, exponent, -127;
          min.s32 exponent, exponent, 127;
          add.s32 $1, exponent, 127;
          shl.b32 bits, $1, 23;
          setp.eq.u32 tiny, $1, 0;
          @tiny mov.b32 bits, 4194304;
          mov.b32 $0, bits;
        }""", "=f,=r,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT)
    return (Float32(llvm.extractvalue(T.f32(), result, [0])),
            Uint32(llvm.extractvalue(T.i32(), result, [1])))


@dsl_user_op
def row_scale(amax, *, loc=None, ip=None):
    """The row scale of the "nvfp4r" record for a row maximum: (F32 bits, reciprocal).

    2^(e - 10) for 2^e <= amax < 2^(e + 1), biased exponent clamped to 1..253;
    (0, 0.0) for a zero maximum. Multiplying a row by the reciprocal is exact.
    """
    result = llvm.inline_asm(llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(amax).ir_value()], """
        { .reg .pred zero; .reg .b32 bits, inverse; .reg .s32 exponent;
          mov.b32 bits, $2;
          setp.eq.u32 zero, bits, 0;
          bfe.u32 exponent, bits, 23, 8;
          sub.s32 exponent, exponent, 10;
          max.s32 exponent, exponent, 1;
          min.s32 exponent, exponent, 253;
          shl.b32 bits, exponent, 23;
          sub.s32 exponent, 254, exponent;
          shl.b32 inverse, exponent, 23;
          @zero mov.b32 bits, 0;
          @zero mov.b32 inverse, 0;
          mov.b32 $0, bits;
          mov.b32 $1, inverse;
        }""", "=r,=f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT)
    return (Uint32(llvm.extractvalue(T.i32(), result, [0])),
            Float32(llvm.extractvalue(T.f32(), result, [1])))


@cute.jit
def decode_fp4(code: Uint32):
    magnitude = code & Uint32(7)
    value = Float32(0.0)
    for i in cutlass.range_constexpr(8):
        if magnitude == Uint32(i):
            value = Float32((0.0, .5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)[i])
    if (code & Uint32(8)) != Uint32(0):
        value = -value
    return value


class PartialWriter:
    """Store four consecutive columns per lane. Eight lanes own one K32 group."""

    def __init__(self, width, format):
        self.width, self.format = width, format
        self.stride = partial_row_bytes(width, format)

    @cute.jit
    def store_integer(self, values, out, pair, col, lane):
        """The "i8" / "i8r" record of one warp-owned 128-column block: lane l holds columns
        col .. col + 3 = 4 l .. 4 l + 3 of the block (RHT layout "contig4")."""
        base = pair * Int64(self.stride)
        if cutlass.const_expr(self.format == "i8r"):
            m = cute.make_rmem_tensor((4,), Float32)
            rht128_hash_multipliers(m, Int32(col // Int64(128)), lane, "contig4")
            rht128_warp_forward(values, m, lane)
        # Lanes 0..15 hold the block's first group of 64, lanes 16..31 the second.
        lo, hi = Float32(0.0), Float32(0.0)
        for j in cutlass.range_constexpr(4):
            values[j] = sanitize_f32_for_kv_quant(values[j])
            lo, hi = fmin_f32(lo, values[j]), fmax_f32(hi, values[j])
        for shift in cutlass.range_constexpr(4):
            lo = fmin_f32(lo, Float32(cute.arch.shuffle_sync_bfly(lo, offset=1 << shift)))
            hi = fmax_f32(hi, Float32(cute.arch.shuffle_sync_bfly(hi, offset=1 << shift)))
        bits, scale, zero = compute_asym_scale_zp(lo, hi, 255)
        for j in cutlass.range_constexpr(4):
            code = Int32(0)
            if scale > Float32(0.0):
                code = quantize_value_u_asym(values[j], scale, zero, 255)
            out[base + col + Int64(j)] = Uint8(code & Int32(0xFF))
        if lane % Int32(16) == Int32(0):
            group = col // Int64(64)
            out[base + Int64(self.width) + group * Int64(2)] = Uint8(bits & Uint32(0xFF))
            out[base + Int64(self.width) + group * Int64(2) + Int64(1)] = Uint8(bits >> Uint32(8))
            out[base + Int64(self.width + self.width // 32) + group] = Uint8(zero & Int32(0xFF))

    @cute.jit
    def store(self, values, out, pair, col, lane, mask=0xFFFFFFFF):
        base = pair * Int64(self.stride)
        if cutlass.const_expr(self.format in INTEGER_FORMATS):
            raise ValueError("an integer record is stored a whole 128-column block at a time (store_integer)")
        if cutlass.const_expr(self.format == "bf16"):
            base = pair * Int64(self.width)
            for j in cutlass.range_constexpr(4):
                out[base + col + Int64(j)] = BFloat16(values[j])
        else:
            amax = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                amax = cutlass.max(amax, cute.math.abs(values[j]))
            for shift in cutlass.range_constexpr(3 if self.format == "fp8" else 2):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift, mask=mask))
            scale, code = Float32(1.0), Uint32(0)
            # A row-scaled record stores its blocks as plain NVFP4; the caller has
            # already multiplied the values by the reciprocal row scale.
            if cutlass.const_expr(self.format != "fp8"):
                if amax > Float32(0.0):
                    code = cvt_f32_to_e4m3(div_rn_f32(amax, Float32(6.0)))
                    scale = cvt_e4m3_to_f32_via_f16(code)
                    if scale < Float32(2.0 ** -9):
                        scale, code = Float32(2.0 ** -9), Uint32(1)
                for j in cutlass.range_constexpr(2):
                    packed = _fp4_pair(div_rn_f32(values[j * 2], scale),
                                       div_rn_f32(values[j * 2 + 1], scale))
                    if amax == Float32(0.0):
                        packed = Uint32(0)
                    out[base + col // Int64(2) + Int64(j)] = Uint8(packed)
                if lane % Int32(4) == Int32(0):
                    out[base + Int64(self.width // 2) + col // Int64(16)] = Uint8(code)
            else:
                if amax > Float32(0.0):
                    scale, code = fp8_scale(amax)
                for j in cutlass.range_constexpr(4):
                    value = cvt_f32_to_e4m3(div_rn_f32(values[j], scale))
                    if amax == Float32(0.0):
                        value = Uint32(0)
                    out[base + col + Int64(j)] = Uint8(value)
                if lane % Int32(8) == Int32(0):
                    out[base + Int64(self.width) + col // Int64(32)] = Uint8(code)


@cute.jit
def _quantize_quad_i8(v0: Float32, v1: Float32, v2: Float32, v3: Float32,
                      col_block: Int32, lane: Int32, is_i8r: cutlass.Constexpr):
    """Quantize one lane's 4 columns of a 128-column block to packed u8x4, FP16 scale bits, and zp."""
    if const_expr(is_i8r):
        vals = cute.make_rmem_tensor((4,), Float32)
        vals[0], vals[1], vals[2], vals[3] = v0, v1, v2, v3
        m = cute.make_rmem_tensor((4,), Float32)
        rht128_hash_multipliers(m, col_block, lane, "contig4")
        rht128_warp_forward(vals, m, lane)
        v0, v1, v2, v3 = vals[0], vals[1], vals[2], vals[3]
    x0 = sanitize_f32_for_kv_quant(v0)
    x1 = sanitize_f32_for_kv_quant(v1)
    x2 = sanitize_f32_for_kv_quant(v2)
    x3 = sanitize_f32_for_kv_quant(v3)
    lo = fmin_f32(Float32(0.0), fmin_f32(fmin_f32(x0, x1), fmin_f32(x2, x3)))
    hi = fmax_f32(Float32(0.0), fmax_f32(fmax_f32(x0, x1), fmax_f32(x2, x3)))
    for shift in cutlass.range_constexpr(4):
        lo = fmin_f32(lo, Float32(cute.arch.shuffle_sync_bfly(lo, offset=1 << shift)))
        hi = fmax_f32(hi, Float32(cute.arch.shuffle_sync_bfly(hi, offset=1 << shift)))
    bits, scale, zero = compute_asym_scale_zp(lo, hi, 255)
    packed = Uint32(0)
    if scale > Float32(0.0):
        c0 = quantize_value_u_asym(x0, scale, zero, 255)
        c1 = quantize_value_u_asym(x1, scale, zero, 255)
        c2 = quantize_value_u_asym(x2, scale, zero, 255)
        c3 = quantize_value_u_asym(x3, scale, zero, 255)
        packed = (
            Uint32(c0)
            | (Uint32(c1) << Uint32(8))
            | (Uint32(c2) << Uint32(16))
            | (Uint32(c3) << Uint32(24))
        )
    return packed, bits, zero


@cute.jit
def _quantize_quad_fp8(v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    """Quantize one lane's 4 columns of a 32-column FP8 group to packed u8x4 and UE8M0 scale byte."""
    amax = Float32(0.0)
    amax = cutlass.max(amax, cute.math.abs(v0))
    amax = cutlass.max(amax, cute.math.abs(v1))
    amax = cutlass.max(amax, cute.math.abs(v2))
    amax = cutlass.max(amax, cute.math.abs(v3))
    for shift in cutlass.range_constexpr(3):
        amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
    scale, code = Float32(1.0), Uint32(0)
    if amax > Float32(0.0):
        scale, code = fp8_scale(amax)
    q0 = cvt_f32_to_e4m3(div_rn_f32(v0, scale))
    q1 = cvt_f32_to_e4m3(div_rn_f32(v1, scale))
    q2 = cvt_f32_to_e4m3(div_rn_f32(v2, scale))
    q3 = cvt_f32_to_e4m3(div_rn_f32(v3, scale))
    packed = q0 | (q1 << Uint32(8)) | (q2 << Uint32(16)) | (q3 << Uint32(24))
    if amax == Float32(0.0):
        packed = Uint32(0)
    return packed, code


@cute.jit
def _quantize_quad_nvfp4(v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    """Quantize one lane's 4 columns of a 16-column NVFP4 group to packed u8x2 (in u32) and E4M3 scale byte."""
    amax = Float32(0.0)
    amax = cutlass.max(amax, cute.math.abs(v0))
    amax = cutlass.max(amax, cute.math.abs(v1))
    amax = cutlass.max(amax, cute.math.abs(v2))
    amax = cutlass.max(amax, cute.math.abs(v3))
    for shift in cutlass.range_constexpr(2):
        amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
    scale, code = Float32(1.0), Uint32(0)
    if amax > Float32(0.0):
        code = cvt_f32_to_e4m3(div_rn_f32(amax, Float32(6.0)))
        scale = cvt_e4m3_to_f32_via_f16(code)
        if scale < Float32(2.0 ** -9):
            scale, code = Float32(2.0 ** -9), Uint32(1)
    b0 = _fp4_pair(div_rn_f32(v0, scale), div_rn_f32(v1, scale))
    b1 = _fp4_pair(div_rn_f32(v2, scale), div_rn_f32(v3, scale))
    packed16 = (b0 & Uint32(0xFF)) | ((b1 & Uint32(0xFF)) << Uint32(8))
    if amax == Float32(0.0):
        packed16 = Uint32(0)
    return packed16, code


@dsl_user_op
def _is_nonfinite_f32(x, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Float32(x).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 bits, exp; .reg .pred nf; "
        "mov.b32 bits, $1; and.b32 exp, bits, 0x7F800000; "
        "setp.eq.u32 nf, exp, 0x7F800000; selp.u32 $0, 1, 0, nf; }",
        "=r,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _is_nonfinite_f32_bits(bits, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Uint32(bits).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 exp; .reg .pred nf; "
        "and.b32 exp, $1, 0x7F800000; "
        "setp.eq.u32 nf, exp, 0x7F800000; selp.u32 $0, 1, 0, nf; }",
        "=r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _is_nonfinite_f16_bits(bits, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Uint32(bits).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 exp; .reg .pred nf; "
        "and.b32 exp, $1, 0x7C00; "
        "setp.eq.u32 nf, exp, 0x7C00; selp.u32 $0, 1, 0, nf; }",
        "=r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _is_nonfinite_bf16x2(packed, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 e0, e1; .reg .pred p0, p1, nf; "
        "and.b32 e0, $1, 0x7F80; and.b32 e1, $1, 0x7F800000; "
        "setp.eq.u32 p0, e0, 0x7F80; setp.eq.u32 p1, e1, 0x7F800000; "
        "or.pred nf, p0, p1; selp.u32 $0, 1, 0, nf; }",
        "=r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _is_nonfinite_e4m3_code(code, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Uint32(code).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 mag; .reg .pred nf; "
        "and.b32 mag, $1, 0x7F; setp.eq.u32 nf, mag, 0x7F; selp.u32 $0, 1, 0, nf; }",
        "=r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _is_nonfinite_ue8m0_code(code, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Uint32(code).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 c; .reg .pred nf; "
        "and.b32 c, $1, 0xFF; setp.eq.u32 nf, c, 0xFF; selp.u32 $0, 1, 0, nf; }",
        "=r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _ballot_sync_nz(val, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ne.u32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xFFFFFFFF; }",
        "=r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _atomic_or_global_u32(addr, val, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "atom.global.or.b32 $0, [$1], $2;",
        "=r,l,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


class ExpertPartial(PartialWriter):
    def __init__(self, width, topk, format, rotated=True, *, fc2_dtype="fp16", check_nonfinite=False):
        super().__init__(width, format)
        fc2_dtype = str(fc2_dtype).strip().lower()
        if fc2_dtype not in ("fp16", "bf16"):
            raise ValueError(f"unsupported expert partial fc2_dtype {fc2_dtype!r}")
        if fc2_dtype == "bf16" and not rotated:
            raise ValueError("fc2_dtype='bf16' requires rotated=True")
        if type(check_nonfinite) is not bool:
            raise ValueError("check_nonfinite must be a bool")
        if check_nonfinite and type(self) is ExpertPartial:
            raise ValueError(
                "ExpertPartial does not implement non-finite checking; "
                "use ExpertPartialChecked(..., check_nonfinite=True) or "
                "compile_expert_partial_aot(..., check_nonfinite=True)"
            )
        self.topk, self.rotated = topk, rotated
        self.fc2_dtype = fc2_dtype
        self.check_nonfinite = check_nonfinite
        self.hadamard = W4A16TopKSumKernel(topk=topk, hidden_size=width,
            element_dtype="fp16", full_rotation=True, num_experts=1)
        # Sequential 1D CTA layout with 16-byte SMEM-staged global stores for every format.
        # On GB10 mapped-host RDMA send buffers (cudaHostAllocMapped), full-warp 128-bit
        # sequential writes eliminate both uncoalesced byte-store overhead and IOMMU/TLB thrashing.
        self.slab_warps = 8 if format == "nvfp4r" else math.gcd(8, width // 128)
        self.threads = self.slab_warps * 32
        self.slab_cols = self.slab_warps * 128
        if format == "nvfp4r":
            self.slabs_per_cta = width // 1024
            self.grid_z = 1
            self.nvfp4r_full_smem = width <= 8192
        elif format == "bf16":
            self.slabs_per_cta = 1
            self.grid_z = width // self.slab_cols
            self.nvfp4r_full_smem = False
        else:
            # 2048-col tiles (2 slabs of 1024) align i8/i8r zero points to full 32B sectors
            # and let unrotated paths overlap two 16B loads per lane in flight.
            self.slabs_per_cta = 2 if (self.slab_warps == 8 and (width // 1024) % 2 == 0) else 1
            self.grid_z = width // (self.slabs_per_cta * self.slab_cols)
            self.nvfp4r_full_smem = False
        self.tile_cols = self.slabs_per_cta * self.slab_cols
        self.blocks_per_region = self.topk * self.grid_z
        self.max_region_rows = 0x7FFF_FFFF // self.blocks_per_region

    def _slab_storage(self):
        if self.format in INTEGER_FORMATS:
            code_n = self.tile_cols
            scale_n = self.tile_cols // 32
            zp_n = self.tile_cols // 64
        elif self.format == "bf16":
            code_n = self.tile_cols * 2
            scale_n = 16
            zp_n = 16
        elif self.format == "fp8":
            code_n = self.tile_cols
            scale_n = self.tile_cols // 32
            zp_n = 16
        else:  # nvfp4
            code_n = self.tile_cols // 2
            scale_n = self.tile_cols // 16
            zp_n = 16

        class Storage:
            pass

        Storage.__annotations__ = {
            "codes": cute.struct.Align[cute.struct.MemRange[Uint8, code_n], 16],
            "scales": cute.struct.Align[cute.struct.MemRange[Uint8, scale_n], 16],
            "zps": cute.struct.Align[cute.struct.MemRange[Uint8, zp_n], 16],
        }
        return cute.struct(Storage)

    def _row_storage(self):
        code_n = self.width // 2 if self.nvfp4r_full_smem else 512
        scale_n = self.width // 16 if self.nvfp4r_full_smem else 64

        class Storage:
            pass

        Storage.__annotations__ = {
            "maxima": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
            "codes": cute.struct.Align[cute.struct.MemRange[Uint8, code_n], 16],
            "scales": cute.struct.Align[cute.struct.MemRange[Uint8, scale_n], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                 expert_map: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 region_rows: Int32, rows: Int32, local_experts: Int32, experts: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_region_rows):
            if const_expr(self.format == "nvfp4r"):
                self.row_kernel(
                    fc2, svh, ids, expert_map, row_map, out,
                    rows, local_experts, experts, self._row_storage(),
                ).launch(grid=(region_rows * Int32(self.topk), 1, 1), block=(256, 1, 1), stream=stream)
            else:
                self.slab_kernel(
                    fc2, svh, ids, expert_map, row_map, out,
                    rows, local_experts, experts, self._slab_storage(),
                ).launch(
                    grid=(region_rows * Int32(self.topk * self.grid_z), 1, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                )

    @cute.jit
    def _load_quad(self, fc2_addr: Int64, fc2, svh, source_elem: Int64, expert: Int32,
                   col: Int64, lane: Int32, local_experts: Int32):
        if const_expr(self.rotated):
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if expert >= Int32(0) and expert < local_experts:
                base = source_elem + col
                h0, h1, h2, h3 = self.hadamard._had128_quad(
                    Float32(fc2[base]), Float32(fc2[base + Int64(1)]),
                    Float32(fc2[base + Int64(2)]), Float32(fc2[base + Int64(3)]), lane)
                sbase = Int64(expert) * Int64(self.width) + col
                v0 = h0 * Float32(svh[sbase])
                v1 = h1 * Float32(svh[sbase + Int64(1)])
                v2 = h2 * Float32(svh[sbase + Int64(2)])
                v3 = h3 * Float32(svh[sbase + Int64(3)])
            return v0, v1, v2, v3
        u0, u1, u2, u3 = ld_global_nc_v4_u32(fc2_addr + (source_elem + col) * Int64(4))
        return u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3)

    @cute.jit
    def _stage_quad(self, v0: Float32, v1: Float32, v2: Float32, v3: Float32,
                    col: Int64, local_col: Int64, slab_idx: Int32,
                    warp: Int32, lane: Int32,
                    codes_smem: Int32, scales_smem: Int32, zps_smem: Int32):
        if const_expr(self.format in INTEGER_FORMATS):
            packed, bits, zero = _quantize_quad_i8(
                v0, v1, v2, v3, Int32(col >> Int64(7)), lane, self.format == "i8r",
            )
            st_shared_u32(codes_smem + Int32(local_col), packed)
            bits_hi = Uint32(cute.arch.shuffle_sync_bfly(bits, offset=16))
            zp_hi = Int32(cute.arch.shuffle_sync_bfly(zero, offset=16))
            if lane == Int32(0):
                widx = slab_idx * Int32(self.slab_warps) + warp
                st_shared_u32(scales_smem + widx * Int32(4), bits | (bits_hi << Uint32(16)))
                st_shared_u16(zps_smem + widx * Int32(2), Uint32(zero) | (Uint32(zp_hi) << Uint32(8)))
        elif const_expr(self.format == "bf16"):
            b0 = pack_f32x2_to_bfloat2_rn(v0, v1)
            b1 = pack_f32x2_to_bfloat2_rn(v2, v3)
            st_shared_v2_u32(codes_smem + Int32(local_col) * Int32(2), b0, b1)
        elif const_expr(self.format == "fp8"):
            packed, code = _quantize_quad_fp8(v0, v1, v2, v3)
            st_shared_u32(codes_smem + Int32(local_col), packed)
            if (lane & Int32(7)) == Int32(0):
                st_shared_u8(scales_smem + Int32(local_col >> Int64(5)), Uint8(code))
        else:  # nvfp4
            packed16, code = _quantize_quad_nvfp4(v0, v1, v2, v3)
            st_shared_u16(codes_smem + Int32(local_col >> Int64(1)), packed16)
            if (lane & Int32(3)) == Int32(0):
                st_shared_u8(scales_smem + Int32(local_col >> Int64(4)), Uint8(code))

    @cute.kernel
    def slab_kernel(self, fc2_ptr: cute.Pointer, svh_ptr: cute.Pointer, ids_ptr: cute.Pointer,
                    expert_map_ptr: cute.Pointer, row_map_ptr: cute.Pointer, out_ptr: cute.Pointer,
                    rows: Int32, local_experts: Int32, experts: Int32,
                    Storage: cutlass.Constexpr):
        """Sequential 1D tile writer for i8, i8r, bf16, fp8, and nvfp4 records.

        Block index walks tiles innermost, then routes, then regions so concurrent CTAs stream
        contiguously through both fc2 and out. Each CTA stages codes and metadata into aligned
        shared memory and emits full 128-bit (v4.u32) global stores in a single parallel pass.
        """
        bid = Int64(cute.arch.block_idx()[0])
        tile = bid % Int64(self.grid_z)
        pair = bid // Int64(self.grid_z)
        region = pair // Int64(self.topk)
        route = pair % Int64(self.topk)
        row_map = _view(row_map_ptr)
        row = Int64(row_map[region])
        # row_map is uint32: Int64() sign-extends 0xFFFFFFFF to -1, so bound both sides.
        # region/row are CTA-uniform, so all threads enter or skip the block barrier together.
        if row >= Int64(0) and row < Int64(rows):
            thread = Int32(cute.arch.thread_idx()[0])
            warp = thread >> Int32(5)
            lane = thread & Int32(31)

            fc2_addr = Int64(fc2_ptr.toint())
            out_addr = Int64(out_ptr.toint())
            fc2 = _view(fc2_ptr)
            svh = _view(svh_ptr)
            expert = Int32(0)
            if const_expr(self.rotated):
                ids = _view(ids_ptr)
                expert_map = _view(expert_map_ptr)
                raw = Int32(ids[row * Int64(self.topk) + route])
                expert = Int32(-1)
                if raw >= Int32(0) and raw < experts:
                    expert = Int32(expert_map[Int64(raw)])

            storage = cutlass.memory.SmemAllocator().allocate(Storage)
            codes_smem = shared_ptr_to_u32(storage.codes.data_ptr())
            scales_smem = shared_ptr_to_u32(storage.scales.data_ptr())
            zps_smem = shared_ptr_to_u32(storage.zps.data_ptr())

            source_elem = (row * Int64(self.topk) + route) * Int64(self.width)
            tile_col0 = tile * Int64(self.tile_cols)

            if const_expr((not self.rotated) and self.slabs_per_cta == 2):
                lc0 = Int64(thread) * Int64(4)
                lc1 = Int64(self.slab_cols) + Int64(thread) * Int64(4)
                c0 = tile_col0 + lc0
                c1 = tile_col0 + lc1
                a0, a1, a2, a3 = self._load_quad(fc2_addr, fc2, svh, source_elem, expert, c0, lane, local_experts)
                b0, b1, b2, b3 = self._load_quad(fc2_addr, fc2, svh, source_elem, expert, c1, lane, local_experts)
                self._stage_quad(a0, a1, a2, a3, c0, lc0, Int32(0), warp, lane, codes_smem, scales_smem, zps_smem)
                self._stage_quad(b0, b1, b2, b3, c1, lc1, Int32(1), warp, lane, codes_smem, scales_smem, zps_smem)
            else:
                for s in cutlass.range_constexpr(self.slabs_per_cta):
                    lc = Int64(s * self.slab_cols) + Int64(thread) * Int64(4)
                    col = tile_col0 + lc
                    v0, v1, v2, v3 = self._load_quad(fc2_addr, fc2, svh, source_elem, expert, col, lane, local_experts)
                    self._stage_quad(v0, v1, v2, v3, col, lc, Int32(s), warp, lane, codes_smem, scales_smem, zps_smem)

            cute.arch.sync_threads()

            dst_row = out_addr + pair * Int64(self.stride)
            if const_expr(self.format == "bf16"):
                code_v4s = (self.tile_cols * 2) // 16
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + tile_col0 * Int64(2) + Int64(off), q0, q1, q2, q3)
            elif const_expr(self.format in INTEGER_FORMATS):
                code_v4s = self.tile_cols // 16
                scale_v4s = (self.tile_cols // 32) // 16
                zp_v4s = (self.tile_cols // 64) // 16
                tile_group0 = tile * Int64(self.tile_cols // 64)
                scale_base = dst_row + Int64(self.width) + tile_group0 * Int64(2)
                zp_base = dst_row + Int64(self.width + self.width // 32) + tile_group0
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + tile_col0 + Int64(off), q0, q1, q2, q3)
                elif thread < Int32(code_v4s + scale_v4s):
                    si = thread - Int32(code_v4s)
                    sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                    st_global_v4_u32(scale_base + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
                elif thread < Int32(code_v4s + scale_v4s + zp_v4s):
                    zi = thread - Int32(code_v4s + scale_v4s)
                    z0, z1, z2, z3 = ld_shared_v4_u32(zps_smem + zi * Int32(16))
                    st_global_v4_u32(zp_base + Int64(zi) * Int64(16), z0, z1, z2, z3)
            elif const_expr(self.format == "fp8"):
                code_v4s = self.tile_cols // 16
                scale_v4s = (self.tile_cols // 32) // 16
                scale_base = dst_row + Int64(self.width) + tile * Int64(self.tile_cols // 32)
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + tile_col0 + Int64(off), q0, q1, q2, q3)
                elif thread < Int32(code_v4s + scale_v4s):
                    si = thread - Int32(code_v4s)
                    sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                    st_global_v4_u32(scale_base + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
            else:  # nvfp4
                code_v4s = (self.tile_cols // 2) // 16
                scale_v4s = (self.tile_cols // 16) // 16
                scale_base = dst_row + Int64(self.width // 2) + tile * Int64(self.tile_cols // 16)
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + (tile_col0 >> Int64(1)) + Int64(off), q0, q1, q2, q3)
                elif thread < Int32(code_v4s + scale_v4s):
                    si = thread - Int32(code_v4s)
                    sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                    st_global_v4_u32(scale_base + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)

    @cute.kernel
    def row_kernel(self, fc2_ptr: cute.Pointer, svh_ptr: cute.Pointer, ids_ptr: cute.Pointer,
                   expert_map_ptr: cute.Pointer, row_map_ptr: cute.Pointer, out_ptr: cute.Pointer,
                   rows: Int32, local_experts: Int32, experts: Int32,
                   Storage: cutlass.Constexpr):
        """One 256-thread block per nvfp4r record: sequential pair order and 16B coalesced stores.

        Warp w owns the 128-column slabs w, w + 8, ...; each thread keeps its four columns per
        slab in registers between the row maximum and the store, so the source is read once.
        """
        pair = Int64(cute.arch.block_idx()[0])
        region = pair // Int64(self.topk)
        route = pair % Int64(self.topk)
        row_map = _view(row_map_ptr)
        row = Int64(row_map[region])
        # row_map is uint32: Int64() sign-extends 0xFFFFFFFF to -1, so bound both sides.
        if row >= Int64(0) and row < Int64(rows):
            thread = Int32(cute.arch.thread_idx()[0])
            warp = thread >> Int32(5)
            lane = thread & Int32(31)
            slabs = self.width // 1024

            fc2_addr = Int64(fc2_ptr.toint())
            out_addr = Int64(out_ptr.toint())
            fc2 = _view(fc2_ptr)
            svh = _view(svh_ptr)

            storage = cutlass.memory.SmemAllocator().allocate(Storage)
            maxima = storage.maxima.get_tensor(cute.make_layout((8,)))
            codes_smem = shared_ptr_to_u32(storage.codes.data_ptr())
            scales_smem = shared_ptr_to_u32(storage.scales.data_ptr())

            source_elem = (row * Int64(self.topk) + route) * Int64(self.width)
            expert = Int32(0)
            if const_expr(self.rotated):
                ids = _view(ids_ptr)
                expert_map = _view(expert_map_ptr)
                raw = Int32(ids[row * Int64(self.topk) + route])
                expert = Int32(-1)
                if raw >= Int32(0) and raw < experts:
                    expert = Int32(expert_map[Int64(raw)])

            values = cute.make_rmem_tensor((4 * slabs,), Float32)
            amax = Float32(0.0)
            for i in cutlass.range_constexpr(slabs):
                col = Int64(i * 1024) + Int64(thread) * Int64(4)
                v0, v1, v2, v3 = self._load_quad(fc2_addr, fc2, svh, source_elem, expert, col, lane, local_experts)
                values[4 * i] = v0
                values[4 * i + 1] = v1
                values[4 * i + 2] = v2
                values[4 * i + 3] = v3
                amax = cutlass.max(amax, cute.math.abs(v0))
                amax = cutlass.max(amax, cute.math.abs(v1))
                amax = cutlass.max(amax, cute.math.abs(v2))
                amax = cutlass.max(amax, cute.math.abs(v3))
            for shift in cutlass.range_constexpr(5):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
            if lane == Int32(0):
                maxima[warp] = amax
            cute.arch.sync_threads()
            for w in cutlass.range_constexpr(8):
                amax = cutlass.max(amax, Float32(maxima[w]))
            bits, inverse = row_scale(amax)
            dst_row = out_addr + pair * Int64(self.stride)
            if thread == Int32(0):
                st_global_v4_u32(
                    dst_row + Int64(self.width // 2 + self.width // 16),
                    bits, Uint32(0), Uint32(0), Uint32(0),
                )
            if const_expr(self.nvfp4r_full_smem):
                for i in cutlass.range_constexpr(slabs):
                    local_col = Int64(i * 1024) + Int64(thread) * Int64(4)
                    packed16, code = _quantize_quad_nvfp4(
                        values[4 * i] * inverse,
                        values[4 * i + 1] * inverse,
                        values[4 * i + 2] * inverse,
                        values[4 * i + 3] * inverse,
                    )
                    st_shared_u16(codes_smem + Int32(local_col >> Int64(1)), packed16)
                    if (lane & Int32(3)) == Int32(0):
                        st_shared_u8(scales_smem + Int32(local_col >> Int64(4)), Uint8(code))
                cute.arch.sync_threads()
                code_v4s = (self.width // 2) // 16
                scale_v4s = (self.width // 16) // 16
                if const_expr(code_v4s == 256):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + Int64(off), q0, q1, q2, q3)
                    if thread < Int32(scale_v4s):
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + thread * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2) + Int64(thread) * Int64(16), sc0, sc1, sc2, sc3)
                else:
                    if thread < Int32(code_v4s):
                        off = thread * Int32(16)
                        q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                        st_global_v4_u32(dst_row + Int64(off), q0, q1, q2, q3)
                    elif thread < Int32(code_v4s + scale_v4s):
                        si = thread - Int32(code_v4s)
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2) + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
            else:
                for i in cutlass.range_constexpr(slabs):
                    packed16, code = _quantize_quad_nvfp4(
                        values[4 * i] * inverse,
                        values[4 * i + 1] * inverse,
                        values[4 * i + 2] * inverse,
                        values[4 * i + 3] * inverse,
                    )
                    st_shared_u16(codes_smem + thread * Int32(2), packed16)
                    if (lane & Int32(3)) == Int32(0):
                        st_shared_u8(scales_smem + (thread >> Int32(2)), Uint8(code))
                    cute.arch.sync_threads()
                    if thread < Int32(32):
                        off = thread * Int32(16)
                        q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                        st_global_v4_u32(dst_row + Int64(i * 512) + Int64(off), q0, q1, q2, q3)
                    elif thread < Int32(36):
                        si = thread - Int32(32)
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2 + i * 64) + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
                    cute.arch.sync_threads()


class ExpertPartialChecked(ExpertPartial):
    """Fail-closed variant of ``ExpertPartial`` with a 7th ``nonfinite_flag`` pointer.

    Checks post-Hadamard/``down_svh`` values (before any quantizer sanitization) and
    quantizer scales for NaN/Inf. Clean finite paths emit zero global atomic traffic;
    only a warp observing a non-finite value sets ``*nonfinite_flag |= 1`` from lane 0.
    """

    def __init__(self, width, topk, format, rotated=True, *, fc2_dtype="fp16", check_nonfinite=True):
        if check_nonfinite is not True:
            raise ValueError("ExpertPartialChecked requires check_nonfinite=True")
        super().__init__(
            width,
            topk,
            format,
            rotated=rotated,
            fc2_dtype=fc2_dtype,
            check_nonfinite=True,
        )

    @cute.jit
    def __call__(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                 expert_map: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 nonfinite_flag: cute.Pointer,
                 region_rows: Int32, rows: Int32, local_experts: Int32, experts: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_region_rows):
            if const_expr(self.format == "nvfp4r"):
                self.row_kernel_checked(
                    fc2, svh, ids, expert_map, row_map, out, nonfinite_flag,
                    rows, local_experts, experts, self._row_storage(),
                ).launch(grid=(region_rows * Int32(self.topk), 1, 1), block=(256, 1, 1), stream=stream)
            else:
                self.slab_kernel_checked(
                    fc2, svh, ids, expert_map, row_map, out, nonfinite_flag,
                    rows, local_experts, experts, self._slab_storage(),
                ).launch(
                    grid=(region_rows * Int32(self.topk * self.grid_z), 1, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                )

    @cute.jit
    def _stage_quad_checked(self, v0: Float32, v1: Float32, v2: Float32, v3: Float32,
                            col: Int64, local_col: Int64, slab_idx: Int32,
                            warp: Int32, lane: Int32,
                            codes_smem: Int32, scales_smem: Int32, zps_smem: Int32):
        # Check post-Hadamard / down_svh values BEFORE any quantizer sanitization
        # (e.g. sanitize_f32_for_kv_quant in i8/i8r maps NaN->0 and clamps +-Inf).
        nf = (
            _is_nonfinite_f32(v0)
            | _is_nonfinite_f32(v1)
            | _is_nonfinite_f32(v2)
            | _is_nonfinite_f32(v3)
        )
        if const_expr(self.format in INTEGER_FORMATS):
            packed, bits, zero = _quantize_quad_i8(
                v0, v1, v2, v3, Int32(col >> Int64(7)), lane, self.format == "i8r",
            )
            nf = nf | _is_nonfinite_f16_bits(bits)
            st_shared_u32(codes_smem + Int32(local_col), packed)
            bits_hi = Uint32(cute.arch.shuffle_sync_bfly(bits, offset=16))
            zp_hi = Int32(cute.arch.shuffle_sync_bfly(zero, offset=16))
            if lane == Int32(0):
                widx = slab_idx * Int32(self.slab_warps) + warp
                st_shared_u32(scales_smem + widx * Int32(4), bits | (bits_hi << Uint32(16)))
                st_shared_u16(zps_smem + widx * Int32(2), Uint32(zero) | (Uint32(zp_hi) << Uint32(8)))
        elif const_expr(self.format == "bf16"):
            b0 = pack_f32x2_to_bfloat2_rn(v0, v1)
            b1 = pack_f32x2_to_bfloat2_rn(v2, v3)
            nf = nf | _is_nonfinite_bf16x2(b0) | _is_nonfinite_bf16x2(b1)
            st_shared_v2_u32(codes_smem + Int32(local_col) * Int32(2), b0, b1)
        elif const_expr(self.format == "fp8"):
            packed, code = _quantize_quad_fp8(v0, v1, v2, v3)
            nf = nf | _is_nonfinite_ue8m0_code(code)
            st_shared_u32(codes_smem + Int32(local_col), packed)
            if (lane & Int32(7)) == Int32(0):
                st_shared_u8(scales_smem + Int32(local_col >> Int64(5)), Uint8(code))
        else:  # nvfp4
            packed16, code = _quantize_quad_nvfp4(v0, v1, v2, v3)
            nf = nf | _is_nonfinite_e4m3_code(code)
            st_shared_u16(codes_smem + Int32(local_col >> Int64(1)), packed16)
            if (lane & Int32(3)) == Int32(0):
                st_shared_u8(scales_smem + Int32(local_col >> Int64(4)), Uint8(code))
        return nf

    @cute.kernel
    def slab_kernel_checked(self, fc2_ptr: cute.Pointer, svh_ptr: cute.Pointer, ids_ptr: cute.Pointer,
                            expert_map_ptr: cute.Pointer, row_map_ptr: cute.Pointer, out_ptr: cute.Pointer,
                            nonfinite_flag_ptr: cute.Pointer,
                            rows: Int32, local_experts: Int32, experts: Int32,
                            Storage: cutlass.Constexpr):
        bid = Int64(cute.arch.block_idx()[0])
        tile = bid % Int64(self.grid_z)
        pair = bid // Int64(self.grid_z)
        region = pair // Int64(self.topk)
        route = pair % Int64(self.topk)
        row_map = _view(row_map_ptr)
        row = Int64(row_map[region])
        if row >= Int64(0) and row < Int64(rows):
            thread = Int32(cute.arch.thread_idx()[0])
            warp = thread >> Int32(5)
            lane = thread & Int32(31)

            fc2_addr = Int64(fc2_ptr.toint())
            out_addr = Int64(out_ptr.toint())
            nonfinite_addr = Int64(nonfinite_flag_ptr.toint())
            fc2 = _view(fc2_ptr)
            svh = _view(svh_ptr)
            expert = Int32(0)
            if const_expr(self.rotated):
                ids = _view(ids_ptr)
                expert_map = _view(expert_map_ptr)
                raw = Int32(ids[row * Int64(self.topk) + route])
                expert = Int32(-1)
                if raw >= Int32(0) and raw < experts:
                    expert = Int32(expert_map[Int64(raw)])

            storage = cutlass.memory.SmemAllocator().allocate(Storage)
            codes_smem = shared_ptr_to_u32(storage.codes.data_ptr())
            scales_smem = shared_ptr_to_u32(storage.scales.data_ptr())
            zps_smem = shared_ptr_to_u32(storage.zps.data_ptr())

            source_elem = (row * Int64(self.topk) + route) * Int64(self.width)
            tile_col0 = tile * Int64(self.tile_cols)

            nf = Uint32(0)
            if const_expr((not self.rotated) and self.slabs_per_cta == 2):
                lc0 = Int64(thread) * Int64(4)
                lc1 = Int64(self.slab_cols) + Int64(thread) * Int64(4)
                c0 = tile_col0 + lc0
                c1 = tile_col0 + lc1
                a0, a1, a2, a3 = self._load_quad(fc2_addr, fc2, svh, source_elem, expert, c0, lane, local_experts)
                b0, b1, b2, b3 = self._load_quad(fc2_addr, fc2, svh, source_elem, expert, c1, lane, local_experts)
                nf = nf | self._stage_quad_checked(a0, a1, a2, a3, c0, lc0, Int32(0), warp, lane, codes_smem, scales_smem, zps_smem)
                nf = nf | self._stage_quad_checked(b0, b1, b2, b3, c1, lc1, Int32(1), warp, lane, codes_smem, scales_smem, zps_smem)
            else:
                for s in cutlass.range_constexpr(self.slabs_per_cta):
                    lc = Int64(s * self.slab_cols) + Int64(thread) * Int64(4)
                    col = tile_col0 + lc
                    v0, v1, v2, v3 = self._load_quad(fc2_addr, fc2, svh, source_elem, expert, col, lane, local_experts)
                    nf = nf | self._stage_quad_checked(v0, v1, v2, v3, col, lc, Int32(s), warp, lane, codes_smem, scales_smem, zps_smem)

            fault_mask = _ballot_sync_nz(nf)
            if lane == Int32(0) and fault_mask != Uint32(0):
                _atomic_or_global_u32(nonfinite_addr, Uint32(1))

            cute.arch.sync_threads()

            dst_row = out_addr + pair * Int64(self.stride)
            if const_expr(self.format == "bf16"):
                code_v4s = (self.tile_cols * 2) // 16
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + tile_col0 * Int64(2) + Int64(off), q0, q1, q2, q3)
            elif const_expr(self.format in INTEGER_FORMATS):
                code_v4s = self.tile_cols // 16
                scale_v4s = (self.tile_cols // 32) // 16
                zp_v4s = (self.tile_cols // 64) // 16
                tile_group0 = tile * Int64(self.tile_cols // 64)
                scale_base = dst_row + Int64(self.width) + tile_group0 * Int64(2)
                zp_base = dst_row + Int64(self.width + self.width // 32) + tile_group0
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + tile_col0 + Int64(off), q0, q1, q2, q3)
                elif thread < Int32(code_v4s + scale_v4s):
                    si = thread - Int32(code_v4s)
                    sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                    st_global_v4_u32(scale_base + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
                elif thread < Int32(code_v4s + scale_v4s + zp_v4s):
                    zi = thread - Int32(code_v4s + scale_v4s)
                    z0, z1, z2, z3 = ld_shared_v4_u32(zps_smem + zi * Int32(16))
                    st_global_v4_u32(zp_base + Int64(zi) * Int64(16), z0, z1, z2, z3)
            elif const_expr(self.format == "fp8"):
                code_v4s = self.tile_cols // 16
                scale_v4s = (self.tile_cols // 32) // 16
                scale_base = dst_row + Int64(self.width) + tile * Int64(self.tile_cols // 32)
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + tile_col0 + Int64(off), q0, q1, q2, q3)
                elif thread < Int32(code_v4s + scale_v4s):
                    si = thread - Int32(code_v4s)
                    sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                    st_global_v4_u32(scale_base + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
            else:  # nvfp4
                code_v4s = (self.tile_cols // 2) // 16
                scale_v4s = (self.tile_cols // 16) // 16
                scale_base = dst_row + Int64(self.width // 2) + tile * Int64(self.tile_cols // 16)
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + (tile_col0 >> Int64(1)) + Int64(off), q0, q1, q2, q3)
                elif thread < Int32(code_v4s + scale_v4s):
                    si = thread - Int32(code_v4s)
                    sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                    st_global_v4_u32(scale_base + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)

    @cute.kernel
    def row_kernel_checked(self, fc2_ptr: cute.Pointer, svh_ptr: cute.Pointer, ids_ptr: cute.Pointer,
                           expert_map_ptr: cute.Pointer, row_map_ptr: cute.Pointer, out_ptr: cute.Pointer,
                           nonfinite_flag_ptr: cute.Pointer,
                           rows: Int32, local_experts: Int32, experts: Int32,
                           Storage: cutlass.Constexpr):
        pair = Int64(cute.arch.block_idx()[0])
        region = pair // Int64(self.topk)
        route = pair % Int64(self.topk)
        row_map = _view(row_map_ptr)
        row = Int64(row_map[region])
        if row >= Int64(0) and row < Int64(rows):
            thread = Int32(cute.arch.thread_idx()[0])
            warp = thread >> Int32(5)
            lane = thread & Int32(31)
            slabs = self.width // 1024

            fc2_addr = Int64(fc2_ptr.toint())
            out_addr = Int64(out_ptr.toint())
            nonfinite_addr = Int64(nonfinite_flag_ptr.toint())
            fc2 = _view(fc2_ptr)
            svh = _view(svh_ptr)

            storage = cutlass.memory.SmemAllocator().allocate(Storage)
            maxima = storage.maxima.get_tensor(cute.make_layout((8,)))
            codes_smem = shared_ptr_to_u32(storage.codes.data_ptr())
            scales_smem = shared_ptr_to_u32(storage.scales.data_ptr())

            source_elem = (row * Int64(self.topk) + route) * Int64(self.width)
            expert = Int32(0)
            if const_expr(self.rotated):
                ids = _view(ids_ptr)
                expert_map = _view(expert_map_ptr)
                raw = Int32(ids[row * Int64(self.topk) + route])
                expert = Int32(-1)
                if raw >= Int32(0) and raw < experts:
                    expert = Int32(expert_map[Int64(raw)])

            values = cute.make_rmem_tensor((4 * slabs,), Float32)
            amax = Float32(0.0)
            nf = Uint32(0)
            for i in cutlass.range_constexpr(slabs):
                col = Int64(i * 1024) + Int64(thread) * Int64(4)
                v0, v1, v2, v3 = self._load_quad(fc2_addr, fc2, svh, source_elem, expert, col, lane, local_experts)
                nf = (
                    nf
                    | _is_nonfinite_f32(v0)
                    | _is_nonfinite_f32(v1)
                    | _is_nonfinite_f32(v2)
                    | _is_nonfinite_f32(v3)
                )
                values[4 * i] = v0
                values[4 * i + 1] = v1
                values[4 * i + 2] = v2
                values[4 * i + 3] = v3
                amax = cutlass.max(amax, cute.math.abs(v0))
                amax = cutlass.max(amax, cute.math.abs(v1))
                amax = cutlass.max(amax, cute.math.abs(v2))
                amax = cutlass.max(amax, cute.math.abs(v3))
            for shift in cutlass.range_constexpr(5):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
            if lane == Int32(0):
                maxima[warp] = amax
            cute.arch.sync_threads()
            for w in cutlass.range_constexpr(8):
                amax = cutlass.max(amax, Float32(maxima[w]))
            bits, inverse = row_scale(amax)
            nf = (
                nf
                | _is_nonfinite_f32(amax)
                | _is_nonfinite_f32_bits(bits)
                | _is_nonfinite_f32(inverse)
            )
            dst_row = out_addr + pair * Int64(self.stride)
            if thread == Int32(0):
                st_global_v4_u32(
                    dst_row + Int64(self.width // 2 + self.width // 16),
                    bits, Uint32(0), Uint32(0), Uint32(0),
                )
            if const_expr(self.nvfp4r_full_smem):
                for i in cutlass.range_constexpr(slabs):
                    local_col = Int64(i * 1024) + Int64(thread) * Int64(4)
                    s0 = values[4 * i] * inverse
                    s1 = values[4 * i + 1] * inverse
                    s2 = values[4 * i + 2] * inverse
                    s3 = values[4 * i + 3] * inverse
                    packed16, code = _quantize_quad_nvfp4(s0, s1, s2, s3)
                    nf = (
                        nf
                        | _is_nonfinite_f32(s0)
                        | _is_nonfinite_f32(s1)
                        | _is_nonfinite_f32(s2)
                        | _is_nonfinite_f32(s3)
                        | _is_nonfinite_e4m3_code(code)
                    )
                    st_shared_u16(codes_smem + Int32(local_col >> Int64(1)), packed16)
                    if (lane & Int32(3)) == Int32(0):
                        st_shared_u8(scales_smem + Int32(local_col >> Int64(4)), Uint8(code))
                cute.arch.sync_threads()
                code_v4s = (self.width // 2) // 16
                scale_v4s = (self.width // 16) // 16
                if const_expr(code_v4s == 256):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + Int64(off), q0, q1, q2, q3)
                    if thread < Int32(scale_v4s):
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + thread * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2) + Int64(thread) * Int64(16), sc0, sc1, sc2, sc3)
                else:
                    if thread < Int32(code_v4s):
                        off = thread * Int32(16)
                        q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                        st_global_v4_u32(dst_row + Int64(off), q0, q1, q2, q3)
                    elif thread < Int32(code_v4s + scale_v4s):
                        si = thread - Int32(code_v4s)
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2) + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
            else:
                for i in cutlass.range_constexpr(slabs):
                    s0 = values[4 * i] * inverse
                    s1 = values[4 * i + 1] * inverse
                    s2 = values[4 * i + 2] * inverse
                    s3 = values[4 * i + 3] * inverse
                    packed16, code = _quantize_quad_nvfp4(s0, s1, s2, s3)
                    nf = (
                        nf
                        | _is_nonfinite_f32(s0)
                        | _is_nonfinite_f32(s1)
                        | _is_nonfinite_f32(s2)
                        | _is_nonfinite_f32(s3)
                        | _is_nonfinite_e4m3_code(code)
                    )
                    st_shared_u16(codes_smem + thread * Int32(2), packed16)
                    if (lane & Int32(3)) == Int32(0):
                        st_shared_u8(scales_smem + (thread >> Int32(2)), Uint8(code))
                    cute.arch.sync_threads()
                    if thread < Int32(32):
                        off = thread * Int32(16)
                        q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                        st_global_v4_u32(dst_row + Int64(i * 512) + Int64(off), q0, q1, q2, q3)
                    elif thread < Int32(36):
                        si = thread - Int32(32)
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2 + i * 64) + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
                    cute.arch.sync_threads()

            fault_mask = _ballot_sync_nz(nf)
            if lane == Int32(0) and fault_mask != Uint32(0):
                _atomic_or_global_u32(nonfinite_addr, Uint32(1))


from cutlass import Uint64
from b12x._lib.intrinsics import create_l2_evict_first_policy, f16x2_to_f32x2
from .kernel import _lane_bit_sign_f32


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    """Exact bit-for-bit unpack of packed bf16x2 (lo, hi) to two float32 values."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xFFFF0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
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
def _ld_global_nc_v2_u32_pred(addr: Int64, pred: Int32, *, loc=None, ip=None):
    """Predicated read-only 64-bit load (safe before griddepcontrol_wait for static svh)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .pred p;
            setp.ne.s32 p, $3, 0;
            @p ld.global.nc.v2.u32 {$0, $1}, [$2];
            @!p mov.b32 $0, 0;
            @!p mov.b32 $1, 0;
        }
        """,
        "=r,=r,l,r",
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
def _ld_global_nc_v2_u32_ef_pred_barrier(
    addr: Int64, pred: Int32, policy: Uint64, *, loc=None, ip=None
):
    """L2 evict-first 64-bit load ordered strictly after griddepcontrol_wait."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p;
            setp.ne.s32 p, $3, 0;
            @p ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {$0, $1}, [$2], $4;
            @!p mov.b32 $0, 0;
            @!p mov.b32 $1, 0;
        }
        """,
        "=r,=r,l,r,l",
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
def _ld_global_nc_v4_u32_barrier(addr: Int64, *, loc=None, ip=None):
    """128-bit load ordered strictly after griddepcontrol_wait (unrotated FP32 fc2)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


def _is_sm121_target() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(torch.cuda.current_device()) == (12, 1)
    )


class ExpertPartialCheckedSM121(ExpertPartialChecked):
    """SM121-gated PDL + vectorized fail-closed ``ExpertPartialChecked``.

    Strictly separated from base ``ExpertPartialChecked`` so SM120 cubins
    (``ergo-rot-partial-chk-*``, ``muse-partial-chk-*``) and non-Ergo SM121
    cubins remain 100% byte-identical. Overlaps launch and static ``svh``
    preloads with the predecessor MoE tail via PDL (``use_pdl=True``), uses
    barrier-ordered 64-bit evict-first ``fc2`` loads strictly after
    ``griddepcontrol_wait()``, exact vectorized BF16/FP16 unpacking, hoisted
    branchless H128 signs, and wide-CTA ``nvfp4r`` row sweeps.
    """

    def __init__(
        self,
        width,
        topk,
        format,
        rotated=True,
        *,
        fc2_dtype="bf16",
        check_nonfinite=True,
        row_warps=None,
        use_pdl=True,
    ):
        super().__init__(
            width,
            topk,
            format,
            rotated=rotated,
            fc2_dtype=fc2_dtype,
            check_nonfinite=check_nonfinite,
        )
        self.use_pdl = bool(use_pdl)
        if row_warps is not None:
            rw = int(row_warps)
            if rw not in (8, 16, 32) or (format == "nvfp4r" and width % (rw * 128) != 0):
                raise ValueError(f"invalid row_warps={rw} for width={width} format={format}")
            self.row_warps = rw
        elif format == "nvfp4r" and self.nvfp4r_full_smem and width >= 4096 and width % 4096 == 0:
            self.row_warps = 32
        elif format == "nvfp4r" and self.nvfp4r_full_smem and width >= 2048 and width % 2048 == 0:
            self.row_warps = 16
        else:
            self.row_warps = 8
        self.row_threads = self.row_warps * 32
        self.row_slab_cols = self.row_warps * 128
        self.row_slabs = width // self.row_slab_cols if format == "nvfp4r" else 0

    def _row_storage_checked(self):
        code_n = self.width // 2 if self.nvfp4r_full_smem else 512
        scale_n = self.width // 16 if self.nvfp4r_full_smem else 64
        maxima_n = self.row_warps

        class Storage:
            pass

        Storage.__annotations__ = {
            "maxima": cute.struct.Align[cute.struct.MemRange[Float32, maxima_n], 16],
            "codes": cute.struct.Align[cute.struct.MemRange[Uint8, code_n], 16],
            "scales": cute.struct.Align[cute.struct.MemRange[Uint8, scale_n], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                 expert_map: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 nonfinite_flag: cute.Pointer,
                 region_rows: Int32, rows: Int32, local_experts: Int32, experts: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_region_rows):
            if const_expr(self.format == "nvfp4r"):
                self.row_kernel_checked_sm121(
                    fc2, svh, ids, expert_map, row_map, out, nonfinite_flag,
                    rows, local_experts, experts, self._row_storage_checked(),
                ).launch(
                    grid=(region_rows * Int32(self.topk), 1, 1),
                    block=(self.row_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self.slab_kernel_checked_sm121(
                    fc2, svh, ids, expert_map, row_map, out, nonfinite_flag,
                    rows, local_experts, experts, self._slab_storage(),
                ).launch(
                    grid=(region_rows * Int32(self.topk * self.grid_z), 1, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def _unpack_and_unrotate_quad(
        self,
        p01: Uint32,
        p23: Uint32,
        sp01: Uint32,
        sp23: Uint32,
        valid_expert: Int32,
        sg0: Float32,
        sg1: Float32,
        sg2: Float32,
        sg3: Float32,
        sg4: Float32,
    ):
        v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if valid_expert != Int32(0):
            if const_expr(self.fc2_dtype == "bf16"):
                f0, f1 = _bf16x2_to_f32x2(p01)
                f2, f3 = _bf16x2_to_f32x2(p23)
            else:
                f0, f1 = f16x2_to_f32x2(p01)
                f2, f3 = f16x2_to_f32x2(p23)
            h0, h1, h2, h3 = self.hadamard._had128_quad_branchless(
                f0, f1, f2, f3, sg0, sg1, sg2, sg3, sg4
            )
            s0, s1 = f16x2_to_f32x2(sp01)
            s2, s3 = f16x2_to_f32x2(sp23)
            v0 = h0 * s0
            v1 = h1 * s1
            v2 = h2 * s2
            v3 = h3 * s3
        return v0, v1, v2, v3

    @cute.kernel
    def slab_kernel_checked_sm121(
        self, fc2_ptr: cute.Pointer, svh_ptr: cute.Pointer, ids_ptr: cute.Pointer,
        expert_map_ptr: cute.Pointer, row_map_ptr: cute.Pointer, out_ptr: cute.Pointer,
        nonfinite_flag_ptr: cute.Pointer,
        rows: Int32, local_experts: Int32, experts: Int32,
        Storage: cutlass.Constexpr,
    ):
        bid = Int64(cute.arch.block_idx()[0])
        tile = bid % Int64(self.grid_z)
        pair = bid // Int64(self.grid_z)
        region = pair // Int64(self.topk)
        route = pair % Int64(self.topk)
        row_map = _view(row_map_ptr)
        row = Int64(row_map[region])
        if row >= Int64(0) and row < Int64(rows):
            thread = Int32(cute.arch.thread_idx()[0])
            warp = thread >> Int32(5)
            lane = thread & Int32(31)

            fc2_addr = Int64(fc2_ptr.toint())
            svh_addr = Int64(svh_ptr.toint())
            out_addr = Int64(out_ptr.toint())
            nonfinite_addr = Int64(nonfinite_flag_ptr.toint())
            expert = Int32(0)
            valid_expert = Int32(0)
            if const_expr(self.rotated):
                ids = _view(ids_ptr)
                expert_map = _view(expert_map_ptr)
                raw = Int32(ids[row * Int64(self.topk) + route])
                expert = Int32(-1)
                if raw >= Int32(0) and raw < experts:
                    expert = Int32(expert_map[Int64(raw)])
                valid_expert = (expert >= Int32(0) and expert < local_experts).to(Int32)

            storage = cutlass.memory.SmemAllocator().allocate(Storage)
            codes_smem = shared_ptr_to_u32(storage.codes.data_ptr())
            scales_smem = shared_ptr_to_u32(storage.scales.data_ptr())
            zps_smem = shared_ptr_to_u32(storage.zps.data_ptr())

            source_elem = (row * Int64(self.topk) + route) * Int64(self.width)
            tile_col0 = tile * Int64(self.tile_cols)

            pre_sp01 = []
            pre_sp23 = []
            if const_expr(self.rotated):
                svh_row_off = Int64(expert) * Int64(self.width)
                for s in cutlass.range_constexpr(self.slabs_per_cta):
                    col = tile_col0 + Int64(s * self.slab_cols) + Int64(thread) * Int64(4)
                    sp01, sp23 = _ld_global_nc_v2_u32_pred(
                        svh_addr + (svh_row_off + col) * Int64(2), valid_expert
                    )
                    pre_sp01.append(sp01)
                    pre_sp23.append(sp23)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            fc2_policy = create_l2_evict_first_policy()
            nf = Uint32(0)
            if const_expr(self.rotated):
                sg0 = _lane_bit_sign_f32(lane, Int32(1))
                sg1 = _lane_bit_sign_f32(lane, Int32(2))
                sg2 = _lane_bit_sign_f32(lane, Int32(4))
                sg3 = _lane_bit_sign_f32(lane, Int32(8))
                sg4 = _lane_bit_sign_f32(lane, Int32(16))
                if const_expr(self.slabs_per_cta == 2):
                    lc0 = Int64(thread) * Int64(4)
                    lc1 = Int64(self.slab_cols) + Int64(thread) * Int64(4)
                    c0 = tile_col0 + lc0
                    c1 = tile_col0 + lc1
                    p01_0, p23_0 = _ld_global_nc_v2_u32_ef_pred_barrier(
                        fc2_addr + (source_elem + c0) * Int64(2), valid_expert, fc2_policy
                    )
                    p01_1, p23_1 = _ld_global_nc_v2_u32_ef_pred_barrier(
                        fc2_addr + (source_elem + c1) * Int64(2), valid_expert, fc2_policy
                    )
                    a0, a1, a2, a3 = self._unpack_and_unrotate_quad(
                        p01_0, p23_0, pre_sp01[0], pre_sp23[0], valid_expert,
                        sg0, sg1, sg2, sg3, sg4,
                    )
                    nf = nf | self._stage_quad_checked(
                        a0, a1, a2, a3, c0, lc0, Int32(0), warp, lane,
                        codes_smem, scales_smem, zps_smem,
                    )
                    b0, b1, b2, b3 = self._unpack_and_unrotate_quad(
                        p01_1, p23_1, pre_sp01[1], pre_sp23[1], valid_expert,
                        sg0, sg1, sg2, sg3, sg4,
                    )
                    nf = nf | self._stage_quad_checked(
                        b0, b1, b2, b3, c1, lc1, Int32(1), warp, lane,
                        codes_smem, scales_smem, zps_smem,
                    )
                else:
                    for s in cutlass.range_constexpr(self.slabs_per_cta):
                        lc = Int64(s * self.slab_cols) + Int64(thread) * Int64(4)
                        col = tile_col0 + lc
                        p01, p23 = _ld_global_nc_v2_u32_ef_pred_barrier(
                            fc2_addr + (source_elem + col) * Int64(2), valid_expert, fc2_policy
                        )
                        v0, v1, v2, v3 = self._unpack_and_unrotate_quad(
                            p01, p23, pre_sp01[s], pre_sp23[s], valid_expert,
                            sg0, sg1, sg2, sg3, sg4,
                        )
                        nf = nf | self._stage_quad_checked(
                            v0, v1, v2, v3, col, lc, Int32(s), warp, lane,
                            codes_smem, scales_smem, zps_smem,
                        )
            elif const_expr(self.slabs_per_cta == 2):
                lc0 = Int64(thread) * Int64(4)
                lc1 = Int64(self.slab_cols) + Int64(thread) * Int64(4)
                c0 = tile_col0 + lc0
                c1 = tile_col0 + lc1
                u0, u1, u2, u3 = _ld_global_nc_v4_u32_barrier(fc2_addr + (source_elem + c0) * Int64(4))
                w0, w1, w2, w3 = _ld_global_nc_v4_u32_barrier(fc2_addr + (source_elem + c1) * Int64(4))
                nf = nf | self._stage_quad_checked(
                    u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3),
                    c0, lc0, Int32(0), warp, lane, codes_smem, scales_smem, zps_smem,
                )
                nf = nf | self._stage_quad_checked(
                    u32_as_f32(w0), u32_as_f32(w1), u32_as_f32(w2), u32_as_f32(w3),
                    c1, lc1, Int32(1), warp, lane, codes_smem, scales_smem, zps_smem,
                )
            else:
                for s in cutlass.range_constexpr(self.slabs_per_cta):
                    lc = Int64(s * self.slab_cols) + Int64(thread) * Int64(4)
                    col = tile_col0 + lc
                    u0, u1, u2, u3 = _ld_global_nc_v4_u32_barrier(fc2_addr + (source_elem + col) * Int64(4))
                    nf = nf | self._stage_quad_checked(
                        u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3),
                        col, lc, Int32(s), warp, lane, codes_smem, scales_smem, zps_smem,
                    )

            fault_mask = _ballot_sync_nz(nf)
            if lane == Int32(0) and fault_mask != Uint32(0):
                _atomic_or_global_u32(nonfinite_addr, Uint32(1))

            cute.arch.sync_threads()

            dst_row = out_addr + pair * Int64(self.stride)
            if const_expr(self.format == "bf16"):
                code_v4s = (self.tile_cols * 2) // 16
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + tile_col0 * Int64(2) + Int64(off), q0, q1, q2, q3)
            elif const_expr(self.format in INTEGER_FORMATS):
                code_v4s = self.tile_cols // 16
                scale_v4s = (self.tile_cols // 32) // 16
                zp_v4s = (self.tile_cols // 64) // 16
                tile_group0 = tile * Int64(self.tile_cols // 64)
                scale_base = dst_row + Int64(self.width) + tile_group0 * Int64(2)
                zp_base = dst_row + Int64(self.width + self.width // 32) + tile_group0
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + tile_col0 + Int64(off), q0, q1, q2, q3)
                elif thread < Int32(code_v4s + scale_v4s):
                    si = thread - Int32(code_v4s)
                    sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                    st_global_v4_u32(scale_base + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
                elif thread < Int32(code_v4s + scale_v4s + zp_v4s):
                    zi = thread - Int32(code_v4s + scale_v4s)
                    z0, z1, z2, z3 = ld_shared_v4_u32(zps_smem + zi * Int32(16))
                    st_global_v4_u32(zp_base + Int64(zi) * Int64(16), z0, z1, z2, z3)
            elif const_expr(self.format == "fp8"):
                code_v4s = self.tile_cols // 16
                scale_v4s = (self.tile_cols // 32) // 16
                scale_base = dst_row + Int64(self.width) + tile * Int64(self.tile_cols // 32)
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + tile_col0 + Int64(off), q0, q1, q2, q3)
                elif thread < Int32(code_v4s + scale_v4s):
                    si = thread - Int32(code_v4s)
                    sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                    st_global_v4_u32(scale_base + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
            else:  # nvfp4
                code_v4s = (self.tile_cols // 2) // 16
                scale_v4s = (self.tile_cols // 16) // 16
                scale_base = dst_row + Int64(self.width // 2) + tile * Int64(self.tile_cols // 16)
                if thread < Int32(code_v4s):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + (tile_col0 >> Int64(1)) + Int64(off), q0, q1, q2, q3)
                elif thread < Int32(code_v4s + scale_v4s):
                    si = thread - Int32(code_v4s)
                    sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                    st_global_v4_u32(scale_base + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)

    @cute.kernel
    def row_kernel_checked_sm121(
        self, fc2_ptr: cute.Pointer, svh_ptr: cute.Pointer, ids_ptr: cute.Pointer,
        expert_map_ptr: cute.Pointer, row_map_ptr: cute.Pointer, out_ptr: cute.Pointer,
        nonfinite_flag_ptr: cute.Pointer,
        rows: Int32, local_experts: Int32, experts: Int32,
        Storage: cutlass.Constexpr,
    ):
        pair = Int64(cute.arch.block_idx()[0])
        region = pair // Int64(self.topk)
        route = pair % Int64(self.topk)
        row_map = _view(row_map_ptr)
        row = Int64(row_map[region])
        if row >= Int64(0) and row < Int64(rows):
            thread = Int32(cute.arch.thread_idx()[0])
            warp = thread >> Int32(5)
            lane = thread & Int32(31)
            slabs = self.row_slabs
            preload_slabs = slabs if slabs <= 4 else 4

            fc2_addr = Int64(fc2_ptr.toint())
            svh_addr = Int64(svh_ptr.toint())
            out_addr = Int64(out_ptr.toint())
            nonfinite_addr = Int64(nonfinite_flag_ptr.toint())

            storage = cutlass.memory.SmemAllocator().allocate(Storage)
            maxima = storage.maxima.get_tensor(cute.make_layout((self.row_warps,)))
            codes_smem = shared_ptr_to_u32(storage.codes.data_ptr())
            scales_smem = shared_ptr_to_u32(storage.scales.data_ptr())

            source_elem = (row * Int64(self.topk) + route) * Int64(self.width)
            expert = Int32(0)
            valid_expert = Int32(0)
            if const_expr(self.rotated):
                ids = _view(ids_ptr)
                expert_map = _view(expert_map_ptr)
                raw = Int32(ids[row * Int64(self.topk) + route])
                expert = Int32(-1)
                if raw >= Int32(0) and raw < experts:
                    expert = Int32(expert_map[Int64(raw)])
                valid_expert = (expert >= Int32(0) and expert < local_experts).to(Int32)

            pre_sp01 = []
            pre_sp23 = []
            svh_row_off = Int64(expert) * Int64(self.width)
            if const_expr(self.rotated):
                for i in cutlass.range_constexpr(preload_slabs):
                    col = Int64(i * self.row_slab_cols) + Int64(thread) * Int64(4)
                    sp01, sp23 = _ld_global_nc_v2_u32_pred(
                        svh_addr + (svh_row_off + col) * Int64(2), valid_expert
                    )
                    pre_sp01.append(sp01)
                    pre_sp23.append(sp23)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            fc2_policy = create_l2_evict_first_policy()
            values = cute.make_rmem_tensor((4 * slabs,), Float32)
            amax = Float32(0.0)
            nf = Uint32(0)
            if const_expr(self.rotated):
                sg0 = _lane_bit_sign_f32(lane, Int32(1))
                sg1 = _lane_bit_sign_f32(lane, Int32(2))
                sg2 = _lane_bit_sign_f32(lane, Int32(4))
                sg3 = _lane_bit_sign_f32(lane, Int32(8))
                sg4 = _lane_bit_sign_f32(lane, Int32(16))
                if const_expr(slabs <= 4):
                    p01s = []
                    p23s = []
                    for i in cutlass.range_constexpr(slabs):
                        col = Int64(i * self.row_slab_cols) + Int64(thread) * Int64(4)
                        p01, p23 = _ld_global_nc_v2_u32_ef_pred_barrier(
                            fc2_addr + (source_elem + col) * Int64(2), valid_expert, fc2_policy
                        )
                        p01s.append(p01)
                        p23s.append(p23)
                    for i in cutlass.range_constexpr(slabs):
                        v0, v1, v2, v3 = self._unpack_and_unrotate_quad(
                            p01s[i], p23s[i], pre_sp01[i], pre_sp23[i], valid_expert,
                            sg0, sg1, sg2, sg3, sg4,
                        )
                        nf = (
                            nf
                            | _is_nonfinite_f32(v0)
                            | _is_nonfinite_f32(v1)
                            | _is_nonfinite_f32(v2)
                            | _is_nonfinite_f32(v3)
                        )
                        values[4 * i] = v0
                        values[4 * i + 1] = v1
                        values[4 * i + 2] = v2
                        values[4 * i + 3] = v3
                        amax = cutlass.max(amax, cute.math.abs(v0))
                        amax = cutlass.max(amax, cute.math.abs(v1))
                        amax = cutlass.max(amax, cute.math.abs(v2))
                        amax = cutlass.max(amax, cute.math.abs(v3))
                else:
                    for i in cutlass.range_constexpr(slabs):
                        col = Int64(i * self.row_slab_cols) + Int64(thread) * Int64(4)
                        p01, p23 = _ld_global_nc_v2_u32_ef_pred_barrier(
                            fc2_addr + (source_elem + col) * Int64(2), valid_expert, fc2_policy
                        )
                        if const_expr(i < preload_slabs):
                            sp01, sp23 = pre_sp01[i], pre_sp23[i]
                        else:
                            sp01, sp23 = _ld_global_nc_v2_u32_pred(
                                svh_addr + (svh_row_off + col) * Int64(2), valid_expert
                            )
                        v0, v1, v2, v3 = self._unpack_and_unrotate_quad(
                            p01, p23, sp01, sp23, valid_expert,
                            sg0, sg1, sg2, sg3, sg4,
                        )
                        nf = (
                            nf
                            | _is_nonfinite_f32(v0)
                            | _is_nonfinite_f32(v1)
                            | _is_nonfinite_f32(v2)
                            | _is_nonfinite_f32(v3)
                        )
                        values[4 * i] = v0
                        values[4 * i + 1] = v1
                        values[4 * i + 2] = v2
                        values[4 * i + 3] = v3
                        amax = cutlass.max(amax, cute.math.abs(v0))
                        amax = cutlass.max(amax, cute.math.abs(v1))
                        amax = cutlass.max(amax, cute.math.abs(v2))
                        amax = cutlass.max(amax, cute.math.abs(v3))
            else:
                for i in cutlass.range_constexpr(slabs):
                    col = Int64(i * self.row_slab_cols) + Int64(thread) * Int64(4)
                    u0, u1, u2, u3 = _ld_global_nc_v4_u32_barrier(fc2_addr + (source_elem + col) * Int64(4))
                    v0, v1, v2, v3 = u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3)
                    nf = (
                        nf
                        | _is_nonfinite_f32(v0)
                        | _is_nonfinite_f32(v1)
                        | _is_nonfinite_f32(v2)
                        | _is_nonfinite_f32(v3)
                    )
                    values[4 * i] = v0
                    values[4 * i + 1] = v1
                    values[4 * i + 2] = v2
                    values[4 * i + 3] = v3
                    amax = cutlass.max(amax, cute.math.abs(v0))
                    amax = cutlass.max(amax, cute.math.abs(v1))
                    amax = cutlass.max(amax, cute.math.abs(v2))
                    amax = cutlass.max(amax, cute.math.abs(v3))

            for shift in cutlass.range_constexpr(5):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
            if lane == Int32(0):
                maxima[warp] = amax
            cute.arch.sync_threads()
            amax = Float32(maxima[lane & Int32(self.row_warps - 1)])
            for shift in cutlass.range_constexpr(self.row_warps.bit_length() - 1):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
            bits, inverse = row_scale(amax)
            nf = (
                nf
                | _is_nonfinite_f32(amax)
                | _is_nonfinite_f32_bits(bits)
                | _is_nonfinite_f32(inverse)
            )
            dst_row = out_addr + pair * Int64(self.stride)
            if thread == Int32(0):
                st_global_v4_u32(
                    dst_row + Int64(self.width // 2 + self.width // 16),
                    bits, Uint32(0), Uint32(0), Uint32(0),
                )
            if const_expr(self.nvfp4r_full_smem):
                for i in cutlass.range_constexpr(slabs):
                    local_col = Int64(i * self.row_slab_cols) + Int64(thread) * Int64(4)
                    s0 = values[4 * i] * inverse
                    s1 = values[4 * i + 1] * inverse
                    s2 = values[4 * i + 2] * inverse
                    s3 = values[4 * i + 3] * inverse
                    packed16, code = _quantize_quad_nvfp4(s0, s1, s2, s3)
                    nf = (
                        nf
                        | _is_nonfinite_f32(s0)
                        | _is_nonfinite_f32(s1)
                        | _is_nonfinite_f32(s2)
                        | _is_nonfinite_f32(s3)
                        | _is_nonfinite_e4m3_code(code)
                    )
                    st_shared_u16(codes_smem + Int32(local_col >> Int64(1)), packed16)
                    if (lane & Int32(3)) == Int32(0):
                        st_shared_u8(scales_smem + Int32(local_col >> Int64(4)), Uint8(code))
                cute.arch.sync_threads()
                code_v4s = (self.width // 2) // 16
                scale_v4s = (self.width // 16) // 16
                if const_expr(self.row_threads >= code_v4s + scale_v4s):
                    if thread < Int32(code_v4s):
                        off = thread * Int32(16)
                        q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                        st_global_v4_u32(dst_row + Int64(off), q0, q1, q2, q3)
                    elif thread < Int32(code_v4s + scale_v4s):
                        si = thread - Int32(code_v4s)
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2) + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
                elif const_expr(code_v4s == 256):
                    off = thread * Int32(16)
                    q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                    st_global_v4_u32(dst_row + Int64(off), q0, q1, q2, q3)
                    if thread < Int32(scale_v4s):
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + thread * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2) + Int64(thread) * Int64(16), sc0, sc1, sc2, sc3)
                else:
                    if thread < Int32(code_v4s):
                        off = thread * Int32(16)
                        q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                        st_global_v4_u32(dst_row + Int64(off), q0, q1, q2, q3)
                    elif thread < Int32(code_v4s + scale_v4s):
                        si = thread - Int32(code_v4s)
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2) + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
            else:
                for i in cutlass.range_constexpr(slabs):
                    s0 = values[4 * i] * inverse
                    s1 = values[4 * i + 1] * inverse
                    s2 = values[4 * i + 2] * inverse
                    s3 = values[4 * i + 3] * inverse
                    packed16, code = _quantize_quad_nvfp4(s0, s1, s2, s3)
                    nf = (
                        nf
                        | _is_nonfinite_f32(s0)
                        | _is_nonfinite_f32(s1)
                        | _is_nonfinite_f32(s2)
                        | _is_nonfinite_f32(s3)
                        | _is_nonfinite_e4m3_code(code)
                    )
                    st_shared_u16(codes_smem + thread * Int32(2), packed16)
                    if (lane & Int32(3)) == Int32(0):
                        st_shared_u8(scales_smem + (thread >> Int32(2)), Uint8(code))
                    cute.arch.sync_threads()
                    if thread < Int32(32):
                        off = thread * Int32(16)
                        q0, q1, q2, q3 = ld_shared_v4_u32(codes_smem + off)
                        st_global_v4_u32(dst_row + Int64(i * 512) + Int64(off), q0, q1, q2, q3)
                    elif thread < Int32(36):
                        si = thread - Int32(32)
                        sc0, sc1, sc2, sc3 = ld_shared_v4_u32(scales_smem + si * Int32(16))
                        st_global_v4_u32(dst_row + Int64(self.width // 2 + i * 64) + Int64(si) * Int64(16), sc0, sc1, sc2, sc3)
                    cute.arch.sync_threads()

            fault_mask = _ballot_sync_nz(nf)
            if lane == Int32(0) and fault_mask != Uint32(0):
                _atomic_or_global_u32(nonfinite_addr, Uint32(1))


def compile_expert_partial_aot(
    *, width=4096, topk=8, format, rotated=True, fc2_dtype="fp16", check_nonfinite=False,
):
    stride = partial_row_bytes(width, format)
    if topk <= 0:
        raise ValueError("expert partials require positive topk")
    fc2_dtype = str(fc2_dtype).strip().lower()
    if fc2_dtype not in ("fp16", "bf16"):
        raise ValueError(f"unsupported expert partial fc2_dtype {fc2_dtype!r}")
    if fc2_dtype == "bf16" and not rotated:
        raise ValueError("fc2_dtype='bf16' requires rotated=True")
    if type(check_nonfinite) is not bool:
        raise ValueError("check_nonfinite must be a bool")
    if check_nonfinite and rotated and fc2_dtype == "bf16" and _is_sm121_target():
        op = ExpertPartialCheckedSM121(
            width, topk, format, rotated, fc2_dtype=fc2_dtype, check_nonfinite=True
        )
    elif check_nonfinite:
        op = ExpertPartialChecked(
            width, topk, format, rotated, fc2_dtype=fc2_dtype, check_nonfinite=True
        )
    else:
        op = ExpertPartial(
            width, topk, format, rotated, fc2_dtype=fc2_dtype, check_nonfinite=False
        )

    def _validate_scalars(scalars):
        region_rows = int(scalars[0])
        if region_rows > op.max_region_rows:
            raise ValueError(
                f"expert_partial_{format}: grid.x overflow "
                f"(region_rows={region_rows} * topk={topk} * grid_z={op.grid_z} >= 2^31)"
            )

    fc2_torch_dtype = (
        (torch.bfloat16 if fc2_dtype == "bf16" else torch.float16)
        if rotated
        else torch.float32
    )
    operands = (
        Operand("fc2", fc2_torch_dtype, f"[rows,{topk},{width}]"),
        Operand("svh", torch.float16, f"[local_experts,{width}]"),
        Operand("ids", torch.int32, f"[rows,{topk}]", align=4),
        Operand("expert_map", torch.int32, "[experts]", align=4),
        Operand("row_map", torch.uint32, "[region_rows]", align=4),
        Operand("out", torch.bfloat16 if format == "bf16" else torch.uint8,
                f"[region_rows,{topk},{width if format == 'bf16' else stride}]", "out"),
    )
    key = (width, topk, format, rotated)
    geometry = dict(width=width, topk=topk, format=format, rotated=rotated, row_bytes=stride)
    if fc2_dtype != "fp16":
        key = (*key, ("fc2_dtype", fc2_dtype))
        geometry["fc2_dtype"] = fc2_dtype
    if check_nonfinite:
        operands = (*operands, Operand("nonfinite_flag", torch.uint32, "[1]", "inout", align=4))
        key = (*key, ("check_nonfinite", True))
        geometry["check_nonfinite"] = True
        geometry["max_region_rows"] = op.max_region_rows

    return compile_program(op, name=f"expert_partial_{format}",
        operands=operands,
        scalars=tuple(Scalar(n) for n in ("region_rows", "rows", "local_experts", "experts")),
        key=key,
        geometry=geometry,
        validate_scalars=_validate_scalars)
