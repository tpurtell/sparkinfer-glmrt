"""INT8 tensor-core helpers for the warp-specialized mixed-Trellis A8 prototype.

EXL3 MCG and MUL1 decode yield FP16 values on fixed grids bounded by |w| <= 3.9492
(MCG) and |w| <= 3.4531 (MUL1), so ``round(32 w)`` fits int8 without clipping
(relative weight MSE 5e-5 for MCG and 8e-5 for MUL1, against 7e-4
for an E4M3 requantization). Activations are quantized per (row, 128-wide K
block) after the H128 rotation, where they are close to Gaussian.

K order inside each 32-wide K step follows the FP16 B-fragment lanes: MMA
position 4t + j (and 16 + 4t + j) holds physical k = (2t, 2t+1, 2t+8, 2t+9)[j]
(+16), so a decoded m16n8k16 B fragment pair packs into an m16n8k32 int8
fragment without shuffles; the producer writes activations in that order.
"""

from __future__ import annotations

from typing import Tuple

from cutlass import Float32, Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

# Float32 bit pattern 0x4B400000 = 12582912.0 = 1.5 * 2^23: an int32 accumulator
# initialised to this word holds 12582912 + acc in float32 bits for |acc| < 2^22.
A8_MAGIC_BITS = 0x4B400000
A8_MAGIC_F32 = 12582912.0
A8_W_SCALE = 32.0


def _asm(ret, args, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        ret, args, text, constraints,
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def imma_m16n8k32_s8(
    c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`` (accumulators as u32 bits)."""
    result = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        loc=loc, ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def f16x2_pair_to_s8x4(lo, hi, *, loc=None, ip=None) -> Uint32:
    """Two f16x2 words (k 2t,2t+1 and 2t+8,2t+9) -> int8x4 of round(32 w):
    fma(w, 32, 1536) lands the integer in the low mantissa byte."""
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 m, c, x, y;\n"
            "mov.b32 m, 0x50005000;\n"  # (32.0, 32.0)
            "mov.b32 c, 0x66006600;\n"  # (1536.0, 1536.0)
            "fma.rn.f16x2 x, $1, m, c;\n"
            "fma.rn.f16x2 y, $2, m, c;\n"
            "prmt.b32 $0, x, y, 0x6420; }",
            "=r,r,r",
            loc=loc, ip=ip,
        )
    )


@dsl_user_op
def f32x4_to_s8x4(v0, v1, v2, v3, inv, *, loc=None, ip=None) -> Uint32:
    """int8x4 of round(v * inv) for |v * inv| <= 127 (magic-add rounding)."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip) for x in (v0, v1, v2, v3, inv)],
            "{ .reg .f32 a, b, c, d; .reg .b32 m, p, q;\n"
            "mov.b32 m, 0x4B400000;\n"
            "fma.rn.f32 a, $1, $5, m;\n"
            "fma.rn.f32 b, $2, $5, m;\n"
            "fma.rn.f32 c, $3, $5, m;\n"
            "fma.rn.f32 d, $4, $5, m;\n"
            "prmt.b32 p, a, b, 0x0040;\n"
            "prmt.b32 q, c, d, 0x0040;\n"
            "prmt.b32 $0, p, q, 0x5410; }",
            "=r,f,f,f,f,f",
            loc=loc, ip=ip,
        )
    )


@dsl_user_op
def prmt_b32(a, b, sel: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            f"prmt.b32 $0, $1, $2, {int(sel):#x};",
            "=r,r,r",
            loc=loc, ip=ip,
        )
    )


@dsl_user_op
def a8_rescale(acc, bits, scale, *, loc=None, ip=None) -> Float32:
    """acc + (float(bits) - 12582912) * scale for a magic-initialised int32 block sum."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(acc).ir_value(loc=loc, ip=ip), Uint32(bits).ir_value(loc=loc, ip=ip),
             Float32(scale).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 t; mov.b32 t, $2;\n"
            "sub.rn.f32 t, t, 0f4B400000;\n"
            "fma.rn.f32 $0, t, $3, $1; }",
            "=f,f,r,f",
            loc=loc, ip=ip,
        )
    )


@dsl_user_op
def st_shared_v2_u32_a8(addr, a, b, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(a).ir_value(loc=loc, ip=ip),
         Uint32(b).ir_value(loc=loc, ip=ip)],
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def dp4a_s8_ones(u, acc, *, loc=None, ip=None) -> Int32:
    """Exact signed sum of 4 int8 bytes in ``u`` added to ``acc`` (1 SASS IDP instruction)."""
    return Int32(
        _asm(
            T.i32(),
            [Uint32(u).ir_value(loc=loc, ip=ip), Int32(acc).ir_value(loc=loc, ip=ip)],
            "dp4a.s32.s32 $0, $1, 0x01010101, $2;",
            "=r,r,r",
            loc=loc, ip=ip,
        )
    )


@dsl_user_op
def a8_inv127(amax, *, loc=None, ip=None) -> Float32:
    """``127 / amax if amax > 0 else 0`` with IEEE rounding and no branch or
    checked division: an approximate reciprocal, times 127, one FMA correction,
    with ``amax`` scaled by 2**64 or 2**-64 when it lies outside
    [2**-100, 2**100]. Bit-equal to ``div.rn`` for every non-negative float,
    zero, subnormals, infinity and NaN included (all 2**31 patterns compared
    on GB10)."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 s, a, r, q, e; .reg .b32 b; .reg .pred lo, hi, ok;\n"
            "mov.b32 b, $1;\n"
            "setp.lt.u32 lo, b, 226492416;\n"
            "setp.gt.u32 hi, b, 1904214016;\n"
            "selp.f32 s, 0f1F800000, 0f3F800000, hi;\n"
            "selp.f32 s, 0f5F800000, s, lo;\n"
            "mul.rn.f32 a, s, $1;\n"
            "div.approx.f32 r, 0f3F800000, a;\n"
            "mul.rn.f32 q, r, 0f42FE0000;\n"
            "neg.f32 e, q;\n"
            "fma.rn.f32 e, e, a, 0f42FE0000;\n"
            "fma.rn.f32 q, e, r, q;\n"
            "mul.rn.f32 q, s, q;\n"
            "add.s32 b, b, -1;\n"
            "setp.lt.u32 ok, b, 2139095039;\n"
            "selp.f32 $0, q, 0f00000000, ok; }",
            "=f,f",
            loc=loc, ip=ip,
        )
    )
