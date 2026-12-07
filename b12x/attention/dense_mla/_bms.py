"""Fast PTX/CuTe primitives for dense MLA ``sealkv_i4`` block-mean folding."""

from __future__ import annotations

from typing import Tuple

import cutlass.cute as cute
from cutlass import Float32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def sealkv_i4x8_to_f32x8(
    word: Uint32, scale: Float32, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    """Unpack 8 packed two's-complement ``sealkv_i4`` nibbles (4 B) to 8 exact FP32 means.

    Each nibble ``q in [-7..+7]`` is bias-flipped with ``^ 8`` into ``[1..15]``,
    widened via ``prmt`` under ``2^23`` (``0x4B000000``), debiased by ``2^23 + 8``
    (``0x4B000008``), and scaled in FP32. Low nibble is the even channel, high
    nibble is the odd channel.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 w, xlo, xhi, m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            xor.b32 w, $8, 0x88888888;
            and.b32 xlo, w, 0x0F0F0F0F;
            shr.b32 xhi, w, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, xlo, m, 0x7440;
            prmt.b32 u1, xhi, m, 0x7440;
            prmt.b32 u2, xlo, m, 0x7441;
            prmt.b32 u3, xhi, m, 0x7441;
            prmt.b32 u4, xlo, m, 0x7442;
            prmt.b32 u5, xhi, m, 0x7442;
            prmt.b32 u6, xlo, m, 0x7443;
            prmt.b32 u7, xhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, 0f4B000008;
            sub.f32 f1, f1, 0f4B000008;
            sub.f32 f2, f2, 0f4B000008;
            sub.f32 f3, f3, 0f4B000008;
            sub.f32 f4, f4, 0f4B000008;
            sub.f32 f5, f5, 0f4B000008;
            sub.f32 f6, f6, 0f4B000008;
            sub.f32 f7, f7, 0f4B000008;
            mul.rn.f32 $0, f0, $9;
            mul.rn.f32 $1, f1, $9;
            mul.rn.f32 $2, f2, $9;
            mul.rn.f32 $3, f3, $9;
            mul.rn.f32 $4, f4, $9;
            mul.rn.f32 $5, f5, $9;
            mul.rn.f32 $6, f6, $9;
            mul.rn.f32 $7, f7, $9;
        }
        """,
        "=f,=f,=f,=f,=f,=f,=f,=f,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def u4x8_asym_fma_to_bf16x2x4(
    word: Uint32,
    scale: Float32,
    zp: Uint32,
    m0: Float32,
    m1: Float32,
    m2: Float32,
    m3: Float32,
    m4: Float32,
    m5: Float32,
    m6: Float32,
    m7: Float32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``prmt``-widen 8 packed ``u4`` residuals with fused ``fma((code - zp), scale, mu)`` to 4 ``bf16x2``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Uint32(zp).ir_value(loc=loc, ip=ip),
            Float32(m0).ir_value(loc=loc, ip=ip),
            Float32(m1).ir_value(loc=loc, ip=ip),
            Float32(m2).ir_value(loc=loc, ip=ip),
            Float32(m3).ir_value(loc=loc, ip=ip),
            Float32(m4).ir_value(loc=loc, ip=ip),
            Float32(m5).ir_value(loc=loc, ip=ip),
            Float32(m6).ir_value(loc=loc, ip=ip),
            Float32(m7).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, m, mz, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, fmz;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;
            or.b32 mz, m, $6;
            mov.b32 fmz, mz;
            prmt.b32 u0, xlo, m, 0x7440;
            prmt.b32 u1, xhi, m, 0x7440;
            prmt.b32 u2, xlo, m, 0x7441;
            prmt.b32 u3, xhi, m, 0x7441;
            prmt.b32 u4, xlo, m, 0x7442;
            prmt.b32 u5, xhi, m, 0x7442;
            prmt.b32 u6, xlo, m, 0x7443;
            prmt.b32 u7, xhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, fmz;
            sub.f32 f1, f1, fmz;
            sub.f32 f2, f2, fmz;
            sub.f32 f3, f3, fmz;
            sub.f32 f4, f4, fmz;
            sub.f32 f5, f5, fmz;
            sub.f32 f6, f6, fmz;
            sub.f32 f7, f7, fmz;
            fma.rn.f32 f0, f0, $5, $7;
            fma.rn.f32 f1, f1, $5, $8;
            fma.rn.f32 f2, f2, $5, $9;
            fma.rn.f32 f3, f3, $5, $10;
            fma.rn.f32 f4, f4, $5, $11;
            fma.rn.f32 f5, f5, $5, $12;
            fma.rn.f32 f6, f6, $5, $13;
            fma.rn.f32 f7, f7, $5, $14;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f,r,f,f,f,f,f,f,f,f",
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


@cute.jit
def u4x16_asym_fma_to_bf16x2x8(
    lo: Uint32, hi: Uint32, scale: Float32, zp: Uint32, mu
):
    """Fused 16-nibble residual unpack + block-mean addition into 8 ``bf16x2`` words."""
    b0, b1, b2, b3 = u4x8_asym_fma_to_bf16x2x4(
        lo, scale, zp,
        mu[0], mu[1], mu[2], mu[3], mu[4], mu[5], mu[6], mu[7],
    )
    b4, b5, b6, b7 = u4x8_asym_fma_to_bf16x2x4(
        hi, scale, zp,
        mu[8], mu[9], mu[10], mu[11], mu[12], mu[13], mu[14], mu[15],
    )
    return b0, b1, b2, b3, b4, b5, b6, b7


@dsl_user_op
def bf16x2_add(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    """Packed ``add.rn.bf16x2``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
            ],
            "add.rn.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sealkv_i4x2_scaled_to_bf16x2_dup(
    byte: Uint32, scale: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Decode one ``sealkv_i4`` header byte with FP32 scale to duplicated ``bf16x2(mu_lo)`` and ``bf16x2(mu_hi)``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(byte).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 b, lo, hi, u0, u1;
            .reg .f32 f0, f1;
            xor.b32 b, $2, 0x88;
            and.b32 lo, b, 0x0F;
            shr.b32 hi, b, 4;
            and.b32 hi, hi, 0x0F;
            or.b32 u0, lo, 0x4B000000;
            or.b32 u1, hi, 0x4B000000;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            sub.f32 f0, f0, 0f4B000008;
            sub.f32 f1, f1, 0f4B000008;
            mul.rn.f32 f0, f0, $3;
            mul.rn.f32 f1, f1, $3;
            cvt.rn.bf16x2.f32 $0, f0, f0;
            cvt.rn.bf16x2.f32 $1, f1, f1;
        }
        """,
        "=r,=r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


__all__ = [
    "bf16x2_add",
    "sealkv_i4x2_scaled_to_bf16x2_dup",
    "sealkv_i4x8_to_f32x8",
    "u4x16_asym_fma_to_bf16x2x8",
    "u4x8_asym_fma_to_bf16x2x4",
]
