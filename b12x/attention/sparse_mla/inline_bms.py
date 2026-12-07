"""Inline sealkv_i4 operands for the score-order sparse K1 tensor-core reader."""

from typing import Tuple

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import byte_perm, ld_global_nc_v4_u32
from b12x.attention._shared import kv_int_quant as k1


_HEADER = k1.sealkv_i4_plane_layout(1, 512)
BMS_HEADER_BYTES = _HEADER.header_bytes
BMS_HEADER_SCALE_OFFSET = _HEADER.scales_offset


@dsl_user_op
def _neg_128_zp_bf16x2(zp: Uint32, *, loc=None, ip=None) -> Uint32:
    """Pack ``bf16x2(-(128 + zp), -(128 + zp))`` for exact ``u4 -> bf16(q - zp)``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(zp).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 t;
                shl.b32 t, $1, 16;
                or.b32 t, t, $1;
                or.b32 $0, t, 0xC300C300;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u4x8_asym_bf16x2_fma_mu(
    word: Uint32,
    neg_mz_bf16x2: Uint32,
    s_bf16x2: Uint32,
    mu_word: Uint32,
    ms_bf16x2: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Branchless ``bf16x2`` unpack of 8 residual ``u4`` codes + 8 ``sealkv_i4`` mean nibbles.

    Computes ``fma.rn.bf16x2(q_mu, ms, mul.rn.bf16x2(q - zp, s))``.
    On open pages (``s_bf16x2 = bf16x2(1.0)``, ``ms_bf16x2 = bf16x2(+0.0)``),
    every integer ``q - zp in [-15..+15]`` (with ``+0.0``) passes through
    bit-for-bit identical to K1's ``_u4x8_sub_fmz_to_bf16x2x4``.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(neg_mz_bf16x2).ir_value(loc=loc, ip=ip),
            Uint32(s_bf16x2).ir_value(loc=loc, ip=ip),
            Uint32(mu_word).ir_value(loc=loc, ip=ip),
            Uint32(ms_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xhi, mx, mhi, neg136;
            .reg .b32 r0, r1, r2, r3, m0, m1, m2, m3;
            shr.b32 xhi, $4, 4;
            prmt.b32 r0, $4, xhi, 0x0400;
            prmt.b32 r1, $4, xhi, 0x0501;
            prmt.b32 r2, $4, xhi, 0x0602;
            prmt.b32 r3, $4, xhi, 0x0703;
            lop3.b32 r0, r0, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r1, r1, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r2, r2, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r3, r3, 0x000F000F, 0x43004300, 0xEA;
            add.rn.bf16x2 r0, r0, $5;
            add.rn.bf16x2 r1, r1, $5;
            add.rn.bf16x2 r2, r2, $5;
            add.rn.bf16x2 r3, r3, $5;
            mul.rn.bf16x2 r0, r0, $6;
            mul.rn.bf16x2 r1, r1, $6;
            mul.rn.bf16x2 r2, r2, $6;
            mul.rn.bf16x2 r3, r3, $6;
            xor.b32 mx, $7, 0x88888888;
            shr.b32 mhi, mx, 4;
            prmt.b32 m0, mx, mhi, 0x0400;
            prmt.b32 m1, mx, mhi, 0x0501;
            prmt.b32 m2, mx, mhi, 0x0602;
            prmt.b32 m3, mx, mhi, 0x0703;
            lop3.b32 m0, m0, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 m1, m1, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 m2, m2, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 m3, m3, 0x000F000F, 0x43004300, 0xEA;
            mov.b32 neg136, 0xC308C308;
            add.rn.bf16x2 m0, m0, neg136;
            add.rn.bf16x2 m1, m1, neg136;
            add.rn.bf16x2 m2, m2, neg136;
            add.rn.bf16x2 m3, m3, neg136;
            fma.rn.bf16x2 $0, m0, $8, r0;
            fma.rn.bf16x2 $1, m1, $8, r1;
            fma.rn.bf16x2 $2, m2, $8, r2;
            fma.rn.bf16x2 $3, m3, $8, r3;
        }
        """,
        "=r,=r,=r,=r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def u4x16_asym_bf16x2_fma_mu(
    w0: Uint32,
    w1: Uint32,
    zp: Uint32,
    s_bf16x2: Uint32,
    mu0: Uint32,
    mu1: Uint32,
    ms_bf16x2: Uint32,
):
    """Widen 16 packed ``u4`` residual codes + 16 ``sealkv_i4`` mean nibbles into 8 ``bf16x2`` words."""
    neg_mz = _neg_128_zp_bf16x2(zp)
    p0, p1, p2, p3 = u4x8_asym_bf16x2_fma_mu(w0, neg_mz, s_bf16x2, mu0, ms_bf16x2)
    p4, p5, p6, p7 = u4x8_asym_bf16x2_fma_mu(w1, neg_mz, s_bf16x2, mu1, ms_bf16x2)
    return p0, p1, p2, p3, p4, p5, p6, p7


@dsl_user_op
def u4x4_cand_asym_f32_fma_mu(
    code: Uint32,
    s0: Float32, s1: Float32, s2: Float32, s3: Float32,
    c0: Float32, c1: Float32, c2: Float32, c3: Float32,
    mu_code: Uint32,
    ms0: Float32, ms1: Float32, ms2: Float32, ms3: Float32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32]:
    """Four candidates' ``u4`` residual codes + biased ``sealkv_i4`` mean codes -> two ``bf16x2`` words.

    ``mu_code`` holds four bytes ``(q_mu_j ^ 8) in [0..15]``. Computes exact
    FP32 ``fma.rn.f32(q_mu, ms, (q - zp) * s)`` before rounding to BF16,
    preserving full FP16 scale mantissa precision (including repeated single-token
    rows) with zero branches and zero integer-to-float conversions. When
    ``ms_j == +0.0`` (open page or masked slot), returns K1's exact residual
    BF16 bits untouched.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(code).ir_value(loc=loc, ip=ip),
            Float32(s0).ir_value(loc=loc, ip=ip),
            Float32(s1).ir_value(loc=loc, ip=ip),
            Float32(s2).ir_value(loc=loc, ip=ip),
            Float32(s3).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
            Uint32(mu_code).ir_value(loc=loc, ip=ip),
            Float32(ms0).ir_value(loc=loc, ip=ip),
            Float32(ms1).ir_value(loc=loc, ip=ip),
            Float32(ms2).ir_value(loc=loc, ip=ip),
            Float32(ms3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3, v0, v1, v2, v3;
            .reg .f32 f0, f1, f2, f3, q0, q1, q2, q3;
            mov.b32 m, 0x43000000;
            prmt.b32 u0, $2, m, 0x7044;
            prmt.b32 u1, $2, m, 0x7144;
            prmt.b32 u2, $2, m, 0x7244;
            prmt.b32 u3, $2, m, 0x7344;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            fma.rn.f32 f0, f0, $3, $7;
            fma.rn.f32 f1, f1, $4, $8;
            fma.rn.f32 f2, f2, $5, $9;
            fma.rn.f32 f3, f3, $6, $10;
            prmt.b32 v0, $11, m, 0x7044;
            prmt.b32 v1, $11, m, 0x7144;
            prmt.b32 v2, $11, m, 0x7244;
            prmt.b32 v3, $11, m, 0x7344;
            mov.b32 q0, v0;
            mov.b32 q1, v1;
            mov.b32 q2, v2;
            mov.b32 q3, v3;
            add.f32 q0, q0, 0fC3080000;
            add.f32 q1, q1, 0fC3080000;
            add.f32 q2, q2, 0fC3080000;
            add.f32 q3, q3, 0fC3080000;
            fma.rn.f32 f0, q0, $12, f0;
            fma.rn.f32 f1, q1, $13, f1;
            fma.rn.f32 f2, q2, $14, f2;
            fma.rn.f32 f3, q3, $15, f3;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f,f,f,f,f,f,f,f,r,f,f,f,f",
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


@cute.jit
def header_for_slot(base: Int64, stride: Int64, slot: Int32, record_bytes: cutlass.Constexpr):
    header = Int64(0)
    scale = Float32(0)
    if slot >= 0:
        header = k1.slot_to_bms_header_ptr(
            base, Int64(slot), Int64(64), stride, Int64(64 * record_bytes), Int64(_HEADER.header_bytes))
        scale = k1.cvt_f16_bits_to_f32(k1.ld_global_nc_u16(header + Int64(_HEADER.scales_offset)))
    return header, scale


@cute.jit
def pv_header_words(base: Int64, stride: Int64, slot: Int32, warp: Int32, half: Int32,
                    record_bytes: cutlass.Constexpr):
    """Two lanes share a candidate; each issues one aligned 16-byte vector load and
    exchanges two words across the half-warp so each lane supplies four V column pairs."""
    header = Int64(0)
    scale = Float32(0)
    if slot >= Int32(0):
        header = k1.slot_to_bms_header_ptr(
            base, Int64(slot), Int64(64), stride, Int64(64 * record_bytes), Int64(_HEADER.header_bytes))
        if half == Int32(0):
            scale = k1.cvt_f16_bits_to_f32(k1.ld_global_nc_u16(header + Int64(_HEADER.scales_offset)))
    # Share the single scale load with the partner half-warp lane.
    scale_partner = cute.arch.shuffle_sync_bfly(scale, offset=16)
    if half != Int32(0):
        scale = scale_partner
    v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    if scale != Float32(0):
        v0, v1, v2, v3 = ld_global_nc_v4_u32(header + Int64(warp * Int32(32) + half * Int32(16)))
    v0 = v0 ^ Uint32(0x88888888)
    v1 = v1 ^ Uint32(0x88888888)
    v2 = v2 ^ Uint32(0x88888888)
    v3 = v3 ^ Uint32(0x88888888)
    send_a = v1 if half == Int32(0) else v0
    send_b = v3 if half == Int32(0) else v2
    recv_a = cute.arch.shuffle_sync_bfly(send_a, offset=16)
    recv_b = cute.arch.shuffle_sync_bfly(send_b, offset=16)
    a = v0 if half == Int32(0) else recv_a
    b = v2 if half == Int32(0) else recv_b
    c = recv_a if half == Int32(0) else v1
    d = recv_b if half == Int32(0) else v3
    return scale, (a, b, c, d)


@cute.jit
def pv_pack_mean_bytes(word: Uint32, s0: Int32, s1: Int32, s2: Int32, s3: Int32, col_sel: Uint32) -> Uint32:
    """Gather one biased mean byte from four candidate carrier lanes and pack into one u32."""
    u0 = cute.arch.shuffle_sync(word, s0)
    u1 = cute.arch.shuffle_sync(word, s1)
    u2 = cute.arch.shuffle_sync(word, s2)
    u3 = cute.arch.shuffle_sync(word, s3)
    b01 = byte_perm(u0, u1, col_sel)
    b23 = byte_perm(u2, u3, col_sel)
    return byte_perm(b01, b23, Uint32(0x5410))
