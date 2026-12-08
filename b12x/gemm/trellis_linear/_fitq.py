"""MC-FITQ codes in the native trellis tile layout.

FITQ is the code family of https://github.com/Morrowmake/fitq (Apache-2.0;
value functions of its ``FORMAT.md`` sections 5.2 and 6.3). Only the code math
is ported here. Tiles keep the MCG/MUL1 tensor, tile order and tensor-core
value order; the storage contract is GPTQModel ``docs/exl3-fitq-layout.md``:

- ``fitq_t4`` (K4, 32 words): ``T[2j] = C[j]``, ``T[2j+1] = F[j]``.
- ``fitq_t6`` (K6, 48 words): ``T[3j] = C[j]``, ``T[3j+1+h] = F[2j+h]``.
- ``fitq_plain8`` (K8): byte ``p`` of the tile is value ``p``; ``q = u - 128``.

Lane ``l`` holds steps ``2l`` and ``2l+1`` (group ``j = l >> 1``, phases
``2*(l & 1)`` and ``2*(l & 1) + 1``), so a lane decodes from its group's coarse
word, the previous group's coarse word and one fine word.

Decoded fragments are the exact integers ``2*q - 2*centre`` (``u - 128`` for
plain8) in FP16; they are also exact in BF16. The per-output row scale and the
code unit multiply the FP32 GEMM output, before the caller's output Hadamard:
``output[n] *= fp32(srow[n]) * unit / 2``. The FP16 ``srow`` vector follows the
tile payload: ``payload[tiles * 32 * bits + 2 * n]``.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

FITQ_T4 = "fitq_t4"
FITQ_T6 = "fitq_t6"
FITQ_PLAIN8 = "fitq_plain8"
FITQ_BITS = {FITQ_T4: 4, FITQ_T6: 6, FITQ_PLAIN8: 8}
FITQ_CODEBOOKS = tuple(FITQ_BITS)

FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
# Twice the centre: fragments hold 2*q - FITQ_CENTRE2 (plain8: q - 128).
FITQ_CENTRE2 = {FITQ_T4: 57, FITQ_T6: 225}
# FP32 bits of the factor applied with the row scale: unit / 2, or one.
FITQ_OUTPUT_UNIT_BITS = {FITQ_T4: 0x3D762ACF, FITQ_T6: 0x3C96A4F8, FITQ_PLAIN8: 0x3F800000}


def is_fitq(codebook) -> bool:
    """True for a FITQ codebook id; ``mul1`` decode flags (bools) are not."""
    return isinstance(codebook, str) and codebook in FITQ_BITS


def fitq_payload_bytes(input_features: int, output_features: int, codebook: str) -> int:
    """Tile bytes plus the trailing FP16 row scales."""
    return input_features * output_features * FITQ_BITS[codebook] // 8 + 2 * output_features


def fitq_lane_words(lane: Int32, kind: str):
    """Tile word indices ``(coarse, previous coarse, fine)`` of one lane."""
    group = lane >> Int32(1)
    previous = (group + Int32(15)) & Int32(15)
    if kind == FITQ_T4:
        return group * Int32(2), previous * Int32(2), group * Int32(2) + Int32(1)
    return group * Int32(3), previous * Int32(3), group * Int32(3) + Int32(1) + (lane & Int32(1))


def _half_const(value: int) -> int:
    """FP16 bits of ``-(1024 + value)`` in both halves, ``0 <= value < 1024``."""
    return (0xE400 | value) * 0x10001


@cute.jit
def fitq_lane_decode_consts(lane: Int32):
    """Hoisted per-lane constants for split-trellis (``fitq_t4`` / ``fitq_t6``) decode.

    Returns ``(prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh)`` so the K-loop
    avoids recomputing odd-lane masks, multipliers, and shift counts on every tile.
    """
    odd = (lane & Int32(1)) != Int32(0)
    prev_lane = (lane + Int32(30)) & Int32(31)
    k0_0 = cutlass.select_(odd, Uint32(FITQ_K0[2]), Uint32(FITQ_K0[0]))
    k1_0 = cutlass.select_(odd, Uint32(FITQ_K1[2]), Uint32(FITQ_K1[0]))
    k0_1 = cutlass.select_(odd, Uint32(FITQ_K0[3]), Uint32(FITQ_K0[1]))
    k1_1 = cutlass.select_(odd, Uint32(FITQ_K1[3]), Uint32(FITQ_K1[1]))
    sh0 = cutlass.select_(odd, Int32(8), Int32(24))
    sh1 = cutlass.select_(odd, Int32(0), Int32(16))
    fsh = (lane & Int32(1)) << Int32(2)
    return prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh


def _split_decode_step_ptx(
    step: int,
    t4: bool,
    k0_op: str,
    k1_op: str,
    sh_op: str,
    coarse_op: str,
    prev_op: str,
    fine_op: str,
) -> list[str]:
    """PTX lines computing packed u8x4 codes ``r`` for one split-trellis step."""
    lines = [
        f"shf.r.wrap.b32 x, {coarse_op}, {prev_op}, {sh_op};",
        f"mul.lo.u32 A, x, {k0_op};",
        f"mul.lo.u32 B, x, {k1_op};",
        "shr.u32 t, A, 4;",
        "and.b32 t, t, 0x0f0f0f0f;",
        "mad.lo.u32 c, t, 0xfffffff1, A;",
        "and.b32 B, B, 0x0f0f0f0f;",
    ]
    if t4:
        if step == 0:
            lines += [
                "shl.b32 f, fb, 2;",
                "and.b32 f, f, 0x0c0c0c0c;",
            ]
        else:
            lines += [
                "and.b32 f, fb, 0x0c0c0c0c;",
            ]
        lines += [
            "add.u32 c, c, B;",
            "add.u32 r, c, f;",
        ]
    else:
        if step == 0:
            lines += [f"and.b32 f, {fine_op}, 0x0f0f0f0f;"]
        else:
            lines += [
                f"shr.u32 f, {fine_op}, 4;",
                "and.b32 f, f, 0x0f0f0f0f;",
            ]
        lines += [
            "add.u32 c, c, B;",
            "shl.b32 c, c, 2;",
            "mad.lo.u32 r, f, 3, c;",
        ]
    return lines


@dsl_user_op
def fitq_split_to_half2x4(coarse: Uint32, previous: Uint32, fine: Uint32, odd: Int32,
                          kind: str, *, loc=None, ip=None):
    """One lane's two split-trellis steps as four exact FP16 pairs."""
    t4 = kind == FITQ_T4
    lines = [
        "{ .reg .b32 m, sh, x, k, A, B, t, c, f, r, p, kneg, kexp, fb;",
        f"mov.b32 kneg, {_half_const(FITQ_CENTRE2[kind]):#x};",
        "mov.b32 kexp, 0x64646464;" if t4 else "mov.b32 kexp, 0;",
        "neg.s32 m, $7;",
        "and.b32 sh, m, 16;",
    ]
    if t4:
        lines += [
            "and.b32 t, m, 4;",
            "shr.u32 fb, $6, t;",
        ]
    for step in range(2):
        lines += [
            f"xor.b32 t, sh, {24 - 8 * step};",
            "shf.r.wrap.b32 x, $4, $5, t;",
            f"and.b32 k, m, {FITQ_K0[step] ^ FITQ_K0[step + 2]:#x};",
            f"xor.b32 k, k, {FITQ_K0[step]:#x};",
            "mul.lo.u32 A, x, k;",
            f"and.b32 k, m, {FITQ_K1[step] ^ FITQ_K1[step + 2]:#x};",
            f"xor.b32 k, k, {FITQ_K1[step]:#x};",
            "mul.lo.u32 B, x, k;",
            "shr.u32 t, A, 4;",
            "and.b32 t, t, 0x0f0f0f0f;",
            "mad.lo.u32 c, t, 0xfffffff1, A;",
            "and.b32 B, B, 0x0f0f0f0f;",
        ]
        if t4:
            if step == 0:
                lines += ["shl.b32 f, fb, 2;", "and.b32 f, f, 0x0c0c0c0c;"]
            else:
                lines += ["and.b32 f, fb, 0x0c0c0c0c;"]
            lines += [
                "add.u32 c, c, B;",
                "add.u32 r, c, f;",
                "shl.b32 r, r, 1;",
            ]
            for pair, selector in enumerate((0x4140, 0x4342)):
                lines += [
                    f"prmt.b32 p, r, kexp, {selector:#x};",
                    f"add.rn.f16x2 ${2 * step + pair}, p, kneg;",
                ]
        else:
            if step == 0:
                lines += ["and.b32 f, $6, 0x0f0f0f0f;"]
            else:
                lines += ["shr.u32 f, $6, 4;", "and.b32 f, f, 0x0f0f0f0f;"]
            lines += [
                "add.u32 c, c, B;",
                "shl.b32 c, c, 2;",
                "mad.lo.u32 r, f, 3, c;",
            ]
            for pair, selector in enumerate((0x4140, 0x4342)):
                lines += [
                    f"prmt.b32 p, r, kexp, {selector:#x};",
                    "mad.lo.u32 p, p, 2, 0x64006400;",
                    f"add.rn.f16x2 ${2 * step + pair}, p, kneg;",
                ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(coarse).ir_value(loc=loc, ip=ip), Uint32(previous).ir_value(loc=loc, ip=ip),
         Uint32(fine).ir_value(loc=loc, ip=ip), Int32(odd).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,=&r,=&r,r,r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_split_to_half2x4_hoisted(
    coarse: Uint32,
    previous: Uint32,
    fine: Uint32,
    k0_0: Uint32,
    k1_0: Uint32,
    k0_1: Uint32,
    k1_1: Uint32,
    sh0: Int32,
    sh1: Int32,
    fsh: Int32,
    kind: str,
    *,
    loc=None,
    ip=None,
):
    """Hoisted-constant split-trellis decode to four exact FP16 pairs."""
    t4 = kind == FITQ_T4
    lines = [
        "{ .reg .b32 x, A, B, t, c, f, r, p, kneg, kexp, fb;",
        f"mov.b32 kneg, {_half_const(FITQ_CENTRE2[kind]):#x};",
        "mov.b32 kexp, 0x64646464;" if t4 else "mov.b32 kexp, 0;",
    ]
    if t4:
        lines.append("shr.u32 fb, $6, $13;")
    step_ops = (("$7", "$8", "$11"), ("$9", "$10", "$12"))
    for step, (k0_op, k1_op, sh_op) in enumerate(step_ops):
        lines += _split_decode_step_ptx(step, t4, k0_op, k1_op, sh_op, "$4", "$5", "$6")
        if t4:
            lines.append("shl.b32 r, r, 1;")
            for pair, selector in enumerate((0x4140, 0x4342)):
                lines += [
                    f"prmt.b32 p, r, kexp, {selector:#x};",
                    f"add.rn.f16x2 ${2 * step + pair}, p, kneg;",
                ]
        else:
            for pair, selector in enumerate((0x4140, 0x4342)):
                lines += [
                    f"prmt.b32 p, r, kexp, {selector:#x};",
                    "mad.lo.u32 p, p, 2, 0x64006400;",
                    f"add.rn.f16x2 ${2 * step + pair}, p, kneg;",
                ]
    asm_inputs = [
        Uint32(coarse).ir_value(loc=loc, ip=ip),
        Uint32(previous).ir_value(loc=loc, ip=ip),
        Uint32(fine).ir_value(loc=loc, ip=ip),
        Uint32(k0_0).ir_value(loc=loc, ip=ip),
        Uint32(k1_0).ir_value(loc=loc, ip=ip),
        Uint32(k0_1).ir_value(loc=loc, ip=ip),
        Uint32(k1_1).ir_value(loc=loc, ip=ip),
        Int32(sh0).ir_value(loc=loc, ip=ip),
        Int32(sh1).ir_value(loc=loc, ip=ip),
    ]
    if t4:
        asm_inputs.append(Int32(fsh).ir_value(loc=loc, ip=ip))
    constraints = "=&r,=&r,=&r,=&r," + ",".join(["r"] * len(asm_inputs))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        asm_inputs,
        "\n".join(lines + ["}"]),
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_split_to_bf16x2x4_hoisted(
    coarse: Uint32,
    previous: Uint32,
    fine: Uint32,
    k0_0: Uint32,
    k1_0: Uint32,
    k0_1: Uint32,
    k1_1: Uint32,
    sh0: Int32,
    sh1: Int32,
    fsh: Int32,
    kind: str,
    *,
    loc=None,
    ip=None,
):
    """Hoisted-constant split-trellis decode DIRECTLY to four exact BF16x2 pairs (zero F2F/F2FP)."""
    t4 = kind == FITQ_T4
    if t4:
        lines = [
            "{ .reg .b32 x, A, B, t, c, f, r, p, kneg, kexp, fb;",
            "mov.b32 kexp, 0x43434343;",
            "mov.b32 kneg, 0xc339c339;",
            "shr.u32 fb, $6, $13;",
        ]
    else:
        lines = [
            "{ .reg .b32 x, A, B, t, c, f, r, lo, hi, a, b, d, kexp, k2, k31;",
            "mov.b32 kexp, 0x0000c343;",
            "mov.b32 k2, 0x40004000;",
            "mov.b32 k31, 0x41f841f8;",
        ]
    step_ops = (("$7", "$8", "$11"), ("$9", "$10", "$12"))
    for step, (k0_op, k1_op, sh_op) in enumerate(step_ops):
        lines += _split_decode_step_ptx(step, t4, k0_op, k1_op, sh_op, "$4", "$5", "$6")
        if t4:
            lines.append("shl.b32 r, r, 1;")
            for pair, selector in enumerate((0x4140, 0x4342)):
                lines += [
                    f"prmt.b32 p, r, kexp, {selector:#x};",
                    f"add.bf16x2 ${2 * step + pair}, p, kneg;",
                ]
        else:
            lines += [
                "and.b32 lo, r, 0x7f7f7f7f;",
                "not.b32 hi, r;",
                "and.b32 hi, hi, 0x80808080;",
            ]
            for pair, (s_lo, s_hi) in enumerate(((0x4140, 0x5150), (0x4342, 0x5352))):
                lines += [
                    f"prmt.b32 a, lo, kexp, {s_lo:#x};",
                    f"prmt.b32 b, hi, kexp, {s_hi:#x};",
                    "add.bf16x2 d, a, b;",
                    f"fma.rn.bf16x2 ${2 * step + pair}, d, k2, k31;",
                ]
    asm_inputs = [
        Uint32(coarse).ir_value(loc=loc, ip=ip),
        Uint32(previous).ir_value(loc=loc, ip=ip),
        Uint32(fine).ir_value(loc=loc, ip=ip),
        Uint32(k0_0).ir_value(loc=loc, ip=ip),
        Uint32(k1_0).ir_value(loc=loc, ip=ip),
        Uint32(k0_1).ir_value(loc=loc, ip=ip),
        Uint32(k1_1).ir_value(loc=loc, ip=ip),
        Int32(sh0).ir_value(loc=loc, ip=ip),
        Int32(sh1).ir_value(loc=loc, ip=ip),
    ]
    if t4:
        asm_inputs.append(Int32(fsh).ir_value(loc=loc, ip=ip))
    constraints = "=&r,=&r,=&r,=&r," + ",".join(["r"] * len(asm_inputs))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        asm_inputs,
        "\n".join(lines + ["}"]),
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_plain8_to_half2x4(u0: Uint32, u1: Uint32, *, loc=None, ip=None):
    """One lane's eight plain8 bytes as four exact FP16 pairs of ``u - 128``."""
    lines = ["{ .reg .b32 k, p, kneg;", "mov.b32 k, 0x64646464;",
             f"mov.b32 kneg, {_half_const(128):#x};"]
    for word in range(2):
        for pair, selector in enumerate((0x4140, 0x4342)):
            lines += [f"prmt.b32 p, ${4 + word}, k, {selector:#x};",
                      f"add.rn.f16x2 ${2 * word + pair}, p, kneg;"]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(u0).ir_value(loc=loc, ip=ip), Uint32(u1).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,=&r,=&r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_plain8_to_bf16x2x4(u0: Uint32, u1: Uint32, *, loc=None, ip=None):
    """One lane's eight plain8 bytes DIRECTLY as four exact BF16x2 pairs of ``u - 128``."""
    lines = [
        "{ .reg .b32 k, lo, hi, a, b;",
        "mov.b32 k, 0x0000c343;",
    ]
    for word in range(2):
        src = f"${4 + word}"
        lines += [
            f"and.b32 lo, {src}, 0x7f7f7f7f;",
            f"not.b32 hi, {src};",
            "and.b32 hi, hi, 0x80808080;",
        ]
        for pair, (s_lo, s_hi) in enumerate(((0x4140, 0x5150), (0x4342, 0x5352))):
            lines += [
                f"prmt.b32 a, lo, k, {s_lo:#x};",
                f"prmt.b32 b, hi, k, {s_hi:#x};",
                f"add.bf16x2 ${2 * word + pair}, a, b;",
            ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(u0).ir_value(loc=loc, ip=ip), Uint32(u1).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,=&r,=&r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_plain8_to_bf16x2x4_i2f(u0: Uint32, u1: Uint32, *, loc=None, ip=None):
    """One lane's eight plain8 bytes to four exact BF16x2 pairs via ``I2F.BF16.S8``."""
    lines = ["{ .reg .b32 sb; .reg .s32 v; .reg .b16 lo, hi;"]
    for word in range(2):
        lines.append(f"xor.b32 sb, ${4 + word}, 0x80808080;")
        for pair in range(2):
            lines += [
                f"bfe.s32 v, sb, {16 * pair}, 8;",
                "cvt.rn.bf16.s32 lo, v;",
                f"bfe.s32 v, sb, {16 * pair + 8}, 8;",
                "cvt.rn.bf16.s32 hi, v;",
                f"mov.b32 ${2 * word + pair}, {{lo, hi}};",
            ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(u0).ir_value(loc=loc, ip=ip), Uint32(u1).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,=&r,=&r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_split_to_bf16x2x4_hoisted_i2f(
    coarse: Uint32,
    previous: Uint32,
    fine: Uint32,
    k0_0: Uint32,
    k1_0: Uint32,
    k0_1: Uint32,
    k1_1: Uint32,
    sh0: Int32,
    sh1: Int32,
    fsh: Int32,
    kind: str,
    *,
    loc=None,
    ip=None,
):
    """Hoisted split-trellis decode to BF16x2x4 using ``I2F.BF16.U8`` + ``HFMA2`` for t6."""
    t4 = kind == FITQ_T4
    if t4:
        lines = [
            "{ .reg .b32 x, A, B, t, c, f, r, p, kneg, kexp, fb;",
            "mov.b32 kexp, 0x43434343;",
            "mov.b32 kneg, 0xc339c339;",
            "shr.u32 fb, $6, $13;",
        ]
    else:
        lines = [
            "{ .reg .b32 x, A, B, t, c, f, r, p, k2, km225; .reg .u32 v; .reg .b16 h0, h1;",
            "mov.b32 k2, 0x40004000;",
            "mov.b32 km225, 0xc361c361;",
        ]
    step_ops = (("$7", "$8", "$11"), ("$9", "$10", "$12"))
    for step, (k0_op, k1_op, sh_op) in enumerate(step_ops):
        lines += _split_decode_step_ptx(step, t4, k0_op, k1_op, sh_op, "$4", "$5", "$6")
        if t4:
            lines.append("shl.b32 r, r, 1;")
            for pair, selector in enumerate((0x4140, 0x4342)):
                lines += [
                    f"prmt.b32 p, r, kexp, {selector:#x};",
                    f"add.bf16x2 ${2 * step + pair}, p, kneg;",
                ]
        else:
            for pair in range(2):
                lines += [
                    f"bfe.u32 v, r, {16 * pair}, 8;",
                    "cvt.rn.bf16.u32 h0, v;",
                    f"bfe.u32 v, r, {16 * pair + 8}, 8;",
                    "cvt.rn.bf16.u32 h1, v;",
                    "mov.b32 p, {h0, h1};",
                    f"fma.rn.bf16x2 ${2 * step + pair}, p, k2, km225;",
                ]
    asm_inputs = [
        Uint32(coarse).ir_value(loc=loc, ip=ip),
        Uint32(previous).ir_value(loc=loc, ip=ip),
        Uint32(fine).ir_value(loc=loc, ip=ip),
        Uint32(k0_0).ir_value(loc=loc, ip=ip),
        Uint32(k1_0).ir_value(loc=loc, ip=ip),
        Uint32(k0_1).ir_value(loc=loc, ip=ip),
        Uint32(k1_1).ir_value(loc=loc, ip=ip),
        Int32(sh0).ir_value(loc=loc, ip=ip),
        Int32(sh1).ir_value(loc=loc, ip=ip),
    ]
    if t4:
        asm_inputs.append(Int32(fsh).ir_value(loc=loc, ip=ip))
    constraints = "=&r,=&r,=&r,=&r," + ",".join(["r"] * len(asm_inputs))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        asm_inputs,
        "\n".join(lines + ["}"]),
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_plain8_to_s8x4x2(u0: Uint32, u1: Uint32, *, loc=None, ip=None):
    """Exact signed INT8x4 pair ``u - 128`` in IMMA B-fragment order (zero weight error)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(u0).ir_value(loc=loc, ip=ip), Uint32(u1).ir_value(loc=loc, ip=ip)],
        "xor.b32 $0, $2, 0x80808080;\nxor.b32 $1, $3, 0x80808080;",
        "=r,=r,r,r",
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


@dsl_user_op
def fitq_split_to_s8x4x2_hoisted(
    coarse: Uint32,
    previous: Uint32,
    fine: Uint32,
    k0_0: Uint32,
    k1_0: Uint32,
    k0_1: Uint32,
    k1_1: Uint32,
    sh0: Int32,
    sh1: Int32,
    fsh: Int32,
    kind: str,
    *,
    loc=None,
    ip=None,
):
    """Exact signed INT8x4 pair in IMMA B-fragment order (zero weight quantization error).

    - ``fitq_t4``: returns exact ``2*q - 57 in [-57, +57]`` (scale matches ``FITQ_OUTPUT_UNIT_BITS``).
    - ``fitq_t6``: returns exact ``q - 112 in [-112, +113]``; caller forms ``2*dot - sum(x_q)``
      to recover exact ``sum_k x_q[k] * (2*q[k] - 225)``.
    """
    t4 = kind == FITQ_T4
    lines = ["{ .reg .b32 x, A, B, t, c, f, r, fb;"]
    if t4:
        lines.append("shr.u32 fb, $4, $11;")
    step_ops = (("$5", "$6", "$9"), ("$7", "$8", "$10"))
    for step, (k0_op, k1_op, sh_op) in enumerate(step_ops):
        lines += _split_decode_step_ptx(step, t4, k0_op, k1_op, sh_op, "$2", "$3", "$4")
        if t4:
            # 2*q + 71 in [71, 185] (no per-byte carry); XOR 0x80 -> signed 2*q - 57 in [-57, +57].
            lines += [
                "shl.b32 r, r, 1;",
                "add.u32 r, r, 0x47474747;",
                f"xor.b32 ${step}, r, 0x80808080;",
            ]
        else:
            # q + 16 in [16, 241] (no per-byte carry); XOR 0x80 -> signed q - 112 in [-112, +113].
            lines += [
                "add.u32 r, r, 0x10101010;",
                f"xor.b32 ${step}, r, 0x80808080;",
            ]
    asm_inputs = [
        Uint32(coarse).ir_value(loc=loc, ip=ip),
        Uint32(previous).ir_value(loc=loc, ip=ip),
        Uint32(fine).ir_value(loc=loc, ip=ip),
        Uint32(k0_0).ir_value(loc=loc, ip=ip),
        Uint32(k1_0).ir_value(loc=loc, ip=ip),
        Uint32(k0_1).ir_value(loc=loc, ip=ip),
        Uint32(k1_1).ir_value(loc=loc, ip=ip),
        Int32(sh0).ir_value(loc=loc, ip=ip),
        Int32(sh1).ir_value(loc=loc, ip=ip),
    ]
    if t4:
        asm_inputs.append(Int32(fsh).ir_value(loc=loc, ip=ip))
    constraints = "=&r,=&r," + ",".join(["r"] * len(asm_inputs))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        asm_inputs,
        "\n".join(lines + ["}"]),
        constraints,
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


@dsl_user_op
def _shfl_idx(value: Uint32, lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(value).ir_value(loc=loc, ip=ip), Int32(lane).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _shfl_bfly_1(value: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(value).ir_value(loc=loc, ip=ip)],
        "shfl.sync.bfly.b32 $0, $1, 1, 0x1f, 0xffffffff;", "=r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def fitq_t4_own_word_to_half2x4(word: Uint32, lane: Int32):
    """fitq_t4 from the K4 staging: every lane of the warp holds ``T[lane]`` (2 shuffles)."""
    odd = lane & Int32(1)
    peer = _shfl_bfly_1(word)
    is_odd = odd != Int32(0)
    coarse = cutlass.select_(is_odd, peer, word)
    fine = cutlass.select_(is_odd, word, peer)
    previous = _shfl_idx(coarse, (lane + Int32(30)) & Int32(31))
    return fitq_split_to_half2x4(coarse, previous, fine, odd, FITQ_T4)


def fitq_t6_pair_words_to_half2x4(w0: Uint32, w1: Uint32, lane: Int32):
    """fitq_t6 from the K6 staging: lane holds ``T[3j + (l & 1)]`` and the next word."""
    even = lane & Int32(30)
    coarse = _shfl_idx(w0, even)
    previous = _shfl_idx(w0, (even + Int32(30)) & Int32(31))
    return fitq_split_to_half2x4(coarse, previous, w1, lane & Int32(1), FITQ_T6)


def fitq_cf_to_half2x4(coarse: Uint32, fine: Uint32, lane: Int32, kind: str):
    """Split-trellis decode from direct ``(coarse, fine)`` words (1 shuffle only)."""
    previous = _shfl_idx(coarse, (lane + Int32(30)) & Int32(31))
    return fitq_split_to_half2x4(coarse, previous, fine, lane & Int32(1), kind)


def fitq_cf_to_half2x4_hoisted(
    coarse: Uint32,
    fine: Uint32,
    prev_lane: Int32,
    k0_0: Uint32,
    k1_0: Uint32,
    k0_1: Uint32,
    k1_1: Uint32,
    sh0: Int32,
    sh1: Int32,
    fsh: Int32,
    kind: str,
):
    """Hoisted-constant split-trellis decode from ``(coarse, fine)`` to FP16x2x4 (1 shuffle)."""
    previous = _shfl_idx(coarse, prev_lane)
    return fitq_split_to_half2x4_hoisted(
        coarse, previous, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, kind
    )


def fitq_cf_to_bf16x2x4_hoisted(
    coarse: Uint32,
    fine: Uint32,
    prev_lane: Int32,
    k0_0: Uint32,
    k1_0: Uint32,
    k0_1: Uint32,
    k1_1: Uint32,
    sh0: Int32,
    sh1: Int32,
    fsh: Int32,
    kind: str,
):
    """Hoisted-constant split-trellis decode from ``(coarse, fine)`` to BF16x2x4 (1 shuffle)."""
    previous = _shfl_idx(coarse, prev_lane)
    return fitq_split_to_bf16x2x4_hoisted(
        coarse, previous, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, kind
    )


def fitq_cf_to_bf16x2x4_hoisted_i2f(
    coarse: Uint32,
    fine: Uint32,
    prev_lane: Int32,
    k0_0: Uint32,
    k1_0: Uint32,
    k0_1: Uint32,
    k1_1: Uint32,
    sh0: Int32,
    sh1: Int32,
    fsh: Int32,
    kind: str,
):
    """Hoisted split-trellis decode from ``(coarse, fine)`` to BF16x2x4 using I2F.BF16.U8 (1 shuffle)."""
    previous = _shfl_idx(coarse, prev_lane)
    return fitq_split_to_bf16x2x4_hoisted_i2f(
        coarse, previous, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, kind
    )


def fitq_cf_to_s8x4x2_hoisted(
    coarse: Uint32,
    fine: Uint32,
    prev_lane: Int32,
    k0_0: Uint32,
    k1_0: Uint32,
    k0_1: Uint32,
    k1_1: Uint32,
    sh0: Int32,
    sh1: Int32,
    fsh: Int32,
    kind: str,
):
    """Hoisted split-trellis decode from ``(coarse, fine)`` to exact signed INT8x4 pair (1 shuffle)."""
    previous = _shfl_idx(coarse, prev_lane)
    return fitq_split_to_s8x4x2_hoisted(
        coarse, previous, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, kind
    )
