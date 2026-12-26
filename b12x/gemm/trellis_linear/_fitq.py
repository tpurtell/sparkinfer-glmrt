"""FITQ 2.0 codebook metadata and shared low-level PTX helpers.

FITQ is the code family of https://github.com/Morrowmake/fitq (Apache-2.0;
value functions of its ``FORMAT.md`` sections 5.2 and 6.3). Decode primitives
for FITQ 2.0 Option C live in :mod:`._fitq2` (dense) and
``b12x.moe._shared.kernels.w4a16.fitq2_routed`` (routed); this module retains
the shared constants, byte-size queries, plain8 fragment converters, and common
PTX building blocks used by both.
"""
from __future__ import annotations

from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x.moe._shared.trellis_codebooks import FITQ_A16_LAYOUTS

FITQ_T4 = "fitq_t4"
FITQ_PLAIN8 = "fitq_plain8"
FITQ_Q4K6 = "fitq_q4k6"
# Dense-linear FITQ codes, also read standalone by the offline geometry validator.
# Planar keys are markers. Addressing always uses the physical tile size.
FITQ_BITS = {
    FITQ_T4: 4, FITQ_PLAIN8: 8, FITQ_Q4K6: 6,
    "fitq_fq0p5": 20050, "fitq_fq0p75": 20075, "fitq_fq1": 20100,
    "fitq_fq1p25": 20125, "fitq_fq1p5": 20150, "fitq_fq1p75": 20175,
    "fitq_fq2": 2020, "fitq_q3k2p5": 10325, "fitq_fq3": 2030, "fitq_q2k3p5": 10235,
    "fitq_q3k4p5": 10345, "fitq_q3k5": 1035, "fitq_q3k5p5": 10355,
}
FITQ_PLANAR = {name: key for name, key in FITQ_BITS.items() if key > 8}
FITQ_CODEBOOKS = tuple(FITQ_BITS)
FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
# Twice the centre: fragments hold 2*q - FITQ_CENTRE2 (plain8: q - 128).
FITQ_CENTRE2 = {FITQ_T4: 57}
# FP32 bits of the factor applied with the row scale: unit / 2, or one.
FITQ_OUTPUT_UNIT_BITS = {FITQ_T4: 0x3D762ACF, FITQ_PLAIN8: 0x3F800000}

# fitq_q4k6 (marker 1046): A = x*K0, B = x*K1, q = SC * (nib(A) + nib(B)) + DELTA * f with
# nib(a) = (a & m) + ((a >> 4) & m), m = 0x0F0F0F0F; q in [0, 240].
FITQ_Q4K6_SC = 3
FITQ_Q4K6_DELTA = 4
FITQ_Q4K6_CENTRE = 120
# Canonical FITQ 2.0 units divided by two for the 2*q - 2*centre fragments.
FITQ_PLANAR_UNIT_BITS = {
    "fitq_fq0p5": 0x3EC0BFF2, "fitq_fq0p75": 0x3F243882, "fitq_fq1": 0x3DD6958A,
    "fitq_fq1p25": 0x3D98AD25, "fitq_fq1p5": 0x3D99EED5, "fitq_fq1p75": 0x3DA4ED9B,
    "fitq_fq2": 0x3D804030, "fitq_q3k2p5": 0x3D85617A, "fitq_fq3": 0x3D98A01C, "fitq_q2k3p5": 0x3D94F4B8,
    "fitq_q3k4p5": 0x3D7CE181, "fitq_q3k5": 0x3C873D59, "fitq_q3k5p5": 0x3C9DDC2B,
}
FITQ_OUTPUT_UNIT_BITS[FITQ_Q4K6] = 0x3D116618  # unit, not halved: fragments are q - centre


def dense_unit_bits(codebook: str) -> int:
    # The routed producer binds units with the row table. Dense payloads store scales only.
    if codebook in FITQ_PLANAR:
        return FITQ_PLANAR_UNIT_BITS[codebook]
    return FITQ_OUTPUT_UNIT_BITS[codebook]


def is_fitq(codebook) -> bool:
    """True for a FITQ codebook id; ``mul1`` decode flags (bools) are not."""
    return isinstance(codebook, str) and codebook in FITQ_BITS


def fitq_tile_bytes(codebook: str) -> int:
    """Bytes of one native 16x16 FITQ 2.0 tile."""
    if codebook in FITQ_A16_CODES:
        return 4 * FITQ_A16_CODES[codebook].words
    if codebook in FITQ_Q_SPECS:
        return int(32 * FITQ_Q_SPECS[codebook][2])
    if codebook not in FITQ_BITS:
        raise ValueError(f"unknown FITQ 2.0 code {codebook!r}")
    return 32 * FITQ_BITS[codebook]


def fitq_payload_bytes(input_features: int, output_features: int, codebook: str) -> int:
    """Tile bytes plus the trailing native row scales."""
    if input_features <= 0 or output_features <= 0 or (input_features % 16) != 0 or (output_features % 16) != 0:
        raise ValueError(
            f"FITQ payload dimensions must be positive multiples of 16, got ({input_features}, {output_features})"
        )
    tiles = (input_features // 16) * (output_features // 16)
    return tiles * fitq_tile_bytes(codebook) + 4 * output_features


def _half_const(value: int) -> int:
    """FP16 bits of ``-(1024 + value)`` in both halves, ``0 <= value < 1024``."""
    return (0xE400 | value) * 0x10001


def _q4k6_bf16_ptx(step: int, out: str) -> list[str]:
    """``r = u`` (``u = q + 8`` per byte) to two BF16 pairs of ``u - 128``, as plain8: ``128 + (u & 127)``
    plus -128 or -256 by the top bit."""
    lines = ["not.b32 hi, r;", "and.b32 hi, hi, 0x80808080;", "and.b32 r, r, 0x7f7f7f7f;"]
    for pair, (low, high) in enumerate(((0x4140, 0x5150), (0x4342, 0x5352))):
        lines += [f"prmt.b32 p, r, kexp, {low:#x};", f"prmt.b32 t, hi, kexp, {high:#x};",
                  f"add.bf16x2 {out}{2 * step + pair}, p, t;"]
    return lines


def _q4k6_i2f_ptx(step: int, out: str) -> list[str]:
    """The pairs of :func:`_q4k6_bf16_ptx` by ``I2F.BF16.S8``: fewer instructions and live registers, the form
    that keeps the register-capped prefill producers free of spills."""
    lines = ["xor.b32 r, r, 0x80808080;"]
    for pair in range(2):
        lines += [f"bfe.s32 v, r, {16 * pair}, 8;", "cvt.rn.bf16.s32 h0, v;",
                  f"bfe.s32 v, r, {16 * pair + 8}, 8;", "cvt.rn.bf16.s32 h1, v;",
                  f"mov.b32 {out}{2 * step + pair}, {{h0, h1}};"]
    return lines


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
def _shfl_idx(value: Uint32, lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(value).ir_value(loc=loc, ip=ip), Int32(lane).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _funnel_left(hi: Uint32, lo: Uint32, shift: Int32, *, loc=None, ip=None) -> Uint32:
    """Upper 32 bits of ``(hi:lo) << shift`` (``shift`` clamped to 32)."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip),
                  Int32(shift).ir_value(loc=loc, ip=ip)],
        "shf.l.clamp.b32 $0, $1, $2, $3;", "=r,r,r,r",
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


# ---------------------------------------------------------------------------
# FITQ 2.0 routed Q-code & planar metadata (shared with trellis_codebooks.py).
FITQ_FQ2 = "fitq_fq2"
FITQ_FQ3 = "fitq_fq3"
# code -> (code id, uses the second multiply (Q3), K, delta, 2 * centre)
FITQ_Q_SPECS = {
    FITQ_FQ2: (2020, True, 2, 0, 45),
    FITQ_FQ3: (2030, False, 3, 8, 38),
}


FITQ_A16_CODES = {layout.code: layout for layout in FITQ_A16_LAYOUTS.values()}
FITQ_Q_SPECS.update({
    spec.code: (key, spec.q3, spec.words / 8, spec.delta, spec.centre2)
    for key, spec in FITQ_A16_LAYOUTS.items()
})


def is_fitq_q(codebook) -> bool:
    """True for a routed Q code with a runtime output unit."""
    return isinstance(codebook, str) and codebook in FITQ_Q_SPECS


@dsl_user_op
def fitq_q_codes_to_half2x4(r0: Uint32, r1: Uint32, kind: str, *, loc=None, ip=None):
    """Packed u8x4 code words (from :func:`_fitq2.fitq2_a16_codes`) as four exact FP16 pairs of ``2q - 2*centre``."""
    _, q3, _, _, centre2 = FITQ_Q_SPECS[kind]
    doubled = q3 and centre2 <= 127
    if doubled:
        kexp, kneg = 0x64646464, _half_const(centre2)
    else:
        kexp, kneg = 0x68686868, (0xE800 | (centre2 // 2)) * 0x10001
    lines = ["{ .reg .b32 p, kexp, kneg;", f"mov.b32 kexp, {kexp:#x};", f"mov.b32 kneg, {kneg:#x};"]
    for step in range(2):
        for pair, selector in enumerate((0x4140, 0x4342)):
            lines += [f"prmt.b32 p, ${4 + step}, kexp, {selector:#x};",
                      f"add.rn.f16x2 ${2 * step + pair}, p, kneg;"]
            if not doubled and centre2 % 2:
                # 2048 + 229 is not representable. Subtract 2276 first,
                # then one more in the exact small-integer range.
                dst = 2 * step + pair
                lines += ["mov.b32 p, 0xbc00bc00;", f"add.rn.f16x2 ${dst}, ${dst}, p;"]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(r0).ir_value(loc=loc, ip=ip), Uint32(r1).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,=&r,=&r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))
