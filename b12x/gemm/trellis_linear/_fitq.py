"""MC-FITQ codes in the native trellis tile layout.

FITQ is the code family of https://github.com/Morrowmake/fitq (Apache-2.0;
value functions of its ``FORMAT.md`` sections 5.2 and 6.3). Only the code math
is ported here. Tiles keep the MCG/MUL1 tensor, tile order and tensor-core
value order; the storage contract is GPTQModel ``docs/exl3-fitq-layout.md``:

- ``fitq_t4`` (K4, 32 words): ``T[2j] = C[j]``, ``T[2j+1] = F[j]``.
- ``fitq_t6`` (K6, 48 words): ``T[3j] = C[j]``, ``T[3j+1+h] = F[2j+h]``.
- ``fitq_q4k6`` (K6, 48 words): the ``fitq_t6`` tile with its own value function (below).
- Planar ``fitq_q3k4p5``, ``fitq_q3k5``, ``fitq_q3k5p5`` store 20/16/12 coarse
  words followed by 16/24/32 fine words per tile.
- ``fitq_plain8`` (K8): byte ``p`` of the tile is value ``p``; ``q = u - 128``.
- ``fitq_t2`` (K2, 16 words), ``fitq_t2p5`` (2.5 bpw, width key 25, 20 words) and
  ``fitq_t3`` (K3, 24 words): one FITQ SyAv stream (``FORMAT.md`` 6.1/6.2, layout
  section 3.3) stored as is, ``kS`` = 8 / 10 / 12 bits per step.

Lane ``l`` holds steps ``2l`` and ``2l+1`` (group ``j = l >> 1``, phases
``2*(l & 1)`` and ``2*(l & 1) + 1``), so a lane decodes from its group's coarse
word, the previous group's coarse word and one fine word.

Decoded fragments are the exact integers ``2*q - 2*centre`` (``u - 128`` for
plain8) in FP16; they are also exact in BF16. The per-output row scale and the
code unit multiply the FP32 GEMM output, before the caller's output Hadamard:
``output[n] *= fp32(srow[n]) * unit / 2``. The FP32 (legacy FP16) ``srow`` vector follows the
tile payload: ``payload[tiles * fitq_tile_bytes(code) + fitq_srow_bytes * n]``.

The SyAv centre ``32347/256`` is not a half-integer, so its codes have no exact
``2q - 2c`` fragment: SyAv fragments are the exact integers ``q - 128`` and the
GEMM adds the zero point ``(128 - centre) * sum_k x[m, k]`` per row in FP32 (an
MMA of the activation fragment against the constant :data:`FITQ_SYAV_ZERO_POINT`
in a separate accumulator, folded in before the row factor). The row factor is
``fp32(srow[n]) * unit`` (no halving).

The ``fitq_q4k6`` centre is an integer: its fragments are ``q - 120`` in FP16, BF16
and INT8 (zero point exactly zero), and the row factor is ``fp32(srow[n]) * unit``.
Its value function, value arithmetic and unit come from the FITQ project by Morrowmake
(Apache-2.0); the kernels are ours.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import ld_global_nc_u32, ld_shared_u32
from b12x.moe._shared.trellis_codebooks import FITQ_A16_LAYOUTS, FitqA16Layout

FITQ_T4 = "fitq_t4"
FITQ_T6 = "fitq_t6"
FITQ_PLAIN8 = "fitq_plain8"
FITQ_Q4K6 = "fitq_q4k6"
# Dense-linear FITQ codes, also read standalone by the offline geometry validator.
# Planar keys are markers. Addressing always uses the physical tile size.
FITQ_BITS = {
    FITQ_T4: 4, FITQ_PLAIN8: 8, FITQ_Q4K6: 6,
    "fitq_q3k4p5": 10345, "fitq_q3k5": 1035, "fitq_q3k5p5": 10355,
}
FITQ_PLANAR = {name: key for name, key in FITQ_BITS.items() if key > 8}
FITQ_CODEBOOKS = tuple(FITQ_BITS)
FITQ_T2 = "fitq_t2"
FITQ_T2P5 = "fitq_t2p5"
FITQ_T3 = "fitq_t3"
# SyAv step width kS per code (FORMAT.md 6.2): a tile is 64 steps, 2*kS words.
FITQ_SYAV_KS = {FITQ_T2: 8, FITQ_T2P5: 10, FITQ_T3: 12}
FITQ_SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
FITQ_SYAV_MASK = 0x87878787
# FP16 bits of 128 - 32347/256 = 421/256, exact in FP16 (and the fragment is q - 128).
FITQ_SYAV_ZERO_POINT = 0x3E94

FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
# Twice the centre: fragments hold 2*q - FITQ_CENTRE2 (plain8: q - 128).
FITQ_CENTRE2 = {FITQ_T4: 57, FITQ_T6: 225}
# FP32 bits of the factor applied with the row scale: unit / 2, or one.
FITQ_OUTPUT_UNIT_BITS = {FITQ_T4: 0x3D762ACF, FITQ_T6: 0x3C96A4F8, FITQ_PLAIN8: 0x3F800000,
                         FITQ_T2: 0x3C99E99B, FITQ_T2P5: 0x3CA84241, FITQ_T3: 0x3CAB35F1}

# fitq_q4k6 (marker 1046): A = x*K0, B = x*K1, q = SC * (nib(A) + nib(B)) + DELTA * f with
# nib(a) = (a & m) + ((a >> 4) & m), m = 0x0F0F0F0F; q in [0, 240].
FITQ_Q4K6_SC = 3
FITQ_Q4K6_DELTA = 4
FITQ_Q4K6_CENTRE = 120
# Canonical FITQ 2.0 units divided by two for the 2*q - 2*centre fragments.
FITQ_PLANAR_UNIT_BITS = {"fitq_q3k4p5": 0x3D7CE181, "fitq_q3k5": 0x3C873D59, "fitq_q3k5p5": 0x3C9DDC2B}
FITQ_OUTPUT_UNIT_BITS[FITQ_Q4K6] = 0x3D116618  # unit, not halved: fragments are q - centre


def dense_unit_bits(codebook: str) -> int:
    # The routed producer binds units with the row table. Dense payloads store scales only.
    if codebook in FITQ_PLANAR:
        return FITQ_PLANAR_UNIT_BITS[codebook]
    return FITQ_OUTPUT_UNIT_BITS[codebook]


def is_fitq(codebook) -> bool:
    """True for a FITQ codebook id; ``mul1`` decode flags (bools) are not."""
    return isinstance(codebook, str) and codebook in FITQ_BITS


def is_fitq_syav(codebook) -> bool:
    """True for a FITQ SyAv code id (``fitq_t2`` / ``fitq_t2p5`` / ``fitq_t3``)."""
    return isinstance(codebook, str) and codebook in FITQ_SYAV_KS


def fitq_tile_bytes(codebook: str) -> int:
    """Bytes of one 16x16 tile of ``codebook``: ``8 * kS`` for SyAv (80 for ``fitq_t2p5``), else ``32 * K``."""
    if codebook in FITQ_SYAV_KS:
        return 8 * FITQ_SYAV_KS[codebook]
    if codebook in FITQ_PLANAR:
        return 4 * FITQ_A16_CODES[codebook].words
    if codebook in FITQ_Q_SPECS:
        return int(32 * FITQ_Q_SPECS[codebook][2])
    if codebook == FITQ_T6:
        return 192
    return 32 * FITQ_BITS[codebook]


def fitq_payload_bytes(input_features: int, output_features: int, codebook: str, *, fitq_srow_bytes: int = 2) -> int:
    """Tile bytes plus the trailing native row scales."""
    if type(fitq_srow_bytes) is not int or fitq_srow_bytes not in (2, 4):
        raise ValueError("fitq_srow_bytes must be 2 or 4")
    if input_features <= 0 or output_features <= 0 or (input_features % 16) != 0 or (output_features % 16) != 0:
        raise ValueError(
            f"FITQ payload dimensions must be positive multiples of 16, got ({input_features}, {output_features})"
        )
    tiles = (input_features // 16) * (output_features // 16)
    return tiles * fitq_tile_bytes(codebook) + fitq_srow_bytes * output_features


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


def _q4k6_step_ptx(step: int, bias: int, k0: str, k1: str, sh: str, coarse: str, prev: str, fine: str,
                   prefill: bool) -> list[str]:
    """PTX of one fitq_q4k6 step: ``r`` holds ``q + bias`` per byte (no carry: ``q + bias <= 255``).

    ``nib(a) = a - 15 * (a >> 4 & m)``, so ``SC * (nib(A) + nib(B)) = SC * (K0 + K1) * x - 15 * SC * t``
    (mod 2^32) with ``t`` the sum of the two high nibbles (one shift-and-add, LEA.HI). The prefill order
    multiplies by the loop-invariant ``K0 + K1`` and then by ``SC``, with the bias (divided by the odd ``SC``
    mod 2^32) inside the first multiply-add. The decode order multiplies by ``SC * (K0 + K1)`` once and adds
    the bias last. Both give the same integers; each is the faster one for its kernels."""
    byte_bias = bias * 0x01010101
    log2_delta = FITQ_Q4K6_DELTA.bit_length() - 1
    fine_shift = 4 * step - log2_delta
    lines = [
        f"shf.r.wrap.b32 x, {coarse}, {prev}, {sh};",
        f"mul.lo.u32 A, x, {k0};",
        f"mul.lo.u32 B, x, {k1};",
        "shr.u32 B, B, 4;",
        "and.b32 B, B, 0x0f0f0f0f;",
        "and.b32 A, A, 0xf0f0f0f0;",
        "shr.u32 A, A, 4;",
        "add.u32 t, A, B;",
        f"shl.b32 f, {fine}, {-fine_shift};" if fine_shift < 0 else f"shr.u32 f, {fine}, {fine_shift};",
        f"and.b32 f, f, {0x0F0F0F0F * FITQ_Q4K6_DELTA:#x};",
        f"mad.lo.u32 f, t, {-15 * FITQ_Q4K6_SC & 0xFFFFFFFF:#x}, f;",
        f"add.u32 c, {k0}, {k1};",
    ]
    if prefill:
        sc_bias = byte_bias * pow(FITQ_Q4K6_SC, -1, 1 << 32) & 0xFFFFFFFF
        return lines + [f"mad.lo.u32 c, x, c, {sc_bias:#x};", f"mad.lo.u32 r, c, {FITQ_Q4K6_SC}, f;"]
    lines += [f"mul.lo.u32 c, c, {FITQ_Q4K6_SC};", "mad.lo.u32 r, x, c, f;"]
    return lines + [f"add.u32 r, r, {byte_bias:#x};"] if bias else lines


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
def _q4k6_decode(coarse: Uint32, previous: Uint32, fine: Uint32, k0_0: Uint32, k1_0: Uint32, k0_1: Uint32,
                 k1_1: Uint32, sh0: Int32, sh1: Int32, target: str, *, loc=None, ip=None):
    """One lane's two fitq_q4k6 steps as ``q - 120``: four FP16 (``"f16"``) or BF16 (``"bf16"``, ``"bf16_i2f"``)
    pairs, or two INT8x4 words in IMMA B-fragment order (``"s8"``). Every target is exact."""
    centre, words = FITQ_Q4K6_CENTRE, 2 if target == "s8" else 4
    lines = ["{ .reg .b32 x, A, B, t, c, f, r, p, hi, kexp, kneg; .reg .s32 v; .reg .b16 h0, h1;"]
    if target == "f16":
        lines += ["mov.b32 kexp, 0x64646464;", f"mov.b32 kneg, {_half_const(centre):#x};"]
    elif target == "bf16":
        lines += ["mov.b32 kexp, 0x0000c343;"]
    ops = [f"${words + i}" for i in range(9)]
    for step in range(2):
        lines += _q4k6_step_ptx(step, 0 if target == "f16" else 128 - centre,
                                ops[3 + 2 * step], ops[4 + 2 * step], ops[7 + step], *ops[:3],
                                target in ("s8", "bf16_i2f"))
        if target == "s8":
            lines.append(f"xor.b32 ${step}, r, 0x80808080;")
            continue
        if target in ("bf16", "bf16_i2f"):
            lines += (_q4k6_bf16_ptx if target == "bf16" else _q4k6_i2f_ptx)(step, "$")
            continue
        for pair, selector in enumerate((0x4140, 0x4342)):
            lines += [f"prmt.b32 p, r, kexp, {selector:#x};", f"add.rn.f16x2 ${2 * step + pair}, p, kneg;"]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * words),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (coarse, previous, fine, k0_0, k1_0, k0_1, k1_1)]
        + [Int32(v).ir_value(loc=loc, ip=ip) for v in (sh0, sh1)],
        "\n".join(lines + ["}"]), ",".join(["=&r"] * words + ["r"] * 9), has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(words))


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
    if kind == FITQ_Q4K6:
        return _q4k6_decode(coarse, previous, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, "f16", loc=loc, ip=ip)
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
    if kind == FITQ_Q4K6:
        return _q4k6_decode(coarse, previous, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, "bf16", loc=loc, ip=ip)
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
    if kind == FITQ_Q4K6:
        return _q4k6_decode(coarse, previous, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, "bf16_i2f", loc=loc, ip=ip)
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
    - ``fitq_q4k6``: returns exact ``q - 120 in [-120, +120]`` (scale matches ``FITQ_OUTPUT_UNIT_BITS``).
    """
    if kind == FITQ_Q4K6:
        return _q4k6_decode(coarse, previous, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, "s8", loc=loc, ip=ip)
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


def fitq_k6_pair_words_to_half2x4(w0: Uint32, w1: Uint32, lane: Int32, kind: str):
    """A split-trellis K6 code from the K6 staging: lane holds ``T[3j + (l & 1)]`` and the next word."""
    even = lane & Int32(30)
    coarse = _shfl_idx(w0, even)
    previous = _shfl_idx(w0, (even + Int32(30)) & Int32(31))
    return _split_to_half2x4(coarse, previous, w1, lane, kind)


def _split_to_half2x4(coarse: Uint32, previous: Uint32, fine: Uint32, lane: Int32, kind: str):
    """:func:`fitq_split_to_half2x4`; fitq_q4k6 takes its multipliers and shifts from the lane constants."""
    if kind == FITQ_Q4K6:
        _, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        return fitq_split_to_half2x4_hoisted(coarse, previous, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, kind)
    return fitq_split_to_half2x4(coarse, previous, fine, lane & Int32(1), kind)


def fitq_cf_to_half2x4(coarse: Uint32, fine: Uint32, lane: Int32, kind: str):
    """Split-trellis decode from direct ``(coarse, fine)`` words (1 shuffle only)."""
    previous = _shfl_idx(coarse, (lane + Int32(30)) & Int32(31))
    return _split_to_half2x4(coarse, previous, fine, lane, kind)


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


def fitq_syav_lane_layout(lane: Int32, kind: str):
    """Per-lane SyAv window geometry ``(w0, w1, w2, o0, o1, cross)``.

    Lane ``l`` decodes steps ``2l`` and ``2l + 1``. Step ``2l`` reads the 32
    stream bits from ``a = kS*(2l+1) - 32`` (mod ``B = 64*kS``), word ``w0 =
    a >> 5`` at bit offset ``o0 = a & 31``; step ``2l + 1`` starts ``kS`` bits
    later at ``o0 + kS``, which crosses into the next word pair when it
    passes 32 (``cross``; ``fitq_t2p5`` and ``fitq_t3`` can, ``fitq_t2`` ends
    at bit 32 exactly, which the clamped funnel shift takes; so does an
    uncrossed ``o1 = 32``). ``w1``/``w2`` are the following words, circular
    over the tile's ``2*kS`` words.
    """
    return _ring_layout(lane, FITQ_SYAV_KS[kind])


def _ring_layout(lane: Int32, ks: int):
    stream_bits = 64 * ks
    words = 2 * ks
    a = (Int32(ks) * (Int32(2) * lane + Int32(1)) + Int32(stream_bits - 32)) % Int32(stream_bits)
    w0 = a >> Int32(5)
    o0 = a & Int32(31)
    w1 = (w0 + Int32(1)) % Int32(words)
    w2 = (w0 + Int32(2)) % Int32(words)
    o1 = o0 + Int32(ks)
    if ks == 8:
        return w0, w1, w2, o0, o1, None
    cross = o1 > Int32(32)
    return w0, w1, w2, o0, cutlass.select_(cross, o1 - Int32(32), o1), cross


@dsl_user_op
def _funnel_left(hi: Uint32, lo: Uint32, shift: Int32, *, loc=None, ip=None) -> Uint32:
    """Upper 32 bits of ``(hi:lo) << shift`` (``shift`` clamped to 32)."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip),
                  Int32(shift).ir_value(loc=loc, ip=ip)],
        "shf.l.clamp.b32 $0, $1, $2, $3;", "=r,r,r,r",
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def fitq_syav_windows(t0: Uint32, t1: Uint32, t2: Uint32, o0: Int32, o1: Int32, cross, kind: str):
    """The lane's two 32-bit SyAv states from its words ``T[w0], T[w1], T[w2]``."""
    x0 = _funnel_left(t0, t1, o0)
    if kind == FITQ_T2:
        return x0, _funnel_left(t0, t1, o1)
    hi = cutlass.select_(cross, t1, t0)
    lo = cutlass.select_(cross, t2, t1)
    return x0, _funnel_left(hi, lo, o1)


def fitq_syav_lane_keys(lane: Int32):
    """The value-word multipliers ``(K[(2l) & 3], K[(2l + 1) & 3])`` of lane ``l``."""
    odd = (lane & Int32(1)) != Int32(0)
    return (cutlass.select_(odd, Uint32(FITQ_SYAV_K[2]), Uint32(FITQ_SYAV_K[0])),
            cutlass.select_(odd, Uint32(FITQ_SYAV_K[3]), Uint32(FITQ_SYAV_K[1])))


@dsl_user_op
def fitq_syav_windows_to_half2x4(x0: Uint32, x1: Uint32, k0: Uint32, k1: Uint32, *, loc=None, ip=None):
    """One lane's two SyAv steps as four exact FP16 pairs of ``q - 128``.

    ``r1 = x * K``, ``r = (r1 & 0x87878787) * 0x11 + r1``; byte ``v`` of ``r``
    is ``q[4t + v]``, rebased as ``(1024 + q) - 1152`` in FP16.
    """
    lines = ["{ .reg .b32 r1, m, r, p, kexp, kneg;", "mov.b32 kexp, 0x64646464;",
             f"mov.b32 kneg, {_half_const(128):#x};"]
    for step, (x_op, k_op) in enumerate((("$4", "$6"), ("$5", "$7"))):
        lines += [
            f"mul.lo.u32 r1, {x_op}, {k_op};",
            f"and.b32 m, r1, {FITQ_SYAV_MASK:#x};",
            "mad.lo.u32 r, m, 17, r1;",
        ]
        for pair, selector in enumerate((0x4140, 0x4342)):
            lines += [f"prmt.b32 p, r, kexp, {selector:#x};",
                      f"add.rn.f16x2 ${2 * step + pair}, p, kneg;"]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(x0).ir_value(loc=loc, ip=ip), Uint32(x1).ir_value(loc=loc, ip=ip),
         Uint32(k0).ir_value(loc=loc, ip=ip), Uint32(k1).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,=&r,=&r,r,r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_syav_windows_to_s8x4x2(x0: Uint32, x1: Uint32, k0: Uint32, k1: Uint32, *, loc=None, ip=None):
    """One lane's two SyAv steps as exact signed INT8x4 words ``q - 128`` in IMMA
    B-fragment order (word ``h`` = step ``h``, the byte order of
    :func:`fitq_syav_windows_to_half2x4`'s pairs ``2h``, ``2h + 1``).

    The caller adds the zero point ``(128 - centre) * sum_k x``: with INT8
    activations that is ``421/256`` times the exact INT32 row sum per block.
    """
    lines = ["{ .reg .b32 r1, m, r;"]
    for step, (x_op, k_op) in enumerate((("$2", "$4"), ("$3", "$5"))):
        lines += [
            f"mul.lo.u32 r1, {x_op}, {k_op};",
            f"and.b32 m, r1, {FITQ_SYAV_MASK:#x};",
            "mad.lo.u32 r, m, 17, r1;",
            f"xor.b32 ${step}, r, 0x80808080;",
        ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(x0).ir_value(loc=loc, ip=ip), Uint32(x1).ir_value(loc=loc, ip=ip),
         Uint32(k0).ir_value(loc=loc, ip=ip), Uint32(k1).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,r,r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)))


@dsl_user_op
def fitq_syav_windows_to_half2x4_interleaved(
    x0: Uint32, x1: Uint32, k0: Uint32, k1: Uint32, *, loc=None, ip=None
):
    """Interleaved 2-step SyAv decode to four exact FP16 pairs of ``q - 128`` (bitwise identical)."""
    lines = [
        "{ .reg .b32 r10, r11, m0, m1, r0, r1, p0, p1, p2, p3, kexp, kneg;",
        "mov.b32 kexp, 0x64646464;",
        f"mov.b32 kneg, {_half_const(128):#x};",
        "mul.lo.u32 r10, $4, $6;",
        "mul.lo.u32 r11, $5, $7;",
        f"and.b32 m0, r10, {FITQ_SYAV_MASK:#x};",
        f"and.b32 m1, r11, {FITQ_SYAV_MASK:#x};",
        "mad.lo.u32 r0, m0, 17, r10;",
        "mad.lo.u32 r1, m1, 17, r11;",
        "prmt.b32 p0, r0, kexp, 0x4140;",
        "prmt.b32 p1, r0, kexp, 0x4342;",
        "prmt.b32 p2, r1, kexp, 0x4140;",
        "prmt.b32 p3, r1, kexp, 0x4342;",
        "add.rn.f16x2 $0, p0, kneg;",
        "add.rn.f16x2 $1, p1, kneg;",
        "add.rn.f16x2 $2, p2, kneg;",
        "add.rn.f16x2 $3, p3, kneg;",
        "}",
    ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [
            Uint32(x0).ir_value(loc=loc, ip=ip),
            Uint32(x1).ir_value(loc=loc, ip=ip),
            Uint32(k0).ir_value(loc=loc, ip=ip),
            Uint32(k1).ir_value(loc=loc, ip=ip),
        ],
        "\n".join(lines),
        "=&r,=&r,=&r,=&r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_syav_windows_to_s8x4x2_pair(
    x0_0: Uint32,
    x1_0: Uint32,
    x0_1: Uint32,
    x1_1: Uint32,
    k0: Uint32,
    k1: Uint32,
    *,
    loc=None,
    ip=None,
):
    """4-way interleaved SyAv decode for two K16 rows -> ``(b0_q0, b1_q0, b0_q1, b1_q1)``."""
    lines = [
        "{ .reg .b32 r10, r11, r12, r13, m0, m1, m2, m3, r0, r1, r2, r3;",
        "mul.lo.u32 r10, $4, $8;",
        "mul.lo.u32 r11, $5, $9;",
        "mul.lo.u32 r12, $6, $8;",
        "mul.lo.u32 r13, $7, $9;",
        f"and.b32 m0, r10, {FITQ_SYAV_MASK:#x};",
        f"and.b32 m1, r11, {FITQ_SYAV_MASK:#x};",
        f"and.b32 m2, r12, {FITQ_SYAV_MASK:#x};",
        f"and.b32 m3, r13, {FITQ_SYAV_MASK:#x};",
        "mad.lo.u32 r0, m0, 17, r10;",
        "mad.lo.u32 r1, m1, 17, r11;",
        "mad.lo.u32 r2, m2, 17, r12;",
        "mad.lo.u32 r3, m3, 17, r13;",
        "xor.b32 $0, r0, 0x80808080;",
        "xor.b32 $1, r1, 0x80808080;",
        "xor.b32 $2, r2, 0x80808080;",
        "xor.b32 $3, r3, 0x80808080;",
        "}",
    ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [
            Uint32(x0_0).ir_value(loc=loc, ip=ip),
            Uint32(x1_0).ir_value(loc=loc, ip=ip),
            Uint32(x0_1).ir_value(loc=loc, ip=ip),
            Uint32(x1_1).ir_value(loc=loc, ip=ip),
            Uint32(k0).ir_value(loc=loc, ip=ip),
            Uint32(k1).ir_value(loc=loc, ip=ip),
        ],
        "\n".join(lines),
        "=&r,=&r,=&r,=&r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


# ---------------------------------------------------------------------------
# Experimental Q codes (#751 / #752): Q2 and Q3 value functions at 2 and 3 bits
# ---------------------------------------------------------------------------
#
# Format contract: ``fitq-q2-k2/format/FORMAT.md`` (frozen: bit layout, constants,
# value functions, code ids, delta, centre; ``unit`` is NOT frozen and never
# appears in a kernel: it rides the bound row-scale table, see
# ``mixed_trellis.fitq_q_bound_row_scales``).
#
#   K = 2 tile (16 words):  T[j] = C[j]                               (the t2 layout)
#   K = 3 tile (24 words):  T[3g] = C[2g], T[3g+1] = F[g], T[3g+2] = C[2g+1]
#   x_t = low32((C[j-1]:C[j]) >> 8*(3 - i)),  j = t >> 2,  i = t & 3
#   A = x*K0[i]; c = (A & m) + ((A >> 4) & m)  [+ (x*K1[i] & m) for Q3],  m = 0x0F0F0F0F
#   f = (F[t >> 3] >> (t & 7)) & 0x01010101;  q = c + delta*f
#
# Lane ``l`` holds steps ``2l`` and ``2l + 1``. Fragments are the exact integers
# ``2q - 2*centre`` (as fitq_t4): |fragment| <= 53, so they are exact in FP16
# and fit INT8 with a zero point of exactly zero. The row factor is
# ``fp32(srow) * unit / 2``.
FITQ_Q2K2 = "fitq_q2k2"
FITQ_Q2K3 = "fitq_q2k3"
FITQ_Q3K2 = "fitq_q3k2"
FITQ_Q3K3 = "fitq_q3k3"
FITQ_FQ2 = "fitq_fq2"
FITQ_FQ3 = "fitq_fq3"
# code -> (code id, uses the second multiply (Q3), K, delta, 2 * centre)
FITQ_Q_SPECS = {
    FITQ_FQ2: (2020, True, 2, 0, 45),
    FITQ_FQ3: (2030, False, 3, 8, 38),
    FITQ_Q2K2: (1022, False, 2, 0, 30),
    FITQ_Q2K3: (1023, False, 3, 6, 36),
    FITQ_Q3K2: (1032, True, 2, 0, 45),
    FITQ_Q3K3: (1033, True, 3, 8, 53),
}


FITQ_A16_CODES = {layout.code: layout for layout in FITQ_A16_LAYOUTS.values()}
FITQ_Q_SPECS.update({
    spec.code: (key, spec.q3, spec.words / 8, spec.delta, spec.centre2)
    for key, spec in FITQ_A16_LAYOUTS.items()
})


# Dense-only 5.5 bpw. Keep this out of the routed pair allowlist.
FITQ_A16_CODES["fitq_q3k5p5"] = FitqA16Layout("fitq_q3k5p5", 6, 24, 4, True, 3, 4, 195)


def fitq_a16_codes(base, lane: Int32, kind: str, *, global_tile: bool = False):
    """Two steps from a shared or global tile, packed in the Q consumer's register order."""
    spec = FITQ_A16_CODES[kind]
    step, fine_bits = spec.step, spec.fine
    w0, w1, w2, o0, o1, cross = _ring_layout(lane, step)

    def load(index):
        if global_tile:
            return ld_global_nc_u32(base + index.to(Int64) * Int64(4))
        return ld_shared_u32(base + index * Int32(4))

    a, b = load(w0), load(w1)
    x0 = _funnel_left(a, b, o0)
    if step == 8:
        x1 = _funnel_left(a, b, o1)
    else:
        c = load(w2)
        x1 = _funnel_left(cutlass.select_(cross, b, a), cutlass.select_(cross, c, b), o1)

    fine = Uint32(0)
    if fine_bits == 2:
        fine = load(Int32(2 * step) + (lane >> Int32(1))) >> ((lane & Int32(1)) * Int32(4))
    elif fine_bits == 4:
        fine = load(Int32(2 * step) + lane)
    elif fine_bits == 3:
        # Six fields use the low six bits of three bytes. The last
        # two are the concatenation of their three high pairs.
        start = Int32(2 * step) + (lane >> Int32(2)) * Int32(3)
        u, v, w = load(start), load(start + Int32(1)), load(start + Int32(2))
        mask = Uint32(0x03030303)
        high = ((u >> 6) & mask) | ((v >> 4) & (mask << 2)) | ((w >> 2) & (mask << 4))
        pair = lane & Int32(3)
        fine = cutlass.select_(pair < Int32(2), cutlass.select_(pair == Int32(0), u, v),
                               cutlass.select_(pair == Int32(2), w, high))

    odd = (lane & Int32(1)) != Int32(0)
    result = []
    for i, x in enumerate((x0, x1)):
        if spec.window < 32:
            x = x & Uint32((1 << spec.window) - 1)
        a = x * cutlass.select_(odd, Uint32(FITQ_K0[i + 2]), Uint32(FITQ_K0[i]))
        mask = Uint32(0x0f0f0f0f)
        q = (a & mask) + ((a >> 4) & mask)
        if spec.q3:
            b = x * cutlass.select_(odd, Uint32(FITQ_K1[i + 2]), Uint32(FITQ_K1[i]))
            q = q + (b & mask)
        if fine_bits:
            field = (fine >> (i * fine_bits)) & Uint32(0x01010101 * ((1 << fine_bits) - 1))
            q = q * Uint32(spec.scale) + field * Uint32(spec.delta)
        # K5 keeps q (max 229), as doubling would overflow a byte.
        result.append(q * Uint32(2) if spec.q3 and spec.centre2 <= 127 else q)
    return tuple(result)


def fitq_native_s8(base, lane: Int32, kind: str, *, global_tile: bool = False):
    """Exact IMMA words for contiguous coarse/fine streams. Wide codes
    store q - floor(centre) and require a per-block integer correction."""
    spec = FITQ_A16_CODES[kind]
    a, b = fitq_a16_codes(base, lane, kind, global_tile=global_tile)
    if not spec.q3:
        a, b = a + a, b + b
    centre = spec.centre2 if spec.centre2 <= 127 else spec.centre2 // 2
    bias = Uint32((128 - centre) * 0x01010101)
    sign = Uint32(0x80808080)
    return (a + bias) ^ sign, (b + bias) ^ sign


def is_fitq_q(codebook) -> bool:
    """True for a routed Q code with a runtime output unit."""
    return isinstance(codebook, str) and codebook in FITQ_Q_SPECS


def fitq_q_lane_words(lane: Int32, kind: str):
    """Tile word indices ``(previous coarse, coarse, fine)`` of one lane (``fine`` is None at K = 2).

    FITQ 2.0 fq3 appends eight fine words after the sixteen coarse words.
    In the earlier K = 3 layout the three words are consecutive in the tile, cyclically: ``T[3g-1], T[3g], T[3g+1]`` for an
    even group ``j = 2g`` and ``T[3g], T[3g+1], T[3g+2]`` (coarse last) for an odd one."""
    group = lane >> Int32(1)
    if FITQ_Q_SPECS[kind][2] == 2:
        return (group + Int32(15)) & Int32(15), group, None
    if kind == FITQ_FQ3:
        return (group + Int32(15)) & Int32(15), group, Int32(16) + (lane >> Int32(2))
    g3 = (lane >> Int32(2)) * Int32(3)
    odd_group = group & Int32(1)
    previous = g3 + odd_group - Int32(1)
    previous = previous + Int32(24) * (previous < Int32(0)).to(Int32)
    return previous, g3 + odd_group * Int32(2), g3 + Int32(1)


def fitq_q_lane_consts(lane: Int32, kind: str, lean: bool = False):
    """Hoisted per-lane decode constants ``(k0_0, k0_1, k1_0, k1_1, sh0, sh1, fsh)`` of a Q code.

    ``k1_*`` are ``2 * K1`` (mod 2^32) so ``(x * k1) & 0x1E1E1E1E`` is twice the Q3 term; they are None for
    Q2. ``fsh`` is the fine shift of step ``2l`` (None at K = 2).

    ``lean`` keeps one value in a register, ``fsh`` at K = 3 and ``sh1`` at K = 2 (the rest None): the
    decode then selects its multipliers and shifts from immediates on the lane parity (a few more
    instructions for five or six fewer registers held across the K loop: the widest warp-specialized
    shapes)."""
    _, q3, k, _, _ = FITQ_Q_SPECS[kind]
    odd = (lane & Int32(1)) != Int32(0)
    if lean:
        if k == 3:
            return (None, None, None, None, None, None, (lane & Int32(3)) << Int32(1))
        return (None, None, None, None, None, cutlass.select_(odd, Int32(0), Int32(16)), None)
    k0_0 = cutlass.select_(odd, Uint32(FITQ_K0[2]), Uint32(FITQ_K0[0]))
    k0_1 = cutlass.select_(odd, Uint32(FITQ_K0[3]), Uint32(FITQ_K0[1]))
    k1_0 = k1_1 = None
    if q3:
        d = [(2 * v) & 0xFFFFFFFF for v in FITQ_K1]
        k1_0 = cutlass.select_(odd, Uint32(d[2]), Uint32(d[0]))
        k1_1 = cutlass.select_(odd, Uint32(d[3]), Uint32(d[1]))
    sh0 = cutlass.select_(odd, Int32(8), Int32(24))
    sh1 = cutlass.select_(odd, Int32(0), Int32(16))
    fsh = (lane & Int32(3)) << Int32(1) if k == 3 else None
    return k0_0, k0_1, k1_0, k1_1, sh0, sh1, fsh


def _fitq_q_code_ptx(kind: str, ops: dict[str, str], interleave: bool = True) -> tuple[list[str], list[str]]:
    """PTX computing both steps' packed codes into ``r0`` / ``r1`` (registers x*, A*, t*, B*, fs, f* declared by
    the caller): Q2 codes leave ``q`` per byte, Q3 codes leave ``2q`` (the doubled Q3 term and fine bits).
    Returned in two parts: everything (interleaved), or the lines up to ``r0`` and the lines of ``r1``.

    ``interleave`` alternates the two steps' instructions (two independent chains for the scheduler);
    off, step 1 follows step 0, which holds fewer values live (the wide warp-specialized K loops)."""
    _, q3, k, delta, _ = FITQ_Q_SPECS[kind]
    if k == 3 and not q3 and delta % 2:
        raise ValueError("Q2 fine delta must be even")
    steps = []
    lean = bool(ops.get("lean"))

    def mul(dst: str, x: str, operand: str) -> list[str]:
        if not operand.startswith("selp:"):
            return [f"mul.lo.u32 {dst}, {x}, {operand};"]
        even, odd = operand[5:].split(",")
        return [f"selp.u32 km, {even}, {odd}, pe;", f"mul.lo.u32 {dst}, {x}, km;"]

    for s in range(2):
        lines = [f"shf.r.wrap.b32 x{s}, {ops['coarse']}, {ops['prev']}, {ops[f'sh{s}']};"]
        lines += mul(f"A{s}", f"x{s}", ops[f"k0_{s}"])
        if q3:
            lines += mul(f"B{s}", f"x{s}", ops[f"k1_{s}"])
        lines += [
            f"shr.u32 t{s}, A{s}, 4;",
            f"and.b32 t{s}, t{s}, 0x0f0f0f0f;",
            f"mad.lo.u32 r{s}, t{s}, 0xfffffff1, A{s};",
        ]
        if k == 3:
            # f0 holds the fine bit of each value, f1 twice the bit.
            lines.append(f"and.b32 f{s}, fs, {0x01010101 << s:#x};")
        if q3:
            lines.append(f"and.b32 B{s}, B{s}, 0x1e1e1e1e;")
            if k == 3:
                lines.append(f"mad.lo.u32 B{s}, f{s}, {(2 * delta) >> s}, B{s};")
            lines.append(f"mad.lo.u32 r{s}, r{s}, 2, B{s};")
        elif k == 3:
            lines.append(f"mad.lo.u32 r{s}, f{s}, {delta >> s}, r{s};")
        steps.append(lines)
    head = [f"shr.u32 fs, {ops['fine']}, {ops['fsh']};"] if k == 3 else []
    if lean:
        if interleave:
            raise ValueError("the lean Q decode is sequential")
        if ops["sh1"] == "ksh1":
            # K = 3: the lane parity is bit 1 of fsh = 2 * (lane & 3).
            pre = [f"and.b32 ksh, {ops['fsh']}, 2;", "setp.eq.u32 pe, ksh, 0;",
                   "selp.u32 ksh1, 16, 0, pe;", "selp.u32 ksh, 24, 8, pe;"]
        else:
            pre = [f"setp.ne.u32 pe, {ops['sh1']}, 0;", f"add.u32 ksh, {ops['sh1']}, 8;"]
        head = pre + head
    if interleave:
        return head + [line for pair in zip(*steps) for line in pair], []
    return head + steps[0], steps[1]


_FITQ_Q_REGS = (".reg .b32 x0, x1, A0, A1, B0, B1, t0, t1, r0, r1, fs, f0, f1, p0, p1, p2, p3, kexp, kneg, km, ksh, ksh1;"
                " .reg .pred pe;")


def _fitq_q_inputs(prev, coarse, fine, consts, kind, first: int, loc, ip):
    """Inline-asm inputs and operand names of one Q decode (operands start at ``$first``)."""
    _, q3, k, _, _ = FITQ_Q_SPECS[kind]
    k0_0, k0_1, k1_0, k1_1, sh0, sh1, fsh = consts
    lean = k0_0 is None
    named = [("prev", Uint32(prev)), ("coarse", Uint32(coarse))]
    if sh1 is not None:
        named.append(("sh1", Int32(sh1)))
    if not lean:
        named += [("k0_0", Uint32(k0_0)), ("k0_1", Uint32(k0_1)), ("sh0", Int32(sh0))]
        if q3:
            named += [("k1_0", Uint32(k1_0)), ("k1_1", Uint32(k1_1))]
    if k == 3:
        named += [("fine", Uint32(fine)), ("fsh", Int32(fsh))]
    ops = {name: f"${first + i}" for i, (name, _) in enumerate(named)}
    if lean:
        # Multipliers and sh0 come from immediates under the lane-parity predicate (sh1 != 0: even lane).
        d = [(2 * v) & 0xFFFFFFFF for v in FITQ_K1]
        ops["lean"] = True
        ops["sh0"] = "ksh"
        ops.setdefault("sh1", "ksh1")
        for i in range(2):
            ops[f"k0_{i}"] = f"selp:{FITQ_K0[i]:#x},{FITQ_K0[2 + i]:#x}"
            ops[f"k1_{i}"] = f"selp:{d[i]:#x},{d[2 + i]:#x}"
    return [value.ir_value(loc=loc, ip=ip) for _, value in named], ops


@dsl_user_op
def fitq_q_to_half2x4(prev: Uint32, coarse: Uint32, fine, consts, kind: str, interleave: bool = True,
                      *, loc=None, ip=None):
    """One lane's two Q-code steps as four exact FP16 pairs of ``2q - 2*centre``.

    Outputs are ``(step 0 values 0-1, step 0 values 2-3, step 1 values 0-1, step 1 values 2-3)``, the order of
    :func:`fitq_split_to_half2x4`. Q2 codes hold ``q`` per byte and take the factor two from the FP16 exponent
    (``0x68``: ``2048 + 2q``, their ``2*centre`` is even); Q3 codes hold ``2q`` (``0x64``: ``1024 + 2q``)."""
    _, q3, _, _, centre2 = FITQ_Q_SPECS[kind]
    inputs, ops = _fitq_q_inputs(prev, coarse, fine, consts, kind, 4, loc, ip)
    if q3:
        kexp, kneg = 0x64646464, _half_const(centre2)
    else:
        kexp, kneg = 0x68686868, (0xE800 | (centre2 // 2)) * 0x10001
    lines = ["{ " + _FITQ_Q_REGS, f"mov.b32 kexp, {kexp:#x};", f"mov.b32 kneg, {kneg:#x};"]
    interleave = bool(interleave) and not ops.get("lean")
    code, code_step1 = _fitq_q_code_ptx(kind, ops, interleave)
    if interleave:
        lines += code + [
            "prmt.b32 p0, r0, kexp, 0x4140;",
            "prmt.b32 p1, r0, kexp, 0x4342;",
            "prmt.b32 p2, r1, kexp, 0x4140;",
            "prmt.b32 p3, r1, kexp, 0x4342;",
            "add.rn.f16x2 $0, p0, kneg;",
            "add.rn.f16x2 $1, p1, kneg;",
            "add.rn.f16x2 $2, p2, kneg;",
            "add.rn.f16x2 $3, p3, kneg;",
        ]
    else:
        # Step 0 finishes (its two FP16 pairs written) before step 1 starts.
        lines += code + [
            "prmt.b32 p0, r0, kexp, 0x4140;",
            "add.rn.f16x2 $0, p0, kneg;",
            "prmt.b32 p1, r0, kexp, 0x4342;",
            "add.rn.f16x2 $1, p1, kneg;",
        ] + code_step1 + [
            "prmt.b32 p2, r1, kexp, 0x4140;",
            "add.rn.f16x2 $2, p2, kneg;",
            "prmt.b32 p3, r1, kexp, 0x4342;",
            "add.rn.f16x2 $3, p3, kneg;",
        ]
    lines.append("}")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4), inputs, "\n".join(lines),
        "=&r,=&r,=&r,=&r," + ",".join(["r"] * len(inputs)), has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def fitq_q_to_s8x4x2(prev: Uint32, coarse: Uint32, fine, consts, kind: str, *, loc=None, ip=None):
    """One lane's two Q-code steps as exact signed INT8x4 words ``2q - 2*centre`` in IMMA B-fragment order
    (word ``h`` = step ``h``). ``|2q - 2*centre| <= 53``: no zero point and no weight error."""
    _, q3, _, _, centre2 = FITQ_Q_SPECS[kind]
    inputs, ops = _fitq_q_inputs(prev, coarse, fine, consts, kind, 2, loc, ip)
    bias = (128 - centre2) * 0x01010101
    lines = ["{ " + _FITQ_Q_REGS]
    code0, code1 = _fitq_q_code_ptx(kind, ops, not ops.get("lean"))
    lines += code0 + code1
    if q3:
        lines += [f"add.u32 r0, r0, {bias:#x};", f"add.u32 r1, r1, {bias:#x};"]
    else:
        lines += [f"mad.lo.u32 r0, r0, 2, {bias:#x};", f"mad.lo.u32 r1, r1, 2, {bias:#x};"]
    lines += ["xor.b32 $0, r0, 0x80808080;", "xor.b32 $1, r1, 0x80808080;", "}"]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]), inputs, "\n".join(lines),
        "=&r,=&r," + ",".join(["r"] * len(inputs)), has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)))


@dsl_user_op
def fitq_q_to_codes(prev: Uint32, coarse: Uint32, fine, consts, kind: str, interleave: bool = True,
                    *, loc=None, ip=None):
    """One lane's two Q-code steps as packed u8x4 code words ``(r0, r1)``: ``q`` per byte for Q2 codes, ``2q``
    for Q3 codes (the input of :func:`fitq_q_codes_to_half2x4`). The cooperative kernel decodes in two stages:
    this at B-register load, the FP16 conversion in its K loop."""
    inputs, ops = _fitq_q_inputs(prev, coarse, fine, consts, kind, 2, loc, ip)
    code0, code1 = _fitq_q_code_ptx(kind, ops, bool(interleave) and not ops.get("lean"))
    lines = ["{ " + _FITQ_Q_REGS] + code0 + code1 + ["mov.b32 $0, r0;", "mov.b32 $1, r1;", "}"]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]), inputs, "\n".join(lines),
        "=&r,=&r," + ",".join(["r"] * len(inputs)), has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)))


@dsl_user_op
def fitq_q_codes_to_half2x4(r0: Uint32, r1: Uint32, kind: str, *, loc=None, ip=None):
    """:func:`fitq_q_to_codes` words as four exact FP16 pairs of ``2q - 2*centre``."""
    if kind in FITQ_PLANAR:
        q3, centre2 = True, FITQ_A16_CODES[kind].centre2
    else:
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
