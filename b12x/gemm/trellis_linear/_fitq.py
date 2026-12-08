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


@dsl_user_op
def fitq_split_to_half2x4(coarse: Uint32, previous: Uint32, fine: Uint32, odd: Int32,
                          kind: str, *, loc=None, ip=None):
    """One lane's two split-trellis steps as four exact FP16 pairs."""
    t4 = kind == FITQ_T4
    lines = [
        "{ .reg .b32 z, m, sh, x, k, A, B, t, c, f, r, p, kneg;",
        "mov.b32 z, 0;",
        f"mov.b32 kneg, {_half_const(FITQ_CENTRE2[kind]):#x};",
        "neg.s32 m, $7;",
        "and.b32 sh, m, 16;",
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
            "and.b32 A, A, 0x0f0f0f0f;",
            "and.b32 t, t, 0x0f0f0f0f;",
            "and.b32 B, B, 0x0f0f0f0f;",
            "add.u32 c, A, t;",
            "add.u32 c, c, B;",
        ]
        if t4:
            lines += [
                "and.b32 t, m, 4;",
                f"or.b32 t, t, {2 * step};",
                "shr.u32 f, $6, t;",
                "and.b32 f, f, 0x03030303;",
                "shl.b32 f, f, 2;",
                "add.u32 r, c, f;",
            ]
        else:
            lines += [
                f"shr.u32 f, $6, {4 * step};",
                "and.b32 f, f, 0x0f0f0f0f;",
                "shl.b32 c, c, 2;",
                "mad.lo.u32 r, f, 3, c;",
            ]
        for pair, selector in enumerate((0x4140, 0x4342)):
            lines += [
                f"prmt.b32 p, r, z, {selector:#x};",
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


def fitq_lane_tile_words(kind: str) -> int:
    """Words of one tile: the stream a lane holds when it decodes a whole tile."""
    return 8 * FITQ_BITS[kind]


def fitq_lane_pack(tiles, input_features: int, output_features: int, kind: str, sharded_side: int):
    """Tile bytes of a native payload in the ``fitq_lane="packed"`` load order.

    A pure byte permutation inside each warp tile (32 consecutive tiles: 128
    outputs x 64 inputs): 16-byte piece ``p`` of the tile lane ``l`` owns moves
    to ``(32*p + l) * 16``, so each of the lane kernel's load instructions reads
    512 contiguous bytes (the TensorFold FITQ load order). ``tiles`` is the
    payload without its row-scale tail, as a NumPy ``uint8`` array.
    """
    pieces = FITQ_BITS[kind] * 2
    if sharded_side == 1:
        lead = (output_features // 128, input_features // 64)
    else:
        lead = (input_features // 128, output_features // 128, 2)
    # Native order inside a warp tile: input tile t (4), output tile nu (8); lane = 4*nu + t.
    view = tiles.reshape(*lead, 4, 8, pieces, 16)
    axes = tuple(range(len(lead)))
    n = len(lead)
    return view.transpose(*axes, n + 2, n + 1, n, n + 3).reshape(-1).copy()


def fitq_lane_step_words(step: int, kind: str):
    """Tile word indices ``(coarse, previous coarse, fine)`` of trellis step ``step``."""
    group, phase = step >> 2, step & 3
    previous = (group + 15) & 15
    if kind == FITQ_T4:
        return 2 * group, 2 * previous, 2 * group + 1
    return 3 * group, 3 * previous, 3 * group + 1 + (phase >> 1)


@dsl_user_op
def fitq_lane_step_to_half2x2(coarse: Uint32, previous: Uint32, fine: Uint32,
                              phase: int, kind: str, *, loc=None, ip=None):
    """One split-trellis step (four values) as two exact FP16 pairs.

    ``phase`` is the step index modulo four, a compile-time constant: the
    coarse window, both multipliers and the fine shift are immediates, so a
    lane that holds a whole tile needs no neighbour lane. Same values as
    :func:`fitq_split_to_half2x4`.
    """
    lines = [
        "{ .reg .b32 z, x, A, B, t, c, f, r, p, kneg;",
        "mov.b32 z, 0;",
        f"mov.b32 kneg, {_half_const(FITQ_CENTRE2[kind]):#x};",
        "mov.b32 x, $2;" if phase == 3 else f"shf.r.wrap.b32 x, $2, $3, {24 - 8 * phase};",
        f"mul.lo.u32 A, x, {FITQ_K0[phase]:#x};",
        f"mul.lo.u32 B, x, {FITQ_K1[phase]:#x};",
        "shr.u32 t, A, 4;",
        "and.b32 A, A, 0x0f0f0f0f;",
        "and.b32 t, t, 0x0f0f0f0f;",
        "and.b32 B, B, 0x0f0f0f0f;",
        "add.u32 c, A, t;",
        "add.u32 c, c, B;",
    ]
    if kind == FITQ_T4:
        lines += [
            f"shr.u32 f, $4, {2 * phase};",
            "and.b32 f, f, 0x03030303;",
            "shl.b32 f, f, 2;",
            "add.u32 r, c, f;",
        ]
    else:
        lines += [
            f"shr.u32 f, $4, {4 * (phase & 1)};",
            "and.b32 f, f, 0x0f0f0f0f;",
            "shl.b32 c, c, 2;",
            "mad.lo.u32 r, f, 3, c;",
        ]
    for pair, selector in enumerate((0x4140, 0x4342)):
        lines += [
            f"prmt.b32 p, r, z, {selector:#x};",
            "mad.lo.u32 p, p, 2, 0x64006400;",
            f"add.rn.f16x2 ${pair}, p, kneg;",
        ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Uint32(coarse).ir_value(loc=loc, ip=ip), Uint32(previous).ir_value(loc=loc, ip=ip),
         Uint32(fine).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def fitq_plain8_word_to_half2x2(word: Uint32, *, loc=None, ip=None):
    """One plain8 tile word (four values) as two exact FP16 pairs of ``u - 128``."""
    lines = ["{ .reg .b32 k, p, kneg;", "mov.b32 k, 0x64646464;",
             f"mov.b32 kneg, {_half_const(128):#x};"]
    for pair, selector in enumerate((0x4140, 0x4342)):
        lines += [f"prmt.b32 p, $2, k, {selector:#x};", f"add.rn.f16x2 ${pair}, p, kneg;"]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2), [Uint32(word).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(2))


def fitq_lane_step(words, step: int, kind: str):
    """Step ``step`` (values ``4*step .. 4*step+3``) of a tile a lane holds as ``words``."""
    if kind == FITQ_PLAIN8:
        return fitq_plain8_word_to_half2x2(words[step])
    coarse, previous, fine = fitq_lane_step_words(step, kind)
    return fitq_lane_step_to_half2x2(words[coarse], words[previous], words[fine], step & 3, kind)


@dsl_user_op
def _shfl_idx(value: Uint32, lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(value).ir_value(loc=loc, ip=ip), Int32(lane).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def fitq_t4_own_word_to_half2x4(word: Uint32, lane: Int32):
    """fitq_t4 from the K4 staging: every lane of the warp holds ``T[lane]``."""
    even = lane & Int32(30)
    coarse = _shfl_idx(word, even)
    previous = _shfl_idx(word, (even + Int32(30)) & Int32(31))
    fine = _shfl_idx(word, even | Int32(1))
    return fitq_split_to_half2x4(coarse, previous, fine, lane & Int32(1), FITQ_T4)


def fitq_t6_pair_words_to_half2x4(w0: Uint32, w1: Uint32, lane: Int32):
    """fitq_t6 from the K6 staging: lane holds ``T[3j + (l & 1)]`` and the next word."""
    even = lane & Int32(30)
    coarse = _shfl_idx(w0, even)
    previous = _shfl_idx(w0, (even + Int32(30)) & Int32(31))
    return fitq_split_to_half2x4(coarse, previous, w1, lane & Int32(1), FITQ_T6)
