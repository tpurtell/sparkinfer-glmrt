"""FITQ 2.0 decode primitives in the 2.0 in-tile value order (#1030 design section 3, option C).

Storage (FITQ 2.0): a matrix ``[N, K]`` is ``streams`` U32 ``[K/16, N/16, W]``; tile ``(ti, tj)`` covers inputs
``16*ti..+15`` and outputs ``16*tj..+15``. Value ``p`` of a tile is output ``p >> 4``, input ``p & 15``, so step
``t`` (values ``4t..4t+3``) is output ``t >> 2``, inputs ``4(t & 3)..+3``. Words are planar for every code: the coarse
ring ``C[0 .. 2kS-1]``, then the fine words ``F``. Code math, units and centres are contract #1005's (sections 3-4).
Decoded values are in the rotated basis; the input and output Hadamards (128 wide, Ask #327) stay outside.

Lane mapping: lane ``l`` with ``g = l >> 2``, ``c = l & 3`` decodes steps ``8g + c`` (physical output ``2g``, MMA
n-half 0) and ``8g + 4 + c`` (output ``2g + 1``, n-half 1), inputs ``4c .. 4c+3``. Both steps share the phase ``c``,
so one multiplier pair and one coarse shift serve both.

- bf16 ``m16n8k16``: half ``h`` takes ``b0`` = inputs ``(4c, 4c+1)``, ``b1`` = ``(4c+2, 4c+3)``. The A operand for
  logical ``k`` must hold physical input ``FITQ2_A16_K_PERM[k]``: the lane's activation registers are one 8-byte
  load of inputs ``4c..4c+3`` per row (:func:`fitq2_a16_regs`).
- INT8 ``m16n8k32``: a step word is a B register (tile ``ti`` gives ``b0``, ``ti + 1`` gives ``b1``) and activations
  keep their natural order.
- Epilogue: the lane's accumulators of the two n-halves cover physical outputs ``4c .. 4c+3``
  (:func:`fitq2_epilogue_quad`, one ``load_srow_quad``).

Fragments are exact integers: ``2q - 2*centre`` (fq6: ``q - 120``; plain8: ``u - 128``) in BF16, with the row factor
``fp32(s_row[n]) * unit / 2`` (fq6: ``* unit``; plain8: ``s_row[n]``). INT8 holds the same where it fits a byte;
fq5 and fq5p5 hold ``q - floor(centre)`` and need the half-unit term per block.

plain8 is staged by the loader in lane order: byte ``8l + 4h + v`` of a tile is output ``16tj + 8h + g``, input
``16ti + 4c + v`` (one 8-byte load per lane). It uses contiguous n-halves (n-half ``h`` column ``j`` is output ``8h + j``), so
the plain8 kernels store output pairs. CPU oracle: ``tests/_reference/fitq2_trellis.py``.
"""
from __future__ import annotations

import struct
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import ld_global_nc_u32, ld_global_nc_v2_u32, ld_shared_u32, ld_shared_v2_u32
from b12x.moe._shared.kernels.w4a16.fitq2_lowbit import FITQ2_LOW_CODES, fitq2_low_lane_consts

from ._fitq import (
    FITQ_K0,
    FITQ_K1,
    _funnel_left,
    _shfl_idx,
    fitq_plain8_to_bf16x2x4,
    fitq_plain8_to_s8x4x2,
)
from ._fitq_srow import load_srow_quad


class Fitq2Code(NamedTuple):
    """One FITQ 2.0 trellis code (contract #1005 section 3)."""
    name: str
    ks: int        # coarse bits per step
    window: int    # L, state bits
    coarse: int    # value function Q2, Q3 or Q4
    fine: int      # uncoded bits per value
    scale: int
    delta: int
    centre2: int   # twice the centre
    unit_bits: int

    @property
    def coarse_words(self) -> int:
        return 2 * self.ks

    @property
    def words(self) -> int:
        return 2 * self.ks + 8 * self.fine


FITQ2_CODES = {code.name: code for code in (
    Fitq2Code("fq2", 8, 32, 3, 0, 1, 0, 45, 0x3E004030),
    Fitq2Code("fq2p5", 10, 32, 3, 0, 1, 0, 45, 0x3E05617A),
    Fitq2Code("fq3", 8, 32, 2, 1, 1, 8, 38, 0x3E18A01C),
    Fitq2Code("fq3p5", 6, 24, 2, 2, 1, 4, 42, 0x3E14F4B8),
    Fitq2Code("fq4", 8, 32, 3, 2, 1, 4, 57, 0x3DF62ACF),
    Fitq2Code("fq4p5", 10, 32, 3, 2, 1, 4, 57, 0x3DFCE181),
    Fitq2Code("fq5", 8, 32, 3, 3, 4, 7, 229, 0x3D073D59),
    Fitq2Code("fq5p5", 6, 24, 3, 4, 3, 4, 195, 0x3D1DDC2B),
    Fitq2Code("fq6", 8, 32, 4, 4, 3, 4, 240, 0x3D116618),
)}
FITQ2_PLAIN8 = "plain8"
FITQ2_PLAIN8_WORDS = 64
# Logical k of the bf16 m16n8k16 A fragment -> physical input within a 16-wide chunk (what an ldmatrix path stages).
FITQ2_A16_K_PERM = (0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15)


def _fitq2_spec(kind: str):
    return FITQ2_LOW_CODES[kind] if kind in FITQ2_LOW_CODES else FITQ2_CODES[kind]


def fitq2_tile_words(kind: str) -> int:
    """U32 words of one 16x16 tile."""
    return FITQ2_PLAIN8_WORDS if kind == FITQ2_PLAIN8 else _fitq2_spec(kind).words


def fitq2_bf16_fragment(kind: str) -> tuple[int, int]:
    """``(multiplier, offset)``: the BF16 fragment is ``multiplier * q - offset``."""
    if kind == FITQ2_PLAIN8:
        return 1, 128
    if kind == "fq6":
        return 1, 120
    return 2, _fitq2_spec(kind).centre2


def fitq2_s8_fragment(kind: str) -> tuple[int, int]:
    """``(multiplier, offset)`` of the INT8 fragment (``q - floor(centre)`` for the codes whose doubled centre is
    above 127)."""
    if kind not in (FITQ2_PLAIN8, "fq6") and _fitq2_spec(kind).centre2 > 127:
        return 1, _fitq2_spec(kind).centre2 // 2
    return fitq2_bf16_fragment(kind)


def fitq2_output_unit_bits(kind: str) -> int:
    """FP32 bits of the factor that multiplies ``s_row`` for BF16 fragments: unit / 2, unit (fq6) or one (plain8)."""
    if kind == FITQ2_PLAIN8:
        return 0x3F800000
    bits = _fitq2_spec(kind).unit_bits
    return bits if kind == "fq6" else bits - (1 << 23)


def _sel4(c: Int32, values):
    a, b, d, e = (Uint32(v) for v in values)
    return cutlass.select_(c < Int32(2), cutlass.select_(c == Int32(0), a, b), cutlass.select_(c == Int32(2), d, e))


def _loader(base, global_tile: bool):
    """Scalar and 8-byte word loads from a tile base (global Int64 byte address or shared Int32 byte address)."""
    if global_tile:
        return (lambda i: ld_global_nc_u32(base + Int32(i).to(Int64) * Int64(4)),
                lambda i: ld_global_nc_v2_u32(base + Int32(i).to(Int64) * Int64(4)))
    return (lambda i: ld_shared_u32(base + Int32(i) * Int32(4)),
            lambda i: ld_shared_v2_u32(base + Int32(i) * Int32(4)))


def fitq2_k8_states(prev: Uint32, c0: Uint32, c1: Uint32, lane: Int32):
    """Coarse states of the lane's two steps for kS = 8 from ``C[2g-1], C[2g], C[2g+1]``: shift ``24 - 8c``."""
    shift = (lane & Int32(3)) * Int32(8) + Int32(8)
    return _funnel_left(prev, c0, shift), _funnel_left(c0, c1, shift)


def fitq2_prev_coarse(c1: Uint32, lane: Int32) -> Uint32:
    """``C[2g-1]``: the second coarse word of group ``g - 1`` (``C[15]`` for ``g = 0``), the one shuffle."""
    return _shfl_idx(c1, (lane + Int32(28)) & Int32(31))


def fitq2_ring_words(lane: Int32, ks: int):
    """Ring positions of the lane's two steps for any kS: per step ``(w, w_next, offset)``, the state being the
    32 stream bits from bit ``32*w + offset`` (low ``window`` bits kept)."""
    stream_bits, words = 64 * ks, 2 * ks
    t0 = (lane >> Int32(2)) * Int32(8) + (lane & Int32(3))
    out = []
    for h in range(2):
        a = (Int32(ks) * (t0 + Int32(4 * h + 1)) + Int32(stream_bits - 32)) % Int32(stream_bits)
        w = a >> Int32(5)
        out.append((w, (w + Int32(1)) % Int32(words), a & Int32(31)))
    return tuple(out)


def fitq2_lane_states(base, lane: Int32, kind: str, *, global_tile: bool = False):
    """Load one tile's words for this lane and return ``(x0, x1, f0, f1)``: the two steps' coarse states and their
    fine fields per byte (``Uint32(0)`` for codes without fine bits).

    kS = 8: one aligned 8-byte load of ``C[2g], C[2g+1]`` and one shuffle for ``C[2g-1]`` (all 32 lanes must call).
    kS = 6/10: four scalar ring loads. Fine words: fq3 ``F[g]``; f = 2 ``F[2g..2g+1]`` (one 8-byte load); fq5 group
    ``g``'s three words; f = 4 two of ``F[4g..4g+3]``."""
    spec = FITQ2_CODES[kind]
    load, load2 = _loader(base, global_tile)
    g, c = lane >> Int32(2), lane & Int32(3)
    if spec.ks == 8:
        c0, c1 = load2(g * Int32(2))
        x0, x1 = fitq2_k8_states(fitq2_prev_coarse(c1, lane), c0, c1, lane)
    else:
        states = []
        for w, w_next, offset in fitq2_ring_words(lane, spec.ks):
            states.append(_funnel_left(load(w), load(w_next), offset))
        x0, x1 = states
    if spec.window < 32:
        mask = Uint32((1 << spec.window) - 1)
        x0, x1 = x0 & mask, x1 & mask
    cw = Int32(spec.coarse_words)
    f0 = f1 = Uint32(0)
    if spec.fine == 1:
        word = load(cw + g)
        f0 = (word >> c) & Uint32(0x01010101)
        f1 = (word >> (c + Int32(4))) & Uint32(0x01010101)
    elif spec.fine == 2:
        w0, w1 = load2(cw + g * Int32(2))
        f0 = (w0 >> (c * Int32(2))) & Uint32(0x03030303)
        f1 = (w1 >> (c * Int32(2))) & Uint32(0x03030303)
    elif spec.fine == 4:
        first = cw + g * Int32(4) + (c >> Int32(1))
        shift = (c & Int32(1)) * Int32(4)
        f0 = (load(first) >> shift) & Uint32(0x0F0F0F0F)
        f1 = (load(first + Int32(2)) >> shift) & Uint32(0x0F0F0F0F)
    elif spec.fine == 3:
        start = cw + g * Int32(3)
        u0, u1, u2 = load(start), load(start + Int32(1)), load(start + Int32(2))
        seven = Uint32(0x07070707)
        # Step 8g + c: field c (fields 0..5 are 3 bits at 3*(i & 1) of word i >> 1).
        f0 = (cutlass.select_(c < Int32(2), u0, u1) >> ((c & Int32(1)) * Int32(3))) & seven
        # Step 8g + 4 + c: fields 4, 5 from u2; 6 and 7 gather the high bits of u0..u2.
        f6 = ((u0 >> 6) & Uint32(0x03030303)) | ((u1 >> 4) & Uint32(0x04040404))
        f7 = ((u1 >> 7) & Uint32(0x01010101)) | ((u2 >> 5) & Uint32(0x06060606))
        f1 = _sel4(c, (u2 & seven, (u2 >> 3) & seven, f6, f7))
    return x0, x1, f0, f1


def fitq2_lane_codes(x0: Uint32, x1: Uint32, f0: Uint32, f1: Uint32, lane: Int32, kind: str):
    """Packed u8x4 codes ``(r0, r1)`` of the lane's two steps: byte ``v`` = ``q`` of input ``4c + v`` (raw ``q``,
    no carry between bytes: ``q <= 240``)."""
    spec = FITQ2_CODES[kind]
    c = lane & Int32(3)
    k0 = _sel4(c, FITQ_K0)
    k1 = _sel4(c, FITQ_K1) if spec.coarse >= 3 else None
    mask = Uint32(0x0F0F0F0F)
    out = []
    for x, f in ((x0, f0), (x1, f1)):
        a = x * k0
        q = (a & mask) + ((a >> 4) & mask)
        if spec.coarse >= 3:
            b = x * k1
            q = q + (b & mask)
            if spec.coarse == 4:
                q = q + ((b >> 4) & mask)
        if spec.fine:
            q = q * Uint32(spec.scale) + f * Uint32(spec.delta)
        out.append(q)
    return tuple(out)


def fitq2_plain8_lane_words(base, lane: Int32, *, global_tile: bool = False):
    """The lane's two plain8 step words from a lane-order tile (one aligned 8-byte load)."""
    _, load2 = _loader(base, global_tile)
    return load2(lane * Int32(2))


@dsl_user_op
def fitq2_codes_to_bf16x2x4(r0: Uint32, r1: Uint32, kind: str, *, loc=None, ip=None):
    """Code words to the four exact BF16 B pairs ``(half 0 b0, half 0 b1, half 1 b0, half 1 b1)``.

    Each value goes through ``cvt.rn.bf16.s32`` (exact: ``|fragment| <= 240``)."""
    mul, offset = fitq2_bf16_fragment(kind)
    lines = ["{ .reg .b32 v; .reg .b16 lo, hi;"]
    for step in range(2):
        for pair in range(2):
            for half, reg in enumerate(("lo", "hi")):
                lines += [f"bfe.u32 v, ${4 + step}, {16 * pair + 8 * half}, 8;",
                          f"mad.lo.s32 v, v, {mul}, {-offset};", f"cvt.rn.bf16.s32 {reg}, v;"]
            lines.append(f"mov.b32 ${2 * step + pair}, {{lo, hi}};")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(r0).ir_value(loc=loc, ip=ip), Uint32(r1).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]), "=&r,=&r,=&r,=&r,r,r", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


def fitq2_codes_to_s8x4x2(r0: Uint32, r1: Uint32, kind: str):
    """Code words to the two exact INT8x4 B registers (half 0, half 1) of ``m16n8k32``: ``mul * q - offset`` per byte
    (``mul * q + 128 - offset`` stays in a byte, so the bias and the sign flip need no carry)."""
    mul, offset = fitq2_s8_fragment(kind)
    bias, sign = Uint32((128 - offset) * 0x01010101), Uint32(0x80808080)
    return tuple(((r * Uint32(mul) if mul != 1 else r) + bias) ^ sign for r in (r0, r1))


def fitq2_plain8_to_bf16x2x4(u0: Uint32, u1: Uint32):
    """plain8 lane words to the four BF16 B pairs of ``u - 128`` (same order as the trellis codes)."""
    return fitq_plain8_to_bf16x2x4(u0, u1)


def fitq2_plain8_to_s8x4x2(u0: Uint32, u1: Uint32):
    """plain8 lane words to the two INT8 B registers ``u - 128``."""
    return fitq_plain8_to_s8x4x2(u0, u1)


def fitq2_a16_lane_input(lane: Int32, k_tile) -> Int32:
    """First physical input ``16 * k_tile + 4c`` of the lane's bf16 A registers (rows ``g`` and ``g + 8``)."""
    return Int32(k_tile) * Int32(16) + (lane & Int32(3)) * Int32(4)


def fitq2_a16_regs(row_g, row_g8):
    """bf16 A registers from one 8-byte load per row of inputs ``4c..4c+3`` (``(lo, hi)`` u32 pairs):
    ``a0 = row g (4c, 4c+1)``, ``a1 = row g+8``, ``a2 = row g (4c+2, 4c+3)``, ``a3 = row g+8``."""
    return row_g[0], row_g8[0], row_g[1], row_g8[1]


def fitq2_output_col(lane: Int32, n_tile) -> Int32:
    """First physical output ``16 * n_tile + 4c`` of the lane's accumulators."""
    return Int32(n_tile) * Int32(16) + (lane & Int32(3)) * Int32(4)


def fitq2_epilogue_quad(half0, half1):
    """Accumulators ``(d0, d1, d2, d3)`` of n-half 0 and 1 to physical outputs ``4c..4c+3`` of rows ``g`` and
    ``g + 8``: half 0 holds outputs ``4c, 4c+2``, half 1 holds ``4c+1, 4c+3``."""
    return ((half0[0], half1[0], half0[1], half1[1]), (half0[2], half1[2], half0[3], half1[3]))


def fitq2_epilogue_factors(srow_ptr: Int64, col: Int32, kind: str):
    """The four FP32 output factors ``fp32(s_row[col + j]) * unit_factor`` (one ``load_srow_quad``)."""
    unit = Float32(struct.unpack("<f", struct.pack("<I", fitq2_output_unit_bits(kind)))[0])
    return tuple(Float32(s) * unit for s in load_srow_quad(srow_ptr, col))


# ------------------------------------------------------------------------------------------------- dense kernels
# The dense kernels (#1037) read FITQ 2.0 tiles. Their program keys stay the codebook ids
# (``fitq_t4`` = fq4, ``fitq_q4k6`` = fq6, ``fitq_plain8`` = plain8, the planar fq2 through fq3p5 and
# fq4p5 through fq5p5); tile sizes and the outer tile order are unchanged.
#
# Operand order. Every A16 consumer reads activations in the m16n8k16 logical k order, which the activation producer
# writes (:data:`FITQ2_A16_K_PERM` per 16-wide chunk), so A16 activation loads (ldmatrix or direct) are today's.
# INT8 consumers read natural order: the A8 quantizer of a producer-ordered BF16 input applies today's IMMA
# permutation (the inverse of :data:`FITQ2_A16_K_PERM`), and a quantizer of natural input stores natural bytes.
# Epilogues: MMA n-half ``h`` column ``j`` is physical output ``2j + h``, so a lane's accumulators ``(half, v)`` of
# an n16 tile are outputs ``4c + 2v + h`` (:func:`fitq2_epilogue_quad` order: ``h0v0, h1v0, h0v1, h1v1``). plain8's
# re-tile keeps contiguous n-halves (column ``j`` of half ``h`` is output ``8h + j``) and uses paired stores.
#
# Staged words. fq4 is staged by the loader per lane group ``g`` as ``C[2g], C[2g+1], F[2g], F[2g+1]`` (a whole-word
# reorder, no format change), so a lane's four words are one aligned 16 bytes. fq6 is staged by the
# loader with the whole-word interleave :data:`FITQ2_FQ6_STAGED_ORDER` (#1036 ``c_il``; no format change): per lane
# group ``g`` the words ``C[2g], C[2g+1], F[4g], F[4g+2], F[4g+1], F[4g+3]``, so a lane reads ``C[2g..2g+1]`` and
# ``F[4g + (c >> 1)], F[4g + 2 + (c >> 1)]`` with two 8-byte loads (shared by both dense C5 and routed C6 under
# ``fitq_q4k6``). plain8 tiles are the lane-order re-tile (staged word ``2l + h`` is 2.0 step word ``32h + l``).
FITQ2_DENSE_CODE = {
    "fitq_fq0p5": "fq0p5", "fitq_fq0p75": "fq0p75", "fitq_fq1": "fq1",
    "fitq_fq1p25": "fq1p25", "fitq_fq1p5": "fq1p5", "fitq_fq1p75": "fq1p75",
    "fitq_fq2": "fq2", "fitq_q3k2p5": "fq2p5", "fitq_fq3": "fq3", "fitq_q2k3p5": "fq3p5",
    "fitq_t4": "fq4", "fitq_q4k6": "fq6", "fitq_q3k4p5": "fq4p5", "fitq_q3k5": "fq5",
    "fitq_q3k5p5": "fq5p5",
}
FITQ2_FQ6_STAGED_ORDER = tuple(w for g in range(8) for w in (2 * g, 2 * g + 1, 16 + 4 * g, 18 + 4 * g,
                                                              17 + 4 * g, 19 + 4 * g))
FITQ2_FQ4_STAGED_ORDER = tuple(w for g in range(8) for w in (2 * g, 2 * g + 1, 16 + 2 * g, 17 + 2 * g))
_FITQ2_T4, _FITQ2_Q4K6, _FITQ2_PLAIN8 = "fitq_t4", "fitq_q4k6", "fitq_plain8"
_FITQ2_FQ6_SCK = tuple(3 * (a + b) & 0xFFFFFFFF for a, b in zip(FITQ_K0, FITQ_K1))


def fitq2_stage_dense_words(words, codebook: str):
    """Kernel word order of planar 2.0 tile words ``[..., W]`` (numpy or torch): the fq4 / fq6 interleaves, else as
    is."""
    if codebook == _FITQ2_Q4K6:
        return words[..., list(FITQ2_FQ6_STAGED_ORDER)]
    if codebook == _FITQ2_T4:
        return words[..., list(FITQ2_FQ4_STAGED_ORDER)]
    return words


def fitq2_lane_word_offsets(lane: Int32, codebook: str):
    """Byte offsets of the lane's 8-byte word loads in a staged dense tile: ``(coarse pair, fine pair)`` for fq4 and
    fq6, ``(lane bytes, None)`` for plain8."""
    g, c = lane >> Int32(2), lane & Int32(3)
    if codebook == _FITQ2_PLAIN8:
        return lane * Int32(8), None
    if codebook == _FITQ2_T4:
        base = g * Int32(16)
        return base, base + Int32(8)
    if codebook == _FITQ2_Q4K6:
        base = g * Int32(24)
        return base, base + Int32(8) + (c >> Int32(1)) * Int32(8)
    raise ValueError(f"{codebook!r} is not a split dense FITQ code")


def fitq2_lane_xchg_offset(lane: Int32, codebook: str) -> Int32:
    """Byte offset of the lane's one 8-byte load when lane pairs ``l`` / ``l ^ 1`` share their words: even lanes load
    the coarse pair, odd lanes the fine pair (fq6: the pair of ``c >> 1``, shared by both lanes of the pair)."""
    first, second = fitq2_lane_word_offsets(lane, codebook)
    return Int32(cutlass.select_((lane & Int32(1)) != Int32(0), second, first))


def fitq2_split_decode_xchg(w0: Uint32, w1: Uint32, consts, codebook: str, target: str):
    """:func:`fitq2_split_decode` from the lane's one pair loaded at :func:`fitq2_lane_xchg_offset`: two butterfly
    shuffles give each lane its partner's pair (all lanes must call)."""
    odd = (consts[0] & Int32(1)) != Int32(0)  # prev_lane = lane + 28 (mod 32) has the lane's parity
    o0 = Uint32(cute.arch.shuffle_sync_bfly(Int32(w0), offset=1))
    o1 = Uint32(cute.arch.shuffle_sync_bfly(Int32(w1), offset=1))
    sel = lambda a, b: Uint32(cutlass.select_(odd, a, b))  # noqa: E731
    return fitq2_split_decode(sel(o0, w0), sel(o1, w1), sel(w0, o0), sel(w1, o1), consts, codebook, target)


def fitq2_lane_consts(lane: Int32, codebook: str):
    """Hoisted per-lane constants of the split dense decode ``(prev_lane, k0, k1, sck, sh, fsh)``: both steps share
    phase ``c``, so one multiplier pair (``sck = 3 * (K0 + K1)``, fq6 only, else None) and one coarse shift serve
    both; ``fsh`` is the fine rotation (:func:`fitq2_fine_rotation`)."""
    c = lane & Int32(3)
    prev_lane = (lane + Int32(28)) & Int32(31)
    k0, k1 = _sel4(c, FITQ_K0), _sel4(c, FITQ_K1)
    sh = Int32(24) - c * Int32(8)
    if codebook == _FITQ2_T4:
        return prev_lane, k0, k1, None, sh, fitq2_fine_rotation(c, codebook)
    if codebook == _FITQ2_Q4K6:
        sck = _sel4(c, _FITQ2_FQ6_SCK)
        return prev_lane, k0, k1, sck, sh, fitq2_fine_rotation(c, codebook)
    raise ValueError(f"{codebook!r} is not a split dense FITQ code")


def fitq2_fine_rotation(c, codebook: str, num=Int32):
    """The split decode's fine rotation ``fsh`` of lane phase ``c``: a left rotation by it brings the lane's fine bits
    to bit 2 of their byte (fq4 ``(2 - 2c) mod 32``, fq6 ``(2 - 4 * (c & 1)) mod 32``). The one definition: the
    hoisted :func:`fitq2_lane_consts` (``num=Int32``) and the per-call PTX of the routed lean decode
    (:func:`fitq2_fine_rotation_table`, ``num=int``) both evaluate it."""
    if codebook == _FITQ2_T4:
        return (num(2) - c * num(2)) & num(31)
    if codebook == _FITQ2_Q4K6:
        return (num(2) - (c & num(1)) * num(4)) & num(31)
    raise ValueError(f"{codebook!r} is not a split dense FITQ code")


def fitq2_fine_rotation_table(codebook: str) -> tuple[int, int, int, int]:
    """:func:`fitq2_fine_rotation` of the phases ``c = 0..3``."""
    return tuple(fitq2_fine_rotation(c, codebook, int) for c in range(4))


def _fitq2_split_lines(codebook: str, target: str, op: dict[str, str]) -> list[str]:
    """PTX of the lane's two split-code steps from ``(prev, c0, c1, f0, f1)`` to ``target`` (outputs ``$0..``)."""
    from ._fitq import _half_const, _q4k6_bf16_ptx, _q4k6_i2f_ptx

    if codebook not in (_FITQ2_T4, _FITQ2_Q4K6):
        raise ValueError(f"{codebook!r} is not a split FITQ code")
    if target not in ("f16", "bf16", "bf16_i2f", "s8", "codes"):
        raise ValueError(f"unsupported split decode target {target!r}")
    lines = ["{ .reg .b32 x, A, B, t, c, f, r, p, hi, kexp, kneg; .reg .s32 v; .reg .b16 h0, h1;"]
    t4 = codebook == _FITQ2_T4
    if t4 and target == "f16":
        lines += ["mov.b32 kexp, 0x64646464;", f"mov.b32 kneg, {_half_const(57):#x};"]
    elif t4 and target in ("bf16", "bf16_i2f"):
        lines += ["mov.b32 kexp, 0x43434343;", "mov.b32 kneg, 0xc339c339;"]
    elif not t4 and target == "f16":
        lines += ["mov.b32 kexp, 0x64646464;", f"mov.b32 kneg, {_half_const(120):#x};"]
    elif not t4 and target == "bf16":
        lines += ["mov.b32 kexp, 0x0000c343;"]
    for s in range(2):
        coarse, prev = (op["c0"], op["prev"]) if s == 0 else (op["c1"], op["c0"])
        fw = op["f0"] if s == 0 else op["f1"]
        lines += [f"shf.r.wrap.b32 x, {coarse}, {prev}, {op['sh']};",
                  f"mul.lo.u32 A, x, {op['k0']};", f"mul.lo.u32 B, x, {op['k1']};",
                  f"shf.l.wrap.b32 f, {fw}, {fw}, {op['fsh']};"]
        if t4:
            # q = nib(x*K0) + low(x*K1) + 4f, f = 2 fine bits.
            lines += ["shr.u32 t, A, 4;", "and.b32 t, t, 0x0f0f0f0f;", "mad.lo.u32 c, t, 0xfffffff1, A;",
                      "and.b32 B, B, 0x0f0f0f0f;", "add.u32 c, c, B;", "and.b32 f, f, 0x0c0c0c0c;",
                      "add.u32 r, c, f;"]
            if target == "codes":
                lines.append(f"mov.b32 ${s}, r;")
                continue
            if target == "s8":
                lines += ["shl.b32 r, r, 1;", "add.u32 r, r, 0x47474747;", f"xor.b32 ${s}, r, 0x80808080;"]
                continue
            add = "add.rn.f16x2" if target == "f16" else "add.bf16x2"
            lines.append("shl.b32 r, r, 1;")
            for pair, selector in enumerate((0x4140, 0x4342)):
                lines += [f"prmt.b32 p, r, kexp, {selector:#x};", f"{add} ${2 * s + pair}, p, kneg;"]
            continue
        # fq6: q = 3*(nib(A) + nib(B)) + 4f = sck*x - 45*t + 4f, t = the high nibbles of A and B (mod 2^32).
        lines += ["shr.u32 B, B, 4;", "and.b32 B, B, 0x0f0f0f0f;", "and.b32 A, A, 0xf0f0f0f0;", "shr.u32 A, A, 4;",
                  "add.u32 t, A, B;", "and.b32 f, f, 0x3c3c3c3c;", "mad.lo.u32 f, t, 0xffffffd3, f;",
                  f"mad.lo.u32 r, x, {op['sck']}, f;"]
        if target == "codes":
            lines.append(f"mov.b32 ${s}, r;")
            continue
        if target == "f16":
            for pair, selector in enumerate((0x4140, 0x4342)):
                lines += [f"prmt.b32 p, r, kexp, {selector:#x};", f"add.rn.f16x2 ${2 * s + pair}, p, kneg;"]
            continue
        lines.append("add.u32 r, r, 0x08080808;")  # u = q + 8 (no carry: q <= 240)
        if target == "s8":
            lines.append(f"xor.b32 ${s}, r, 0x80808080;")
        elif target == "bf16":
            lines += _q4k6_bf16_ptx(s, "$")
        else:
            lines += _q4k6_i2f_ptx(s, "$")
    return lines + ["}"]


@dsl_user_op
def _fitq2_split_asm(prev, c0, c1, f0, f1, k0, k1, sck, sh, fsh, codebook: str, target: str, *, loc=None, ip=None):
    n_out = 2 if target in ("s8", "codes") else 4
    named = [("prev", Uint32(prev)), ("c0", Uint32(c0)), ("c1", Uint32(c1)), ("f0", Uint32(f0)),
             ("f1", Uint32(f1)), ("k0", Uint32(k0)), ("k1", Uint32(k1))]
    if codebook == _FITQ2_Q4K6:
        named.append(("sck", Uint32(sck)))
    named += [("sh", Int32(sh)), ("fsh", Int32(fsh))]
    op = {name: f"${n_out + i}" for i, (name, _) in enumerate(named)}
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * n_out), [v.ir_value(loc=loc, ip=ip) for _, v in named],
        "\n".join(_fitq2_split_lines(codebook, target, op)), ",".join(["=&r"] * n_out + ["r"] * len(named)),
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(n_out))


def fitq2_split_decode(c0: Uint32, c1: Uint32, f0: Uint32, f1: Uint32, consts, codebook: str, target: str):
    """The lane's two fq4/fq6 steps (2.0 order) from its four staged words, one shuffle for ``C[2g-1]`` (all lanes
    must call). ``target``: ``"f16"`` / ``"bf16"`` / ``"bf16_i2f"`` give four 16-bit pairs ``(half 0 b0, half 0 b1,
    half 1 b0, half 1 b1)``; ``"s8"`` gives the two INT8x4 B registers ``(half 0, half 1)``; ``"codes"`` gives the
    two packed u8x4 raw ``q`` code words. Exact integers (fq4 ``2q - 57``, fq6 ``q - 120``)."""
    if codebook not in (_FITQ2_T4, _FITQ2_Q4K6):
        raise ValueError(f"{codebook!r} is not a split FITQ code")
    prev_lane, k0, k1, sck, sh, fsh = consts
    prev = _shfl_idx(c1, prev_lane)
    return _fitq2_split_asm(prev, c0, c1, f0, f1, k0, k1, sck, sh, fsh, codebook, target)


@dsl_user_op
def _fitq2_low_asm(ins, lines: list[str], *, loc=None, ip=None):
    values = [(Int32(v) if isinstance(v, Int32) else Uint32(v)).ir_value(loc=loc, ip=ip) for v in ins]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        values,
        "\n".join(lines),
        ",".join(["=&r", "=&r"] + ["r"] * len(values)),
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


def _fitq2_low_quad_lines(fam: str, x: str, k: str, s: str | None, out: str) -> list[str]:
    if fam == "Q2":
        return [
            f"mul.lo.u32 A, {x}, {k};",
            "shr.u32 t, A, 4;",
            "and.b32 t, t, 0x0f0f0f0f;",
            f"mad.lo.u32 {out}, t, 0xfffffff1, A;",
        ]
    if fam == "U4_V8":
        return [f"mul.lo.u32 A, {x}, {k};", f"shr.u32 A, A, {s};", f"and.b32 {out}, A, 0x0f0f0f0f;"]
    if fam == "V16_LIN":
        return [f"mul.lo.u32 A, {x}, {k};", f"shr.u32 A, A, {s};", f"and.b32 {out}, A, 0x03030303;"]
    if fam == "V16_TERN":
        return [
            f"mul.lo.u32 A, {x}, {k};",
            "shr.u32 t, A, 1;",
            "and.b32 t, t, 0x55555555;",
            "sub.u32 S, A, t;",
            f"shr.u32 S, S, {s};",
            f"and.b32 {out}, S, 0x03030303;",
        ]
    raise ValueError(f"unsupported sub-2-bit FITQ 2.0 family {fam!r}")


@dsl_user_op
def _ld_global_nc_u32_idx(base: Int64, off: Int32, *, loc=None, ip=None) -> Uint32:
    """64-bit indexed global non-coherent u32 load (``base + u64(off)``) keeping one 64-bit base live across loops."""
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Int64(base).ir_value(loc=loc, ip=ip), Int32(off).ir_value(loc=loc, ip=ip)],
        "{ .reg .u64 p; cvt.u64.u32 p, $2; add.u64 p, $1, p; ld.global.nc.u32 $0, [p]; }",
        "=r,l,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


def fitq2_low_lane_codes(base, lane: Int32, kind: str, *, global_tile: bool = False):
    """Packed u8x4 raw ``q`` codes ``(r0, r1)`` of a sub-2-bit FITQ 2.0 tile (``fq0p5 .. fq1p75``)
    from global (``Int64`` byte address) or shared (``Int32`` byte address) memory.

    Uses the exact lane mapping, ring offsets, multipliers, shifts, and value math of
    ``b12x.moe._shared.kernels.w4a16.fitq2_lowbit`` (all 32 lanes must call for ``fq0p75``).
    """
    spec = FITQ2_LOW_CODES[kind]
    offs, shifts, mults, qshifts = fitq2_low_lane_consts(lane, kind)
    if global_tile:
        words = [_ld_global_nc_u32_idx(base, Int32(o)) for o in offs]
    else:
        words = [ld_shared_u32(base + Int32(o)) for o in offs]
    wn = [f"c{i}" for i in range(len(words))]
    named = list(zip(wn, words)) + [(f"o{i}", Int32(o)) for i, o in enumerate(shifts)]
    named += [(f"k{i}", Uint32(k)) for i, k in enumerate(mults)]
    named += [(f"s{i}", Int32(s)) for i, s in enumerate(qshifts)]
    ops = {name: f"${2 + i}" for i, (name, _) in enumerate(named)}
    pairs = ((0, 1), (0, 1)) if len(words) == 2 and len(shifts) == 2 else tuple(
        (2 * i, 2 * i + 1) for i in range(len(shifts))
    )
    lines = ["{ .reg .b32 x0, x1, A, S, t, r0, r1;"]
    for i, (a, b) in enumerate(pairs):
        lines.append(f"shf.l.clamp.b32 x{i}, {ops[wn[b]]}, {ops[wn[a]]}, {ops[f'o{i}']};")
    fam = spec.family
    if spec.mapping in ("c", "split"):
        s = ops["s0"] if fam in ("U4_V8", "V16_LIN", "V16_TERN") else None
        lines += _fitq2_low_quad_lines(fam, "x0", ops["k0"], s, "$0")
        lines += _fitq2_low_quad_lines(fam, "x1", ops["k1"], s, "$1")
        lines.append("}")
        return _fitq2_low_asm([v for _, v in named], lines)
    # xchg (fq0p75, V16_TERN): one state, kept (group c) and sent (group c ^ 1) quads + butterfly shuffle.
    if fam == "V16_TERN":
        lines += [
            f"mul.lo.u32 A, x0, {ops['k0']};",
            "shr.u32 t, A, 1;",
            "and.b32 t, t, 0x55555555;",
            "sub.u32 S, A, t;",
            f"shr.u32 r0, S, {ops['s0']};",
            "and.b32 $0, r0, 0x03030303;",
            f"shr.u32 r1, S, {ops['s1']};",
            "and.b32 $1, r1, 0x03030303;",
            "}",
        ]
    else:
        lines += [
            f"mul.lo.u32 A, x0, {ops['k0']};",
            f"shr.u32 r0, A, {ops['s0']};",
            "and.b32 $0, r0, 0x03030303;",
            f"shr.u32 r1, A, {ops['s1']};",
            "and.b32 $1, r1, 0x03030303;",
            "}",
        ]
    keep, send = _fitq2_low_asm([v for _, v in named], lines)
    recv = Uint32(cute.arch.shuffle_sync_bfly(Int32(send), offset=1))
    odd = (lane & Int32(1)) != Int32(0)
    r0 = Uint32(cutlass.select_(odd, recv, keep))
    r1 = Uint32(cutlass.select_(odd, keep, recv))
    return r0, r1


def fitq2_a16_codes(base, lane: Int32, kind: str, *, global_tile: bool = False):
    """2.0-order replacement of ``_fitq.fitq_a16_codes`` for the planar dense codes: packed bytes of the lane's two
    steps, ``2q`` for Q3 codes whose doubled centre fits a byte, else ``q`` (the input of
    ``fitq_q_codes_to_half2x4``)."""
    code = FITQ2_DENSE_CODE[kind]
    if code in FITQ2_LOW_CODES:
        return fitq2_low_lane_codes(base, lane, code, global_tile=global_tile)
    r0, r1 = fitq2_lane_codes(*fitq2_lane_states(base, lane, code, global_tile=global_tile), lane, code)
    spec = FITQ2_CODES[code]
    if spec.coarse == 3 and spec.centre2 <= 127:
        return r0 + r0, r1 + r1
    return r0, r1


def fitq2_native_s8(base, lane: Int32, kind: str, *, global_tile: bool = False):
    """2.0-order replacement of ``_fitq.fitq_native_s8``: the two INT8 B registers (half 0, half 1) of a planar code
    (wide codes hold ``q - floor(centre)`` and need the per-block row correction, as today)."""
    code = FITQ2_DENSE_CODE[kind]
    if code in FITQ2_LOW_CODES:
        r0, r1 = fitq2_low_lane_codes(base, lane, code, global_tile=global_tile)
        centre2 = FITQ2_LOW_CODES[code].centre2
        bias = Uint32((128 - centre2) * 0x01010101)
        sign = Uint32(0x80808080)
        return ((r0 + r0) + bias) ^ sign, ((r1 + r1) + bias) ^ sign
    spec = FITQ2_CODES[code]
    a, b = fitq2_a16_codes(base, lane, kind, global_tile=global_tile)
    if spec.coarse == 2:
        a, b = a + a, b + b
    centre = spec.centre2 if spec.centre2 <= 127 else spec.centre2 // 2
    bias = Uint32((128 - centre) * 0x01010101)
    sign = Uint32(0x80808080)
    return (a + bias) ^ sign, (b + bias) ^ sign
