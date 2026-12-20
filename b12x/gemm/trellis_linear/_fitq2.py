"""FITQ 2.0 decode primitives in the 2.0 in-tile value order (#1030 design section 3, option C).

Additive: nothing here changes the MC-order primitives of :mod:`._fitq` or the kernels that use them.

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
fq5 and fq5p5 hold ``q - floor(centre)`` and need the half-unit term per block, as today's MC kernels do.

plain8 is staged by the loader in lane order: byte ``8l + 4h + v`` of a tile is output ``16tj + 2g + h``, input
``16ti + 4c + v`` (one 8-byte load per lane). CPU oracle: ``tests/_reference/fitq2_trellis.py``.
"""
from __future__ import annotations

import struct
from typing import NamedTuple

import cutlass
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import ld_global_nc_u32, ld_global_nc_v2_u32, ld_shared_u32, ld_shared_v2_u32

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


def fitq2_tile_words(kind: str) -> int:
    """U32 words of one 16x16 tile."""
    return FITQ2_PLAIN8_WORDS if kind == FITQ2_PLAIN8 else FITQ2_CODES[kind].words


def fitq2_bf16_fragment(kind: str) -> tuple[int, int]:
    """``(multiplier, offset)``: the BF16 fragment is ``multiplier * q - offset``."""
    if kind == FITQ2_PLAIN8:
        return 1, 128
    if kind == "fq6":
        return 1, 120
    return 2, FITQ2_CODES[kind].centre2


def fitq2_s8_fragment(kind: str) -> tuple[int, int]:
    """``(multiplier, offset)`` of the INT8 fragment (``q - floor(centre)`` for the codes whose doubled centre is
    above 127)."""
    if kind not in (FITQ2_PLAIN8, "fq6") and FITQ2_CODES[kind].centre2 > 127:
        return 1, FITQ2_CODES[kind].centre2 // 2
    return fitq2_bf16_fragment(kind)


def fitq2_output_unit_bits(kind: str) -> int:
    """FP32 bits of the factor that multiplies ``s_row`` for BF16 fragments: unit / 2, unit (fq6) or one (plain8)."""
    if kind == FITQ2_PLAIN8:
        return 0x3F800000
    bits = FITQ2_CODES[kind].unit_bits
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


def fitq2_epilogue_factors(srow_ptr: Int64, col: Int32, width: int, kind: str):
    """The four FP32 output factors ``fp32(s_row[col + j]) * unit_factor`` (one ``load_srow_quad``)."""
    unit = Float32(struct.unpack("<f", struct.pack("<I", fitq2_output_unit_bits(kind)))[0])
    return tuple(Float32(s) * unit for s in load_srow_quad(srow_ptr, col, width))
