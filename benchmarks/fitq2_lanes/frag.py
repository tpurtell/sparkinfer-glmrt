"""Lane fragment feeds for the FITQ 2.0 lane-mapping microbench (#1036, design #1030 section 3).

Three ways to turn one 16x16 weight tile into tensor-core B fragments (or, swapped, A fragments):

``mc``  today's MC-FITQ tiles and primitives, unchanged (``_fitq.py``): the baseline.
``c``   option C on FITQ 2.0 tiles: lane ``(g, c)`` decodes steps ``8g + c`` and ``8g + 4 + c`` (outputs ``2g``,
        ``2g + 1``, inputs ``4c..4c+3``); both steps share phase ``c``, so one multiplier pair and one shift serve
        both. The k order is permuted in the activation operand and the n order in the epilogue.
``a``   option A on FITQ 2.0 tiles: decode the lane's two consecutive 2.0 steps ``2l, 2l + 1`` with today's
        decoder, then a 4-round shuffle moves the packed codes into today's fragment order, so activations and
        epilogue stay as today.

Every feed is exact: fragments are the integers ``2q - 2*centre`` (fq6 ``q - 120``, plain8 ``u - 128``) in FP16
or BF16, and the same integers in INT8 (``s8``). Codes: ``fq3`` (routed Q2 + 1 fine bit), ``fq4``, ``fq6``,
``plain8``; their MC twins are ``fitq_fq3``, ``fitq_t4``, ``fitq_q4k6``, ``fitq_plain8``.

Word layouts per tile (U32): MC fq4 interleaves ``C[j], F[j]``; MC fq6 ``C[j], F[2j], F[2j+1]``; MC fq3 and every
2.0 code are planar (16 coarse words, then the fine words); plain8 is 64 words (MC value order, 2.0 lane order for
``c`` = the loader's re-tile, 2.0 row-major order for ``a``).
"""
from __future__ import annotations

import cutlass
from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x.gemm.trellis_linear import _fitq as mc
from b12x.gemm.trellis_linear._fitq import FITQ_K0, FITQ_K1, _half_const, _shfl_idx

KINDS = ("fq3", "fq4", "fq6", "plain8")
MC_KIND = {"fq3": "fitq_fq3", "fq4": "fitq_t4", "fq6": "fitq_q4k6", "plain8": "fitq_plain8"}
TILE_WORDS = {"fq3": 24, "fq4": 32, "fq6": 48, "plain8": 64}
COARSE_WORDS = 16
VARIANTS = ("mc", "c", "a")


def tile_bytes(kind: str) -> int:
    return 4 * TILE_WORDS[kind]


# ----------------------------------------------------------------------------------------------- inline asm glue
@dsl_user_op
def _asm(n_out: int, ins, lines, *, loc=None, ip=None):
    """``n_out`` u32 results of a PTX block; inputs are ``$n_out ..`` (Uint32 / Int32 values)."""
    values = []
    for v in ins:
        values.append((Int32(v) if isinstance(v, Int32) else Uint32(v)).ir_value(loc=loc, ip=ip))
    if n_out == 1:
        res = llvm.inline_asm(T.i32(), values, "\n".join(lines), ",".join(["=&r"] + ["r"] * len(values)),
                              has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                              loc=loc, ip=ip)
        return (Uint32(res),)
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32()] * n_out), values, "\n".join(lines),
                          ",".join(["=&r"] * n_out + ["r"] * len(values)), has_side_effects=False,
                          is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n_out))


_REGS = "{ .reg .b32 x0, x1, A, B, t, c, f, r, r0, r1, p, hi, fb0, fb1, ke, kn;"


def _nib(x: str, k0: str, out: str) -> list[str]:
    """``out`` = per-byte sum of the two nibbles of ``x * k0``."""
    return [f"mul.lo.u32 A, {x}, {k0};", "shr.u32 t, A, 4;", "and.b32 t, t, 0x0f0f0f0f;",
            f"mad.lo.u32 {out}, t, 0xfffffff1, A;"]


def _codes_fq4(x: str, k0: str, k1: str, fine4: list[str], out: str) -> list[str]:
    """fq4 ``q = nib(x*K0) + low(x*K1) + 4*f`` per byte; ``fine4`` leaves ``4*f`` in ``f``."""
    return _nib(x, k0, out) + [f"mul.lo.u32 B, {x}, {k1};", "and.b32 B, B, 0x0f0f0f0f;", f"add.u32 {out}, {out}, B;"] \
        + fine4 + [f"add.u32 {out}, {out}, f;"]


def _codes_fq6(x: str, k0: str, k1: str, sck: str, fine4: list[str], out: str) -> list[str]:
    """fq6 ``q = 3*(nib(A) + nib(B)) + 4*f`` as ``3*(K0+K1)*x - 45*t + 4f`` (MC's decode order); ``sck`` holds
    ``3*(K0+K1)``."""
    return [f"mul.lo.u32 A, {x}, {k0};", f"mul.lo.u32 B, {x}, {k1};", "shr.u32 B, B, 4;", "and.b32 B, B, 0x0f0f0f0f;",
            "and.b32 A, A, 0xf0f0f0f0;", "shr.u32 A, A, 4;", "add.u32 t, A, B;"] + fine4 + \
        ["mad.lo.u32 f, t, 0xffffffd3, f;", f"mad.lo.u32 {out}, {x}, {sck}, f;"]


def _codes_fq3(x: str, k0: str, fine8: list[str], out: str) -> list[str]:
    """fq3 (Q2 + one fine bit, delta 8): ``q = nib(x*K0) + 8*f``; ``fine8`` leaves ``8*f`` in ``f``."""
    return _nib(x, k0, out) + fine8 + [f"add.u32 {out}, {out}, f;"]


# --------------------------------------------------------------------------------- codes -> fragment conversions
def _convert16(kind: str, dtype: str, r: str, o0: str, o1: str) -> list[str]:
    """Packed codes ``r`` (raw ``q`` per byte; clobbered) to two 16-bit pairs (bytes 0-1, bytes 2-3). Uses the
    scratch registers ``p, t, hi, ke, kn``."""
    if kind == "fq4":
        if dtype == "bf16":
            ke, kn, add = 0x43434343, 0xC339C339, "add.bf16x2"
        else:
            ke, kn, add = 0x64646464, _half_const(57), "add.rn.f16x2"
        return [f"mov.b32 ke, {ke:#x};", f"mov.b32 kn, {kn:#x};", f"shl.b32 {r}, {r}, 1;",
                f"prmt.b32 p, {r}, ke, 0x4140;", f"{add} {o0}, p, kn;",
                f"prmt.b32 p, {r}, ke, 0x4342;", f"{add} {o1}, p, kn;"]
    if kind == "fq3":
        if dtype != "f16":
            raise ValueError("fq3 runs FP16 (routed) only")
        return ["mov.b32 ke, 0x68686868;", f"mov.b32 kn, {(0xE800 | 19) * 0x10001:#x};",
                f"prmt.b32 p, {r}, ke, 0x4140;", f"add.rn.f16x2 {o0}, p, kn;",
                f"prmt.b32 p, {r}, ke, 0x4342;", f"add.rn.f16x2 {o1}, p, kn;"]
    centre = 120 if kind == "fq6" else 128
    if dtype == "f16":
        return ["mov.b32 ke, 0x64646464;", f"mov.b32 kn, {_half_const(centre):#x};",
                f"prmt.b32 p, {r}, ke, 0x4140;", f"add.rn.f16x2 {o0}, p, kn;",
                f"prmt.b32 p, {r}, ke, 0x4342;", f"add.rn.f16x2 {o1}, p, kn;"]
    # BF16: u = q + (128 - centre); 128 + (u & 127) plus -128 or -256 by the top bit (MC's q4k6 / plain8 form).
    lines = ["mov.b32 ke, 0x0000c343;"]
    if centre != 128:
        lines.append(f"add.u32 {r}, {r}, {(128 - centre) * 0x01010101:#x};")
    lines += [f"not.b32 hi, {r};", "and.b32 hi, hi, 0x80808080;", f"and.b32 {r}, {r}, 0x7f7f7f7f;"]
    for out, (low, high) in zip((o0, o1), ((0x4140, 0x5150), (0x4342, 0x5352))):
        lines += [f"prmt.b32 p, {r}, ke, {low:#x};", f"prmt.b32 t, hi, ke, {high:#x};",
                  f"add.bf16x2 {out}, p, t;"]
    return lines


def _convert8(kind: str, r: str, out: str) -> list[str]:
    """Packed codes ``r`` to one exact INT8x4 register."""
    if kind == "fq4":
        return [f"shl.b32 {r}, {r}, 1;", f"add.u32 {r}, {r}, 0x47474747;", f"xor.b32 {out}, {r}, 0x80808080;"]
    if kind == "fq3":
        return [f"mad.lo.u32 {r}, {r}, 2, 0x5a5a5a5a;", f"xor.b32 {out}, {r}, 0x80808080;"]
    if kind == "fq6":
        return [f"add.u32 {r}, {r}, 0x08080808;", f"xor.b32 {out}, {r}, 0x80808080;"]
    return [f"xor.b32 {out}, {r}, 0x80808080;"]


# ---------------------------------------------------------------------------------------------- per-lane layout
def lane_consts(variant: str, kind: str, lane: Int32):
    """Hoisted per-lane constants (a tuple; contents depend on the variant and code)."""
    if variant == "mc":
        if kind == "plain8":
            return ()
        if kind == "fq3":
            return tuple(mc.fitq_q_lane_consts(lane, mc.FITQ_FQ3))
        return tuple(mc.fitq_lane_decode_consts(lane))
    if variant in ("c", "c_il"):
        c = lane & Int32(3)
        prev_lane = (lane + Int32(28)) & Int32(31)
        if kind == "plain8":
            return ()

        def sel(values):
            a, b, d, e = (Uint32(v) for v in values)
            return cutlass.select_(c < Int32(2), cutlass.select_(c == Int32(0), a, b),
                                   cutlass.select_(c == Int32(2), d, e))

        k0 = sel(FITQ_K0)
        sh = Int32(24) - c * Int32(8)
        if kind == "fq3":
            return prev_lane, k0, sh, c
        k1 = sel(FITQ_K1)
        if kind == "fq4":
            return prev_lane, k0, k1, sh, c * Int32(2)
        sck = sel(tuple(3 * (a + b) & 0xFFFFFFFF for a, b in zip(FITQ_K0, FITQ_K1)))
        return prev_lane, k0, k1, sck, sh, (c & Int32(1)) * Int32(4)
    # a: today's decoder on consecutive 2.0 steps plus the shuffle network's per-lane constants.
    base = () if kind == "plain8" else lane_consts("mc", kind, lane)
    return base + _shuffle_consts(lane)


def lane_word_offsets(variant: str, kind: str, lane: Int32):
    """The lane's word loads from one tile: ``[(byte offset, words)]`` in load order."""
    j = lane >> Int32(1)
    if variant == "mc":
        if kind == "plain8":
            return [(lane * Int32(8), 2)]
        if kind == "fq4":
            return [((lane & Int32(30)) * Int32(4), 2)]
        if kind == "fq6":
            return [(j * Int32(12), 1), (j * Int32(12) + (Int32(1) + (lane & Int32(1))) * Int32(4), 1)]
        wp, wc, wf = mc.fitq_q_lane_words(lane, mc.FITQ_FQ3)
        return [(wp * Int32(4), 1), (wc * Int32(4), 1), (wf * Int32(4), 1)]
    cw = 4 * COARSE_WORDS
    if variant == "c":
        g, c = lane >> Int32(2), lane & Int32(3)
        if kind == "plain8":
            return [(lane * Int32(8), 2)]
        coarse = (g * Int32(8), 2)
        if kind == "fq4":
            return [coarse, (Int32(cw) + g * Int32(8), 2)]
        if kind == "fq6":
            f = Int32(cw) + (g * Int32(4) + (c >> Int32(1))) * Int32(4)
            return [coarse, (f, 1), (f + Int32(8), 1)]
        return [coarse, (Int32(cw) + g * Int32(4), 1)]
    if variant == "c_il":
        g, c = lane >> Int32(2), lane & Int32(3)
        if kind == "plain8":
            return [(lane * Int32(8), 2)]
        if kind == "fq4":
            return [(g * Int32(16), 4)]
        if kind == "fq6":
            return [(g * Int32(24), 2), (g * Int32(24) + Int32(8) + (c >> Int32(1)) * Int32(8), 2)]
        raise ValueError(f"c_il has no {kind} layout")
    if kind == "plain8":
        return [(lane * Int32(8), 2)]
    if kind == "fq4":
        return [(j * Int32(4), 1), (Int32(cw) + j * Int32(4), 1)]
    if kind == "fq6":
        return [(j * Int32(4), 1), (Int32(cw) + (Int32(2) * j + (lane & Int32(1))) * Int32(4), 1)]
    return lane_word_offsets("mc", "fq3", lane)


_WIDTHS = {("mc", "plain8"): (2,), ("mc", "fq4"): (2,), ("mc", "fq6"): (1, 1), ("mc", "fq3"): (1, 1, 1),
           ("c", "plain8"): (2,), ("c", "fq4"): (2, 2), ("c", "fq6"): (2, 1, 1), ("c", "fq3"): (2, 1),
           ("a", "plain8"): (2,), ("a", "fq4"): (1, 1), ("a", "fq6"): (1, 1), ("a", "fq3"): (1, 1, 1),
           ("c_il", "plain8"): (2,), ("c_il", "fq4"): (4,), ("c_il", "fq6"): (2, 2)}
# ``c_il``: option C on tiles whose words the loader interleaves per lane group at staging (design section 3,
# "whole-word interleave at staging"): fq4 group g = [C2g, C2g+1, F2g, F2g+1] (one 16-byte load per lane), fq6 group
# g = [C2g, C2g+1, F4g, F4g+2, F4g+1, F4g+3] (two 8-byte loads). Decode is option C's.
C_IL_ORDER = {
    "fq4": tuple(w for g in range(8) for w in (2 * g, 2 * g + 1, 16 + 2 * g, 16 + 2 * g + 1)),
    "fq6": tuple(w for g in range(8) for w in (2 * g, 2 * g + 1, 16 + 4 * g, 18 + 4 * g, 17 + 4 * g, 19 + 4 * g)),
}


def lane_word_widths(variant: str, kind: str) -> tuple[int, ...]:
    """Widths (words) of the loads :func:`lane_word_offsets` lists."""
    return _WIDTHS[(variant, kind)]


def lane_word_count(variant: str, kind: str) -> int:
    return sum(_WIDTHS[(variant, kind)])


# -------------------------------------------------------------------------------------------- option C decode
def _c_decode(kind: str, words, consts, target: str):
    """Option C: one PTX block from the lane's words to its fragments."""
    if kind == "plain8":
        return _plain8(words, target)
    if kind == "fq4":
        c0, c1, f0, f1 = words
        prev_lane, k0, k1, sh, fsh = consts
        prev = _shfl_idx(c1, prev_lane)
        ins = [prev, c0, c1, f0, f1, k0, k1, sh, fsh]
    elif kind == "fq6":
        c0, c1, f0, f1 = words
        prev_lane, k0, k1, sck, sh, fsh = consts
        prev = _shfl_idx(c1, prev_lane)
        ins = [prev, c0, c1, f0, f1, k0, k1, sck, sh, fsh]
    else:
        c0, c1, f0 = words
        prev_lane, k0, sh, fsh = consts
        prev = _shfl_idx(c1, prev_lane)
        ins = [prev, c0, c1, f0, k0, sh, fsh]
    n_out = 2 if target == "s8" else 4
    names ={"fq4": ("prev", "c0", "c1", "f0", "f1", "k0", "k1", "sh", "fsh"),
             "fq6": ("prev", "c0", "c1", "f0", "f1", "k0", "k1", "sck", "sh", "fsh"),
             "fq3": ("prev", "c0", "c1", "f0", "k0", "sh", "fsh")}[kind]
    op = {name: f"${n_out + i}" for i, name in enumerate(names)}
    lines = [_REGS, f"shf.r.wrap.b32 x0, {op['c0']}, {op['prev']}, {op['sh']};",
             f"shf.r.wrap.b32 x1, {op['c1']}, {op['c0']}, {op['sh']};"]
    for s, (x, rr) in enumerate((("x0", "r0"), ("x1", "r1"))):
        if kind == "fq4":
            fw = op["f0"] if s == 0 else op["f1"]
            fine = [f"shr.u32 f, {fw}, {op['fsh']};", "shl.b32 f, f, 2;", "and.b32 f, f, 0x0c0c0c0c;"]
            lines += _codes_fq4(x, op["k0"], op["k1"], fine, rr)
        elif kind == "fq6":
            fw = op["f0"] if s == 0 else op["f1"]
            fine = [f"shr.u32 f, {fw}, {op['fsh']};", "shl.b32 f, f, 2;", "and.b32 f, f, 0x3c3c3c3c;"]
            lines += _codes_fq6(x, op["k0"], op["k1"], op["sck"], fine, rr)
        else:
            # Step 8g + c: bit c of F[g]; step 8g + 4 + c: bit c + 4.
            fine = ([f"shr.u32 f, {op['f0']}, {op['fsh']};", "shl.b32 f, f, 3;"] if s == 0 else
                    [f"shr.u32 f, {op['f0']}, {op['fsh']};", "shr.u32 f, f, 1;"]) + ["and.b32 f, f, 0x08080808;"]
            lines += _codes_fq3(x, op["k0"], fine, rr)
    if target == "s8":
        lines += _convert8(kind, "r0", "$0") + _convert8(kind, "r1", "$1")
    else:
        lines += _convert16(kind, target, "r0", "$0", "$1") + _convert16(kind, target, "r1", "$2", "$3")
    return _asm(n_out, ins, lines + ["}"])


def _plain8(words, target: str):
    u0, u1 = words
    if target == "s8":
        return mc.fitq_plain8_to_s8x4x2(u0, u1)
    if target == "bf16":
        return mc.fitq_plain8_to_bf16x2x4(u0, u1)
    return mc.fitq_plain8_to_half2x4(u0, u1)


# -------------------------------------------------------------------------------------------- option A decode
def _shuffle_consts(lane: Int32):
    """Round ``k`` of the shuffle: this lane (as a destination ``(g, c)``) reads item ``(c + k) & 3`` of output
    ``8h + g``, item ``(h, e)`` living in source lane ``16h + 2g + e``; as a source ``s`` it serves the destination
    ``c' = (i_s - k) & 3`` (``i_s = 2(s >> 4) + (s & 1)``) with bytes ``2c', 2c' + 1`` of ``r0:r1``. Returns
    ``(src0..3, sel0..3, dst_h0, dst_h1)``."""
    g, c = lane >> Int32(2), lane & Int32(3)
    i_s = ((lane >> Int32(4)) << Int32(1)) | (lane & Int32(1))
    srcs, sels = [], []
    for k in range(4):
        item = (c + Int32(k)) & Int32(3)
        srcs.append(((item >> Int32(1)) << Int32(4)) + g * Int32(2) + (item & Int32(1)))
        cp = (i_s - Int32(k)) & Int32(3)
        b = cp * Int32(2)
        sels.append(Uint32(b | ((b + Int32(1)) << Int32(4))))
    dst = []
    for items in ((0, 1), (2, 3)):
        word = Int32(0)
        for slot, item in enumerate(items):
            k = (Int32(item) - c) & Int32(3)
            b = k * Int32(2)
            word = word | ((b | ((b + Int32(1)) << Int32(4))) << Int32(8 * slot))
        dst.append(Uint32(word))
    return tuple(srcs) + tuple(sels) + tuple(dst)


def _a_codes(kind: str, words, consts):
    """Today's per-lane decode applied to the 2.0 stream: packed codes of 2.0 steps ``2l`` and ``2l + 1``."""
    if kind == "plain8":
        return words
    if kind == "fq3":
        prev, coarse, fine = words
        return mc.fitq_q_to_codes(prev, coarse, fine, consts[:7], mc.FITQ_FQ3)
    coarse, fine = words
    prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = consts[:8]
    prev = _shfl_idx(coarse, prev_lane)
    lines = [_REGS]
    if kind == "fq4":
        lines.append("shr.u32 fb0, $4, $11;")
        for s, (k0, k1, sh, rr) in enumerate((("$5", "$6", "$9", "r0"), ("$7", "$8", "$10", "r1"))):
            lines.append(f"shf.r.wrap.b32 x0, $2, $3, {sh};")
            fl = (["shl.b32 f, fb0, 2;"] if s == 0 else ["mov.b32 f, fb0;"]) + ["and.b32 f, f, 0x0c0c0c0c;"]
            lines += _codes_fq4("x0", k0, k1, fl, rr)
        ins = [coarse, prev, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh]
    else:
        lines.append("add.u32 c, $5, $6;")
        lines.append("mul.lo.u32 c, c, 3;")
        lines.append("add.u32 hi, $7, $8;")
        lines.append("mul.lo.u32 hi, hi, 3;")
        for s, (k0, k1, sh, sck, rr) in enumerate((("$5", "$6", "$9", "c", "r0"), ("$7", "$8", "$10", "hi", "r1"))):
            lines.append(f"shf.r.wrap.b32 x0, $2, $3, {sh};")
            fl = (["shl.b32 f, $4, 2;"] if s == 0 else ["shr.u32 f, $4, 2;"]) + ["and.b32 f, f, 0x3c3c3c3c;"]
            lines += _codes_fq6("x0", k0, k1, sck, fl, rr)
        ins = [coarse, prev, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1]
    lines += ["mov.b32 $0, r0;", "mov.b32 $1, r1;", "}"]
    return _asm(2, ins, lines)


@dsl_user_op
def _prmt(a: Uint32, b: Uint32, sel: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip),
                  Uint32(sel).ir_value(loc=loc, ip=ip)],
        "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def a_shuffle(r0: Uint32, r1: Uint32, consts):
    """2.0-order packed codes (steps ``2l``, ``2l + 1``) to today's order (half 0 word, half 1 word): 4 ``shfl``,
    4 source ``prmt``, 4 destination ``prmt``."""
    srcs, sels, (dst0, dst1) = consts[-10:-6], consts[-6:-2], consts[-2:]
    v = []
    for k in range(4):
        v.append(_shfl_idx(_prmt(r0, r1, sels[k]), srcs[k]))
    p01 = _prmt(v[0], v[1], Uint32(0x5410))
    p23 = _prmt(v[2], v[3], Uint32(0x5410))
    return _prmt(p01, p23, dst0), _prmt(p01, p23, dst1)


def _a_decode(kind: str, words, consts, target: str):
    r0, r1 = _a_codes(kind, words, consts)
    h0, h1 = a_shuffle(r0, r1, consts)
    if target == "s8":
        if kind == "plain8":
            return mc.fitq_plain8_to_s8x4x2(h0, h1)
        return _asm(2, [h0, h1], ["{ .reg .b32 r0, r1, p, t, hi, ke, kn;", "mov.b32 r0, $2;", "mov.b32 r1, $3;"]
                    + _convert8(kind, "r0", "$0") + _convert8(kind, "r1", "$1") + ["}"])
    if kind == "plain8":
        return _plain8((h0, h1), target)
    return _asm(4, [h0, h1], ["{ .reg .b32 r0, r1, p, t, hi, ke, kn;", "mov.b32 r0, $4;", "mov.b32 r1, $5;"]
                + _convert16(kind, target, "r0", "$0", "$1") + _convert16(kind, target, "r1", "$2", "$3") + ["}"])


# -------------------------------------------------------------------------------------------------- MC decode
def _mc_decode(kind: str, words, consts, target: str):
    if kind == "plain8":
        return _plain8(words, target)
    if kind == "fq3":
        prev, coarse, fine = words
        if target == "s8":
            return mc.fitq_q_to_s8x4x2(prev, coarse, fine, consts, mc.FITQ_FQ3)
        if target != "f16":
            raise ValueError("fq3 runs FP16 (routed) only")
        return mc.fitq_q_to_half2x4(prev, coarse, fine, consts, mc.FITQ_FQ3)
    coarse, fine = words
    code = MC_KIND[kind]
    fn = {"s8": mc.fitq_cf_to_s8x4x2_hoisted, "bf16": mc.fitq_cf_to_bf16x2x4_hoisted,
          "f16": mc.fitq_cf_to_half2x4_hoisted}[target]
    return fn(coarse, fine, *consts, code)


def lane_fragments(variant: str, kind: str, words, consts, target: str):
    """The lane's fragments from its loaded words: four 16-bit pairs ``(half 0 b0, half 0 b1, half 1 b0,
    half 1 b1)`` for ``target`` in ``("f16", "bf16")``, or two INT8x4 registers ``(half 0, half 1)`` for ``"s8"``.

    Halves: ``mc`` / ``a`` half ``h`` is outputs ``8h..8h+7`` (column ``g`` = output ``8h + g``), k in natural
    order; ``c`` half ``h`` column ``g`` is output ``2g + h`` and the k order is ``FITQ2_A16_K_PERM`` (bf16/f16) or
    natural (s8)."""
    if variant == "mc":
        return _mc_decode(kind, words, consts, target)
    if variant in ("c", "c_il"):
        return _c_decode(kind, words, consts, target)
    return _a_decode(kind, words, consts, target)
