"""FITQ 2.0 codes below 2 bits (fq0p5 .. fq1p75): option C lane decoders for the routed kernels (#1052).

Format (FORMAT_2_DEV sections 2, 2.1, 3): a 16x16 tile (value ``p`` = output ``p >> 4``, input ``p & 15``) is
``n = 256 / V`` steps of ``V`` consecutive values over a planar circular coarse ring of ``W = n * kS / 32`` U32
words (no fine words; low codes stay planar, the loader never reorders them). Step ``t`` is output ``t*V // 16``,
inputs ``(t*V) % 16 .. +V-1``; its state is the 32 stream bits ending at bit ``(t + 1) * kS``, and its ``V / 4``
quads come from ``a = x * K0[t & 3]`` / ``b = x * K1[t & 3]`` (families V16_LIN, V16_TERN, U4_V8, Q2).

Lane mappings (#1052 phase 0 design; every one ends with option C's registers, so the A16 producer's
``FITQ2_A16_K_PERM``, the natural INT8 order and the epilogue are those of the V=4 codes):

- ``c``     fq1p75 (V=4): steps ``8g + c``, ``8g + 4 + c`` (today's option C).
- ``split`` fq1, fq1p25, fq1p5 (V=8): quad ``c & 1`` of steps ``4g + (c >> 1)`` and ``4g + 2 + (c >> 1)``;
            fq0p5 (V=16): quad ``c`` of steps ``2g`` and ``2g + 1``. Two states per lane, no exchange.
- ``xchg``  fq0p75 (V=16): one state (step ``2g + (c & 1)``), quads of input groups ``c`` (kept) and ``c ^ 1``
            (sent), completed by one ``shfl.bfly 1`` (all 32 lanes must call).

Result registers: lane ``(g, c)`` gets ``r_h`` (``h = 0, 1``), byte ``v`` = ``q`` of output ``2g + h``, input
``4c + v``. Fragments are ``2q - 2*centre`` in FP16 (``m16n8k16``) and INT8 (``m16n8k32``) alike (``q <= 30``).
All per-lane positions, shifts and multipliers depend on the lane only (:func:`fitq2_low_lane_consts`), so a
kernel hoists them out of its K loop. CPU oracle: ``tests/_reference/fitq2_lowbit.py``.

Tile addressing is the caller's (``tile_base`` = shared byte address of the tile), so a later N64-major staging
(#1060) changes only the kernels' slab address math, never these decoders.
"""

from __future__ import annotations

from typing import NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import ld_shared_u32
from b12x.gemm.trellis_linear._fitq import FITQ_K0, FITQ_K1, _half_const


class Fitq2LowCode(NamedTuple):
    name: str
    v: int          # values per step
    ks: int         # coarse bits per step
    family: str     # V16_LIN, V16_TERN, U4_V8, Q2
    centre2: int    # twice the centre
    unit_bits: int  # FP32 unit
    mapping: str    # c, split, xchg

    @property
    def steps(self) -> int:
        return 256 // self.v

    @property
    def words(self) -> int:
        return self.steps * self.ks // 32


FITQ2_LOW_CODES: dict[str, Fitq2LowCode] = {code.name: code for code in (
    Fitq2LowCode("fq0p5", 16, 8, "V16_LIN", 3, 0x3F40BFF2, "split"),
    Fitq2LowCode("fq0p75", 16, 12, "V16_TERN", 2, 0x3FA43882, "xchg"),
    Fitq2LowCode("fq1", 8, 8, "U4_V8", 15, 0x3E56958A, "split"),
    Fitq2LowCode("fq1p25", 8, 10, "Q2", 30, 0x3E18AD25, "split"),
    Fitq2LowCode("fq1p5", 8, 12, "Q2", 30, 0x3E19EED5, "split"),
    Fitq2LowCode("fq1p75", 4, 7, "Q2", 30, 0x3E24ED9B, "c"),
)}
# Routed code ids (``fitq_<name>``, as the planner's FITQ_CODES) -> canonical names.
FITQ2_LOW_ROUTED: dict[str, str] = {f"fitq_{name}": name for name in FITQ2_LOW_CODES}


def fitq2_low_kind(code) -> str | None:
    """Canonical low-code name of a routed or canonical code id, else None."""
    if not isinstance(code, str):
        return None
    if code in FITQ2_LOW_CODES:
        return code
    return FITQ2_LOW_ROUTED.get(code)


def fitq2_is_low(code) -> bool:
    return fitq2_low_kind(code) is not None


def _spec(code: str) -> Fitq2LowCode:
    kind = fitq2_low_kind(code)
    if kind is None:
        raise ValueError(f"{code!r} is not a FITQ 2.0 code below 2 bits")
    return FITQ2_LOW_CODES[kind]


def fitq2_low_tile_bytes(code: str) -> int:
    return 4 * _spec(code).words


def _sel4(i: Int32, values):
    a, b, d, e = (Uint32(v) for v in values)
    return cutlass.select_(i < Int32(2), cutlass.select_(i == Int32(0), a, b), cutlass.select_(i == Int32(2), d, e))


def _lane_steps(spec: Fitq2LowCode, g: Int32, c: Int32):
    if spec.mapping == "c":
        return (Int32(8) * g + c, Int32(8) * g + Int32(4) + c)
    if spec.mapping == "split":
        if spec.v == 8:
            return (Int32(4) * g + (c >> Int32(1)), Int32(4) * g + Int32(2) + (c >> Int32(1)))
        return (Int32(2) * g, Int32(2) * g + Int32(1))
    # xchg (V=16 only here)
    return (Int32(2) * g + (c & Int32(1)),)


def _ring(spec: Fitq2LowCode, t: Int32):
    """Byte offsets of the two words holding step ``t``'s state and the left shift: the state is the upper 32 bits
    of ``(C[w]:C[w+1]) << o``."""
    bits = spec.steps * spec.ks
    a = (Int32(spec.ks) * (t + Int32(1)) + Int32(bits - 32)) % Int32(bits)
    w = a >> Int32(5)
    return w * Int32(4), ((w + Int32(1)) % Int32(spec.words)) * Int32(4), a & Int32(31)


def fitq2_low_lane_consts(lane: Int32, code: str):
    """Hoisted per-lane constants ``(offs, shifts, mults, qshifts)`` (tuples of Int32/Uint32): word byte offsets,
    state left shifts, quad multipliers and quad right shifts. Lane-only: compute once before the K loop."""
    spec = _spec(code)
    g, c = lane >> Int32(2), lane & Int32(3)
    steps = _lane_steps(spec, g, c)
    ph = [t & Int32(3) for t in steps]
    rings = [_ring(spec, t) for t in steps]
    if spec.ks == 8 and len(steps) == 2:
        # Both states lie in C[w0], C[w0+1] (kS = 8, adjacent or equal steps): two loads, shifts o0 and o1 (+32).
        w0, n0, o0 = rings[0]
        w1, _, o1 = rings[1]
        offs = (w0, n0)
        shifts = (o0, o1 + cutlass.select_(w1 == w0, Int32(0), Int32(32)))
    else:
        offs = tuple(x for r in rings for x in r[:2])
        shifts = tuple(r[2] for r in rings)
    fam = spec.family
    odd = c & Int32(1)
    if spec.mapping in ("c", "split"):
        if fam == "Q2":
            q = odd if spec.v == 8 else Int32(0)
            mults = tuple(cutlass.select_(q != Int32(0), _sel4(p, FITQ_K1), _sel4(p, FITQ_K0)) for p in ph)
        else:
            mults = tuple(_sel4(p, FITQ_K0) for p in ph)
        if fam == "U4_V8":
            qshifts = (odd * Int32(4),)
        elif fam in ("V16_LIN", "V16_TERN"):
            qshifts = (c * Int32(2),)
        else:
            qshifts = ()
    else:  # xchg, V16 (LIN or TERN): keep input group c, send c ^ 1
        mults = (_sel4(ph[0], FITQ_K0),)
        qshifts = (c * Int32(2), (c ^ Int32(1)) * Int32(2))
    return offs, shifts, mults, qshifts


@dsl_user_op
def _asm(n_out: int, ins, lines: list[str], *, loc=None, ip=None):
    values = [(Int32(v) if isinstance(v, Int32) else Uint32(v)).ir_value(loc=loc, ip=ip) for v in ins]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * n_out), values, "\n".join(lines),
        ",".join(["=&r"] * n_out + ["r"] * len(values)), has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n_out))


_REGS = "{ .reg .b32 x0, x1, A, S, t, r0, r1, p, ke, kn;"


def _named(n_out: int, named: list, lines: list[str]):
    ops = {name: f"${n_out + i}" for i, (name, _) in enumerate(named)}
    text = [ln.format(**ops) if "{" in ln and not ln.startswith("{ .reg") else ln for ln in lines]
    return _asm(n_out, [v for _, v in named], text)


def _quad(fam: str, x: str, k: str, s: str | None, out: str) -> list[str]:
    if fam == "Q2":
        return [f"mul.lo.u32 A, {x}, {k};", "shr.u32 t, A, 4;", "and.b32 t, t, 0x0f0f0f0f;",
                f"mad.lo.u32 {out}, t, 0xfffffff1, A;"]
    if fam == "U4_V8":
        return [f"mul.lo.u32 A, {x}, {k};", f"shr.u32 A, A, {s};", f"and.b32 {out}, A, 0x0f0f0f0f;"]
    if fam == "V16_LIN":
        return [f"mul.lo.u32 A, {x}, {k};", f"shr.u32 A, A, {s};", f"and.b32 {out}, A, 0x03030303;"]
    if fam == "V16_TERN":
        return [f"mul.lo.u32 A, {x}, {k};", "shr.u32 t, A, 1;", "and.b32 t, t, 0x55555555;", "sub.u32 S, A, t;",
                f"shr.u32 S, S, {s};", f"and.b32 {out}, S, 0x03030303;"]
    raise ValueError(fam)


def _conv_lines(target: str, centre2: int, regs: list[str]) -> list[str]:
    """Raw-q code words (clobbered) to fragments ``2q - centre2``: FP16 pairs per word, or INT8x4."""
    if target == "codes":
        return [f"mov.b32 ${i}, {r};" for i, r in enumerate(regs)]
    if target == "s8":
        bias = (128 - centre2) * 0x01010101
        lines = []
        for i, r in enumerate(regs):
            lines += [f"mad.lo.u32 {r}, {r}, 2, {bias:#x};", f"xor.b32 ${i}, {r}, 0x80808080;"]
        return lines
    if target != "f16":
        raise ValueError(f"unsupported low-code target {target!r}")
    lines = ["mov.b32 ke, 0x64646464;", f"mov.b32 kn, {_half_const(centre2):#x};"]
    for i, r in enumerate(regs):
        lines += [f"shl.b32 {r}, {r}, 1;", f"prmt.b32 p, {r}, ke, 0x4140;", f"add.rn.f16x2 ${2 * i}, p, kn;",
                  f"prmt.b32 p, {r}, ke, 0x4342;", f"add.rn.f16x2 ${2 * i + 1}, p, kn;"]
    return lines


def _n_out(target: str) -> int:
    return 4 if target == "f16" else 2


def _state_block(spec: Fitq2LowCode, tile_base: Int32, consts):
    offs, shifts, mults, qshifts = consts
    words = [ld_shared_u32(tile_base + o) for o in offs]
    wn = [f"c{i}" for i in range(len(words))]
    named = list(zip(wn, words)) + [(f"o{i}", Int32(o)) for i, o in enumerate(shifts)]
    named += [(f"k{i}", Uint32(k)) for i, k in enumerate(mults)]
    named += [(f"s{i}", Int32(s)) for i, s in enumerate(qshifts)]
    pairs = ((0, 1), (0, 1)) if len(words) == 2 and len(shifts) == 2 else tuple(
        (2 * i, 2 * i + 1) for i in range(len(shifts)))
    lines = [_REGS]
    for i, (a, b) in enumerate(pairs):
        lines.append(f"shf.l.clamp.b32 x{i}, {{{wn[b]}}}, {{{wn[a]}}}, {{o{i}}};")
    return named, lines


def fitq2_low_decode(tile_base: Int32, lane: Int32, consts, code: str, target: str):
    """Option C registers of the tile at shared byte address ``tile_base``: ``target`` ``codes`` (raw u8x4
    ``(r0, r1)``), ``f16`` (``(h0 b0, h0 b1, h1 b0, h1 b1)``) or ``s8`` (``(h0, h1)``), all ``2q - 2*centre``."""
    spec = _spec(code)
    fam = spec.family
    named, lines = _state_block(spec, tile_base, consts)
    if spec.mapping in ("c", "split"):
        s = "{s0}" if fam in ("U4_V8", "V16_LIN", "V16_TERN") else None
        lines += _quad(fam, "x0", "{k0}", s, "r0") + _quad(fam, "x1", "{k1}", s, "r1")
        return _named(_n_out(target), named, lines + _conv_lines(target, spec.centre2, ["r0", "r1"]) + ["}"])
    # xchg: one state, kept (group c) and sent (group c ^ 1) quads; convert after the exchange.
    if fam == "V16_TERN":
        lines += ["mul.lo.u32 A, x0, {k0};", "shr.u32 t, A, 1;", "and.b32 t, t, 0x55555555;", "sub.u32 S, A, t;",
                  "shr.u32 r0, S, {s0};", "and.b32 $0, r0, 0x03030303;", "shr.u32 r1, S, {s1};",
                  "and.b32 $1, r1, 0x03030303;"]
    else:
        lines += ["mul.lo.u32 A, x0, {k0};", "shr.u32 r0, A, {s0};", "and.b32 $0, r0, 0x03030303;",
                  "shr.u32 r1, A, {s1};", "and.b32 $1, r1, 0x03030303;"]
    keep, send = _named(2, named, lines + ["}"])
    recv = cute.arch.shuffle_sync_bfly(send, offset=1)
    odd = (lane & Int32(1)) != Int32(0)
    r0 = cutlass.select_(odd, recv, keep)
    r1 = cutlass.select_(odd, keep, recv)
    if target == "codes":
        return r0, r1
    return fitq2_low_codes_to(r0, r1, code, target)


def fitq2_low_codes_to(r0: Uint32, r1: Uint32, code: str, target: str):
    """Raw u8x4 codes ``(r0, r1)`` to ``f16`` (four FP16 pairs) or ``s8`` (two INT8x4) fragments ``2q - 2*centre``."""
    spec = _spec(code)
    return _named(_n_out(target), [("a", Uint32(r0)), ("b", Uint32(r1))],
                  [_REGS, "mov.b32 r0, {a};", "mov.b32 r1, {b};"]
                  + _conv_lines(target, spec.centre2, ["r0", "r1"]) + ["}"])


def fitq2_low_lane_codes_shared(tile_base: Int32, lane: Int32, code: str):
    """Raw u8x4 option C codes ``(r0, r1)`` (consts computed here; LICM hoists them)."""
    return fitq2_low_decode(tile_base, lane, fitq2_low_lane_consts(lane, code), code, "codes")


def fitq2_low_native_s8_shared(tile_base: Int32, lane: Int32, code: str):
    """Exact INT8x4 option C registers ``(h0, h1)`` = ``2q - 2*centre``."""
    return fitq2_low_decode(tile_base, lane, fitq2_low_lane_consts(lane, code), code, "s8")
