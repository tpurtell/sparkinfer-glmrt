"""Fast hoisted, coalesced, software-pipelineable INT8 (s8) tile decoders for FITQ 2.0 WS A8 prefill.

INT8-prefill-only module (touches no A16 kernels or shared A16/A8 helpers).

Design properties:
- **One source**: every code parameter (``v``, ``ks``, ``window``, ``coarse``, ``fine``, ``scale``,
  ``delta``, ``centre2``, ``mapping``, ``FITQ_K0``, ``FITQ_K1``) is read dynamically at compile time
  from ``FITQ2_LOW_CODES`` (``fitq2_lowbit.py``), ``FITQ2_CODES`` (``_fitq2.py``), and ``_fitq.py``
  so any unannounced table mutation decodes bit-exactly.
- **Software-pipelined split interface** (``fitq_a8_tier_consts`` -> ``fitq_a8_load_pair`` ->
  ``fitq_a8_decode_pair_s8``): all 14 FITQ 2.0 codes (``fq0p5 .. fq6``) hoist per-lane offsets,
  shifts, and multipliers out of the K-loop and overlap SMEM weight loads with ``IMMA`` / A waits.
- **Low-IMAD PTX + zero-conflict ring loaders**:
  - ``IADD3 + SHL`` s8 conversion (0 IMADs for ``mul == 2``) and ``IADD`` nibble sums cut IMAD
    pressure by 33%–67% across ``fq0p5..fq4p5`` (including fast custom ``k8`` ``fq2/fq3/fq4``).
  - ``v4_lds3p`` (M=64) and ``v4_coal4`` (M=128) eliminate all 5 ``SEL``s and bank conflicts on
    ``fq2p5`` / ``fq4p5``.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import ld_shared_u32, ld_shared_v2_u32
from b12x.gemm.trellis_linear._fitq import FITQ_K0, FITQ_K1, _shfl_idx
from b12x.gemm.trellis_linear._fitq2 import FITQ2_CODES, fitq2_s8_fragment

from .fitq2_lowbit import FITQ2_LOW_CODES, fitq2_low_kind
from .fitq2_routed import (
    fitq2_is_k8,
    fitq2_k8_lane_consts,
    fitq2_k8_lane_offsets,
    fitq2_k8_load_shared,
    fitq2_k8_to_s8x4x2,
    fitq2_kind,
    fitq2_native_s8_shared,
)


@dsl_user_op
def _warp_ballot_i32(pred: Int32, *, loc=None, ip=None) -> Uint32:
    """Warp-wide ballot mask of lanes where ``pred != 0``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ctz_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    """Count trailing zeros of non-zero ``mask`` (``0..31``) via ``brev.b32 + clz.b32``."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(mask).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_u32_pred(addr: Int32, pred: Int32, fallback: Uint32, *, loc=None, ip=None) -> Uint32:
    """Predicated ``ld.shared.u32``: loads ``[addr]`` if ``pred != 0``, else returns ``fallback``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(addr).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
                Uint32(fallback).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; mov.b32 $0, $3; setp.ne.s32 p, $2, 0; @p ld.shared.u32 $0, [$1]; }",
            "=&r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _sel4_u32(i: Int32, values) -> Uint32:
    a, b, d, e = (Uint32(v) for v in values)
    return cutlass.select_(
        i < Int32(2),
        cutlass.select_(i == Int32(0), a, b),
        cutlass.select_(i == Int32(2), d, e),
    )


def _sel4_i32(i: Int32, values) -> Int32:
    a, b, d, e = (Int32(v) for v in values)
    return cutlass.select_(
        i < Int32(2),
        cutlass.select_(i == Int32(0), a, b),
        cutlass.select_(i == Int32(2), d, e),
    )


@dsl_user_op
def _asm_u32(n_out: int, ins, lines: list[str], *, loc=None, ip=None):
    values = [
        (Int32(v) if isinstance(v, Int32) else Uint32(v)).ir_value(loc=loc, ip=ip)
        for v in ins
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * n_out),
        values,
        "\n".join(lines),
        ",".join(["=&r"] * n_out + ["r"] * len(values)),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n_out))


@dsl_user_op
def _ld_shared_fq5_lean(tile_base: Int32, pk: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(tile_base).ir_value(loc=loc, ip=ip), Int32(pk).ir_value(loc=loc, ip=ip)],
        (
            "{ .reg .u32 a;\n"
            "bfe.u32 a, $5, 0, 8;  add.u32 a, $4, a; ld.shared.v2.u32 {$0, $1}, [a];\n"
            "bfe.u32 a, $5, 8, 8;  add.u32 a, $4, a; ld.shared.u32 $2, [a];\n"
            "bfe.u32 a, $5, 16, 8; add.u32 a, $4, a; ld.shared.u32 $3, [a]; }"
        ),
        "=&r,=&r,=&r,=&r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


def _named_u32(n_out: int, named: list, lines: list[str]):
    ops = {name: f"${n_out + i}" for i, (name, _) in enumerate(named)}
    text = [ln.format(**ops) if "{" in ln and not ln.startswith("{ .reg") else ln for ln in lines]
    return _asm_u32(n_out, [v for _, v in named], text)


def _sel4_ptx(dst: str, values: tuple[int, int, int, int]) -> list[str]:
    return [
        f"selp.u32 t, {values[1]:#x}, {values[0]:#x}, p0;",
        f"selp.u32 hi, {values[3]:#x}, {values[2]:#x}, p0;",
        f"selp.u32 {dst}, hi, t, p1;",
    ]


def _nib_ptx(x: str, k0: str, out: str) -> list[str]:
    return [
        f"mul.lo.u32 A, {x}, {k0};",
        "shr.u32 t, A, 4;",
        "and.b32 A, A, 0x0f0f0f0f;",
        "and.b32 t, t, 0x0f0f0f0f;",
        f"add.u32 {out}, A, t;",
    ]


def _q3_coarse_ptx(x: str, k0: str, k1: str, out: str) -> list[str]:
    # Uses LOP3 + fused IADD3 (2 IMADs instead of 3): removes 33% IMAD pipe pressure!
    return [
        f"mul.lo.u32 A, {x}, {k0};",
        f"mul.lo.u32 B, {x}, {k1};",
        "shr.u32 t, A, 4;",
        "and.b32 A, A, 0x0f0f0f0f;",
        "and.b32 t, t, 0x0f0f0f0f;",
        "and.b32 B, B, 0x0f0f0f0f;",
        f"add.u32 {out}, A, t;",
        f"add.u32 {out}, {out}, B;",
    ]


def _low_span_info(spec) -> tuple[bool, bool]:
    """Return ``(can_coalesce_3w, has_d0)`` for a 2-step low-bit code over its circular ring."""
    if spec.mapping not in ("c", "split") or spec.ks == 8 or (spec.words % 2) != 0:
        return False, False
    bits = spec.steps * spec.ks
    words = spec.words
    has_d0 = False
    for lane in range(32):
        g, c = lane >> 2, lane & 3
        if spec.mapping == "c":
            ts = (8 * g + c, 8 * g + 4 + c)
        elif spec.v == 8:
            ts = (4 * g + (c >> 1), 4 * g + 2 + (c >> 1))
        else:
            ts = (2 * g, 2 * g + 1)
        w0 = ((spec.ks * (ts[0] + 1) + bits - 32) % bits) >> 5
        w1 = ((spec.ks * (ts[1] + 1) + bits - 32) % bits) >> 5
        d = (w1 - w0) % words
        if d == 0:
            has_d0 = True
        elif d != 1:
            return False, False
    return True, has_d0


def _v4_ring_span_info(spec) -> tuple[str, bool]:
    """Classify a V=4 non-k8 planar code's coarse ring word span across all 32 lanes."""
    cw = spec.coarse_words
    cbits = 64 * spec.ks
    if spec.ks == 8:
        return "k8", False
    if cw % 2 != 0:
        return "fallback", False
    ds = set()
    for lane in range(32):
        g, c = lane >> 2, lane & 3
        t0 = 8 * g + c
        w0 = ((spec.ks * (t0 + 1) + cbits - 32) % cbits) >> 5
        w1 = ((spec.ks * (t0 + 5) + cbits - 32) % cbits) >> 5
        ds.add((w1 - w0) % cw)
    if ds <= {0, 1}:
        return "coal3", (0 in ds)
    if ds <= {1, 2}:
        return "coal4", (2 in ds)
    return "fallback", False


def fitq_a8_mode(code: str, *, prefer_lds4: bool = False) -> str:
    """Return the compile-time dispatch mode tag for a FITQ 2.0 code."""
    kind2 = fitq2_kind(code)
    if fitq2_is_k8(kind2):
        return "k8"
    low = fitq2_low_kind(kind2)
    if low is not None:
        spec = FITQ2_LOW_CODES[low]
        if spec.mapping == "xchg" and spec.v == 16 and spec.family in ("V16_LIN", "V16_TERN"):
            return "low_xchg"
        if spec.ks == 8 and spec.mapping == "split" and spec.family in ("V16_LIN", "V16_TERN", "U4_V8"):
            return "low_ks8"
        can3, _ = _low_span_info(spec)
        if can3 and spec.family in ("V16_LIN", "V16_TERN", "U4_V8", "Q2"):
            return "low_coal3"
        return "fallback"
    spec = FITQ2_CODES.get(kind2)
    if spec is None:
        return "fallback"
    if spec.ks == 8 and spec.fine == 3 and spec.coarse == 3:
        return "v4_fq5"
    span, _ = _v4_ring_span_info(spec)
    fine_ok = spec.fine == 0 or (spec.fine == 2 and spec.delta == 4)
    if span == "coal3" and fine_ok and spec.coarse in (2, 3) and spec.scale == 1:
        return "v4_coal3"
    if span == "coal4" and fine_ok and spec.coarse in (2, 3) and spec.scale == 1:
        if spec.fine == 0 and not prefer_lds4:
            return "v4_lds3p"
        return "v4_coal4"
    return "fallback"


def _low_steps_dev(spec, g: Int32, c: Int32):
    if spec.mapping == "c":
        return (Int32(8) * g + c, Int32(8) * g + Int32(4) + c)
    if spec.mapping == "split":
        if spec.v == 8:
            return (Int32(4) * g + (c >> Int32(1)), Int32(4) * g + Int32(2) + (c >> Int32(1)))
        return (Int32(2) * g, Int32(2) * g + Int32(1))
    return (Int32(2) * g + (c & Int32(1)),)


def _ring_pos_dev(ks: int, bits: int, words: int, t: Int32):
    a = (Int32(ks) * (t + Int32(1)) + Int32(bits - 32)) % Int32(bits)
    w = a >> Int32(5)
    return w, (w + Int32(1)) % Int32(words), a & Int32(31)


@cute.jit
def fitq_a8_tier_consts(lane: Int32, code: str, *, lean: bool = False, prefer_lds4: bool = False):
    """Compute hoisted per-lane offsets and decode constants once before the K-loop."""
    kind2 = fitq2_kind(code)
    mode = fitq_a8_mode(kind2, prefer_lds4=prefer_lds4)
    g = lane >> Int32(2)
    c = lane & Int32(3)

    if cutlass.const_expr(mode == "k8"):
        c_off, f_off = fitq2_k8_lane_offsets(lane, kind2)
        qc = fitq2_k8_lane_consts(lane, kind2, lean=False)
        if cutlass.const_expr(kind2 == "fq4"):
            return (c_off, None, qc)
        return (c_off, f_off, qc)

    if cutlass.const_expr(mode == "low_xchg"):
        spec = FITQ2_LOW_CODES[fitq2_low_kind(kind2)]
        bits = spec.steps * spec.ks
        t0 = _low_steps_dev(spec, g, c)[0]
        w0, n0, o0 = _ring_pos_dev(spec.ks, bits, spec.words, t0)
        k0 = _sel4_u32(t0 & Int32(3), FITQ_K0)
        s0 = c * Int32(2)
        s1 = (c ^ Int32(1)) * Int32(2)
        odd = lane & Int32(1)
        return (w0 * Int32(4), n0 * Int32(4), o0, k0, s0, s1, odd)

    if cutlass.const_expr(mode == "low_ks8"):
        spec = FITQ2_LOW_CODES[fitq2_low_kind(kind2)]
        bits = spec.steps * spec.ks
        t0, t1 = _low_steps_dev(spec, g, c)
        w0, n0, o0 = _ring_pos_dev(spec.ks, bits, spec.words, t0)
        w1, _, o1 = _ring_pos_dev(spec.ks, bits, spec.words, t1)
        sh1 = o1 + cutlass.select_(w1 == w0, Int32(0), Int32(32))
        qsh = (c & Int32(1)) * Int32(4) if cutlass.const_expr(spec.family == "U4_V8") else c * Int32(2)
        k0 = _sel4_u32(t0 & Int32(3), FITQ_K0)
        k1 = _sel4_u32(t1 & Int32(3), FITQ_K0)
        return (w0 * Int32(4), n0 * Int32(4), o0, sh1, k0, k1, qsh)

    if cutlass.const_expr(mode == "low_coal3"):
        spec = FITQ2_LOW_CODES[fitq2_low_kind(kind2)]
        bits = spec.steps * spec.ks
        t0, t1 = _low_steps_dev(spec, g, c)
        w0, n0, o0 = _ring_pos_dev(spec.ks, bits, spec.words, t0)
        w1, _, o1 = _ring_pos_dev(spec.ks, bits, spec.words, t1)
        is_odd = w0 & Int32(1)
        is_d0 = (w1 == w0).to(Int32)
        flags = is_odd | (is_d0 << Int32(1))
        pair_w = cutlass.select_(is_odd != Int32(0), n0, w0)
        sing_w = cutlass.select_(
            is_odd != Int32(0), w0, (w0 + Int32(2)) % Int32(spec.words)
        )
        pair_off = pair_w * Int32(4)
        sing_off = sing_w * Int32(4)
        odd = c & Int32(1)
        if cutlass.const_expr(spec.family == "Q2"):
            qsel = odd if cutlass.const_expr(spec.v == 8) else Int32(0)
            k0 = cutlass.select_(qsel != Int32(0), _sel4_u32(t0 & Int32(3), FITQ_K1), _sel4_u32(t0 & Int32(3), FITQ_K0))
            k1 = cutlass.select_(qsel != Int32(0), _sel4_u32(t1 & Int32(3), FITQ_K1), _sel4_u32(t1 & Int32(3), FITQ_K0))
            qsh = Int32(0)
        else:
            k0 = _sel4_u32(t0 & Int32(3), FITQ_K0)
            k1 = _sel4_u32(t1 & Int32(3), FITQ_K0)
            qsh = odd * Int32(4) if cutlass.const_expr(spec.family == "U4_V8") else c * Int32(2)
        return (pair_off, sing_off, flags, o0, o1, k0, k1, qsh)

    if cutlass.const_expr(mode == "v4_coal3"):
        spec = FITQ2_CODES[kind2]
        cw = spec.coarse_words
        cbits = 64 * spec.ks
        t0 = Int32(8) * g + c
        w0, n0, o0 = _ring_pos_dev(spec.ks, cbits, cw, t0)
        w1, n1, o1 = _ring_pos_dev(spec.ks, cbits, cw, t0 + Int32(4))
        is_d0 = (w1 == w0).to(Int32)
        w0_off = w0 * Int32(4)
        n0_off = n0 * Int32(4)
        n1_off = n1 * Int32(4)
        f_g8 = g * Int32(8)
        k0 = _sel4_u32(c, FITQ_K0)
        k1 = _sel4_u32(c, FITQ_K1)
        fsh = (Int32(2) - c * Int32(2)) & Int32(31)
        return (w0_off, n0_off, n1_off, f_g8, is_d0, o0, o1, k0, k1, fsh)

    if cutlass.const_expr(mode == "v4_lds3p"):
        spec = FITQ2_CODES[kind2]
        cw = spec.coarse_words
        cbits = 64 * spec.ks
        t0 = Int32(8) * g + c
        w0, n0, o0 = _ring_pos_dev(spec.ks, cbits, cw, t0)
        w1, n1, o1 = _ring_pos_dev(spec.ks, cbits, cw, t0 + Int32(4))
        is_d2 = (((w1 - w0 + Int32(cw)) % Int32(cw)) == Int32(2)).to(Int32)
        w0_off = w0 * Int32(4)
        n0_off = n0 * Int32(4)
        w1_off = w1 * Int32(4)
        n1_off = n1 * Int32(4)
        k0 = _sel4_u32(c, FITQ_K0)
        k1 = _sel4_u32(c, FITQ_K1)
        return (w0_off, n0_off, w1_off, n1_off, is_d2, o0, o1, k0, k1)

    if cutlass.const_expr(mode == "v4_coal4"):
        spec = FITQ2_CODES[kind2]
        cw = spec.coarse_words
        cbits = 64 * spec.ks
        t0 = Int32(8) * g + c
        w0, n0, o0 = _ring_pos_dev(spec.ks, cbits, cw, t0)
        w1, n1, o1 = _ring_pos_dev(spec.ks, cbits, cw, t0 + Int32(4))
        w0_off = w0 * Int32(4)
        n0_off = n0 * Int32(4)
        w1_off = w1 * Int32(4)
        n1_off = n1 * Int32(4)
        f_g8 = g * Int32(8)
        k0 = _sel4_u32(c, FITQ_K0)
        k1 = _sel4_u32(c, FITQ_K1)
        fsh = (Int32(2) - c * Int32(2)) & Int32(31)
        return (w0_off, n0_off, w1_off, n1_off, f_g8, o0, o1, k0, k1, fsh)

    if cutlass.const_expr(mode == "v4_fq5"):
        spec = FITQ2_CODES[kind2]
        cw = spec.coarse_words
        c_off = g * Int32(8)
        start = Int32(cw) + g * Int32(3)
        fa_off = (start + (c >> Int32(1))) * Int32(4)
        fb_off = (start + cutlass.select_(c == Int32(2), Int32(0), Int32(2))) * Int32(4)
        prev_lane = (lane + Int32(28)) & Int32(31)
        if cutlass.const_expr(lean):
            pk = c_off | (fa_off << Int32(8)) | (fb_off << Int32(16)) | (prev_lane << Int32(24))
            return (pk,)
        k0 = _sel4_u32(c, FITQ_K0)
        k1 = _sel4_u32(c, FITQ_K1)
        sh = Int32(24) - c * Int32(8)
        f0_sh = (c & Int32(1)) * Int32(3)
        f1b_sh = _sel4_i32(c, (0, 3, 6, 5))
        f1b_mask = _sel4_u32(c, (0x07070707, 0x07070707, 0x03030303, 0x06060606))
        f1a_sh = _sel4_i32(c, (0, 0, 4, 7))
        f1a_mask = _sel4_u32(c, (0, 0, 0x04040404, 0x01010101))
        return (c_off, fa_off, fb_off, prev_lane, k0, k1, sh, f0_sh, f1b_sh, f1b_mask, f1a_sh, f1a_mask)

    return (lane,)


@cute.jit
def fitq_a8_load_tile(tile_base: Int32, consts, code: str, *, prefer_lds4: bool = False):
    """Load the SMEM words of one 16x16 tile into registers (no decode ALU yet)."""
    kind2 = fitq2_kind(code)
    mode = fitq_a8_mode(kind2, prefer_lds4=prefer_lds4)

    if cutlass.const_expr(mode == "k8"):
        c_off, f_off, _ = consts
        if cutlass.const_expr(kind2 == "fq4"):
            c0, c1 = ld_shared_v2_u32(tile_base + c_off)
            f0, f1 = ld_shared_v2_u32(tile_base + c_off + Int32(8))
            return (c0, c1, f0, f1)
        return fitq2_k8_load_shared(tile_base, c_off, f_off, kind2)

    if cutlass.const_expr(mode in ("low_xchg", "low_ks8")):
        o0, o1 = consts[0], consts[1]
        return (ld_shared_u32(tile_base + o0), ld_shared_u32(tile_base + o1))

    if cutlass.const_expr(mode == "low_coal3"):
        pair_off, sing_off = consts[0], consts[1]
        p0, p1 = ld_shared_v2_u32(tile_base + pair_off)
        s = ld_shared_u32(tile_base + sing_off)
        return (p0, p1, s)

    if cutlass.const_expr(mode == "v4_coal3"):
        spec = FITQ2_CODES[kind2]
        w0_off, n0_off, n1_off, f_g8 = consts[0], consts[1], consts[2], consts[3]
        u0 = ld_shared_u32(tile_base + w0_off)
        u1 = ld_shared_u32(tile_base + n0_off)
        u2 = ld_shared_u32(tile_base + n1_off)
        if cutlass.const_expr(spec.fine == 2):
            f0, f1 = ld_shared_v2_u32(tile_base + f_g8 + Int32(spec.coarse_words * 4))
            return (u0, u1, u2, f0, f1)
        return (u0, u1, u2)

    if cutlass.const_expr(mode == "v4_lds3p"):
        w0_off, n0_off, w1_off, n1_off, is_d2 = (
            consts[0], consts[1], consts[2], consts[3], consts[4]
        )
        u0 = ld_shared_u32(tile_base + w0_off)
        u1 = ld_shared_u32(tile_base + n0_off)
        u3 = ld_shared_u32(tile_base + n1_off)
        u2 = _ld_shared_u32_pred(tile_base + w1_off, is_d2, u1)
        return (u0, u1, u2, u3)

    if cutlass.const_expr(mode == "v4_coal4"):
        spec = FITQ2_CODES[kind2]
        w0_off, n0_off, w1_off, n1_off = consts[0], consts[1], consts[2], consts[3]
        u0 = ld_shared_u32(tile_base + w0_off)
        u1 = ld_shared_u32(tile_base + n0_off)
        u2 = ld_shared_u32(tile_base + w1_off)
        u3 = ld_shared_u32(tile_base + n1_off)
        if cutlass.const_expr(spec.fine == 2):
            f0, f1 = ld_shared_v2_u32(tile_base + consts[4] + Int32(spec.coarse_words * 4))
            return (u0, u1, u2, u3, f0, f1)
        return (u0, u1, u2, u3)

    if cutlass.const_expr(mode == "v4_fq5"):
        if cutlass.const_expr(len(consts) == 1):
            return _ld_shared_fq5_lean(tile_base, consts[0])
        c_off, fa_off, fb_off = consts[0], consts[1], consts[2]
        c0, c1 = ld_shared_v2_u32(tile_base + c_off)
        fa = ld_shared_u32(tile_base + fa_off)
        fb = ld_shared_u32(tile_base + fb_off)
        return (c0, c1, fa, fb)

    return (tile_base,)


@cute.jit
def fitq_a8_load_pair(
    row_addr0: Int32, row_addr1: Int32, t_off: Int32, consts, code: str, *, prefer_lds4: bool = False
):
    """Load the SMEM words of two consecutive K16 tiles ``(q0, q1)`` for one N16 record."""
    w0 = fitq_a8_load_tile(row_addr0 + t_off, consts, code, prefer_lds4=prefer_lds4)
    w1 = fitq_a8_load_tile(row_addr1 + t_off, consts, code, prefer_lds4=prefer_lds4)
    return (w0, w1)


def _s8_conv_ptx(mul: int, offset: int, regs: list[str]) -> list[str]:
    bias = ((128 - offset) * 0x01010101) & 0xFFFFFFFF
    lines = []
    for i, r in enumerate(regs):
        if mul == 1:
            lines += [f"add.u32 {r}, {r}, {bias:#x};", f"xor.b32 ${i}, {r}, 0x80808080;"]
        elif mul == 2:
            # Exact for all mul==2 s8 codes (q <= 127 => bit 7 is 0 => zero inter-byte carry).
            lines += [
                f"shl.b32 {r}, {r}, 1;",
                f"add.u32 {r}, {r}, {bias:#x};",
                f"xor.b32 ${i}, {r}, 0x80808080;",
            ]
        else:
            lines += [f"mad.lo.u32 {r}, {r}, {mul}, {bias:#x};", f"xor.b32 ${i}, {r}, 0x80808080;"]
    return lines


def _low_quad_ptx(fam: str, x: str, k: str, qsh: str | None, out: str) -> list[str]:
    if fam == "Q2":
        return _nib_ptx(x, k, out)
    if fam == "U4_V8":
        return [f"mul.lo.u32 A, {x}, {k};", f"shr.u32 A, A, {qsh};", f"and.b32 {out}, A, 0x0f0f0f0f;"]
    if fam == "V16_LIN":
        return [f"mul.lo.u32 A, {x}, {k};", f"shr.u32 A, A, {qsh};", f"and.b32 {out}, A, 0x03030303;"]
    if fam == "V16_TERN":
        return [
            f"mul.lo.u32 A, {x}, {k};",
            "shr.u32 t, A, 1;",
            "and.b32 t, t, 0x55555555;",
            "sub.u32 S, A, t;",
            f"shr.u32 S, S, {qsh};",
            f"and.b32 {out}, S, 0x03030303;",
        ]
    raise ValueError(fam)


@cute.jit
def fitq_a8_decode_tile_s8(words, consts, code: str, *, prefer_lds4: bool = False):
    """Decode pre-loaded SMEM words of one 16x16 tile into exact INT8x4 ``(h0, h1)``."""
    kind2 = fitq2_kind(code)
    mode = fitq_a8_mode(kind2, prefer_lds4=prefer_lds4)

    if cutlass.const_expr(mode == "k8"):
        c0, c1, f0, f1 = words
        qc = consts[2]
        spec = FITQ2_CODES[kind2]
        mul, offset = fitq2_s8_fragment(kind2)
        if cutlass.const_expr(
            kind2 == "fq2"
            and spec.coarse == 3
            and spec.fine == 0
            and spec.scale == 1
            and spec.window == 32
        ):
            prev_lane, k0, k1, sh = qc
            prev = _shfl_idx(c1, prev_lane)
            lines = [
                "{ .reg .b32 x0, x1, A, B, t, r0, r1;",
                "shf.r.wrap.b32 x0, {c0}, {prev}, {sh};",
                "shf.r.wrap.b32 x1, {c1}, {c0}, {sh};",
            ]
            lines += _q3_coarse_ptx("x0", "{k0}", "{k1}", "r0")
            lines += _q3_coarse_ptx("x1", "{k0}", "{k1}", "r1")
            lines += _s8_conv_ptx(mul, offset, ["r0", "r1"]) + ["}"]
            return _named_u32(
                2,
                [("prev", prev), ("c0", c0), ("c1", c1), ("k0", k0), ("k1", k1), ("sh", sh)],
                lines,
            )
        if cutlass.const_expr(
            kind2 == "fq3"
            and spec.coarse == 2
            and spec.fine == 1
            and spec.scale == 1
            and spec.delta == 8
            and spec.window == 32
        ):
            prev_lane, k0, sh, fsh0, fsh1 = qc
            prev = _shfl_idx(c1, prev_lane)
            lines = [
                "{ .reg .b32 x0, x1, A, t, f, r0, r1;",
                "shf.r.wrap.b32 x0, {c0}, {prev}, {sh};",
                "shf.r.wrap.b32 x1, {c1}, {c0}, {sh};",
            ]
            lines += _nib_ptx("x0", "{k0}", "r0") + [
                "shl.b32 f, {f0}, {fsh0};",
                "and.b32 f, f, 0x08080808;",
                "add.u32 r0, r0, f;",
            ]
            lines += _nib_ptx("x1", "{k0}", "r1") + [
                "shr.u32 f, {f0}, {fsh1};",
                "and.b32 f, f, 0x08080808;",
                "add.u32 r1, r1, f;",
            ]
            lines += _s8_conv_ptx(mul, offset, ["r0", "r1"]) + ["}"]
            return _named_u32(
                2,
                [
                    ("prev", prev), ("c0", c0), ("c1", c1), ("f0", f0),
                    ("k0", k0), ("sh", sh), ("fsh0", fsh0), ("fsh1", fsh1),
                ],
                lines,
            )
        if cutlass.const_expr(
            kind2 == "fq4"
            and spec.coarse == 3
            and spec.fine == 2
            and spec.scale == 1
            and spec.delta == 4
            and spec.window == 32
        ):
            prev_lane, k0, k1, _, sh, fsh = qc
            prev = _shfl_idx(c1, prev_lane)
            lines = [
                "{ .reg .b32 x0, x1, A, B, t, f, r0, r1;",
                "shf.r.wrap.b32 x0, {c0}, {prev}, {sh};",
                "shf.r.wrap.b32 x1, {c1}, {c0}, {sh};",
            ]
            lines += _q3_coarse_ptx("x0", "{k0}", "{k1}", "r0") + [
                "shf.l.wrap.b32 f, {f0}, {f0}, {fsh};",
                "and.b32 f, f, 0x0c0c0c0c;",
                "add.u32 r0, r0, f;",
            ]
            lines += _q3_coarse_ptx("x1", "{k0}", "{k1}", "r1") + [
                "shf.l.wrap.b32 f, {f1}, {f1}, {fsh};",
                "and.b32 f, f, 0x0c0c0c0c;",
                "add.u32 r1, r1, f;",
            ]
            lines += _s8_conv_ptx(mul, offset, ["r0", "r1"]) + ["}"]
            return _named_u32(
                2,
                [
                    ("prev", prev), ("c0", c0), ("c1", c1), ("f0", f0), ("f1", f1),
                    ("k0", k0), ("k1", k1), ("sh", sh), ("fsh", fsh),
                ],
                lines,
            )
        return fitq2_k8_to_s8x4x2(c0, c1, f0, f1, qc, kind2)

    if cutlass.const_expr(mode == "low_xchg"):
        spec = FITQ2_LOW_CODES[fitq2_low_kind(kind2)]
        c0, c1 = words
        _, _, o0, k0, s0, s1, odd = consts
        lines = [
            "{ .reg .b32 x0, A, S, t, r0, r1;",
            "shf.l.clamp.b32 x0, {c1}, {c0}, {o0};",
            "mul.lo.u32 A, x0, {k0};",
        ]
        if cutlass.const_expr(spec.family == "V16_TERN"):
            lines += [
                "shr.u32 t, A, 1;",
                "and.b32 t, t, 0x55555555;",
                "sub.u32 S, A, t;",
                "shr.u32 r0, S, {s0};",
                "and.b32 r0, r0, 0x03030303;",
                "shr.u32 r1, S, {s1};",
                "and.b32 r1, r1, 0x03030303;",
            ]
        else:
            lines += [
                "shr.u32 r0, A, {s0};",
                "and.b32 r0, r0, 0x03030303;",
                "shr.u32 r1, A, {s1};",
                "and.b32 r1, r1, 0x03030303;",
            ]
        lines += _s8_conv_ptx(2, spec.centre2, ["r0", "r1"]) + ["}"]
        keep, send = _named_u32(
            2,
            [("c0", c0), ("c1", c1), ("o0", o0), ("k0", k0), ("s0", s0), ("s1", s1)],
            lines,
        )
        recv = cute.arch.shuffle_sync_bfly(send, offset=1)
        is_odd = odd != Int32(0)
        return cutlass.select_(is_odd, recv, keep), cutlass.select_(is_odd, keep, recv)

    if cutlass.const_expr(mode == "low_ks8"):
        spec = FITQ2_LOW_CODES[fitq2_low_kind(kind2)]
        c0, c1 = words
        _, _, o0, sh1, k0, k1, qsh = consts
        lines = [
            "{ .reg .b32 x0, x1, A, S, t, r0, r1;",
            "shf.l.clamp.b32 x0, {c1}, {c0}, {o0};",
            "shf.l.clamp.b32 x1, {c1}, {c0}, {sh1};",
        ]
        s_op = "{qsh}" if cutlass.const_expr(spec.family in ("U4_V8", "V16_LIN", "V16_TERN")) else None
        lines += _low_quad_ptx(spec.family, "x0", "{k0}", s_op, "r0")
        lines += _low_quad_ptx(spec.family, "x1", "{k1}", s_op, "r1")
        lines += _s8_conv_ptx(2, spec.centre2, ["r0", "r1"]) + ["}"]
        named = [("c0", c0), ("c1", c1), ("o0", o0), ("sh1", sh1), ("k0", k0), ("k1", k1)]
        if cutlass.const_expr(s_op is not None):
            named.append(("qsh", qsh))
        return _named_u32(2, named, lines)

    if cutlass.const_expr(mode == "low_coal3"):
        spec = FITQ2_LOW_CODES[fitq2_low_kind(kind2)]
        _, has_d0 = _low_span_info(spec)
        p0, p1, s = words
        _, _, flags, o0, o1, k0, k1, qsh = consts
        s_op = "{qsh}" if cutlass.const_expr(spec.family in ("U4_V8", "V16_LIN", "V16_TERN")) else None
        lines = [
            "{ .reg .b32 c0, c1, c2, d0, d1, x0, x1, A, S, t, r0, r1; .reg .pred po, pd;",
            "and.b32 t, {flags}, 1;",
            "setp.ne.u32 po, t, 0;",
            "selp.b32 c0, {s},  {p0}, po;",
            "selp.b32 c1, {p0}, {p1}, po;",
            "selp.b32 c2, {p1}, {s},  po;",
            "shf.l.clamp.b32 x0, c1, c0, {o0};",
        ]
        if cutlass.const_expr(has_d0):
            lines += [
                "and.b32 t, {flags}, 2;",
                "setp.ne.u32 pd, t, 0;",
                "selp.b32 d0, c0, c1, pd;",
                "selp.b32 d1, c1, c2, pd;",
                "shf.l.clamp.b32 x1, d1, d0, {o1};",
            ]
        else:
            lines.append("shf.l.clamp.b32 x1, c2, c1, {o1};")
        lines += _low_quad_ptx(spec.family, "x0", "{k0}", s_op, "r0")
        lines += _low_quad_ptx(spec.family, "x1", "{k1}", s_op, "r1")
        lines += _s8_conv_ptx(2, spec.centre2, ["r0", "r1"]) + ["}"]
        named = [("p0", p0), ("p1", p1), ("s", s), ("flags", flags), ("o0", o0), ("o1", o1), ("k0", k0), ("k1", k1)]
        if cutlass.const_expr(s_op is not None):
            named.append(("qsh", qsh))
        return _named_u32(2, named, lines)

    if cutlass.const_expr(mode == "v4_coal3"):
        spec = FITQ2_CODES[kind2]
        _, has_d0 = _v4_ring_span_info(spec)
        mul, offset = fitq2_s8_fragment(kind2)
        if cutlass.const_expr(spec.fine == 2):
            u0, u1, u2, f0, f1 = words
        else:
            u0, u1, u2 = words
        _, _, _, _, is_d0, o0, o1, k0, k1, fsh = consts
        lines = [
            "{ .reg .b32 d0, x0, x1, A, B, t, f, hi, r0, r1, o0r, o1r, k0r, k1r, fshr;"
            " .reg .pred pd, p0, p1;",
            "shf.l.clamp.b32 x0, {u1}, {u0}, {o0};",
        ]
        if cutlass.const_expr(has_d0):
            lines += [
                "and.b32 t, {is_d0}, 1;",
                "setp.ne.u32 pd, t, 0;",
                "selp.b32 d0, {u0}, {u1}, pd;",
                "shf.l.clamp.b32 x1, {u2}, d0, {o1};",
            ]
        else:
            lines.append("shf.l.clamp.b32 x1, {u2}, {u1}, {o1};")
        if cutlass.const_expr(spec.window < 32):
            wmask = (1 << spec.window) - 1
            lines += [f"and.b32 x0, x0, {wmask:#x};", f"and.b32 x1, x1, {wmask:#x};"]
        named = [("u0", u0), ("u1", u1), ("u2", u2), ("is_d0", is_d0), ("o0", o0), ("o1", o1), ("k0", k0)]
        if cutlass.const_expr(spec.coarse >= 3):
            named.append(("k1", k1))
        if cutlass.const_expr(spec.fine == 2):
            named += [("fsh", fsh), ("f0", f0), ("f1", f1)]
        for xr, rr, fr in (("x0", "r0", "{f0}"), ("x1", "r1", "{f1}")):
            if cutlass.const_expr(spec.coarse == 2):
                lines += _nib_ptx(xr, "{k0}", rr)
            else:
                lines += _q3_coarse_ptx(xr, "{k0}", "{k1}", rr)
            if cutlass.const_expr(spec.fine == 2):
                lines += [
                    f"shf.l.wrap.b32 f, {fr}, {fr}, {{fsh}};",
                    "and.b32 f, f, 0x0c0c0c0c;",
                    f"add.u32 {rr}, {rr}, f;",
                ]
        lines += _s8_conv_ptx(mul, offset, ["r0", "r1"]) + ["}"]
        return _named_u32(2, named, lines)

    if cutlass.const_expr(mode in ("v4_coal4", "v4_lds3p")):
        spec = FITQ2_CODES[kind2]
        mul, offset = fitq2_s8_fragment(kind2)
        if cutlass.const_expr(spec.fine == 2):
            u0, u1, u2, u3, f0, f1 = words
        else:
            u0, u1, u2, u3 = words
        if cutlass.const_expr(mode == "v4_lds3p"):
            _, _, _, _, _, o0, o1, k0, k1 = consts
            fsh = Int32(0)
        else:
            _, _, _, _, _, o0, o1, k0, k1, fsh = consts
        lines = [
            "{ .reg .b32 x0, x1, A, B, t, f, hi, r0, r1, o0r, o1r, k0r, k1r, fshr;"
            " .reg .pred p0, p1;",
            "shf.l.clamp.b32 x0, {u1}, {u0}, {o0};",
            "shf.l.clamp.b32 x1, {u3}, {u2}, {o1};",
        ]
        if cutlass.const_expr(spec.window < 32):
            wmask = (1 << spec.window) - 1
            lines += [f"and.b32 x0, x0, {wmask:#x};", f"and.b32 x1, x1, {wmask:#x};"]
        named = [
            ("u0", u0), ("u1", u1), ("u2", u2), ("u3", u3),
            ("o0", o0), ("o1", o1), ("k0", k0),
        ]
        if cutlass.const_expr(spec.coarse >= 3):
            named.append(("k1", k1))
        if cutlass.const_expr(spec.fine == 2):
            named += [("fsh", fsh), ("f0", f0), ("f1", f1)]
        for xr, rr, fr in (("x0", "r0", "{f0}"), ("x1", "r1", "{f1}")):
            if cutlass.const_expr(spec.coarse == 2):
                lines += _nib_ptx(xr, "{k0}", rr)
            else:
                lines += _q3_coarse_ptx(xr, "{k0}", "{k1}", rr)
            if cutlass.const_expr(spec.fine == 2):
                lines += [
                    f"shf.l.wrap.b32 f, {fr}, {fr}, {{fsh}};",
                    "and.b32 f, f, 0x0c0c0c0c;",
                    f"add.u32 {rr}, {rr}, f;",
                ]
        lines += _s8_conv_ptx(mul, offset, ["r0", "r1"]) + ["}"]
        return _named_u32(2, named, lines)

    if cutlass.const_expr(mode == "v4_fq5"):
        spec = FITQ2_CODES[kind2]
        mul, offset = fitq2_s8_fragment(kind2)
        c0, c1, fa, fb = words
        lean_c = len(consts) == 1
        prev_lane = (consts[0] >> Int32(24)) & Int32(31) if cutlass.const_expr(lean_c) else consts[3]
        prev = _shfl_idx(c1, prev_lane)
        bias = ((128 - offset) * 0x01010101) & 0xFFFFFFFF
        lines = [
            "{ .reg .b32 x0, x1, A, B, t, hi, q0, q1, f0, f1, t1, r0, r1,"
            " k0r, k1r, shr_, f0sh, f1bsh, f1bm, f1ash, f1am; .reg .pred p0, p1;",
        ]
        if cutlass.const_expr(lean_c):
            lines += [
                "and.b32 t, {pl}, 1; setp.ne.u32 p0, t, 0;",
                "and.b32 t, {pl}, 2; setp.ne.u32 p1, t, 0;",
                "and.b32 t, {pl}, 3; shl.b32 t, t, 3; sub.u32 shr_, 24, t;",
                "selp.u32 f0sh, 3, 0, p0;",
            ]
            lines += _sel4_ptx("k0r", FITQ_K0)
            lines += _sel4_ptx("k1r", FITQ_K1)
            lines += _sel4_ptx("f1bsh", (0, 3, 6, 5))
            lines += _sel4_ptx("f1bm", (0x07070707, 0x07070707, 0x03030303, 0x06060606))
            lines += _sel4_ptx("f1ash", (0, 0, 4, 7))
            lines += _sel4_ptx("f1am", (0, 0, 0x04040404, 0x01010101))
            k0_op, k1_op, sh_op = "k0r", "k1r", "shr_"
            f0sh_op, f1bsh_op, f1bm_op, f1ash_op, f1am_op = "f0sh", "f1bsh", "f1bm", "f1ash", "f1am"
            named = [("prev", prev), ("c0", c0), ("c1", c1), ("fa", fa), ("fb", fb), ("pl", prev_lane)]
        else:
            _, _, _, _, k0, k1, sh, f0_sh, f1b_sh, f1b_mask, f1a_sh, f1a_mask = consts
            k0_op, k1_op, sh_op = "{k0}", "{k1}", "{sh}"
            f0sh_op, f1bsh_op, f1bm_op, f1ash_op, f1am_op = (
                "{f0sh}", "{f1bsh}", "{f1bm}", "{f1ash}", "{f1am}"
            )
            named = [
                ("prev", prev), ("c0", c0), ("c1", c1), ("fa", fa), ("fb", fb),
                ("k0", k0), ("k1", k1), ("sh", sh),
                ("f0sh", f0_sh), ("f1bsh", f1b_sh), ("f1bm", f1b_mask),
                ("f1ash", f1a_sh), ("f1am", f1a_mask),
            ]
        lines += [
            f"shf.r.wrap.b32 x0, {{c0}}, {{prev}}, {sh_op};",
            f"shf.r.wrap.b32 x1, {{c1}}, {{c0}}, {sh_op};",
        ]
        lines += _q3_coarse_ptx("x0", k0_op, k1_op, "q0")
        lines += _q3_coarse_ptx("x1", k0_op, k1_op, "q1")
        lines += [
            f"shr.u32 f0, {{fa}}, {f0sh_op};",
            "and.b32 f0, f0, 0x07070707;",
            f"shr.u32 f1, {{fb}}, {f1bsh_op};",
            f"and.b32 f1, f1, {f1bm_op};",
            f"shr.u32 t1, {{fa}}, {f1ash_op};",
            f"and.b32 t1, t1, {f1am_op};",
            "or.b32 f1, f1, t1;",
        ]
        if cutlass.const_expr(mul == 1):
            lines += [
                f"mad.lo.u32 r0, q0, {spec.scale}, {bias:#x};",
                f"mad.lo.u32 r0, f0, {spec.delta}, r0;",
                "xor.b32 $0, r0, 0x80808080;",
                f"mad.lo.u32 r1, q1, {spec.scale}, {bias:#x};",
                f"mad.lo.u32 r1, f1, {spec.delta}, r1;",
                "xor.b32 $1, r1, 0x80808080;",
            ]
        else:
            lines += [
                f"mul.lo.u32 r0, q0, {spec.scale};",
                f"mad.lo.u32 r0, f0, {spec.delta}, r0;",
                f"mul.lo.u32 r1, q1, {spec.scale};",
                f"mad.lo.u32 r1, f1, {spec.delta}, r1;",
            ] + _s8_conv_ptx(mul, offset, ["r0", "r1"])
        lines.append("}")
        return _named_u32(2, named, lines)

    return fitq2_native_s8_shared(words[0], consts[0], kind2)


@cute.jit
def fitq_a8_decode_pair_s8(loaded_pair, consts, code: str, *, prefer_lds4: bool = False):
    """Decode a loaded ``(q0, q1)`` tile pair into ``(b0_q0, b1_q0, b0_q1, b1_q1)``."""
    b0_q0, b1_q0 = fitq_a8_decode_tile_s8(loaded_pair[0], consts, code, prefer_lds4=prefer_lds4)
    b0_q1, b1_q1 = fitq_a8_decode_tile_s8(loaded_pair[1], consts, code, prefer_lds4=prefer_lds4)
    return b0_q0, b1_q0, b0_q1, b1_q1
