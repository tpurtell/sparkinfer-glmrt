"""Unified hoisted-constant PTX decoders for all 7 FITQ 2.0 routed codes on SM121 (GB10).

Covers every FITQ 2.0 routed code (2..5 bits in half steps):
  - ``fitq_fq2``    (2020,  16 u32): 16 coarse, Q3, 0 fine, centre2=45
  - ``fitq_q3k2p5`` (10325, 20 u32): 20 coarse (step=10), Q3, 0 fine, centre2=45
  - ``fitq_fq3``    (2030,  24 u32): 16 coarse + 8 fine, Q2, 1f (delta=8), centre2=38
  - ``fitq_q2k3p5`` (10235, 28 u32): 12 coarse (step=6, win=24) + 16 fine, Q2, 2f (delta=4), centre2=42
  - ``fitq_t4``     (4,     32 u32): 16 interleaved (C, F), Q3, 2f (delta=4), centre2=57
  - ``fitq_q3k4p5`` (10345, 36 u32): 20 coarse (step=10) + 16 fine, Q3, 2f (delta=4), centre2=57
  - ``fitq_q3k5``   (1035,  40 u32): 16 coarse (step=8) + 24 fine, Q3, 3f (4c+7f), centre2=229

All decoders produce exact FP16x2x4 fragments ``2*q - 2*centre`` (bit-identical to
``tests/_reference/fitq_trellis.py`` and ``b12x.gemm.trellis_linear._fitq``) with:
  - Conflict-free 1-LDS coarse loads + warp-shuffle windowing for half-step codes
    (``q3k2p5``, ``q2k3p5``, ``q3k4p5``) so prefetch holds only 1-2 u32 registers per tile.
  - Conflict-free 1-LDS + 2-SHFL fine loads for ``q3k5`` (cutting fine LDS by 3x).
  - Single-block PTX inline asm with 3-instruction nibble sum (``mad.lo.u32 ... 0xfffffff1``),
    both hoisted (``lean=False``) and low-register immediate-select (``lean=True``) modes.

Strictly SM121 FITQ 2.0 scoped — never imported by MCG, MUL1, K4+K6, or SM120 kernels.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import ld_shared_u32, ld_shared_v2_u32
from b12x.gemm.trellis_linear._fitq import (
    FITQ_FQ2,
    FITQ_FQ3,
    FITQ_K0,
    FITQ_K1,
    FITQ_T4,
    _half_const,
    _ring_layout,
    _shfl_idx,
    fitq_q_lane_consts,
    fitq_q_lane_words,
    fitq_q_to_codes,
    fitq_q_codes_to_half2x4,
    fitq_q_to_half2x4,
    fitq_split_to_half2x4_hoisted,
)

FITQ_Q3K2P5 = "fitq_q3k2p5"
FITQ_Q2K3P5 = "fitq_q2k3p5"
FITQ_Q3K4P5 = "fitq_q3k4p5"
FITQ_Q3K5 = "fitq_q3k5"

FITQ2_ROUTED_CODES = (
    FITQ_FQ2,
    FITQ_Q3K2P5,
    FITQ_FQ3,
    FITQ_Q2K3P5,
    FITQ_T4,
    FITQ_Q3K4P5,
    FITQ_Q3K5,
)

FITQ2_TILE_U32 = {
    FITQ_FQ2: 16,
    FITQ_Q3K2P5: 20,
    FITQ_FQ3: 24,
    FITQ_Q2K3P5: 28,
    FITQ_T4: 32,
    FITQ_Q3K4P5: 36,
    FITQ_Q3K5: 40,
}

FITQ2_TILE_BYTES = {k: 4 * v for k, v in FITQ2_TILE_U32.items()}


def fitq2_code_from_marker(marker: int) -> str:
    table = {
        2020: FITQ_FQ2,
        10325: FITQ_Q3K2P5,
        2030: FITQ_FQ3,
        10235: FITQ_Q2K3P5,
        4: FITQ_T4,
        10345: FITQ_Q3K4P5,
        1035: FITQ_Q3K5,
    }
    if marker not in table:
        raise ValueError(f"unsupported FITQ 2.0 routed marker {marker!r}")
    return table[marker]


def _mul_ptx(dst: str, x: str, operand: str) -> list[str]:
    if not operand.startswith("selp:"):
        return [f"mul.lo.u32 {dst}, {x}, {operand};"]
    even, odd = operand[5:].split(",")
    return [f"selp.u32 km, {even}, {odd}, pe;", f"mul.lo.u32 {dst}, {x}, km;"]


@dsl_user_op
def _fitq2_t4_lean_to_half2x4(
    coarse: Uint32,
    previous: Uint32,
    fine: Uint32,
    lane: Int32,
    *,
    loc=None,
    ip=None,
):
    """Low-register ``fitq_t4`` decode to FP16x2x4 (only 1 hoisted lane arg, sequential steps)."""
    d1 = [(2 * v) & 0xFFFFFFFF for v in FITQ_K1]
    lines = [
        "{ .reg .b32 x, A, B, t, r, p, km, fb, f, fsh, sh, kexp, kneg; .reg .pred pe;",
        "mov.b32 kexp, 0x64646464;",
        f"mov.b32 kneg, {_half_const(57):#x};",
        "and.b32 t, $7, 1;",
        "setp.eq.u32 pe, t, 0;",
        "shl.b32 fsh, t, 2;",
        "shr.u32 fb, $6, fsh;",
    ]
    for s in range(2):
        sh_e, sh_o = (24, 8) if s == 0 else (16, 0)
        lines += [
            f"selp.u32 sh, {sh_e}, {sh_o}, pe;",
            "shf.r.wrap.b32 x, $4, $5, sh;",
            f"selp.u32 km, {FITQ_K0[s]:#x}, {FITQ_K0[2 + s]:#x}, pe;",
            "mul.lo.u32 A, x, km;",
            f"selp.u32 km, {d1[s]:#x}, {d1[2 + s]:#x}, pe;",
            "mul.lo.u32 B, x, km;",
            "shr.u32 t, A, 4;",
            "and.b32 t, t, 0x0f0f0f0f;",
            "mad.lo.u32 r, t, 0xfffffff1, A;",
            "and.b32 B, B, 0x1e1e1e1e;",
        ]
        if s == 0:
            lines += [
                "and.b32 f, fb, 0x03030303;",
                "mad.lo.u32 B, f, 8, B;",
            ]
        else:
            lines += [
                "and.b32 f, fb, 0x0c0c0c0c;",
                "mad.lo.u32 B, f, 2, B;",
            ]
        lines += [
            "mad.lo.u32 r, r, 2, B;",
            "prmt.b32 p, r, kexp, 0x4140;",
            f"add.rn.f16x2 ${2 * s}, p, kneg;",
            "prmt.b32 p, r, kexp, 0x4342;",
            f"add.rn.f16x2 ${2 * s + 1}, p, kneg;",
        ]
    lines.append("}")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [
            Uint32(coarse).ir_value(loc=loc, ip=ip),
            Uint32(previous).ir_value(loc=loc, ip=ip),
            Uint32(fine).ir_value(loc=loc, ip=ip),
            Int32(lane).ir_value(loc=loc, ip=ip),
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
def _fitq2_ring_to_half2x4(
    a: Uint32,
    b: Uint32,
    hi1: Uint32,
    lo1: Uint32,
    fine: Uint32,
    o0: Int32,
    o1: Int32,
    lane: Int32,
    kind: str,
    lean: bool,
    k0_0: Uint32,
    k0_1: Uint32,
    k1_0: Uint32,
    k1_1: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Single-block PTX decoder for ``q3k2p5``, ``q2k3p5``, ``q3k4p5`` -> FP16x2x4."""
    q3 = kind != FITQ_Q2K3P5
    win24 = kind == FITQ_Q2K3P5
    has_fine = kind != FITQ_Q3K2P5
    centre2 = 45 if kind == FITQ_Q3K2P5 else (42 if kind == FITQ_Q2K3P5 else 57)

    # Operand mapping (after 4 outputs $0..$3):
    # $4=a, $5=b, $6=hi1, $7=lo1, $8=o0, $9=o1
    inputs = [
        Uint32(a).ir_value(loc=loc, ip=ip),
        Uint32(b).ir_value(loc=loc, ip=ip),
        Uint32(hi1).ir_value(loc=loc, ip=ip),
        Uint32(lo1).ir_value(loc=loc, ip=ip),
        Int32(o0).ir_value(loc=loc, ip=ip),
        Int32(o1).ir_value(loc=loc, ip=ip),
    ]
    next_op = 10
    fine_op = None
    if has_fine:
        fine_op = f"${next_op}"
        inputs.append(Uint32(fine).ir_value(loc=loc, ip=ip))
        next_op += 1
    lane_op = None
    if lean or has_fine:
        lane_op = f"${next_op}"
        inputs.append(Int32(lane).ir_value(loc=loc, ip=ip))
        next_op += 1
    if not lean:
        k0_ops = (f"${next_op}", f"${next_op + 1}")
        inputs += [Uint32(k0_0).ir_value(loc=loc, ip=ip), Uint32(k0_1).ir_value(loc=loc, ip=ip)]
        next_op += 2
        if q3:
            k1_ops = (f"${next_op}", f"${next_op + 1}")
            inputs += [Uint32(k1_0).ir_value(loc=loc, ip=ip), Uint32(k1_1).ir_value(loc=loc, ip=ip)]
            next_op += 2
        else:
            k1_ops = ("", "")
    else:
        d1 = [(2 * v) & 0xFFFFFFFF for v in FITQ_K1]
        k0_ops = (
            f"selp:{FITQ_K0[0]:#x},{FITQ_K0[2]:#x}",
            f"selp:{FITQ_K0[1]:#x},{FITQ_K0[3]:#x}",
        )
        k1_ops = (
            f"selp:{d1[0]:#x},{d1[2]:#x}",
            f"selp:{d1[1]:#x},{d1[3]:#x}",
        )

    if q3:
        kexp, kneg = 0x64646464, _half_const(centre2)
    else:
        kexp, kneg = 0x68686868, (0xE800 | (centre2 // 2)) * 0x10001

    lines = [
        "{ .reg .b32 x, A, B, t, r, p, km, fb, f, fsh, kexp, kneg; .reg .pred pe;",
        f"mov.b32 kexp, {kexp:#x};",
        f"mov.b32 kneg, {kneg:#x};",
    ]
    if lean or has_fine:
        lines.append(f"and.b32 t, {lane_op}, 1;")
    if lean:
        lines.append("setp.eq.u32 pe, t, 0;")
    if has_fine:
        lines += [
            "shl.b32 fsh, t, 2;",
            f"shr.u32 fb, {fine_op}, fsh;",
        ]

    step_in = (("$5", "$4", "$8"), ("$7", "$6", "$9"))  # (lo, hi, shift)
    for s in range(2):
        lo_op, hi_op, sh_op = step_in[s]
        lines.append(f"shf.l.clamp.b32 x, {lo_op}, {hi_op}, {sh_op};")
        if win24:
            lines.append("and.b32 x, x, 0x00ffffff;")
        lines += _mul_ptx("A", "x", k0_ops[s])
        if q3:
            lines += _mul_ptx("B", "x", k1_ops[s])
        lines += [
            "shr.u32 t, A, 4;",
            "and.b32 t, t, 0x0f0f0f0f;",
            "mad.lo.u32 r, t, 0xfffffff1, A;",
        ]
        if q3:
            lines.append("and.b32 B, B, 0x1e1e1e1e;")
            if has_fine:
                if s == 0:
                    lines += ["and.b32 f, fb, 0x03030303;", "mad.lo.u32 B, f, 8, B;"]
                else:
                    lines += ["and.b32 f, fb, 0x0c0c0c0c;", "mad.lo.u32 B, f, 2, B;"]
            lines.append("mad.lo.u32 r, r, 2, B;")
        elif has_fine:
            if s == 0:
                lines += ["and.b32 f, fb, 0x03030303;", "mad.lo.u32 r, f, 4, r;"]
            else:
                lines += ["and.b32 f, fb, 0x0c0c0c0c;", "add.u32 r, r, f;"]
        lines += [
            "prmt.b32 p, r, kexp, 0x4140;",
            f"add.rn.f16x2 ${2 * s}, p, kneg;",
            "prmt.b32 p, r, kexp, 0x4342;",
            f"add.rn.f16x2 ${2 * s + 1}, p, kneg;",
        ]
    lines.append("}")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        inputs,
        "\n".join(lines),
        "=&r,=&r,=&r,=&r," + ",".join(["r"] * len(inputs)),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _fitq2_q3k5_to_half2x4(
    prev: Uint32,
    coarse: Uint32,
    fine: Uint32,
    lane: Int32,
    lean: bool,
    k0_0: Uint32,
    k0_1: Uint32,
    k1_0: Uint32,
    k1_1: Uint32,
    sh0: Int32,
    sh1: Int32,
    *,
    loc=None,
    ip=None,
):
    """Single-block PTX decoder for ``fitq_q3k5`` (5 bits, 4c + 7f, centre2=229) -> FP16x2x4."""
    inputs = [
        Uint32(prev).ir_value(loc=loc, ip=ip),
        Uint32(coarse).ir_value(loc=loc, ip=ip),
        Uint32(fine).ir_value(loc=loc, ip=ip),
    ]
    if lean:
        inputs.append(Int32(lane).ir_value(loc=loc, ip=ip))
        k0_ops = (
            f"selp:{FITQ_K0[0]:#x},{FITQ_K0[2]:#x}",
            f"selp:{FITQ_K0[1]:#x},{FITQ_K0[3]:#x}",
        )
        k1_ops = (
            f"selp:{FITQ_K1[0]:#x},{FITQ_K1[2]:#x}",
            f"selp:{FITQ_K1[1]:#x},{FITQ_K1[3]:#x}",
        )
    else:
        inputs += [
            Uint32(k0_0).ir_value(loc=loc, ip=ip),
            Uint32(k0_1).ir_value(loc=loc, ip=ip),
            Uint32(k1_0).ir_value(loc=loc, ip=ip),
            Uint32(k1_1).ir_value(loc=loc, ip=ip),
            Int32(sh0).ir_value(loc=loc, ip=ip),
            Int32(sh1).ir_value(loc=loc, ip=ip),
        ]
        k0_ops = ("$7", "$8")
        k1_ops = ("$9", "$10")

    kexp = 0x68686868
    kneg = (0xE800 | 114) * 0x10001  # -(2048 + 228) = -2276
    km1 = 0xBC00BC00  # -1.0 -> total -(2048 + 229)

    lines = [
        "{ .reg .b32 x, A, B, t, r, f, p, km, sh, kexp, kneg, km1; .reg .pred pe;",
        f"mov.b32 kexp, {kexp:#x};",
        f"mov.b32 kneg, {kneg:#x};",
        f"mov.b32 km1, {km1:#x};",
    ]
    if lean:
        lines += ["and.b32 t, $7, 1;", "setp.eq.u32 pe, t, 0;"]

    for s in range(2):
        if lean:
            sh_e, sh_o = (24, 8) if s == 0 else (16, 0)
            lines += [
                f"selp.u32 sh, {sh_e}, {sh_o}, pe;",
                "shf.r.wrap.b32 x, $5, $4, sh;",
            ]
        else:
            sh_op = "$11" if s == 0 else "$12"
            lines.append(f"shf.r.wrap.b32 x, $5, $4, {sh_op};")
        lines += _mul_ptx("A", "x", k0_ops[s])
        lines += _mul_ptx("B", "x", k1_ops[s])
        lines += [
            "shr.u32 t, A, 4;",
            "and.b32 t, t, 0x0f0f0f0f;",
            "mad.lo.u32 r, t, 0xfffffff1, A;",
            "and.b32 B, B, 0x0f0f0f0f;",
            "add.u32 r, r, B;",
            "shl.b32 r, r, 2;",
        ]
        if s == 0:
            lines.append("and.b32 f, $6, 0x07070707;")
        else:
            lines += ["shr.u32 f, $6, 3;", "and.b32 f, f, 0x07070707;"]
        lines += [
            "mad.lo.u32 r, f, 7, r;",
            "prmt.b32 p, r, kexp, 0x4140;",
            f"add.rn.f16x2 ${2 * s}, p, kneg;",
            f"add.rn.f16x2 ${2 * s}, ${2 * s}, km1;",
            "prmt.b32 p, r, kexp, 0x4342;",
            f"add.rn.f16x2 ${2 * s + 1}, p, kneg;",
            f"add.rn.f16x2 ${2 * s + 1}, ${2 * s + 1}, km1;",
        ]
    lines.append("}")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        inputs,
        "\n".join(lines),
        "=&r,=&r,=&r,=&r," + ",".join(["r"] * len(inputs)),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


def fitq2_lane_plan(
    lane: Int32,
    kind: str,
    *,
    lean: bool = False,
    tile_off: Int32 | None = None,
    volatile_lane: bool = False,
):
    """Hoist all loop-invariant lane offsets and decode constants for any of the 7 FITQ 2.0 codes.

    When ``tile_off`` is supplied, it is folded directly into each SMEM word byte offset
    so callers do not keep a separate warp-offset register live across the K-loop.
    When ``volatile_lane=True``, ``%laneid`` is read via volatile inline asm so LLVM/ptxas
    does not hoist both tiers' plans simultaneously across a tier branch.
    """
    if volatile_lane:
        from .fitq_ws_fc2_arrive import _lane_id_volatile

        lane = _lane_id_volatile()
    base_off = Int32(0) if tile_off is None else tile_off
    if kind in (FITQ_FQ2, FITQ_FQ3):
        wp, wc, wf = fitq_q_lane_words(lane, kind)
        qc = fitq_q_lane_consts(lane, kind, lean=lean)
        return (
            base_off + wp * Int32(4),
            base_off + wc * Int32(4),
            None if wf is None else base_off + wf * Int32(4),
            qc,
        )
    if kind == FITQ_T4:
        ci_b = base_off + (lane & Int32(30)) * Int32(4)
        if lean:
            return (ci_b, lane)
        prev_lane = (lane + Int32(30)) & Int32(31)
        odd = (lane & Int32(1)) != Int32(0)
        k0_0 = cutlass.select_(odd, Uint32(FITQ_K0[2]), Uint32(FITQ_K0[0]))
        k1_0 = cutlass.select_(odd, Uint32(FITQ_K1[2]), Uint32(FITQ_K1[0]))
        k0_1 = cutlass.select_(odd, Uint32(FITQ_K0[3]), Uint32(FITQ_K0[1]))
        k1_1 = cutlass.select_(odd, Uint32(FITQ_K1[3]), Uint32(FITQ_K1[1]))
        sh0 = cutlass.select_(odd, Int32(8), Int32(24))
        sh1 = cutlass.select_(odd, Int32(0), Int32(16))
        fsh = (lane & Int32(1)) << Int32(2)
        return (ci_b, prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh)
    if kind == FITQ_Q3K5:
        group = lane >> Int32(1)
        wc_b = base_off + group * Int32(4)
        g4 = lane >> Int32(2)
        pair = lane & Int32(3)
        safe_p = cutlass.select_(pair < Int32(3), pair, Int32(2))
        wf_b = base_off + (Int32(16) + g4 * Int32(3) + safe_p) * Int32(4)
        if lean:
            return (wc_b, wf_b, lane, True)
        prev_lane = (lane + Int32(30)) & Int32(31)
        grp0 = lane & Int32(28)
        is_p3 = (pair == Int32(3))
        odd = (lane & Int32(1)) != Int32(0)
        k0_0 = cutlass.select_(odd, Uint32(FITQ_K0[2]), Uint32(FITQ_K0[0]))
        k0_1 = cutlass.select_(odd, Uint32(FITQ_K0[3]), Uint32(FITQ_K0[1]))
        k1_0 = cutlass.select_(odd, Uint32(FITQ_K1[2]), Uint32(FITQ_K1[0]))
        k1_1 = cutlass.select_(odd, Uint32(FITQ_K1[3]), Uint32(FITQ_K1[1]))
        sh0 = cutlass.select_(odd, Int32(8), Int32(24))
        sh1 = cutlass.select_(odd, Int32(0), Int32(16))
        return (wc_b, wf_b, prev_lane, grp0, is_p3, lane, False, k0_0, k0_1, k1_0, k1_1, sh0, sh1)
    if kind in (FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5):
        step = 6 if kind == FITQ_Q2K3P5 else 10
        n_coarse = 2 * step  # 12 or 20
        own_c_b = base_off + cutlass.select_(lane < Int32(n_coarse), lane, Int32(0)) * Int32(4)
        fine_b = None if kind == FITQ_Q3K2P5 else base_off + (Int32(n_coarse) + (lane >> Int32(1))) * Int32(4)
        if lean:
            # Pack (w0, w1, w2, o0, o1, cross) into one 27-bit u32 register so the
            # K-loop never executes _ring_layout's three non-pow2 integer modulos!
            w0, w1, w2, o0, o1, cross = _ring_layout(lane, step)
            cross_u = cutlass.select_(cross, Uint32(1), Uint32(0))
            ring_packed = (
                Uint32(w0)
                | (Uint32(w1) << Uint32(5))
                | (Uint32(w2) << Uint32(10))
                | (Uint32(o0) << Uint32(15))
                | (Uint32(o1) << Uint32(20))
                | (cross_u << Uint32(26))
            )
            return (own_c_b, fine_b, lane, ring_packed, True)
        w0, w1, w2, o0, o1, cross = _ring_layout(lane, step)
        odd = (lane & Int32(1)) != Int32(0)
        k0_0 = cutlass.select_(odd, Uint32(FITQ_K0[2]), Uint32(FITQ_K0[0]))
        k0_1 = cutlass.select_(odd, Uint32(FITQ_K0[3]), Uint32(FITQ_K0[1]))
        d1 = [(2 * v) & 0xFFFFFFFF for v in FITQ_K1]
        k1_0 = cutlass.select_(odd, Uint32(d1[2]), Uint32(d1[0]))
        k1_1 = cutlass.select_(odd, Uint32(d1[3]), Uint32(d1[1]))
        return (own_c_b, fine_b, w0, w1, w2, o0, o1, cross, lane, False, k0_0, k0_1, k1_0, k1_1)
    raise ValueError(f"unsupported FITQ 2.0 code {kind!r}")


@cute.jit
def fitq2_load_words(tile_addr: Int32, plan, kind: cutlass.Constexpr[str]):
    """Load the minimal raw SMEM words for one 16x16 FITQ 2.0 tile (ideal for prefetching)."""
    if cutlass.const_expr(kind == FITQ_FQ2):
        wp_b, wc_b, _, _ = plan
        return ld_shared_u32(tile_addr + wp_b), ld_shared_u32(tile_addr + wc_b)
    if cutlass.const_expr(kind == FITQ_FQ3):
        wp_b, wc_b, wf_b, _ = plan
        return (
            ld_shared_u32(tile_addr + wp_b),
            ld_shared_u32(tile_addr + wc_b),
            ld_shared_u32(tile_addr + wf_b),
        )
    if cutlass.const_expr(kind == FITQ_T4):
        ci_b = plan[0]
        coarse, fine = ld_shared_v2_u32(tile_addr + ci_b)
        return coarse, fine
    if cutlass.const_expr(kind == FITQ_Q3K5):
        wc_b, wf_b = plan[0], plan[1]
        return (
            ld_shared_u32(tile_addr + wc_b),
            ld_shared_u32(tile_addr + wf_b),
        )
    if cutlass.const_expr(kind == FITQ_Q3K2P5):
        own_c_b = plan[0]
        return (ld_shared_u32(tile_addr + own_c_b),)
    # FITQ_Q2K3P5, FITQ_Q3K4P5: 1 conflict-free coarse LDS + 1 conflict-free fine LDS.
    own_c_b, fine_b = plan[0], plan[1]
    return ld_shared_u32(tile_addr + own_c_b), ld_shared_u32(tile_addr + fine_b)


@cute.jit
def fitq2_decode_words(words, plan, kind: cutlass.Constexpr[str], *, interleave: cutlass.Constexpr[bool] = False):
    """Decode prefetched SMEM tile words to exact FP16x2x4 fragments ``(p0, p1, p2, p3)``."""
    if cutlass.const_expr(kind == FITQ_FQ2):
        prev, coarse = words
        qc = plan[3]
        return fitq_q_to_half2x4(prev, coarse, None, qc, FITQ_FQ2, interleave)
    if cutlass.const_expr(kind == FITQ_FQ3):
        prev, coarse, fine = words
        qc = plan[3]
        return fitq_q_to_half2x4(prev, coarse, fine, qc, FITQ_FQ3, interleave)
    if cutlass.const_expr(kind == FITQ_T4):
        coarse, fine = words
        if cutlass.const_expr(len(plan) == 2):
            lane = plan[1]
            prev = _shfl_idx(coarse, (lane + Int32(30)) & Int32(31))
            return _fitq2_t4_lean_to_half2x4(coarse, prev, fine, lane)
        prev = _shfl_idx(coarse, plan[1])
        _, _, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = plan
        return fitq_split_to_half2x4_hoisted(
            coarse, prev, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, FITQ_T4
        )
    if cutlass.const_expr(kind == FITQ_Q3K5):
        coarse, f_own = words
        if cutlass.const_expr(len(plan) == 4):
            lane = plan[2]
            prev = _shfl_idx(coarse, (lane + Int32(30)) & Int32(31))
            grp0 = lane & Int32(28)
            is_p3 = (lane & Int32(3)) == Int32(3)
            u = _shfl_idx(f_own, grp0)
            v = _shfl_idx(f_own, grp0 + Int32(1))
            mask = Uint32(0x03030303)
            high = ((u >> Uint32(6)) & mask) | ((v >> Uint32(4)) & (mask << Uint32(2))) | ((f_own >> Uint32(2)) & (mask << Uint32(4)))
            fine = cutlass.select_(is_p3, high, f_own)
            z = Uint32(0)
            zi = Int32(0)
            return _fitq2_q3k5_to_half2x4(prev, coarse, fine, lane, True, z, z, z, z, zi, zi)
        prev = _shfl_idx(coarse, plan[2])
        grp0, is_p3, lane = plan[3], plan[4], plan[5]
        u = _shfl_idx(f_own, grp0)
        v = _shfl_idx(f_own, grp0 + Int32(1))
        mask = Uint32(0x03030303)
        high = ((u >> Uint32(6)) & mask) | ((v >> Uint32(4)) & (mask << Uint32(2))) | ((f_own >> Uint32(2)) & (mask << Uint32(4)))
        fine = cutlass.select_(is_p3, high, f_own)
        k0_0, k0_1, k1_0, k1_1, sh0, sh1 = plan[7], plan[8], plan[9], plan[10], plan[11], plan[12]
        return _fitq2_q3k5_to_half2x4(
            prev, coarse, fine, lane, False, k0_0, k0_1, k1_0, k1_1, sh0, sh1
        )
    # Half-step codes: FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5.
    raw_c = words[0]
    fine = Uint32(0) if cutlass.const_expr(kind == FITQ_Q3K2P5) else words[1]
    if cutlass.const_expr(len(plan) == 5):
        lane, ring_packed = plan[2], plan[3]
        w0 = Int32(ring_packed & Uint32(31))
        w1 = Int32((ring_packed >> Uint32(5)) & Uint32(31))
        w2 = Int32((ring_packed >> Uint32(10)) & Uint32(31))
        o0 = Int32((ring_packed >> Uint32(15)) & Uint32(31))
        o1 = Int32((ring_packed >> Uint32(20)) & Uint32(63))
        cross = (ring_packed & Uint32(1 << 26)) != Uint32(0)
        a = _shfl_idx(raw_c, w0)
        b = _shfl_idx(raw_c, w1)
        c = _shfl_idx(raw_c, w2)
        hi1 = cutlass.select_(cross, b, a)
        lo1 = cutlass.select_(cross, c, b)
        z = Uint32(0)
        return _fitq2_ring_to_half2x4(a, b, hi1, lo1, fine, o0, o1, lane, kind, True, z, z, z, z)
    w0, w1, w2, o0, o1, cross, lane = (
        plan[2], plan[3], plan[4], plan[5], plan[6], plan[7], plan[8]
    )
    a = _shfl_idx(raw_c, w0)
    b = _shfl_idx(raw_c, w1)
    c = _shfl_idx(raw_c, w2)
    hi1 = cutlass.select_(cross, b, a)
    lo1 = cutlass.select_(cross, c, b)
    k0_0, k0_1, k1_0, k1_1 = plan[10], plan[11], plan[12], plan[13]
    return _fitq2_ring_to_half2x4(a, b, hi1, lo1, fine, o0, o1, lane, kind, False, k0_0, k0_1, k1_0, k1_1)
