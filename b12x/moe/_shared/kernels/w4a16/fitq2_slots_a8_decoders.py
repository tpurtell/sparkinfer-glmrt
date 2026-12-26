"""Slot-only coalesced, low-IMAD, software-pipelinable raw-q INT8 decoders for FITQ 2.0 routed decode.

Splits each code's SMEM tile load (``a8s_load_tile``) from its register unpack (``a8s_decode_tile``) so
the slot cooperative and split-K loops can:

- issue pairs of K16 tile loads together and pre-load the next K16 pair (or sibling N16 tile in
  ``npw == 2``) ahead of ``IMMA``, hiding SMEM ``LDS`` latency behind decode ALU and tensor math;
- coalesce ``low_3lds`` and ``hi_3lds_k6`` from 3 x ``LDS.32`` to 1 x ``LDS.64`` + 1 x ``LDS.32`` across
  all 32 lanes without divergence or wraparound;
- replace ``k8_fq2`` / ``k8_fq3`` / ``k8_fq4``'s third ``LDS.32`` (``prev``) with a single warp shuffle
  of ``c1`` from ``(lane - 4) & 31``;
- replace ``mad.lo.u32 r, t, 0xfffffff1, A`` (``hi + lo`` per byte) with ``(A & 0x0f0f0f0f) + t``
  (fusing into ``IADD3`` with ``B`` / ``f`` on 3-coarse and fine codes), freeing the IMAD pipe for
  ``mul.lo.u32``.

Bit-exact to :func:`fitq2_routed_a8_decode._decode_weights` for all 15 FITQ 2.0 codes (classes L/M/H/X).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import ld_shared_u32, ld_shared_v2_u32, ld_shared_v4_u32
from b12x.gemm.trellis_linear import _fitq as _fitq_mod
from b12x.gemm.trellis_linear._fitq import _shfl_idx
from b12x.gemm.trellis_linear._fitq2 import (
    FITQ2_CODES,
    fitq2_codes_to_s8x4x2,
    fitq2_lane_codes,
    fitq2_lane_states,
)

from .fitq2_lowbit import FITQ2_LOW_CODES, fitq2_low_decode, fitq2_low_kind, fitq2_low_lane_consts
from .fitq2_routed import (
    FITQ2_K8_KINDS,
    fitq2_k8_lane_consts,
    fitq2_k8_lane_offsets,
    fitq2_k8_load_shared,
    fitq2_k8_to_codes,
    fitq2_k8_to_s8x4x2,
)
from .fitq2_routed_a8_decode import (
    _a8r_asm_u32,
    _a8r_low_ring_rt,
    _a8r_low_vec64_info,
    _a8r_sel4,
    _fq5_lane_consts,
    _use_factored_q,
)


def _a8s_low_quad_lines(fam: str, x: str, k: str, s: str | None, out: str) -> list[str]:
    """Low-IMAD byte unpack (``(A & 0x0f0f0f0f) + ((A >> 4) & 0x0f0f0f0f)`` for Q2)."""
    if fam == "Q2":
        return [
            f"mul.lo.u32 A, {x}, {k};",
            "shr.u32 t, A, 4;",
            "and.b32 t, t, 0x0f0f0f0f;",
            "and.b32 A, A, 0x0f0f0f0f;",
            f"add.u32 {out}, A, t;",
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
    raise ValueError(fam)


@dsl_user_op
def _a8s_fq5_u8(prev, c0, c1, wa, wb, k0, k1, sh, rot, from_wb, *, loc=None, ip=None):
    """Low-IMAD ``_fq5_u8``: replaces ``mad.lo 0xfffffff1`` with ``(A & 0x0f0f0f0f) + t + B`` (IADD3)."""
    lines = [
        "{ .reg .b32 x, A, t, B, f0, f1, y, s;",
        "shr.u32 s, $10, 16;",
        "shf.r.wrap.b32 f0, $5, $5, s;",
        "and.b32 f0, f0, 0x07070707;",
        "shf.r.wrap.b32 f1, $6, $6, $10;",
        "shr.u32 s, $10, 8;",
        "shf.r.wrap.b32 y, $5, $5, s;",
        "lop3.b32 f1, f1, y, $11, 0xe4;",
        "and.b32 f1, f1, 0x07070707;",
    ]
    for step, (coarse, before) in enumerate((("$3", "$2"), ("$4", "$3"))):
        lines += [
            f"shf.r.wrap.b32 x, {coarse}, {before}, $9;",
            "mul.lo.u32 A, x, $7;",
            "mul.lo.u32 B, x, $8;",
            "shr.u32 t, A, 4;",
            "and.b32 t, t, 0x0f0f0f0f;",
            "and.b32 A, A, 0x0f0f0f0f;",
            "and.b32 B, B, 0x0f0f0f0f;",
            "add.u32 A, A, t;",
            "add.u32 A, A, B;",
            "shl.b32 A, A, 2;",
            f"mad.lo.u32 ${step}, f{step}, 7, A;",
        ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (prev, c0, c1, wa, wb, k0, k1, sh, rot, from_wb)],
        "\n".join(lines + ["}"]),
        "=&r,=&r" + ",r" * 10,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2))


def a8s_lane_consts(lane: Int32, kind: str):
    """Hoisted lane-only constants for :func:`a8s_load_tile` / :func:`a8s_decode_tile`."""
    g, c = lane >> Int32(2), lane & Int32(3)
    prev_lane = (lane + Int32(28)) & Int32(31)
    if fitq2_low_kind(kind) is not None:
        spec = FITQ2_LOW_CODES[kind]
        if spec.mapping == "xchg" and spec.family in ("V16_LIN", "V16_TERN"):
            t0 = Int32(2) * g + (c & Int32(1))
            w0, o0 = _a8r_low_ring_rt(spec, t0)
            n0 = (w0 + Int32(1)) % Int32(spec.words)
            k0 = _a8r_sel4(t0 & Int32(3), _fitq_mod.FITQ_K0)
            return ("low_xchg", w0 * Int32(4), n0 * Int32(4), o0, k0, c * Int32(2), lane & Int32(1))
        can_3lds, all_diff = _a8r_low_vec64_info(spec)
        if can_3lds:
            if spec.mapping == "c":
                t0, t1 = Int32(8) * g + c, Int32(8) * g + Int32(4) + c
            elif spec.v == 8:
                t0, t1 = Int32(4) * g + (c >> Int32(1)), Int32(4) * g + Int32(2) + (c >> Int32(1))
            else:
                t0, t1 = Int32(2) * g, Int32(2) * g + Int32(1)
            w0, o0 = _a8r_low_ring_rt(spec, t0)
            w1, o1 = _a8r_low_ring_rt(spec, t1)
            n0 = (w0 + Int32(1)) % Int32(spec.words)
            n1 = (w1 + Int32(1)) % Int32(spec.words)
            odd = w0 & Int32(1)
            w0_off, n0_off, n1_off = w0 * Int32(4), n0 * Int32(4), n1 * Int32(4)
            # Even words -> LDS.64 at w0_off + LDS.32 at n1_off; odd words -> LDS.64 at n0_off (always even) + LDS.32 at w0_off.
            pair_off = cutlass.select_(odd != Int32(0), n0_off, w0_off)
            sing_off = cutlass.select_(odd != Int32(0), w0_off, n1_off)
            diff = None if all_diff else cutlass.select_(w1 != w0, Int32(1), Int32(0))
            ph0, ph1 = t0 & Int32(3), t1 & Int32(3)
            if spec.family == "Q2":
                q = (c & Int32(1)) if spec.v == 8 else Int32(0)
                k0 = cutlass.select_(q != Int32(0), _a8r_sel4(ph0, _fitq_mod.FITQ_K1), _a8r_sel4(ph0, _fitq_mod.FITQ_K0))
                k1 = cutlass.select_(q != Int32(0), _a8r_sel4(ph1, _fitq_mod.FITQ_K1), _a8r_sel4(ph1, _fitq_mod.FITQ_K0))
                s0 = None
            else:
                k0 = _a8r_sel4(ph0, _fitq_mod.FITQ_K0)
                k1 = _a8r_sel4(ph1, _fitq_mod.FITQ_K0)
                s0 = ((c & Int32(1)) * Int32(4)) if spec.family == "U4_V8" else (c * Int32(2))
            return ("low_3lds", all_diff, pair_off, sing_off, odd, o0, o1, k0, k1, s0, diff)
        offs, shifts, _, qshifts = fitq2_low_lane_consts(lane, kind)
        if spec.mapping == "c":
            steps = (Int32(8) * g + c, Int32(8) * g + Int32(4) + c)
        elif spec.mapping == "split":
            steps = (
                (Int32(4) * g + (c >> Int32(1)), Int32(4) * g + Int32(2) + (c >> Int32(1)))
                if spec.v == 8
                else (Int32(2) * g, Int32(2) * g + Int32(1))
            )
        else:
            steps = (Int32(2) * g + (c & Int32(1)),)
        ph = [t & Int32(3) for t in steps]
        if spec.mapping in ("c", "split") and spec.family == "Q2":
            q = (c & Int32(1)) if spec.v == 8 else Int32(0)
            mults = tuple(
                cutlass.select_(q != Int32(0), _a8r_sel4(p, _fitq_mod.FITQ_K1), _a8r_sel4(p, _fitq_mod.FITQ_K0))
                for p in ph
            )
        else:
            mults = tuple(_a8r_sel4(p, _fitq_mod.FITQ_K0) for p in ph)
        return ("low_std", (offs, shifts, mults, qshifts))
    if kind == "fq5":
        return ("fq5", *_fq5_lane_consts(lane))
    if kind in FITQ2_K8_KINDS:
        if kind in ("fq2", "fq3", "fq4"):
            k0 = _a8r_sel4(c, _fitq_mod.FITQ_K0)
            sh = Int32(24) - c * Int32(8)
            if kind == "fq2":
                return ("k8_fq2", g * Int32(8), prev_lane, k0, _a8r_sel4(c, _fitq_mod.FITQ_K1), sh)
            if kind == "fq3":
                return ("k8_fq3", g * Int32(8), Int32(64) + g * Int32(4), prev_lane, k0, sh, Int32(3) - c, c + Int32(1))
            fsh = (Int32(2) - c * Int32(2)) & Int32(31)
            return ("k8_fq4", g * Int32(16), prev_lane, k0, _a8r_sel4(c, _fitq_mod.FITQ_K1), sh, fsh)
        return ("k8", fitq2_k8_lane_offsets(lane, kind), fitq2_k8_lane_consts(lane, kind))
    spec = FITQ2_CODES[kind]
    if (
        spec.ks in (6, 10)
        and spec.coarse in (2, 3)
        and spec.scale == 1
        and ((spec.fine == 0 and spec.delta == 0) or (spec.fine == 2 and spec.delta == 4))
    ):
        W = spec.coarse_words
        bits = 64 * spec.ks
        t0 = Int32(8) * g + c
        a0 = (Int32(spec.ks) * (t0 + Int32(1)) + Int32(bits - 32)) % Int32(bits)
        a1 = (Int32(spec.ks) * (t0 + Int32(5)) + Int32(bits - 32)) % Int32(bits)
        w0, o0 = a0 >> Int32(5), a0 & Int32(31)
        w1, o1 = a1 >> Int32(5), a1 & Int32(31)
        n0 = (w0 + Int32(1)) % Int32(W)
        n1 = (w1 + Int32(1)) % Int32(W)
        k0 = _a8r_sel4(c, _fitq_mod.FITQ_K0)
        k1 = _a8r_sel4(c, _fitq_mod.FITQ_K1) if spec.coarse >= 3 else None
        f_off = Int32(W * 4) + g * Int32(8) if spec.fine == 2 else None
        fsh = (Int32(2) - c * Int32(2)) & Int32(31) if spec.fine == 2 else None
        if spec.ks == 6:
            odd = w0 & Int32(1)
            w0_off, n0_off, n1_off = w0 * Int32(4), n0 * Int32(4), n1 * Int32(4)
            pair_off = cutlass.select_(odd != Int32(0), n0_off, w0_off)
            sing_off = cutlass.select_(odd != Int32(0), w0_off, n1_off)
            diff = cutlass.select_(w1 != w0, Int32(1), Int32(0))
            return ("hi_3lds_k6", pair_off, sing_off, odd, o0, o1, k0, k1, f_off, fsh, diff)
        return ("hi_4lds_k10", w0 * Int32(4), n0 * Int32(4), w1 * Int32(4), n1 * Int32(4), o0, o1, k0, k1, f_off, fsh)
    return ("hi_std",)


def a8s_load_tile(tile_base: Int32, lane: Int32, consts, kind: str):
    """Issue only the SMEM loads for one K16 x N16 tile (for software-pipelined overlap with decode/IMMA)."""
    tag = consts[0]
    if tag == "low_xchg":
        _, w0_off, n0_off, *_ = consts
        return (ld_shared_u32(tile_base + w0_off), ld_shared_u32(tile_base + n0_off))
    if tag == "low_3lds":
        _, _all_diff, pair_off, sing_off, *_ = consts
        pa, pb = ld_shared_v2_u32(tile_base + pair_off)
        sc = ld_shared_u32(tile_base + sing_off)
        return (pa, pb, sc)
    if tag == "low_std":
        return (tile_base,)
    if tag == "fq5":
        _, off_c, off_a, off_b, *_ = consts
        c0, c1 = ld_shared_v2_u32(tile_base + off_c)
        wa = ld_shared_u32(tile_base + off_a)
        wb = ld_shared_u32(tile_base + off_b)
        return (c0, c1, wa, wb)
    if tag == "k8_fq2":
        _, c_off, *_ = consts
        return ld_shared_v2_u32(tile_base + c_off)
    if tag == "k8_fq3":
        _, c_off, f_off, *_ = consts
        c0, c1 = ld_shared_v2_u32(tile_base + c_off)
        f0 = ld_shared_u32(tile_base + f_off)
        return (c0, c1, f0)
    if tag == "k8_fq4":
        _, c_off, *_ = consts
        return ld_shared_v4_u32(tile_base + c_off)
    if tag == "k8":
        c_off, f_off = consts[1]
        return fitq2_k8_load_shared(tile_base, c_off, f_off, kind)
    if tag == "hi_3lds_k6":
        _, pair_off, sing_off, _odd, _o0, _o1, _k0, _k1, f_off, *_ = consts
        pa, pb = ld_shared_v2_u32(tile_base + pair_off)
        sc = ld_shared_u32(tile_base + sing_off)
        if f_off is not None:
            fw0, fw1 = ld_shared_v2_u32(tile_base + f_off)
            return (pa, pb, sc, fw0, fw1)
        return (pa, pb, sc)
    if tag == "hi_4lds_k10":
        _, w0_off, n0_off, w1_off, n1_off, _o0, _o1, _k0, _k1, f_off, *_ = consts
        u0 = ld_shared_u32(tile_base + w0_off)
        u1 = ld_shared_u32(tile_base + n0_off)
        v0 = ld_shared_u32(tile_base + w1_off)
        v1 = ld_shared_u32(tile_base + n1_off)
        if f_off is not None:
            fw0, fw1 = ld_shared_v2_u32(tile_base + f_off)
            return (u0, u1, v0, v1, fw0, fw1)
        return (u0, u1, v0, v1)
    return fitq2_lane_states(tile_base, lane, kind, global_tile=False)


def a8s_decode_tile(raw, lane: Int32, consts, kind: str):
    """Unpack pre-loaded tile words ``raw`` into exact option-C B registers ``(h0, h1)``."""
    tag = consts[0]
    if tag == "low_xchg":
        _, _w0_off, _n0_off, o0, k0, s0, odd = consts
        c0, c1 = raw
        spec = FITQ2_LOW_CODES[kind]
        s_lines = [
            "{ .reg .b32 x0, A, t;",
            "shf.l.clamp.b32 x0, $2, $1, $3;",
            "mul.lo.u32 A, x0, $4;",
        ]
        if spec.family == "V16_TERN":
            s_lines += ["shr.u32 t, A, 1;", "and.b32 t, t, 0x55555555;", "sub.u32 $0, A, t;"]
        else:
            s_lines += ["mov.b32 $0, A;"]
        (s_self,) = _a8r_asm_u32(1, [c0, c1, o0, k0], s_lines + ["}"])
        s_other = Uint32(cute.arch.shuffle_sync_bfly(Int32(s_self), offset=1))
        return _a8r_asm_u32(
            2,
            [s_self, s_other, s0, odd],
            [
                "{ .reg .b32 u0, u1; .reg .pred p;",
                "setp.ne.u32 p, $5, 0;",
                "selp.b32 u0, $3, $2, p;",
                "selp.b32 u1, $2, $3, p;",
                "shr.u32 u0, u0, $4; and.b32 $0, u0, 0x03030303;",
                "shr.u32 u1, u1, $4; and.b32 $1, u1, 0x03030303;",
                "}",
            ],
        )
    if tag == "low_3lds":
        _, all_diff, _pair_off, _sing_off, odd, o0, o1, k0, k1, s0, diff = consts
        pa, pb, sc = raw
        spec = FITQ2_LOW_CODES[kind]
        ins = [pa, pb, sc, odd, o0, o1, k0, k1]
        idx = 10
        diff_op = None
        if not all_diff:
            ins.append(diff)
            diff_op = f"${idx}"
            idx += 1
        s_op = None
        if s0 is not None:
            ins.append(s0)
            s_op = f"${idx}"
            idx += 1
        lines = [
            "{ .reg .b32 u0, u1, u2, v0, x0, x1, A, S, t; .reg .pred po, pd;",
            "setp.ne.u32 po, $5, 0;",
            "selp.b32 u0, $4, $2, po;",
            "selp.b32 u1, $2, $3, po;",
            "shf.l.clamp.b32 x0, u1, u0, $6;",
        ]
        if all_diff:
            lines += [
                "selp.b32 u2, $3, $4, po;",
                "shf.l.clamp.b32 x1, u2, u1, $7;",
            ]
        else:
            lines += [
                f"setp.ne.u32 pd, {diff_op}, 0;",
                "selp.b32 v0, $3, $2, pd;",
                "selp.b32 u2, v0, $4, po;",
                "selp.b32 v0, u1, u0, pd;",
                "shf.l.clamp.b32 x1, u2, v0, $7;",
            ]
        lines += _a8s_low_quad_lines(spec.family, "x0", "$8", s_op, "$0")
        lines += _a8s_low_quad_lines(spec.family, "x1", "$9", s_op, "$1")
        return _a8r_asm_u32(2, ins, lines + ["}"])
    if tag == "low_std":
        return fitq2_low_decode(raw[0], lane, consts[1], kind, "codes")
    if tag == "fq5":
        _, _off_c, _off_a, _off_b, prev_lane, k0, k1, sh, rot, from_wb = consts
        c0, c1, wa, wb = raw
        return _a8s_fq5_u8(_shfl_idx(c1, prev_lane), c0, c1, wa, wb, k0, k1, sh, rot, from_wb)
    if tag == "k8_fq2":
        _, _c_off, prev_lane, k0, k1, sh = consts
        c0, c1 = raw
        prev = _shfl_idx(c1, prev_lane)
        return _a8r_asm_u32(
            2,
            [prev, c0, c1, k0, k1, sh],
            [
                "{ .reg .b32 x0, x1, A, B, t, r;",
                "shf.r.wrap.b32 x0, $3, $2, $7;",
                "shf.r.wrap.b32 x1, $4, $3, $7;",
                "mul.lo.u32 A, x0, $5; mul.lo.u32 B, x0, $6;",
                "shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; and.b32 A, A, 0x0f0f0f0f; and.b32 B, B, 0x0f0f0f0f;",
                "add.u32 r, A, t; add.u32 $0, r, B;",
                "mul.lo.u32 A, x1, $5; mul.lo.u32 B, x1, $6;",
                "shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; and.b32 A, A, 0x0f0f0f0f; and.b32 B, B, 0x0f0f0f0f;",
                "add.u32 r, A, t; add.u32 $1, r, B;",
                "}",
            ],
        )
    if tag == "k8_fq3":
        _, _c_off, _f_off, prev_lane, k0, sh, fsh0, fsh1 = consts
        c0, c1, f0 = raw
        prev = _shfl_idx(c1, prev_lane)
        return _a8r_asm_u32(
            2,
            [prev, c0, c1, f0, k0, sh, fsh0, fsh1],
            [
                "{ .reg .b32 x0, x1, A, t, f, r;",
                "shf.r.wrap.b32 x0, $3, $2, $7;",
                "shf.r.wrap.b32 x1, $4, $3, $7;",
                "mul.lo.u32 A, x0, $6; shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; and.b32 A, A, 0x0f0f0f0f;",
                "shl.b32 f, $5, $8; and.b32 f, f, 0x08080808; add.u32 r, A, t; add.u32 $0, r, f;",
                "mul.lo.u32 A, x1, $6; shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; and.b32 A, A, 0x0f0f0f0f;",
                "shr.u32 f, $5, $9; and.b32 f, f, 0x08080808; add.u32 r, A, t; add.u32 $1, r, f;",
                "}",
            ],
        )
    if tag == "k8_fq4":
        _, _c_off, prev_lane, k0, k1, sh, fsh = consts
        c0, c1, f0, f1 = raw
        prev = _shfl_idx(c1, prev_lane)
        return _a8r_asm_u32(
            2,
            [prev, c0, c1, f0, f1, k0, k1, sh, fsh],
            [
                "{ .reg .b32 x0, x1, A, B, t, f, c;",
                "shf.r.wrap.b32 x0, $3, $2, $9;",
                "shf.r.wrap.b32 x1, $4, $3, $9;",
                "mul.lo.u32 A, x0, $7; mul.lo.u32 B, x0, $8; shf.l.wrap.b32 f, $5, $5, $10;",
                "shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; and.b32 A, A, 0x0f0f0f0f;",
                "and.b32 B, B, 0x0f0f0f0f; and.b32 f, f, 0x0c0c0c0c;",
                "add.u32 c, A, t; add.u32 c, c, B; add.u32 $0, c, f;",
                "mul.lo.u32 A, x1, $7; mul.lo.u32 B, x1, $8; shf.l.wrap.b32 f, $6, $6, $10;",
                "shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; and.b32 A, A, 0x0f0f0f0f;",
                "and.b32 B, B, 0x0f0f0f0f; and.b32 f, f, 0x0c0c0c0c;",
                "add.u32 c, A, t; add.u32 c, c, B; add.u32 $1, c, f;",
                "}",
            ],
        )
    if tag == "k8":
        c0, c1, f0, f1 = raw
        kc = consts[2]
        if _use_factored_q(kind):
            return fitq2_k8_to_codes(c0, c1, f0, f1, kc, kind)
        return fitq2_k8_to_s8x4x2(c0, c1, f0, f1, kc, kind)
    if tag in ("hi_3lds_k6", "hi_4lds_k10"):
        spec = FITQ2_CODES[kind]
        if tag == "hi_3lds_k6":
            _, _pair_off, _sing_off, odd, o0, o1, k0, k1, f_off, fsh, diff = consts
            pa, pb, sc = raw[0], raw[1], raw[2]
            ins = [pa, pb, sc, odd, o0, o1, k0, diff]
            idx = 10
            lines = [
                "{ .reg .b32 u0, u1, u2, v0, x0, x1, A, B, t, f, r; .reg .pred po, pd;",
                "setp.ne.u32 po, $5, 0;",
                "setp.ne.u32 pd, $9, 0;",
                "selp.b32 u0, $4, $2, po;",
                "selp.b32 u1, $2, $3, po;",
                "selp.b32 v0, $3, $2, pd;",
                "selp.b32 u2, v0, $4, po;",
                "shf.l.clamp.b32 x0, u1, u0, $6;",
                "selp.b32 v0, u1, u0, pd;",
                "shf.l.clamp.b32 x1, u2, v0, $7;",
            ]
            op_k0 = "$8"
            fw_base = 3
        else:
            _, _w0, _n0, _w1, _n1, o0, o1, k0, k1, f_off, fsh = consts
            u0, u1, v0, v1 = raw[0], raw[1], raw[2], raw[3]
            ins = [u0, u1, v0, v1, o0, o1, k0]
            idx = 9
            lines = [
                "{ .reg .b32 x0, x1, A, B, t, f, r;",
                "shf.l.clamp.b32 x0, $3, $2, $6;",
                "shf.l.clamp.b32 x1, $5, $4, $7;",
            ]
            op_k0 = "$8"
            fw_base = 4
        if k1 is not None:
            ins.append(k1)
            op_k1 = f"${idx}"
            idx += 1
        if spec.fine == 2:
            ins += [raw[fw_base], raw[fw_base + 1], fsh]
            op_fw0, op_fw1, op_fsh = f"${idx}", f"${idx + 1}", f"${idx + 2}"
        if spec.window < 32:
            mask = (1 << spec.window) - 1
            lines += [f"and.b32 x0, x0, {mask:#x};", f"and.b32 x1, x1, {mask:#x};"]
        for s_idx, x_reg in enumerate(("x0", "x1")):
            lines += [
                f"mul.lo.u32 A, {x_reg}, {op_k0};",
                "shr.u32 t, A, 4; and.b32 t, t, 0x0f0f0f0f; and.b32 A, A, 0x0f0f0f0f;",
                "add.u32 r, A, t;",
            ]
            if spec.coarse >= 3:
                lines += [f"mul.lo.u32 B, {x_reg}, {op_k1};", "and.b32 B, B, 0x0f0f0f0f;", "add.u32 r, r, B;"]
            if spec.fine == 2:
                fw_op = op_fw0 if s_idx == 0 else op_fw1
                lines += [
                    f"shf.l.wrap.b32 f, {fw_op}, {fw_op}, {op_fsh};",
                    "and.b32 f, f, 0x0c0c0c0c;",
                    f"add.u32 ${s_idx}, r, f;",
                ]
            else:
                lines.append(f"mov.b32 ${s_idx}, r;")
        return _a8r_asm_u32(2, ins, lines + ["}"])
    x0, x1, f0, f1 = raw
    r0, r1 = fitq2_lane_codes(x0, x1, f0, f1, lane, kind)
    if _use_factored_q(kind):
        return r0, r1
    return fitq2_codes_to_s8x4x2(r0, r1, kind)
