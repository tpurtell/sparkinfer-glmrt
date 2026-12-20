"""Unified SM120 (RTX PRO 6000) high-roofline dense FITQ 2.0 engine.

100% CuTe DSL / inline PTX (zero Triton compute kernels). Self-contained module
strictly gated on SM120 (``cc == (12, 0)``) and FITQ codebooks so MCG (D.2
dense anchor), MUL1, SQG, routed FITQ, and SM121 cubins remain 100% SHA-256
byte-identical.

Covers ALL six dense FITQ 2.0 codes (``fitq_t4``, ``fitq_q3k4p5``, ``fitq_q3k5``,
``fitq_q3k5p5``, ``fitq_q4k6``, ``fitq_plain8``) AND any planar code registered in
``FITQ_A16_CODES`` from ONE table-driven code descriptor across all four modes:
1. Live decode (``M = 1..128``, buckets 32 / 64 / 128) — strict bitwise
   ``spec == decode`` invariance via canonical K128 FMA + ascending K1024 sum.
2. Exact decode (``M = 1..128``) — single-wave fused-split N16 (zero reduce)
   and warp-specialized 2-CTA/SM TMA-B 32x128 / 64x128.
3. Prefill A16 (``M = 1024..4096``) — warp-specialized TMA-B 256x128x64
   (1 M-warp x 8 N-warps, zero-bubble cross-stage decode), 128x128x128
   (canonical K128/K1024), and 64x128 wave-tail decomposition.
4. Prefill A8 (``M = 1024..4096``) — L2-hot quantizer (with ``row_bias`` for
   wide odd-centre2 codes) + warp-specialized TMA-B 256x128x128 / 128x128x128
   (per-``mb`` 8-reg ``iacc``, zero-bubble cross-stage decode) + 64x128 tail/split-K.
"""
from __future__ import annotations

from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    cp_async_bulk_g2s_mbar,
    f16x2_to_f32x2,
    ld_global_nc_f32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v2_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_f32,
    st_shared_f32,
    u32_as_f32,
    weight_stream_policy,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import _mbar_arrive_expect_tx
from b12x.moe._shared.kernels.w4a16.ws_a8 import (
    A8_MAGIC_BITS,
    a8_rescale,
    f32x4_to_s8x4,
    imma_m16n8k32_s8,
    prmt_b32,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad

from ._fitq import (
    FITQ_A16_CODES,
    FITQ_K0,
    FITQ_K1,
    FITQ_PLAIN8,
    FITQ_Q4K6,
    FITQ_Q4K6_CENTRE,
    FITQ_Q4K6_DELTA,
    FITQ_Q4K6_SC,
    FITQ_T4,
    _q4k6_decode,
    _ring_layout,
    _shfl_idx,
    dense_unit_bits,
    fitq_lane_decode_consts,
    fitq_lane_words,
    fitq_plain8_to_bf16x2x4,
    fitq_plain8_to_s8x4x2,
    fitq_split_to_bf16x2x4_hoisted,
    fitq_split_to_s8x4x2_hoisted,
)
from ._fitq_a8 import (
    _A8_SK_MAX_TILES,
    _bf16x2_to_f32x2,
    _dp4a_s8_ones,
    _fmax_abs_f32,
    _fmax_f32,
)
from ._fitq_srow import load_srow_pair, load_srow_quad
from ._native import (
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _kernel_rows,
    _ld_l2_v2_off_pf,
    _mbar_init,
    _mbar_wait_ticks,
    _st_global_cs_v2_f32_offset,
    _st_global_v2_f32_offset,
    _swizzle_tile,
    add_rn_f32,
    fma_rn_f32,
    ld_global_nc_u32_offset,
    ld_global_v2_f32,
    ld_shared_v2_f32_offset,
    ldmatrix_m8n8x4_b16_offset,
    st_shared_v2_f32_offset,
)
from ._sm120_a8 import _cp_async4_x4_nocommit
from ._sm120_decode import _ld_l2_v2_off_pf_pred, resolve_target_cc
from ._v41_mul1_decode import (
    cp_async4_b4_pred_nocommit,
    st_global_wb_u32,
)
from ._v41_prefill_a8 import _cp_async4_x2_nocommit


# ---------------------------------------------------------------------------
# 1. Unified Table-Driven FITQ 2.0 Code Descriptor (One Source!)
# ---------------------------------------------------------------------------

class FitqDenseSpec(NamedTuple):
    code: str
    step: int          # coarse new bits per step (0 for plain8, else 6/8/10)
    window: int        # coarse window width in bits (0 for plain8, else 24/32)
    fine: int          # fine bits per weight (0..4, or 8 for plain8)
    q3: bool           # True -> c includes (x*K1 & 0x0F0F0F0F)
    q4: bool           # True -> c includes nib(x*K1) (fitq_q4k6)
    scale: int         # multiplier 'a' on c
    delta: int         # multiplier 'b' on f
    centre2: int       # 2 * centre
    interleaved: bool  # True for fitq_t4 and fitq_q4k6
    plain8: bool       # True for fitq_plain8
    words: int         # u32 words per 16x16 tile
    tile_bytes: int    # bytes per 16x16 tile
    unit_bits: int     # FP32 bits of output unit factor
    row_bias: bool     # True when A8 uses s8 = q - floor(centre) with 2*dot - sum(x)


def fitq_dense_spec(codebook: str) -> FitqDenseSpec:
    """Resolve any dense FITQ 2.0 codebook (including any code added to FITQ_A16_CODES)."""
    unit_bits = dense_unit_bits(codebook)
    if codebook == FITQ_PLAIN8:
        return FitqDenseSpec(
            code=codebook, step=0, window=0, fine=8, q3=False, q4=False,
            scale=0, delta=1, centre2=256, interleaved=False, plain8=True,
            words=64, tile_bytes=256, unit_bits=unit_bits, row_bias=False,
        )
    if codebook == FITQ_T4:
        return FitqDenseSpec(
            code=codebook, step=8, window=32, fine=2, q3=True, q4=False,
            scale=1, delta=4, centre2=57, interleaved=True, plain8=False,
            words=32, tile_bytes=128, unit_bits=unit_bits, row_bias=False,
        )
    if codebook == FITQ_Q4K6:
        return FitqDenseSpec(
            code=codebook, step=8, window=32, fine=4, q3=True, q4=True,
            scale=FITQ_Q4K6_SC, delta=FITQ_Q4K6_DELTA, centre2=2 * FITQ_Q4K6_CENTRE,
            interleaved=True, plain8=False, words=48, tile_bytes=192,
            unit_bits=unit_bits, row_bias=False,
        )
    if codebook in FITQ_A16_CODES:
        lay = FITQ_A16_CODES[codebook]
        words = lay.words
        row_bias = lay.centre2 > 127 and (lay.centre2 % 2 == 1)
        return FitqDenseSpec(
            code=codebook, step=lay.step, window=lay.window, fine=lay.fine,
            q3=lay.q3, q4=False, scale=lay.scale, delta=lay.delta,
            centre2=lay.centre2, interleaved=False, plain8=False,
            words=words, tile_bytes=4 * words, unit_bits=unit_bits,
            row_bias=row_bias,
        )
    raise ValueError(f"unsupported dense FITQ codebook {codebook!r}")


# ---------------------------------------------------------------------------
# 2. Low-level PTX helpers (TMA fence, WB store, unified planar PTX decode)
# ---------------------------------------------------------------------------

@dsl_user_op
def _mbar_arrive_release_tma(addr: Int32, *, loc=None, ip=None):
    """Order prior generic-proxy SMEM reads before producer TMA refills on ``bar_empty``."""
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "fence.proxy.async.shared::cta;\n\tmbarrier.arrive.shared::cta.b64 _, [$0];",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tie_dep_i32_u32(val: Int32, dep: Uint32, *, loc=None, ip=None) -> Int32:
    """Zero-sync dataflow tie returning ``val`` after ``dep`` is materialized."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip), Uint32(dep).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _tie_dep_i32_f32(val: Int32, dep: Float32, *, loc=None, ip=None) -> Int32:
    """Zero-sync dataflow tie returning ``val`` after ``dep`` is materialized (bounds ptxas hoisting)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip), Float32(dep).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_wb_v2_u32(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    """64-bit L2 write-back store keeping INT8 activations hot in L2 for Launch 2."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v0).ir_value(loc=loc, ip=ip), Uint32(v1).ir_value(loc=loc, ip=ip)],
        "st.global.wb.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_f32_nc(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _vote_all_sync(pred: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p, q; setp.ne.s32 p, $1, 0; vote.sync.all.pred q, p, 0xffffffff; selp.s32 $0, 1, 0, q; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_live_rows_branchless_ptx(rows: Int32, addr: Int64, *, loc=None, ip=None) -> Int32:
    """Coherent branchless ``min(max(*addr, 0), rows)`` (zero alloca/stack under setmaxnreg)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(rows).ir_value(loc=loc, ip=ip), Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; .reg .s32 v; mov.s32 v, $1; setp.ne.s64 p, $2, 0;"
            " @p ld.global.u32 v, [$2]; max.s32 v, v, 0; min.s32 $0, v, $1; }",
            "=r,r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _live_rows_ws(rows: Int32, live_rows_ptr: cute.Pointer | None) -> Int32:
    if cutlass.const_expr(live_rows_ptr is None):
        return rows
    return cute.arch.make_warp_uniform(_ld_live_rows_branchless_ptx(rows, Int64(live_rows_ptr.toint())))


def _planar_step_lines(spec: FitqDenseSpec, step_idx: int, x_reg: str, k0_op: str, k1_op: str, fine_op: str) -> list[str]:
    """Emit PTX lines computing ``r`` for one planar step from ``x_reg`` and ``fine_op``.

    - Small doubled codes (``centre2 <= 127``): ``r`` holds exact ``2*q`` in ``[0, 127]`` (or ``<= 254``).
    - Wide codes (``centre2 > 127``): ``r`` holds exact ``q + (128 - centre2 // 2)`` in ``[0, 255]``.
    """
    lines = []
    if spec.window < 32:
        lines.append(f"and.b32 {x_reg}, {x_reg}, {(1 << spec.window) - 1:#x};")
    lines += [
        f"mul.lo.u32 A, {x_reg}, {k0_op};",
        "shr.u32 t, A, 4;",
        "and.b32 t, t, 0x0f0f0f0f;",
        "mad.lo.u32 c, t, 0xfffffff1, A;",
    ]
    if spec.q3:
        lines += [
            f"mul.lo.u32 B, {x_reg}, {k1_op};",
            "and.b32 B, B, 0x0f0f0f0f;",
            "add.u32 c, c, B;",
        ]
    fine_bits = spec.fine
    if fine_bits > 0:
        fmask = 0x01010101 * ((1 << fine_bits) - 1)
        fshift = step_idx * fine_bits
        # Optimize power-of-2 delta shift (e.g. delta=4, fine=2 or fine=4) without multiply!
        if spec.delta > 0 and (spec.delta & (spec.delta - 1)) == 0:
            log_d = spec.delta.bit_length() - 1
            net_sh = fshift - log_d
            shifted_mask = fmask * spec.delta
            if net_sh < 0:
                lines.append(f"shl.b32 f, {fine_op}, {-net_sh};")
            elif net_sh > 0:
                lines.append(f"shr.u32 f, {fine_op}, {net_sh};")
            else:
                lines.append(f"mov.b32 f, {fine_op};")
            lines.append(f"and.b32 f, f, {shifted_mask:#x};")
            f_is_scaled = True
        else:
            if fshift > 0:
                lines.append(f"shr.u32 f, {fine_op}, {fshift};")
                lines.append(f"and.b32 f, f, {fmask:#x};")
            else:
                lines.append(f"and.b32 f, {fine_op}, {fmask:#x};")
            f_is_scaled = False
    else:
        f_is_scaled = True

    if spec.centre2 <= 127:
        # Small range: compute q, then r = 2 * q.
        if fine_bits == 0:
            if spec.scale == 1:
                lines.append("shl.b32 r, c, 1;")
            else:
                lines.append(f"mul.lo.u32 r, c, {2 * spec.scale};")
        elif spec.scale == 1 and f_is_scaled:
            lines += ["add.u32 r, c, f;", "shl.b32 r, r, 1;"]
        elif f_is_scaled:
            lines += [f"mad.lo.u32 r, c, {spec.scale}, f;", "shl.b32 r, r, 1;"]
        else:
            if spec.scale == 1:
                lines += [f"mad.lo.u32 r, f, {spec.delta}, c;", "shl.b32 r, r, 1;"]
            else:
                lines += [
                    f"mul.lo.u32 c, c, {spec.scale};",
                    f"mad.lo.u32 r, f, {spec.delta}, c;",
                    "shl.b32 r, r, 1;",
                ]
    else:
        # Wide range: fold bias = 128 - floor(centre) directly into u = a*c + b*f + bias.
        bias_byte = (128 - (spec.centre2 // 2)) & 0xFF
        bias32 = bias_byte * 0x01010101
        if fine_bits == 0:
            lines.append(f"mad.lo.u32 r, c, {spec.scale}, {bias32:#x};")
        elif f_is_scaled:
            lines.append(f"add.u32 f, f, {bias32:#x};")
            if spec.scale == 1:
                lines.append("add.u32 r, c, f;")
            else:
                lines.append(f"mad.lo.u32 r, c, {spec.scale}, f;")
        else:
            lines.append(f"mad.lo.u32 f, f, {spec.delta}, {bias32:#x};")
            if spec.scale == 1:
                lines.append("add.u32 r, c, f;")
            else:
                lines.append(f"mad.lo.u32 r, c, {spec.scale}, f;")
    return lines


@dsl_user_op
def _planar_decode_ptx(
    w0: Uint32, w1: Uint32, w2: Uint32, fine: Uint32,
    k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
    o0: Int32, o1: Int32, cross: Int32, fsh: Int32,
    spec: FitqDenseSpec, target: str, *, loc=None, ip=None,
):
    """Unified inline-PTX decoder for ANY planar FITQ code directly to BF16x2x4 or S8x4x2.

    Zero FP16 intermediate, zero I2F, zero branches, zero runtime table lookups.
    """
    words_out = 2 if target == "s8" else 4
    first_in = words_out
    op_w0, op_w1, op_w2, op_fine = (f"${first_in + i}" for i in range(4))
    op_k0_0, op_k1_0, op_k0_1, op_k1_1 = (f"${first_in + 4 + i}" for i in range(4))
    op_o0, op_o1, op_cross, op_fsh = (f"${first_in + 8 + i}" for i in range(4))

    lines = [
        "{ .reg .b32 x0, x1, c1h, c1l, fb, A, B, t, c, f, r, lo, hi, p, q, kexp, kneg, ktwo, kmone;"
        " .reg .pred pcr;"
    ]
    # Extract coarse windows x0, x1 via funnel shift left clamp.
    lines.append(f"shf.l.clamp.b32 x0, {op_w1}, {op_w0}, {op_o0};")
    if spec.step == 8:
        lines.append(f"shf.l.clamp.b32 x1, {op_w1}, {op_w0}, {op_o1};")
    else:
        lines += [
            f"setp.ne.s32 pcr, {op_cross}, 0;",
            f"selp.b32 c1h, {op_w1}, {op_w0}, pcr;",
            f"selp.b32 c1l, {op_w2}, {op_w1}, pcr;",
            f"shf.l.clamp.b32 x1, c1l, c1h, {op_o1};",
        ]
    if spec.fine in (1, 2):
        lines.append(f"shr.u32 fb, {op_fine}, {op_fsh};")
        fine_src = "fb"
    else:
        fine_src = op_fine

    small_doubled = spec.centre2 <= 127
    if target == "bf16":
        if small_doubled:
            # Check max 2*q <= 127 (true for t4, q3k4p5, q3k2p5, q2k3p5, etc.)
            c_max = 45 if spec.q3 else 30
            q_max = spec.scale * c_max + (spec.delta * ((1 << spec.fine) - 1) if spec.fine else 0)
            fast_bf16_small = (2 * q_max) <= 127
            if fast_bf16_small:
                # 128 + 2*q + (-128 - centre2) = 2*q - centre2 in BF16 (exact: 128 + centre2 <= 255).
                kneg_val = (0xC300 | (spec.centre2 & 0x7F)) * 0x10001
                lines += [
                    "mov.b32 kexp, 0x43434343;",
                    f"mov.b32 kneg, {kneg_val:#x};",
                ]
            else:
                lines += ["mov.b32 kexp, 0x0000c343;"]
        else:
            fast_bf16_small = False
            lines += [
                "mov.b32 kexp, 0x0000c343;",
                "mov.b32 ktwo, 0x40004000;",
                "mov.b32 kmone, 0xbf80bf80;",
            ]

    step_args = (("x0", op_k0_0, op_k1_0), ("x1", op_k0_1, op_k1_1))
    for s_idx, (xr, k0o, k1o) in enumerate(step_args):
        lines += _planar_step_lines(spec, s_idx, xr, k0o, k1o, fine_src)
        if target == "s8":
            if small_doubled:
                bias_s8 = ((128 - spec.centre2) & 0xFF) * 0x01010101
                lines += [
                    f"add.u32 r, r, {bias_s8:#x};",
                    f"xor.b32 ${s_idx}, r, 0x80808080;",
                ]
            else:
                lines.append(f"xor.b32 ${s_idx}, r, 0x80808080;")
        else:
            if small_doubled and fast_bf16_small:
                for pair, sel in enumerate((0x4140, 0x4342)):
                    lines += [
                        f"prmt.b32 p, r, kexp, {sel:#x};",
                        f"add.bf16x2 ${2 * s_idx + pair}, p, kneg;",
                    ]
            elif small_doubled:
                # General fallback if 2*q > 127 while centre2 <= 127: u = 2*q + (128 - centre2) -> u - 128
                bias_b = ((128 - spec.centre2) & 0xFF) * 0x01010101
                lines += [
                    f"add.u32 r, r, {bias_b:#x};",
                    "and.b32 lo, r, 0x7f7f7f7f;",
                    "not.b32 hi, r;",
                    "and.b32 hi, hi, 0x80808080;",
                ]
                for pair, (slo, shi) in enumerate(((0x4140, 0x5150), (0x4342, 0x5352))):
                    lines += [
                        f"prmt.b32 p, lo, kexp, {slo:#x};",
                        f"prmt.b32 q, hi, kexp, {shi:#x};",
                        f"add.bf16x2 ${2 * s_idx + pair}, p, q;",
                    ]
            else:
                # r = q + (128 - floor(centre)) -> s = r - 128 in BF16 -> 2*s - (centre2 & 1)
                lines += [
                    "and.b32 lo, r, 0x7f7f7f7f;",
                    "not.b32 hi, r;",
                    "and.b32 hi, hi, 0x80808080;",
                ]
                for pair, (slo, shi) in enumerate(((0x4140, 0x5150), (0x4342, 0x5352))):
                    dst = f"${2 * s_idx + pair}"
                    lines += [
                        f"prmt.b32 p, lo, kexp, {slo:#x};",
                        f"prmt.b32 q, hi, kexp, {shi:#x};",
                        f"add.bf16x2 p, p, q;",
                    ]
                    if spec.centre2 & 1:
                        lines.append(f"fma.rn.bf16x2 {dst}, p, ktwo, kmone;")
                    else:
                        lines.append(f"mul.rn.bf16x2 {dst}, p, ktwo;")
    lines.append("}")
    asm_inputs = [
        Uint32(v).ir_value(loc=loc, ip=ip)
        for v in (w0, w1, w2, fine, k0_0, k1_0, k0_1, k1_1)
    ] + [
        Int32(v).ir_value(loc=loc, ip=ip)
        for v in (o0, o1, cross, fsh)
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * words_out),
        asm_inputs,
        "\n".join(lines),
        ",".join(["=&r"] * words_out + ["r"] * 12),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(words_out))


# ---------------------------------------------------------------------------
# 3. Unified SMEM & Global Coalesced-v2 FITQ Load + Decode Helpers
# ---------------------------------------------------------------------------

@cute.jit
def fitq_smem_lane_setup(lane: Int32, spec: FitqDenseSpec):
    """Hoist ALL per-lane SMEM offsets & decode constants outside the K-loop."""
    if cutlass.const_expr(spec.plain8):
        z_i = Int32(0)
        z_u = Uint32(0)
        return (lane * Int32(8), z_i, z_i, z_i, z_i, z_i, z_i, z_i, z_u, z_u, z_u, z_u)
    if cutlass.const_expr(spec.interleaved):
        ci, pi, fi = fitq_lane_words(lane, spec.code)
        _, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        return (
            ci * Int32(4), pi * Int32(4), fi * Int32(4), Int32(0),
            sh0, sh1, Int32(0), fsh, k0_0, k1_0, k0_1, k1_1,
        )
    # Planar codes (fitq_q3k4p5, fitq_q3k5, fitq_q3k5p5, or any new FITQ_A16_CODES entry).
    w0, w1, w2, o0, o1, cross = _ring_layout(lane, spec.step)
    cross_i = Int32(0) if cutlass.const_expr(cross is None) else cross.to(Int32)
    fine_base = Int32(2 * spec.step)
    if cutlass.const_expr(spec.fine == 0):
        f_off = Int32(0)
        fsh = Int32(0)
    elif cutlass.const_expr(spec.fine == 1):
        f_off = (fine_base + (lane >> Int32(2))) * Int32(4)
        fsh = (lane & Int32(3)) << Int32(1)
    elif cutlass.const_expr(spec.fine == 2):
        f_off = (fine_base + (lane >> Int32(1))) * Int32(4)
        fsh = (lane & Int32(1)) << Int32(2)
    elif cutlass.const_expr(spec.fine == 3):
        pair = lane & Int32(3)
        g = lane >> Int32(2)
        f_off = (fine_base + g * Int32(3) + min(pair, Int32(2))) * Int32(4)
        fsh = Int32(0)
    else:
        f_off = (fine_base + lane) * Int32(4)
        fsh = Int32(0)
    _, k0_0, k1_0, k0_1, k1_1, _, _, _ = fitq_lane_decode_consts(lane)
    return (
        w0 * Int32(4), w1 * Int32(4), w2 * Int32(4), f_off,
        o0, o1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1,
    )


@cute.jit
def fitq_smem_load_tile(
    tile_addr: Int32, lane: Int32,
    o_w0: Int32, o_w1: Int32, o_w2: Int32, o_f: Int32,
    spec: FitqDenseSpec,
):
    """Load one lane's compressed words from a TMA-staged 16x16 SMEM tile."""
    if cutlass.const_expr(spec.plain8):
        u0, u1 = ld_shared_v2_u32(tile_addr + o_w0)
        return u0, u1, Uint32(0), Uint32(0)
    if cutlass.const_expr(spec.interleaved):
        # o_w0 = coarse, o_w1 = prev, o_w2 = fine
        p = ld_shared_u32(tile_addr + o_w1)
        if cutlass.const_expr(spec.code == FITQ_T4):
            c, f = ld_shared_v2_u32(tile_addr + o_w0)
        else:
            c = ld_shared_u32(tile_addr + o_w0)
            f = ld_shared_u32(tile_addr + o_w2)
        return c, p, Uint32(0), f
    # Planar
    w0 = ld_shared_u32(tile_addr + o_w0)
    w1 = ld_shared_u32(tile_addr + o_w1)
    w2 = Uint32(0) if cutlass.const_expr(spec.step == 8) else ld_shared_u32(tile_addr + o_w2)
    if cutlass.const_expr(spec.fine == 0):
        f = Uint32(0)
    elif cutlass.const_expr(spec.fine == 3):
        f_own = ld_shared_u32(tile_addr + o_f)
        base4 = lane & Int32(-4)
        u = _shfl_idx(f_own, base4)
        v = _shfl_idx(f_own, base4 + Int32(1))
        w = _shfl_idx(f_own, base4 + Int32(2))
        m = Uint32(0x03030303)
        high = Uint32(((u >> Uint32(6)) & m) | ((v >> Uint32(4)) & Uint32(0x0C0C0C0C)) | ((w >> Uint32(2)) & Uint32(0x30303030)))
        f = Uint32(cutlass.select_((lane & Int32(3)) == Int32(3), high, f_own))
    else:
        f = ld_shared_u32(tile_addr + o_f)
    return w0, w1, w2, Uint32(f)


@cute.jit
def fitq_words_decode_bf16(
    w0: Uint32, w1: Uint32, w2: Uint32, f: Uint32,
    sh0: Int32, sh1: Int32, cross_i: Int32, fsh: Int32,
    k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
    spec: FitqDenseSpec,
):
    """Decode one lane's compressed words directly to 4 exact BF16x2 pairs."""
    if cutlass.const_expr(spec.plain8):
        return fitq_plain8_to_bf16x2x4(w0, w1)
    if cutlass.const_expr(spec.interleaved):
        return fitq_split_to_bf16x2x4_hoisted(
            w0, w1, f, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, spec.code
        )
    return _planar_decode_ptx(
        w0, w1, w2, f, k0_0, k1_0, k0_1, k1_1, sh0, sh1, cross_i, fsh, spec, "bf16"
    )


@cute.jit
def fitq_words_decode_s8(
    w0: Uint32, w1: Uint32, w2: Uint32, f: Uint32,
    sh0: Int32, sh1: Int32, cross_i: Int32, fsh: Int32,
    k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
    spec: FitqDenseSpec,
):
    """Decode one lane's compressed words directly to 2 exact signed INT8x4 IMMA words."""
    if cutlass.const_expr(spec.plain8):
        return fitq_plain8_to_s8x4x2(w0, w1)
    if cutlass.const_expr(spec.interleaved):
        return fitq_split_to_s8x4x2_hoisted(
            w0, w1, f, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, spec.code
        )
    return _planar_decode_ptx(
        w0, w1, w2, f, k0_0, k1_0, k0_1, k1_1, sh0, sh1, cross_i, fsh, spec, "s8"
    )


@cute.jit
def fitq_gmem_v2_setup(lane: Int32, spec: FitqDenseSpec):
    """Hoist per-lane geometry for 1-load-per-tile coalesced 64-bit global decode."""
    n_u64 = spec.words // 2
    lane_active = (lane < Int32(n_u64)).to(Int32)
    if cutlass.const_expr(spec.plain8):
        z_i = Int32(0)
        z_u = Uint32(0)
        return (lane * Int32(8), Int32(1), z_i, z_i, z_i, z_i, z_i, z_i, z_i, z_i, z_i, z_i, z_u, z_u, z_u, z_u)
    if cutlass.const_expr(spec.code == FITQ_T4):
        # All 32 lanes read (C[j], F[j]) at (lane & 30) * 4: exact 128B coalesced, ONLY 1 shuffle!
        prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        return (
            (lane & Int32(30)) * Int32(4), Int32(1), prev_lane, Int32(0), Int32(0), Int32(0),
            Int32(0), Int32(0), sh0, sh1, Int32(0), fsh, k0_0, k1_0, k0_1, k1_1,
        )
    if cutlass.const_expr(spec.code == FITQ_Q4K6):
        # 24 active lanes read 192B in ONE 64-bit load; C[j] & C[prev] always have opposite parity!
        ci, pi, fi = fitq_lane_words(lane, FITQ_Q4K6)
        _, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        ci_odd = ci & Int32(1)
        e_idx = cutlass.select_(ci_odd != Int32(0), pi, ci)
        o_idx = cutlass.select_(ci_odd != Int32(0), ci, pi)
        return (
            lane * Int32(8), lane_active,
            e_idx >> Int32(1), o_idx >> Int32(1), Int32(0), fi >> Int32(1),
            ci_odd, fi & Int32(1), sh0, sh1, Int32(0), fsh, k0_0, k1_0, k0_1, k1_1,
        )
    # Planar codes (fitq_q3k4p5: 18 lanes, fitq_q3k5: 20 lanes, fitq_q3k5p5: 22 lanes, etc.)
    w0, w1, w2, o0, o1, cross = _ring_layout(lane, spec.step)
    cross_i = Int32(0) if cutlass.const_expr(cross is None) else cross.to(Int32)
    w0_odd = w0 & Int32(1)
    # w0 and w1 = (w0 + 1) % (2*step) ALWAYS have opposite parity -> 2 shuffles for (w0, w1)!
    e_idx = cutlass.select_(w0_odd != Int32(0), w1, w0)
    o_idx = cutlass.select_(w0_odd != Int32(0), w0, w1)
    fine_base = Int32(2 * spec.step)
    if cutlass.const_expr(spec.fine == 0):
        f_idx = Int32(0)
        fsh = Int32(0)
    elif cutlass.const_expr(spec.fine == 1):
        f_idx = fine_base + (lane >> Int32(2))
        fsh = (lane & Int32(3)) << Int32(1)
    elif cutlass.const_expr(spec.fine == 2):
        f_idx = fine_base + (lane >> Int32(1))
        fsh = (lane & Int32(1)) << Int32(2)
    elif cutlass.const_expr(spec.fine == 3):
        pair = lane & Int32(3)
        g = lane >> Int32(2)
        f_idx = fine_base + g * Int32(3) + min(pair, Int32(2))
        fsh = Int32(0)
    else:
        f_idx = fine_base + lane
        fsh = Int32(0)
    _, k0_0, k1_0, k0_1, k1_1, _, _, _ = fitq_lane_decode_consts(lane)
    return (
        lane * Int32(8), lane_active,
        e_idx >> Int32(1), o_idx >> Int32(1), w2 >> Int32(1), f_idx >> Int32(1),
        w0_odd, f_idx & Int32(1), o0, o1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1,
    )


@cute.jit
def fitq_gmem_v2_load(w_addr: Int64, byte_off: cutlass.Constexpr, policy: Uint64, lane_active: Int32, spec: FitqDenseSpec):
    """Load one 16x16 tile across the warp in ONE coalesced 64-bit global load."""
    if cutlass.const_expr(spec.plain8 or spec.code == FITQ_T4):
        return _ld_l2_v2_off_pf(w_addr, byte_off, policy)
    return _ld_l2_v2_off_pf_pred(w_addr, byte_off, policy, lane_active)


@cute.jit
def fitq_gmem_v2_decode_bf16(
    u0: Uint32, u1: Uint32, lane: Int32,
    l_e: Int32, l_o: Int32, l_w2: Int32, l_f: Int32,
    w0_odd: Int32, f_odd: Int32,
    sh0: Int32, sh1: Int32, cross_i: Int32, fsh: Int32,
    k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
    spec: FitqDenseSpec,
):
    """Unpack warp-held 64-bit tile words (u0, u1) directly to 4 exact BF16x2 pairs."""
    if cutlass.const_expr(spec.plain8):
        return fitq_plain8_to_bf16x2x4(u0, u1)
    if cutlass.const_expr(spec.code == FITQ_T4):
        prev = _shfl_idx(u0, l_e)
        return fitq_split_to_bf16x2x4_hoisted(
            u0, prev, u1, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, FITQ_T4
        )
    ev = _shfl_idx(u0, l_e)
    od = _shfl_idx(u1, l_o)
    c0 = cutlass.select_(w0_odd != Int32(0), od, ev)
    c1 = cutlass.select_(w0_odd != Int32(0), ev, od)
    if cutlass.const_expr(spec.code == FITQ_Q4K6):
        fe = _shfl_idx(u0, l_f)
        fo = _shfl_idx(u1, l_f)
        fine = cutlass.select_(f_odd != Int32(0), fo, fe)
        return _q4k6_decode(c0, c1, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, "bf16")
    # Planar codes
    if cutlass.const_expr(spec.step == 8):
        c2 = Uint32(0)
    else:
        e2 = _shfl_idx(u0, l_w2)
        o2 = _shfl_idx(u1, l_w2)
        c2 = cutlass.select_(w0_odd != Int32(0), o2, e2)
    if cutlass.const_expr(spec.fine == 0):
        fine = Uint32(0)
    else:
        fe = _shfl_idx(u0, l_f)
        fo = _shfl_idx(u1, l_f)
        f_own = cutlass.select_(f_odd != Int32(0), fo, fe)
        if cutlass.const_expr(spec.fine == 3):
            base4 = lane & Int32(-4)
            u = _shfl_idx(f_own, base4)
            v = _shfl_idx(f_own, base4 + Int32(1))
            w = _shfl_idx(f_own, base4 + Int32(2))
            m = Uint32(0x03030303)
            high = Uint32(((u >> Uint32(6)) & m) | ((v >> Uint32(4)) & Uint32(0x0C0C0C0C)) | ((w >> Uint32(2)) & Uint32(0x30303030)))
            fine = Uint32(cutlass.select_((lane & Int32(3)) == Int32(3), high, f_own))
        else:
            fine = Uint32(f_own)
    return _planar_decode_ptx(
        c0, c1, c2, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, cross_i, fsh, spec, "bf16"
    )


# ---------------------------------------------------------------------------
# 4. Shared-Memory Layouts (verified disjoint from mbarriers)
# ---------------------------------------------------------------------------

# A16 TMA-B 192x128x64 (1 CTA/SM, 3 stages) & 128x128x64 (1 CTA/SM, 4 stages)
_A16_P192_STAGES = 3
_A16_P192_A_BYTES = 192 * 64 * 2          # 24576 B
_A16_P128_STAGES = 4
_A16_P128_A_BYTES = 128 * 64 * 2          # 16384 B
_A16_P192_PROD_THREADS = 128
_A16_P192_CONS_THREADS = 256
_A16_P192_PROD_REGS = 56
_A16_P192_CONS_REGS = 224
_A16_P128_PROD_THREADS = 128
_A16_P128_CONS_THREADS = 256
_A16_P128_PROD_REGS = 56
_A16_P128_CONS_REGS = 224

# A16 TMA-B 64x128 / 32x128 (2 CTAs/SM: 128 prod @ 48 regs + 128 cons @ 208 regs = 256*128!)
_A16_P64_STAGES = 2
_A16_P64_PROD_THREADS = 128
_A16_P64_CONS_THREADS = 128
_A16_P64_PROD_REGS = 48
_A16_P64_CONS_REGS = 208

# A8 TMA-B 192x128x128 & 128x128x128 (1 CTA/SM: 128 prod @ 40 regs + 256 cons @ 232 regs = 384*168!)
_A8_P192_STAGES = 2
_A8_P192_A_HALF = 192 * 64                # 12288 B
_A8_P192_A_BYTES = 2 * _A8_P192_A_HALF    # 24576 B
_A8_P192_ASC_BYTES = 192 * 4              # 768 B
_A8_P192_B_IN_STAGE = _A8_P192_A_BYTES + _A8_P192_ASC_BYTES  # 25344 B
_A8_P128_A_HALF = 128 * 64                # 8192 B
_A8_P128_A_BYTES = 2 * _A8_P128_A_HALF    # 16384 B
_A8_P128_ASC_BYTES = 128 * 4              # 512 B
_A8_P128_B_IN_STAGE = _A8_P128_A_BYTES + _A8_P128_ASC_BYTES  # 16896 B
_A8_WS_PROD_THREADS = 128
_A8_WS_CONS_THREADS = 256
_A8_WS_PROD_REGS = 40
_A8_WS_CONS_REGS = 232

# A8 TMA-B 64x128x64 (2 CTAs/SM: 128 prod @ 48 regs + 128 cons @ 208 regs = 256*128!)
_A8_P64_A_BYTES = 64 * 64                 # 4096 B
_A8_P64_ASC_BYTES = 64 * 4                # 256 B
_A8_P64_B_IN_STAGE = _A8_P64_A_BYTES + _A8_P64_ASC_BYTES  # 4352 B
_A8_P64_PROD_THREADS = 128
_A8_P64_CONS_THREADS = 128
_A8_P64_PROD_REGS = 48
_A8_P64_CONS_REGS = 208

assert _A16_P192_PROD_THREADS * _A16_P192_PROD_REGS + _A16_P192_CONS_THREADS * _A16_P192_CONS_REGS <= 384 * 168
assert _A16_P128_PROD_THREADS * _A16_P128_PROD_REGS + _A16_P128_CONS_THREADS * _A16_P128_CONS_REGS <= 384 * 168
assert _A16_P64_PROD_THREADS * _A16_P64_PROD_REGS + _A16_P64_CONS_THREADS * _A16_P64_CONS_REGS <= 256 * 128
assert _A8_WS_PROD_THREADS * _A8_WS_PROD_REGS + _A8_WS_CONS_THREADS * _A8_WS_CONS_REGS <= 384 * 168
assert _A8_P64_PROD_THREADS * _A8_P64_PROD_REGS + _A8_P64_CONS_THREADS * _A8_P64_CONS_REGS <= 256 * 128


def _a16_p192_layout(tile_bytes: int):
    half_b = 32 * tile_bytes  # K64 x N128 (4096..8192 B)
    stage = _A16_P192_A_BYTES + half_b
    bar_off = _A16_P192_STAGES * stage
    smem = bar_off + 128
    assert smem <= 101376, f"A16 P192 smem overflow: {smem}"
    return half_b, stage, bar_off, smem


def _a16_p128_layout(tile_bytes: int):
    half_b = 32 * tile_bytes  # K64 x N128 (4096..8192 B), 4 stages <= 98432 B <= 101376 B!
    stage = _A16_P128_A_BYTES + half_b
    bar_off = _A16_P128_STAGES * stage
    smem = bar_off + 128
    assert smem <= 101376, f"A16 P128 smem overflow: {smem}"
    return half_b, stage, bar_off, smem


def _a16_p64_layout(bm: int, tile_bytes: int):
    # Combined BK=64 stages (3 stages for BM=64 & BM=32 <= 50688 B for 2 CTAs/SM!)
    a_bytes = bm * 64 * 2  # 8192 B (BM=64) or 4096 B (BM=32)
    half_b = 32 * tile_bytes  # 4096..8192 B
    stage = a_bytes + half_b
    stages = 3 if (3 * stage + 128 <= 50688) else 2
    bar_off = stages * stage
    smem = bar_off + 128
    assert smem <= 50688, f"A16 P{bm}x128 smem overflow: {smem}"
    return a_bytes, half_b, stage, stages, bar_off, smem


def _a8_p192_layout(tile_bytes: int):
    full_b = 64 * tile_bytes  # K128 x N128 (8192..16384 B)
    stage = _A8_P192_B_IN_STAGE + full_b
    bar_off = _A8_P192_STAGES * stage
    smem = bar_off + 128
    assert smem <= 101376, f"A8 P192 smem overflow: {smem}"
    return full_b, stage, bar_off, smem


def _a8_p128_layout(tile_bytes: int):
    full_b = 64 * tile_bytes
    stage = _A8_P128_B_IN_STAGE + full_b
    stages = 3 if (3 * stage + 128 <= 101376) else 2
    bar_off = stages * stage
    smem = bar_off + 128
    assert smem <= 101376, f"A8 P128 smem overflow: {smem}"
    return full_b, stage, stages, bar_off, smem


def _a8_p64_layout(tile_bytes: int):
    half_b = 32 * tile_bytes
    stage = _A8_P64_B_IN_STAGE + half_b
    stages = 4 if (4 * stage + 128 <= 50688) else 3
    bar_off = stages * stage
    smem = bar_off + 128
    assert smem <= 50688, f"A8 P64x128 smem overflow: {smem}"
    return half_b, stage, stages, bar_off, smem


for _tb in (128, 144, 160, 176, 192, 256):
    _, _s192, _b192, _m192 = _a16_p192_layout(_tb)
    check_mbarriers_clear_of_data(
        f"SM120 FITQ A16 192x128 tb{_tb}",
        [("bars", _b192, _b192 + 24 * _A16_P192_STAGES)],
        [("ring", 0, _A16_P192_STAGES * _s192)], total=_m192,
    )
    _, _s128, _b128, _m128 = _a16_p128_layout(_tb)
    check_mbarriers_clear_of_data(
        f"SM120 FITQ A16 128x128 tb{_tb}",
        [("bars", _b128, _b128 + 24 * _A16_P128_STAGES)],
        [("ring", 0, _A16_P128_STAGES * _s128)], total=_m128,
    )
    for _bm in (32, 64):
        _, _, _s64, _st64, _b64, _m64 = _a16_p64_layout(_bm, _tb)
        check_mbarriers_clear_of_data(
            f"SM120 FITQ A16 {_bm}x128 tb{_tb}",
            [("bars", _b64, _b64 + 24 * _st64)],
            [("ring", 0, _st64 * _s64)], total=_m64,
        )
    _, _sa192, _ba192, _ma192 = _a8_p192_layout(_tb)
    check_mbarriers_clear_of_data(
        f"SM120 FITQ A8 192x128 tb{_tb}",
        [("bars", _ba192, _ba192 + 24 * _A8_P192_STAGES)],
        [("ring", 0, _A8_P192_STAGES * _sa192)], total=_ma192,
    )
    _, _sa128, _sta128, _ba128, _ma128 = _a8_p128_layout(_tb)
    check_mbarriers_clear_of_data(
        f"SM120 FITQ A8 128x128 tb{_tb}",
        [("bars", _ba128, _ba128 + 24 * _sta128)],
        [("ring", 0, _sta128 * _sa128)], total=_ma128,
    )
    _, _sa64, _sta64, _ba64, _ma64 = _a8_p64_layout(_tb)
    check_mbarriers_clear_of_data(
        f"SM120 FITQ A8 64x128 tb{_tb}",
        [("bars", _ba64, _ba64 + 24 * _sta64)],
        [("ring", 0, _sta64 * _sa64)], total=_ma64,
    )


def _storage_bytes(nbytes: int):
    class Storage:
        pass

    Storage.__annotations__ = {
        "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, nbytes], 1024],
    }
    return cute.struct(Storage)


def _smem_f32_storage(num_f32: int):
    class Storage:
        pass

    Storage.__annotations__ = {
        "smem": cute.struct.Align[cute.struct.MemRange[Float32, max(16, num_f32)], 16],
    }
    return cute.struct(Storage)


# ---------------------------------------------------------------------------
# 5. Unified SM120 Dense FITQ A16 Engine (Live 1..128, Exact 1..128, Prefill 1024..4096)
# ---------------------------------------------------------------------------

def supports_sm120_fitq_a16(g: dict) -> bool:
    if resolve_target_cc() != (12, 0):
        return False
    if g.get("groups", 1) != 1 or g.get("input_dtype", "f16") != "bf16":
        return False
    if g.get("compact_head_shard", False):
        return False
    k, n = int(g["input_features"]), int(g["output_features"])
    if k < 128 or k % 128 != 0 or n < 128 or n % 128 != 0:
        return False
    cb = g["codebook"]
    try:
        fitq_dense_spec(cb)
    except ValueError:
        return False
    return True


class Sm120FitqDenseA16:
    """Unified SM120 dense FITQ 2.0 A16 engine covering live/exact decode and prefill."""

    def __init__(self, parent):
        self.k = int(parent.k)
        self.n = int(parent.n)
        self.splits = int(parent.splits)
        self.max_rows = int(parent.max_rows)
        self.input_units = bool(parent.input_units)
        self.fitq = str(parent.fitq)
        self.fitq_srow_bytes = int(parent.fitq_srow_bytes)
        self.spec = fitq_dense_spec(self.fitq)
        self.tile_bytes = self.spec.tile_bytes
        self.k16_stride = 8 * self.tile_bytes
        self.row_scale_offset = (self.k // 16) * (self.n // 16) * self.tile_bytes
        self.output_unit_bits = self.spec.unit_bits

        self.p192_half_b, self.p192_stage, self.p192_bar, self.p192_smem = _a16_p192_layout(self.tile_bytes)
        self.p128_half_b, self.p128_stage, self.p128_bar, self.p128_smem = _a16_p128_layout(self.tile_bytes)
        (
            self.p64_a_b, self.p64_half_b, self.p64_stage, self.p64_stages,
            self.p64_bar, self.p64_smem,
        ) = _a16_p64_layout(64, self.tile_bytes)
        (
            self.p32_a_b, self.p32_half_b, self.p32_stage, self.p32_stages,
            self.p32_bar, self.p32_smem,
        ) = _a16_p64_layout(32, self.tile_bytes)

    def _decode_n16_bsub(self) -> int:
        """Select b_sub so grid=(N/16) fits in 1 SM120 wave with 4-16 warps/CTA."""
        n16 = self.n // 16
        if self.splits >= 8:
            return 1
        if self.splits == 1:
            return 4 if n16 <= 256 else 2
        if self.splits == 2:
            return 4 if n16 <= 256 else 2
        # splits in (3, 4): 512 N16 (glmf-q) -> b_sub=1 (4 warps, 4 CTAs/SM = 752 >= 512, 1 wave!)
        # 256 N16 (glmf-q2/o2) -> b_sub=2 (8 warps, 2 CTAs/SM = 376 >= 256, 1 wave!)
        # 128 N16 (qwen-o) -> b_sub=4 (16 warps, 1 CTA/SM)
        if n16 >= 512:
            return 1
        if n16 >= 256:
            return 2
        return 4

    # ------------------------------------------------------------------ #
    # A. Single-Launch Zero-Reduce Fused-Split N16 Decode (M = 1..32)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _n16_fused_reduce_m8(
        self, tid: Int32, warps: cutlass.Constexpr, stride: cutlass.Constexpr,
        blocks_per_sub: cutlass.Constexpr, n16_global: Int32, rows: Int32,
        smem_base: Int32, scales_ptr: Int64, payload_ptr: Int64, output_ptr: Int64,
    ):
        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        pair = tid
        while pair < Int32(64):
            n_half = pair >> Int32(5)
            p_lane = pair & Int32(31)
            r = p_lane >> Int32(2)
            if r < rows:
                col = n16_global * Int32(16) + n_half * Int32(8) + (p_lane & Int32(3)) * Int32(2)
                src = smem_base + pair * Int32(8)
                s0, s1 = Float32(0.0), Float32(0.0)
                for sp in cutlass.range_constexpr(self.splits):
                    v0, v1 = ld_shared_v2_f32_offset(src, sp * stride * 512)
                    if cutlass.const_expr(stride > 1):
                        for j in cutlass.range_constexpr(blocks_per_sub, 8):
                            if cutlass.const_expr(sp * 8 + j < self.k // 128):
                                f0, f1 = ld_shared_v2_f32_offset(src, (sp * stride + (j - blocks_per_sub + 1)) * 512)
                                sc_j = _side_value(scales_ptr, Int32(sp * 8 + j))
                                v0 = fma_rn_f32(f0, sc_j, v0)
                                v1 = fma_rn_f32(f1, sc_j, v1)
                    s0 = add_rn_f32(s0, v0)
                    s1 = add_rn_f32(s1, v1)
                rs0, rs1 = load_srow_pair(srow_ptr, col, self.fitq_srow_bytes)
                if cutlass.const_expr(not self.spec.plain8):
                    rs0, rs1 = rs0 * unit, rs1 * unit
                st_global_v2_f32(output_ptr + (r.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4), s0 * rs0, s1 * rs1)
            pair += Int32(32 * warps)

    @cute.jit
    def _n16_fused_reduce_m16_group(
        self, tid: Int32, warps: cutlass.Constexpr, stride: cutlass.Constexpr,
        blocks_per_sub: cutlass.Constexpr, n16_global: Int32, mb_count: cutlass.Constexpr,
        rows: Int32, smem_base: Int32, scales_ptr: Int64, payload_ptr: Int64, output_ptr: Int64,
    ):
        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        slot_b = 1024 * mb_count
        total_pairs = 128 * mb_count
        pair = tid
        while pair < Int32(total_pairs):
            mb = pair >> Int32(7)
            in_mb = pair & Int32(127)
            off = in_mb >> Int32(5)
            p_lane = in_mb & Int32(31)
            r = mb * Int32(16) + (off >> Int32(1)) * Int32(8) + (p_lane >> Int32(2))
            if r < rows:
                col = n16_global * Int32(16) + (off & Int32(1)) * Int32(8) + (p_lane & Int32(3)) * Int32(2)
                src = smem_base + pair * Int32(8)
                s0, s1 = Float32(0.0), Float32(0.0)
                for sp in cutlass.range_constexpr(self.splits):
                    v0, v1 = ld_shared_v2_f32_offset(src, sp * stride * slot_b)
                    if cutlass.const_expr(stride > 1):
                        for j in cutlass.range_constexpr(blocks_per_sub, 8):
                            if cutlass.const_expr(sp * 8 + j < self.k // 128):
                                f0, f1 = ld_shared_v2_f32_offset(src, (sp * stride + (j - blocks_per_sub + 1)) * slot_b)
                                sc_j = _side_value(scales_ptr, Int32(sp * 8 + j))
                                v0 = fma_rn_f32(f0, sc_j, v0)
                                v1 = fma_rn_f32(f1, sc_j, v1)
                    s0 = add_rn_f32(s0, v0)
                    s1 = add_rn_f32(s1, v1)
                rs0, rs1 = load_srow_pair(srow_ptr, col, self.fitq_srow_bytes)
                if cutlass.const_expr(not self.spec.plain8):
                    rs0, rs1 = rs0 * unit, rs1 * unit
                st_global_v2_f32(output_ptr + (r.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4), s0 * rs0, s1 * rs1)
            pair += Int32(32 * warps)

    @cute.jit
    def _n16_fused_m8_loop(
        self, task: Int32, step: Int32, tiles: Int32, tid: Int32, lane: Int32,
        split_local: Int32, sub: Int32, b_sub: cutlass.Constexpr, warps: cutlass.Constexpr,
        smem_base: Int32, x: Int64, payload_ptr: Int64,
        scales_ptr: Int64, output_ptr: Int64, rows: Int32, policy: Uint64,
    ):
        (
            lane_byte, lane_active, l_e, l_o, l_w2, l_f,
            w0_odd, f_odd, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1,
        ) = fitq_gmem_v2_setup(lane, self.spec)
        w_base = payload_ptr + lane_byte.to(Int64)
        blocks_per_sub = 8 // b_sub
        stride = 1 if b_sub == 1 else (1 + 8 - blocks_per_sub)
        smem_lane = smem_base + lane * Int32(8)
        row0 = lane >> Int32(2)
        r0c = min(row0, rows - Int32(1))
        x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)

        while task < tiles:
            n16_global = task
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((2, 2), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = sub * Int32(blocks_per_sub) + b_local
                kb = split_local * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((2, 2), Float32)
                    acc.fill(Float32(0.0))
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    else:
                        tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    w_kb = w_base + tile_kb * Int64(self.tile_bytes)

                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        u0, u1 = fitq_gmem_v2_load(w_kb, k16 * self.k16_stride, policy, lane_active, self.spec)
                        u0_buf[k16], u1_buf[k16] = u0, u1
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                        a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                        b0, b1, b2, b3 = fitq_gmem_v2_decode_bf16(
                            u0_buf[k16], u1_buf[k16], lane, l_e, l_o, l_w2, l_f,
                            w0_odd, f_odd, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                        )
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            acc[0, 0], acc[0, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b0, b1,
                        )
                        acc[0, 0], acc[0, 1] = d0, d1
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            acc[1, 0], acc[1, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b2, b3,
                        )
                        acc[1, 0], acc[1, 1] = d0, d1

                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales_ptr, kb)
                        for n in cutlass.range_constexpr(2):
                            total[n, 0] = fma_rn_f32(acc[n, 0], scale, total[n, 0])
                            total[n, 1] = fma_rn_f32(acc[n, 1], scale, total[n, 1])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales_ptr, kb)
                            for n in cutlass.range_constexpr(2):
                                total[n, 0] = fma_rn_f32(acc[n, 0], scale, total[n, 0])
                                total[n, 1] = fma_rn_f32(acc[n, 1], scale, total[n, 1])
                        else:
                            slot_idx = block - Int32(blocks_per_sub) + Int32(1)
                            slot_addr = smem_lane + (split_local * Int32(stride) + slot_idx) * Int32(512)
                            for n in cutlass.range_constexpr(2):
                                st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])

            if cutlass.const_expr(b_sub == 1):
                slot_addr = smem_lane + split_local * Int32(512)
                for n in cutlass.range_constexpr(2):
                    st_shared_v2_f32_offset(slot_addr, n * 256, total[n, 0], total[n, 1])
            else:
                if sub == Int32(0):
                    slot_addr = smem_lane + split_local * Int32(stride * 512)
                    for n in cutlass.range_constexpr(2):
                        st_shared_v2_f32_offset(slot_addr, n * 256, total[n, 0], total[n, 1])

            cute.arch.sync_threads()
            self._n16_fused_reduce_m8(
                tid, warps, stride, blocks_per_sub, n16_global, rows,
                smem_base, scales_ptr, payload_ptr, output_ptr,
            )
            if task + step < tiles:
                cute.arch.sync_threads()
            task += step

    @cute.jit
    def _n16_fused_m16_loop(
        self, task: Int32, step: Int32, tiles: Int32, tid: Int32, lane: Int32,
        split_local: Int32, sub: Int32, b_sub: cutlass.Constexpr, warps: cutlass.Constexpr,
        mb_count: cutlass.Constexpr,
        smem_base: Int32, x: Int64, payload_ptr: Int64,
        scales_ptr: Int64, output_ptr: Int64, rows: Int32, policy: Uint64,
    ):
        (
            lane_byte, lane_active, l_e, l_o, l_w2, l_f,
            w0_odd, f_odd, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1,
        ) = fitq_gmem_v2_setup(lane, self.spec)
        w_base = payload_ptr + lane_byte.to(Int64)
        blocks_per_sub = 8 // b_sub
        stride = 1 if b_sub == 1 else (1 + 8 - blocks_per_sub)
        slot_b = 1024 * mb_count
        smem_lane = smem_base + lane * Int32(8)
        lane_r = lane >> Int32(2)
        lane_k_bytes = ((lane & Int32(3)) * Int32(2)).to(Int64) * Int64(2)
        row_bytes = Int64(self.k * 2)
        r_max = rows - Int32(1)
        x_lane = x + lane_k_bytes

        while task < tiles:
            n16_global = task
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((mb_count, 2, 4), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = sub * Int32(blocks_per_sub) + b_local
                kb = split_local * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((mb_count, 2, 4), Float32)
                    acc.fill(Float32(0.0))
                    x_kb = x_lane + kb.to(Int64) * Int64(256)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    else:
                        tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    w_kb = w_base + tile_kb * Int64(self.tile_bytes)

                    pf = 2 if mb_count >= 2 else 4
                    u0_buf = cute.make_rmem_tensor((pf,), Uint32)
                    u1_buf = cute.make_rmem_tensor((pf,), Uint32)
                    for k_grp in cutlass.range(8 // pf, unroll=1):
                        w_grp = w_kb + (k_grp * Int32(pf * self.k16_stride)).to(Int64)
                        for kp in cutlass.range_constexpr(pf):
                            u0, u1 = fitq_gmem_v2_load(w_grp, kp * self.k16_stride, policy, lane_active, self.spec)
                            u0_buf[kp], u1_buf[kp] = u0, u1
                        x_grp = x_kb + (k_grp * Int32(pf * 32)).to(Int64)
                        for kp in cutlass.range_constexpr(pf):
                            b0, b1, b2, b3 = fitq_gmem_v2_decode_bf16(
                                u0_buf[kp], u1_buf[kp], lane, l_e, l_o, l_w2, l_f,
                                w0_odd, f_odd, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                            )
                            xk = x_grp + Int64(kp * 32)
                            for mb in cutlass.range_constexpr(mb_count):
                                x0_kb = xk + min(Int32(mb * 16) + lane_r, r_max).to(Int64) * row_bytes
                                x1_kb = xk + min(Int32(mb * 16 + 8) + lane_r, r_max).to(Int64) * row_bytes
                                a0 = ld_global_nc_u32_offset(x0_kb, 0)
                                a2 = ld_global_nc_u32_offset(x0_kb, 16)
                                a1 = ld_global_nc_u32_offset(x1_kb, 0)
                                a3 = ld_global_nc_u32_offset(x1_kb, 16)
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                    a0, a1, a2, a3, b0, b1,
                                )
                                acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                    a0, a1, a2, a3, b2, b3,
                                )
                                acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3

                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales_ptr, kb)
                        for mb in cutlass.range_constexpr(mb_count):
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, n, v] = fma_rn_f32(acc[mb, n, v], scale, total[mb, n, v])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales_ptr, kb)
                            for mb in cutlass.range_constexpr(mb_count):
                                for n in cutlass.range_constexpr(2):
                                    for v in cutlass.range_constexpr(4):
                                        total[mb, n, v] = fma_rn_f32(acc[mb, n, v], scale, total[mb, n, v])
                        else:
                            slot_idx = block - Int32(blocks_per_sub) + Int32(1)
                            slot_addr = smem_lane + (split_local * Int32(stride) + slot_idx) * Int32(slot_b)
                            for mb in cutlass.range_constexpr(mb_count):
                                for n in cutlass.range_constexpr(2):
                                    st_shared_v2_f32_offset(slot_addr, mb * 1024 + n * 256, acc[mb, n, 0], acc[mb, n, 1])
                                    st_shared_v2_f32_offset(slot_addr, mb * 1024 + (2 + n) * 256, acc[mb, n, 2], acc[mb, n, 3])

            if cutlass.const_expr(b_sub == 1):
                slot_addr = smem_lane + split_local * Int32(slot_b)
                for mb in cutlass.range_constexpr(mb_count):
                    for n in cutlass.range_constexpr(2):
                        st_shared_v2_f32_offset(slot_addr, mb * 1024 + n * 256, total[mb, n, 0], total[mb, n, 1])
                        st_shared_v2_f32_offset(slot_addr, mb * 1024 + (2 + n) * 256, total[mb, n, 2], total[mb, n, 3])
            else:
                if sub == Int32(0):
                    slot_addr = smem_lane + split_local * Int32(stride * slot_b)
                    for mb in cutlass.range_constexpr(mb_count):
                        for n in cutlass.range_constexpr(2):
                            st_shared_v2_f32_offset(slot_addr, mb * 1024 + n * 256, total[mb, n, 0], total[mb, n, 1])
                            st_shared_v2_f32_offset(slot_addr, mb * 1024 + (2 + n) * 256, total[mb, n, 2], total[mb, n, 3])

            cute.arch.sync_threads()
            self._n16_fused_reduce_m16_group(
                tid, warps, stride, blocks_per_sub, n16_global, mb_count, rows,
                smem_base, scales_ptr, payload_ptr, output_ptr,
            )
            if task + step < tiles:
                cute.arch.sync_threads()
            task += step

    @cute.kernel
    def decode_n16_fused(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        output: cute.Tensor, rows: Int32, rotation_id: Int32,
        max_mb: cutlass.Constexpr, b_sub: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Single-launch zero-reduce fused-split N16 decode (exact or live rows <= 32)."""
        rows = _kernel_rows(rows, live_rows_ptr)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        split_local = warp // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else warp
        warps = self.splits * b_sub

        blocks_per_sub = 8 // b_sub
        stride = 1 if b_sub == 1 else (1 + 8 - blocks_per_sub)
        slot_f32 = 128 if max_mb == 0 else (256 * max_mb)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_smem_f32_storage(self.splits * stride * slot_f32))
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())

        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        scales_ptr = scales.iterator.toint()
        output_ptr = output.iterator.toint()
        policy = weight_stream_policy(Int32(1))
        tiles = Int32(self.n // 16)

        if rows > Int32(0):
            if cutlass.const_expr(max_mb == 0):
                self._n16_fused_m8_loop(
                    task, step, tiles, tid, lane, split_local, sub, b_sub, warps,
                    smem_base, x, payload_ptr, scales_ptr, output_ptr, rows, policy,
                )
            elif cutlass.const_expr(live_rows_ptr is not None):
                if rows <= Int32(8):
                    self._n16_fused_m8_loop(
                        task, step, tiles, tid, lane, split_local, sub, b_sub, warps,
                        smem_base, x, payload_ptr, scales_ptr, output_ptr, rows, policy,
                    )
                elif cutlass.const_expr(max_mb >= 2):
                    if rows <= Int32(16):
                        self._n16_fused_m16_loop(
                            task, step, tiles, tid, lane, split_local, sub, b_sub, warps, 1,
                            smem_base, x, payload_ptr, scales_ptr, output_ptr, rows, policy,
                        )
                    else:
                        self._n16_fused_m16_loop(
                            task, step, tiles, tid, lane, split_local, sub, b_sub, warps, max_mb,
                            smem_base, x, payload_ptr, scales_ptr, output_ptr, rows, policy,
                        )
                else:
                    self._n16_fused_m16_loop(
                        task, step, tiles, tid, lane, split_local, sub, b_sub, warps, 1,
                        smem_base, x, payload_ptr, scales_ptr, output_ptr, rows, policy,
                    )
            else:
                self._n16_fused_m16_loop(
                    task, step, tiles, tid, lane, split_local, sub, b_sub, warps, max_mb,
                    smem_base, x, payload_ptr, scales_ptr, output_ptr, rows, policy,
                )

    @cute.jit
    def _n16_unfused_m8_loop(
        self, task: Int32, step: Int32, tiles: Int32, lane: Int32, sub: Int32,
        b_sub: cutlass.Constexpr, smem_lane: Int32, x: Int64, w_base: Int64,
        scales_ptr: Int64, partial_ptr: Int64, rows: Int32, policy: Uint64,
        lane_active: Int32, l_e: Int32, l_o: Int32, l_w2: Int32, l_f: Int32,
        w0_odd: Int32, f_odd: Int32, sh0: Int32, sh1: Int32, cross_i: Int32, fsh: Int32,
        k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
    ):
        blocks_per_sub = 8 // b_sub
        row0 = lane >> Int32(2)
        n_tiles = self.n // 16
        r0c = min(row0, rows - Int32(1))
        x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)
        while task < tiles:
            if cutlass.const_expr(self.input_units):
                n16_global = task % Int32(n_tiles)
                split = task // Int32(n_tiles)
            else:
                split = task % Int32(self.splits)
                n16_global = task // Int32(self.splits)
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((2, 2), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = sub * Int32(blocks_per_sub) + b_local
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((2, 2), Float32)
                    acc.fill(Float32(0.0))
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    else:
                        tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    w_kb = w_base + tile_kb * Int64(self.tile_bytes)

                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        u0, u1 = fitq_gmem_v2_load(w_kb, k16 * self.k16_stride, policy, lane_active, self.spec)
                        u0_buf[k16], u1_buf[k16] = u0, u1
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                        a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                        b0, b1, b2, b3 = fitq_gmem_v2_decode_bf16(
                            u0_buf[k16], u1_buf[k16], lane, l_e, l_o, l_w2, l_f,
                            w0_odd, f_odd, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                        )
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            acc[0, 0], acc[0, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b0, b1,
                        )
                        acc[0, 0], acc[0, 1] = d0, d1
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            acc[1, 0], acc[1, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b2, b3,
                        )
                        acc[1, 0], acc[1, 1] = d0, d1

                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales_ptr, kb)
                        for n in cutlass.range_constexpr(2):
                            total[n, 0] = fma_rn_f32(acc[n, 0], scale, total[n, 0])
                            total[n, 1] = fma_rn_f32(acc[n, 1], scale, total[n, 1])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales_ptr, kb)
                            for n in cutlass.range_constexpr(2):
                                total[n, 0] = fma_rn_f32(acc[n, 0], scale, total[n, 0])
                                total[n, 1] = fma_rn_f32(acc[n, 1], scale, total[n, 1])
                        else:
                            slot_addr = smem_lane + (block - Int32(blocks_per_sub)) * Int32(512)
                            for n in cutlass.range_constexpr(2):
                                st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])

            if cutlass.const_expr(b_sub > 1):
                cute.arch.sync_threads()
                if sub == Int32(0):
                    for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                        kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                        if kb_rem < Int32(self.k // 128):
                            scale_rem = _side_value(scales_ptr, kb_rem)
                            for n in cutlass.range_constexpr(2):
                                t0, t1 = ld_shared_v2_f32_offset(smem_lane, b_rem * 512 + n * 256)
                                total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])

            col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
            if sub == Int32(0) and row0 < rows:
                p_addr = partial_ptr + (
                    (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                    + col_base.to(Int64)
                ) * Int64(4)
                for n in cutlass.range_constexpr(2):
                    st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
            if cutlass.const_expr(b_sub > 1):
                if task + step < tiles:
                    cute.arch.sync_threads()
            task += step

    @cute.jit
    def _n16_unfused_m16_loop(
        self, task: Int32, step: Int32, tiles: Int32, lane: Int32, sub: Int32,
        b_sub: cutlass.Constexpr, mb_count: cutlass.Constexpr,
        smem_lane: Int32, x: Int64, w_base: Int64,
        scales_ptr: Int64, partial_ptr: Int64, rows: Int32, policy: Uint64,
        lane_active: Int32, l_e: Int32, l_o: Int32, l_w2: Int32, l_f: Int32,
        w0_odd: Int32, f_odd: Int32, sh0: Int32, sh1: Int32, cross_i: Int32, fsh: Int32,
        k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
    ):
        blocks_per_sub = 8 // b_sub
        slot_b = 1024 * mb_count
        lane_r = lane >> Int32(2)
        lane_k_bytes = ((lane & Int32(3)) * Int32(2)).to(Int64) * Int64(2)
        row_bytes = Int64(self.k * 2)
        r_max = rows - Int32(1)
        x_rows = cute.make_rmem_tensor((mb_count, 2), Int64)
        for mb in cutlass.range_constexpr(mb_count):
            r0c = min(Int32(mb * 16) + lane_r, r_max)
            r1c = min(Int32(mb * 16 + 8) + lane_r, r_max)
            x_rows[mb, 0] = x + r0c.to(Int64) * row_bytes + lane_k_bytes
            x_rows[mb, 1] = x + r1c.to(Int64) * row_bytes + lane_k_bytes
        n_tiles = self.n // 16
        while task < tiles:
            if cutlass.const_expr(self.input_units):
                n16_global = task % Int32(n_tiles)
                split = task // Int32(n_tiles)
            else:
                split = task % Int32(self.splits)
                n16_global = task // Int32(self.splits)
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((mb_count, 2, 4), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = sub * Int32(blocks_per_sub) + b_local
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((mb_count, 2, 4), Float32)
                    acc.fill(Float32(0.0))
                    kb_bytes = kb.to(Int64) * Int64(256)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    else:
                        tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    w_kb = w_base + tile_kb * Int64(self.tile_bytes)

                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        u0, u1 = fitq_gmem_v2_load(w_kb, k16 * self.k16_stride, policy, lane_active, self.spec)
                        u0_buf[k16], u1_buf[k16] = u0, u1
                    for k16 in cutlass.range_constexpr(8):
                        b0, b1, b2, b3 = fitq_gmem_v2_decode_bf16(
                            u0_buf[k16], u1_buf[k16], lane, l_e, l_o, l_w2, l_f,
                            w0_odd, f_odd, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                        )
                        for mb in cutlass.range_constexpr(mb_count):
                            x0_kb = x_rows[mb, 0] + kb_bytes
                            x1_kb = x_rows[mb, 1] + kb_bytes
                            a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                            a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            a1 = ld_global_nc_u32_offset(x1_kb, k16 * 32)
                            a3 = ld_global_nc_u32_offset(x1_kb, k16 * 32 + 16)
                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                a0, a1, a2, a3, b0, b1,
                            )
                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                a0, a1, a2, a3, b2, b3,
                            )
                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3

                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales_ptr, kb)
                        for mb in cutlass.range_constexpr(mb_count):
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, n, v] = fma_rn_f32(acc[mb, n, v], scale, total[mb, n, v])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales_ptr, kb)
                            for mb in cutlass.range_constexpr(mb_count):
                                for n in cutlass.range_constexpr(2):
                                    for v in cutlass.range_constexpr(4):
                                        total[mb, n, v] = fma_rn_f32(acc[mb, n, v], scale, total[mb, n, v])
                        else:
                            slot_addr = smem_lane + (block - Int32(blocks_per_sub)) * Int32(slot_b)
                            for mb in cutlass.range_constexpr(mb_count):
                                for n in cutlass.range_constexpr(2):
                                    st_shared_v2_f32_offset(slot_addr, mb * 1024 + n * 256, acc[mb, n, 0], acc[mb, n, 1])
                                    st_shared_v2_f32_offset(slot_addr, mb * 1024 + (2 + n) * 256, acc[mb, n, 2], acc[mb, n, 3])

            if cutlass.const_expr(b_sub > 1):
                cute.arch.sync_threads()
                if sub == Int32(0):
                    for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                        kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                        if kb_rem < Int32(self.k // 128):
                            scale_rem = _side_value(scales_ptr, kb_rem)
                            for mb in cutlass.range_constexpr(mb_count):
                                for n in cutlass.range_constexpr(2):
                                    t0, t1 = ld_shared_v2_f32_offset(smem_lane, b_rem * slot_b + mb * 1024 + n * 256)
                                    t2, t3 = ld_shared_v2_f32_offset(smem_lane, b_rem * slot_b + mb * 1024 + (2 + n) * 256)
                                    total[mb, n, 0] = fma_rn_f32(t0, scale_rem, total[mb, n, 0])
                                    total[mb, n, 1] = fma_rn_f32(t1, scale_rem, total[mb, n, 1])
                                    total[mb, n, 2] = fma_rn_f32(t2, scale_rem, total[mb, n, 2])
                                    total[mb, n, 3] = fma_rn_f32(t3, scale_rem, total[mb, n, 3])

            col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
            if sub == Int32(0):
                for mb in cutlass.range_constexpr(mb_count):
                    r0 = Int32(mb * 16) + lane_r
                    r1 = r0 + Int32(8)
                    if r0 < rows:
                        p0 = partial_ptr + ((r0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(p0 + Int64(n * 32), total[mb, n, 0], total[mb, n, 1])
                    if r1 < rows:
                        p1 = partial_ptr + ((r1.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(p1 + Int64(n * 32), total[mb, n, 2], total[mb, n, 3])
            if cutlass.const_expr(b_sub > 1):
                if task + step < tiles:
                    cute.arch.sync_threads()
            task += step

    @cute.kernel
    def decode_n16_unfused(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, rows: Int32, rotation_id: Int32,
        max_mb: cutlass.Constexpr, b_sub: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """High-occupancy N16 split-K decode for narrow N (e.g. qwen-o N=2048 -> 512 CTAs, M=1..32)."""
        rows = _kernel_rows(rows, live_rows_ptr)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)

        blocks_per_sub = 8 // b_sub
        phase_a_slots = (8 - blocks_per_sub) if b_sub > 1 else 0
        slot_f32 = 128 if max_mb == 0 else (256 * max_mb)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_smem_f32_storage(phase_a_slots * slot_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        scales_ptr = scales.iterator.toint()
        partial_ptr = partial.iterator.toint()
        (
            lane_byte, lane_active, l_e, l_o, l_w2, l_f,
            w0_odd, f_odd, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1,
        ) = fitq_gmem_v2_setup(lane, self.spec)
        w_base = payload_ptr + lane_byte.to(Int64)
        policy = weight_stream_policy(Int32(1))
        tiles = Int32((self.n // 16) * self.splits)

        if rows > Int32(0):
            if cutlass.const_expr(max_mb == 0):
                self._n16_unfused_m8_loop(
                    task, step, tiles, lane, sub, b_sub, smem_lane, x, w_base,
                    scales_ptr, partial_ptr, rows, policy,
                    lane_active, l_e, l_o, l_w2, l_f, w0_odd, f_odd, sh0, sh1, cross_i, fsh,
                    k0_0, k1_0, k0_1, k1_1,
                )
            elif cutlass.const_expr(live_rows_ptr is not None):
                if rows <= Int32(8):
                    self._n16_unfused_m8_loop(
                        task, step, tiles, lane, sub, b_sub, smem_lane, x, w_base,
                        scales_ptr, partial_ptr, rows, policy,
                        lane_active, l_e, l_o, l_w2, l_f, w0_odd, f_odd, sh0, sh1, cross_i, fsh,
                        k0_0, k1_0, k0_1, k1_1,
                    )
                elif cutlass.const_expr(max_mb >= 2):
                    if rows <= Int32(16):
                        self._n16_unfused_m16_loop(
                            task, step, tiles, lane, sub, b_sub, 1, smem_lane, x, w_base,
                            scales_ptr, partial_ptr, rows, policy,
                            lane_active, l_e, l_o, l_w2, l_f, w0_odd, f_odd, sh0, sh1, cross_i, fsh,
                            k0_0, k1_0, k0_1, k1_1,
                        )
                    else:
                        self._n16_unfused_m16_loop(
                            task, step, tiles, lane, sub, b_sub, max_mb, smem_lane, x, w_base,
                            scales_ptr, partial_ptr, rows, policy,
                            lane_active, l_e, l_o, l_w2, l_f, w0_odd, f_odd, sh0, sh1, cross_i, fsh,
                            k0_0, k1_0, k0_1, k1_1,
                        )
                else:
                    self._n16_unfused_m16_loop(
                        task, step, tiles, lane, sub, b_sub, 1, smem_lane, x, w_base,
                        scales_ptr, partial_ptr, rows, policy,
                        lane_active, l_e, l_o, l_w2, l_f, w0_odd, f_odd, sh0, sh1, cross_i, fsh,
                        k0_0, k1_0, k0_1, k1_1,
                    )
            else:
                self._n16_unfused_m16_loop(
                    task, step, tiles, lane, sub, b_sub, max_mb, smem_lane, x, w_base,
                    scales_ptr, partial_ptr, rows, policy,
                    lane_active, l_e, l_o, l_w2, l_f, w0_odd, f_odd, sh0, sh1, cross_i, fsh,
                    k0_0, k1_0, k0_1, k1_1,
                )

    # ------------------------------------------------------------------ #
    # B. Vectorized Split-K Reduce with Fused FITQ FP32 srow * unit
    # ------------------------------------------------------------------ #

    @cute.kernel
    def reduce_splitk(
        self, partial: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, wide512: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        blk = 512 if wide512 else 128
        n_blocks = Int32(self.n // blk)
        p_ptr = partial.iterator.toint()
        o_ptr = output.iterator.toint()
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        while task < rows * n_blocks:
            row = task // n_blocks
            col = (task % n_blocks) * Int32(blk) + tid * Int32(4)
            t0 = t1 = t2 = t3 = Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
            for split in cutlass.range_constexpr(self.splits):
                v0, v1, v2, v3 = ld_global_nc_v4_u32(row_base + Int64(split * self.n * 4))
                t0 = add_rn_f32(t0, u32_as_f32(v0))
                t1 = add_rn_f32(t1, u32_as_f32(v1))
                t2 = add_rn_f32(t2, u32_as_f32(v2))
                t3 = add_rn_f32(t3, u32_as_f32(v3))
            out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
            rs0, rs1, rs2, rs3 = load_srow_quad(srow_ptr, col, self.fitq_srow_bytes)
            if cutlass.const_expr(self.spec.plain8):
                st_global_v4_f32(out_addr, t0 * rs0, t1 * rs1, t2 * rs2, t3 * rs3)
            else:
                st_global_v4_f32(
                    out_addr,
                    t0 * (rs0 * unit), t1 * (rs1 * unit), t2 * (rs2 * unit), t3 * (rs3 * unit),
                )
            task += step

    @cute.jit
    def _launch_reduce(
        self, partial: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        blocks_128 = rows * Int32(self.n // 128)
        if cutlass.const_expr(self.n % 512 == 0):
            if blocks_128 <= cta_limit:
                self.reduce_splitk(partial, payload, output, rows, False, live_rows_ptr).launch(
                    grid=(blocks_128, 1, 1), block=(32, 1, 1), stream=stream,
                )
            else:
                blocks_512 = rows * Int32(self.n // 512)
                self.reduce_splitk(partial, payload, output, rows, True, live_rows_ptr).launch(
                    grid=(min(blocks_512, cta_limit), 1, 1), block=(128, 1, 1), stream=stream,
                )
        else:
            self.reduce_splitk(partial, payload, output, rows, False, live_rows_ptr).launch(
                grid=(min(blocks_128, cta_limit), 1, 1), block=(32, 1, 1), stream=stream,
            )

    # ------------------------------------------------------------------ #
    # C. Warp-Specialized 2-CTA/SM TMA-B BM={32,64} x BN=128 A16
    #    (Serves M=33..128 exact & live, underfilled prefill, & wave tails!)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _tma64_tile_coords(
        self, task: Int32, m_blocks: Int32, n128: Int32,
        swizzle_cfg: Int32, prefix_big: Int32, big_m_blocks: Int32,
        bm: cutlass.Constexpr, big_ratio: cutlass.Constexpr,
    ):
        """Map linear task -> (m_row0, nb128) for full grid or post-big-tile wave tail."""
        m_row0 = Int32(0)
        nb128 = Int32(0)
        if prefix_big <= Int32(0):
            mb, nb = _swizzle_tile(task, m_blocks, n128, swizzle_cfg)
            m_row0 = mb * Int32(bm)
            nb128 = nb
        else:
            rem_big_sub = (big_m_blocks * n128 - prefix_big) * Int32(big_ratio)
            if task < rem_big_sub:
                orig_t = prefix_big + (task // Int32(big_ratio))
                sub_m = task - (task // Int32(big_ratio)) * Int32(big_ratio)
                mb_big, nb = _swizzle_tile(orig_t, big_m_blocks, n128, swizzle_cfg)
                m_row0 = (mb_big * Int32(big_ratio) + sub_m) * Int32(bm)
                nb128 = nb
            else:
                tail_id = task - rem_big_sub
                m_row0 = big_m_blocks * Int32(big_ratio * bm) + (tail_id // n128) * Int32(bm)
                nb128 = tail_id - (tail_id // n128) * n128
        return m_row0, nb128

    @cute.kernel
    def tma_a16_small(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        m_blocks: Int32, swizzle_cfg: Int32, total_tiles: Int32,
        prefix_big: Int32, big_m_blocks: Int32,
        bm: cutlass.Constexpr, to_partial: cutlass.Constexpr, big_ratio: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """2-CTA/SM warp-specialized TMA-B BM={32,64} x BN=128 A16 (exact canonical K128/K1024!).

        Every live or exact decode cell (M=33..128) and prefill tail shares this single
        TMA-B kernel with ZERO bare mbarrier releases (Gate 4 clean) and ZERO spills.
        """
        a_bytes = self.p64_a_b if bm == 64 else self.p32_a_b
        half_b = self.p64_half_b if bm == 64 else self.p32_half_b
        stage_b = self.p64_stage if bm == 64 else self.p32_stage
        stages = self.p64_stages if bm == 64 else self.p32_stages
        bar_off = self.p64_bar if bm == 64 else self.p32_bar
        smem_bytes = self.p64_smem if bm == 64 else self.p32_smem
        m_quads = bm // 16  # 2 (BM=32) or 4 (BM=64)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_storage_bytes(smem_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(bar_off)
        bar_b_full = bar_a_full + Int32(8 * stages)
        bar_empty = bar_b_full + Int32(8 * stages)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(stages):
                _mbar_init(bar_a_full + Int32(8 * s), Int32(_A16_P64_PROD_THREADS))
                _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_A16_P64_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        n128 = Int32(self.n // 128)
        num_kb = Int32(self.k // 128)

        if tid >= Int32(_A16_P64_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A16_P64_PROD_REGS)
            live_r = _live_rows_ws(rows, live_rows_ptr)
            if live_r > Int32(0):
                eff_m_blocks = (live_r + Int32(bm - 1)) // Int32(bm) if cutlass.const_expr(live_rows_ptr is not None) else m_blocks
                eff_tiles = (eff_m_blocks * n128) if cutlass.const_expr(live_rows_ptr is not None) else total_tiles
                eff_sw = min(eff_m_blocks, swizzle_cfg) if cutlass.const_expr(live_rows_ptr is not None) else swizzle_cfg
                total_tasks = eff_tiles * Int32(self.splits) if cutlass.const_expr(to_partial) else eff_tiles
                x_ptr = inputs[rotation_id]
                payload_ptr = payload.iterator.toint()
                ptid = tid - Int32(_A16_P64_CONS_THREADS)
                r_p = ptid >> Int32(3)   # 0..15
                c_p = ptid & Int32(7)    # 0..7 (8 chunks x 16B = 128B = 64 BF16)
                smem_a_local = ring + r_p * Int32(128) + (c_p ^ (r_p & Int32(7))) * Int32(16)
                row_bytes = Int64(self.k * 2)
                unit_byte_stride = (
                    Int64(64 * self.tile_bytes)
                    if cutlass.const_expr(self.input_units)
                    else Int64((self.k // 16 * 8) * self.tile_bytes)
                )
                kb_byte_stride = (
                    Int64((self.n // 16 * 8) * self.tile_bytes)
                    if cutlass.const_expr(self.input_units)
                    else Int64(64 * self.tile_bytes)
                )
                r_max = live_r - Int32(1)
                c_off = (c_p * Int32(16)).to(Int64)
                p_task = Int32(cute.arch.block_idx()[0])
                p_step = Int32(0)
                while p_task < total_tasks:
                    if cutlass.const_expr(to_partial):
                        split_idx = p_task // eff_tiles
                        tile_id = p_task - split_idx * eff_tiles
                        kb_lo = split_idx * Int32(8)
                        kb_hi = min(kb_lo + Int32(8), num_kb)
                    else:
                        tile_id = p_task
                        kb_lo = Int32(0)
                        kb_hi = num_kb
                    m0, nb128 = self._tma64_tile_coords(
                        tile_id, eff_m_blocks, n128, eff_sw, prefix_big, big_m_blocks, bm, big_ratio,
                    )
                    m_row0 = m0 + r_p
                    w_base = payload_ptr + nb128.to(Int64) * unit_byte_stride + kb_lo.to(Int64) * kb_byte_stride

                    kb = kb_lo
                    while kb < kb_hi:
                        kb_off = kb.to(Int64) * Int64(256) + c_off
                        for sub in cutlass.range_constexpr(2):
                            slot = (p_step & Int32(1)) if cutlass.const_expr(stages == 2) else (p_step % Int32(stages))
                            par = (((p_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((p_step // Int32(stages)) & Int32(1))) ^ Int32(1)
                            _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                            s_off = slot * Int32(stage_b)

                            if ptid == Int32(0):
                                bar_b = bar_b_full + slot * Int32(8)
                                _mbar_arrive_expect_tx(bar_b, Int32(half_b))
                                cp_async_bulk_g2s_mbar(
                                    ring + s_off + Int32(a_bytes),
                                    w_base + Int64(sub * half_b),
                                    Int32(half_b),
                                    bar_b,
                                )

                            for g32 in cutlass.range(bm // 32, unroll=1):
                                br = m_row0 + g32 * Int32(32)
                                x0 = x_ptr + min(br, r_max).to(Int64) * row_bytes + kb_off
                                x1 = x_ptr + min(br + Int32(16), r_max).to(Int64) * row_bytes + kb_off
                                sz0 = (br < live_r).to(Int32) * Int32(16)
                                sz1 = ((br + Int32(16)) < live_r).to(Int32) * Int32(16)
                                _cp_async4_x2_nocommit(
                                    smem_a_local + s_off + g32 * Int32(4096), 0, x0, x1,
                                    sub * 128, sz0, sz1,
                                )
                            _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                            p_step += Int32(1)
                        w_base = w_base + kb_byte_stride
                        kb += Int32(1)
                    p_task += step
        else:
            cute.arch.warpgroup_reg_alloc(_A16_P64_CONS_REGS)
            live_r = _live_rows_ws(rows, live_rows_ptr)
            if live_r > Int32(0):
                eff_m_blocks = (live_r + Int32(bm - 1)) // Int32(bm) if cutlass.const_expr(live_rows_ptr is not None) else m_blocks
                eff_tiles = (eff_m_blocks * n128) if cutlass.const_expr(live_rows_ptr is not None) else total_tiles
                eff_sw = min(eff_m_blocks, swizzle_cfg) if cutlass.const_expr(live_rows_ptr is not None) else swizzle_cfg
                total_tasks = eff_tiles * Int32(self.splits) if cutlass.const_expr(to_partial) else eff_tiles
                scales_ptr = scales.iterator.toint()
                payload_ptr = payload.iterator.toint()
                dst_ptr = partial.iterator.toint() if cutlass.const_expr(to_partial) else output.iterator.toint()
                lane = tid & Int32(31)
                cw = tid >> Int32(5)  # 0..3 -> each warp owns N32 = 2 consecutive N16 tiles!
                lrow = lane & Int32(15)
                lhalf = lane >> Int32(4)
                cons_a_k0 = lrow * Int32(128) + (lhalf ^ (lrow & Int32(7))) * Int32(16)
                t_off0 = (cw * Int32(2)) * Int32(self.tile_bytes)
                t_off1 = t_off0 + Int32(self.tile_bytes)
                (
                    o_w0, o_w1, o_w2, o_f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1,
                ) = fitq_smem_lane_setup(lane, self.spec)

                # Register-budget-safe accumulator layout (<=128 acc regs in every specialization):
                # - to_partial=True: split_tot + acc (64 or 128 regs, canonical K128/K1024).
                # - bm==32, to_partial=False: grand + split_tot + acc (96 regs, canonical K128/K1024).
                # - bm==64, to_partial=False (prefill >512 only): grand + acc (128 regs, fast all_scales_one!).
                canonical_direct = (not to_partial) and (bm == 32)
                if cutlass.const_expr(to_partial or canonical_direct):
                    split_tot = cute.make_rmem_tensor((m_quads, 4, 4), Float32)
                acc = cute.make_rmem_tensor((m_quads, 4, 4), Float32)
                if cutlass.const_expr(not to_partial):
                    grand = cute.make_rmem_tensor((m_quads, 4, 4), Float32)
                if cutlass.const_expr((not to_partial) and (bm == 64)):
                    sc_ok = Int32(1)
                    kb_chk = lane
                    while kb_chk < num_kb:
                        if _side_value(scales_ptr, kb_chk) != Float32(1.0):
                            sc_ok = Int32(0)
                        kb_chk += Int32(32)
                    all_scales_one = _vote_all_sync(sc_ok)

                c_task = Int32(cute.arch.block_idx()[0])
                c_step = Int32(0)
                while c_task < total_tasks:
                    if cutlass.const_expr((not to_partial) and (bm == 64)):
                        tile_id = c_task
                        grand.fill(Float32(0.0))
                        if all_scales_one != Int32(0):
                            num_stages = num_kb * Int32(2)
                            sl0 = (c_step & Int32(1)) if cutlass.const_expr(stages == 2) else (c_step % Int32(stages))
                            par0 = ((c_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((c_step // Int32(stages)) & Int32(1))
                            _mbar_wait_ticks(bar_b_full + sl0 * Int32(8), par0)
                            bc0 = ring + sl0 * Int32(stage_b) + Int32(a_bytes)
                            w0, w1, w2, f = fitq_smem_load_tile(bc0 + t_off0, lane, o_w0, o_w1, o_w2, o_f, self.spec)
                            b0, b1, b2, b3 = fitq_words_decode_bf16(
                                w0, w1, w2, f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                            )
                            a_frag = cute.make_rmem_tensor((m_quads, 4), Uint32)
                            st = Int32(0)
                            while st < num_stages:
                                slot = (c_step & Int32(1)) if cutlass.const_expr(stages == 2) else (c_step % Int32(stages))
                                par = ((c_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((c_step // Int32(stages)) & Int32(1))
                                _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)
                                a_base = ring + slot * Int32(stage_b)
                                bc = a_base + Int32(a_bytes)
                                ap0 = a_base + cons_a_k0
                                has_next = (st + Int32(1)) < num_stages
                                for k16 in cutlass.range_constexpr(4):
                                    cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (ap0 ^ Int32(k16 * 32))
                                    bc_k = bc + Int32(k16 * self.k16_stride)
                                    nw0, nw1, nw2, nf = fitq_smem_load_tile(bc_k + t_off1, lane, o_w0, o_w1, o_w2, o_f, self.spec)
                                    c0 = c1 = c2 = c3 = Uint32(0)
                                    for mb in cutlass.range_constexpr(m_quads):
                                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(cur_ap, mb * 2048)
                                        a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3] = a0, a1, a2, a3
                                        if cutlass.const_expr(mb == 1):
                                            c0, c1, c2, c3 = fitq_words_decode_bf16(
                                                nw0, nw1, nw2, nf, sh0, sh1, cross_i, fsh,
                                                k0_0, k1_0, k0_1, k1_1, self.spec,
                                            )
                                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                            grand[mb, 0, 0], grand[mb, 0, 1], grand[mb, 0, 2], grand[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1,
                                        )
                                        grand[mb, 0, 0], grand[mb, 0, 1], grand[mb, 0, 2], grand[mb, 0, 3] = d0, d1, d2, d3
                                        e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                            grand[mb, 1, 0], grand[mb, 1, 1], grand[mb, 1, 2], grand[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3,
                                        )
                                        grand[mb, 1, 0], grand[mb, 1, 1], grand[mb, 1, 2], grand[mb, 1, 3] = e0, e1, e2, e3
                                    if cutlass.const_expr(k16 == 3):
                                        _mbar_arrive_release_tma(bar_empty + slot * Int32(8))
                                    for mb in cutlass.range_constexpr(m_quads):
                                        if cutlass.const_expr(mb == 1):
                                            if cutlass.const_expr(k16 < 3):
                                                tw0, tw1, tw2, tf = fitq_smem_load_tile(
                                                    bc + Int32((k16 + 1) * self.k16_stride) + t_off0,
                                                    lane, o_w0, o_w1, o_w2, o_f, self.spec,
                                                )
                                                b0, b1, b2, b3 = fitq_words_decode_bf16(
                                                    tw0, tw1, tw2, tf, sh0, sh1, cross_i, fsh,
                                                    k0_0, k1_0, k0_1, k1_1, self.spec,
                                                )
                                            elif has_next:
                                                n_step = c_step + Int32(1)
                                                n_sl = (n_step & Int32(1)) if cutlass.const_expr(stages == 2) else (n_step % Int32(stages))
                                                n_par = ((n_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((n_step // Int32(stages)) & Int32(1))
                                                _mbar_wait_ticks(bar_b_full + n_sl * Int32(8), n_par)
                                                bc_n = ring + n_sl * Int32(stage_b) + Int32(a_bytes)
                                                tw0, tw1, tw2, tf = fitq_smem_load_tile(
                                                    bc_n + t_off0, lane, o_w0, o_w1, o_w2, o_f, self.spec,
                                                )
                                                b0, b1, b2, b3 = fitq_words_decode_bf16(
                                                    tw0, tw1, tw2, tf, sh0, sh1, cross_i, fsh,
                                                    k0_0, k1_0, k0_1, k1_1, self.spec,
                                                )
                                        a0, a1, a2, a3 = a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3]
                                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                            grand[mb, 2, 0], grand[mb, 2, 1], grand[mb, 2, 2], grand[mb, 2, 3],
                                            a0, a1, a2, a3, c0, c1,
                                        )
                                        grand[mb, 2, 0], grand[mb, 2, 1], grand[mb, 2, 2], grand[mb, 2, 3] = d0, d1, d2, d3
                                        e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                            grand[mb, 3, 0], grand[mb, 3, 1], grand[mb, 3, 2], grand[mb, 3, 3],
                                            a0, a1, a2, a3, c2, c3,
                                        )
                                        grand[mb, 3, 0], grand[mb, 3, 1], grand[mb, 3, 2], grand[mb, 3, 3] = e0, e1, e2, e3
                                c_step += Int32(1)
                                st += Int32(1)
                        else:
                            kb = Int32(0)
                            while kb < num_kb:
                                acc.fill(Float32(0.0))
                                for sub in cutlass.range_constexpr(2):
                                    slot = (c_step & Int32(1)) if cutlass.const_expr(stages == 2) else (c_step % Int32(stages))
                                    par = ((c_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((c_step // Int32(stages)) & Int32(1))
                                    _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                                    _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)
                                    a_base = ring + slot * Int32(stage_b)
                                    bc = a_base + Int32(a_bytes)
                                    ap0 = a_base + cons_a_k0
                                    for k16 in cutlass.range_constexpr(4):
                                        cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (ap0 ^ Int32(k16 * 32))
                                        bc_k = bc + Int32(k16 * self.k16_stride)
                                        w0, w1, w2, f = fitq_smem_load_tile(bc_k + t_off0, lane, o_w0, o_w1, o_w2, o_f, self.spec)
                                        b0, b1, b2, b3 = fitq_words_decode_bf16(
                                            w0, w1, w2, f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                                        )
                                        nw0, nw1, nw2, nf = fitq_smem_load_tile(bc_k + t_off1, lane, o_w0, o_w1, o_w2, o_f, self.spec)
                                        a_frag = cute.make_rmem_tensor((m_quads, 4), Uint32)
                                        for mb in cutlass.range_constexpr(m_quads):
                                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(cur_ap, mb * 2048)
                                            a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3] = a0, a1, a2, a3
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                                a0, a1, a2, a3, b0, b1,
                                            )
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                                a0, a1, a2, a3, b2, b3,
                                            )
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = e0, e1, e2, e3
                                        if cutlass.const_expr(k16 == 3):
                                            _mbar_arrive_release_tma(bar_empty + slot * Int32(8))
                                        b0, b1, b2, b3 = fitq_words_decode_bf16(
                                            nw0, nw1, nw2, nf, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                                        )
                                        for mb in cutlass.range_constexpr(m_quads):
                                            a0, a1, a2, a3 = a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3]
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 2, 0], acc[mb, 2, 1], acc[mb, 2, 2], acc[mb, 2, 3],
                                                a0, a1, a2, a3, b0, b1,
                                            )
                                            acc[mb, 2, 0], acc[mb, 2, 1], acc[mb, 2, 2], acc[mb, 2, 3] = d0, d1, d2, d3
                                            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 3, 0], acc[mb, 3, 1], acc[mb, 3, 2], acc[mb, 3, 3],
                                                a0, a1, a2, a3, b2, b3,
                                            )
                                            acc[mb, 3, 0], acc[mb, 3, 1], acc[mb, 3, 2], acc[mb, 3, 3] = e0, e1, e2, e3
                                    c_step += Int32(1)
                                scale = _side_value(scales_ptr, kb)
                                for mb in cutlass.range_constexpr(m_quads):
                                    for n8 in cutlass.range_constexpr(4):
                                        for v in cutlass.range_constexpr(4):
                                            grand[mb, n8, v] = fma_rn_f32(acc[mb, n8, v], scale, grand[mb, n8, v])
                                kb += Int32(1)
                    else:
                        if cutlass.const_expr(to_partial):
                            split_idx = c_task // eff_tiles
                            tile_id = c_task - split_idx * eff_tiles
                            n_sp_lo = split_idx
                            n_sp_hi = split_idx + Int32(1)
                        else:
                            split_idx = Int32(0)
                            tile_id = c_task
                            n_sp_lo = Int32(0)
                            n_sp_hi = Int32(self.splits)
                            grand.fill(Float32(0.0))

                        sp = n_sp_lo
                        while sp < n_sp_hi:
                            split_tot.fill(Float32(0.0))
                            kb_lo = sp * Int32(8)
                            kb_hi = min(kb_lo + Int32(8), num_kb)
                            kb = kb_lo
                            while kb < kb_hi:
                                acc.fill(Float32(0.0))
                                for sub in cutlass.range_constexpr(2):
                                    slot = (c_step & Int32(1)) if cutlass.const_expr(stages == 2) else (c_step % Int32(stages))
                                    par = ((c_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((c_step // Int32(stages)) & Int32(1))
                                    _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                                    _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)
                                    a_base = ring + slot * Int32(stage_b)
                                    bc = a_base + Int32(a_bytes)
                                    ap0 = a_base + cons_a_k0
                                    for k16 in cutlass.range_constexpr(4):
                                        cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (ap0 ^ Int32(k16 * 32))
                                        bc_k = bc + Int32(k16 * self.k16_stride)
                                        w0, w1, w2, f = fitq_smem_load_tile(bc_k + t_off0, lane, o_w0, o_w1, o_w2, o_f, self.spec)
                                        b0, b1, b2, b3 = fitq_words_decode_bf16(
                                            w0, w1, w2, f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                                        )
                                        nw0, nw1, nw2, nf = fitq_smem_load_tile(bc_k + t_off1, lane, o_w0, o_w1, o_w2, o_f, self.spec)
                                        a_frag = cute.make_rmem_tensor((m_quads, 4), Uint32)
                                        for mb in cutlass.range_constexpr(m_quads):
                                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(cur_ap, mb * 2048)
                                            a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3] = a0, a1, a2, a3
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                                a0, a1, a2, a3, b0, b1,
                                            )
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                                a0, a1, a2, a3, b2, b3,
                                            )
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = e0, e1, e2, e3
                                        if cutlass.const_expr(k16 == 3):
                                            _mbar_arrive_release_tma(bar_empty + slot * Int32(8))
                                        b0, b1, b2, b3 = fitq_words_decode_bf16(
                                            nw0, nw1, nw2, nf, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                                        )
                                        for mb in cutlass.range_constexpr(m_quads):
                                            a0, a1, a2, a3 = a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3]
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 2, 0], acc[mb, 2, 1], acc[mb, 2, 2], acc[mb, 2, 3],
                                                a0, a1, a2, a3, b0, b1,
                                            )
                                            acc[mb, 2, 0], acc[mb, 2, 1], acc[mb, 2, 2], acc[mb, 2, 3] = d0, d1, d2, d3
                                            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 3, 0], acc[mb, 3, 1], acc[mb, 3, 2], acc[mb, 3, 3],
                                                a0, a1, a2, a3, b2, b3,
                                            )
                                            acc[mb, 3, 0], acc[mb, 3, 1], acc[mb, 3, 2], acc[mb, 3, 3] = e0, e1, e2, e3
                                    c_step += Int32(1)
                                scale = _side_value(scales_ptr, kb)
                                for mb in cutlass.range_constexpr(m_quads):
                                    for n8 in cutlass.range_constexpr(4):
                                        for v in cutlass.range_constexpr(4):
                                            split_tot[mb, n8, v] = fma_rn_f32(acc[mb, n8, v], scale, split_tot[mb, n8, v])
                                kb += Int32(1)
                            if cutlass.const_expr(not to_partial):
                                for mb in cutlass.range_constexpr(m_quads):
                                    for n8 in cutlass.range_constexpr(4):
                                        for v in cutlass.range_constexpr(4):
                                            grand[mb, n8, v] = add_rn_f32(grand[mb, n8, v], split_tot[mb, n8, v])
                            sp += Int32(1)

                    m0, nb128 = self._tma64_tile_coords(
                        tile_id, eff_m_blocks, n128, eff_sw, prefix_big, big_m_blocks, bm, big_ratio,
                    )
                    col_base = nb128 * Int32(128) + cw * Int32(32) + (lane & Int32(3)) * Int32(2)
                    row_lane = lane >> Int32(2)
                    if cutlass.const_expr(to_partial):
                        for mb in cutlass.range_constexpr(m_quads):
                            row0 = m0 + Int32(mb * 16) + row_lane
                            row1 = row0 + Int32(8)
                            if row0 < live_r:
                                p0 = dst_ptr + ((row0.to(Int64) * Int64(self.splits) + split_idx.to(Int64)) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                                for n8 in cutlass.range_constexpr(4):
                                    _st_global_v2_f32_offset(p0, n8 * 32, split_tot[mb, n8, 0], split_tot[mb, n8, 1])
                            if row1 < live_r:
                                p1 = dst_ptr + ((row1.to(Int64) * Int64(self.splits) + split_idx.to(Int64)) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                                for n8 in cutlass.range_constexpr(4):
                                    _st_global_v2_f32_offset(p1, n8 * 32, split_tot[mb, n8, 2], split_tot[mb, n8, 3])
                    else:
                        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                        unit = u32_as_f32(Uint32(self.output_unit_bits))
                        sc = cute.make_rmem_tensor((4, 2), Float32)
                        for n8 in cutlass.range_constexpr(4):
                            rs0, rs1 = load_srow_pair(srow_ptr, col_base + Int32(n8 * 8), self.fitq_srow_bytes)
                            sc[n8, 0], sc[n8, 1] = (rs0, rs1) if cutlass.const_expr(self.spec.plain8) else (rs0 * unit, rs1 * unit)
                        out_col = dst_ptr + col_base.to(Int64) * Int64(4)
                        for mb in cutlass.range_constexpr(m_quads):
                            row0 = m0 + Int32(mb * 16) + row_lane
                            row1 = row0 + Int32(8)
                            if row0 < live_r:
                                o0 = out_col + row0.to(Int64) * Int64(self.n * 4)
                                for n8 in cutlass.range_constexpr(4):
                                    _st_global_cs_v2_f32_offset(o0, n8 * 32, grand[mb, n8, 0] * sc[n8, 0], grand[mb, n8, 1] * sc[n8, 1])
                            if row1 < live_r:
                                o1 = out_col + row1.to(Int64) * Int64(self.n * 4)
                                for n8 in cutlass.range_constexpr(4):
                                    _st_global_cs_v2_f32_offset(o1, n8 * 32, grand[mb, n8, 2] * sc[n8, 0], grand[mb, n8, 3] * sc[n8, 1])
                    c_task += step

    # ------------------------------------------------------------------ #
    # D. Flagship Prefill A16: BM={128,192}, BN=128, BK=64 TMA-B (3-4 stages!)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def prefill_ws_a16(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32, m_tiles: Int32, task_limit: Int32, swizzle_cfg: Int32,
        bm: cutlass.Constexpr,
    ):
        """Parameterized SM120 TMA-B {128,192}x128x64 A16 prefill (4/3 stages, zero-bubble decode, 0 spills!)."""
        if rows > Int32(0):
            stages = _A16_P192_STAGES if bm == 192 else _A16_P128_STAGES
            a_bytes = _A16_P192_A_BYTES if bm == 192 else _A16_P128_A_BYTES
            half_b = self.p192_half_b if bm == 192 else self.p128_half_b
            stage_b = self.p192_stage if bm == 192 else self.p128_stage
            bar_off = self.p192_bar if bm == 192 else self.p128_bar
            smem_bytes = self.p192_smem if bm == 192 else self.p128_smem
            m_blocks = bm // 16  # 12 (BM=192) or 8 (BM=128)
            b_trig = 4 if bm == 192 else 3

            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(_storage_bytes(smem_bytes))
            ring = shared_ptr_to_u32(storage.buf.data_ptr())
            bar_a_full = ring + Int32(bar_off)
            bar_b_full = bar_a_full + Int32(8 * stages)
            bar_empty = bar_b_full + Int32(8 * stages)

            tid = Int32(cute.arch.thread_idx()[0])
            step = Int32(cute.arch.grid_dim()[0])
            if tid == Int32(0):
                for s in cutlass.range_constexpr(stages):
                    _mbar_init(bar_a_full + Int32(8 * s), Int32(_A16_P192_PROD_THREADS))
                    _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                    _mbar_init(bar_empty + Int32(8 * s), Int32(_A16_P192_CONS_THREADS))
                _fence_mbar_init()
            cute.arch.sync_threads()

            n128 = Int32(self.n // 128)
            num_kb = Int32(self.k // 128)
            if tid >= Int32(_A16_P192_CONS_THREADS):
                cute.arch.warpgroup_reg_dealloc(_A16_P192_PROD_REGS)
                x_ptr = inputs[rotation_id]
                payload_ptr = payload.iterator.toint()
                ptid = tid - Int32(_A16_P192_CONS_THREADS)
                r_p = ptid >> Int32(3)   # 0..15
                c_p = ptid & Int32(7)    # 0..7
                smem_a_local = ring + r_p * Int32(128) + (c_p ^ (r_p & Int32(7))) * Int32(16)
                row_bytes = Int64(self.k * 2)
                unit_byte_stride = (
                    Int64(64 * self.tile_bytes)
                    if cutlass.const_expr(self.input_units)
                    else Int64((self.k // 16 * 8) * self.tile_bytes)
                )
                kb_byte_stride = (
                    Int64((self.n // 16 * 8) * self.tile_bytes)
                    if cutlass.const_expr(self.input_units)
                    else Int64(64 * self.tile_bytes)
                )
                r_max = rows - Int32(1)
                c_off = (c_p * Int32(16)).to(Int64)
                p_task = Int32(cute.arch.block_idx()[0])
                p_step = Int32(0)
                while p_task < task_limit:
                    m_block, nb128 = _swizzle_tile(p_task, m_tiles, n128, swizzle_cfg)
                    m_row0 = m_block * Int32(bm) + r_p
                    w_base = payload_ptr + nb128.to(Int64) * unit_byte_stride
                    kb = Int32(0)
                    while kb < num_kb:
                        kb_off = kb.to(Int64) * Int64(256) + c_off
                        for sub in cutlass.range_constexpr(2):
                            slot = (p_step & Int32(3)) if cutlass.const_expr(stages == 4) else (p_step % Int32(stages))
                            par = (((p_step >> Int32(2)) & Int32(1)) if cutlass.const_expr(stages == 4) else ((p_step // Int32(stages)) & Int32(1))) ^ Int32(1)
                            _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                            s_off = slot * Int32(stage_b)

                            if ptid == Int32(0):
                                bar_b = bar_b_full + slot * Int32(8)
                                _mbar_arrive_expect_tx(bar_b, Int32(half_b))
                                cp_async_bulk_g2s_mbar(
                                    ring + s_off + Int32(a_bytes),
                                    w_base + Int64(sub * half_b),
                                    Int32(half_b),
                                    bar_b,
                                )

                            for g64 in cutlass.range(bm // 64, unroll=1):
                                base_r = m_row0 + g64 * Int32(64)
                                xa0 = x_ptr + min(base_r, r_max).to(Int64) * row_bytes + kb_off
                                xa1 = x_ptr + min(base_r + Int32(16), r_max).to(Int64) * row_bytes + kb_off
                                xa2 = x_ptr + min(base_r + Int32(32), r_max).to(Int64) * row_bytes + kb_off
                                xa3 = x_ptr + min(base_r + Int32(48), r_max).to(Int64) * row_bytes + kb_off
                                sz0 = (base_r < rows).to(Int32) * Int32(16)
                                sz1 = ((base_r + Int32(16)) < rows).to(Int32) * Int32(16)
                                sz2 = ((base_r + Int32(32)) < rows).to(Int32) * Int32(16)
                                sz3 = ((base_r + Int32(48)) < rows).to(Int32) * Int32(16)
                                _cp_async4_x4_nocommit(
                                    smem_a_local + s_off + g64 * Int32(8192), 0,
                                    xa0, xa1, xa2, xa3, sub * 128, sz0, sz1, sz2, sz3,
                                )
                            _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                            p_step += Int32(1)
                        w_base = w_base + kb_byte_stride
                        kb += Int32(1)
                    p_task += step
            else:
                cute.arch.warpgroup_reg_alloc(_A16_P192_CONS_REGS)
                scales_ptr = scales.iterator.toint()
                payload_ptr = payload.iterator.toint()
                output_ptr = output.iterator.toint()
                lane = tid & Int32(31)
                cw = tid >> Int32(5)  # 0..7 -> disjoint N16 column inside BN=128
                lrow = lane & Int32(15)
                lhalf = lane >> Int32(4)
                row_lane = lane >> Int32(2)
                cons_a_k0 = lrow * Int32(128) + (lhalf ^ (lrow & Int32(7))) * Int32(16)
                t_off = cw * Int32(self.tile_bytes)
                (
                    o_w0, o_w1, o_w2, o_f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1,
                ) = fitq_smem_lane_setup(lane, self.spec)

                sc_ok = Int32(1)
                kb_chk = lane
                while kb_chk < num_kb:
                    if _side_value(scales_ptr, kb_chk) != Float32(1.0):
                        sc_ok = Int32(0)
                    kb_chk += Int32(32)
                all_scales_one = _vote_all_sync(sc_ok)

                total = cute.make_rmem_tensor((m_blocks, 2, 4), Float32)
                c_task = Int32(cute.arch.block_idx()[0])
                c_step = Int32(0)
                num_stages = num_kb * Int32(2)

                while c_task < task_limit:
                    if all_scales_one != Int32(0):
                        total.fill(Float32(0.0))
                        sl0 = (c_step & Int32(3)) if cutlass.const_expr(stages == 4) else (c_step % Int32(stages))
                        par0 = ((c_step >> Int32(2)) & Int32(1)) if cutlass.const_expr(stages == 4) else ((c_step // Int32(stages)) & Int32(1))
                        _mbar_wait_ticks(bar_b_full + sl0 * Int32(8), par0)
                        bc0 = ring + sl0 * Int32(stage_b) + Int32(a_bytes) + t_off
                        w0, w1, w2, f = fitq_smem_load_tile(bc0, lane, o_w0, o_w1, o_w2, o_f, self.spec)
                        b0, b1, b2, b3 = fitq_words_decode_bf16(
                            w0, w1, w2, f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                        )

                        st = Int32(0)
                        while st < num_stages:
                            slot = (c_step & Int32(3)) if cutlass.const_expr(stages == 4) else (c_step % Int32(stages))
                            par = ((c_step >> Int32(2)) & Int32(1)) if cutlass.const_expr(stages == 4) else ((c_step // Int32(stages)) & Int32(1))
                            _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)
                            a_base = ring + slot * Int32(stage_b)
                            bc = a_base + Int32(a_bytes) + t_off
                            ap0 = a_base + cons_a_k0
                            has_next = (st + Int32(1)) < num_stages

                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, 0)
                            for k16 in cutlass.range_constexpr(4):
                                cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (ap0 ^ Int32(k16 * 32))
                                nxt_ap = ap0 ^ Int32((k16 + 1) * 32) if cutlass.const_expr(k16 < 3) else ap0
                                nb0 = nb1 = nb2 = nb3 = Uint32(0)

                                for mb in cutlass.range_constexpr(m_blocks):
                                    if cutlass.const_expr(mb < m_blocks - 1):
                                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cur_ap, (mb + 1) * 2048)
                                    elif cutlass.const_expr(k16 < 3):
                                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(nxt_ap, 0)

                                    if cutlass.const_expr(mb == b_trig):
                                        if cutlass.const_expr(k16 < 3):
                                            nw0, nw1, nw2, nf = fitq_smem_load_tile(
                                                bc + Int32((k16 + 1) * self.k16_stride),
                                                lane, o_w0, o_w1, o_w2, o_f, self.spec,
                                            )
                                            nb0, nb1, nb2, nb3 = fitq_words_decode_bf16(
                                                nw0, nw1, nw2, nf, sh0, sh1, cross_i, fsh,
                                                k0_0, k1_0, k0_1, k1_1, self.spec,
                                            )
                                        elif has_next:
                                            n_step = c_step + Int32(1)
                                            n_sl = (n_step & Int32(3)) if cutlass.const_expr(stages == 4) else (n_step % Int32(stages))
                                            n_par = ((n_step >> Int32(2)) & Int32(1)) if cutlass.const_expr(stages == 4) else ((n_step // Int32(stages)) & Int32(1))
                                            _mbar_wait_ticks(bar_b_full + n_sl * Int32(8), n_par)
                                            bc_nxt = ring + n_sl * Int32(stage_b) + Int32(a_bytes) + t_off
                                            nw0, nw1, nw2, nf = fitq_smem_load_tile(
                                                bc_nxt, lane, o_w0, o_w1, o_w2, o_f, self.spec,
                                            )
                                            nb0, nb1, nb2, nb3 = fitq_words_decode_bf16(
                                                nw0, nw1, nw2, nf, sh0, sh1, cross_i, fsh,
                                                k0_0, k1_0, k0_1, k1_1, self.spec,
                                            )

                                    if cutlass.const_expr(mb == m_blocks - 1 and k16 == 3):
                                        _mbar_arrive_release_tma(bar_empty + slot * Int32(8))
                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                        total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                        a0, a1, a2, a3, b0, b1,
                                    )
                                    total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                                    e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                        total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                        a0, a1, a2, a3, b2, b3,
                                    )
                                    total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = e0, e1, e2, e3

                                    if cutlass.const_expr(mb < m_blocks - 1 or k16 < 3):
                                        a0, a1, a2, a3 = na0, na1, na2, na3
                                b0, b1, b2, b3 = nb0, nb1, nb2, nb3
                            c_step += Int32(1)
                            st += Int32(1)
                    else:
                        eb_m, eb_nb = _swizzle_tile(c_task, m_tiles, n128, swizzle_cfg)
                        eb_col = eb_nb * Int32(128) + cw * Int32(16) + (lane & Int32(3)) * Int32(2)
                        eb_row = eb_m * Int32(bm) + row_lane
                        eb_out = output_ptr + eb_col.to(Int64) * Int64(4)
                        kb = Int32(0)
                        while kb < num_kb:
                            total.fill(Float32(0.0))
                            for sub in cutlass.range_constexpr(2):
                                slot = (c_step & Int32(3)) if cutlass.const_expr(stages == 4) else (c_step % Int32(stages))
                                par = ((c_step >> Int32(2)) & Int32(1)) if cutlass.const_expr(stages == 4) else ((c_step // Int32(stages)) & Int32(1))
                                _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                                _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)
                                a_base = ring + slot * Int32(stage_b)
                                bc = a_base + Int32(a_bytes) + t_off
                                ap0 = a_base + cons_a_k0
                                for k16 in cutlass.range_constexpr(4):
                                    cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (ap0 ^ Int32(k16 * 32))
                                    w0, w1, w2, f = fitq_smem_load_tile(
                                        bc + Int32(k16 * self.k16_stride), lane, o_w0, o_w1, o_w2, o_f, self.spec,
                                    )
                                    b0, b1, b2, b3 = fitq_words_decode_bf16(
                                        w0, w1, w2, f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                                    )
                                    for mb in cutlass.range_constexpr(m_blocks):
                                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(cur_ap, mb * 2048)
                                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                            total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1,
                                        )
                                        total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                                        e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                            total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3,
                                        )
                                        total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = e0, e1, e2, e3
                                _mbar_arrive_release_tma(bar_empty + slot * Int32(8))
                                c_step += Int32(1)
                            sc_kb = _side_value(scales_ptr, kb)
                            for mb in cutlass.range_constexpr(m_blocks):
                                r0 = eb_row + Int32(mb * 16)
                                r1 = r0 + Int32(8)
                                if r0 < rows:
                                    o0 = eb_out + r0.to(Int64) * Int64(self.n * 4)
                                    if kb == Int32(0):
                                        _st_global_v2_f32_offset(o0, 0, total[mb, 0, 0] * sc_kb, total[mb, 0, 1] * sc_kb)
                                        _st_global_v2_f32_offset(o0, 32, total[mb, 1, 0] * sc_kb, total[mb, 1, 1] * sc_kb)
                                    else:
                                        p0, p1 = ld_global_v2_f32(o0)
                                        q0, q1 = ld_global_v2_f32(o0 + Int64(32))
                                        _st_global_v2_f32_offset(o0, 0, fma_rn_f32(total[mb, 0, 0], sc_kb, p0), fma_rn_f32(total[mb, 0, 1], sc_kb, p1))
                                        _st_global_v2_f32_offset(o0, 32, fma_rn_f32(total[mb, 1, 0], sc_kb, q0), fma_rn_f32(total[mb, 1, 1], sc_kb, q1))
                                if r1 < rows:
                                    o1 = eb_out + r1.to(Int64) * Int64(self.n * 4)
                                    if kb == Int32(0):
                                        _st_global_v2_f32_offset(o1, 0, total[mb, 0, 2] * sc_kb, total[mb, 0, 3] * sc_kb)
                                        _st_global_v2_f32_offset(o1, 32, total[mb, 1, 2] * sc_kb, total[mb, 1, 3] * sc_kb)
                                    else:
                                        p0, p1 = ld_global_v2_f32(o1)
                                        q0, q1 = ld_global_v2_f32(o1 + Int64(32))
                                        _st_global_v2_f32_offset(o1, 0, fma_rn_f32(total[mb, 0, 2], sc_kb, p0), fma_rn_f32(total[mb, 0, 3], sc_kb, p1))
                                        _st_global_v2_f32_offset(o1, 32, fma_rn_f32(total[mb, 1, 2], sc_kb, q0), fma_rn_f32(total[mb, 1, 3], sc_kb, q1))
                            kb += Int32(1)
                        for mb in cutlass.range_constexpr(m_blocks):
                            r0 = eb_row + Int32(mb * 16)
                            r1 = r0 + Int32(8)
                            if r0 < rows:
                                o0 = eb_out + r0.to(Int64) * Int64(self.n * 4)
                                total[mb, 0, 0], total[mb, 0, 1] = ld_global_v2_f32(o0)
                                total[mb, 1, 0], total[mb, 1, 1] = ld_global_v2_f32(o0 + Int64(32))
                            if r1 < rows:
                                o1 = eb_out + r1.to(Int64) * Int64(self.n * 4)
                                total[mb, 0, 2], total[mb, 0, 3] = ld_global_v2_f32(o1)
                                total[mb, 1, 2], total[mb, 1, 3] = ld_global_v2_f32(o1 + Int64(32))

                    # Fused FITQ FP32 srow * unit epilogue
                    m_block, nb128 = _swizzle_tile(c_task, m_tiles, n128, swizzle_cfg)
                    col_base = nb128 * Int32(128) + cw * Int32(16) + (lane & Int32(3)) * Int32(2)
                    row_base = m_block * Int32(bm) + row_lane
                    out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
                    srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                    unit = u32_as_f32(Uint32(self.output_unit_bits))
                    rs00, rs01 = load_srow_pair(srow_ptr, col_base, self.fitq_srow_bytes)
                    rs10, rs11 = load_srow_pair(srow_ptr, col_base + Int32(8), self.fitq_srow_bytes)
                    sc00, sc01 = (rs00, rs01) if cutlass.const_expr(self.spec.plain8) else (rs00 * unit, rs01 * unit)
                    sc10, sc11 = (rs10, rs11) if cutlass.const_expr(self.spec.plain8) else (rs10 * unit, rs11 * unit)
                    for mb in cutlass.range_constexpr(m_blocks):
                        row0 = row_base + Int32(mb * 16)
                        row1 = row0 + Int32(8)
                        if row0 < rows:
                            r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                            _st_global_cs_v2_f32_offset(r0_addr, 0, total[mb, 0, 0] * sc00, total[mb, 0, 1] * sc01)
                            _st_global_cs_v2_f32_offset(r0_addr, 32, total[mb, 1, 0] * sc10, total[mb, 1, 1] * sc11)
                        if row1 < rows:
                            r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                            _st_global_cs_v2_f32_offset(r1_addr, 0, total[mb, 0, 2] * sc00, total[mb, 0, 3] * sc01)
                            _st_global_cs_v2_f32_offset(r1_addr, 32, total[mb, 1, 2] * sc10, total[mb, 1, 3] * sc11)
                    c_task += step

    # ------------------------------------------------------------------ #
    # F. Unified SM120 A16 Dispatch (Live 1..128, Exact 1..128, Prefill)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _swizzle_prefill(self, m_tiles: Int32) -> Int32:
        cfg = min(m_tiles, Int32(8))
        if cutlass.const_expr(self.n >= 2048):
            if m_tiles >= Int32(8):
                cfg = Int32(0) - min(Int32(self.n // 128), Int32(8))
        return cfg

    @cute.jit
    def _launch_tma_small(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
        m_blocks: Int32, swizzle_cfg: Int32, total_tiles: Int32,
        prefix_big: Int32, big_m_blocks: Int32,
        bm: cutlass.Constexpr, to_partial: cutlass.Constexpr, big_ratio: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        sms = max(Int32(1), cta_limit // Int32(4))
        grid_tasks = total_tiles * Int32(self.splits) if cutlass.const_expr(to_partial) else total_tiles
        self.tma_a16_small(
            inputs, payload, scales, partial, output, rows, rotation_id,
            m_blocks, swizzle_cfg, total_tiles, prefix_big, big_m_blocks,
            bm, to_partial, big_ratio, live_rows_ptr,
        ).launch(
            grid=(min(grid_tasks, min(sms * Int32(2), cta_limit)), 1, 1),
            block=(_A16_P64_CONS_THREADS + _A16_P64_PROD_THREADS, 1, 1),
            min_blocks_per_mp=2, stream=stream,
        )
        if cutlass.const_expr(to_partial):
            self._launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)

    @cute.jit
    def _dispatch_decode_128(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        n128 = Int32(self.n // 128)
        b_sub = self._decode_n16_bsub()
        warps = self.splits * b_sub
        n16 = self.n // 16
        blocks_per_sub = 8 // b_sub
        stride = 1 if b_sub == 1 else (1 + 8 - blocks_per_sub)
        m32_smem_ok = (self.splits * stride * 2048) <= 49152
        m16_smem_ok = (self.splits * stride * 1024) <= 49152
        m8_smem_ok = (self.splits * stride * 512) <= 49152
        if rows <= Int32(8):
            if cutlass.const_expr(m8_smem_ok and n16 >= 128 and warps <= 16):
                min_bmp = 4 if warps <= 4 else (2 if warps <= 8 else 1)
                self.decode_n16_fused(
                    inputs, payload, scales, output, rows, rotation_id, 0, b_sub, live_rows_ptr,
                ).launch(
                    grid=(min(Int32(n16), cta_limit), 1, 1), block=(32 * warps, 1, 1),
                    min_blocks_per_mp=min_bmp, stream=stream,
                )
            else:
                unfused_bsub = 2 if self.splits <= 8 else 1
                tiles = Int32(n16 * self.splits)
                self.decode_n16_unfused(
                    inputs, payload, scales, partial, rows, rotation_id, 0, unfused_bsub, live_rows_ptr,
                ).launch(
                    grid=(min(tiles, cta_limit), 1, 1), block=(32 * unfused_bsub, 1, 1),
                    min_blocks_per_mp=2 if unfused_bsub == 2 else 4, stream=stream,
                )
                self._launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)
        elif rows <= Int32(16):
            if cutlass.const_expr(live_rows_ptr is None and self.splits >= 8):
                # Long-K (e.g. glmf-o K=8192): SMEM-staged TMA-B 32x128 beats direct-global N16 at M=16.
                self._launch_tma_small(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    Int32(1), Int32(1), n128, Int32(0), Int32(0), 32, True, 0, None,
                )
            elif cutlass.const_expr(m16_smem_ok and n16 >= 128 and warps <= 16):
                min_bmp = 4 if warps <= 4 else (2 if warps <= 8 else 1)
                self.decode_n16_fused(
                    inputs, payload, scales, output, rows, rotation_id, 1, b_sub, live_rows_ptr,
                ).launch(
                    grid=(min(Int32(n16), cta_limit), 1, 1), block=(32 * warps, 1, 1),
                    min_blocks_per_mp=min_bmp, stream=stream,
                )
            else:
                use_sk = self.splits > 1 and (self.n // 128) < 188
                self._launch_tma_small(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    Int32(1), Int32(1), n128, Int32(0), Int32(0), 32, use_sk, 0, live_rows_ptr,
                )
        elif rows <= Int32(32):
            if cutlass.const_expr(live_rows_ptr is not None and m32_smem_ok and n16 >= 256):
                # Bucket-32 live decode: 4-tile-prefetched single-launch fused N16 handles M=1..32!
                min_bmp = 3 if warps <= 4 else (2 if warps <= 8 else 1)
                self.decode_n16_fused(
                    inputs, payload, scales, output, rows, rotation_id, 2, b_sub, live_rows_ptr,
                ).launch(
                    grid=(min(Int32(n16), cta_limit), 1, 1), block=(32 * warps, 1, 1),
                    min_blocks_per_mp=min_bmp, stream=stream,
                )
            elif cutlass.const_expr(live_rows_ptr is not None and n16 <= 128 and self.splits >= 2):
                unfused_bsub = 2 if self.splits <= 8 else 1
                tiles = Int32(n16 * self.splits)
                self.decode_n16_unfused(
                    inputs, payload, scales, partial, rows, rotation_id, 2, unfused_bsub, live_rows_ptr,
                ).launch(
                    grid=(min(tiles, cta_limit), 1, 1), block=(32 * unfused_bsub, 1, 1),
                    min_blocks_per_mp=2 if unfused_bsub == 2 else 4, stream=stream,
                )
                self._launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)
            else:
                use_sk = self.splits > 1 and (self.n // 128) < 188
                self._launch_tma_small(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    Int32(1), Int32(1), n128, Int32(0), Int32(0), 32, use_sk, 0, live_rows_ptr,
                )
        elif cutlass.const_expr(self.max_rows > 32):
            if rows <= Int32(64):
                if cutlass.const_expr(self.splits == 1 or ((self.n // 128) <= 32 and self.splits <= 4)):
                    m32 = (rows + Int32(31)) // Int32(32)
                    use_sk = self.splits > 1
                    self._launch_tma_small(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                        m32, min(m32, Int32(4)), m32 * n128, Int32(0), Int32(0), 32, use_sk, 0, live_rows_ptr,
                    )
                else:
                    self._launch_tma_small(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                        Int32(1), Int32(1), n128, Int32(0), Int32(0), 64, True, 1, live_rows_ptr,
                    )
            elif cutlass.const_expr(self.max_rows > 64):
                if cutlass.const_expr((self.n // 128) >= 64 or self.splits == 1):
                    m32 = (rows + Int32(31)) // Int32(32)
                    self._launch_tma_small(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                        m32, min(m32, Int32(4)), m32 * n128, Int32(0), Int32(0), 32, False, 0, live_rows_ptr,
                    )
                elif cutlass.const_expr((self.n // 128) <= 16 and self.splits > 1):
                    m32 = (rows + Int32(31)) // Int32(32)
                    self._launch_tma_small(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                        m32, min(m32, Int32(4)), m32 * n128, Int32(0), Int32(0), 32, True, 0, live_rows_ptr,
                    )
                else:
                    m64 = (rows + Int32(63)) // Int32(64)
                    self._launch_tma_small(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                        m64, min(m64, Int32(4)), m64 * n128, Int32(0), Int32(0), 64, True, 1, live_rows_ptr,
                    )

    @cute.jit
    def _dispatch_prefill(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        sms = max(Int32(1), cta_limit // Int32(4))
        n128 = Int32(self.n // 128)
        m192 = (rows + Int32(191)) // Int32(192)
        m192_main = rows // Int32(192)
        m128 = (rows + Int32(127)) // Int32(128)
        m128_main = rows // Int32(128)
        m64 = (rows + Int32(63)) // Int32(64)
        tiles192 = m192 * n128
        tiles128 = m128 * n128
        tiles64 = m64 * n128

        if rows <= Int32(512):
            m32 = (rows + Int32(31)) // Int32(32)
            tiles32 = m32 * n128
            self._launch_tma_small(
                inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                m32, min(m32, Int32(8)), tiles32, Int32(0), Int32(0), 32, False, 0, None,
            )
        elif tiles128 < sms:
            self._launch_tma_small(
                inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                m64, min(m64, Int32(8)), tiles64, Int32(0), Int32(0), 64, False, 1, None,
            )
        elif m192_main * n128 >= sms * Int32(2):
            full_192 = m192_main * n128
            prefix_192 = (full_192 // sms) * sms
            rem_192 = full_192 - prefix_192
            tail_m64 = m64 - m192_main * Int32(3)
            need_64 = rem_192 * Int32(3) + tail_m64 * n128
            use_tail = prefix_192 > Int32(0) and need_64 > Int32(0) and need_64 <= sms * Int32(2)
            m_arg = m192_main if use_tail else m192
            t_arg = prefix_192 if use_tail else tiles192
            sw192 = self._swizzle_prefill(m_arg)
            self.prefill_ws_a16(
                inputs, payload, scales, output, rows, rotation_id, m_arg, t_arg, sw192, 192,
            ).launch(
                grid=(min(t_arg, min(sms, cta_limit)), 1, 1),
                block=(_A16_P192_CONS_THREADS + _A16_P192_PROD_THREADS, 1, 1),
                min_blocks_per_mp=1, stream=stream,
            )
            if use_tail:
                self._launch_tma_small(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    m64, sw192, need_64, prefix_192, m192_main, 64, False, 3, None,
                )
        else:
            full_128 = m128_main * n128
            prefix_128 = (full_128 // sms) * sms
            rem_128 = full_128 - prefix_128
            tail_m64 = m64 - m128_main * Int32(2)
            need_64 = rem_128 * Int32(2) + tail_m64 * n128
            use_tail = prefix_128 > Int32(0) and need_64 > Int32(0) and need_64 <= sms * Int32(2)
            m_arg = m128_main if use_tail else m128
            t_arg = prefix_128 if use_tail else tiles128
            sw128 = self._swizzle_prefill(m_arg)
            self.prefill_ws_a16(
                inputs, payload, scales, output, rows, rotation_id, m_arg, t_arg, sw128, 128,
            ).launch(
                grid=(min(t_arg, min(sms, cta_limit)), 1, 1),
                block=(_A16_P128_CONS_THREADS + _A16_P128_PROD_THREADS, 1, 1),
                min_blocks_per_mp=1, stream=stream,
            )
            if use_tail:
                self._launch_tma_small(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    m64, sw128, need_64, prefix_128, m128_main, 64, False, 2, None,
                )

    @cute.jit
    def __call__(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None or self.max_rows <= 128):
            self._dispatch_decode_128(
                inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr,
            )
        else:
            if rows <= Int32(128):
                self._dispatch_decode_128(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, None,
                )
            else:
                self._dispatch_prefill(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                )


# ---------------------------------------------------------------------------
# 6. Unified SM120 Dense FITQ A8 Engine (ALL 6 Codes: 4, 4.5, 5, 5.5, 6, 8)
# ---------------------------------------------------------------------------

class Sm120FitqDenseA8:
    """Unified SM120 TMA-B INT8 IMMA prefill engine for ALL FITQ 2.0 codes (incl. planar!)."""

    def __init__(self, parent):
        self.parent = parent
        self.k = int(parent.k)
        self.n = int(parent.n)
        self.fitq = str(parent.fitq)
        self.spec = fitq_dense_spec(self.fitq)
        self.row_bias = bool(self.spec.row_bias)
        self.wide_s8_x2 = (not self.spec.plain8) and (not self.spec.q4) and (self.spec.centre2 > 127)
        self.input_units = bool(parent.input_units)
        self.max_rows = int(parent.max_rows)
        self.sk_splits = int(parent.sk_splits)
        self.fitq_srow_bytes = int(parent.fitq_srow_bytes)
        self.tile_bytes = self.spec.tile_bytes
        self.k16_stride = 8 * self.tile_bytes
        self.row_scale_offset = int(parent.row_scale_offset)
        self.output_unit_bits = int(parent.output_unit_bits)
        self.aq_off = int(parent.aq_off)
        self.asc_off = int(parent.asc_off)
        self.bias_off = int(parent.bias_off)
        self.part_off = int(parent.part_off)

        self.p192_full_b, self.p192_stage, self.p192_bar, self.p192_smem = _a8_p192_layout(self.tile_bytes)
        (
            self.p128_full_b, self.p128_stage, self.p128_stages,
            self.p128_bar, self.p128_smem,
        ) = _a8_p128_layout(self.tile_bytes)
        (
            self.p64_half_b, self.p64_stage, self.p64_stages,
            self.p64_bar, self.p64_smem,
        ) = _a8_p64_layout(self.tile_bytes)

    # ------------------------------------------------------------------ #
    # A. L2-Hot High-Occupancy Quantizers (st.global.wb, all 6 codes!)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def quantize_a8_k128_sm120(
        self, inputs: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, rotation_id: Int32,
    ):
        """L2-hot dynamic per-(row, K128) quantizer supporting both non-bias (2D) & bias codes."""
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        hw = tid >> Int32(4)
        l16 = tid & Int32(15)
        odd = l16 & Int32(1)
        x_ptr = inputs[rotation_id]
        scales_ptr = scales.iterator.toint()
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        bias_ptr = sc_base + Int64(self.bias_off)
        num_kb = Int32(self.k // 128)

        if cutlass.const_expr(not self.row_bias):
            k_chunks = Int32((self.k // 128 + 7) // 8)
            total_tasks = rows * k_chunks
            while task < total_tasks:
                kc = task % k_chunks
                row = task // k_chunks
                kb = kc * Int32(8) + hw
                valid_kb = kb < num_kb
                x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
                aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
                f0 = f1 = f2 = f3 = f4 = f5 = f6 = f7 = Float32(0.0)
                if valid_kb:
                    v0, v1, v2, v3 = ld_global_nc_v4_u32(
                        x_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64) * Int64(2)
                    )
                    f0, f1 = _bf16x2_to_f32x2(v0)
                    f2, f3 = _bf16x2_to_f32x2(v1)
                    f4, f5 = _bf16x2_to_f32x2(v2)
                    f6, f7 = _bf16x2_to_f32x2(v3)
                amax = _fmax_abs_f32(Float32(0.0), f0)
                amax = _fmax_abs_f32(amax, f1)
                amax = _fmax_abs_f32(amax, f2)
                amax = _fmax_abs_f32(amax, f3)
                amax = _fmax_abs_f32(amax, f4)
                amax = _fmax_abs_f32(amax, f5)
                amax = _fmax_abs_f32(amax, f6)
                amax = _fmax_abs_f32(amax, f7)
                for si in cutlass.range_constexpr(4):
                    amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
                inv = Float32(0.0)
                if amax > Float32(0.0):
                    inv = Float32(127.0) / amax
                lo = f32x4_to_s8x4(f0, f1, f2, f3, inv)
                hi = f32x4_to_s8x4(f4, f5, f6, f7, inv)
                send = cutlass.select_(odd != Int32(0), lo, hi)
                recv = cute.arch.shuffle_sync_bfly(send, offset=1)
                p_a = cutlass.select_(odd != Int32(0), recv, lo)
                p_b = cutlass.select_(odd != Int32(0), hi, recv)
                w0 = prmt_b32(p_a, p_b, 0x5410)
                w1 = prmt_b32(p_a, p_b, 0x7632)
                if valid_kb:
                    _st_global_wb_v2_u32(aq_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64), w0, w1)
                    if l16 == Int32(0):
                        k_scale = _side_value(scales_ptr, kb)
                        a_sc = (amax * Float32(1.0 / 127.0)) * k_scale
                        if cutlass.const_expr(self.wide_s8_x2):
                            a_sc = a_sc * Float32(2.0)
                        st_global_f32(
                            asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                            a_sc,
                        )
                task += step
        else:
            # 256 threads/row (16 half-warps = 16 K128/iter -> 2 iters for K=4096) + SMEM bias reduce.
            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(_smem_f32_storage(16))
            sb = shared_ptr_to_u32(storage.smem.data_ptr())
            row = task
            while row < rows:
                bias_acc = Float32(0.0)
                x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
                aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
                for kb_iter in cutlass.range((self.k // 128 + 15) // 16, unroll=1):
                    kb = kb_iter * Int32(16) + hw
                    valid_kb = kb < num_kb
                    f0 = f1 = f2 = f3 = f4 = f5 = f6 = f7 = Float32(0.0)
                    if valid_kb:
                        v0, v1, v2, v3 = ld_global_nc_v4_u32(
                            x_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64) * Int64(2)
                        )
                        f0, f1 = _bf16x2_to_f32x2(v0)
                        f2, f3 = _bf16x2_to_f32x2(v1)
                        f4, f5 = _bf16x2_to_f32x2(v2)
                        f6, f7 = _bf16x2_to_f32x2(v3)
                    amax = _fmax_abs_f32(Float32(0.0), f0)
                    amax = _fmax_abs_f32(amax, f1)
                    amax = _fmax_abs_f32(amax, f2)
                    amax = _fmax_abs_f32(amax, f3)
                    amax = _fmax_abs_f32(amax, f4)
                    amax = _fmax_abs_f32(amax, f5)
                    amax = _fmax_abs_f32(amax, f6)
                    amax = _fmax_abs_f32(amax, f7)
                    for si in cutlass.range_constexpr(4):
                        amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
                    inv = Float32(0.0)
                    if amax > Float32(0.0):
                        inv = Float32(127.0) / amax
                    lo = f32x4_to_s8x4(f0, f1, f2, f3, inv)
                    hi = f32x4_to_s8x4(f4, f5, f6, f7, inv)
                    send = cutlass.select_(odd != Int32(0), lo, hi)
                    recv = cute.arch.shuffle_sync_bfly(send, offset=1)
                    p_a = cutlass.select_(odd != Int32(0), recv, lo)
                    p_b = cutlass.select_(odd != Int32(0), hi, recv)
                    w0 = prmt_b32(p_a, p_b, 0x5410)
                    w1 = prmt_b32(p_a, p_b, 0x7632)
                    if valid_kb:
                        _st_global_wb_v2_u32(aq_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64), w0, w1)
                    s_sum = _dp4a_s8_ones(lo, _dp4a_s8_ones(hi, Int32(0)))
                    for si in cutlass.range_constexpr(4):
                        s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
                    if valid_kb and l16 == Int32(0):
                        k_scale = _side_value(scales_ptr, kb)
                        a_scale = (amax * Float32(1.0 / 127.0)) * k_scale
                        st_global_f32(
                            asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                            a_scale * Float32(2.0),
                        )
                        bias_acc = bias_acc - Float32(s_sum) * a_scale
                if l16 == Int32(0):
                    st_shared_f32(sb + hw * Int32(4), bias_acc)
                cute.arch.sync_threads()
                if tid < Int32(32):
                    b_val = Float32(0.0)
                    if tid < Int32(16):
                        b_val = _ld_shared_f32_nc(sb + tid * Int32(4))
                    for si in cutlass.range_constexpr(4):
                        b_val = b_val + cute.arch.shuffle_sync_bfly(b_val, offset=1 << si)
                    if tid == Int32(0):
                        st_global_f32(bias_ptr + row.to(Int64) * Int64(4), b_val)
                if row + step < rows:
                    cute.arch.sync_threads()
                row += step

    @cute.kernel
    def h128_quantize_a8_k128_sm120(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor, rows: Int32,
    ):
        """L2-hot fused H128 quantizer for all 6 FITQ codes (supports call_h128 / call_h128_ingress)."""
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        bias_ptr = sc_base + Int64(self.bias_off)
        num_kb = Int32(self.k // 128)

        if cutlass.const_expr(not self.row_bias):
            k_chunks = Int32((self.k // 128 + 3) // 4)
            total_tasks = rows * k_chunks
            while task < total_tasks:
                kc = task % k_chunks
                row = task // k_chunks
                kb = kc * Int32(4) + warp
                if kb < num_kb:
                    x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
                    aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
                    col = kb * Int32(128) + lane * Int32(4)
                    col_b2 = col.to(Int64) * Int64(2)
                    x01, x23 = ld_global_nc_v2_u32(x_row + col_b2)
                    s01, s23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                    f0, f1 = _bf16x2_to_f32x2(x01)
                    f2, f3 = _bf16x2_to_f32x2(x23)
                    s0, s1 = f16x2_to_f32x2(s01)
                    s2, s3 = f16x2_to_f32x2(s23)
                    h0, h1, h2, h3 = _w4a8_had128_quad(f0 * s0, f1 * s1, f2 * s2, f3 * s3, lane)
                    amax = _fmax_abs_f32(Float32(0.0), h0)
                    amax = _fmax_abs_f32(amax, h1)
                    amax = _fmax_abs_f32(amax, h2)
                    amax = _fmax_abs_f32(amax, h3)
                    for si in cutlass.range_constexpr(5):
                        amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
                    inv = Float32(0.0)
                    if amax > Float32(0.0):
                        inv = Float32(127.0) / amax
                    natural = f32x4_to_s8x4(h0, h1, h2, h3, inv)
                    lo_w = cute.arch.shuffle_sync(natural, src_lane)
                    hi_w = cute.arch.shuffle_sync(natural, src_lane + Int32(2))
                    packed = prmt_b32(lo_w, hi_w, 0x5410)
                    if odd != Int32(0):
                        packed = prmt_b32(lo_w, hi_w, 0x7632)
                    st_global_wb_u32(aq_row + col.to(Int64), packed)
                    if lane == Int32(0):
                        a_sc = amax * Float32(1.0 / 127.0)
                        if cutlass.const_expr(self.wide_s8_x2):
                            a_sc = a_sc * Float32(2.0)
                        st_global_f32(
                            asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                            a_sc,
                        )
                task += step
        else:
            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(_smem_f32_storage(8))
            sb = shared_ptr_to_u32(storage.smem.data_ptr())
            row = task
            while row < rows:
                bias_acc = Float32(0.0)
                x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
                aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
                kb = warp
                while kb < num_kb:
                    col = kb * Int32(128) + lane * Int32(4)
                    col_b2 = col.to(Int64) * Int64(2)
                    x01, x23 = ld_global_nc_v2_u32(x_row + col_b2)
                    s01, s23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                    f0, f1 = _bf16x2_to_f32x2(x01)
                    f2, f3 = _bf16x2_to_f32x2(x23)
                    s0, s1 = f16x2_to_f32x2(s01)
                    s2, s3 = f16x2_to_f32x2(s23)
                    h0, h1, h2, h3 = _w4a8_had128_quad(f0 * s0, f1 * s1, f2 * s2, f3 * s3, lane)
                    amax = _fmax_abs_f32(Float32(0.0), h0)
                    amax = _fmax_abs_f32(amax, h1)
                    amax = _fmax_abs_f32(amax, h2)
                    amax = _fmax_abs_f32(amax, h3)
                    for si in cutlass.range_constexpr(5):
                        amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
                    inv = Float32(0.0)
                    if amax > Float32(0.0):
                        inv = Float32(127.0) / amax
                    natural = f32x4_to_s8x4(h0, h1, h2, h3, inv)
                    lo_w = cute.arch.shuffle_sync(natural, src_lane)
                    hi_w = cute.arch.shuffle_sync(natural, src_lane + Int32(2))
                    packed = prmt_b32(lo_w, hi_w, 0x5410)
                    if odd != Int32(0):
                        packed = prmt_b32(lo_w, hi_w, 0x7632)
                    st_global_wb_u32(aq_row + col.to(Int64), packed)
                    s_sum = _dp4a_s8_ones(natural, Int32(0))
                    for si in cutlass.range_constexpr(5):
                        s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
                    if lane == Int32(0):
                        a_scale = amax * Float32(1.0 / 127.0)
                        st_global_f32(
                            asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                            a_scale * Float32(2.0),
                        )
                        bias_acc = bias_acc - Float32(s_sum) * a_scale
                    kb += Int32(8)
                if lane == Int32(0):
                    st_shared_f32(sb + warp * Int32(4), bias_acc)
                cute.arch.sync_threads()
                if tid < Int32(32):
                    b_val = Float32(0.0)
                    if tid < Int32(8):
                        b_val = _ld_shared_f32_nc(sb + tid * Int32(4))
                    for si in cutlass.range_constexpr(3):
                        b_val = b_val + cute.arch.shuffle_sync_bfly(b_val, offset=1 << si)
                    if tid == Int32(0):
                        st_global_f32(bias_ptr + row.to(Int64) * Int64(4), b_val)
                if row + step < rows:
                    cute.arch.sync_threads()
                row += step

    # ------------------------------------------------------------------ #
    # B. Flagship A8 TMA-B BM={128,192} x BN=128 x BK=128 (1x8 warps)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def prefill_ws_a8(
        self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, m_tiles: Int32, task_limit: Int32, swizzle_cfg: Int32,
        bm: cutlass.Constexpr,
    ):
        """Parameterized SM120 TMA-B A8 (BM=192 or BM=128, BN=128, BK=128, 8-reg iacc, 0 spills)."""
        if rows > Int32(0):
            stages = _A8_P192_STAGES if bm == 192 else self.p128_stages
            a_half = _A8_P192_A_HALF if bm == 192 else _A8_P128_A_HALF
            a_bytes = _A8_P192_A_BYTES if bm == 192 else _A8_P128_A_BYTES
            b_in_st = _A8_P192_B_IN_STAGE if bm == 192 else _A8_P128_B_IN_STAGE
            full_b = self.p192_full_b if bm == 192 else self.p128_full_b
            stage_b = self.p192_stage if bm == 192 else self.p128_stage
            bar_off = self.p192_bar if bm == 192 else self.p128_bar
            smem_bytes = self.p192_smem if bm == 192 else self.p128_smem
            m_blocks = bm // 16  # 12 (BM=192) or 8 (BM=128)

            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(_storage_bytes(smem_bytes))
            ring = shared_ptr_to_u32(storage.buf.data_ptr())
            bar_a_full = ring + Int32(bar_off)
            bar_b_full = bar_a_full + Int32(8 * stages)
            bar_empty = bar_b_full + Int32(8 * stages)

            tid = Int32(cute.arch.thread_idx()[0])
            step = Int32(cute.arch.grid_dim()[0])
            if tid == Int32(0):
                for s in cutlass.range_constexpr(stages):
                    _mbar_init(bar_a_full + Int32(8 * s), Int32(_A8_WS_PROD_THREADS))
                    _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                    _mbar_init(bar_empty + Int32(8 * s), Int32(_A8_WS_CONS_THREADS))
                _fence_mbar_init()
            cute.arch.sync_threads()

            n128 = Int32(self.n // 128)
            num_kb = Int32(self.k // 128)
            if tid >= Int32(_A8_WS_CONS_THREADS):
                cute.arch.warpgroup_reg_dealloc(_A8_WS_PROD_REGS)
                sc_base = scratch.iterator.toint()
                aq_ptr = sc_base + Int64(self.aq_off)
                asc_ptr = sc_base + Int64(self.asc_off)
                payload_ptr = payload.iterator.toint()
                ptid = tid - Int32(_A8_WS_CONS_THREADS)
                r_p = ptid >> Int32(2)   # 0..31
                c_p = ptid & Int32(3)    # 0..3 (4 chunks x 16B = 64B = K64 int8)
                smem_a_local = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
                k_i64 = Int64(self.k)
                rows_i64 = rows.to(Int64)
                r_max = rows - Int32(1)
                c_off = (c_p * Int32(16)).to(Int64)
                unit_byte_stride = (
                    Int64(64 * self.tile_bytes)
                    if cutlass.const_expr(self.input_units)
                    else Int64((self.k // 16 * 8) * self.tile_bytes)
                )
                kb_byte_stride = (
                    Int64((self.n // 16 * 8) * self.tile_bytes)
                    if cutlass.const_expr(self.input_units)
                    else Int64(64 * self.tile_bytes)
                )
                p_task = Int32(cute.arch.block_idx()[0])
                p_step = Int32(0)
                while p_task < task_limit:
                    m_block, nb128 = _swizzle_tile(p_task, m_tiles, n128, swizzle_cfg)
                    m_row0 = m_block * Int32(bm) + r_p
                    asc_r0 = m_block * Int32(bm) + ptid
                    w_base = payload_ptr + nb128.to(Int64) * unit_byte_stride
                    kb = Int32(0)
                    while kb < num_kb:
                        slot = (p_step & Int32(1)) if cutlass.const_expr(stages == 2) else (p_step % Int32(stages))
                        par = (((p_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((p_step // Int32(stages)) & Int32(1))) ^ Int32(1)
                        _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                        s_off = slot * Int32(stage_b)

                        if ptid == Int32(0):
                            bar_b = bar_b_full + slot * Int32(8)
                            _mbar_arrive_expect_tx(bar_b, Int32(full_b))
                            cp_async_bulk_g2s_mbar(
                                ring + s_off + Int32(b_in_st),
                                w_base,
                                Int32(full_b),
                                bar_b,
                            )

                        kb_off = kb.to(Int64) * Int64(128) + c_off
                        for g64 in cutlass.range(bm // 64, unroll=1):
                            base_r = m_row0 + g64 * Int32(64)
                            xa0 = aq_ptr + min(base_r, r_max).to(Int64) * k_i64 + kb_off
                            xa1 = aq_ptr + min(base_r + Int32(32), r_max).to(Int64) * k_i64 + kb_off
                            sz0 = (base_r < rows).to(Int32) * Int32(16)
                            sz1 = ((base_r + Int32(32)) < rows).to(Int32) * Int32(16)
                            _cp_async4_x2_nocommit(
                                smem_a_local + s_off + g64 * Int32(4096), 0,
                                xa0, xa1, 0, sz0, sz1,
                            )
                            _cp_async4_x2_nocommit(
                                smem_a_local + s_off + Int32(a_half) + g64 * Int32(4096), 0,
                                xa0, xa1, 64, sz0, sz1,
                            )

                        asc_kb = asc_ptr + kb.to(Int64) * rows_i64 * Int64(4)
                        cp_async4_b4_pred_nocommit(
                            ring + s_off + Int32(a_bytes) + ptid * Int32(4),
                            asc_kb + min(asc_r0, r_max).to(Int64) * Int64(4),
                            (asc_r0 < rows).to(Int32) * Int32(4),
                        )
                        if cutlass.const_expr(bm == 192):
                            if ptid < Int32(64):
                                asc_r1 = asc_r0 + Int32(128)
                                cp_async4_b4_pred_nocommit(
                                    ring + s_off + Int32(a_bytes + 512) + ptid * Int32(4),
                                    asc_kb + min(asc_r1, r_max).to(Int64) * Int64(4),
                                    (asc_r1 < rows).to(Int32) * Int32(4),
                                )
                        _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                        p_step += Int32(1)
                        w_base = w_base + kb_byte_stride
                        kb += Int32(1)
                    p_task += step
            else:
                cute.arch.warpgroup_reg_alloc(_A8_WS_CONS_REGS)
                lane = tid & Int32(31)
                cw = tid >> Int32(5)
                lrow = lane & Int32(15)
                lchunk = lane >> Int32(4)
                row_lane = lane >> Int32(2)
                cons_a_off0 = lrow * Int32(64) + (lchunk ^ ((lrow >> Int32(1)) & Int32(3))) * Int32(16)
                cons_a_off1 = cons_a_off0 ^ Int32(32)
                t_off = cw * Int32(self.tile_bytes)

                total = cute.make_rmem_tensor((m_blocks, 2, 4), Float32)
                b_cur = cute.make_rmem_tensor((8, 2), Uint32)
                b_nxt = cute.make_rmem_tensor((8, 2), Uint32)
                magic = Uint32(A8_MAGIC_BITS)
                (
                    o_w0, o_w1, o_w2, o_f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1,
                ) = fitq_smem_lane_setup(lane, self.spec)

                c_task = Int32(cute.arch.block_idx()[0])
                c_step = Int32(0)
                while c_task < task_limit:
                    total.fill(Float32(0.0))

                    # Prologue: decode all 8 k16 tiles of kb=0 while cp.async A completes
                    sl0 = (c_step & Int32(1)) if cutlass.const_expr(stages == 2) else (c_step % Int32(stages))
                    par0 = ((c_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((c_step // Int32(stages)) & Int32(1))
                    _mbar_wait_ticks(bar_b_full + sl0 * Int32(8), par0)
                    bc0 = ring + sl0 * Int32(stage_b) + Int32(b_in_st) + t_off
                    for k16 in cutlass.range_constexpr(8):
                        w0, w1, w2, f = fitq_smem_load_tile(
                            bc0 + Int32(k16 * self.k16_stride), lane, o_w0, o_w1, o_w2, o_f, self.spec,
                        )
                        b_cur[k16, 0], b_cur[k16, 1] = fitq_words_decode_s8(
                            w0, w1, w2, f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                        )

                    kb = Int32(0)
                    while kb < num_kb:
                        slot = (c_step & Int32(1)) if cutlass.const_expr(stages == 2) else (c_step % Int32(stages))
                        par = ((c_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((c_step // Int32(stages)) & Int32(1))
                        _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)
                        a_base = ring + slot * Int32(stage_b)
                        ap0 = a_base + cons_a_off0
                        ap1 = a_base + cons_a_off1
                        asc_smem = a_base + Int32(a_bytes)
                        has_next = (kb + Int32(1)) < num_kb

                        # Full 8-M-block zero-bubble cross-stage B-decode: ZERO boundary stall!
                        for mb in cutlass.range_constexpr(m_blocks):
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, mb * 1024)
                            d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b_cur[0, 0], b_cur[1, 0])
                            e0, e1, e2, e3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b_cur[0, 1], b_cur[1, 1])

                            if cutlass.const_expr(mb >= m_blocks - 8):
                                if has_next:
                                    n_step = c_step + Int32(1)
                                    n_sl = (n_step & Int32(1)) if cutlass.const_expr(stages == 2) else (n_step % Int32(stages))
                                    if cutlass.const_expr(mb == m_blocks - 8):
                                        n_par = ((n_step >> Int32(1)) & Int32(1)) if cutlass.const_expr(stages == 2) else ((n_step // Int32(stages)) & Int32(1))
                                        _mbar_wait_ticks(bar_b_full + n_sl * Int32(8), n_par)
                                    k_idx = mb - (m_blocks - 8)
                                    bc_nxt = ring + n_sl * Int32(stage_b) + Int32(b_in_st) + t_off
                                    w0, w1, w2, f = fitq_smem_load_tile(
                                        bc_nxt + Int32(k_idx * self.k16_stride), lane, o_w0, o_w1, o_w2, o_f, self.spec,
                                    )
                                    b_nxt[k_idx, 0], b_nxt[k_idx, 1] = fitq_words_decode_s8(
                                        w0, w1, w2, f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                                    )

                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap1, mb * 1024)
                            d0, d1, d2, d3 = imma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b_cur[2, 0], b_cur[3, 0])
                            e0, e1, e2, e3 = imma_m16n8k32_s8(e0, e1, e2, e3, a0, a1, a2, a3, b_cur[2, 1], b_cur[3, 1])

                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, mb * 1024 + a_half)
                            d0, d1, d2, d3 = imma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b_cur[4, 0], b_cur[5, 0])
                            e0, e1, e2, e3 = imma_m16n8k32_s8(e0, e1, e2, e3, a0, a1, a2, a3, b_cur[4, 1], b_cur[5, 1])

                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap1, mb * 1024 + a_half)
                            s0 = ld_shared_f32(asc_smem + (Int32(mb * 16) + row_lane) * Int32(4))
                            s1 = ld_shared_f32(asc_smem + (Int32(mb * 16 + 8) + row_lane) * Int32(4))
                            if cutlass.const_expr(mb == m_blocks - 1):
                                _mbar_arrive_release_tma(bar_empty + slot * Int32(8))

                            d0, d1, d2, d3 = imma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b_cur[6, 0], b_cur[7, 0])
                            e0, e1, e2, e3 = imma_m16n8k32_s8(e0, e1, e2, e3, a0, a1, a2, a3, b_cur[6, 1], b_cur[7, 1])

                            total[mb, 0, 0] = a8_rescale(total[mb, 0, 0], d0, s0)
                            total[mb, 0, 1] = a8_rescale(total[mb, 0, 1], d1, s0)
                            total[mb, 0, 2] = a8_rescale(total[mb, 0, 2], d2, s1)
                            total[mb, 0, 3] = a8_rescale(total[mb, 0, 3], d3, s1)
                            total[mb, 1, 0] = a8_rescale(total[mb, 1, 0], e0, s0)
                            total[mb, 1, 1] = a8_rescale(total[mb, 1, 1], e1, s0)
                            total[mb, 1, 2] = a8_rescale(total[mb, 1, 2], e2, s1)
                            total[mb, 1, 3] = a8_rescale(total[mb, 1, 3], e3, s1)

                            if cutlass.const_expr(mb == m_blocks - 1):
                                for k_cp in cutlass.range_constexpr(8):
                                    b_cur[k_cp, 0], b_cur[k_cp, 1] = b_nxt[k_cp, 0], b_nxt[k_cp, 1]

                        c_step += Int32(1)
                        kb += Int32(1)

                    # Epilogue: fused row_bias (for 5/5.5b) + FP32 fitq_srow * unit
                    m_block, nb128 = _swizzle_tile(c_task, m_tiles, n128, swizzle_cfg)
                    col_base = nb128 * Int32(128) + cw * Int32(16) + (lane & Int32(3)) * Int32(2)
                    srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
                    bias_ptr = scratch.iterator.toint() + Int64(self.bias_off)
                    output_ptr = output.iterator.toint()
                    unit = u32_as_f32(Uint32(self.output_unit_bits))
                    rs00, rs01 = load_srow_pair(srow_ptr, col_base, self.fitq_srow_bytes)
                    rs10, rs11 = load_srow_pair(srow_ptr, col_base + Int32(8), self.fitq_srow_bytes)
                    sc00, sc01 = (rs00, rs01) if cutlass.const_expr(self.spec.plain8) else (rs00 * unit, rs01 * unit)
                    sc10, sc11 = (rs10, rs11) if cutlass.const_expr(self.spec.plain8) else (rs10 * unit, rs11 * unit)
                    row_base = m_block * Int32(bm) + row_lane
                    out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
                    for mb in cutlass.range_constexpr(m_blocks):
                        row0 = row_base + Int32(mb * 16)
                        row1 = row0 + Int32(8)
                        if row0 < rows:
                            rb0 = ld_global_nc_f32(bias_ptr + row0.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                            r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                            _st_global_cs_v2_f32_offset(r0_addr, 0, (total[mb, 0, 0] + rb0) * sc00, (total[mb, 0, 1] + rb0) * sc01)
                            _st_global_cs_v2_f32_offset(r0_addr, 32, (total[mb, 1, 0] + rb0) * sc10, (total[mb, 1, 1] + rb0) * sc11)
                        if row1 < rows:
                            rb1 = ld_global_nc_f32(bias_ptr + row1.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                            r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                            _st_global_cs_v2_f32_offset(r1_addr, 0, (total[mb, 0, 2] + rb1) * sc00, (total[mb, 0, 3] + rb1) * sc01)
                            _st_global_cs_v2_f32_offset(r1_addr, 32, (total[mb, 1, 2] + rb1) * sc10, (total[mb, 1, 3] + rb1) * sc11)
                    c_task += step

    # ------------------------------------------------------------------ #
    # C. 2-CTA/SM TMA-B 64x128x64 A8 (Tail / Underfilled / Split-K)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _a8_64_tile_coords(
        self, task: Int32, m64: Int32, n128: Int32,
        swizzle_cfg: Int32, prefix_big: Int32, big_m_blocks: Int32, big_ratio: cutlass.Constexpr,
    ):
        m_row0 = Int32(0)
        nb128 = Int32(0)
        if prefix_big <= Int32(0):
            mb, nb = _swizzle_tile(task, m64, n128, swizzle_cfg)
            m_row0 = mb * Int32(64)
            nb128 = nb
        else:
            rem_big_sub = (big_m_blocks * n128 - prefix_big) * Int32(big_ratio)
            if task < rem_big_sub:
                orig_t = prefix_big + (task // Int32(big_ratio))
                sub_m = task - (task // Int32(big_ratio)) * Int32(big_ratio)
                mb_big, nb = _swizzle_tile(orig_t, big_m_blocks, n128, swizzle_cfg)
                m_row0 = (mb_big * Int32(big_ratio) + sub_m) * Int32(64)
                nb128 = nb
            else:
                tail_id = task - rem_big_sub
                m_row0 = big_m_blocks * Int32(big_ratio * 64) + (tail_id // n128) * Int32(64)
                nb128 = tail_id - (tail_id // n128) * n128
        return m_row0, nb128

    @cute.kernel
    def prefill_64x128_a8(
        self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, m64: Int32, swizzle_cfg: Int32,
        tile_count: Int32, prefix_big: Int32, big_m_blocks: Int32, sk_count: Int32,
        to_partial: cutlass.Constexpr, big_ratio: cutlass.Constexpr,
    ):
        """2-CTA/SM warp-specialized TMA-B 64x128x64 A8 (direct, wave-tail, or split-K)."""
        if rows > Int32(0):
            stages = self.p64_stages
            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(_storage_bytes(self.p64_smem))
            ring = shared_ptr_to_u32(storage.buf.data_ptr())
            bar_a_full = ring + Int32(self.p64_bar)
            bar_b_full = bar_a_full + Int32(8 * stages)
            bar_empty = bar_b_full + Int32(8 * stages)

            tid = Int32(cute.arch.thread_idx()[0])
            step = Int32(cute.arch.grid_dim()[0])
            if tid == Int32(0):
                for s in cutlass.range_constexpr(stages):
                    _mbar_init(bar_a_full + Int32(8 * s), Int32(_A8_P64_PROD_THREADS))
                    _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                    _mbar_init(bar_empty + Int32(8 * s), Int32(_A8_P64_CONS_THREADS))
                _fence_mbar_init()
            cute.arch.sync_threads()

            n128 = Int32(self.n // 128)
            num_kb = Int32(self.k // 128)
            total_tasks = tile_count * sk_count if cutlass.const_expr(to_partial) else tile_count

            if tid >= Int32(_A8_P64_CONS_THREADS):
                cute.arch.warpgroup_reg_dealloc(_A8_P64_PROD_REGS)
                sc_base = scratch.iterator.toint()
                aq_ptr = sc_base + Int64(self.aq_off)
                asc_ptr = sc_base + Int64(self.asc_off)
                payload_ptr = payload.iterator.toint()
                ptid = tid - Int32(_A8_P64_CONS_THREADS)
                r_p = ptid >> Int32(2)   # 0..31
                c_p = ptid & Int32(3)    # 0..3
                smem_a_local = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
                k_i64 = Int64(self.k)
                rows_i64 = rows.to(Int64)
                r_max = rows - Int32(1)
                unit_byte_stride = (
                    Int64(64 * self.tile_bytes)
                    if cutlass.const_expr(self.input_units)
                    else Int64((self.k // 16 * 8) * self.tile_bytes)
                )
                kb_byte_stride = (
                    Int64((self.n // 16 * 8) * self.tile_bytes)
                    if cutlass.const_expr(self.input_units)
                    else Int64(64 * self.tile_bytes)
                )
                p_task = Int32(cute.arch.block_idx()[0])
                p_step = Int32(0)
                while p_task < total_tasks:
                    if cutlass.const_expr(to_partial):
                        split_idx = p_task // tile_count
                        local_id = p_task - split_idx * tile_count
                        kb_lo = (split_idx * num_kb) // sk_count
                        kb_hi = ((split_idx + Int32(1)) * num_kb) // sk_count
                    else:
                        local_id = p_task
                        kb_lo = Int32(0)
                        kb_hi = num_kb
                    m0, nb128 = self._a8_64_tile_coords(
                        local_id, m64, n128, swizzle_cfg, prefix_big, big_m_blocks, big_ratio,
                    )
                    m_row0 = m0 + r_p
                    c_off = (c_p * Int32(16)).to(Int64)
                    asc_r0 = m0 + ptid
                    w_base = payload_ptr + nb128.to(Int64) * unit_byte_stride + kb_lo.to(Int64) * kb_byte_stride
                    kb = kb_lo
                    while kb < kb_hi:
                        kb_off = kb.to(Int64) * Int64(128) + c_off
                        xa0 = aq_ptr + min(m_row0, r_max).to(Int64) * k_i64 + kb_off
                        xa1 = aq_ptr + min(m_row0 + Int32(32), r_max).to(Int64) * k_i64 + kb_off
                        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
                        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
                        for sub in cutlass.range_constexpr(2):
                            slot = (p_step & Int32(3)) if cutlass.const_expr(stages == 4) else (p_step % Int32(stages))
                            par = (((p_step >> Int32(2)) & Int32(1)) if cutlass.const_expr(stages == 4) else ((p_step // Int32(stages)) & Int32(1))) ^ Int32(1)
                            _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                            s_off = slot * Int32(self.p64_stage)

                            if ptid == Int32(0):
                                bar_b = bar_b_full + slot * Int32(8)
                                _mbar_arrive_expect_tx(bar_b, Int32(self.p64_half_b))
                                cp_async_bulk_g2s_mbar(
                                    ring + s_off + Int32(_A8_P64_B_IN_STAGE),
                                    w_base + Int64(sub * self.p64_half_b),
                                    Int32(self.p64_half_b),
                                    bar_b,
                                )
                            _cp_async4_x2_nocommit(smem_a_local + s_off, 0, xa0, xa1, sub * 64, sz0, sz1)
                            if cutlass.const_expr(sub == 1):
                                if ptid < Int32(64):
                                    cp_async4_b4_pred_nocommit(
                                        ring + s_off + Int32(_A8_P64_A_BYTES) + ptid * Int32(4),
                                        asc_ptr + (kb.to(Int64) * rows_i64 + min(asc_r0, r_max).to(Int64)) * Int64(4),
                                        (asc_r0 < rows).to(Int32) * Int32(4),
                                    )
                            _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                            p_step += Int32(1)
                        w_base = w_base + kb_byte_stride
                        kb += Int32(1)
                    p_task += step
            else:
                cute.arch.warpgroup_reg_alloc(_A8_P64_CONS_REGS)
                sc_base = scratch.iterator.toint()
                bias_ptr = sc_base + Int64(self.bias_off)
                payload_ptr = payload.iterator.toint()
                dst_ptr = (sc_base + Int64(self.part_off)) if cutlass.const_expr(to_partial) else output.iterator.toint()
                lane = tid & Int32(31)
                cw = tid >> Int32(5)  # 0..3 -> N32 = 2 consecutive N16 tiles
                lrow = lane & Int32(15)
                lchunk = lane >> Int32(4)
                row_lane = lane >> Int32(2)
                cons_a_off0 = lrow * Int32(64) + (lchunk ^ ((lrow >> Int32(1)) & Int32(3))) * Int32(16)
                cons_a_off1 = cons_a_off0 ^ Int32(32)
                t_off0 = (cw * Int32(2)) * Int32(self.tile_bytes)
                t_off1 = t_off0 + Int32(self.tile_bytes)
                (
                    o_w0, o_w1, o_w2, o_f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1,
                ) = fitq_smem_lane_setup(lane, self.spec)

                total = cute.make_rmem_tensor((4, 4, 4), Float32)
                iacc = cute.make_rmem_tensor((4, 4, 4), Uint32)
                a_frag = cute.make_rmem_tensor((4, 4), Uint32)
                magic = Uint32(A8_MAGIC_BITS)

                c_task = Int32(cute.arch.block_idx()[0])
                c_step = Int32(0)
                while c_task < total_tasks:
                    if cutlass.const_expr(to_partial):
                        split_idx = c_task // tile_count
                        local_id = c_task - split_idx * tile_count
                        kb_lo = (split_idx * num_kb) // sk_count
                        kb_hi = ((split_idx + Int32(1)) * num_kb) // sk_count
                    else:
                        split_idx = Int32(0)
                        local_id = c_task
                        kb_lo = Int32(0)
                        kb_hi = num_kb
                    total.fill(Float32(0.0))

                    kb = kb_lo
                    while kb < kb_hi:
                        for sub in cutlass.range_constexpr(2):
                            slot = (c_step & Int32(3)) if cutlass.const_expr(stages == 4) else (c_step % Int32(stages))
                            par = ((c_step >> Int32(2)) & Int32(1)) if cutlass.const_expr(stages == 4) else ((c_step // Int32(stages)) & Int32(1))
                            _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                            _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)
                            a_base = ring + slot * Int32(self.p64_stage)
                            bc = a_base + Int32(_A8_P64_B_IN_STAGE)
                            asc_smem = a_base + Int32(_A8_P64_A_BYTES)

                            for ks in cutlass.range_constexpr(2):
                                ap = a_base + (cons_a_off0 if cutlass.const_expr(ks == 0) else cons_a_off1)
                                for mb in cutlass.range_constexpr(4):
                                    a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3] = ldmatrix_m8n8x4_b16_offset(ap, mb * 1024)
                                bc0 = bc + Int32((2 * ks) * self.k16_stride)
                                bc1 = bc0 + Int32(self.k16_stride)
                                for ni in cutlass.range_constexpr(2):
                                    toff = t_off0 if cutlass.const_expr(ni == 0) else t_off1
                                    w0, w1, w2, f = fitq_smem_load_tile(bc0 + toff, lane, o_w0, o_w1, o_w2, o_f, self.spec)
                                    b0_q0, b1_q0 = fitq_words_decode_s8(
                                        w0, w1, w2, f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                                    )
                                    w0, w1, w2, f = fitq_smem_load_tile(bc1 + toff, lane, o_w0, o_w1, o_w2, o_f, self.spec)
                                    b0_q1, b1_q1 = fitq_words_decode_s8(
                                        w0, w1, w2, f, sh0, sh1, cross_i, fsh, k0_0, k1_0, k0_1, k1_1, self.spec,
                                    )
                                    n0, n1 = 2 * ni, 2 * ni + 1
                                    for mb in cutlass.range_constexpr(4):
                                        a0, a1, a2, a3 = a_frag[mb, 0], a_frag[mb, 1], a_frag[mb, 2], a_frag[mb, 3]
                                        if cutlass.const_expr(sub == 0 and ks == 0):
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b0_q0, b0_q1)
                                            e0, e1, e2, e3 = imma_m16n8k32_s8(magic, magic, magic, magic, a0, a1, a2, a3, b1_q0, b1_q1)
                                        else:
                                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                                iacc[mb, n0, 0], iacc[mb, n0, 1], iacc[mb, n0, 2], iacc[mb, n0, 3],
                                                a0, a1, a2, a3, b0_q0, b0_q1,
                                            )
                                            e0, e1, e2, e3 = imma_m16n8k32_s8(
                                                iacc[mb, n1, 0], iacc[mb, n1, 1], iacc[mb, n1, 2], iacc[mb, n1, 3],
                                                a0, a1, a2, a3, b1_q0, b1_q1,
                                            )
                                        iacc[mb, n0, 0], iacc[mb, n0, 1], iacc[mb, n0, 2], iacc[mb, n0, 3] = d0, d1, d2, d3
                                        iacc[mb, n1, 0], iacc[mb, n1, 1], iacc[mb, n1, 2], iacc[mb, n1, 3] = e0, e1, e2, e3
                            if cutlass.const_expr(sub == 1):
                                for mb in cutlass.range_constexpr(4):
                                    s0 = ld_shared_f32(asc_smem + (Int32(mb * 16) + row_lane) * Int32(4))
                                    s1 = ld_shared_f32(asc_smem + (Int32(mb * 16 + 8) + row_lane) * Int32(4))
                                    for n in cutlass.range_constexpr(4):
                                        total[mb, n, 0] = a8_rescale(total[mb, n, 0], iacc[mb, n, 0], s0)
                                        total[mb, n, 1] = a8_rescale(total[mb, n, 1], iacc[mb, n, 1], s0)
                                        total[mb, n, 2] = a8_rescale(total[mb, n, 2], iacc[mb, n, 2], s1)
                                        total[mb, n, 3] = a8_rescale(total[mb, n, 3], iacc[mb, n, 3], s1)
                            _mbar_arrive_release_tma(bar_empty + slot * Int32(8))
                            c_step += Int32(1)
                        kb += Int32(1)

                    m0, nb128 = self._a8_64_tile_coords(
                        local_id, m64, n128, swizzle_cfg, prefix_big, big_m_blocks, big_ratio,
                    )
                    if cutlass.const_expr(to_partial):
                        slot_off = (local_id * sk_count + split_idx).to(Int64) * Int64(64 * 128 * 4)
                        col_in = cw * Int32(32) + (lane & Int32(3)) * Int32(2)
                        p_base = dst_ptr + slot_off + col_in.to(Int64) * Int64(4)
                        for mb in cutlass.range_constexpr(4):
                            r0 = Int32(mb * 16) + row_lane
                            r1 = r0 + Int32(8)
                            p0_addr = p_base + r0.to(Int64) * Int64(128 * 4)
                            p1_addr = p_base + r1.to(Int64) * Int64(128 * 4)
                            for n in cutlass.range_constexpr(4):
                                _st_global_v2_f32_offset(p0_addr, n * 32, total[mb, n, 0], total[mb, n, 1])
                                _st_global_v2_f32_offset(p1_addr, n * 32, total[mb, n, 2], total[mb, n, 3])
                    else:
                        col_base = nb128 * Int32(128) + cw * Int32(32) + (lane & Int32(3)) * Int32(2)
                        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
                        unit = u32_as_f32(Uint32(self.output_unit_bits))
                        sc = cute.make_rmem_tensor((4, 2), Float32)
                        for n in cutlass.range_constexpr(4):
                            rs0, rs1 = load_srow_pair(srow_ptr, col_base + Int32(n * 8), self.fitq_srow_bytes)
                            sc[n, 0], sc[n, 1] = (rs0, rs1) if cutlass.const_expr(self.spec.plain8) else (rs0 * unit, rs1 * unit)
                        out_col_base = dst_ptr + col_base.to(Int64) * Int64(4)
                        for mb in cutlass.range_constexpr(4):
                            row0 = m0 + Int32(mb * 16) + row_lane
                            row1 = row0 + Int32(8)
                            if row0 < rows:
                                rb0 = ld_global_nc_f32(bias_ptr + row0.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                                r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                                for n in cutlass.range_constexpr(4):
                                    _st_global_cs_v2_f32_offset(r0_addr, n * 32, (total[mb, n, 0] + rb0) * sc[n, 0], (total[mb, n, 1] + rb0) * sc[n, 1])
                            if row1 < rows:
                                rb1 = ld_global_nc_f32(bias_ptr + row1.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                                r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                                for n in cutlass.range_constexpr(4):
                                    _st_global_cs_v2_f32_offset(r1_addr, n * 32, (total[mb, n, 2] + rb1) * sc[n, 0], (total[mb, n, 3] + rb1) * sc[n, 1])
                    c_task += step

    @cute.kernel
    def reduce_64x128_splitk(
        self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, m64: Int32, swizzle_cfg: Int32,
        prefix_big: Int32, big_m_blocks: Int32, sk_count: Int32,
        big_ratio: cutlass.Constexpr,
    ):
        """Reduce ``[local_id, sk_count, 64, 128]`` FP32 partials with fused row_bias + FITQ srow."""
        tid = Int32(cute.arch.thread_idx()[0])
        local_id = Int32(cute.arch.block_idx()[0])
        n128 = Int32(self.n // 128)
        m0, nb128 = self._a8_64_tile_coords(
            local_id, m64, n128, swizzle_cfg, prefix_big, big_m_blocks, big_ratio,
        )
        col_pair = tid & Int32(63)
        row_grp = tid >> Int32(6)
        col = nb128 * Int32(128) + col_pair * Int32(2)
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        rs0, rs1 = load_srow_pair(srow_ptr, col, self.fitq_srow_bytes)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        sc0, sc1 = (rs0, rs1) if cutlass.const_expr(self.spec.plain8) else (rs0 * unit, rs1 * unit)
        sc_base = scratch.iterator.toint()
        bias_ptr = sc_base + Int64(self.bias_off)
        part_base = sc_base + Int64(self.part_off) + (local_id * sk_count).to(Int64) * Int64(64 * 128 * 4)
        out_ptr = output.iterator.toint() + col.to(Int64) * Int64(4)

        for r_step in cutlass.range(16, unroll=2):
            r_in = row_grp + Int32(r_step * 4)
            row = m0 + r_in
            if row < rows:
                p_off = (r_in * Int32(128) + col_pair * Int32(2)).to(Int64) * Int64(4)
                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                s = Int32(0)
                while s < sk_count:
                    v0, v1 = ld_global_v2_f32(part_base + s.to(Int64) * Int64(64 * 128 * 4) + p_off)
                    acc0 = acc0 + v0
                    acc1 = acc1 + v1
                    s += Int32(1)
                rb = ld_global_nc_f32(bias_ptr + row.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                _st_global_cs_v2_f32_offset(
                    out_ptr + row.to(Int64) * Int64(self.n * 4), 0,
                    (acc0 + rb) * sc0, (acc1 + rb) * sc1,
                )

    # ------------------------------------------------------------------ #
    # D. SM120 A8 Dispatch (ALL 6 Codes)
    # ------------------------------------------------------------------ #

    @cute.jit
    def launch_quantize(
        self, inputs: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        sms = max(Int32(1), cta_limit // Int32(4))
        if cutlass.const_expr(not self.row_bias):
            k_chunks = Int32((self.k // 128 + 7) // 8)
            total_tasks = rows * k_chunks
            self.quantize_a8_k128_sm120(inputs, scales, scratch, rows, rotation_id).launch(
                grid=(min(total_tasks, sms * Int32(8)), 1, 1), block=(128, 1, 1), stream=stream,
            )
        else:
            self.quantize_a8_k128_sm120(inputs, scales, scratch, rows, rotation_id).launch(
                grid=(min(rows, sms * Int32(6)), 1, 1), block=(256, 1, 1), stream=stream,
            )

    @cute.jit
    def launch_h128_quantize(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        sms = max(Int32(1), cta_limit // Int32(4))
        if cutlass.const_expr(not self.row_bias):
            k_chunks = Int32((self.k // 128 + 3) // 4)
            total_tasks = rows * k_chunks
            self.h128_quantize_a8_k128_sm120(x, suh, scratch, rows).launch(
                grid=(min(total_tasks, sms * Int32(8)), 1, 1), block=(128, 1, 1), stream=stream,
            )
        else:
            self.h128_quantize_a8_k128_sm120(x, suh, scratch, rows).launch(
                grid=(min(rows, sms * Int32(6)), 1, 1), block=(256, 1, 1), stream=stream,
            )

    @cute.jit
    def _swizzle_a8(self, m_tiles: Int32) -> Int32:
        cfg = min(m_tiles, Int32(8))
        if cutlass.const_expr(self.n >= 2048):
            if m_tiles >= Int32(8):
                cfg = Int32(0) - min(Int32(self.n // 128), Int32(8))
        return cfg

    @cute.jit
    def launch_gemm(
        self, payload: cute.Tensor, scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        sms = max(Int32(1), cta_limit // Int32(4))
        n128 = Int32(self.n // 128)
        m128 = (rows + Int32(127)) // Int32(128)
        m128_main = rows // Int32(128)
        m64 = (rows + Int32(63)) // Int32(64)
        tiles128 = m128 * n128
        tiles64 = m64 * n128
        max_64x128_slots = (_A8_SK_MAX_TILES * self.sk_splits) // 2  # 320 slots when sk_splits=4

        if tiles128 < sms:
            # Underfilled grid (e.g. qwen-o 1024 -> 256 64x128 tiles; small unit test shapes).
            if cutlass.const_expr(self.sk_splits >= 2) and tiles64 < sms and tiles64 * Int32(2) <= Int32(max_64x128_slots):
                gm64 = min(m64, Int32(8))
                self.prefill_64x128_a8(
                    scratch, payload, output, rows, m64, gm64, tiles64, Int32(0), Int32(0), Int32(2), True, 1,
                ).launch(
                    grid=(min(tiles64 * Int32(2), min(sms * Int32(2), cta_limit)), 1, 1),
                    block=(_A8_P64_CONS_THREADS + _A8_P64_PROD_THREADS, 1, 1),
                    min_blocks_per_mp=2, stream=stream,
                )
                self.reduce_64x128_splitk(
                    scratch, payload, output, rows, m64, gm64, Int32(0), Int32(0), Int32(2), 1,
                ).launch(
                    grid=(tiles64, 1, 1), block=(256, 1, 1), stream=stream,
                )
            else:
                gm64 = min(m64, Int32(8))
                self.prefill_64x128_a8(
                    scratch, payload, output, rows, m64, gm64, tiles64, Int32(0), Int32(0), Int32(1), False, 1,
                ).launch(
                    grid=(min(tiles64, min(sms * Int32(2), cta_limit)), 1, 1),
                    block=(_A8_P64_CONS_THREADS + _A8_P64_PROD_THREADS, 1, 1),
                    min_blocks_per_mp=2, stream=stream,
                )
        else:
            # 3-stage 128x128x128 TMA-B full waves + 64x128 2-CTA/SM wave-tail decomposition!
            full_128 = m128_main * n128
            prefix_128 = (full_128 // sms) * sms
            rem_128 = full_128 - prefix_128
            tail_m64 = m64 - m128_main * Int32(2)
            need_64 = rem_128 * Int32(2) + tail_m64 * n128
            use_tail = prefix_128 > Int32(0) and need_64 > Int32(0) and need_64 <= sms * Int32(2)
            m_arg = m128_main if use_tail else m128
            t_arg = prefix_128 if use_tail else tiles128
            sw128 = self._swizzle_a8(m_arg)
            self.prefill_ws_a8(
                scratch, payload, output, rows, m_arg, t_arg, sw128, 128,
            ).launch(
                grid=(min(t_arg, min(sms, cta_limit)), 1, 1),
                block=(_A8_WS_CONS_THREADS + _A8_WS_PROD_THREADS, 1, 1),
                min_blocks_per_mp=1, stream=stream,
            )
            if use_tail:
                if cutlass.const_expr(self.sk_splits >= 2) and need_64 < sms and need_64 * Int32(2) <= Int32(max_64x128_slots):
                    self.prefill_64x128_a8(
                        scratch, payload, output, rows, m64, sw128, need_64, prefix_128, m128_main, Int32(2), True, 2,
                    ).launch(
                        grid=(min(need_64 * Int32(2), min(sms * Int32(2), cta_limit)), 1, 1),
                        block=(_A8_P64_CONS_THREADS + _A8_P64_PROD_THREADS, 1, 1),
                        min_blocks_per_mp=2, stream=stream,
                    )
                    self.reduce_64x128_splitk(
                        scratch, payload, output, rows, m64, sw128, prefix_128, m128_main, Int32(2), 2,
                    ).launch(
                        grid=(need_64, 1, 1), block=(256, 1, 1), stream=stream,
                    )
                else:
                    self.prefill_64x128_a8(
                        scratch, payload, output, rows, m64, sw128, need_64, prefix_128, m128_main, Int32(1), False, 2,
                    ).launch(
                        grid=(min(need_64, min(sms * Int32(2), cta_limit)), 1, 1),
                        block=(_A8_P64_CONS_THREADS + _A8_P64_PROD_THREADS, 1, 1),
                        min_blocks_per_mp=2, stream=stream,
                    )
