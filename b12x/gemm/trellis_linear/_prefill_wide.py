"""Wide-prefill BF16 kernels with 4-stage L1-bypass WS pipeline and 2D L2 swizzle.

Covers three deduplicated 4-stage warp-specialized tile shapes (paired with
tail-capable BK=64 ``multiply_prefill`` for 128x64 waves) across K4/K5/K6/K8
MCG/MUL1 dense projections:
- ``BM=128, BN=128`` (1 CTA/SM, L1-bypass ``cp.async.cg.L2::128B``, partial reg carry
  ``_P128_SC_M_START=2`` when ``splits > 1``, optional ``128x96`` prefix cut)
- ``BM=128, BN=96`` (1 CTA/SM, L1-bypass ``cp.async.cg.L2::128B``, zero stack spills)
  for underfilled single-wave and partial-wave tails
- ``BM=64, BN=64`` (2 CTAs/SM, 4-sub K128 weight prefetch, zero SMEM carry)
  for narrow one-wave, small-tail decomposition, and ``rows in 65..129`` (plus split-K
  for ``rows <= 129``)

Preserves exact K128 block-scale accumulation and ascending K1024 split ``add.rn.f32``
order for bitwise parity with stock ``multiply``.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    _f16x2_to_bf16x2,
    packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4,
    packed_dequant_trellis_mul1_to_half2x4,
    packed_dequant_trellis_stream_to_half2x4,
    packed_dequant_trellis_to_half2x4,
    shared_ptr_to_u32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from ._fitq_srow import load_srow_pair, load_srow_quad
from ._fitq import (
    FITQ_OUTPUT_UNIT_BITS,
    FITQ_PLAIN8,
    FITQ_Q4K6,
    FITQ_T4,
    fitq_plain8_to_bf16x2x4,
)
from ._fitq2 import (
    fitq2_lane_consts,
    fitq2_lane_word_offsets,
    fitq2_lane_xchg_offset,
    fitq2_split_decode,
    fitq2_split_decode_xchg,
)

from ._native import (
    _WS_A_STAGE_BYTES,
    _WS_CONSUMER_THREADS,
    _WS_PRODUCER_THREADS,
    _cp_async4_x2_commit,
    _cp_async4_x4_commit,
    _cp_async_wait_n,
    _dequant_k8_words_to_half2x4,
    _fence_mbar_init,
    _k6_align_shfl,
    _k8_shfl_prev_pure,
    _ld_global_nc_u32_offset,
    _ld_global_nc_v2_u32_offset,
    _ld_ring_v2_u32_offset,
    _ld_ring_v4_u32_offset,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait_ticks,
    _st_global_cs_v2_f32_offset,
    _st_global_v2_f32_offset,
    _st_shared_v4_u32_offset,
    _swizzle_m_nb,
    _swizzle_tile,
    add_rn_f32,
    bf16_mma_m16n8k16_f32,
    ld_shared_v2_f32_offset,
    ldmatrix_m8n8x4_b16_offset,
    st_shared_v2_f32_offset,
)

_P128_STAGES = 4
_P128_STAGE_BYTES = _WS_A_STAGE_BYTES + 8192  # 8192 (A) + 8192 (B) = 16384 B
_P128_BAR_OFF = _P128_STAGES * _P128_STAGE_BYTES  # 65536 B
_P128_SC_OFF = _P128_BAR_OFF + 128  # 65664 B
_P128_SC_M_START = 2  # 2 * 16384 = 32768 B carry -> 98432 B <= 101376 B
_P128_PRODUCER_REGS = 72
_P128_CONSUMER_REGS = 216

_P128X96_STAGES = 4
_P128X96_B_STAGE_BYTES = 6144  # 32 x 96 BF16
_P128X96_STAGE_BYTES = _WS_A_STAGE_BYTES + _P128X96_B_STAGE_BYTES  # 14336 B
_P128X96_BAR_OFF = _P128X96_STAGES * _P128X96_STAGE_BYTES  # 57344 B
_P128X96_SC_OFF = _P128X96_BAR_OFF + 128  # 57472 B
_P128X96_SC_M_START = 2  # 2 * 12288 = 24576 B carry -> 82048 B <= 101376 B
_P128X96_PRODUCER_REGS = 72
_P128X96_CONSUMER_REGS = 216

_P64_STAGES = 4
_P64_A_STAGE_BYTES = 4096  # 64 x 32 BF16
_P64_B_STAGE_BYTES = 4096  # 32 x 64 BF16
_P64_STAGE_BYTES = _P64_A_STAGE_BYTES + _P64_B_STAGE_BYTES  # 8192 B
_P64_BAR_OFF = _P64_STAGES * _P64_STAGE_BYTES  # 32768 B
_P64_SMEM_BYTES = _P64_BAR_OFF + 128  # 32896 B (2 CTAs/SM -> 65792 B)
_P64_PRODUCER_THREADS = 128
_P64_CONSUMER_THREADS = 128
_P64_PRODUCER_REGS = 96
_P64_CONSUMER_REGS = 160
# Each ring is [stages x (A + B)][full + empty mbarriers][pad][split carry]. The split carry
# (sc_idx * per-M-tile bytes + slot * 2048 + 256 consumer threads x 8 B) starts past the pad
# and the epilogue writes global memory only, so no data range reaches the mbarriers (#589).
check_mbarriers_clear_of_data(
    "wide prefill P128", [("full+empty", _P128_BAR_OFF, _P128_BAR_OFF + 16 * _P128_STAGES)],
    [("stage ring", 0, _P128_STAGES * _P128_STAGE_BYTES),
     ("split carry", _P128_SC_OFF, _P128_SC_OFF + (4 - _P128_SC_M_START) * 8 * 2048)],
)
check_mbarriers_clear_of_data(
    "wide prefill P128x96",
    [("full+empty", _P128X96_BAR_OFF, _P128X96_BAR_OFF + 16 * _P128X96_STAGES)],
    [("stage ring", 0, _P128X96_STAGES * _P128X96_STAGE_BYTES),
     ("split carry", _P128X96_SC_OFF, _P128X96_SC_OFF + (4 - _P128X96_SC_M_START) * 6 * 2048)],
)
check_mbarriers_clear_of_data(
    "wide prefill P64", [("full+empty", _P64_BAR_OFF, _P64_BAR_OFF + 16 * _P64_STAGES)],
    [("stage ring", 0, _P64_STAGES * _P64_STAGE_BYTES)], total=_P64_SMEM_BYTES,
)


@dsl_user_op
def _k4_shfl_wb(bw: Uint32, prev_lane: Int32, *, loc=None, ip=None) -> Uint32:
    """Shift-combine previous lane's low halfword with this lane's high halfword."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(bw).ir_value(loc=loc, ip=ip), Int32(prev_lane).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 aw; "
            "shfl.sync.idx.b32 aw, $1, $2, 0x1f, 0xffffffff; "
            "shf.r.wrap.b32 $0, $1, aw, 16; }",
            "=&r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _k5_align_shfl(
    u0: Uint32, u1: Uint32, prev_lane: Int32, shift: Int32, lane_r: Int32,
    *, loc=None, ip=None,
):
    """Align a K5 8-weight bit stream across two ring words and 1 warp shuffle."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Int32(prev_lane).ir_value(loc=loc, ip=ip),
            Int32(shift).ir_value(loc=loc, ip=ip),
            Int32(lane_r).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred is_r0, has_prev; .reg .b32 src, wp, upper; "
        "setp.eq.u32 is_r0, $6, 0; "
        "selp.b32 src, $2, $3, is_r0; "
        "shfl.sync.idx.b32 wp, src, $4, 0x1f, 0xffffffff; "
        "setp.lt.u32 has_prev, $6, 2; "
        "selp.b32 upper, wp, 0, has_prev; "
        "shf.r.wrap.b32 $0, $3, $2, $5; "
        "shf.r.wrap.b32 $1, $2, upper, $5; }",
        "=&r,=r,r,r,r,r,r",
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


@cute.jit
def _trellis_lane_params(lane: Int32, bits: cutlass.Constexpr):
    """Return hoisted per-lane (prev_lane, lane_byte, shift, lane_r) constants."""
    prev_lane = (lane + Int32(31)) & Int32(31)
    lane_byte = lane * Int32(8)
    shift = Int32(0)
    lane_r = Int32(0)
    if cutlass.const_expr(bits == 4):
        lane_byte = lane * Int32(4)
    elif cutlass.const_expr(bits == 5):
        lane_byte = (lane + (lane >> Int32(2))) * Int32(4)
        lane_r = lane & Int32(3)
        shift = (Int32(3) - lane_r) << Int32(3)
    elif cutlass.const_expr(bits == 6):
        lane_byte = ((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))) * Int32(4)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
    return prev_lane, lane_byte, shift, lane_r


@cute.jit
def _load_trellis_words(ptr: Int64, offset: cutlass.Constexpr, bits: cutlass.Constexpr):
    if cutlass.const_expr(bits == 4):
        return _ld_global_nc_u32_offset(ptr, offset), Uint32(0)
    if cutlass.const_expr(bits in (5, 6)):
        return _ld_global_nc_u32_offset(ptr, offset), _ld_global_nc_u32_offset(ptr, offset + 4)
    return _ld_global_nc_v2_u32_offset(ptr, offset)


@cute.jit
def _dequant_bf16_tile(
    u0: Uint32, u1: Uint32, prev_lane: Int32, shift: Int32, lane_r: Int32,
    bits: cutlass.Constexpr, mul1: cutlass.Constexpr,
):
    if cutlass.const_expr(bits == 4):
        if cutlass.const_expr(mul1):
            aw = _k8_shfl_prev_pure(u0, prev_lane)
            b0, b1, b2, b3 = packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4(u0, aw)
        else:
            wb = _k4_shfl_wb(u0, prev_lane)
            b0, b1, b2, b3 = packed_dequant_trellis_to_half2x4(u0, wb, 4)
    elif cutlass.const_expr(bits == 5):
        lo, hi = _k5_align_shfl(u0, u1, prev_lane, shift, lane_r)
        if cutlass.const_expr(mul1):
            hi = (lo >> Uint32(20)) | (hi << Uint32(12))
            b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(lo, hi, 5)
        else:
            b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(lo, hi, 5)
    elif cutlass.const_expr(bits == 6):
        lo, hi = _k6_align_shfl(u0, u1, prev_lane, shift)
        if cutlass.const_expr(mul1):
            b0, b1, b2, b3 = packed_dequant_trellis_mul1_to_half2x4(lo, hi, 6)
        else:
            b0, b1, b2, b3 = packed_dequant_trellis_stream_to_half2x4(lo, hi, 6)
    else:
        z0 = _k8_shfl_prev_pure(u1, prev_lane)
        b0, b1, b2, b3 = _dequant_k8_words_to_half2x4(z0, u0, u1, mul1)
    return (
        _f16x2_to_bf16x2(b0),
        _f16x2_to_bf16x2(b1),
        _f16x2_to_bf16x2(b2),
        _f16x2_to_bf16x2(b3),
    )


@cute.jit
def _p128_task_tile(
    task: Int32, m_tiles_lim: Int32, n_tiles: cutlass.Constexpr,
    swizzle_cfg: Int32, cut_row_tiles: Int32, m_split: Int32,
):
    """Map linear task -> (m_block, nb) for swizzled full grid or 128x96-cut prefix."""
    m_block = Int32(0)
    nb = Int32(0)
    n128 = Int32(n_tiles)
    if cut_row_tiles < Int32(0):
        m_block, nb = _swizzle_tile(task, m_tiles_lim, n128, swizzle_cfg)
    else:
        full_swz = max(Int32(0), m_split) * n128
        if task < full_swz:
            m_block, nb = _swizzle_tile(task, m_split, n128, swizzle_cfg)
        elif task < cut_row_tiles:
            m_block = m_split
            nb = task - full_swz
        else:
            if cutlass.const_expr(n_tiles % 3 != 0):
                e = task - cut_row_tiles
                m_block = m_split + Int32(1) + e // Int32(n_tiles % 3)
                nb = e % Int32(n_tiles % 3)
    return m_block, nb


@cute.jit
def _p128x96_origin(
    k: Int32, n128_const: cutlass.Constexpr, m_split: Int32,
    part_96_groups: Int32, n96_full: Int32, m_main: Int32,
):
    """Compute (m0, col0) arithmetically where used so consumers need no stack slot."""
    g_per_row = n128_const // 3
    n_rem = n128_const - 3 * g_per_row
    row_96_tiles = max(4 * g_per_row, 1)
    part_96_tiles = part_96_groups * Int32(4)
    in_part = (k < part_96_tiles).to(Int32)
    in_full = (k < n96_full).to(Int32) - in_part
    in_tail = Int32(1) - in_part - in_full
    j = k - part_96_tiles
    m0 = (
        in_part * m_split
        + in_full * (m_split + Int32(1) + j // Int32(row_96_tiles))
        + in_tail * m_main
    ) * Int32(128)
    col0 = (
        in_part * ((Int32(n128_const) - part_96_groups * Int32(3)) * Int32(128) + k * Int32(96))
        + in_full * (Int32(n_rem * 128) + (j % Int32(row_96_tiles)) * Int32(96))
        + in_tail * ((k - n96_full) * Int32(96))
    )
    return m0, col0


@cute.jit
def _p64_task_tile(
    task: Int32, m64: Int32, n64: Int32, group_m: Int32,
    prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
):
    """Map linear task -> (m_block_64, nb64) for full grid or post-prefix tail."""
    m_block = Int32(0)
    nb64 = Int32(0)
    if prefix_128 <= Int32(0):
        m_block, nb64 = _swizzle_m_nb(task, m64, n64, group_m)
    else:
        n128 = n64 >> Int32(1)
        rem_q = (m_main * n128 - prefix_128) * Int32(4)
        if task < rem_q:
            orig_t = prefix_128 + (task >> Int32(2))
            m128_b, n128_b = _swizzle_tile(orig_t, m_main, n128, swizzle_128)
            m_block = m128_b * Int32(2) + ((task >> Int32(1)) & Int32(1))
            nb64 = n128_b * Int32(2) + (task & Int32(1))
        else:
            t_rem = task - rem_q
            m_block = m_main * Int32(2) + (t_rem // n64)
            nb64 = t_rem % n64
    return m_block, nb64


# FITQ 2.0 (option C) producer words and consumer epilogue helpers. A lane holds ``_fitq_n_words`` words of each
# staged tile: plain8 ``(u0, u1)`` at ``8 * lane`` (lane-order re-tile); fq4 its lane pair's shared 8-byte load (even
# lanes the coarse pair, odd lanes the fine pair, ``fitq2_lane_xchg_offset``), swapped by two shuffles at decode, which
# keeps the producer's word buffers at MC's size; fq6 ``(c0, c1, f0, f1)`` from two 8-byte loads at
# ``fitq2_lane_word_offsets`` (the swap's extra temporaries spill its heavier decode under the producer cap). The
# decode returns the MC primitives' four BF16 B pairs, so the SMEM fragment order and every consumer MMA are
# unchanged. Epilogue: n-half ``h`` column ``j`` is physical output ``2j + h``, so a lane's accumulators of an n16
# tile are outputs ``4c .. 4c+3`` as ``(h0 v0, h1 v0, h0 v1, h1 v1)``.
def _fitq_n_words(fitq) -> int:
    return 4 if fitq == FITQ_Q4K6 else 2


def _fitq_lane_byte(lane: Int32, fitq):
    """Byte offset of the lane's first 8-byte load in a staged tile and the delta to its second (fq6 only, an
    Int64; unused for one load)."""
    first, second = fitq2_lane_word_offsets(lane, fitq)
    if fitq == FITQ_PLAIN8:
        return first, 0
    if fitq == FITQ_T4:
        return fitq2_lane_xchg_offset(lane, fitq), 0
    return first, (second - first).to(Int64)


def _fitq_lane_consts(lane: Int32, fitq):
    return None if fitq == FITQ_PLAIN8 else fitq2_lane_consts(lane, fitq)


def _fitq_load_tile(ptr: Int64, offset: int, second_delta, fitq):
    """The lane's ``_fitq_n_words`` words of one staged tile at byte ``offset`` from ``ptr``."""
    if fitq != FITQ_Q4K6:
        return _ld_global_nc_v2_u32_offset(ptr, offset)
    c0, c1 = _ld_global_nc_v2_u32_offset(ptr, offset)
    f0, f1 = _ld_global_nc_v2_u32_offset(ptr + second_delta, offset)
    return c0, c1, f0, f1


def _fitq_put(buf, idx, words):
    for wi in range(len(words)):
        buf[(*idx, wi)] = words[wi]


def _fitq_get(buf, idx, fitq):
    return [buf[(*idx, wi)] for wi in range(_fitq_n_words(fitq))]


def _fitq_dequant_bf16_tile(words, consts, fitq):
    if fitq == FITQ_PLAIN8:
        return fitq_plain8_to_bf16x2x4(words[0], words[1])
    if fitq == FITQ_T4:
        return fitq2_split_decode_xchg(words[0], words[1], consts, fitq, "bf16_i2f")
    return fitq2_split_decode(words[0], words[1], words[2], words[3], consts, fitq, "bf16_i2f")


@cute.jit
def _fitq_scale_quad(srow_ptr: Int64, col: Int32, width: cutlass.Constexpr, unit_bits: cutlass.Constexpr,
                     plain8: cutlass.Constexpr):
    """The lane's four output factors of an n16 tile in :func:`_fitq_quad` order, ``col`` its lane column
    (:func:`_fitq_lane_cols`): outputs ``col .. col+3`` times ``fp32(srow) * unit``; plain8 (MC n order)
    ``fp32(srow)`` of outputs ``col, col+8, col+1, col+9``."""
    if cutlass.const_expr(plain8):
        rs0, rs1 = load_srow_pair(srow_ptr, col, width)
        rs8, rs9 = load_srow_pair(srow_ptr, col + Int32(8), width)
        return rs0, rs8, rs1, rs9
    rs = load_srow_quad(srow_ptr, col, width)
    unit = u32_as_f32(Uint32(unit_bits))
    return rs[0] * unit, rs[1] * unit, rs[2] * unit, rs[3] * unit


def _fitq_lane_cols(fitq) -> int:
    """Columns per lane in an n16 tile: 4 (fq4 / fq6, option C: n-half ``h`` column ``j`` is output ``2j + h``, so
    the lane's outputs are ``4c .. 4c+3``) or 2 (plain8, whose loader re-tile keeps MC's n order: outputs ``2c,
    2c+1`` of each n-half, ``+ 8`` for half 1)."""
    return 2 if fitq == FITQ_PLAIN8 else 4


def _st_fitq_quad(addr: Int64, offset: int, vals, plain8: bool, cs: bool = True):
    """Store :func:`_fitq_quad` values of one row at the lane column: one 16-byte quad, or for plain8 MC's two
    8-byte pairs ``(h0 v, h0 v+1)`` at ``offset`` and ``(h1 v, h1 v+1)`` at ``offset + 32``."""
    if plain8:
        st2 = _st_global_cs_v2_f32_offset if cs else _st_global_v2_f32_offset
        st2(addr, offset, vals[0], vals[2])
        st2(addr, offset + 32, vals[1], vals[3])
    else:
        (_st_global_cs_v4_f32_offset if cs else _st_global_v4_f32_offset)(addr, offset, *vals)


def _fitq_quad(src, m, j, v, sc, add0: bool):
    """Physical outputs ``16j + 4c .. +3`` of accumulator rows ``v, v+1`` (row g: v = 0; row g+8: v = 2), times the
    factors ``sc[j, 0..3]`` (``sc`` None: unscaled), each value ``add_rn(0, x)`` first when ``add0``."""
    out = []
    for s, (h, vv) in enumerate(((0, v), (1, v), (0, v + 1), (1, v + 1))):
        x = src[m, 2 * j + h, vv]
        if add0:
            x = add_rn_f32(Float32(0.0), x)
        out.append(x if sc is None else x * sc[j, s])
    return out


@dsl_user_op
def _st_global_cs_v4_f32_offset(base_ptr: Int64, offset: int, v0: Float32, v1: Float32, v2: Float32, v3: Float32,
                                *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Float32(v0).ir_value(loc=loc, ip=ip),
         Float32(v1).ir_value(loc=loc, ip=ip), Float32(v2).ir_value(loc=loc, ip=ip),
         Float32(v3).ir_value(loc=loc, ip=ip)],
        f"st.global.cs.v4.f32 [$0 + {int(offset)}], {{$1, $2, $3, $4}};",
        "l,f,f,f,f", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _st_global_v4_f32_offset(base_ptr: Int64, offset: int, v0: Float32, v1: Float32, v2: Float32, v3: Float32,
                             *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Float32(v0).ir_value(loc=loc, ip=ip),
         Float32(v1).ir_value(loc=loc, ip=ip), Float32(v2).ir_value(loc=loc, ip=ip),
         Float32(v3).ir_value(loc=loc, ip=ip)],
        f"st.global.v4.f32 [$0 + {int(offset)}], {{$1, $2, $3, $4}};",
        "l,f,f,f,f", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _st_global_cs_f32_offset(base_ptr: Int64, offset: int, v: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        f"st.global.cs.f32 [$0 + {int(offset)}], $1;",
        "l,f", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def _fitq96_slot(col0: Int32, n8g0: Int32, c4: Int32, n: int):
    """n8 slot ``n`` of a 96-wide consumer warp (``n8g0 = 3 * n_warp``): n-half ``h = n8g & 1`` of the tile at
    ``tile_col = col0 + 16 * (n8g >> 1)``. Its column ``2c`` / ``2c + 1`` is physical output ``4c + h`` / ``4c + h + 2``:
    returns ``(tile_col, h == 0, 4c + h + tile_col)``."""
    n8g = n8g0 + Int32(n)
    tile_col = col0 + (n8g >> Int32(1)) * Int32(16)
    h = n8g & Int32(1)
    return tile_col, h == Int32(0), tile_col + c4 + h


@cute.jit
def _fitq96_epilogue(
    total: cute.Tensor, out_lo: cute.Tensor, srow_ptr: Int64, output_ptr: Int64,
    row_base: Int32, col0: Int32, cw_out: Int32, lane_out: Int32, rows: Int32,
    n: cutlass.Constexpr, splits: cutlass.Constexpr, width: cutlass.Constexpr,
    unit_bits: cutlass.Constexpr, plain8: cutlass.Constexpr,
):
    """FITQ 2.0 store of a 128x96 tile (``total`` / ``out_lo`` ``[4 m16, 3 n8, 4]``). A warp's three n8 slots do not
    pair into whole n16 tiles, so each slot stores its two values of a row at stride 2 (option C). Same FP32 ops
    as the MC store: ``add_rn(0, x)`` (splits = 1) then ``* fp32(srow) * unit``. plain8 (MC n order) keeps the MC
    store: n8 slot ``s`` covers outputs ``8 s + 2c``, ``+1`` of the warp's 24 columns."""
    if cutlass.const_expr(plain8):
        _fitq96_epilogue_mc(total, out_lo, srow_ptr, output_ptr, row_base, col0, cw_out, lane_out, rows, n, splits,
                            width)
        return
    n8g0 = (cw_out & Int32(3)) * Int32(3)
    c4 = (lane_out & Int32(3)) * Int32(4)
    sc = cute.make_rmem_tensor((3, 2), Float32)
    for s in cutlass.range_constexpr(3):
        tile_col, is_h0, _ = _fitq96_slot(col0, n8g0, c4, s)
        if cutlass.const_expr(n % 96 != 0):
            if tile_col < Int32(n):
                q = _fitq_scale_quad(srow_ptr, tile_col + c4, width, unit_bits, plain8)
                sc[s, 0] = cutlass.select_(is_h0, q[0], q[1])
                sc[s, 1] = cutlass.select_(is_h0, q[2], q[3])
            else:
                sc[s, 0], sc[s, 1] = Float32(1.0), Float32(1.0)
        else:
            q = _fitq_scale_quad(srow_ptr, tile_col + c4, width, unit_bits, plain8)
            sc[s, 0] = cutlass.select_(is_h0, q[0], q[1])
            sc[s, 1] = cutlass.select_(is_h0, q[2], q[3])
    for m_local in cutlass.range_constexpr(4):
        for half in cutlass.range_constexpr(2):
            row = row_base + Int32(m_local * 16 + half * 8)
            if row < rows:
                r_addr = output_ptr + row.to(Int64) * Int64(n * 4)
                for s in cutlass.range_constexpr(3):
                    tile_col, _, col = _fitq96_slot(col0, n8g0, c4, s)
                    if cutlass.const_expr(splits <= 1):
                        va = add_rn_f32(Float32(0.0), total[m_local, s, 2 * half])
                        vb = add_rn_f32(Float32(0.0), total[m_local, s, 2 * half + 1])
                    elif cutlass.const_expr(m_local < _P128X96_SC_M_START):
                        va, vb = out_lo[m_local, s, 2 * half], out_lo[m_local, s, 2 * half + 1]
                    else:
                        va, vb = total[m_local, s, 2 * half], total[m_local, s, 2 * half + 1]
                    va, vb = va * sc[s, 0], vb * sc[s, 1]
                    o_addr = r_addr + col.to(Int64) * Int64(4)
                    if cutlass.const_expr(n % 96 != 0):
                        if tile_col < Int32(n):
                            _st_global_cs_f32_offset(o_addr, 0, va)
                            _st_global_cs_f32_offset(o_addr, 8, vb)
                    else:
                        _st_global_cs_f32_offset(o_addr, 0, va)
                        _st_global_cs_f32_offset(o_addr, 8, vb)


@cute.jit
def _fitq96_epilogue_mc(
    total: cute.Tensor, out_lo: cute.Tensor, srow_ptr: Int64, output_ptr: Int64,
    row_base: Int32, col0: Int32, cw_out: Int32, lane_out: Int32, rows: Int32,
    n: cutlass.Constexpr, splits: cutlass.Constexpr, width: cutlass.Constexpr,
):
    """The MC store of a 128x96 tile (plain8: ``fp32(srow)``, no unit)."""
    col_base = col0 + (cw_out & Int32(3)) * Int32(24) + (lane_out & Int32(3)) * Int32(2)
    out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
    sc = cute.make_rmem_tensor((3, 2), Float32)
    for s in cutlass.range_constexpr(3):
        c_n = col_base + Int32(s * 8)
        if cutlass.const_expr(n % 96 != 0):
            if c_n < Int32(n):
                sc[s, 0], sc[s, 1] = load_srow_pair(srow_ptr, c_n, width)
            else:
                sc[s, 0], sc[s, 1] = Float32(1.0), Float32(1.0)
        else:
            sc[s, 0], sc[s, 1] = load_srow_pair(srow_ptr, c_n, width)
    for m_local in cutlass.range_constexpr(4):
        for half in cutlass.range_constexpr(2):
            row = row_base + Int32(m_local * 16 + half * 8)
            if row < rows:
                r_addr = out_col_base + row.to(Int64) * Int64(n * 4)
                for s in cutlass.range_constexpr(3):
                    if cutlass.const_expr(splits <= 1):
                        va = add_rn_f32(Float32(0.0), total[m_local, s, 2 * half])
                        vb = add_rn_f32(Float32(0.0), total[m_local, s, 2 * half + 1])
                    elif cutlass.const_expr(m_local < _P128X96_SC_M_START):
                        va, vb = out_lo[m_local, s, 2 * half], out_lo[m_local, s, 2 * half + 1]
                    else:
                        va, vb = total[m_local, s, 2 * half], total[m_local, s, 2 * half + 1]
                    va, vb = va * sc[s, 0], vb * sc[s, 1]
                    if cutlass.const_expr(n % 96 != 0):
                        if col_base + Int32(s * 8) < Int32(n):
                            _st_global_cs_v2_f32_offset(r_addr, s * 32, va, vb)
                    else:
                        _st_global_cs_v2_f32_offset(r_addr, s * 32, va, vb)


class WidePrefillK8K6:
    """Warp-specialized K4/K5/K6/K8 BF16 prefill kernels (128x128, 128x96, 64x64)."""

    def __init__(self, native):
        self.k = native.k
        self.n = native.n
        self.bits = native.bits
        self.mul1 = native.mul1
        self.fitq = native.fitq
        self.fitq_srow_bytes = native.fitq_srow_bytes
        self.row_scale_offset = self.k * self.n * self.bits // 8
        self.output_unit_bits = FITQ_OUTPUT_UNIT_BITS[self.fitq] if self.fitq is not None else 0
        self.input_units = native.input_units
        self.splits = native.splits
        self.rotations = native.rotations
        self.max_rows = native.max_rows

    def _p128_storage(self):
        sc_bytes = (4 - _P128_SC_M_START) * 16384 if self.splits > 1 else 0
        total_bytes = _P128_SC_OFF + sc_bytes if self.splits > 1 else _P128_BAR_OFF + 128

        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, total_bytes], 1024],
        }
        return cute.struct(Storage)

    def _p128x96_storage(self):
        sc_bytes = (4 - _P128X96_SC_M_START) * 12288 if self.splits > 1 else 0
        total_bytes = _P128X96_SC_OFF + sc_bytes if self.splits > 1 else _P128X96_BAR_OFF + 128

        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, total_bytes], 1024],
        }
        return cute.struct(Storage)

    def _p64_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _P64_SMEM_BYTES], 1024],
        }
        return cute.struct(Storage)

    # ------------------------------------------------------------------ #
    # 1. BM=128, BN=128 (4-stage L1-bypass, 1 CTA/SM)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _produce_128_tile(
        self, m_block: Int32, nb: Int32, x_addr: Int64, payload_ptr: Int64,
        rows: Int32, pw: Int32, lane: Int32, r_p: Int32, c_p: Int32,
        smem_a_base: Int32, prod_b_base: Int32, bar_full: Int32, bar_empty: Int32,
        step_k128: Int32, started: Int32,
    ):
        m_row0 = m_block * Int32(128) + r_p
        row_step32 = Int64(32 * self.k * 2)
        x0 = x_addr + (m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(8)).to(Int64)) * Int64(2)
        x1 = x0 + row_step32
        x2 = x1 + row_step32
        x3 = x2 + row_step32
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
        sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
        tile_bytes = 32 * self.bits
        kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
        base_unit_tile = (
            nb * Int32(64)
            if cutlass.const_expr(self.input_units)
            else nb * Int32(self.k // 16 * 8)
        )
        if cutlass.const_expr(self.fitq is not None):
            lane_byte, second_delta = _fitq_lane_byte(lane, self.fitq)
            consts = _fitq_lane_consts(lane, self.fitq)
        else:
            prev_lane, lane_byte, shift, lane_r = _trellis_lane_params(lane, self.bits)
        p0 = payload_ptr + (base_unit_tile + pw * Int32(2)).to(Int64) * Int64(tile_bytes) + lane_byte.to(Int64)
        if cutlass.const_expr(self.fitq is not None):
            raw_w = cute.make_rmem_tensor((4, _fitq_n_words(self.fitq)), Uint32)
            cur_w = cute.make_rmem_tensor((4, _fitq_n_words(self.fitq)), Uint32)
        else:
            raw_u0 = cute.make_rmem_tensor(4, Uint32)
            raw_u1 = cute.make_rmem_tensor(4, Uint32)
            cur_u0 = cute.make_rmem_tensor(4, Uint32)
            cur_u1 = cute.make_rmem_tensor(4, Uint32)
        for t in cutlass.range_constexpr(4):
            dk, j = t // 2, t % 2
            if cutlass.const_expr(self.fitq is not None):
                _fitq_put(raw_w, (t,), _fitq_load_tile(p0, (dk * 8 + j) * tile_bytes, second_delta, self.fitq))
            else:
                u0, u1 = _load_trellis_words(p0, (dk * 8 + j) * tile_bytes, self.bits)
                raw_u0[t], raw_u1[t] = u0, u1
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            prod_parity = (step_k128 & Int32(1)) ^ Int32(1)
            for sub in cutlass.range_constexpr(4):
                s_off = sub * _P128_STAGE_BYTES
                for t in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.fitq is not None):
                        _fitq_put(cur_w, (t,), _fitq_get(raw_w, (t,), self.fitq))
                    else:
                        cur_u0[t], cur_u1[t] = raw_u0[t], raw_u1[t]
                if cutlass.const_expr(sub < 3):
                    for t in cutlass.range_constexpr(4):
                        dk, j = t // 2, t % 2
                        if cutlass.const_expr(self.fitq is not None):
                            _fitq_put(raw_w, (t,), _fitq_load_tile(
                                p0, ((2 * (sub + 1) + dk) * 8 + j) * tile_bytes, second_delta, self.fitq))
                        else:
                            u0, u1 = _load_trellis_words(p0, ((2 * (sub + 1) + dk) * 8 + j) * tile_bytes, self.bits)
                            raw_u0[t], raw_u1[t] = u0, u1
                else:
                    p0 = p0 + kb_byte_stride
                    if kb + Int32(1) < num_kb:
                        for t in cutlass.range_constexpr(4):
                            dk, j = t // 2, t % 2
                            if cutlass.const_expr(self.fitq is not None):
                                _fitq_put(raw_w, (t,), _fitq_load_tile(
                                    p0, (dk * 8 + j) * tile_bytes, second_delta, self.fitq))
                            else:
                                u0, u1 = _load_trellis_words(p0, (dk * 8 + j) * tile_bytes, self.bits)
                                raw_u0[t], raw_u1[t] = u0, u1
                _mbar_wait_ticks(bar_empty + Int32(sub * 8), prod_parity)
                _cp_async4_x4_commit(smem_a_base, s_off, x0, x1, x2, x3, sub * 64, sz0, sz1, sz2, sz3)
                for dk in cutlass.range_constexpr(2):
                    for j in cutlass.range_constexpr(2):
                        t = 2 * dk + j
                        if cutlass.const_expr(self.fitq is not None):
                            b0, b1, b2, b3 = _fitq_dequant_bf16_tile(_fitq_get(cur_w, (t,), self.fitq), consts, self.fitq)
                        else:
                            b0, b1, b2, b3 = _dequant_bf16_tile(cur_u0[t], cur_u1[t], prev_lane, shift, lane_r, self.bits, self.mul1)
                        _st_shared_v4_u32_offset(prod_b_base, s_off + dk * 4096 + j * 512, b0, b1, b2, b3)
                prev_bar = Int32(((sub - 1) & 3) * 8)
                if cutlass.const_expr(sub == 0):
                    if started > Int32(0):
                        _cp_async_wait_n(1)
                        _mbar_arrive(bar_full + prev_bar)
                    started = Int32(1)
                else:
                    _cp_async_wait_n(1)
                    _mbar_arrive(bar_full + prev_bar)
            x0 = x0 + Int64(256)
            x1 = x1 + Int64(256)
            x2 = x2 + Int64(256)
            x3 = x3 + Int64(256)
            step_k128 += Int32(1)
        return step_k128, started

    @cute.jit
    def _mma_128_half_j(
        self, acc: cute.Tensor, a_frag: cute.Tensor,
        b0: Uint32, b1: Uint32, b2: Uint32, b3: Uint32,
        j: cutlass.Constexpr,
        load_next_a: cutlass.Constexpr, a_next_base: Int32, a_next_off: cutlass.Constexpr,
    ):
        n0, n1 = 2 * j, 2 * j + 1
        for m_local in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, n0, 0], acc[m_local, n0, 1], acc[m_local, n0, 2], acc[m_local, n0, 3],
                a0, a1, a2, a3, b0, b1,
            )
            acc[m_local, n0, 0], acc[m_local, n0, 1], acc[m_local, n0, 2], acc[m_local, n0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, n1, 0], acc[m_local, n1, 1], acc[m_local, n1, 2], acc[m_local, n1, 3],
                a0, a1, a2, a3, b2, b3,
            )
            acc[m_local, n1, 0], acc[m_local, n1, 1], acc[m_local, n1, 2], acc[m_local, n1, 3] = d0, d1, d2, d3
            if cutlass.const_expr(load_next_a):
                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_next_base, a_next_off + m_local * 1024)
                a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = na0, na1, na2, na3

    @cute.jit
    def _mma_128_last_j1_scaled(
        self, total: cute.Tensor, acc: cute.Tensor, a_frag: cute.Tensor,
        b0: Uint32, b1: Uint32, b2: Uint32, b3: Uint32, scale: Float32,
    ):
        for m_local in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3],
                a0, a1, a2, a3, b0, b1,
            )
            acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3] = d0, d1, d2, d3
            # Overlap completed n=0,1 K128 scale accumulation with n=2,3 HMMAs.
            for n in cutlass.range_constexpr(2):
                for v in cutlass.range_constexpr(4):
                    total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 3, 0], acc[m_local, 3, 1], acc[m_local, 3, 2], acc[m_local, 3, 3],
                a0, a1, a2, a3, b2, b3,
            )
            acc[m_local, 3, 0], acc[m_local, 3, 1], acc[m_local, 3, 2], acc[m_local, 3, 3] = d0, d1, d2, d3

    @cute.jit
    def _consume_128_tile(
        self, total: cute.Tensor, out_lo: cute.Tensor, task: Int32,
        m_tiles_lim: Int32, swizzle_cfg: Int32, cut_row_tiles: Int32, m_split: Int32,
        scales: cute.Tensor, output: cute.Tensor, rows: Int32, ring: Int32,
        cons_a_base0: Int32, cons_a_base1: Int32, cons_b_base: Int32,
        step_k128: Int32, payload_t=None,
    ) -> Int32:
        a_frag = cute.make_rmem_tensor((4, 4), Uint32)
        acc = cute.make_rmem_tensor((4, 4, 4), Float32)
        num_kb = Int32(self.k // 128)
        bar_full = ring + Int32(_P128_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128_STAGES)
        _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
        for m_local in cutlass.range_constexpr(4):
            a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
            )
        bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base, 0)
        for split in cutlass.range(self.splits, unroll=1):
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < num_kb:
                    scale = _side_value(scales.iterator.toint(), kb)
                    acc.fill(Float32(0.0))
                    cons_parity = step_k128 & Int32(1)
                    for sub in cutlass.range_constexpr(4):
                        s_off = sub * _P128_STAGE_BYTES
                        bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base, s_off + 512)
                        self._mma_128_half_j(acc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base1, 0)
                        bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base, s_off + 4096)
                        self._mma_128_half_j(acc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, True, cons_a_base1, s_off)
                        if cutlass.const_expr(sub < 3):
                            ns_off = (sub + 1) * _P128_STAGE_BYTES
                            _mbar_wait_ticks(bar_full + Int32((sub + 1) * 8), cons_parity)
                            bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base, s_off + 4608)
                            self._mma_128_half_j(acc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base0, 0)
                            bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base, ns_off)
                            self._mma_128_half_j(acc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, True, cons_a_base0, ns_off)
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                        else:
                            bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base, s_off + 4608)
                            self._mma_128_half_j(acc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base0, 0)
                            self._mma_128_last_j1_scaled(total, acc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, scale)
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                            step_k128 += Int32(1)
                            if kb + Int32(1) < num_kb:
                                _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
                                for m_local in cutlass.range_constexpr(4):
                                    a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                                        ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
                                    )
                                bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base, 0)
                            for m_local in cutlass.range_constexpr(4):
                                for n_rel in cutlass.range_constexpr(2):
                                    n = 2 + n_rel
                                    for v in cutlass.range_constexpr(4):
                                        total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            if cutlass.const_expr(self.splits > 1):
                cons_sc_base = ring + Int32(_P128_SC_OFF) + Int32(cute.arch.thread_idx()[0]) * Int32(8)
                if split == Int32(0):
                    for m_local in cutlass.range_constexpr(_P128_SC_M_START):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(Float32(0.0), total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128_SC_M_START):
                        m_idx = _P128_SC_M_START + sc_idx
                        for n in cutlass.range_constexpr(4):
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 0]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 2]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 3]),
                            )
                elif split < Int32(self.splits - 1):
                    for m_local in cutlass.range_constexpr(_P128_SC_M_START):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(out_lo[m_local, n, v], total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128_SC_M_START):
                        m_idx = _P128_SC_M_START + sc_idx
                        sc_frag = cute.make_rmem_tensor((4, 4), Float32)
                        for n in cutlass.range_constexpr(4):
                            sc_frag[n, 0], sc_frag[n, 1] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 8 + n * 2) * 2048)
                            sc_frag[n, 2], sc_frag[n, 3] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048)
                        for n in cutlass.range_constexpr(4):
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2) * 2048,
                                add_rn_f32(sc_frag[n, 0], total[m_idx, n, 0]),
                                add_rn_f32(sc_frag[n, 1], total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048,
                                add_rn_f32(sc_frag[n, 2], total[m_idx, n, 2]),
                                add_rn_f32(sc_frag[n, 3], total[m_idx, n, 3]),
                            )
                else:
                    for m_local in cutlass.range_constexpr(_P128_SC_M_START):
                        for n in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(out_lo[m_local, n, v], total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128_SC_M_START):
                        m_idx = _P128_SC_M_START + sc_idx
                        sc_frag = cute.make_rmem_tensor((4, 4), Float32)
                        for n in cutlass.range_constexpr(4):
                            sc_frag[n, 0], sc_frag[n, 1] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 8 + n * 2) * 2048)
                            sc_frag[n, 2], sc_frag[n, 3] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 8 + n * 2 + 1) * 2048)
                        for n in cutlass.range_constexpr(4):
                            total[m_idx, n, 0] = add_rn_f32(sc_frag[n, 0], total[m_idx, n, 0])
                            total[m_idx, n, 1] = add_rn_f32(sc_frag[n, 1], total[m_idx, n, 1])
                            total[m_idx, n, 2] = add_rn_f32(sc_frag[n, 2], total[m_idx, n, 2])
                            total[m_idx, n, 3] = add_rn_f32(sc_frag[n, 3], total[m_idx, n, 3])
        m_block, nb = _p128_task_tile(task, m_tiles_lim, self.n // 128, swizzle_cfg, cut_row_tiles, m_split)
        output_ptr = output.iterator.toint()
        tid_out = Int32(cute.arch.thread_idx()[0])
        lane_out = tid_out & Int32(31)
        cw_out = tid_out >> Int32(5)
        row_base = m_block * Int32(128) + (cw_out >> Int32(2)) * Int32(64) + (lane_out >> Int32(2))
        if cutlass.const_expr(self.fitq is not None):
            # Option C: the lane's outputs of n16 tile j are 16j + 4c .. +3 (one 16-byte quad per row; plain8 MC's).
            col_q = nb * Int32(128) + (cw_out & Int32(3)) * Int32(32) + (lane_out & Int32(3)) * Int32(_fitq_lane_cols(self.fitq))
            out_q_base = output_ptr + col_q.to(Int64) * Int64(4)
            srow_ptr = payload_t.iterator.toint() + Int64(self.row_scale_offset)
            sc = cute.make_rmem_tensor((2, 4), Float32)
            for j in cutlass.range_constexpr(2):
                sc[j, 0], sc[j, 1], sc[j, 2], sc[j, 3] = _fitq_scale_quad(
                    srow_ptr, col_q + Int32(16 * j), self.fitq_srow_bytes, self.output_unit_bits,
                    self.fitq == FITQ_PLAIN8,
                )
            for m_local in cutlass.range_constexpr(4):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if cutlass.const_expr(self.splits <= 1):
                    src, add0 = total, True
                elif cutlass.const_expr(m_local < _P128_SC_M_START):
                    src, add0 = out_lo, False
                else:
                    src, add0 = total, False
                if row0 < rows:
                    r0_addr = out_q_base + row0.to(Int64) * Int64(self.n * 4)
                    for j in cutlass.range_constexpr(2):
                        _st_fitq_quad(r0_addr, j * 64, _fitq_quad(src, m_local, j, 0, sc, add0), self.fitq == FITQ_PLAIN8)
                if row1 < rows:
                    r1_addr = out_q_base + row1.to(Int64) * Int64(self.n * 4)
                    for j in cutlass.range_constexpr(2):
                        _st_fitq_quad(r1_addr, j * 64, _fitq_quad(src, m_local, j, 2, sc, add0), self.fitq == FITQ_PLAIN8)
        else:
            col_base = nb * Int32(128) + (cw_out & Int32(3)) * Int32(32) + (lane_out & Int32(3)) * Int32(2)
            out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
            for m_local in cutlass.range_constexpr(4):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if cutlass.const_expr(self.splits <= 1):
                    if row0 < rows:
                        r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                        for n in cutlass.range_constexpr(4):
                            _st_global_cs_v2_f32_offset(r0_addr, n * 32, add_rn_f32(Float32(0.0), total[m_local, n, 0]), add_rn_f32(Float32(0.0), total[m_local, n, 1]))
                    if row1 < rows:
                        r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                        for n in cutlass.range_constexpr(4):
                            _st_global_cs_v2_f32_offset(r1_addr, n * 32, add_rn_f32(Float32(0.0), total[m_local, n, 2]), add_rn_f32(Float32(0.0), total[m_local, n, 3]))
                elif cutlass.const_expr(m_local < _P128_SC_M_START):
                    if row0 < rows:
                        r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                        for n in cutlass.range_constexpr(4):
                            _st_global_cs_v2_f32_offset(r0_addr, n * 32, out_lo[m_local, n, 0], out_lo[m_local, n, 1])
                    if row1 < rows:
                        r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                        for n in cutlass.range_constexpr(4):
                            _st_global_cs_v2_f32_offset(r1_addr, n * 32, out_lo[m_local, n, 2], out_lo[m_local, n, 3])
                else:
                    if row0 < rows:
                        r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                        for n in cutlass.range_constexpr(4):
                            _st_global_cs_v2_f32_offset(r0_addr, n * 32, total[m_local, n, 0], total[m_local, n, 1])
                    if row1 < rows:
                        r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                        for n in cutlass.range_constexpr(4):
                            _st_global_cs_v2_f32_offset(r1_addr, n * 32, total[m_local, n, 2], total[m_local, n, 3])
        return step_k128

    @cute.kernel
    def prefill_128_swizzled(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        output: cute.Tensor, rows: Int32, rotation_id: Int32,
        swizzle_cfg: Int32, m_tiles_lim: Int32, task_limit: Int32,
        cut_row_tiles: Int32, m_split: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p128_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_P128_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P128_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(
                56 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else _P128_PRODUCER_REGS
            )
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_WS_A_STAGE_BYTES) + pw * Int32(1024) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            step = Int32(cute.arch.grid_dim()[0])
            p_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            started = Int32(0)
            while p_task < task_limit:
                m_block, nb = _p128_task_tile(p_task, m_tiles_lim, self.n // 128, swizzle_cfg, cut_row_tiles, m_split)
                step_k128, started = self._produce_128_tile(
                    m_block, nb, x_addr, payload_ptr, rows, pw, lane, r_p, c_p,
                    smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                p_task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(
                224 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else _P128_CONSUMER_REGS
            )
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            cons_b_base = ring + Int32(_WS_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            total = cute.make_rmem_tensor((4, 4, 4), Float32)
            out_lo = cute.make_rmem_tensor((_P128_SC_M_START if self.splits > 1 else 1, 4, 4), Float32)
            c_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            while c_task < task_limit:
                if cutlass.const_expr(self.fitq is not None):
                    step_k128 = self._consume_128_tile(
                        total, out_lo, c_task, m_tiles_lim, swizzle_cfg, cut_row_tiles, m_split,
                        scales, output, rows, ring, cons_a_base0, cons_a_base1, cons_b_base,
                        step_k128, payload,
                    )
                else:
                    step_k128 = self._consume_128_tile(
                        total, out_lo, c_task, m_tiles_lim, swizzle_cfg, cut_row_tiles, m_split,
                        scales, output, rows, ring, cons_a_base0, cons_a_base1, cons_b_base,
                        step_k128,
                    )
                c_task += Int32(cute.arch.grid_dim()[0])

    # ------------------------------------------------------------------ #
    # 2. BM=128, BN=96 (4-stage L1-bypass, 1 CTA/SM, zero stack spills)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _produce_128x96_tile(
        self, m0: Int32, col0: Int32, x_addr: Int64, payload_ptr: Int64,
        rows: Int32, dk_w: Int32, c_base: Int32, lane: Int32, r_p: Int32, c_p: Int32,
        smem_a_base: Int32, prod_b_base: Int32, bar_full: Int32, bar_empty: Int32,
        step_k128: Int32, started: Int32,
    ):
        m_row0 = m0 + r_p
        row_step32 = Int64(32 * self.k * 2)
        x0 = x_addr + (m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(8)).to(Int64)) * Int64(2)
        x1 = x0 + row_step32
        x2 = x1 + row_step32
        x3 = x2 + row_step32
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
        sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
        tile_bytes = 32 * self.bits
        kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
        unit_stride = 64 if self.input_units else (self.k // 16 * 8)
        if cutlass.const_expr(self.fitq is not None):
            lane_byte, second_delta = _fitq_lane_byte(lane, self.fitq)
            consts = _fitq_lane_consts(lane, self.fitq)
        else:
            prev_lane, lane_byte, shift, lane_r = _trellis_lane_params(lane, self.bits)
        max_col16 = Int32(self.n // 16 - 1)
        col16_0 = min((col0 >> Int32(4)) + c_base, max_col16)
        col16_1 = min((col0 >> Int32(4)) + c_base + Int32(1), max_col16)
        col16_2 = min((col0 >> Int32(4)) + c_base + Int32(2), max_col16)
        dk_off = dk_w * Int32(8)
        p0 = payload_ptr + ((col16_0 >> Int32(3)).to(Int64) * Int64(unit_stride) + ((col16_0 & Int32(7)) + dk_off).to(Int64)) * Int64(tile_bytes) + lane_byte.to(Int64)
        p1 = payload_ptr + ((col16_1 >> Int32(3)).to(Int64) * Int64(unit_stride) + ((col16_1 & Int32(7)) + dk_off).to(Int64)) * Int64(tile_bytes) + lane_byte.to(Int64)
        p2 = payload_ptr + ((col16_2 >> Int32(3)).to(Int64) * Int64(unit_stride) + ((col16_2 & Int32(7)) + dk_off).to(Int64)) * Int64(tile_bytes) + lane_byte.to(Int64)
        if cutlass.const_expr(self.fitq is not None):
            raw_w = cute.make_rmem_tensor((3, _fitq_n_words(self.fitq)), Uint32)
            cur_w = cute.make_rmem_tensor((3, _fitq_n_words(self.fitq)), Uint32)
            _fitq_put(raw_w, (0,), _fitq_load_tile(p0, 0, second_delta, self.fitq))
            _fitq_put(raw_w, (1,), _fitq_load_tile(p1, 0, second_delta, self.fitq))
            _fitq_put(raw_w, (2,), _fitq_load_tile(p2, 0, second_delta, self.fitq))
        else:
            raw_u0 = cute.make_rmem_tensor(3, Uint32)
            raw_u1 = cute.make_rmem_tensor(3, Uint32)
            cur_u0 = cute.make_rmem_tensor(3, Uint32)
            cur_u1 = cute.make_rmem_tensor(3, Uint32)
            raw_u0[0], raw_u1[0] = _load_trellis_words(p0, 0, self.bits)
            raw_u0[1], raw_u1[1] = _load_trellis_words(p1, 0, self.bits)
            raw_u0[2], raw_u1[2] = _load_trellis_words(p2, 0, self.bits)
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            prod_parity = (step_k128 & Int32(1)) ^ Int32(1)
            for sub in cutlass.range_constexpr(4):
                s_off = sub * _P128X96_STAGE_BYTES
                for t in cutlass.range_constexpr(3):
                    if cutlass.const_expr(self.fitq is not None):
                        _fitq_put(cur_w, (t,), _fitq_get(raw_w, (t,), self.fitq))
                    else:
                        cur_u0[t], cur_u1[t] = raw_u0[t], raw_u1[t]
                if cutlass.const_expr(sub < 3):
                    next_off = (2 * (sub + 1) * 8) * tile_bytes
                    if cutlass.const_expr(self.fitq is not None):
                        _fitq_put(raw_w, (0,), _fitq_load_tile(p0, next_off, second_delta, self.fitq))
                        _fitq_put(raw_w, (1,), _fitq_load_tile(p1, next_off, second_delta, self.fitq))
                        _fitq_put(raw_w, (2,), _fitq_load_tile(p2, next_off, second_delta, self.fitq))
                    else:
                        raw_u0[0], raw_u1[0] = _load_trellis_words(p0, next_off, self.bits)
                        raw_u0[1], raw_u1[1] = _load_trellis_words(p1, next_off, self.bits)
                        raw_u0[2], raw_u1[2] = _load_trellis_words(p2, next_off, self.bits)
                else:
                    p0 = p0 + kb_byte_stride
                    p1 = p1 + kb_byte_stride
                    p2 = p2 + kb_byte_stride
                    if kb + Int32(1) < num_kb:
                        if cutlass.const_expr(self.fitq is not None):
                            _fitq_put(raw_w, (0,), _fitq_load_tile(p0, 0, second_delta, self.fitq))
                            _fitq_put(raw_w, (1,), _fitq_load_tile(p1, 0, second_delta, self.fitq))
                            _fitq_put(raw_w, (2,), _fitq_load_tile(p2, 0, second_delta, self.fitq))
                        else:
                            raw_u0[0], raw_u1[0] = _load_trellis_words(p0, 0, self.bits)
                            raw_u0[1], raw_u1[1] = _load_trellis_words(p1, 0, self.bits)
                            raw_u0[2], raw_u1[2] = _load_trellis_words(p2, 0, self.bits)
                _mbar_wait_ticks(bar_empty + Int32(sub * 8), prod_parity)
                _cp_async4_x4_commit(smem_a_base, s_off, x0, x1, x2, x3, sub * 64, sz0, sz1, sz2, sz3)
                for t in cutlass.range_constexpr(3):
                    if cutlass.const_expr(self.fitq is not None):
                        b0, b1, b2, b3 = _fitq_dequant_bf16_tile(_fitq_get(cur_w, (t,), self.fitq), consts, self.fitq)
                    else:
                        b0, b1, b2, b3 = _dequant_bf16_tile(cur_u0[t], cur_u1[t], prev_lane, shift, lane_r, self.bits, self.mul1)
                    _st_shared_v4_u32_offset(prod_b_base, s_off + t * 512, b0, b1, b2, b3)
                prev_bar = Int32(((sub - 1) & 3) * 8)
                if cutlass.const_expr(sub == 0):
                    if started > Int32(0):
                        _cp_async_wait_n(1)
                        _mbar_arrive(bar_full + prev_bar)
                    started = Int32(1)
                else:
                    _cp_async_wait_n(1)
                    _mbar_arrive(bar_full + prev_bar)
            x0 = x0 + Int64(256)
            x1 = x1 + Int64(256)
            x2 = x2 + Int64(256)
            x3 = x3 + Int64(256)
            step_k128 += Int32(1)
        return step_k128, started

    @cute.jit
    def _mma_128x96_dk(
        self, acc: cute.Tensor, a_frag: cute.Tensor,
        b0_0: Uint32, b1_0: Uint32, b0_1: Uint32, b1_1: Uint32, b0_2: Uint32, b1_2: Uint32,
        load_next_a: cutlass.Constexpr, a_next_base: Int32, a_next_off: cutlass.Constexpr,
    ):
        for m_local in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3],
                a0, a1, a2, a3, b0_0, b1_0,
            )
            acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3],
                a0, a1, a2, a3, b0_1, b1_1,
            )
            acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3],
                a0, a1, a2, a3, b0_2, b1_2,
            )
            acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3] = d0, d1, d2, d3
            if cutlass.const_expr(load_next_a):
                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_next_base, a_next_off + m_local * 1024)
                a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = na0, na1, na2, na3

    @cute.jit
    def _mma_128x96_last_scaled(
        self, total: cute.Tensor, acc: cute.Tensor, a_frag: cute.Tensor,
        b0_0: Uint32, b1_0: Uint32, b0_1: Uint32, b1_1: Uint32, b0_2: Uint32, b1_2: Uint32,
        scale: Float32,
    ):
        for m_local in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3],
                a0, a1, a2, a3, b0_0, b1_0,
            )
            acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3],
                a0, a1, a2, a3, b0_1, b1_1,
            )
            acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3] = d0, d1, d2, d3
            for n in cutlass.range_constexpr(2):
                for v in cutlass.range_constexpr(4):
                    total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3],
                a0, a1, a2, a3, b0_2, b1_2,
            )
            acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3] = d0, d1, d2, d3

    @cute.jit
    def _consume_128x96_tile(
        self, total: cute.Tensor, out_lo: cute.Tensor, task: Int32,
        m_split: Int32, part_96_groups: Int32, n96_full: Int32, m_main: Int32,
        scales: cute.Tensor, output: cute.Tensor, rows: Int32, ring: Int32,
        cons_a_base0: Int32, cons_a_base1: Int32,
        cons_b0: Int32, cons_b1: Int32, cons_b2: Int32,
        step_k128: Int32, payload_t=None,
    ) -> Int32:
        a_frag = cute.make_rmem_tensor((4, 4), Uint32)
        acc = cute.make_rmem_tensor((4, 3, 4), Float32)
        num_kb = Int32(self.k // 128)
        bar_full = ring + Int32(_P128X96_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128X96_STAGES)
        _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
        for m_local in cutlass.range_constexpr(4):
            a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
            )
        b0_0, b1_0 = _ld_ring_v2_u32_offset(cons_b0, 0)
        b0_1, b1_1 = _ld_ring_v2_u32_offset(cons_b1, 0)
        b0_2, b1_2 = _ld_ring_v2_u32_offset(cons_b2, 0)
        for split in cutlass.range(self.splits, unroll=1):
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < num_kb:
                    scale = _side_value(scales.iterator.toint(), kb)
                    acc.fill(Float32(0.0))
                    cons_parity = step_k128 & Int32(1)
                    for sub in cutlass.range_constexpr(4):
                        s_off = sub * _P128X96_STAGE_BYTES
                        nb0_0, nb1_0 = _ld_ring_v2_u32_offset(cons_b0, s_off + 3072)
                        nb0_1, nb1_1 = _ld_ring_v2_u32_offset(cons_b1, s_off + 3072)
                        nb0_2, nb1_2 = _ld_ring_v2_u32_offset(cons_b2, s_off + 3072)
                        self._mma_128x96_dk(
                            acc, a_frag, b0_0, b1_0, b0_1, b1_1, b0_2, b1_2,
                            True, cons_a_base1, s_off,
                        )
                        if cutlass.const_expr(sub < 3):
                            ns_off = (sub + 1) * _P128X96_STAGE_BYTES
                            _mbar_wait_ticks(bar_full + Int32((sub + 1) * 8), cons_parity)
                            b0_0, b1_0 = _ld_ring_v2_u32_offset(cons_b0, ns_off)
                            b0_1, b1_1 = _ld_ring_v2_u32_offset(cons_b1, ns_off)
                            b0_2, b1_2 = _ld_ring_v2_u32_offset(cons_b2, ns_off)
                            self._mma_128x96_dk(
                                acc, a_frag, nb0_0, nb1_0, nb0_1, nb1_1, nb0_2, nb1_2,
                                True, cons_a_base0, ns_off,
                            )
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                        else:
                            self._mma_128x96_last_scaled(
                                total, acc, a_frag, nb0_0, nb1_0, nb0_1, nb1_1, nb0_2, nb1_2, scale,
                            )
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                            step_k128 += Int32(1)
                            if kb + Int32(1) < num_kb:
                                _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
                                for m_local in cutlass.range_constexpr(4):
                                    a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                                        ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
                                    )
                                b0_0, b1_0 = _ld_ring_v2_u32_offset(cons_b0, 0)
                                b0_1, b1_1 = _ld_ring_v2_u32_offset(cons_b1, 0)
                                b0_2, b1_2 = _ld_ring_v2_u32_offset(cons_b2, 0)
                            for m_local in cutlass.range_constexpr(4):
                                for v in cutlass.range_constexpr(4):
                                    total[m_local, 2, v] = total[m_local, 2, v] + acc[m_local, 2, v] * scale
            if cutlass.const_expr(self.splits > 1):
                cons_sc_base = ring + Int32(_P128X96_SC_OFF) + Int32(cute.arch.thread_idx()[0]) * Int32(8)
                if split == Int32(0):
                    for m_local in cutlass.range_constexpr(_P128X96_SC_M_START):
                        for n in cutlass.range_constexpr(3):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(Float32(0.0), total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128X96_SC_M_START):
                        m_idx = _P128X96_SC_M_START + sc_idx
                        for n in cutlass.range_constexpr(3):
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 6 + n * 2) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 0]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 6 + n * 2 + 1) * 2048,
                                add_rn_f32(Float32(0.0), total[m_idx, n, 2]),
                                add_rn_f32(Float32(0.0), total[m_idx, n, 3]),
                            )
                elif split < Int32(self.splits - 1):
                    for m_local in cutlass.range_constexpr(_P128X96_SC_M_START):
                        for n in cutlass.range_constexpr(3):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(out_lo[m_local, n, v], total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128X96_SC_M_START):
                        m_idx = _P128X96_SC_M_START + sc_idx
                        sc_frag = cute.make_rmem_tensor((3, 4), Float32)
                        for n in cutlass.range_constexpr(3):
                            sc_frag[n, 0], sc_frag[n, 1] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 6 + n * 2) * 2048)
                            sc_frag[n, 2], sc_frag[n, 3] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 6 + n * 2 + 1) * 2048)
                        for n in cutlass.range_constexpr(3):
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 6 + n * 2) * 2048,
                                add_rn_f32(sc_frag[n, 0], total[m_idx, n, 0]),
                                add_rn_f32(sc_frag[n, 1], total[m_idx, n, 1]),
                            )
                            st_shared_v2_f32_offset(
                                cons_sc_base, (sc_idx * 6 + n * 2 + 1) * 2048,
                                add_rn_f32(sc_frag[n, 2], total[m_idx, n, 2]),
                                add_rn_f32(sc_frag[n, 3], total[m_idx, n, 3]),
                            )
                else:
                    for m_local in cutlass.range_constexpr(_P128X96_SC_M_START):
                        for n in cutlass.range_constexpr(3):
                            for v in cutlass.range_constexpr(4):
                                out_lo[m_local, n, v] = add_rn_f32(out_lo[m_local, n, v], total[m_local, n, v])
                    for sc_idx in cutlass.range_constexpr(4 - _P128X96_SC_M_START):
                        m_idx = _P128X96_SC_M_START + sc_idx
                        sc_frag = cute.make_rmem_tensor((3, 4), Float32)
                        for n in cutlass.range_constexpr(3):
                            sc_frag[n, 0], sc_frag[n, 1] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 6 + n * 2) * 2048)
                            sc_frag[n, 2], sc_frag[n, 3] = ld_shared_v2_f32_offset(cons_sc_base, (sc_idx * 6 + n * 2 + 1) * 2048)
                        for n in cutlass.range_constexpr(3):
                            total[m_idx, n, 0] = add_rn_f32(sc_frag[n, 0], total[m_idx, n, 0])
                            total[m_idx, n, 1] = add_rn_f32(sc_frag[n, 1], total[m_idx, n, 1])
                            total[m_idx, n, 2] = add_rn_f32(sc_frag[n, 2], total[m_idx, n, 2])
                            total[m_idx, n, 3] = add_rn_f32(sc_frag[n, 3], total[m_idx, n, 3])
        m0, col0 = _p128x96_origin(task, self.n // 128, m_split, part_96_groups, n96_full, m_main)
        output_ptr = output.iterator.toint()
        tid_out = Int32(cute.arch.thread_idx()[0])
        lane_out = tid_out & Int32(31)
        cw_out = tid_out >> Int32(5)
        row_base = m0 + (cw_out >> Int32(2)) * Int32(64) + (lane_out >> Int32(2))
        if cutlass.const_expr(self.fitq is not None):
            _fitq96_epilogue(
                total, out_lo, payload_t.iterator.toint() + Int64(self.row_scale_offset), output_ptr,
                row_base, col0, cw_out, lane_out, rows, self.n, self.splits, self.fitq_srow_bytes,
                self.output_unit_bits, self.fitq == FITQ_PLAIN8,
            )
        else:
            col_base = col0 + (cw_out & Int32(3)) * Int32(24) + (lane_out & Int32(3)) * Int32(2)
            out_col_base = output_ptr + col_base.to(Int64) * Int64(4)
            for m_local in cutlass.range_constexpr(4):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if row0 < rows:
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(3):
                        if cutlass.const_expr(self.splits <= 1):
                            v0, v1 = add_rn_f32(Float32(0.0), total[m_local, n, 0]), add_rn_f32(Float32(0.0), total[m_local, n, 1])
                        elif cutlass.const_expr(m_local < _P128X96_SC_M_START):
                            v0, v1 = out_lo[m_local, n, 0], out_lo[m_local, n, 1]
                        else:
                            v0, v1 = total[m_local, n, 0], total[m_local, n, 1]
                        if cutlass.const_expr(self.n % 96 != 0):
                            if col_base + Int32(n * 8) < Int32(self.n):
                                _st_global_cs_v2_f32_offset(r0_addr, n * 32, v0, v1)
                        else:
                            _st_global_cs_v2_f32_offset(r0_addr, n * 32, v0, v1)
                if row1 < rows:
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for n in cutlass.range_constexpr(3):
                        if cutlass.const_expr(self.splits <= 1):
                            v2, v3 = add_rn_f32(Float32(0.0), total[m_local, n, 2]), add_rn_f32(Float32(0.0), total[m_local, n, 3])
                        elif cutlass.const_expr(m_local < _P128X96_SC_M_START):
                            v2, v3 = out_lo[m_local, n, 2], out_lo[m_local, n, 3]
                        else:
                            v2, v3 = total[m_local, n, 2], total[m_local, n, 3]
                        if cutlass.const_expr(self.n % 96 != 0):
                            if col_base + Int32(n * 8) < Int32(self.n):
                                _st_global_cs_v2_f32_offset(r1_addr, n * 32, v2, v3)
                        else:
                            _st_global_cs_v2_f32_offset(r1_addr, n * 32, v2, v3)
        return step_k128

    @cute.kernel
    def prefill_128x96_swizzled(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        output: cute.Tensor, rows: Int32, rotation_id: Int32,
        m_split: Int32, part_96_groups: Int32, n96_full: Int32, m_main: Int32,
        total_tasks: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p128x96_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_P128X96_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P128X96_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P128X96_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(
                88 if cutlass.const_expr(self.fitq is not None) else _P128X96_PRODUCER_REGS
            )
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            dk_w = pw >> Int32(1)
            c_base = (pw & Int32(1)) * Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_WS_A_STAGE_BYTES) + dk_w * Int32(3072) + c_base * Int32(512) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            step = Int32(cute.arch.grid_dim()[0])
            p_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            started = Int32(0)
            while p_task < total_tasks:
                m0, col0 = _p128x96_origin(p_task, self.n // 128, m_split, part_96_groups, n96_full, m_main)
                step_k128, started = self._produce_128x96_tile(
                    m0, col0, x_addr, payload_ptr, rows, dk_w, c_base, lane, r_p, c_p,
                    smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                p_task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(
                208 if cutlass.const_expr(self.fitq is not None) else _P128X96_CONSUMER_REGS
            )
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            n8_0 = n_warp * Int32(3)
            n8_1 = n8_0 + Int32(1)
            n8_2 = n8_0 + Int32(2)
            cons_b0 = ring + Int32(_WS_A_STAGE_BYTES) + (n8_0 >> Int32(1)) * Int32(512) + lane * Int32(16) + (n8_0 & Int32(1)) * Int32(8)
            cons_b1 = ring + Int32(_WS_A_STAGE_BYTES) + (n8_1 >> Int32(1)) * Int32(512) + lane * Int32(16) + (n8_1 & Int32(1)) * Int32(8)
            cons_b2 = ring + Int32(_WS_A_STAGE_BYTES) + (n8_2 >> Int32(1)) * Int32(512) + lane * Int32(16) + (n8_2 & Int32(1)) * Int32(8)
            total = cute.make_rmem_tensor((4, 3, 4), Float32)
            out_lo = cute.make_rmem_tensor((_P128X96_SC_M_START if self.splits > 1 else 1, 3, 4), Float32)
            c_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            while c_task < total_tasks:
                if cutlass.const_expr(self.fitq is not None):
                    step_k128 = self._consume_128x96_tile(
                        total, out_lo, c_task, m_split, part_96_groups, n96_full, m_main,
                        scales, output, rows, ring, cons_a_base0, cons_a_base1,
                        cons_b0, cons_b1, cons_b2, step_k128, payload,
                    )
                else:
                    step_k128 = self._consume_128x96_tile(
                        total, out_lo, c_task, m_split, part_96_groups, n96_full, m_main,
                        scales, output, rows, ring, cons_a_base0, cons_a_base1,
                        cons_b0, cons_b1, cons_b2, step_k128,
                    )
                c_task += Int32(cute.arch.grid_dim()[0])

    # ------------------------------------------------------------------ #
    # 3. BM=64, BN=64 (4-stage, 2 CTAs/SM, 4-sub K128 prefetch + split-K)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _mma_64_last_scaled(
        self, total: cute.Tensor, acc: cute.Tensor, a_frag: cute.Tensor,
        b_frag: cute.Tensor, scale: Float32,
    ):
        for m_local in cutlass.range_constexpr(2):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3],
                a0, a1, a2, a3, b_frag[0, 0], b_frag[0, 1],
            )
            acc[m_local, 0, 0], acc[m_local, 0, 1], acc[m_local, 0, 2], acc[m_local, 0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3],
                a0, a1, a2, a3, b_frag[0, 2], b_frag[0, 3],
            )
            acc[m_local, 1, 0], acc[m_local, 1, 1], acc[m_local, 1, 2], acc[m_local, 1, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3],
                a0, a1, a2, a3, b_frag[1, 0], b_frag[1, 1],
            )
            acc[m_local, 2, 0], acc[m_local, 2, 1], acc[m_local, 2, 2], acc[m_local, 2, 3] = d0, d1, d2, d3
            for n in cutlass.range_constexpr(2):
                for v in cutlass.range_constexpr(4):
                    total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                acc[m_local, 3, 0], acc[m_local, 3, 1], acc[m_local, 3, 2], acc[m_local, 3, 3],
                a0, a1, a2, a3, b_frag[1, 2], b_frag[1, 3],
            )
            acc[m_local, 3, 0], acc[m_local, 3, 1], acc[m_local, 3, 2], acc[m_local, 3, 3] = d0, d1, d2, d3

    @cute.jit
    def _produce_64_tile(
        self, m_block: Int32, nb64: Int32, split_begin: Int32, split_count: Int32,
        x_addr: Int64, payload_ptr: Int64, rows: Int32, pw: Int32, lane: Int32,
        r_p: Int32, c_p: Int32, smem_a_base: Int32, prod_b_base: Int32,
        bar_full: Int32, bar_empty: Int32, step_k128: Int32, started: Int32,
    ):
        m_row0 = m_block * Int32(64) + r_p
        kb_start = split_begin * Int32(8)
        kb_end = min(Int32(self.k // 128), (split_begin + split_count) * Int32(8))
        kb_count = kb_end - kb_start
        x0 = x_addr + (m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(8)).to(Int64)) * Int64(2) + kb_start.to(Int64) * Int64(256)
        x1 = x0 + Int64(32 * self.k * 2)
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        tile_bytes = 32 * self.bits
        kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
        nb128 = nb64 >> Int32(1)
        half_n = nb64 & Int32(1)
        unit_stride = 64 if self.input_units else (self.k // 16 * 8)
        if cutlass.const_expr(self.fitq is not None):
            lane_byte, second_delta = _fitq_lane_byte(lane, self.fitq)
            consts = _fitq_lane_consts(lane, self.fitq)
        else:
            prev_lane, lane_byte, shift, lane_r = _trellis_lane_params(lane, self.bits)
        p0 = (
            payload_ptr
            + (nb128.to(Int64) * Int64(unit_stride) + (half_n * Int32(4) + pw).to(Int64)) * Int64(tile_bytes)
            + kb_start.to(Int64) * kb_byte_stride
            + lane_byte.to(Int64)
        )
        if cutlass.const_expr(self.fitq is not None):
            w_w = cute.make_rmem_tensor((4, 2, _fitq_n_words(self.fitq)), Uint32)
            cur_w = cute.make_rmem_tensor((2, _fitq_n_words(self.fitq)), Uint32)
        else:
            w_u0 = cute.make_rmem_tensor((4, 2), Uint32)
            w_u1 = cute.make_rmem_tensor((4, 2), Uint32)
            cur_u0 = cute.make_rmem_tensor(2, Uint32)
            cur_u1 = cute.make_rmem_tensor(2, Uint32)
        # Prefetch a full K128 (4 subs = 8 tiles) ahead to hide cold-L2 DRAM latency.
        for s in cutlass.range_constexpr(4):
            for dk in cutlass.range_constexpr(2):
                if cutlass.const_expr(self.fitq is not None):
                    _fitq_put(w_w, (s, dk), _fitq_load_tile(p0, ((2 * s + dk) * 8) * tile_bytes, second_delta, self.fitq))
                else:
                    u0, u1 = _load_trellis_words(p0, ((2 * s + dk) * 8) * tile_bytes, self.bits)
                    w_u0[s, dk], w_u1[s, dk] = u0, u1
        for kb_rel in cutlass.range(kb_count, unroll=1):
            kb = kb_start + kb_rel
            p0_next = p0 + kb_byte_stride
            has_next = kb + Int32(1) < kb_end
            prod_parity = (step_k128 & Int32(1)) ^ Int32(1)
            for sub in cutlass.range_constexpr(4):
                s_off = sub * _P64_STAGE_BYTES
                for dk in cutlass.range_constexpr(2):
                    if cutlass.const_expr(self.fitq is not None):
                        _fitq_put(cur_w, (dk,), _fitq_get(w_w, (sub, dk), self.fitq))
                    else:
                        cur_u0[dk], cur_u1[dk] = w_u0[sub, dk], w_u1[sub, dk]
                if has_next:
                    for dk in cutlass.range_constexpr(2):
                        if cutlass.const_expr(self.fitq is not None):
                            _fitq_put(w_w, (sub, dk), _fitq_load_tile(
                                p0_next, ((2 * sub + dk) * 8) * tile_bytes, second_delta, self.fitq))
                        else:
                            u0, u1 = _load_trellis_words(p0_next, ((2 * sub + dk) * 8) * tile_bytes, self.bits)
                            w_u0[sub, dk], w_u1[sub, dk] = u0, u1
                _mbar_wait_ticks(bar_empty + Int32(sub * 8), prod_parity)
                _cp_async4_x2_commit(smem_a_base, s_off, x0, x1, sub * 64, sz0, sz1)
                for dk in cutlass.range_constexpr(2):
                    if cutlass.const_expr(self.fitq is not None):
                        b0, b1, b2, b3 = _fitq_dequant_bf16_tile(_fitq_get(cur_w, (dk,), self.fitq), consts, self.fitq)
                    else:
                        b0, b1, b2, b3 = _dequant_bf16_tile(cur_u0[dk], cur_u1[dk], prev_lane, shift, lane_r, self.bits, self.mul1)
                    _st_shared_v4_u32_offset(prod_b_base, s_off + dk * 2048, b0, b1, b2, b3)
                prev_bar = Int32(((sub - 1) & 3) * 8)
                if cutlass.const_expr(sub == 0):
                    if started > Int32(0):
                        _cp_async_wait_n(1)
                        _mbar_arrive(bar_full + prev_bar)
                    started = Int32(1)
                else:
                    _cp_async_wait_n(1)
                    _mbar_arrive(bar_full + prev_bar)
            p0 = p0_next
            x0 = x0 + Int64(256)
            x1 = x1 + Int64(256)
            step_k128 += Int32(1)
        return step_k128, started

    @cute.jit
    def _mma_64_dk_step(
        self, acc: cute.Tensor, a_frag: cute.Tensor, b_frag: cute.Tensor,
        load_next_a: cutlass.Constexpr, a_next_base: Int32, a_next_off: int,
    ):
        for m_local in cutlass.range_constexpr(2):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            for j in cutlass.range_constexpr(2):
                n0, n1 = 2 * j, 2 * j + 1
                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                    acc[m_local, n0, 0], acc[m_local, n0, 1], acc[m_local, n0, 2], acc[m_local, n0, 3],
                    a0, a1, a2, a3, b_frag[j, 0], b_frag[j, 1],
                )
                acc[m_local, n0, 0], acc[m_local, n0, 1], acc[m_local, n0, 2], acc[m_local, n0, 3] = d0, d1, d2, d3
                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                    acc[m_local, n1, 0], acc[m_local, n1, 1], acc[m_local, n1, 2], acc[m_local, n1, 3],
                    a0, a1, a2, a3, b_frag[j, 2], b_frag[j, 3],
                )
                acc[m_local, n1, 0], acc[m_local, n1, 1], acc[m_local, n1, 2], acc[m_local, n1, 3] = d0, d1, d2, d3
            if cutlass.const_expr(load_next_a):
                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_next_base, a_next_off + m_local * 1024)
                a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = na0, na1, na2, na3

    @cute.jit
    def _consume_64_tile(
        self, total: cute.Tensor, grand: cute.Tensor, tid: Int32, m_block: Int32, nb64: Int32,
        split_begin: Int32, split_count: Int32, to_partial: cutlass.Constexpr,
        scales_ptr: Int64, dst_ptr: Int64, rows: Int32,
        cons_a_base0: Int32, cons_a_base1: Int32, cons_b_base: Int32,
        bar_full: Int32, bar_empty: Int32, step_k128: Int32,
        payload_t=None,
    ) -> Int32:
        a_frag = cute.make_rmem_tensor((2, 4), Uint32)
        b0 = cute.make_rmem_tensor((2, 4), Uint32)
        b1 = cute.make_rmem_tensor((2, 4), Uint32)
        acc = cute.make_rmem_tensor((2, 4, 4), Float32)
        num_kb_total = Int32(self.k // 128)
        kb_end = min(num_kb_total, (split_begin + split_count) * Int32(8))
        if cutlass.const_expr(not to_partial):
            grand.fill(Float32(0.0))
        _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
        for m_local in cutlass.range_constexpr(2):
            a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
            )
        b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base, 0)
        b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base, 512)
        for s_rel in cutlass.range(split_count, unroll=1):
            split = split_begin + s_rel
            total.fill(Float32(0.0))
            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < kb_end:
                    scale = _side_value(scales_ptr, kb)
                    acc.fill(Float32(0.0))
                    cons_parity = step_k128 & Int32(1)
                    for sub in cutlass.range_constexpr(4):
                        s_off = sub * _P64_STAGE_BYTES
                        b1[0, 0], b1[0, 1], b1[0, 2], b1[0, 3] = _ld_ring_v4_u32_offset(cons_b_base, s_off + 2048)
                        b1[1, 0], b1[1, 1], b1[1, 2], b1[1, 3] = _ld_ring_v4_u32_offset(cons_b_base, s_off + 2560)
                        self._mma_64_dk_step(acc, a_frag, b0, True, cons_a_base1, s_off)
                        if cutlass.const_expr(sub < 3):
                            ns_off = (sub + 1) * _P64_STAGE_BYTES
                            _mbar_wait_ticks(bar_full + Int32((sub + 1) * 8), cons_parity)
                            b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base, ns_off)
                            b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base, ns_off + 512)
                            self._mma_64_dk_step(acc, a_frag, b1, True, cons_a_base0, ns_off)
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                        else:
                            self._mma_64_last_scaled(total, acc, a_frag, b1, scale)
                            _mbar_arrive(bar_empty + Int32(sub * 8))
                            step_k128 += Int32(1)
                            if kb + Int32(1) < kb_end:
                                _mbar_wait_ticks(bar_full, step_k128 & Int32(1))
                                b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base, 0)
                                b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base, 512)
                                for m_local in cutlass.range_constexpr(2):
                                    a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                                        ldmatrix_m8n8x4_b16_offset(cons_a_base0, m_local * 1024)
                                    )
                            for m_local in cutlass.range_constexpr(2):
                                for n_rel in cutlass.range_constexpr(2):
                                    n = 2 + n_rel
                                    for v in cutlass.range_constexpr(4):
                                        total[m_local, n, v] = total[m_local, n, v] + acc[m_local, n, v] * scale
            if cutlass.const_expr(not to_partial):
                for m_local in cutlass.range_constexpr(2):
                    for n in cutlass.range_constexpr(4):
                        for v in cutlass.range_constexpr(4):
                            grand[m_local, n, v] = add_rn_f32(grand[m_local, n, v], total[m_local, n, v])
        lane_out = tid & Int32(31)
        cw_out = tid >> Int32(5)
        row_base = m_block * Int32(64) + (cw_out >> Int32(1)) * Int32(32) + (lane_out >> Int32(2))
        col_base = nb64 * Int32(64) + (cw_out & Int32(1)) * Int32(32) + (lane_out & Int32(3)) * Int32(2)
        if cutlass.const_expr(self.fitq is not None):
            # FITQ 2.0 (option C): the lane's outputs of n16 tile j are 16j + 4c .. +3, one 16-byte quad per row
            # (plain8: MC's pairs).
            col_q = nb64 * Int32(64) + (cw_out & Int32(1)) * Int32(32) + (lane_out & Int32(3)) * Int32(_fitq_lane_cols(self.fitq))
        if cutlass.const_expr(to_partial and self.fitq is not None):
            row_stride_elems = Int64(self.splits * self.n)
            split_off_q = Int64((split_begin.to(Int64) * Int64(self.n) + col_q.to(Int64)) * Int64(4))
            for m_local in cutlass.range_constexpr(2):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if row0 < rows:
                    r0_addr = dst_ptr + row0.to(Int64) * row_stride_elems * Int64(4) + split_off_q
                    for j in cutlass.range_constexpr(2):
                        _st_fitq_quad(r0_addr, j * 64, _fitq_quad(total, m_local, j, 0, None, False), self.fitq == FITQ_PLAIN8, False)
                if row1 < rows:
                    r1_addr = dst_ptr + row1.to(Int64) * row_stride_elems * Int64(4) + split_off_q
                    for j in cutlass.range_constexpr(2):
                        _st_fitq_quad(r1_addr, j * 64, _fitq_quad(total, m_local, j, 2, None, False), self.fitq == FITQ_PLAIN8, False)
        elif cutlass.const_expr(to_partial):
            row_stride_elems = Int64(self.splits * self.n)
            split_off_bytes = Int64((split_begin.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4))
            for m_local in cutlass.range_constexpr(2):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if row0 < rows:
                    r0_addr = dst_ptr + row0.to(Int64) * row_stride_elems * Int64(4) + split_off_bytes
                    for n in cutlass.range_constexpr(4):
                        _st_global_v2_f32_offset(r0_addr, n * 32, total[m_local, n, 0], total[m_local, n, 1])
                if row1 < rows:
                    r1_addr = dst_ptr + row1.to(Int64) * row_stride_elems * Int64(4) + split_off_bytes
                    for n in cutlass.range_constexpr(4):
                        _st_global_v2_f32_offset(r1_addr, n * 32, total[m_local, n, 2], total[m_local, n, 3])
        else:
            if cutlass.const_expr(self.fitq is not None):
                out_q_base = dst_ptr + col_q.to(Int64) * Int64(4)
                srow_ptr = payload_t.iterator.toint() + Int64(self.row_scale_offset)
                sc = cute.make_rmem_tensor((2, 4), Float32)
                for j in cutlass.range_constexpr(2):
                    sc[j, 0], sc[j, 1], sc[j, 2], sc[j, 3] = _fitq_scale_quad(
                        srow_ptr, col_q + Int32(16 * j), self.fitq_srow_bytes, self.output_unit_bits,
                        self.fitq == FITQ_PLAIN8,
                    )
                for m_local in cutlass.range_constexpr(2):
                    row0 = row_base + Int32(m_local * 16)
                    row1 = row0 + Int32(8)
                    if row0 < rows:
                        r0_addr = out_q_base + row0.to(Int64) * Int64(self.n * 4)
                        for j in cutlass.range_constexpr(2):
                            _st_fitq_quad(r0_addr, j * 64, _fitq_quad(grand, m_local, j, 0, sc, False), self.fitq == FITQ_PLAIN8)
                    if row1 < rows:
                        r1_addr = out_q_base + row1.to(Int64) * Int64(self.n * 4)
                        for j in cutlass.range_constexpr(2):
                            _st_fitq_quad(r1_addr, j * 64, _fitq_quad(grand, m_local, j, 2, sc, False), self.fitq == FITQ_PLAIN8)
            else:
                out_col_base = dst_ptr + col_base.to(Int64) * Int64(4)
                for m_local in cutlass.range_constexpr(2):
                    row0 = row_base + Int32(m_local * 16)
                    row1 = row0 + Int32(8)
                    if row0 < rows:
                        r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                        for n in cutlass.range_constexpr(4):
                            _st_global_cs_v2_f32_offset(r0_addr, n * 32, grand[m_local, n, 0], grand[m_local, n, 1])
                    if row1 < rows:
                        r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                        for n in cutlass.range_constexpr(4):
                            _st_global_cs_v2_f32_offset(r1_addr, n * 32, grand[m_local, n, 2], grand[m_local, n, 3])
        return step_k128

    @cute.kernel
    def prefill_64_swizzled(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        output: cute.Tensor, rows: Int32, rotation_id: Int32,
        group_m: Int32, prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p64_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_P64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P64_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P64_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_P64_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_P64_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        m_tiles = (rows + Int32(63)) // Int32(64)
        n64_tiles = Int32(self.n // 64)
        n128_tiles = Int32(self.n // 128)
        total_tasks = (
            (m_main * n128_tiles - prefix_128) * Int32(4) + (m_tiles - m_main * Int32(2)) * n64_tiles
            if prefix_128 > Int32(0)
            else m_tiles * n64_tiles
        )
        step_k128 = Int32(0)
        if tid >= Int32(_P64_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_P64_PRODUCER_REGS)
            ptid = tid - Int32(_P64_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_P64_A_STAGE_BYTES) + pw * Int32(512) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            started = Int32(0)
            while task < total_tasks:
                m_block, nb64 = _p64_task_tile(
                    task, m_tiles, n64_tiles, group_m, prefix_128, m_main, swizzle_128,
                )
                step_k128, started = self._produce_64_tile(
                    m_block, nb64, Int32(0), Int32(self.splits), x_addr, payload_ptr, rows,
                    pw, lane, r_p, c_p, smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(_P64_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(1)
            n_warp = cw & Int32(1)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(2048) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            cons_b_base = ring + Int32(_P64_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            scales_ptr = scales.iterator.toint()
            output_ptr = output.iterator.toint()
            total = cute.make_rmem_tensor((2, 4, 4), Float32)
            grand = cute.make_rmem_tensor((2, 4, 4), Float32)
            while task < total_tasks:
                m_block, nb64 = _p64_task_tile(
                    task, m_tiles, n64_tiles, group_m, prefix_128, m_main, swizzle_128,
                )
                if cutlass.const_expr(self.fitq is not None):
                    step_k128 = self._consume_64_tile(
                        total, grand, tid, m_block, nb64, Int32(0), Int32(self.splits), False,
                        scales_ptr, output_ptr, rows,
                        cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty, step_k128,
                        payload,
                    )
                else:
                    step_k128 = self._consume_64_tile(
                        total, grand, tid, m_block, nb64, Int32(0), Int32(self.splits), False,
                        scales_ptr, output_ptr, rows,
                        cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty, step_k128,
                    )
                task += step

    @cute.kernel
    def prefill_64_splitk(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, rows: Int32, rotation_id: Int32, group_m: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p64_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_P64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _P64_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_P64_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_P64_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_P64_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        m_tiles = (rows + Int32(63)) // Int32(64)
        n64_tiles = Int32(self.n // 64)
        tile_count = m_tiles * n64_tiles
        total_tasks = tile_count * Int32(self.splits)
        step_k128 = Int32(0)
        if tid >= Int32(_P64_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_P64_PRODUCER_REGS)
            ptid = tid - Int32(_P64_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_P64_A_STAGE_BYTES) + pw * Int32(512) + lane * Int32(16)
            x_addr = inputs[rotation_id]
            payload_ptr = payload.iterator.toint()
            started = Int32(0)
            while task < total_tasks:
                split_idx = task // tile_count
                tile_id = task - split_idx * tile_count
                m_block, nb64 = _swizzle_m_nb(tile_id, m_tiles, n64_tiles, group_m)
                step_k128, started = self._produce_64_tile(
                    m_block, nb64, split_idx, Int32(1), x_addr, payload_ptr, rows,
                    pw, lane, r_p, c_p, smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                _mbar_arrive(bar_full + Int32(24))
        else:
            cute.arch.warpgroup_reg_alloc(_P64_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(1)
            n_warp = cw & Int32(1)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(2048) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            cons_b_base = ring + Int32(_P64_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            scales_ptr = scales.iterator.toint()
            partial_ptr = partial.iterator.toint()
            total = cute.make_rmem_tensor((2, 4, 4), Float32)
            grand = cute.make_rmem_tensor((1, 1, 1), Float32)
            while task < total_tasks:
                split_idx = task // tile_count
                tile_id = task - split_idx * tile_count
                m_block, nb64 = _swizzle_m_nb(tile_id, m_tiles, n64_tiles, group_m)
                step_k128 = self._consume_64_tile(
                    total, grand, tid, m_block, nb64, split_idx, Int32(1), True,
                    scales_ptr, partial_ptr, rows,
                    cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty, step_k128,
                )
                task += step
