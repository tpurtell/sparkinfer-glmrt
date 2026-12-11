"""K3 dense-MLA prefill that reads K1 asymmetric int latent records natively.

The query-tiled twin of ``_prefill_fp8`` (its unified four-query tile) for the
payload-first ``i8`` / ``i4`` MLA records of ``kv_int_quant``:

    [latent codes][RoPE tail (BF16 or u8)][FP16 group-64 scales]
    [RoPE FP32 scale+offset when u8][group-64 zero points][pad]

Arithmetic is BF16 tensor-core math with exact widening.  QK feeds the exact
``code - zp`` (at most nine significant bits) as the BF16 B operand and applies
the FP16 group-64 scale to each group's FP32 partial, so the score carries no
key rounding.  PV dequantizes each value to ``bf16((code - zp) * scale)`` in
registers with the per-candidate scale and zero point, the same value the
shared widening reader stages.  A u8 RoPE tail is ``bf16(fma(code, s, o))``.
INT4 codes skip FP32 altogether: a nibble is placed straight into a BF16
mantissa and the zero point, scale and rounding are packed BF16 operations
(the scale split into its BF16 half and exact residual so the product is still
rounded once).

Four query rows share every gathered half chunk of 32 records.  Each warp
scores eight candidates for its query pair and owns one 64-wide latent group
of the value product for all four rows.  The value bytes of a half chunk are
snapshotted into registers; the record buffer then stages the first half's
BF16 probabilities, the second half's use their own area, and the next gather
overlaps the second half's value product.  A half chunk that reaches past ``cache_length`` is
gathered per record with the request's token zero substituted for the invalid
tail (masked by the consumer, never poisoning PV).

Serves single-split causal extend routes (both full and windowed SWA-512).

Numeric range limits (``use_f16_i8=True`` FP16-operand MMA path):
- Per-head query scaling uses exact IEEE-754 power-of-2 scaling into ``[16, 32)`` so
  BF16-to-FP16 staging preserves every mantissa bit across extreme query magnitudes
  (including ``|Q| > 65504``); within a single head, channels smaller than
  ``~2^-26 * amax`` underflow the shared FP16 exponent.
- Softmax probabilities staged in FP16 flush ``p < 2^-25`` to zero before PV MMA
  (standard FP16 MMA attention bound; negligible unless a flushed key carries extreme
  adversarial value magnitude). Valid subnormal FP16 KV scales down to ``2^-24`` are
  preserved without ``prob * scale`` underflow via per-key exact ``2^14 / 2^-14``
  split-exponent balancing (``prescale_f16_pair_and_neg`` + ``u8x4_to_half2x2``).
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
    cp_async_bulk_g2s_mbar,
    f16_mma_m16n8k16_f32,
    f32_to_raw_bits,
    fmax_f32,
    byte_perm,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m16n16x1_trans_b8,
    ldmatrix_m8n8x4_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_half2,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_f32,
    st_shared_u32,
    st_shared_v4_f32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.attention._shared.kv_int_quant import (
    MlaRecordLayout,
    cvt_f16_bits_to_f32,
    ld_shared_u8_zext,
    ld_shared_u16_zext,
    u8x4_rope_to_bf16x2x2,
)
from b12x.attention._shared.mla.bms import (
    MLA_BMS_HEADER_BYTES,
    MLA_BMS_SCALE_OFFSET,
    mla_bms_header_ptr,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._bms import (
    sealkv_i4x2_scaled_f16bits_to_bf16x2_pair,
    sealkv_i4x8_to_bf16x2x4,
    shfl_idx_quad_u32,
    st_shared_v2_f32,
    vote_ballot_nz_u32,
)

from ._math import (
    bf16x16_reduce_amax,
    coalesced_emit_16x512_u16_from_smem,
    exp2_approx,
    log2_approx,
    prescale_f16_pair_and_neg,
    u8x4_zps_word_to_neg_half2x2,
    u8x4_to_half2x2,
)

LATENT_DIM = 512
ROPE_DIM = 64
QK_DIM = 576
VALUE_DIM = 512
GROUP = 64
HEADS_PER_TILE = 16
QUERY_TILE = 4
HALF_CHUNK = 32
CHUNK = 64
# BF16 query row in shared memory: 576 dims + 8 elements so successive head
# rows rotate across bank groups for ldmatrix (1168 = 9*128 + 16).
Q_ROW_BYTES = QK_DIM * 2 + 16
# One 16-record slab of BF16 probabilities: four queries x sixteen heads.
P_SLAB_BYTES = 2048
P_HALF_BYTES = 2 * P_SLAB_BYTES
# The first half's probabilities and the row sums reuse the record buffer once
# its values are in registers; the second half's get their own area, so the
# buffer is free for the next gather while the value product still runs.
SUM_OFFSET = P_HALF_BYTES
STAGING_BYTES = SUM_OFFSET + 4096
# Cross-warp reductions (64 entries of four floats) borrow whichever staging
# area is idle: the row maxima use the second-half P area between its last read
# and its next write, the final row sums use the record buffer after the last
# gather.  The two gather mbarriers sit in the pad of the first staged query row.
MBAR_OFFSET = QK_DIM * 2
Q_BYTES = QUERY_TILE * HEADS_PER_TILE * Q_ROW_BYTES - (Q_ROW_BYTES - QK_DIM * 2)
# Row 0's pad is safe only because nothing is staged over the Q rows: the query stores stay below
# QK_DIM * 2 in every row, the Q scales use the pads of rows 1..16, and the output is staged in
# the record buffer. Staging over Q would put plain data on live mbarriers (CuteAFD #492, #589).
check_mbarriers_clear_of_data(
    "dense MLA int prefill Q", [("gather", MBAR_OFFSET, MBAR_OFFSET + 16)],
    [(f"Q row {row}", row * Q_ROW_BYTES, row * Q_ROW_BYTES + QK_DIM * 2)
     for row in range(QUERY_TILE * HEADS_PER_TILE)]
    + [("Q scales", 1 * Q_ROW_BYTES + MBAR_OFFSET, 16 * Q_ROW_BYTES + MBAR_OFFSET + 16)],
    total=Q_BYTES,
)
# CuTe DSL reserves a static shared partition next to the dynamic storage.
_STATIC_SMEM = 1024
_MASK = -1.0e30


# The widening helpers below are ``kv_int_quant``'s ``prmt`` widens with the
# zero point passed as its float bias ``2^23 + zp``, hoisted out of the
# per-word conversion.  Results are bit-identical to the ``*_asym_*`` forms.


@dsl_user_op
def _zp_bias(zp: Uint32, *, loc=None, ip=None) -> Float32:
    """``float(2^23 + zp)`` for a zero point below 2^23."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(zp).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 t; or.b32 t, $1, 0x4B000000; mov.b32 $0, t; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u8x4_sub_bias_to_bf16x2x2(word: Uint32, bias: Float32, *, loc=None, ip=None):
    """Four ``u8`` codes to two exact ``bf16x2(code - zp)`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip), Float32(bias).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 m, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, $3;
            sub.f32 f1, f1, $3;
            sub.f32 f2, f2, $3;
            sub.f32 f3, f3, $3;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


# INT4 codes are built directly as BF16: a nibble ``n`` under exponent byte 0x43
# is the value ``128 + n`` and under 0x41 (shifted three bits into the mantissa)
# ``16 + n``, so a zero point biased the same way leaves the exact ``n - zp``
# after one packed BF16 add.  Technique from Entrant A (Neon XHigh), Duel #1 R2.


@dsl_user_op
def _u4x8_sub_zp128_to_bf16x2x4(word: Uint32, zp128: Uint32, *, loc=None, ip=None):
    """Eight packed ``u4`` codes to four exact ``bf16x2(code - zp)`` words.

    ``zp128`` is ``bf16x2(128 + zp, 128 + zp)``.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip), Uint32(zp128).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 xlo, xhi, t01, t23, m, p0, p1, p2, p3;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            prmt.b32 t01, xlo, xhi, 0x5140;
            prmt.b32 t23, xlo, xhi, 0x7362;
            mov.b32 m, 0x43434343;
            prmt.b32 p0, t01, m, 0x4140;
            prmt.b32 p1, t01, m, 0x4342;
            prmt.b32 p2, t23, m, 0x4140;
            prmt.b32 p3, t23, m, 0x4342;
            sub.rn.bf16x2 $0, p0, $5;
            sub.rn.bf16x2 $1, p1, $5;
            sub.rn.bf16x2 $2, p2, $5;
            sub.rn.bf16x2 $3, p3, $5;
        }
        """,
        "=r,=r,=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _bf16x2_split_scales(sc: Uint32, *, loc=None, ip=None):
    """Two packed FP16 scales as ``(bf16x2(s), bf16x2(s - bf16(s)))``.

    The residual of an 11-bit FP16 significand against its BF16 rounding has
    at most four significant bits, so both halves are exact and
    ``hi + lo == s``.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(sc).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 b0, b1;
            .reg .f16 h0, h1;
            .reg .b32 t, r0, r1;
            .reg .f32 s0, s1, f0, f1;
            cvt.u16.u32 b0, $2;
            shr.b32 t, $2, 16;
            cvt.u16.u32 b1, t;
            mov.b16 h0, b0;
            mov.b16 h1, b1;
            cvt.f32.f16 s0, h0;
            cvt.f32.f16 s1, h1;
            cvt.rn.bf16x2.f32 $0, s1, s0;
            shl.b32 r0, $0, 16;
            and.b32 r1, $0, 0xFFFF0000;
            mov.b32 f0, r0;
            mov.b32 f1, r1;
            sub.f32 s0, s0, f0;
            sub.f32 s1, s1, f1;
            cvt.rn.bf16x2.f32 $1, s1, s0;
        }
        """,
        "=&r,=&r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


def _u4x4_cand_to_bf16x2x2_impl(word, zb01, zb89, sh01, sh89, sl01, sl89, *, hi_nibble, loc, ip):
    shift = "shr.b32 sh, $2, 1;" if hi_nibble else "shl.b32 sh, $2, 3;"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (word, zb01, zb89, sh01, sh89, sl01, sl89)],
        f"""
        {{
            .reg .b32 sh, m, d0, d1, t0, t1;
            {shift}
            lop3.b32 sh, sh, 0x78787878, 0x80808080, 0xEA;
            mov.b32 m, 0x00000041;
            prmt.b32 d0, sh, m, 0x4140;
            prmt.b32 d1, sh, m, 0x4342;
            add.rn.bf16x2 d0, d0, $3;
            add.rn.bf16x2 d1, d1, $4;
            mul.rn.bf16x2 t0, d0, $7;
            mul.rn.bf16x2 t1, d1, $8;
            fma.rn.bf16x2 $0, d0, $5, t0;
            fma.rn.bf16x2 $1, d1, $6, t1;
        }}
        """,
        "=r,=r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _u4x4_cand_lo_to_bf16x2x2(word: Uint32, zb01: Uint32, zb89: Uint32, sh01: Uint32,
                               sh89: Uint32, sl01: Uint32, sl89: Uint32, *, loc=None, ip=None):
    """Low nibbles of four records' bytes to two ``bf16x2((code - zp_i) * s_i)`` words.

    ``zb`` is ``bf16x2(-16 - zp)`` and ``(sh, sl)`` the split scale: the exact
    difference times the scale's BF16 half, plus its (few-bit) product with the
    residual, is one fused rounding of the true product, the value the FP32
    dequant rounds to (the residual product can round in its ninth bit, 2^-17
    of the value).
    """
    return _u4x4_cand_to_bf16x2x2_impl(word, zb01, zb89, sh01, sh89, sl01, sl89,
                                       hi_nibble=False, loc=loc, ip=ip)


@dsl_user_op
def _u4x4_cand_hi_to_bf16x2x2(word: Uint32, zb01: Uint32, zb89: Uint32, sh01: Uint32,
                               sh89: Uint32, sl01: Uint32, sl89: Uint32, *, loc=None, ip=None):
    """High-nibble counterpart of ``_u4x4_cand_lo_to_bf16x2x2``."""
    return _u4x4_cand_to_bf16x2x2_impl(word, zb01, zb89, sh01, sh89, sl01, sl89,
                                       hi_nibble=True, loc=loc, ip=ip)


def _u4x4_cand_to_bf16x2x2_bms_impl(
    word, zb01, zb89, sh01, sh89, sl01, sl89, mu_pair, *, hi_nibble, loc, ip
):
    shift = "shr.b32 sh, $2, 1;" if hi_nibble else "shl.b32 sh, $2, 3;"
    h_dup = "{h1, h1}" if hi_nibble else "{h0, h0}"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (word, zb01, zb89, sh01, sh89, sl01, sl89, mu_pair)],
        f"""
        {{
            .reg .b16 h0, h1;
            .reg .b32 sh, m, d0, d1, mu, t0, t1;
            {shift}
            lop3.b32 sh, sh, 0x78787878, 0x80808080, 0xEA;
            mov.b32 m, 0x00000041;
            prmt.b32 d0, sh, m, 0x4140;
            prmt.b32 d1, sh, m, 0x4342;
            mov.b32 {{h0, h1}}, $9;
            mov.b32 mu, {h_dup};
            add.rn.bf16x2 d0, d0, $3;
            add.rn.bf16x2 d1, d1, $4;
            fma.rn.bf16x2 t0, d0, $7, mu;
            fma.rn.bf16x2 t1, d1, $8, mu;
            fma.rn.bf16x2 $0, d0, $5, t0;
            fma.rn.bf16x2 $1, d1, $6, t1;
        }}
        """,
        "=r,=r,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _u4x4_cand_lo_bms_to_bf16x2x2(
    word: Uint32, zb01: Uint32, zb89: Uint32, sh01: Uint32,
    sh89: Uint32, sl01: Uint32, sl89: Uint32, mu_pair: Uint32, *, loc=None, ip=None,
):
    """Low nibbles of four records with fused block-mean addition into ``fma.rn.bf16x2``."""
    return _u4x4_cand_to_bf16x2x2_bms_impl(
        word, zb01, zb89, sh01, sh89, sl01, sl89, mu_pair,
        hi_nibble=False, loc=loc, ip=ip,
    )


@dsl_user_op
def _u4x4_cand_hi_bms_to_bf16x2x2(
    word: Uint32, zb01: Uint32, zb89: Uint32, sh01: Uint32,
    sh89: Uint32, sl01: Uint32, sl89: Uint32, mu_pair: Uint32, *, loc=None, ip=None,
):
    """High-nibble counterpart of ``_u4x4_cand_lo_bms_to_bf16x2x2``."""
    return _u4x4_cand_to_bf16x2x2_bms_impl(
        word, zb01, zb89, sh01, sh89, sl01, sl89, mu_pair,
        hi_nibble=True, loc=loc, ip=ip,
    )


@dsl_user_op
def _u8x4_per_elem_bias_to_bf16x2x2(
    word: Uint32,
    s0: Float32, s1: Float32, s2: Float32, s3: Float32,
    z0: Float32, z1: Float32, z2: Float32, z3: Float32,
    *, loc=None, ip=None,
):
    """Four ``u8`` codes of four records to two ``bf16x2((code - zp_i) * s_i)`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (s0, s1, s2, s3, z0, z1, z2, z3)],
        """
        {
            .reg .b32 m, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, $7;
            sub.f32 f1, f1, $8;
            sub.f32 f2, f2, $9;
            sub.f32 f3, f3, $10;
            mul.rn.f32 f0, f0, $3;
            mul.rn.f32 f1, f1, $4;
            mul.rn.f32 f2, f2, $5;
            mul.rn.f32 f3, f3, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


_BMS_HEADERS = (CHUNK // 16) * MLA_BMS_HEADER_BYTES
# 3-slot cyclic header ring buffer holds the current 2-chunk pair plus next prefetch.
_BMS_HEADER_STAGES = 3
_BMS_PARTIALS_OFFSET = _BMS_HEADER_STAGES * _BMS_HEADERS
# 2-way K-split Q·q_mu partials for 2 chunks (8 blocks):
# [q_pair:2][q_in_pair:2][blk8:8][gid:8][k_half:2] x float2 (8 B) = 4096 B.
_BMS_PARTIALS = 4096


def smem_bytes(record_bytes: int, *, bms: bool = False) -> int:
    """Dynamic shared storage of one tile (the three areas are 16-byte aligned)."""
    return (Q_BYTES + max(HALF_CHUNK * int(record_bytes), STAGING_BYTES) + P_HALF_BYTES
            + (_BMS_PARTIALS_OFFSET + _BMS_PARTIALS if bms else 0))


class DenseMlaIntPrefillKernel:
    def __init__(
        self,
        *,
        num_heads: int,
        kv_layout: MlaRecordLayout,
        page_size: int = 64,
        window_size: int | None = None,
        use_f16_i8: bool = False,
        coalesced_epilogue: bool = False,
        bms: bool = False,
        min_blocks: int = 1,
    ):
        if num_heads % HEADS_PER_TILE:
            raise ValueError("int MLA prefill needs a multiple of sixteen heads")
        if page_size % HALF_CHUNK:
            raise ValueError("a half chunk of 32 records must divide the page")
        lay = kv_layout
        if lay.content_fmt not in ("i8", "i4") or lay.rope_fmt not in ("bf16", "i8"):
            raise ValueError("int MLA prefill reads i8/i4 latents with a BF16 or i8 tail")
        if lay.latent_dim != LATENT_DIM or lay.rope_dim != ROPE_DIM:
            raise ValueError("int MLA prefill requires 512 latent + 64 tail dims")
        if (
            lay.record_bytes % 16
            or lay.rope_payload_offset % 16
            or lay.latent_scales_offset % 16
            or lay.latent_zps_offset % 4
            or lay.latent_zps_offset % 16 not in (0, 8)
            or (lay.latent_zps_offset & ~15) + 16 > lay.record_bytes
            or (lay.rope_fmt == "i8" and lay.rope_meta_offset % 4)
        ):
            raise ValueError("unsupported int MLA record alignment")
        if use_f16_i8 and lay.content_fmt != "i8":
            raise ValueError("use_f16_i8 requires i8 latent records")
        self.bms = bool(bms)
        if self.bms and (page_size != CHUNK or lay.content_fmt != "i4"):
            raise ValueError("MLA block means require 64-row pages of i4 latent records")
        self.kv_layout = lay
        self.num_heads = int(num_heads)
        self.page_size = int(page_size)
        self.window_size = None if window_size is None else int(window_size)
        if self.window_size is not None and self.window_size <= 0:
            raise ValueError("window_size must be positive")
        self.use_f16_i8 = bool(use_f16_i8)
        self.min_blocks = int(min_blocks)
        self.head_tiles = self.num_heads // HEADS_PER_TILE
        self.record_bytes = int(lay.record_bytes)
        self.i4 = lay.content_fmt == "i4"
        self.i8_rope = lay.rope_fmt == "i8"
        self.group_bytes = 32 if self.i4 else 64
        self.rope_offset = int(lay.rope_payload_offset)
        self.rope_meta_offset = int(lay.rope_meta_offset)
        self.scales_offset = int(lay.latent_scales_offset)
        self.zps_offset = int(lay.latent_zps_offset)
        self.kv_bytes = max(HALF_CHUNK * self.record_bytes, STAGING_BYTES)
        self.coalesced_epilogue = (
            (bool(coalesced_epilogue) or self.use_f16_i8)
            and (not self.i4)
            and (self.kv_bytes >= 16384)
        )
        total = smem_bytes(self.record_bytes, bms=self.bms)
        if total + _STATIC_SMEM >= 101376:
            raise ValueError(f"int MLA prefill tile needs {total} bytes of SMEM")

    def _storage(self):
        class Storage:
            pass

        # Sixteen-byte alignment throughout: the last query row carries no pad.
        Storage.__annotations__ = {
            "q": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, Q_BYTES], 16],
            "kv": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.kv_bytes], 16],
            "p": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, P_HALF_BYTES], 16],
        }
        if self.bms:
            Storage.__annotations__["bms"] = cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, _BMS_PARTIALS_OFFSET + _BMS_PARTIALS], 16
            ]
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        q_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        sm_scale_log2: Float32,
        q_stride_row_bytes: Int64,
        page_stride_bytes: Int64,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
        stream: cuda.CUstream,
    ):
        query_tiles = (total_q + batch * Int32(QUERY_TILE - 1)) // Int32(QUERY_TILE)
        self.kernel(
            q_bytes, cache_bytes, page_table, cache_seqlens, cu_seqlens_q,
            output, final_lse, sm_scale_log2, q_stride_row_bytes,
            page_stride_bytes, page_table_stride, total_q, batch,
        ).launch(
            grid=(self.head_tiles, query_tiles, 1),
            block=[256, 1, 1],
            min_blocks_per_mp=self.min_blocks,
            stream=stream,
        )

    # ------------------------------------------------------------------ stage
    @cute.jit
    def _q_scale_addr(self, q_addr: Int32, q_row_slot: Int32, head_idx: Int32) -> Int32:
        """Pad slot of query rows 1..16 (16B each) holding all 64 Float32 Q scales."""
        pad_row = Int32(1) + q_row_slot * Int32(4) + (head_idx >> Int32(2))
        return (
            q_addr
            + pad_row * Int32(Q_ROW_BYTES)
            + Int32(MBAR_OFFSET)
            + (head_idx & Int32(3)) * Int32(4)
        )

    @cute.jit
    def _stage_query(
        self, q_bytes: cute.Tensor, q_addr: Int32, query_row: Int32, head_base: Int32,
        total_q: Int32, tid: Int32, q_stride_row_bytes: Int64,
    ):
        """Stage sixteen BF16 (or dynamic FP16-scaled) heads of four query rows.

        Each 32-dim unit is permuted so the score MMA's k-slots
        (2t, 2t+1, 2t+8, 2t+9) address the dimensions a non-transposed
        ldmatrix delivers to lane ``t`` from the stored codes: four
        consecutive bytes (i8, u8 tail) or eight consecutive nibbles (i4).
        A BF16 tail stays in natural order.
        """
        if cutlass.const_expr(self.use_f16_i8):
            warp_id = tid >> Int32(5)
            lane = tid & Int32(31)
            for h_iter in cutlass.range(8, unroll=1):
                qh = warp_id * Int32(8) + Int32(h_iter)
                group = qh >> Int32(4)
                head = qh & Int32(15)
                row = query_row + group
                if row >= total_q:
                    row = Int32(0)
                src_head = get_ptr_as_int64(
                    q_bytes,
                    row.to(Int64) * q_stride_row_bytes
                    + (head_base + head).to(Int64) * Int64(QK_DIM * 2),
                )
                u0_0, u0_1, u0_2, u0_3 = ld_global_nc_v4_u32(src_head + Int64(lane * 16))
                u1_0, u1_1, u1_2, u1_3 = ld_global_nc_v4_u32(src_head + Int64((lane + Int32(32)) * 16))
                amax = bf16x16_reduce_amax(
                    u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, width=32
                )
                has_nz = amax > Float32(1.0e-35)
                # Exact power-of-2 scaling puts |Q_nope| in [16, 32) so BF16->FP16 loses 0 mantissa bits.
                q_exp_bits = (f32_to_raw_bits(amax) & Uint32(0x7F800000)) - Uint32(4 << 23)
                inv_s = u32_as_f32(Uint32(254 << 23) - q_exp_bits) if has_nz else Float32(0.0)
                q_s = u32_as_f32(q_exp_bits) if has_nz else Float32(0.0)
                if lane == Int32(0):
                    st_shared_f32(self._q_scale_addr(q_addr, group, head), q_s)
                q_row_smem = (
                    q_addr
                    + group * Int32(HEADS_PER_TILE * Q_ROW_BYTES)
                    + head * Int32(Q_ROW_BYTES)
                )
                u_tup = ((u0_0, u0_1, u0_2, u0_3), (u1_0, u1_1, u1_2, u1_3))
                for seg_i in cutlass.range_constexpr(2):
                    v_loc = lane + Int32(seg_i * 32)
                    ub = v_loc >> Int32(2)
                    half_seg = (v_loc >> Int32(1)) & Int32(1)
                    in_half = v_loc & Int32(1)
                    dst_u = q_row_smem + ub * Int32(64) + half_seg * Int32(32) + in_half * Int32(8)
                    w_0, w_1, w_2, w_3 = u_tup[seg_i]
                    st_shared_u32(dst_u, pack_f32x2_to_half2(_bf16_lo(w_0) * inv_s, _bf16_hi(w_0) * inv_s))
                    st_shared_u32(dst_u + Int32(16), pack_f32x2_to_half2(_bf16_lo(w_1) * inv_s, _bf16_hi(w_1) * inv_s))
                    st_shared_u32(dst_u + Int32(4), pack_f32x2_to_half2(_bf16_lo(w_2) * inv_s, _bf16_hi(w_2) * inv_s))
                    st_shared_u32(dst_u + Int32(20), pack_f32x2_to_half2(_bf16_lo(w_3) * inv_s, _bf16_hi(w_3) * inv_s))

            idx_r = tid
            while idx_r < Int32(QUERY_TILE * HEADS_PER_TILE * 8):
                qh = idx_r >> Int32(3)
                rc = idx_r & Int32(7)
                group = qh >> Int32(4)
                head = qh & Int32(15)
                row = query_row + group
                if row >= total_q:
                    row = Int32(0)
                src_r = get_ptr_as_int64(
                    q_bytes,
                    row.to(Int64) * q_stride_row_bytes
                    + (head_base + head).to(Int64) * Int64(QK_DIM * 2)
                    + Int64(LATENT_DIM * 2 + rc * 16),
                )
                r0, r1, r2, r3 = ld_global_nc_v4_u32(src_r)
                dst_rope = (
                    q_addr
                    + group * Int32(HEADS_PER_TILE * Q_ROW_BYTES)
                    + head * Int32(Q_ROW_BYTES)
                    + Int32(LATENT_DIM * 2)
                )
                if cutlass.const_expr(self.i8_rope):
                    ub_loc = rc >> Int32(2)
                    half_seg = (rc >> Int32(1)) & Int32(1)
                    in_half = rc & Int32(1)
                    dst_u = dst_rope + ub_loc * Int32(64) + half_seg * Int32(32) + in_half * Int32(8)
                    st_shared_u32(dst_u, r0)
                    st_shared_u32(dst_u + Int32(16), r1)
                    st_shared_u32(dst_u + Int32(4), r2)
                    st_shared_u32(dst_u + Int32(20), r3)
                else:
                    st_shared_v4_u32(dst_rope + rc * Int32(16), r0, r1, r2, r3)
                idx_r += Int32(256)
        else:
            group = tid >> Int32(6)
            t = tid & Int32(63)
            row = query_row + group
            if row >= total_q:
                row = Int32(0)
            units_per_head = QK_DIM // 32
            latent_units = LATENT_DIM // 32
            unit = t
            while unit < Int32(HEADS_PER_TILE * units_per_head):
                head = unit // Int32(units_per_head)
                ub = unit - head * Int32(units_per_head)
                src = get_ptr_as_int64(
                    q_bytes,
                    row.to(Int64) * q_stride_row_bytes
                    + (head_base + head).to(Int64) * Int64(QK_DIM * 2)
                    + (ub * Int32(64)).to(Int64),
                )
                w0, w1, w2, w3 = ld_global_nc_v4_u32(src)
                w4, w5, w6, w7 = ld_global_nc_v4_u32(src + Int64(16))
                w8, w9, w10, w11 = ld_global_nc_v4_u32(src + Int64(32))
                w12, w13, w14, w15 = ld_global_nc_v4_u32(src + Int64(48))
                dst = (
                    q_addr
                    + group * Int32(HEADS_PER_TILE * Q_ROW_BYTES)
                    + head * Int32(Q_ROW_BYTES)
                    + ub * Int32(64)
                )
                if ub < Int32(latent_units):
                    if cutlass.const_expr(self.i4):
                        st_shared_v4_u32(dst, w0, w4, w8, w12)
                        st_shared_v4_u32(dst + Int32(16), w1, w5, w9, w13)
                        st_shared_v4_u32(dst + Int32(32), w2, w6, w10, w14)
                        st_shared_v4_u32(dst + Int32(48), w3, w7, w11, w15)
                    else:
                        st_shared_v4_u32(dst, w0, w2, w4, w6)
                        st_shared_v4_u32(dst + Int32(16), w1, w3, w5, w7)
                        st_shared_v4_u32(dst + Int32(32), w8, w10, w12, w14)
                        st_shared_v4_u32(dst + Int32(48), w9, w11, w13, w15)
                else:
                    if cutlass.const_expr(self.i8_rope):
                        st_shared_v4_u32(dst, w0, w2, w4, w6)
                        st_shared_v4_u32(dst + Int32(16), w1, w3, w5, w7)
                        st_shared_v4_u32(dst + Int32(32), w8, w10, w12, w14)
                        st_shared_v4_u32(dst + Int32(48), w9, w11, w13, w15)
                    else:
                        st_shared_v4_u32(dst, w0, w1, w2, w3)
                        st_shared_v4_u32(dst + Int32(16), w4, w5, w6, w7)
                        st_shared_v4_u32(dst + Int32(32), w8, w9, w10, w11)
                        st_shared_v4_u32(dst + Int32(48), w12, w13, w14, w15)
                unit += Int32(64)

    # ------------------------------------------------------------------ gather
    @cute.jit
    def _issue_bms_header(
        self,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        table_base: Int64,
        page_stride_bytes: Int64,
        logical_page: Int32,
        hdr_dst: Int32,
        full_mbar,
    ):
        physical = Int32(page_table[table_base + logical_page.to(Int64)])
        hdr_src = mla_bms_header_ptr(
            get_ptr_as_int64(cache_bytes, Int64(0)),
            physical.to(Int64),
            page_stride_bytes,
            Int64(self.page_size),
            Int64(self.record_bytes),
            Int32(0),
        )
        cp_async_bulk_g2s_mbar(
            hdr_dst, hdr_src, Int32(_BMS_HEADERS), shared_ptr_to_u32(full_mbar)
        )

    @cute.jit
    def _issue_kv_half_chunk(
        self,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        table_base: Int64,
        page_stride_bytes: Int64,
        cache_length: Int32,
        token_begin: Int32,
        dst: Int32,
        full_mbar,
        lane: Int32,
        *,
        issue_bms_hdr: cutlass.Constexpr = False,
        hdr_count: Int32 = Int32(0),
        hdr_dst0: Int32 = Int32(0),
        hdr_page0: Int32 = Int32(0),
        hdr_dst1: Int32 = Int32(0),
        hdr_page1: Int32 = Int32(0),
    ):
        rec = self.record_bytes
        if lane == Int32(0):
            tx_bytes = Int32(HALF_CHUNK * rec)
            if cutlass.const_expr(issue_bms_hdr):
                tx_bytes = tx_bytes + hdr_count * Int32(_BMS_HEADERS)
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar, tx_bytes)
        if token_begin + Int32(HALF_CHUNK) <= cache_length:
            if lane == Int32(0):
                page = token_begin // Int32(self.page_size)
                physical = Int32(page_table[table_base + page.to(Int64)])
                src = get_ptr_as_int64(
                    cache_bytes,
                    physical.to(Int64) * page_stride_bytes
                    + (token_begin - page * Int32(self.page_size)).to(Int64) * Int64(rec),
                )
                cp_async_bulk_g2s_mbar(
                    dst, src, Int32(HALF_CHUNK * rec), shared_ptr_to_u32(full_mbar)
                )
        else:
            token = token_begin + lane
            if token >= cache_length:
                token = cache_length - Int32(1) if cache_length > Int32(0) else Int32(0)
            page = token // Int32(self.page_size)
            physical = Int32(page_table[table_base + page.to(Int64)])
            src = get_ptr_as_int64(
                cache_bytes,
                physical.to(Int64) * page_stride_bytes
                + (token - page * Int32(self.page_size)).to(Int64) * Int64(rec),
            )
            cp_async_bulk_g2s_mbar(
                dst + lane * Int32(rec), src, Int32(rec), shared_ptr_to_u32(full_mbar)
            )
        if cutlass.const_expr(issue_bms_hdr):
            if lane == Int32(0):
                if hdr_count > Int32(0):
                    self._issue_bms_header(
                        cache_bytes, page_table, table_base, page_stride_bytes,
                        hdr_page0, hdr_dst0, full_mbar,
                    )
                if hdr_count > Int32(1):
                    self._issue_bms_header(
                        cache_bytes, page_table, table_base, page_stride_bytes,
                        hdr_page1, hdr_dst1, full_mbar,
                    )

    # ------------------------------------------------------------------ math
    @cute.jit
    def _bms_score_slice(
        self, q_addr: Int32, hdr_even: Int32, hdr_odd: Int32, bms_partials: Int32,
        warp_id: Int32, lane: Int32,
    ):
        """Compute 2-chunk (8-block) Q · q_mu via 2-way K-split m16n8k16 (8 HMMAs/chunk)."""
        b_row = lane & Int32(3)
        is_odd_blk = (lane >> Int32(2)) & Int32(1)
        hdr_sel = hdr_odd if is_odd_blk != Int32(0) else hdr_even
        my_scale = ld_shared_u16_zext(
            hdr_sel + b_row * Int32(MLA_BMS_HEADER_BYTES) + Int32(MLA_BMS_SCALE_OFFSET)
        )
        if vote_ballot_nz_u32(my_scale) != Uint32(0):
            q_idx = warp_id >> Int32(1)
            k_half = warp_id & Int32(1)
            gid = lane >> Int32(2)
            tid = lane & Int32(3)
            a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
            a_col_bytes = (lane >> Int32(4)) * Int32(16)
            q_lane = (
                q_addr
                + q_idx * Int32(HEADS_PER_TILE * Q_ROW_BYTES)
                + a_row * Int32(Q_ROW_BYTES)
                + a_col_bytes
            )
            b_col = (lane >> Int32(3)) * Int32(16)
            h_lane_base = hdr_sel + b_row * Int32(MLA_BMS_HEADER_BYTES) + b_col
            p = [Float32(0.0) for _ in range(4)]
            for outer in cutlass.range_constexpr(2):
                slab_k = k_half * Int32(2) + Int32(outer)
                k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(h_lane_base + slab_k * Int32(64))
                k_slab = (k0, k1, k2, k3)
                for j in cutlass.range_constexpr(4):
                    o0, o1, o2, o3 = sealkv_i4x8_to_bf16x2x4(k_slab[j])
                    dims_base = (slab_k * Int32(4) + Int32(j)) * Int32(32)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_lane + dims_base * Int32(2))
                    p[0], p[1], p[2], p[3] = mma_m16n8k16_f32_bf16(
                        p[0], p[1], p[2], p[3], a0, a1, a2, a3, o0, o1,
                    )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                        q_lane + (dims_base + Int32(16)) * Int32(2)
                    )
                    p[0], p[1], p[2], p[3] = mma_m16n8k16_f32_bf16(
                        p[0], p[1], p[2], p[3], a0, a1, a2, a3, o2, o3,
                    )
            blk_ev = tid * Int32(2)
            off_ev = ((q_idx * Int32(8) + blk_ev) * Int32(8) + gid) * Int32(16) + k_half * Int32(8)
            st_shared_v2_f32(bms_partials + off_ev, p[0], p[2])
            st_shared_v2_f32(bms_partials + off_ev + Int32(128), p[1], p[3])

    @cute.jit
    def _fold_bms_scores(
        self, qk_a, qk_b, hdr_cur: Int32, bms_partials: Int32,
        q_pair: Int32, gid: Int32, block: Int32, chunk_parity: Int32,
    ):
        s_bits = ld_shared_u16_zext(
            hdr_cur + block * Int32(MLA_BMS_HEADER_BYTES) + Int32(MLA_BMS_SCALE_OFFSET)
        )
        if s_bits != Uint32(0):
            scale = cvt_f16_bits_to_f32(s_bits)
            blk8 = chunk_parity * Int32(4) + block
            base_a = ((q_pair * Int32(16) + blk8) * Int32(8) + gid) * Int32(16)
            a0_0, a1_0, a0_1, a1_1 = ld_shared_v4_f32(bms_partials + base_a)
            b0_0, b1_0, b0_1, b1_1 = ld_shared_v4_f32(bms_partials + base_a + Int32(1024))
            da0 = (a0_0 + a0_1) * scale
            da1 = (a1_0 + a1_1) * scale
            db0 = (b0_0 + b0_1) * scale
            db1 = (b1_0 + b1_1) * scale
            qk_a[0] = qk_a[0] + da0
            qk_a[1] = qk_a[1] + da0
            qk_a[2] = qk_a[2] + da1
            qk_a[3] = qk_a[3] + da1
            qk_b[0] = qk_b[0] + db0
            qk_b[1] = qk_b[1] + db0
            qk_b[2] = qk_b[2] + db1
            qk_b[3] = qk_b[3] + db1
        return qk_a, qk_b

    @cute.jit
    def _scores(self, q_base_addr: Int32, q_pair: Int32, s_kv: Int32, first_in_half: Int32, lane: Int32):
        """Sixteen heads x 8 candidates for the two queries staged at ``q_base_addr + q_pair``."""
        rec = self.record_bytes
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col_bytes = (lane >> Int32(4)) * Int32(16)
        q_addr = q_base_addr + q_pair * Int32(2 * HEADS_PER_TILE * Q_ROW_BYTES)
        q0_lane = q_addr + a_row * Int32(Q_ROW_BYTES) + a_col_bytes
        q1_lane = q0_lane + Int32(HEADS_PER_TILE * Q_ROW_BYTES)
        b_row = lane & Int32(7)
        b_col = (lane >> Int32(3)) * Int32(16)
        k_lane = s_kv + (first_in_half + b_row) * Int32(rec) + b_col
        # B operand rows are candidates: this lane converts record ``gid``.
        rec_b = s_kv + (first_in_half + gid) * Int32(rec)
        # C columns are candidates 2t, 2t+1: their group scales (8 x FP16).
        rec_c = s_kv + (first_in_half + tid * Int32(2)) * Int32(rec)
        qk0 = [Float32(0.0) for _ in range(4)]
        qk1 = [Float32(0.0) for _ in range(4)]
        if cutlass.const_expr(self.use_f16_i8):
            for slab in cutlass.range_constexpr(8):
                k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + Int32(slab * 64))
                k_slab = (k0, k1, k2, k3)
                neg_g = Uint32(0xE400E400) | (
                    ld_shared_u8_zext(rec_b + Int32(self.zps_offset + slab)) * Uint32(0x00010001)
                )
                part0 = [Float32(0.0) for _ in range(4)]
                part1 = [Float32(0.0) for _ in range(4)]
                for step in cutlass.range_constexpr(4):
                    b0, b1 = u8x4_to_half2x2(k_slab[step], neg_g, neg_g)
                    dims = slab * 64 + step * 16
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(dims * 2))
                    part0[0], part0[1], part0[2], part0[3] = f16_mma_m16n8k16_f32(
                        part0[0], part0[1], part0[2], part0[3], a0, a1, a2, a3, b0, b1,
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q1_lane + Int32(dims * 2))
                    part1[0], part1[1], part1[2], part1[3] = f16_mma_m16n8k16_f32(
                        part1[0], part1[1], part1[2], part1[3], c0, c1, c2, c3, b0, b1,
                    )
                s0 = cvt_f16_bits_to_f32(
                    ld_shared_u16_zext(rec_c + Int32(self.scales_offset + 2 * slab))
                )
                s1 = cvt_f16_bits_to_f32(
                    ld_shared_u16_zext(rec_c + Int32(rec + self.scales_offset + 2 * slab))
                )
                qk0[0] = qk0[0] + part0[0] * s0
                qk0[1] = qk0[1] + part0[1] * s1
                qk0[2] = qk0[2] + part0[2] * s0
                qk0[3] = qk0[3] + part0[3] * s1
                qk1[0] = qk1[0] + part1[0] * s0
                qk1[1] = qk1[1] + part1[1] * s1
                qk1[2] = qk1[2] + part1[2] * s0
                qk1[3] = qk1[3] + part1[3] * s1
            q_row_a = q_pair * Int32(2)
            qs0 = ld_shared_f32(self._q_scale_addr(q_base_addr, q_row_a, gid))
            qs1 = ld_shared_f32(self._q_scale_addr(q_base_addr, q_row_a, gid + Int32(8)))
            qk0[0] = qk0[0] * qs0
            qk0[1] = qk0[1] * qs0
            qk0[2] = qk0[2] * qs1
            qk0[3] = qk0[3] * qs1
            q_row_b = q_row_a + Int32(1)
            qs0 = ld_shared_f32(self._q_scale_addr(q_base_addr, q_row_b, gid))
            qs1 = ld_shared_f32(self._q_scale_addr(q_base_addr, q_row_b, gid + Int32(8)))
            qk1[0] = qk1[0] * qs0
            qk1[1] = qk1[1] * qs0
            qk1[2] = qk1[2] * qs1
            qk1[3] = qk1[3] * qs1
        else:
            for slab in cutlass.range_constexpr(self.kv_layout.latent_payload_bytes // 64):
                k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + Int32(slab * 64))
                k_slab = (k0, k1, k2, k3)
                for sub in cutlass.range_constexpr(2 if self.i4 else 1):
                    g = slab
                    if cutlass.const_expr(self.i4):
                        g = slab * 2 + sub
                    part0 = [Float32(0.0) for _ in range(4)]
                    part1 = [Float32(0.0) for _ in range(4)]
                    if cutlass.const_expr(self.i4):
                        zp = Uint32(0x43004300) | ((
                            ld_shared_u8_zext(rec_b + Int32(self.zps_offset + g // 2))
                            >> Uint32(4 * (g % 2))
                        ) & Uint32(0xF)) * Uint32(0x00010001)
                    else:
                        zp = _zp_bias(ld_shared_u8_zext(rec_b + Int32(self.zps_offset + g)))
                    for step in cutlass.range_constexpr(2 if self.i4 else 4):
                        operands = []
                        if cutlass.const_expr(self.i4):
                            j = sub * 2 + step
                            o0, o1, o2, o3 = _u4x8_sub_zp128_to_bf16x2x4(k_slab[j], zp)
                            dims = (slab * 4 + j) * 32
                            operands.append((dims, o0, o1))
                            operands.append((dims + 16, o2, o3))
                        else:
                            b0, b1 = _u8x4_sub_bias_to_bf16x2x2(k_slab[step], zp)
                            operands.append((g * 64 + step * 16, b0, b1))
                        for i in cutlass.range_constexpr(len(operands)):
                            dims, b0, b1 = operands[i]
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(dims * 2))
                            part0[0], part0[1], part0[2], part0[3] = mma_m16n8k16_f32_bf16(
                                part0[0], part0[1], part0[2], part0[3], a0, a1, a2, a3, b0, b1,
                            )
                            c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q1_lane + Int32(dims * 2))
                            part1[0], part1[1], part1[2], part1[3] = mma_m16n8k16_f32_bf16(
                                part1[0], part1[1], part1[2], part1[3], c0, c1, c2, c3, b0, b1,
                            )
                    s0 = cvt_f16_bits_to_f32(
                        ld_shared_u16_zext(rec_c + Int32(self.scales_offset + 2 * g))
                    )
                    s1 = cvt_f16_bits_to_f32(
                        ld_shared_u16_zext(rec_c + Int32(rec + self.scales_offset + 2 * g))
                    )
                    qk0[0] = qk0[0] + part0[0] * s0
                    qk0[1] = qk0[1] + part0[1] * s1
                    qk0[2] = qk0[2] + part0[2] * s0
                    qk0[3] = qk0[3] + part0[3] * s1
                    qk1[0] = qk1[0] + part1[0] * s0
                    qk1[1] = qk1[1] + part1[1] * s1
                    qk1[2] = qk1[2] + part1[2] * s0
                    qk1[3] = qk1[3] + part1[3] * s1
        if cutlass.const_expr(self.i8_rope):
            r_scale = ld_shared_f32(rec_b + Int32(self.rope_meta_offset))
            r_offset = ld_shared_f32(rec_b + Int32(self.rope_meta_offset + 4))
        for slab in cutlass.range_constexpr(1 if self.i8_rope else 2):
            k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + Int32(self.rope_offset + slab * 64))
            k_slab = (k0, k1, k2, k3)
            for step in cutlass.range_constexpr(4 if self.i8_rope else 2):
                if cutlass.const_expr(self.i8_rope):
                    dims = LATENT_DIM + step * 16
                    b0, b1 = u8x4_rope_to_bf16x2x2(k_slab[step], r_scale, r_offset)
                else:
                    dims = LATENT_DIM + slab * 32 + step * 16
                    b0 = k_slab[step * 2]
                    b1 = k_slab[step * 2 + 1]
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(dims * 2))
                qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
                    qk0[0], qk0[1], qk0[2], qk0[3], a0, a1, a2, a3, b0, b1,
                )
                c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q1_lane + Int32(dims * 2))
                qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                    qk1[0], qk1[1], qk1[2], qk1[3], c0, c1, c2, c3, b0, b1,
                )
        return qk0, qk1

    @cute.jit
    def _snapshot_values(self, slab_addr: Int32, warp_id: Int32, lane: Int32):
        """This warp's 64-wide value group of one 16-record slab, in registers.

        Returns the transposed code registers (lane ``(gid, t)`` holds output
        byte columns ``gid`` / ``gid + 8`` of records 2t, 2t+1, 2t+8, 2t+9) and
        those four records' packed FP16 scales and zero points for the group.
        Reads sixteen bytes at the 16-byte block holding the zero points.
        """
        rec = self.record_bytes
        l16 = lane & Int32(15)
        v_row = (
            (l16 & Int32(1))
            | ((l16 & Int32(4)) >> Int32(1))
            | ((l16 & Int32(8)) >> Int32(1))
            | ((l16 & Int32(2)) << Int32(2))
        )
        v_lane = slab_addr + v_row * Int32(rec) + warp_id * Int32(self.group_bytes)
        codes = []
        for b in cutlass.range_constexpr(self.group_bytes // 16):
            f0, f1 = ldmatrix_m16n16x1_trans_b8(v_lane + Int32(b * 16))
            codes.append(f0)
            codes.append(f1)
        # The four records' group scale and zero point ride the same transposed
        # load: byte column ``c`` lands in the lanes with ``gid == c % 8``.
        tid = lane & Int32(3)
        row_lane = slab_addr + v_row * Int32(rec)
        m0, m1 = ldmatrix_m16n16x1_trans_b8(row_lane + Int32(self.scales_offset))
        if warp_id >= Int32(4):
            m0 = m1
        s_src = (warp_id & Int32(3)) * Int32(8) + tid
        s_lo = cute.arch.shuffle_sync(m0, s_src)
        s_hi = cute.arch.shuffle_sync(m0, s_src + Int32(4))
        sc01 = byte_perm(s_lo, s_hi, Int32(0x5140))
        sc89 = byte_perm(s_lo, s_hi, Int32(0x7362))
        n0, n1 = ldmatrix_m16n16x1_trans_b8(row_lane + Int32(self.zps_offset & ~15))
        if cutlass.const_expr(self.zps_offset & 15):
            n0 = n1
        if cutlass.const_expr(self.i4):
            zps = cute.arch.shuffle_sync(n0, (warp_id >> Int32(1)) * Int32(4) + tid)
            zps = (zps >> ((warp_id & Int32(1)) * Int32(4)).to(Uint32)) & Uint32(0x0F0F0F0F)
        else:
            zps = cute.arch.shuffle_sync(n0, warp_id * Int32(4) + tid)
        return codes, sc01, sc89, zps

    @cute.jit
    def _value_scales(self, sc01: Uint32, sc89: Uint32, zps: Uint32):
        if cutlass.const_expr(self.i4):
            sh01, sl01 = _bf16x2_split_scales(sc01)
            sh89, sl89 = _bf16x2_split_scales(sc89)
            zb01 = Uint32(0xC180C180) | ((zps & Uint32(0xF)) << Uint32(3)) | (
                (zps & Uint32(0xF00)) << Uint32(11))
            zb89 = Uint32(0xC180C180) | ((zps & Uint32(0xF0000)) >> Uint32(13)) | (
                (zps & Uint32(0xF000000)) >> Uint32(5))
            return (zb01, zb89, sh01, sh89, sl01, sl89)
        if cutlass.const_expr(self.use_f16_i8):
            neg01, neg23 = u8x4_zps_word_to_neg_half2x2(zps)
            return (sc01, sc89, neg01, neg23)
        return (
            cvt_f16_bits_to_f32(sc01),
            cvt_f16_bits_to_f32(sc01 >> Uint32(16)),
            cvt_f16_bits_to_f32(sc89),
            cvt_f16_bits_to_f32(sc89 >> Uint32(16)),
            _zp_bias(zps & Uint32(0xFF)),
            _zp_bias((zps >> Uint32(8)) & Uint32(0xFF)),
            _zp_bias((zps >> Uint32(16)) & Uint32(0xFF)),
            _zp_bias(zps >> Uint32(24)),
        )

    @cute.jit
    def _value_operand(self, codes, n: cutlass.Constexpr, sz):
        """BF16 B operand ``(b0, b1)`` of accumulator tile ``n`` of the group."""
        if cutlass.const_expr(self.i4):
            zb01, zb89, sh01, sh89, sl01, sl89 = sz
            if cutlass.const_expr(n % 2 == 0):
                return _u4x4_cand_lo_to_bf16x2x2(codes[n // 2], zb01, zb89, sh01, sh89, sl01, sl89)
            return _u4x4_cand_hi_to_bf16x2x2(codes[n // 2], zb01, zb89, sh01, sh89, sl01, sl89)
        s0, s1, s8, s9, z0, z1, z8, z9 = sz
        return _u8x4_per_elem_bias_to_bf16x2x2(codes[n], s0, s1, s8, s9, z0, z1, z8, z9)

    @cute.jit
    def _value_operand_bms(self, codes, n: cutlass.Constexpr, sz, mu_pair: Uint32):
        """BF16 B operand ``(b0, b1)`` with block mean fused into ``fma.rn.bf16x2``."""
        zb01, zb89, sh01, sh89, sl01, sl89 = sz
        if cutlass.const_expr(n % 2 == 0):
            return _u4x4_cand_lo_bms_to_bf16x2x2(
                codes[n // 2], zb01, zb89, sh01, sh89, sl01, sl89, mu_pair
            )
        return _u4x4_cand_hi_bms_to_bf16x2x2(
            codes[n // 2], zb01, zb89, sh01, sh89, sl01, sl89, mu_pair
        )

    @cute.jit
    def _run_quad(
        self,
        q_addr: Int32,
        kv_base: Int32,
        p_base: Int32,
        bms_addr: Int32,
        mbar_base,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        table_base: Int64,
        page_stride_bytes: Int64,
        cache_length: Int32,
        first_chunk: Int32,
        active_chunks: Int32,
        visible_end_0: Int32,
        visible_end_1: Int32,
        visible_end_2: Int32,
        visible_end_3: Int32,
        query_row_0: Int32,
        query_valid_0: Int32,
        query_valid_1: Int32,
        query_valid_2: Int32,
        query_valid_3: Int32,
        head_base: Int32,
        warp_id: Int32,
        lane: Int32,
        scale_log2: Float32,
        output: cute.Tensor,
        final_lse: cute.Tensor,
    ):
        rec = self.record_bytes
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        sub = warp_id & Int32(1)
        q_pair = warp_id >> Int32(2)
        w_sub = warp_id & Int32(3)
        first_in_half_h0 = w_sub * Int32(8)
        first_in_half_h1 = (w_sub ^ Int32(1)) * Int32(8)
        s_my = w_sub >> Int32(1)
        visible = (visible_end_0, visible_end_1, visible_end_2, visible_end_3)

        vis_a = visible_end_0
        vis_b = visible_end_1
        if q_pair != Int32(0):
            vis_a = visible_end_2
            vis_b = visible_end_3

        acc_frag = cute.make_rmem_tensor(QUERY_TILE * 32, Float32)
        for i in cutlass.range_constexpr(QUERY_TILE * 32):
            acc_frag[i] = Float32(0.0)
        # Running row maxima of all four queries, then this pair's row sums.
        stat = cute.make_rmem_tensor(12, Float32)
        for i in cutlass.range_constexpr(8):
            stat[i] = Float32(_MASK)
        for i in cutlass.range_constexpr(4):
            stat[8 + i] = Float32(0.0)

        slab1 = kv_base + Int32(16 * rec)
        red_slot = (q_pair * Int32(32) + gid) * Int32(16)
        bms_partials = bms_addr + Int32(_BMS_PARTIALS_OFFSET)
        hdr_slot = Int32(0)
        phase = Int32(0)
        for local in cutlass.range(active_chunks, unroll=1):
            chunk_idx = (
                first_chunk + Int32(local)
                if cutlass.const_expr(self.window_size is not None)
                else Int32(local)
            )
            chunk_begin = chunk_idx * Int32(CHUNK)
            slot1 = hdr_slot + Int32(1)
            if slot1 == Int32(3):
                slot1 = Int32(0)
            slot2 = slot1 + Int32(1)
            if slot2 == Int32(3):
                slot2 = Int32(0)
            hdr_cur = bms_addr + hdr_slot * Int32(_BMS_HEADERS)
            chunk_parity = Int32(local) & Int32(1)

            # --- Half chunk 0 (records 0..31) ---
            cute.arch.mbarrier_wait(mbar_base + Int32(0), phase=phase)
            if cutlass.const_expr(self.bms):
                if chunk_parity == Int32(0):
                    hdr_odd = (
                        bms_addr + slot1 * Int32(_BMS_HEADERS)
                        if Int32(local) + Int32(1) < active_chunks
                        else hdr_cur
                    )
                    self._bms_score_slice(q_addr, hdr_cur, hdr_odd, bms_partials, warp_id, lane)
            qk_h0_a, qk_h0_b = self._scores(q_addr, q_pair, kv_base, first_in_half_h0, lane)
            codes0, sc01_0, sc89_0, zps0 = self._snapshot_values(kv_base, warp_id, lane)
            codes1, sc01_1, sc89_1, zps1 = self._snapshot_values(slab1, warp_id, lane)

            cute.arch.barrier(barrier_id=2, number_of_threads=256)
            if warp_id == Int32(0):
                self._issue_kv_half_chunk(
                    cache_bytes, page_table, table_base, page_stride_bytes,
                    cache_length, chunk_begin + Int32(HALF_CHUNK), kv_base,
                    mbar_base + Int32(1), lane,
                )

            if cutlass.const_expr(self.bms):
                qk_h0_a, qk_h0_b = self._fold_bms_scores(
                    qk_h0_a, qk_h0_b, hdr_cur, bms_partials, q_pair, gid, s_my, chunk_parity
                )

            c0 = chunk_begin + first_in_half_h0 + tid * Int32(2)
            if cutlass.const_expr(self.window_size is None):
                v0_a = c0 < vis_a
                v1_a = (c0 + Int32(1)) < vis_a
                v0_b = c0 < vis_b
                v1_b = (c0 + Int32(1)) < vis_b
            else:
                beg_a = vis_a - Int32(self.window_size)
                beg_b = vis_b - Int32(self.window_size)
                v0_a = c0 >= beg_a and c0 < vis_a
                v1_a = (c0 + Int32(1)) >= beg_a and (c0 + Int32(1)) < vis_a
                v0_b = c0 >= beg_b and c0 < vis_b
                v1_b = (c0 + Int32(1)) >= beg_b and (c0 + Int32(1)) < vis_b
            qk_h0_a[0] = qk_h0_a[0] * scale_log2 if v0_a else Float32(_MASK)
            qk_h0_a[2] = qk_h0_a[2] * scale_log2 if v0_a else Float32(_MASK)
            qk_h0_a[1] = qk_h0_a[1] * scale_log2 if v1_a else Float32(_MASK)
            qk_h0_a[3] = qk_h0_a[3] * scale_log2 if v1_a else Float32(_MASK)
            qk_h0_b[0] = qk_h0_b[0] * scale_log2 if v0_b else Float32(_MASK)
            qk_h0_b[2] = qk_h0_b[2] * scale_log2 if v0_b else Float32(_MASK)
            qk_h0_b[1] = qk_h0_b[1] * scale_log2 if v1_b else Float32(_MASK)
            qk_h0_b[3] = qk_h0_b[3] * scale_log2 if v1_b else Float32(_MASK)

            # --- Half chunk 1 (records 32..63) ---
            cute.arch.mbarrier_wait(mbar_base + Int32(1), phase=phase)
            phase ^= Int32(1)
            qk_h1_a, qk_h1_b = self._scores(q_addr, q_pair, kv_base, first_in_half_h1, lane)
            if cutlass.const_expr(self.bms):
                qk_h1_a, qk_h1_b = self._fold_bms_scores(
                    qk_h1_a, qk_h1_b, hdr_cur, bms_partials, q_pair, gid, s_my + Int32(2), chunk_parity
                )
            codes2, sc01_2, sc89_2, zps2 = self._snapshot_values(kv_base, warp_id, lane)
            codes3, sc01_3, sc89_3, zps3 = self._snapshot_values(slab1, warp_id, lane)

            c1 = chunk_begin + Int32(HALF_CHUNK) + first_in_half_h1 + tid * Int32(2)
            if cutlass.const_expr(self.window_size is None):
                v0_a = c1 < vis_a
                v1_a = (c1 + Int32(1)) < vis_a
                v0_b = c1 < vis_b
                v1_b = (c1 + Int32(1)) < vis_b
            else:
                beg_a = vis_a - Int32(self.window_size)
                beg_b = vis_b - Int32(self.window_size)
                v0_a = c1 >= beg_a and c1 < vis_a
                v1_a = (c1 + Int32(1)) >= beg_a and (c1 + Int32(1)) < vis_a
                v0_b = c1 >= beg_b and c1 < vis_b
                v1_b = (c1 + Int32(1)) >= beg_b and (c1 + Int32(1)) < vis_b
            qk_h1_a[0] = qk_h1_a[0] * scale_log2 if v0_a else Float32(_MASK)
            qk_h1_a[2] = qk_h1_a[2] * scale_log2 if v0_a else Float32(_MASK)
            qk_h1_a[1] = qk_h1_a[1] * scale_log2 if v1_a else Float32(_MASK)
            qk_h1_a[3] = qk_h1_a[3] * scale_log2 if v1_a else Float32(_MASK)
            qk_h1_b[0] = qk_h1_b[0] * scale_log2 if v0_b else Float32(_MASK)
            qk_h1_b[2] = qk_h1_b[2] * scale_log2 if v0_b else Float32(_MASK)
            qk_h1_b[1] = qk_h1_b[1] * scale_log2 if v1_b else Float32(_MASK)
            qk_h1_b[3] = qk_h1_b[3] * scale_log2 if v1_b else Float32(_MASK)
            mx0_a = fmax_f32(fmax_f32(qk_h0_a[0], qk_h0_a[1]), fmax_f32(qk_h1_a[0], qk_h1_a[1]))
            mx1_a = fmax_f32(fmax_f32(qk_h0_a[2], qk_h0_a[3]), fmax_f32(qk_h1_a[2], qk_h1_a[3]))
            mx0_b = fmax_f32(fmax_f32(qk_h0_b[0], qk_h0_b[1]), fmax_f32(qk_h1_b[0], qk_h1_b[1]))
            mx1_b = fmax_f32(fmax_f32(qk_h0_b[2], qk_h0_b[3]), fmax_f32(qk_h1_b[2], qk_h1_b[3]))
            for off in (1, 2):
                mx0_a = fmax_f32(mx0_a, cute.arch.shuffle_sync_bfly(mx0_a, offset=off))
                mx1_a = fmax_f32(mx1_a, cute.arch.shuffle_sync_bfly(mx1_a, offset=off))
                mx0_b = fmax_f32(mx0_b, cute.arch.shuffle_sync_bfly(mx0_b, offset=off))
                mx1_b = fmax_f32(mx1_b, cute.arch.shuffle_sync_bfly(mx1_b, offset=off))
            if tid == Int32(0):
                st_shared_v4_f32(
                    p_base + red_slot + w_sub * Int32(128), mx0_a, mx1_a, mx0_b, mx1_b
                )

            # Barrier A: half chunk 1 record reads and row-max writes complete.
            cute.arch.barrier(barrier_id=2, number_of_threads=256)

            bm = [stat[i] for i in range(8)]
            red_lane = p_base + gid * Int32(16)
            for w in cutlass.range_constexpr(4):
                m0_0, m1_0, m0_1, m1_1 = ld_shared_v4_f32(red_lane + Int32(w * 128))
                m0_2, m1_2, m0_3, m1_3 = ld_shared_v4_f32(red_lane + Int32(512 + w * 128))
                bm[0] = fmax_f32(bm[0], m0_0)
                bm[1] = fmax_f32(bm[1], m1_0)
                bm[2] = fmax_f32(bm[2], m0_1)
                bm[3] = fmax_f32(bm[3], m1_1)
                bm[4] = fmax_f32(bm[4], m0_2)
                bm[5] = fmax_f32(bm[5], m1_2)
                bm[6] = fmax_f32(bm[6], m0_3)
                bm[7] = fmax_f32(bm[7], m1_3)
            alpha = [Float32(1.0) for _ in range(8)]
            for q in cutlass.range_constexpr(QUERY_TILE):
                if chunk_begin >= visible[q]:
                    bm[2 * q] = stat[2 * q]
                    bm[2 * q + 1] = stat[2 * q + 1]
                if cutlass.const_expr(self.window_size is not None):
                    bm_e0 = bm[2 * q] if bm[2 * q] > Float32(-1.0e25) else Float32(0.0)
                    bm_e1 = bm[2 * q + 1] if bm[2 * q + 1] > Float32(-1.0e25) else Float32(0.0)
                    alpha[2 * q] = exp2_approx(stat[2 * q] - bm_e0)
                    alpha[2 * q + 1] = exp2_approx(stat[2 * q + 1] - bm_e1)
                else:
                    alpha[2 * q] = exp2_approx(stat[2 * q] - bm[2 * q])
                    alpha[2 * q + 1] = exp2_approx(stat[2 * q + 1] - bm[2 * q + 1])
                stat[2 * q] = bm[2 * q]
                stat[2 * q + 1] = bm[2 * q + 1]

            bm0_a = bm[0]
            bm1_a = bm[1]
            bm0_b = bm[2]
            bm1_b = bm[3]
            alpha0_a = alpha[0]
            alpha1_a = alpha[1]
            alpha0_b = alpha[2]
            alpha1_b = alpha[3]
            if q_pair != Int32(0):
                bm0_a = bm[4]
                bm1_a = bm[5]
                bm0_b = bm[6]
                bm1_b = bm[7]
                alpha0_a = alpha[4]
                alpha1_a = alpha[5]
                alpha0_b = alpha[6]
                alpha1_b = alpha[7]

            if cutlass.const_expr(self.window_size is not None):
                bm0_a_eff = bm0_a if bm0_a > Float32(-1.0e25) else Float32(0.0)
                bm1_a_eff = bm1_a if bm1_a > Float32(-1.0e25) else Float32(0.0)
                bm0_b_eff = bm0_b if bm0_b > Float32(-1.0e25) else Float32(0.0)
                bm1_b_eff = bm1_b if bm1_b > Float32(-1.0e25) else Float32(0.0)
                prob_h0_a = [
                    exp2_approx(qk_h0_a[0] - bm0_a_eff),
                    exp2_approx(qk_h0_a[1] - bm0_a_eff),
                    exp2_approx(qk_h0_a[2] - bm1_a_eff),
                    exp2_approx(qk_h0_a[3] - bm1_a_eff),
                ]
                prob_h1_a = [
                    exp2_approx(qk_h1_a[0] - bm0_a_eff),
                    exp2_approx(qk_h1_a[1] - bm0_a_eff),
                    exp2_approx(qk_h1_a[2] - bm1_a_eff),
                    exp2_approx(qk_h1_a[3] - bm1_a_eff),
                ]
                prob_h0_b = [
                    exp2_approx(qk_h0_b[0] - bm0_b_eff),
                    exp2_approx(qk_h0_b[1] - bm0_b_eff),
                    exp2_approx(qk_h0_b[2] - bm1_b_eff),
                    exp2_approx(qk_h0_b[3] - bm1_b_eff),
                ]
                prob_h1_b = [
                    exp2_approx(qk_h1_b[0] - bm0_b_eff),
                    exp2_approx(qk_h1_b[1] - bm0_b_eff),
                    exp2_approx(qk_h1_b[2] - bm1_b_eff),
                    exp2_approx(qk_h1_b[3] - bm1_b_eff),
                ]
            else:
                prob_h0_a = [
                    exp2_approx(qk_h0_a[0] - bm0_a),
                    exp2_approx(qk_h0_a[1] - bm0_a),
                    exp2_approx(qk_h0_a[2] - bm1_a),
                    exp2_approx(qk_h0_a[3] - bm1_a),
                ]
                prob_h1_a = [
                    exp2_approx(qk_h1_a[0] - bm0_a),
                    exp2_approx(qk_h1_a[1] - bm0_a),
                    exp2_approx(qk_h1_a[2] - bm1_a),
                    exp2_approx(qk_h1_a[3] - bm1_a),
                ]
                if chunk_begin >= vis_a:
                    for r in cutlass.range_constexpr(4):
                        prob_h0_a[r] = Float32(0.0)
                        prob_h1_a[r] = Float32(0.0)
                prob_h0_b = [
                    exp2_approx(qk_h0_b[0] - bm0_b),
                    exp2_approx(qk_h0_b[1] - bm0_b),
                    exp2_approx(qk_h0_b[2] - bm1_b),
                    exp2_approx(qk_h0_b[3] - bm1_b),
                ]
                prob_h1_b = [
                    exp2_approx(qk_h1_b[0] - bm0_b),
                    exp2_approx(qk_h1_b[1] - bm0_b),
                    exp2_approx(qk_h1_b[2] - bm1_b),
                    exp2_approx(qk_h1_b[3] - bm1_b),
                ]
                if chunk_begin >= vis_b:
                    for r in cutlass.range_constexpr(4):
                        prob_h0_b[r] = Float32(0.0)
                        prob_h1_b[r] = Float32(0.0)

            mu_cur = Uint32(0)
            hdr_lane_off = warp_id * Int32(32) + tid * Int32(8) + gid
            if cutlass.const_expr(self.bms):
                s_b0 = ld_shared_u16_zext(hdr_cur + Int32(MLA_BMS_SCALE_OFFSET))
                h_b0 = ld_shared_u8_zext(hdr_cur + hdr_lane_off)
                mu_cur = sealkv_i4x2_scaled_f16bits_to_bf16x2_pair(h_b0, s_b0)
            acc = [[acc_frag[q * 32 + i] for i in range(32)] for q in range(QUERY_TILE)]
            for q in cutlass.range_constexpr(QUERY_TILE):
                for j in cutlass.range_constexpr(8):
                    acc[q][j * 4] = acc[q][j * 4] * alpha[2 * q]
                    acc[q][j * 4 + 1] = acc[q][j * 4 + 1] * alpha[2 * q]
                    acc[q][j * 4 + 2] = acc[q][j * 4 + 2] * alpha[2 * q + 1]
                    acc[q][j * 4 + 3] = acc[q][j * 4 + 3] * alpha[2 * q + 1]

            # Stage P of the first half's slabs and the half-chunk row sums into
            # the record buffer: its values are in registers and every warp
            # passed barrier A.
            p_lane = q_pair * Int32(1024) + lane * Int32(16) + s_my * Int32(P_SLAB_BYTES)
            dst_p_h0 = kv_base + p_lane + sub * Int32(8)
            dst_p_h1 = p_base + p_lane + (sub ^ Int32(1)) * Int32(8)
            if cutlass.const_expr(self.use_f16_i8):
                st_shared_u32(dst_p_h0, pack_f32x2_to_half2(prob_h0_a[0], prob_h0_a[1]))
                st_shared_u32(dst_p_h0 + Int32(4), pack_f32x2_to_half2(prob_h0_a[2], prob_h0_a[3]))
                st_shared_u32(dst_p_h0 + Int32(512), pack_f32x2_to_half2(prob_h0_b[0], prob_h0_b[1]))
                st_shared_u32(dst_p_h0 + Int32(516), pack_f32x2_to_half2(prob_h0_b[2], prob_h0_b[3]))
            else:
                st_shared_u32(dst_p_h0, pack_f32x2_to_bfloat2(prob_h0_a[0], prob_h0_a[1]))
                st_shared_u32(dst_p_h0 + Int32(4), pack_f32x2_to_bfloat2(prob_h0_a[2], prob_h0_a[3]))
                st_shared_u32(dst_p_h0 + Int32(512), pack_f32x2_to_bfloat2(prob_h0_b[0], prob_h0_b[1]))
                st_shared_u32(dst_p_h0 + Int32(516), pack_f32x2_to_bfloat2(prob_h0_b[2], prob_h0_b[3]))

            dst_sum = (
                kv_base
                + Int32(SUM_OFFSET)
                + sub * Int32(2048)
                + (q_pair * Int32(2) + s_my) * Int32(512)
                + lane * Int32(16)
            )
            if sub == Int32(0):
                st_shared_v4_f32(
                    dst_sum,
                    prob_h0_a[0] + prob_h0_a[1],
                    prob_h0_a[2] + prob_h0_a[3],
                    prob_h0_b[0] + prob_h0_b[1],
                    prob_h0_b[2] + prob_h0_b[3],
                )
            else:
                st_shared_v4_f32(
                    dst_sum,
                    prob_h1_a[0] + prob_h1_a[1],
                    prob_h1_a[2] + prob_h1_a[3],
                    prob_h1_b[0] + prob_h1_b[1],
                    prob_h1_b[2] + prob_h1_b[3],
                )

            # Barrier B1: the first half's P and the row sums are staged, and
            # every warp has read the row maxima out of the second-half P area.
            cute.arch.barrier(barrier_id=2, number_of_threads=256)

            src_sum = (
                kv_base
                + Int32(SUM_OFFSET)
                + (sub ^ Int32(1)) * Int32(2048)
                + (q_pair * Int32(2) + s_my) * Int32(512)
                + lane * Int32(16)
            )
            s0_a, s1_a, s0_b, s1_b = ld_shared_v4_f32(src_sum)
            if sub == Int32(1):
                stat[8] = stat[8] * alpha0_a + ((s0_a + prob_h0_a[0]) + prob_h0_a[1])
                stat[9] = stat[9] * alpha1_a + ((s1_a + prob_h0_a[2]) + prob_h0_a[3])
                stat[10] = stat[10] * alpha0_b + ((s0_b + prob_h0_b[0]) + prob_h0_b[1])
                stat[11] = stat[11] * alpha1_b + ((s1_b + prob_h0_b[2]) + prob_h0_b[3])
            else:
                stat[8] = stat[8] * alpha0_a + ((s0_a + prob_h1_a[0]) + prob_h1_a[1])
                stat[9] = stat[9] * alpha1_a + ((s1_a + prob_h1_a[2]) + prob_h1_a[3])
                stat[10] = stat[10] * alpha0_b + ((s0_b + prob_h1_b[0]) + prob_h1_b[1])
                stat[11] = stat[11] * alpha1_b + ((s1_b + prob_h1_b[2]) + prob_h1_b[3])

            # P of the second half's slabs, read after barrier C.
            if cutlass.const_expr(self.use_f16_i8):
                st_shared_u32(dst_p_h1, pack_f32x2_to_half2(prob_h1_a[0], prob_h1_a[1]))
                st_shared_u32(dst_p_h1 + Int32(4), pack_f32x2_to_half2(prob_h1_a[2], prob_h1_a[3]))
                st_shared_u32(dst_p_h1 + Int32(512), pack_f32x2_to_half2(prob_h1_b[0], prob_h1_b[1]))
                st_shared_u32(dst_p_h1 + Int32(516), pack_f32x2_to_half2(prob_h1_b[2], prob_h1_b[3]))
            else:
                st_shared_u32(dst_p_h1, pack_f32x2_to_bfloat2(prob_h1_a[0], prob_h1_a[1]))
                st_shared_u32(dst_p_h1 + Int32(4), pack_f32x2_to_bfloat2(prob_h1_a[2], prob_h1_a[3]))
                st_shared_u32(dst_p_h1 + Int32(512), pack_f32x2_to_bfloat2(prob_h1_b[0], prob_h1_b[1]))
                st_shared_u32(dst_p_h1 + Int32(516), pack_f32x2_to_bfloat2(prob_h1_b[2], prob_h1_b[3]))

            for half in cutlass.range_constexpr(2):
                if cutlass.const_expr(half == 1):
                    # Barrier C: the record buffer's P and sums are consumed and
                    # the second half's P is staged.
                    cute.arch.barrier(barrier_id=2, number_of_threads=256)
                    if local + Int32(1) < active_chunks and warp_id == Int32(0):
                        hdr_count = Int32(0)
                        if cutlass.const_expr(self.bms):
                            if chunk_parity != Int32(0):
                                hdr_count = (
                                    Int32(2)
                                    if Int32(local) + Int32(2) < active_chunks
                                    else Int32(1)
                                )
                        self._issue_kv_half_chunk(
                            cache_bytes, page_table, table_base, page_stride_bytes,
                            cache_length, chunk_begin + Int32(CHUNK), kv_base,
                            mbar_base + Int32(0), lane,
                            issue_bms_hdr=self.bms,
                            hdr_count=hdr_count,
                            hdr_dst0=bms_addr + slot1 * Int32(_BMS_HEADERS),
                            hdr_page0=chunk_idx + Int32(1),
                            hdr_dst1=bms_addr + slot2 * Int32(_BMS_HEADERS),
                            hdr_page1=chunk_idx + Int32(2),
                        )
                src_p = kv_base + lane * Int32(16)
                if cutlass.const_expr(half == 1):
                    src_p = p_base + lane * Int32(16)
                for slab in cutlass.range_constexpr(2):
                    if cutlass.const_expr(half == 0 and slab == 0):
                        codes = codes0
                        sz = self._value_scales(sc01_0, sc89_0, zps0)
                    elif cutlass.const_expr(half == 0):
                        codes = codes1
                        sz = self._value_scales(sc01_1, sc89_1, zps1)
                    elif cutlass.const_expr(slab == 0):
                        codes = codes2
                        sz = self._value_scales(sc01_2, sc89_2, zps2)
                    else:
                        codes = codes3
                        sz = self._value_scales(sc01_3, sc89_3, zps3)
                    if cutlass.const_expr(self.use_f16_i8):
                        sc01, sc89, neg01, neg23 = sz
                        sc01, neg01 = prescale_f16_pair_and_neg(sc01, neg01)
                        sc89, neg23 = prescale_f16_pair_and_neg(sc89, neg23)
                        p_regs = []
                        for q in cutlass.range_constexpr(QUERY_TILE):
                            a0, a1, a2, a3 = ld_shared_v4_u32(
                                src_p + Int32(slab * P_SLAB_BYTES + q * 512)
                            )
                            p_regs.append(
                                (
                                    half2_mul(a0, sc01),
                                    half2_mul(a1, sc01),
                                    half2_mul(a2, sc89),
                                    half2_mul(a3, sc89),
                                )
                            )
                        for n in cutlass.range_constexpr(8):
                            b0, b1 = u8x4_to_half2x2(codes[n], neg01, neg23)
                            for q in cutlass.range_constexpr(QUERY_TILE):
                                a0, a1, a2, a3 = p_regs[q]
                                (
                                    acc[q][n * 4], acc[q][n * 4 + 1],
                                    acc[q][n * 4 + 2], acc[q][n * 4 + 3],
                                ) = f16_mma_m16n8k16_f32(
                                    acc[q][n * 4], acc[q][n * 4 + 1],
                                    acc[q][n * 4 + 2], acc[q][n * 4 + 3],
                                    a0, a1, a2, a3, b0, b1,
                                )
                    else:
                        if cutlass.const_expr(self.bms):
                            blk: cutlass.Constexpr = half * 2 + slab
                            mu_pair = mu_cur
                            p_regs = []
                            for q in cutlass.range_constexpr(QUERY_TILE):
                                p_regs.append(
                                    ld_shared_v4_u32(src_p + Int32(slab * P_SLAB_BYTES + q * 512))
                                )
                            if cutlass.const_expr(blk < 3):
                                nxt_blk = hdr_cur + Int32((blk + 1) * MLA_BMS_HEADER_BYTES)
                                s_nxt = ld_shared_u16_zext(nxt_blk + Int32(MLA_BMS_SCALE_OFFSET))
                                h_nxt = ld_shared_u8_zext(nxt_blk + hdr_lane_off)
                                mu_cur = sealkv_i4x2_scaled_f16bits_to_bf16x2_pair(h_nxt, s_nxt)
                            for tile in cutlass.range_constexpr(4):
                                mu_tile = shfl_idx_quad_u32(mu_pair, tile)
                                for sub_n in cutlass.range_constexpr(2):
                                    n: cutlass.Constexpr = tile * 2 + sub_n
                                    b0, b1 = self._value_operand_bms(codes, n, sz, mu_tile)
                                    for q in cutlass.range_constexpr(QUERY_TILE):
                                        a0, a1, a2, a3 = p_regs[q]
                                        (
                                            acc[q][n * 4], acc[q][n * 4 + 1],
                                            acc[q][n * 4 + 2], acc[q][n * 4 + 3],
                                        ) = mma_m16n8k16_f32_bf16(
                                            acc[q][n * 4], acc[q][n * 4 + 1],
                                            acc[q][n * 4 + 2], acc[q][n * 4 + 3],
                                            a0, a1, a2, a3, b0, b1,
                                        )
                        else:
                            p_regs = []
                            for q in cutlass.range_constexpr(QUERY_TILE):
                                p_regs.append(
                                    ld_shared_v4_u32(src_p + Int32(slab * P_SLAB_BYTES + q * 512))
                                )
                            for n in cutlass.range_constexpr(8):
                                b0, b1 = self._value_operand(codes, n, sz)
                                for q in cutlass.range_constexpr(QUERY_TILE):
                                    a0, a1, a2, a3 = p_regs[q]
                                    (
                                        acc[q][n * 4], acc[q][n * 4 + 1],
                                        acc[q][n * 4 + 2], acc[q][n * 4 + 3],
                                    ) = mma_m16n8k16_f32_bf16(
                                        acc[q][n * 4], acc[q][n * 4 + 1],
                                        acc[q][n * 4 + 2], acc[q][n * 4 + 3],
                                        a0, a1, a2, a3, b0, b1,
                                    )

            for q in cutlass.range_constexpr(QUERY_TILE):
                for i in cutlass.range_constexpr(32):
                    acc_frag[q * 32 + i] = acc[q][i]
            if cutlass.const_expr(self.bms):
                hdr_slot = slot1

        # Epilogue: combine per-lane partial row sums in w_ref = 0, 1, 2, 3 order.
        stat_l0_a = stat[8]
        stat_l1_a = stat[9]
        stat_l0_b = stat[10]
        stat_l1_b = stat[11]
        for off in (1, 2):
            stat_l0_a = stat_l0_a + cute.arch.shuffle_sync_bfly(stat_l0_a, offset=off)
            stat_l1_a = stat_l1_a + cute.arch.shuffle_sync_bfly(stat_l1_a, offset=off)
            stat_l0_b = stat_l0_b + cute.arch.shuffle_sync_bfly(stat_l0_b, offset=off)
            stat_l1_b = stat_l1_b + cute.arch.shuffle_sync_bfly(stat_l1_b, offset=off)
        # The record buffer is idle: the last chunk issued no gather and every
        # warp passed its barrier C.
        w_ref = (w_sub >> Int32(1)) + (sub ^ Int32(1)) * Int32(2)
        if tid == Int32(0):
            st_shared_v4_f32(
                kv_base + red_slot + w_ref * Int32(128),
                stat_l0_a, stat_l1_a, stat_l0_b, stat_l1_b,
            )
        cute.arch.barrier(barrier_id=2, number_of_threads=256)

        totals = [Float32(0.0) for _ in range(8)]
        sum_lane = kv_base + gid * Int32(16)
        for w in cutlass.range_constexpr(4):
            l0_0, l1_0, l0_1, l1_1 = ld_shared_v4_f32(sum_lane + Int32(w * 128))
            l0_2, l1_2, l0_3, l1_3 = ld_shared_v4_f32(sum_lane + Int32(512 + w * 128))
            totals[0] = totals[0] + l0_0
            totals[1] = totals[1] + l1_0
            totals[2] = totals[2] + l0_1
            totals[3] = totals[3] + l1_1
            totals[4] = totals[4] + l0_2
            totals[5] = totals[5] + l1_2
            totals[6] = totals[6] + l0_3
            totals[7] = totals[7] + l1_3

        if cutlass.const_expr(self.coalesced_epilogue):
            cute.arch.barrier(barrier_id=2, number_of_threads=256)

        h0 = head_base + gid
        h1 = h0 + Int32(8)
        valid = (query_valid_0, query_valid_1, query_valid_2, query_valid_3)
        for q in cutlass.range_constexpr(QUERY_TILE):
            if valid[q] != Int32(0):
                query_row = query_row_0 + Int32(q)
                t0 = totals[2 * q]
                t1 = totals[2 * q + 1]
                inv0 = Float32(0.0)
                inv1 = Float32(0.0)
                if t0 > Float32(0.0):
                    inv0 = Float32(1.0) / t0
                if t1 > Float32(0.0):
                    inv1 = Float32(1.0) / t1
                if cutlass.const_expr(self.coalesced_epilogue):
                    h_xor0 = gid & Int32(7)
                    sm_h0 = kv_base + gid * Int32(1024)
                    sm_h1 = kv_base + (gid + Int32(8)) * Int32(1024)
                    for j in cutlass.range_constexpr(8):
                        swiz_c = (warp_id * Int32(8) + Int32(j)) ^ h_xor0
                        c_off = swiz_c * Int32(16) + tid * Int32(4)
                        st_shared_u32(
                            sm_h0 + c_off,
                            pack_f32x2_to_bfloat2(
                                acc_frag[q * 32 + j * 4] * inv0,
                                acc_frag[q * 32 + j * 4 + 1] * inv0,
                            ),
                        )
                        st_shared_u32(
                            sm_h1 + c_off,
                            pack_f32x2_to_bfloat2(
                                acc_frag[q * 32 + j * 4 + 2] * inv1,
                                acc_frag[q * 32 + j * 4 + 3] * inv1,
                            ),
                        )
                    out_row_base = get_ptr_as_int64(
                        output,
                        (query_row.to(Int64) * Int64(self.num_heads) + head_base.to(Int64))
                        * Int64(VALUE_DIM),
                    )
                    coalesced_emit_16x512_u16_from_smem(
                        kv_base, out_row_base, Int64(VALUE_DIM * 2), warp_id, lane, barrier_id=2
                    )
                else:
                    out0 = get_ptr_as_int64(
                        output,
                        (query_row.to(Int64) * Int64(self.num_heads) + h0.to(Int64))
                        * Int64(VALUE_DIM)
                        + (warp_id * Int32(GROUP)).to(Int64),
                    )
                    out1 = out0 + Int64(8 * VALUE_DIM * 2)
                    if cutlass.const_expr(self.i4):
                        # Tiles pair up as the even and odd dimensions of 16 dims:
                        # a code byte column is two adjacent nibbles.
                        for pair in cutlass.range_constexpr(4):
                            e = q * 32 + pair * 8
                            o = e + 4
                            at = Int64(pair * 32) + (tid * Int32(8)).to(Int64)
                            st_global_u32(
                                out0 + at,
                                pack_f32x2_to_bfloat2(acc_frag[e] * inv0, acc_frag[o] * inv0),
                            )
                            st_global_u32(
                                out0 + at + Int64(4),
                                pack_f32x2_to_bfloat2(acc_frag[e + 1] * inv0, acc_frag[o + 1] * inv0),
                            )
                            st_global_u32(
                                out1 + at,
                                pack_f32x2_to_bfloat2(acc_frag[e + 2] * inv1, acc_frag[o + 2] * inv1),
                            )
                            st_global_u32(
                                out1 + at + Int64(4),
                                pack_f32x2_to_bfloat2(acc_frag[e + 3] * inv1, acc_frag[o + 3] * inv1),
                            )
                    else:
                        at = (tid * Int32(4)).to(Int64)
                        for j in cutlass.range_constexpr(8):
                            st_global_u32(
                                out0 + at + Int64(j * 16),
                                pack_f32x2_to_bfloat2(
                                    acc_frag[q * 32 + j * 4] * inv0,
                                    acc_frag[q * 32 + j * 4 + 1] * inv0,
                                ),
                            )
                            st_global_u32(
                                out1 + at + Int64(j * 16),
                                pack_f32x2_to_bfloat2(
                                    acc_frag[q * 32 + j * 4 + 2] * inv1,
                                    acc_frag[q * 32 + j * 4 + 3] * inv1,
                                ),
                            )
                if warp_id == Int32(q) and tid == Int32(0):
                    lse0 = Float32(-Float32.inf)
                    lse1 = Float32(-Float32.inf)
                    if t0 > Float32(0.0):
                        lse0 = (log2_approx(t0) + stat[2 * q]) * Float32(0.6931471805599453)
                    if t1 > Float32(0.0):
                        lse1 = (log2_approx(t1) + stat[2 * q + 1]) * Float32(0.6931471805599453)
                    final_lse[query_row, h0] = lse0
                    final_lse[query_row, h1] = lse1
                if cutlass.const_expr(self.coalesced_epilogue and q + 1 < QUERY_TILE):
                    cute.arch.barrier(barrier_id=2, number_of_threads=256)

    # ------------------------------------------------------------------ kernel
    @cute.kernel
    def kernel(
        self,
        q_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        sm_scale_log2: Float32,
        q_stride_row_bytes: Int64,
        page_stride_bytes: Int64,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        head_tile, raw_tile, _ = cute.arch.block_idx()
        raw_tile = Int32(raw_tile)
        tile_index = raw_tile
        if batch == Int32(1):
            # Longest prefixes first.
            num_tiles = (total_q + Int32(QUERY_TILE - 1)) // Int32(QUERY_TILE)
            if raw_tile < num_tiles:
                tile_index = (num_tiles - Int32(1)) - raw_tile
        head_base = Int32(head_tile) * Int32(HEADS_PER_TILE)

        request = Int32(0)
        remaining = tile_index
        scan = Int32(0)
        found = Int32(0)
        tile_offset = Int32(0)
        while scan < batch:
            if found == Int32(0):
                scan_begin = Int32(cu_seqlens_q[scan])
                scan_end = Int32(cu_seqlens_q[scan + Int32(1)])
                scan_tiles = (scan_end - scan_begin + Int32(QUERY_TILE - 1)) // Int32(QUERY_TILE)
                if remaining < scan_tiles:
                    request = scan
                    tile_offset = remaining
                    found = Int32(1)
                else:
                    remaining -= scan_tiles
            scan += Int32(1)
        tile_valid = found
        query_start = Int32(cu_seqlens_q[request]) + tile_offset * Int32(QUERY_TILE)
        query_begin = Int32(cu_seqlens_q[request])
        query_end = Int32(cu_seqlens_q[request + Int32(1)])
        query_length = query_end - query_begin
        cache_length = Int32(cache_seqlens[request])

        first_chunk = Int32(0)
        if cutlass.const_expr(self.window_size is not None):
            visible_end_init = cache_length - query_length + (query_start - query_begin) + Int32(1)
            if visible_end_init > cache_length:
                visible_end_init = cache_length
            if visible_end_init < Int32(0):
                visible_end_init = Int32(0)
            visible_begin_0 = visible_end_init - Int32(self.window_size)
            if visible_begin_0 < Int32(0):
                visible_begin_0 = Int32(0)
            first_chunk = visible_begin_0 // Int32(CHUNK)

        causal_end = cache_length - query_length + (query_start - query_begin) + Int32(QUERY_TILE)
        if causal_end < Int32(0):
            causal_end = Int32(0)
        if causal_end > cache_length:
            causal_end = cache_length
        end_chunk = (causal_end + Int32(CHUNK - 1)) // Int32(CHUNK)
        active_chunks = end_chunk - first_chunk
        if tile_valid == Int32(0) or active_chunks < Int32(0):
            active_chunks = Int32(0)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        kv_addr = shared_ptr_to_u32(storage.kv.data_ptr())
        q_addr = shared_ptr_to_u32(storage.q.data_ptr())
        p_addr = shared_ptr_to_u32(storage.p.data_ptr())
        bms_addr = Int32(0)
        if cutlass.const_expr(self.bms):
            bms_addr = shared_ptr_to_u32(storage.bms.data_ptr())
        mbar_base = cute.recast_ptr(
            storage.q.data_ptr() + Int32(MBAR_OFFSET), dtype=cutlass.Uint64
        )

        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar_base + Int32(0), Int32(1))
            cute.arch.mbarrier_init(mbar_base + Int32(1), Int32(1))
        cute.arch.barrier()

        query_row_0 = query_start
        query_row_1 = query_start + Int32(1)
        query_row_2 = query_start + Int32(2)
        query_row_3 = query_start + Int32(3)
        query_valid_0 = Int32(1)
        if query_row_0 >= total_q or query_row_0 >= query_end or tile_valid == Int32(0):
            query_valid_0 = Int32(0)
        query_valid_1 = Int32(1)
        if query_row_1 >= total_q or query_row_1 >= query_end or tile_valid == Int32(0):
            query_valid_1 = Int32(0)
        query_valid_2 = Int32(1)
        if query_row_2 >= total_q or query_row_2 >= query_end or tile_valid == Int32(0):
            query_valid_2 = Int32(0)
        query_valid_3 = Int32(1)
        if query_row_3 >= total_q or query_row_3 >= query_end or tile_valid == Int32(0):
            query_valid_3 = Int32(0)

        table_base = request.to(Int64) * page_table_stride
        if active_chunks > Int32(0):
            if warp_id == Int32(0):
                init_hdr_count = Int32(2) if active_chunks > Int32(1) else Int32(1)
                self._issue_kv_half_chunk(
                    cache_bytes, page_table, table_base, page_stride_bytes,
                    cache_length, first_chunk * Int32(CHUNK), kv_addr, mbar_base + Int32(0), lane,
                    issue_bms_hdr=self.bms,
                    hdr_count=init_hdr_count,
                    hdr_dst0=bms_addr,
                    hdr_page0=first_chunk,
                    hdr_dst1=bms_addr + Int32(_BMS_HEADERS),
                    hdr_page1=first_chunk + Int32(1),
                )
        self._stage_query(
            q_bytes, q_addr, query_start, head_base, total_q, tid, q_stride_row_bytes,
        )
        cute.arch.barrier(barrier_id=1, number_of_threads=256)

        visible_end_0 = cache_length - query_length + (query_row_0 - query_begin) + Int32(1)
        if visible_end_0 > cache_length:
            visible_end_0 = cache_length
        if visible_end_0 < Int32(0):
            visible_end_0 = Int32(0)
        visible_end_1 = cache_length - query_length + (query_row_1 - query_begin) + Int32(1)
        if visible_end_1 > cache_length:
            visible_end_1 = cache_length
        if visible_end_1 < Int32(0):
            visible_end_1 = Int32(0)
        visible_end_2 = cache_length - query_length + (query_row_2 - query_begin) + Int32(1)
        if visible_end_2 > cache_length:
            visible_end_2 = cache_length
        if visible_end_2 < Int32(0):
            visible_end_2 = Int32(0)
        visible_end_3 = cache_length - query_length + (query_row_3 - query_begin) + Int32(1)
        if visible_end_3 > cache_length:
            visible_end_3 = cache_length
        if visible_end_3 < Int32(0):
            visible_end_3 = Int32(0)

        self._run_quad(
            q_addr, kv_addr, p_addr, bms_addr, mbar_base,
            cache_bytes, page_table, table_base, page_stride_bytes, cache_length,
            first_chunk, active_chunks,
            visible_end_0, visible_end_1, visible_end_2, visible_end_3,
            query_row_0, query_valid_0, query_valid_1, query_valid_2, query_valid_3,
            head_base, warp_id, lane, sm_scale_log2,
            output, final_lse,
        )


__all__ = ["DenseMlaIntPrefillKernel", "smem_bytes"]
