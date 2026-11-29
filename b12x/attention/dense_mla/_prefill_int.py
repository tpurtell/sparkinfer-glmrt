"""K3 dense-MLA prefill that reads K1 asymmetric int latent records natively.

The query-tiled twin of ``_prefill_fp8`` (its unified four-query tile) for the
payload-first ``i8`` / ``i4`` MLA records of ``kv_int_quant``:

    [latent codes][RoPE tail (BF16 or u8)][FP16 group-64 scales]
    [RoPE FP32 scale+offset when u8][group-64 zero points][pad]

The latent math is FP16 tensor-core math that is range-safe by construction:
no FP16 operand can exceed the FP16 range for any BF16 query or K1 record.

* A stored code ``c`` becomes ``(1024 + c) * 2^e`` with one byte permute and
  one FP16 subtract against the equally biased zero point leaves the exact
  ``(c - zp) * 2^e``, ``e <= 0`` (``e == 0`` in QK): at most 255 in magnitude.
* QK feeds that as the B operand and applies the FP16 group-64 scale to each
  group's FP32 partial, so the score carries no key rounding.  The query's
  latent features are staged in FP16 after a per-(query, head) power-of-two
  normalization (row maximum in ``[2^14, 2^15)``); the exact ``2^e`` comes
  back on the FP32 partial.
* PV keeps V unscaled and folds each record's group scale into the FP16
  probabilities held in registers: ``P' = P * f <= 65504`` since ``P <= 1``.
  A scale below one splits exactly as ``f * 2^e`` with ``f`` in ``[1, 2)``
  (``_scale_split``), so ``P'`` never loses bits to a small scale.

The RoPE tail stays BF16 math: a u8 tail is ``bf16(fma(code, s, o))``.

Accuracy limit of the FP16 query operand: one power of two normalizes a whole
(query, head) row, so a latent feature keeps at least BF16's eight bits only
down to ``2^-30`` of the row maximum; below that it loses bits and ``2^-39``
below it is staged as zero.  Nothing overflows, but a query whose score rests
on features that far under its largest one is not reproduced (the BF16 build
in ``_prefill_int_bf16`` is exact there).

Four query rows share every gathered half chunk of 32 records.  Each warp
scores eight candidates for its query pair and owns one 64-wide latent group
of the value product for all four rows.  The value bytes of a half chunk are
snapshotted into registers; the record buffer then stages the first half's
FP16 probabilities, the second half's use their own area, and the next gather
overlaps the second half's value product.  A half chunk that reaches past ``cache_length`` is
gathered per record with the request's token zero substituted for the invalid
tail (masked by the consumer, never poisoning PV).

Serves the single-split, non-windowed causal extend route.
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
    fmax_f32,
    byte_perm,
    get_ptr_as_int64,
    ld_global_nc_v4_u32,
    atomic_max_shared_f32,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m16n16x1_trans_b8,
    ldmatrix_m8n8x4_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_half2,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_u32,
    st_shared_v4_f32,
    st_shared_v4_u32,
)
from b12x.attention._shared.kv_int_quant import (
    MlaRecordLayout,
    cvt_f16_bits_to_f32,
    ld_shared_u8_zext,
    ld_shared_u16_zext,
    u8x4_rope_to_bf16x2x2,
)

from ._math import exp2_approx, log2_approx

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
# One 16-record slab of FP16 probabilities: four queries x sixteen heads.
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
# CuTe DSL reserves a static shared partition next to the dynamic storage.
_STATIC_SMEM = 1024
_MASK = -1.0e30


@dsl_user_op
def _bf16x2_scaled_to_f16x2(packed: Uint32, factor: Float32, *, loc=None, ip=None) -> Uint32:
    """Two BF16 values times a power of two, to FP16.

    ``factor`` is the row's ``2^-e`` normalizer (``_q_row_factors``): the row
    maximum lands in ``[2^14, 2^15)``, so no query value can overflow FP16.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(packed).ir_value(loc=loc, ip=ip), Float32(factor).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 blo, bhi;
                .reg .f32 flo, fhi;
                mov.b32 {blo, bhi}, $1;
                cvt.f32.bf16 flo, blo;
                cvt.f32.bf16 fhi, bhi;
                mul.f32 flo, flo, $2;
                mul.f32 fhi, fhi, $2;
                cvt.rn.f16x2.f32 $0, fhi, flo;
            }
            """,
            "=r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_absmax(acc: Uint32, packed: Uint32, *, loc=None, ip=None) -> Uint32:
    """``max(acc, |a|, |b|)`` over the magnitude bits of two BF16 values."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(acc).ir_value(loc=loc, ip=ip), Uint32(packed).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 lo, hi;
                and.b32 lo, $2, 0x7FFF;
                shr.b32 hi, $2, 16;
                and.b32 hi, hi, 0x7FFF;
                max.u32 lo, lo, hi;
                max.u32 $0, $1, lo;
            }
            """,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _q_row_post_factor_bits(amax_bits: Uint32, *, loc=None, ip=None) -> Uint32:
    """FP32 bits of ``2^e`` with ``e = exponent(row max) - 14`` (clamped so both
    ``2^e`` and ``2^-e`` are normal FP32): the row is staged times ``2^-e``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(amax_bits).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 e;
                shr.b32 e, $1, 23;
                and.b32 e, e, 255;
                max.u32 e, e, 15;
                sub.u32 e, e, 14;
                shl.b32 $0, e, 23;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(), [Uint32(bits).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def _scale_split(sc: Uint32, *, loc=None, ip=None):
    """Split two stored FP16 group scales into a P factor and a V exponent.

    For scale ``s = m * 2^(E-15)``: ``e_v = clamp(E, 1, 15) - 15`` in
    ``[-14, 0]``, the returned ``f16x2`` factor is ``s * 2^-e_v`` (exact: the
    scale itself for ``s >= 1``, its mantissa in ``[1, 2)`` for normal
    ``s < 1``, ``s * 2^14`` for a subnormal one) and the returned bytes are the
    FP16 exponent bytes ``(10 + clamp(E)) << 2`` that widen a code to
    ``(1024 + c) * 2^e_v``.  An Inf/NaN scale (a record of arbitrary bytes)
    splits as zero, so a zero probability times it stays zero.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(sc).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 h0, h1, e0, e1, f0, f1, s, fac;
            .reg .pred p0, p1;
            and.b32 h0, $2, 0xFFFF;
            shr.b32 h1, $2, 16;
            shr.b32 e0, h0, 10;
            and.b32 e0, e0, 31;
            shr.b32 e1, h1, 10;
            and.b32 e1, e1, 31;
            setp.eq.u32 p0, e0, 31;
            setp.eq.u32 p1, e1, 31;
            selp.b32 h0, 0, h0, p0;
            selp.b32 h1, 0, h1, p1;
            max.u32 e0, e0, 1;
            min.u32 e0, e0, 15;
            max.u32 e1, e1, 1;
            min.u32 e1, e1, 15;
            sub.u32 f0, 30, e0;
            sub.u32 f1, 30, e1;
            shl.b32 f0, f0, 10;
            shl.b32 f1, f1, 26;
            or.b32 fac, f0, f1;
            shl.b32 h1, h1, 16;
            or.b32 s, h0, h1;
            mul.f16x2 $0, s, fac;
            add.u32 e0, e0, 10;
            add.u32 e1, e1, 10;
            shl.b32 e0, e0, 2;
            shl.b32 e1, e1, 10;
            or.b32 $1, e0, e1;
        }
        """,
        "=r,=r,r",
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
def _mul_f16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(), [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "mul.f16x2 $0, $1, $2;", "=r,r,r",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def _bias_pairs_exp(word: Uint32, exps: Uint32, *, loc=None, ip=None):
    """Bytes ``(c0..c3)`` under exponent bytes ``(x0..x3)``: ``f16x2`` pairs
    ``((1024 + c_i) * 2^e_i)`` for records 0, 1 and 2, 3."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip), Uint32(exps).ir_value(loc=loc, ip=ip)],
        "{ prmt.b32 $0, $2, $3, 0x5140; prmt.b32 $1, $2, $3, 0x7362; }",
        "=r,=r,r,r",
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
def _u8x4_sub_exp_to_f16x2x2(
    word: Uint32, z01: Uint32, z89: Uint32, exps: Uint32, *, loc=None, ip=None,
):
    """Four ``u8`` codes of four records to two exact ``f16x2((code - zp_i) * 2^e_i)``
    words (``|.| <= 255``: unscaled, it cannot overflow)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (word, z01, z89, exps)],
        """
        {
            .reg .b32 p0, p1;
            prmt.b32 p0, $2, $5, 0x5140;
            prmt.b32 p1, $2, $5, 0x7362;
            sub.f16x2 $0, p0, $3;
            sub.f16x2 $1, p1, $4;
        }
        """,
        "=r,=r,r,r,r,r",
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
def _zp_bias_pair(zp: Uint32, *, loc=None, ip=None) -> Uint32:
    """``f16x2(1024 + zp, 1024 + zp)`` for a zero point below 1024."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(zp).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 t; shl.b32 t, $1, 16; or.b32 t, t, $1; or.b32 $0, t, 0x64006400; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u8x4_sub_bias_to_f16x2x2(word: Uint32, bias: Uint32, *, loc=None, ip=None):
    """Four ``u8`` codes to two exact ``f16x2(code - zp)`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip), Uint32(bias).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 m, p0, p1;
            mov.b32 m, 0x64646464;
            prmt.b32 p0, $2, m, 0x5140;
            prmt.b32 p1, $2, m, 0x5342;
            sub.f16x2 $0, p0, $3;
            sub.f16x2 $1, p1, $3;
        }
        """,
        "=r,=r,r,r",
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
def _u4x8_sub_bias_to_f16x2x4(word: Uint32, bias: Uint32, *, loc=None, ip=None):
    """Eight packed ``u4`` codes ``d0..d7`` to exact ``f16x2(code - zp)`` words
    ``(d0, d2)``, ``(d1, d3)``, ``(d4, d6)``, ``(d5, d7)``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip), Uint32(bias).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 xlo, xhi, m, p0, p1, p2, p3;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            mov.b32 m, 0x64646464;
            prmt.b32 p0, xlo, m, 0x5140;
            prmt.b32 p1, xhi, m, 0x5140;
            prmt.b32 p2, xlo, m, 0x5342;
            prmt.b32 p3, xhi, m, 0x5342;
            sub.f16x2 $0, p0, $5;
            sub.f16x2 $1, p1, $5;
            sub.f16x2 $2, p2, $5;
            sub.f16x2 $3, p3, $5;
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


def smem_bytes(record_bytes: int) -> int:
    """Dynamic shared storage of one tile (the three areas are 16-byte aligned)."""
    return Q_BYTES + max(HALF_CHUNK * int(record_bytes), STAGING_BYTES) + P_HALF_BYTES


class DenseMlaIntPrefillKernel:
    def __init__(
        self,
        *,
        num_heads: int,
        kv_layout: MlaRecordLayout,
        page_size: int = 64,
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
        self.kv_layout = lay
        self.num_heads = int(num_heads)
        self.page_size = int(page_size)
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
        total = smem_bytes(self.record_bytes)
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
    def _stage_query(
        self, q_bytes: cute.Tensor, q_addr: Int32, query_row: Int32, head_base: Int32,
        total_q: Int32, tid: Int32, q_stride_row_bytes: Int64,
    ):
        """Stage sixteen BF16 heads of four query rows, 64 threads per row.

        Each 32-dim unit is permuted so the score MMA's k-slots
        (2t, 2t+1, 2t+8, 2t+9) address the dimensions a non-transposed
        ldmatrix delivers to lane ``t`` from the stored codes: four
        consecutive bytes (i8, u8 tail) or eight consecutive nibbles (i4).
        A BF16 tail stays in natural order.
        """
        group = tid >> Int32(6)
        t = tid & Int32(63)
        row = query_row + group
        if row >= total_q:
            row = Int32(0)
        units_per_head = QK_DIM // 32
        latent_units = LATENT_DIM // 32
        # Per-(query, head) power-of-two normalization of the latent features:
        # FP16 holds every staged value whatever the BF16 query.  Pass 1 stages
        # the raw BF16 words and reduces each row's maximum into the table in
        # the pads of the first eight rows after each query pair's first
        # (addressable from the pair's own base); pass 2 converts the staged words in
        # place, scaled by the row's 2^-e.
        fac_base = q_addr + Int32(Q_ROW_BYTES + QK_DIM * 2)
        if tid < Int32(QUERY_TILE * HEADS_PER_TILE):
            st_shared_u32(
                fac_base
                + ((tid >> Int32(5)) * Int32(2 * HEADS_PER_TILE) + ((tid >> Int32(2)) & Int32(7)))
                * Int32(Q_ROW_BYTES)
                + (tid & Int32(3)) * Int32(4),
                Uint32(0))
        cute.arch.barrier(barrier_id=1, number_of_threads=256)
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
                h = (w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15)
                amax = Uint32(0)
                for i in cutlass.range_constexpr(16):
                    amax = _bf16x2_absmax(amax, h[i])
                entry = group * Int32(HEADS_PER_TILE) + head
                atomic_max_shared_f32(
                    fac_base
                    + ((entry >> Int32(5)) * Int32(2 * HEADS_PER_TILE) + ((entry >> Int32(2)) & Int32(7)))
                    * Int32(Q_ROW_BYTES)
                    + (entry & Int32(3)) * Int32(4),
                    _bits_to_f32(amax << Uint32(16)))
                if cutlass.const_expr(self.i4):
                    # Lane t's nibbles d0..d7 pair as (d0, d2), (d1, d3) and
                    # (d4, d6), (d5, d7): regroup the query words to match.
                    lo_a = [byte_perm(h[4 * t], h[4 * t + 1], Int32(0x5410)) for t in range(4)]
                    hi_a = [byte_perm(h[4 * t], h[4 * t + 1], Int32(0x7632)) for t in range(4)]
                    lo_b = [byte_perm(h[4 * t + 2], h[4 * t + 3], Int32(0x5410)) for t in range(4)]
                    hi_b = [byte_perm(h[4 * t + 2], h[4 * t + 3], Int32(0x7632)) for t in range(4)]
                    st_shared_v4_u32(dst, lo_a[0], lo_a[1], lo_a[2], lo_a[3])
                    st_shared_v4_u32(dst + Int32(16), hi_a[0], hi_a[1], hi_a[2], hi_a[3])
                    st_shared_v4_u32(dst + Int32(32), lo_b[0], lo_b[1], lo_b[2], lo_b[3])
                    st_shared_v4_u32(dst + Int32(48), hi_b[0], hi_b[1], hi_b[2], hi_b[3])
                else:
                    st_shared_v4_u32(dst, h[0], h[2], h[4], h[6])
                    st_shared_v4_u32(dst + Int32(16), h[1], h[3], h[5], h[7])
                    st_shared_v4_u32(dst + Int32(32), h[8], h[10], h[12], h[14])
                    st_shared_v4_u32(dst + Int32(48), h[9], h[11], h[13], h[15])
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
        cute.arch.barrier(barrier_id=1, number_of_threads=256)
        unit = t
        while unit < Int32(HEADS_PER_TILE * units_per_head):
            head = unit // Int32(units_per_head)
            ub = unit - head * Int32(units_per_head)
            if ub < Int32(latent_units):
                dst = (
                    q_addr
                    + group * Int32(HEADS_PER_TILE * Q_ROW_BYTES)
                    + head * Int32(Q_ROW_BYTES)
                    + ub * Int32(64)
                )
                entry = group * Int32(HEADS_PER_TILE) + head
                # 2^-e: FP32 exponent fields of 2^e and 2^-e sum to 254.
                inv = _bits_to_f32(
                    Uint32(254 << 23)
                    - _q_row_post_factor_bits(ld_shared_u32(
                        fac_base
                        + ((entry >> Int32(5)) * Int32(2 * HEADS_PER_TILE) + ((entry >> Int32(2)) & Int32(7)))
                        * Int32(Q_ROW_BYTES)
                        + (entry & Int32(3)) * Int32(4))))
                for part in cutlass.range_constexpr(4):
                    r0, r1, r2, r3 = ld_shared_v4_u32(dst + Int32(part * 16))
                    st_shared_v4_u32(
                        dst + Int32(part * 16),
                        _bf16x2_scaled_to_f16x2(r0, inv), _bf16x2_scaled_to_f16x2(r1, inv),
                        _bf16x2_scaled_to_f16x2(r2, inv), _bf16x2_scaled_to_f16x2(r3, inv))
            unit += Int32(64)

    # ------------------------------------------------------------------ gather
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
    ):
        rec = self.record_bytes
        if lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar, Int32(HALF_CHUNK * rec))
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
                token = Int32(0)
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

    # ------------------------------------------------------------------ math
    @cute.jit
    def _scores(self, q_addr: Int32, s_kv: Int32, first_in_half: Int32, lane: Int32):
        """Sixteen heads x 8 candidates for the two queries staged at ``q_addr``."""
        rec = self.record_bytes
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col_bytes = (lane >> Int32(4)) * Int32(16)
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
        if cutlass.const_expr(not self.i4):
            # The two candidates' eight FP16 group scales: one 16-byte load each.
            sc_c0 = ld_shared_v4_u32(rec_c + Int32(self.scales_offset))
            sc_c1 = ld_shared_v4_u32(rec_c + Int32(rec + self.scales_offset))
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
                    zp = _zp_bias_pair((
                        ld_shared_u8_zext(rec_b + Int32(self.zps_offset + g // 2))
                        >> Uint32(4 * (g % 2))
                    ) & Uint32(0xF))
                else:
                    zp = _zp_bias_pair(ld_shared_u8_zext(rec_b + Int32(self.zps_offset + g)))
                for step in cutlass.range_constexpr(2 if self.i4 else 4):
                    operands = []
                    if cutlass.const_expr(self.i4):
                        j = sub * 2 + step
                        o0, o1, o2, o3 = _u4x8_sub_bias_to_f16x2x4(k_slab[j], zp)
                        dims = (slab * 4 + j) * 32
                        operands.append((dims, o0, o1))
                        operands.append((dims + 16, o2, o3))
                    else:
                        b0, b1 = _u8x4_sub_bias_to_f16x2x2(k_slab[step], zp)
                        operands.append((g * 64 + step * 16, b0, b1))
                    for i in cutlass.range_constexpr(len(operands)):
                        dims, b0, b1 = operands[i]
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q0_lane + Int32(dims * 2))
                        part0[0], part0[1], part0[2], part0[3] = f16_mma_m16n8k16_f32(
                            part0[0], part0[1], part0[2], part0[3], a0, a1, a2, a3, b0, b1,
                        )
                        c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q1_lane + Int32(dims * 2))
                        part1[0], part1[1], part1[2], part1[3] = f16_mma_m16n8k16_f32(
                            part1[0], part1[1], part1[2], part1[3], c0, c1, c2, c3, b0, b1,
                        )
                if cutlass.const_expr(self.i4):
                    s0 = cvt_f16_bits_to_f32(
                        ld_shared_u16_zext(rec_c + Int32(self.scales_offset + 2 * g))
                    )
                    s1 = cvt_f16_bits_to_f32(
                        ld_shared_u16_zext(rec_c + Int32(rec + self.scales_offset + 2 * g))
                    )
                elif cutlass.const_expr(g % 2 == 0):
                    s0 = cvt_f16_bits_to_f32(sc_c0[g // 2])
                    s1 = cvt_f16_bits_to_f32(sc_c1[g // 2])
                else:
                    s0 = cvt_f16_bits_to_f32(sc_c0[g // 2] >> Uint32(16))
                    s1 = cvt_f16_bits_to_f32(sc_c1[g // 2] >> Uint32(16))
                qk0[0] = qk0[0] + part0[0] * s0
                qk0[1] = qk0[1] + part0[1] * s1
                qk0[2] = qk0[2] + part0[2] * s0
                qk0[3] = qk0[3] + part0[3] * s1
                qk1[0] = qk1[0] + part1[0] * s0
                qk1[1] = qk1[1] + part1[1] * s1
                qk1[2] = qk1[2] + part1[2] * s0
                qk1[3] = qk1[3] + part1[3] * s1
        # Undo the staged rows' power-of-two normalization (exact) before the
        # RoPE tail, whose query features are staged unscaled.
        f_lane = (
            q_addr + Int32(Q_ROW_BYTES + QK_DIM * 2)
            + (gid >> Int32(2)) * Int32(Q_ROW_BYTES) + (gid & Int32(3)) * Int32(4)
        )
        # The table holds each row's maximum; 2^e follows from its exponent.
        f0_lo = _bits_to_f32(_q_row_post_factor_bits(ld_shared_u32(f_lane)))
        f0_hi = _bits_to_f32(_q_row_post_factor_bits(ld_shared_u32(f_lane + Int32(2 * Q_ROW_BYTES))))
        f1_lo = _bits_to_f32(_q_row_post_factor_bits(ld_shared_u32(f_lane + Int32(4 * Q_ROW_BYTES))))
        f1_hi = _bits_to_f32(_q_row_post_factor_bits(ld_shared_u32(f_lane + Int32(6 * Q_ROW_BYTES))))
        qk0[0] = qk0[0] * f0_lo
        qk0[1] = qk0[1] * f0_lo
        qk0[2] = qk0[2] * f0_hi
        qk0[3] = qk0[3] * f0_hi
        qk1[0] = qk1[0] * f1_lo
        qk1[1] = qk1[1] * f1_lo
        qk1[2] = qk1[2] * f1_hi
        qk1[3] = qk1[3] * f1_hi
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
        """P factors, biased zero points and V exponent bytes of four records."""
        pf01, x01 = _scale_split(sc01)
        pf89, x89 = _scale_split(sc89)
        exps = x01 | (x89 << Uint32(16))
        z01, z89 = _bias_pairs_exp(zps, exps)
        return pf01, pf89, z01, z89, exps

    @cute.jit
    def _value_operand(self, codes, n: cutlass.Constexpr, sz):
        """FP16 B operand ``(b0, b1)`` of accumulator tile ``n`` of the group."""
        _pf01, _pf89, z01, z89, exps = sz
        if cutlass.const_expr(self.i4):
            code = codes[n // 2]
            if cutlass.const_expr(n % 2 == 0):
                nib = code & Uint32(0x0F0F0F0F)
            else:
                nib = (code >> Uint32(4)) & Uint32(0x0F0F0F0F)
            return _u8x4_sub_exp_to_f16x2x2(nib, z01, z89, exps)
        return _u8x4_sub_exp_to_f16x2x2(codes[n], z01, z89, exps)

    @cute.jit
    def _run_quad(
        self,
        q_addr: Int32,
        kv_base: Int32,
        p_base: Int32,
        mbar_base,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        table_base: Int64,
        page_stride_bytes: Int64,
        cache_length: Int32,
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
        q_pair_addr = q_addr + q_pair * Int32(2 * HEADS_PER_TILE * Q_ROW_BYTES)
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
        phase = Int32(0)
        for local in cutlass.range(active_chunks, unroll=1):
            chunk_begin = Int32(local) * Int32(CHUNK)

            # --- Half chunk 0 (records 0..31) ---
            cute.arch.mbarrier_wait(mbar_base + Int32(0), phase=phase)
            qk_h0_a, qk_h0_b = self._scores(q_pair_addr, kv_base, first_in_half_h0, lane)
            codes0, sc01_0, sc89_0, zps0 = self._snapshot_values(kv_base, warp_id, lane)
            codes1, sc01_1, sc89_1, zps1 = self._snapshot_values(slab1, warp_id, lane)

            cute.arch.barrier(barrier_id=2, number_of_threads=256)
            if warp_id == Int32(0):
                self._issue_kv_half_chunk(
                    cache_bytes, page_table, table_base, page_stride_bytes,
                    cache_length, chunk_begin + Int32(HALF_CHUNK), kv_base,
                    mbar_base + Int32(1), lane,
                )

            c0 = chunk_begin + first_in_half_h0 + tid * Int32(2)
            if c0 >= vis_a:
                qk_h0_a[0] = Float32(_MASK)
                qk_h0_a[2] = Float32(_MASK)
            if c0 + Int32(1) >= vis_a:
                qk_h0_a[1] = Float32(_MASK)
                qk_h0_a[3] = Float32(_MASK)
            if c0 >= vis_b:
                qk_h0_b[0] = Float32(_MASK)
                qk_h0_b[2] = Float32(_MASK)
            if c0 + Int32(1) >= vis_b:
                qk_h0_b[1] = Float32(_MASK)
                qk_h0_b[3] = Float32(_MASK)
            for r in cutlass.range_constexpr(4):
                qk_h0_a[r] = qk_h0_a[r] * scale_log2
                qk_h0_b[r] = qk_h0_b[r] * scale_log2

            # --- Half chunk 1 (records 32..63) ---
            cute.arch.mbarrier_wait(mbar_base + Int32(1), phase=phase)
            phase ^= Int32(1)
            qk_h1_a, qk_h1_b = self._scores(q_pair_addr, kv_base, first_in_half_h1, lane)
            codes2, sc01_2, sc89_2, zps2 = self._snapshot_values(kv_base, warp_id, lane)
            codes3, sc01_3, sc89_3, zps3 = self._snapshot_values(slab1, warp_id, lane)

            c1 = chunk_begin + Int32(HALF_CHUNK) + first_in_half_h1 + tid * Int32(2)
            if c1 >= vis_a:
                qk_h1_a[0] = Float32(_MASK)
                qk_h1_a[2] = Float32(_MASK)
            if c1 + Int32(1) >= vis_a:
                qk_h1_a[1] = Float32(_MASK)
                qk_h1_a[3] = Float32(_MASK)
            if c1 >= vis_b:
                qk_h1_b[0] = Float32(_MASK)
                qk_h1_b[2] = Float32(_MASK)
            if c1 + Int32(1) >= vis_b:
                qk_h1_b[1] = Float32(_MASK)
                qk_h1_b[3] = Float32(_MASK)
            for r in cutlass.range_constexpr(4):
                qk_h1_a[r] = qk_h1_a[r] * scale_log2
                qk_h1_b[r] = qk_h1_b[r] * scale_log2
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
            st_shared_u32(dst_p_h0, pack_f32x2_to_half2(prob_h0_a[0], prob_h0_a[1]))
            st_shared_u32(
                dst_p_h0 + Int32(4), pack_f32x2_to_half2(prob_h0_a[2], prob_h0_a[3])
            )
            st_shared_u32(
                dst_p_h0 + Int32(512), pack_f32x2_to_half2(prob_h0_b[0], prob_h0_b[1])
            )
            st_shared_u32(
                dst_p_h0 + Int32(516), pack_f32x2_to_half2(prob_h0_b[2], prob_h0_b[3])
            )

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
            st_shared_u32(dst_p_h1, pack_f32x2_to_half2(prob_h1_a[0], prob_h1_a[1]))
            st_shared_u32(
                dst_p_h1 + Int32(4), pack_f32x2_to_half2(prob_h1_a[2], prob_h1_a[3])
            )
            st_shared_u32(
                dst_p_h1 + Int32(512), pack_f32x2_to_half2(prob_h1_b[0], prob_h1_b[1])
            )
            st_shared_u32(
                dst_p_h1 + Int32(516), pack_f32x2_to_half2(prob_h1_b[2], prob_h1_b[3])
            )

            for half in cutlass.range_constexpr(2):
                if cutlass.const_expr(half == 1):
                    # Barrier C: the record buffer's P and sums are consumed and
                    # the second half's P is staged.
                    cute.arch.barrier(barrier_id=2, number_of_threads=256)
                    if local + Int32(1) < active_chunks and warp_id == Int32(0):
                        self._issue_kv_half_chunk(
                            cache_bytes, page_table, table_base, page_stride_bytes,
                            cache_length, chunk_begin + Int32(CHUNK), kv_base,
                            mbar_base + Int32(0), lane,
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
                    # The record's group scale rides the probabilities:
                    # P' = P * factor <= 65504 (P <= 1), V stays unscaled.
                    p_regs = []
                    for q in cutlass.range_constexpr(QUERY_TILE):
                        r0, r1, r2, r3 = ld_shared_v4_u32(
                            src_p + Int32(slab * P_SLAB_BYTES + q * 512))
                        p_regs.append((
                            _mul_f16x2(r0, sz[0]), _mul_f16x2(r1, sz[0]),
                            _mul_f16x2(r2, sz[1]), _mul_f16x2(r3, sz[1]),
                        ))
                    for n in cutlass.range_constexpr(8):
                        b0, b1 = self._value_operand(codes, n, sz)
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

            for q in cutlass.range_constexpr(QUERY_TILE):
                for i in cutlass.range_constexpr(32):
                    acc_frag[q * 32 + i] = acc[q][i]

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
        causal_end = cache_length - query_length + (query_start - query_begin) + Int32(QUERY_TILE)
        if causal_end < Int32(0):
            causal_end = Int32(0)
        if causal_end > cache_length:
            causal_end = cache_length
        active_chunks = (causal_end + Int32(CHUNK - 1)) // Int32(CHUNK)
        if tile_valid == Int32(0):
            active_chunks = Int32(0)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        kv_addr = shared_ptr_to_u32(storage.kv.data_ptr())
        q_addr = shared_ptr_to_u32(storage.q.data_ptr())
        p_addr = shared_ptr_to_u32(storage.p.data_ptr())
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
                self._issue_kv_half_chunk(
                    cache_bytes, page_table, table_base, page_stride_bytes,
                    cache_length, Int32(0), kv_addr, mbar_base + Int32(0), lane,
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
            q_addr, kv_addr, p_addr, mbar_base,
            cache_bytes, page_table, table_base, page_stride_bytes, cache_length,
            active_chunks,
            visible_end_0, visible_end_1, visible_end_2, visible_end_3,
            query_row_0, query_valid_0, query_valid_1, query_valid_2, query_valid_3,
            head_base, warp_id, lane, sm_scale_log2,
            output, final_lse,
        )


__all__ = ["DenseMlaIntPrefillKernel", "smem_bytes"]
