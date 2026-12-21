"""CuTe DSL kernels composed into the MiMo V2 (``mimo_*``) AOT programs.

Every kernel takes raw pointers and a runtime ``rows``. Arithmetic follows
the transformers ``modeling_mimo_v2_flash`` rounding points where they are
cheap to keep (every BF16 tensor the reference materializes is rounded here
too); RoPE is FP32 from an FP32 ``cos_sin`` table and rounded once, and the
attention softmax is FP32 with BF16 probabilities for the PV product.

RoPE is NeoX style on the first 64 dims of every 192-wide query/key head
(``partial_rotary_factor`` 0.334): ``out[i] = x[i] cos_i - x[32+i] sin_i``,
``out[32+i] = x[32+i] cos_i + x[i] sin_i`` for ``i < 32``; ``cos_sin`` is FP32
``[P, 64]``, the cos of the 32 frequencies ``theta^(-2i/64)`` then their sin
(one table per theta: full layers 5e6, SWA layers 1e4).

KV record (one per token, BF16): every KV head's 192-wide key (RoPE applied)
then every KV head's 128-wide value times ``v_scale`` (``record_elems =
kv_heads * 320``).

8-bit KV record (``kv8``, :func:`fp8_record_bytes`): the same keys and values
rounded to BF16 as above, then quantized with one FP32 scale per ``kv_group``
dims of each head's key and value (64 or 32; 0: one per key, one per value):
``"s8"`` signed bytes ``clamp(rne(x / s), -127, 127)`` with ``s = amax / 127``,
``"e4m3"`` E4M3 ``rn(x / s)`` with ``s = amax / 448`` (``s = 1`` for an all-zero
group). Layout: ``[G, 192]`` keys, ``[G, 128]`` values, ``[G, 192 / kv_group]``
FP32 key scales, ``[G, 128 / kv_group]`` FP32 value scales, zero padding to 16
bytes. Attention widens each key/value to ``bf16(q * s)`` in shared memory and
runs the BF16 MMAs unchanged. On the MiMo goldens E4M3 keys are too coarse
(3-bit mantissa: KL(golden||engine) +0.235 on V2 Flash, +0.012 on V2.6 Pro over
BF16 records) while int8 per 32 dims stays within noise (-0.0002, +0.0015).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import LayoutEnum

from b12x._lib.intrinsics import (
    atomic_add_shared_i32, div_rn_f32, fabs_f32, fmax_f32, ld_global_nc_f32, ld_global_nc_v2_u32, ld_global_nc_v4_u32,
    ld_global_v4_u32, ld_shared_f32, ld_shared_u32, ld_shared_v2_u32, ld_shared_v4_u32,
    pack_f32x2_to_bfloat2, shared_ptr_to_u32,
    st_global_u32, st_global_v2_f32, st_global_v2_u32, st_global_v4_u32,
    st_shared_f32, st_shared_v4_u32, u32_as_f32,
)
from b12x.attention._shared.gqa_bms_rht128 import rht_bms_head_strided32
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS, GQA_BMS_FORMATS, GQA_INT_FORMATS,
    decode_packed_int_group_scale_f16_bias, integer_bms_channels, integer_page_layout,
    integer_record_layout, load_staged_int_group_scale_f16_bias, load_staged_sealkv_i4_scale,
    stage_int_head_meta_async, stage_sealkv_i4_head_async,
    store_bms_open_head_strided32, store_int_head_strided32, zero_record_pad,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_SEAL_ROWS, is_bms_fmt, sealkv_i4_gqa_header_layout,
    shfl_idx_f32, u4x8_asym_f16_1024_fma_mu_to_bf16x2x4, u4x8_asym_f16_1024_fma_to_bf16x2x4,
    u8x8_asym_f16_1024_fma_to_bf16x2x4, zero_bms_page_headers,
)
from b12x.attention._shared.contiguous import layout_utils
from b12x.attention._shared.contiguous.forward import warp_mma_gemm
from b12x.attention._shared.contiguous.softmax import Softmax
from b12x.attention.paged._selected_forward import _cp_async_load_128b_zfill

from ._fp8_weights import _e4m3x8_scaled_bf16, _ld_f32
from ._glm_kernels import _bf16, _warp_max
from ._live_rows import exit_thread, issue_live_rows, load_live_rows, load_row_held, resolve_live_rows
from ._gqa_warp_verify import (
    finalize_scale_m0_warp, finalize_scale_warp, load_q_regs_slice,
    online_softmax_pack_m0_n32_sp,
    online_softmax_pack_warp_n32_sp,
    pv_bf16_sp_m0_swiz_warp_n32_q64, pv_bf16_sp_swiz_warp_n32_q64,
    qk_bf16_swiz_warp_d256_n32, qk_bf16_swiz_warp_d256_n32_splitq,
    rcp_approx_ftz_f32,
)

ROPE_HALF = 32
LOG2_E = 1.4426950408889634
MAX_SPLITS = 64


@cute.jit
def row_split_count(position: Int64, cap: Int32, split_chunk: cutlass.Constexpr, window: cutlass.Constexpr):
    """Split count of one row: ``clamp(ceil(keys / split_chunk), 1, cap)``.

    ``keys`` is the row's visible key count (``position + 1``, at most the
    window). Nothing else enters: the count cannot depend on which other rows
    share the launch, so a row's tiles and reduction order are the same in
    decode and in any verify burst. ``cap`` is a static device limit, the same
    for every launch.
    """
    keys = position + Int64(1)
    if const_expr(window > 0):
        keys = cutlass.select_(keys > Int64(window), Int64(window), keys)
    n = (keys + Int64(split_chunk - 1)) // Int64(split_chunk)
    n = cutlass.select_(n < Int64(1), Int64(1), n)
    n = cutlass.select_(n > Int64(cap), Int64(cap), n)
    return Int32(n)


def _ceil(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


@cute.jit
def _i4_bankfree_tok_stripe(linear: Int32):
    """Map linear 16B-chunk index (0..255) to bank-conflict-free (token, 32-elem stripe) for width=128."""
    half_l = (linear >> Int32(3)) & Int32(1)
    token = ((linear >> Int32(4)) << Int32(2)) | ((linear >> Int32(1)) & Int32(3))
    stripe = (half_l << Int32(1)) | (linear & Int32(1))
    return token, stripe


KV8_FORMATS = ("e4m3", "s8")
KV8_MAX = {"e4m3": 448.0, "s8": 127.0}


def fp8_scale_counts(kv_group: int, head: int = 192, v_head: int = 128) -> tuple[int, int]:
    """FP32 scales per KV head of an 8-bit record: (key, value)."""
    if int(kv_group) == 0:
        return 1, 1
    if int(kv_group) not in (32, 64):
        raise ValueError("kv_group is 32, 64 or 0 (per head)")
    return head // int(kv_group), v_head // int(kv_group)


@dsl_user_op
def _s8x8_scaled_bf16(lo, hi, s, *, loc=None, ip=None):
    """bf16(int8 * s) for eight packed signed bytes, as four bf16x2 words. Each byte, biased by
    128, becomes the low mantissa byte of 2^23 (``prmt``), so ``float - (2^23 + 128)`` is the
    integer exactly without an I2F conversion."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip),
         Float32(s).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 x0, x1, m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            xor.b32 x0, $4, 0x80808080;
            xor.b32 x1, $5, 0x80808080;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, x0, m, 0x7440;
            prmt.b32 u1, x0, m, 0x7441;
            prmt.b32 u2, x0, m, 0x7442;
            prmt.b32 u3, x0, m, 0x7443;
            prmt.b32 u4, x1, m, 0x7440;
            prmt.b32 u5, x1, m, 0x7441;
            prmt.b32 u6, x1, m, 0x7442;
            prmt.b32 u7, x1, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, 0f4B000080;
            sub.f32 f1, f1, 0f4B000080;
            sub.f32 f2, f2, 0f4B000080;
            sub.f32 f3, f3, 0f4B000080;
            sub.f32 f4, f4, 0f4B000080;
            sub.f32 f5, f5, 0f4B000080;
            sub.f32 f6, f6, 0f4B000080;
            sub.f32 f7, f7, 0f4B000080;
            mul.rn.f32 f0, f0, $6;
            mul.rn.f32 f1, f1, $6;
            mul.rn.f32 f2, f2, $6;
            mul.rn.f32 f3, f3, $6;
            mul.rn.f32 f4, f4, $6;
            mul.rn.f32 f5, f5, $6;
            mul.rn.f32 f6, f6, $6;
            mul.rn.f32 f7, f7, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,r,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip)
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _f32_to_s8(x, *, loc=None, ip=None):
    """``x`` rounded to the nearest integer (ties to even), clamped to [-127, 127]."""
    return Int32(llvm.inline_asm(
        T.i32(), [Float32(x).ir_value(loc=loc, ip=ip)],
        "{ .reg .s32 t; cvt.rni.s32.f32 t, $1; max.s32 t, t, -127; min.s32 $0, t, 127; }", "=r,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def fp8_record_bytes(kv_heads: int, kv_group: int = 64, head: int = 192, v_head: int = 128) -> int:
    """Bytes of one token's FP8 KV record (E4M3 keys, values, FP32 scales, padded to 16)."""
    sk, sv = fp8_scale_counts(kv_group, head, v_head)
    raw = int(kv_heads) * (head + v_head) + 4 * int(kv_heads) * (sk + sv)
    return (raw + 15) // 16 * 16


# ---------------------------------------------------------------------------
# Producer epilogue: partial RoPE, value scale, KV record
# ---------------------------------------------------------------------------


@dsl_user_op
def _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(
    word: Uint32,
    scale: Float32,
    neg_1024_zp_scale: Float32,
    mu_word: Uint32,
    mu_scale: Float32,
    *,
    loc=None,
    ip=None,
):
    """Bit-identical to ``u4x8_asym_f16_1024_fma_mu_to_bf16x2x4`` with pair-interleaved live ranges
    so 512-thread prefill CTAs stay at 0 stack / 0 local spills within the 128-reg/thread ceiling."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(neg_1024_zp_scale).ir_value(loc=loc, ip=ip),
            Uint32(mu_word).ir_value(loc=loc, ip=ip),
            Float32(mu_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, r0, r1, mx, mlo, mhi, m, u0, u1;
            .reg .f16 h0, h1, h2, h3;
            .reg .f32 f0, f1, qm0, qm1;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            xor.b32 mx, $7, 0x88888888;
            and.b32 mlo, mx, 0x0F0F0F0F;
            shr.b32 mhi, mx, 4;
            and.b32 mhi, mhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;

            prmt.b32 r0, xlo, 0x00006400, 0x5150;
            prmt.b32 r1, xhi, 0x00006400, 0x5150;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            fma.rn.f32 f0, f0, $5, $6;
            fma.rn.f32 f1, f1, $5, $6;
            prmt.b32 u0, mlo, m, 0x7440;
            prmt.b32 u1, mhi, m, 0x7440;
            mov.b32 qm0, u0;
            mov.b32 qm1, u1;
            sub.f32 qm0, qm0, 0f4B000008;
            sub.f32 qm1, qm1, 0f4B000008;
            fma.rn.f32 f0, qm0, $8, f0;
            fma.rn.f32 f1, qm1, $8, f1;
            cvt.rn.bf16x2.f32 $0, f1, f0;

            cvt.f32.f16 f0, h2;
            cvt.f32.f16 f1, h3;
            fma.rn.f32 f0, f0, $5, $6;
            fma.rn.f32 f1, f1, $5, $6;
            prmt.b32 u0, mlo, m, 0x7441;
            prmt.b32 u1, mhi, m, 0x7441;
            mov.b32 qm0, u0;
            mov.b32 qm1, u1;
            sub.f32 qm0, qm0, 0f4B000008;
            sub.f32 qm1, qm1, 0f4B000008;
            fma.rn.f32 f0, qm0, $8, f0;
            fma.rn.f32 f1, qm1, $8, f1;
            cvt.rn.bf16x2.f32 $1, f1, f0;

            prmt.b32 r0, xlo, 0x00006400, 0x5352;
            prmt.b32 r1, xhi, 0x00006400, 0x5352;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            fma.rn.f32 f0, f0, $5, $6;
            fma.rn.f32 f1, f1, $5, $6;
            prmt.b32 u0, mlo, m, 0x7442;
            prmt.b32 u1, mhi, m, 0x7442;
            mov.b32 qm0, u0;
            mov.b32 qm1, u1;
            sub.f32 qm0, qm0, 0f4B000008;
            sub.f32 qm1, qm1, 0f4B000008;
            fma.rn.f32 f0, qm0, $8, f0;
            fma.rn.f32 f1, qm1, $8, f1;
            cvt.rn.bf16x2.f32 $2, f1, f0;

            cvt.f32.f16 f0, h2;
            cvt.f32.f16 f1, h3;
            fma.rn.f32 f0, f0, $5, $6;
            fma.rn.f32 f1, f1, $5, $6;
            prmt.b32 u0, mlo, m, 0x7443;
            prmt.b32 u1, mhi, m, 0x7443;
            mov.b32 qm0, u0;
            mov.b32 qm1, u1;
            sub.f32 qm0, qm0, 0f4B000008;
            sub.f32 qm1, qm1, 0f4B000008;
            fma.rn.f32 f0, qm0, $8, f0;
            fma.rn.f32 f1, qm1, $8, f1;
            cvt.rn.bf16x2.f32 $3, f1, f0;
        }
        """,
        "=r,=r,=r,=r,r,f,f,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


class MimoQkvRope:
    """``qkv [rows, N*192 + R]`` (``[q_proj | k_proj | v_proj]``) -> ``query
    [rows, N, 192]`` with RoPE on dims 0:64 of every head, and the token's KV
    record at ``cache + slots[row] * R`` (negative slots skip): keys with
    RoPE, values ``bf16(v * v_scale)``. One CTA per row.

    BMS open-page writer (``kv_int in ("i4m", "i8:i4m")``, ``page_rows == 64``):
    addresses ``cache`` in strict ``Int64`` via ``(slot // 64) * page_stride_bytes
    + (slot % 64) * record_bytes``, zeros the 4 ``sealkv_i4`` page headers on
    ``slot % 64 == 0``, writes K1-identical open-page records via
    ``store_bms_open_head_strided32``, and mirrors post-RoPE BF16 BMS channels
    (``[K|V]`` for ``i4m``, ``[V]`` for ``i8:i4m``) into persistent open-page
    ``staging`` (when ``staging_slots[row] >= 0``, zero deref when ``< 0``) and
    reusable per-launch ``launch_rows`` (when ``launch_rows_stride > 0``, zero
    deref on decode when ``launch_rows_stride == 0``).

    Precondition (I1): a single launch must never write tokens from two distinct
    64-token pages to the same persistent ``staging_slot >= 0`` before sealing;
    callers must split page-crossing decode/replay/prefill chunks and seal
    between chunks, setting ``staging_slots[row] = -1`` for complete interior
    prefill pages sealed from ``launch_rows``.
    """

    threads = 256

    def __init__(self, *, heads: int, kv_heads: int, v_scale: float, head: int = 192, v_head: int = 128,
                 k_stride: int | None = None, kv8: str | None = None, kv_group: int = 64,
                 kv_int: str | None = None, page_rows: int = 64):
        self.heads, self.kv_heads = int(heads), int(kv_heads)
        self.head, self.v_head = int(head), int(v_head)
        self.page_rows = int(page_rows)
        if kv8 is not None and kv8 not in KV8_FORMATS:
            raise ValueError(f"kv8 is one of {KV8_FORMATS}")
        self.kv8, self.kv_fp8, self.kv_group = kv8, kv8 is not None, int(kv_group)
        if kv_int in ("i4mr", "i8:i4mr"):
            raise ValueError(
                f"rotated BMS KV format {kv_int!r} (+RHT_128) is not yet supported in MimoQkvRope"
            )
        if kv_int is not None and (kv8 is not None or kv_group != 64):
            raise ValueError("integer KV requires group 64 and no legacy KV format")
        if kv_int is not None and kv_int not in GQA_ALL_INT_FORMATS:
            raise ValueError(
                f"unsupported integer KV format {kv_int!r}; supported: {GQA_ALL_INT_FORMATS}"
            )
        self.is_bms = kv_int in GQA_BMS_FORMATS
        self.int_layout = (integer_record_layout(self.kv_heads, head, v_head, kv_int)
                           if kv_int is not None else None)
        self.k_scales, self.v_scales = fp8_scale_counts(self.kv_group, self.head, self.v_head)
        self.record_bytes = fp8_record_bytes(self.kv_heads, self.kv_group, self.head, self.v_head) if self.kv_fp8 \
            else self.kv_heads * (self.head + self.v_head) * 2
        if self.int_layout is not None:
            self.record_bytes = self.int_layout.record_bytes
        if self.is_bms:
            if self.page_rows != KV_BMS_SEAL_ROWS:
                raise ValueError(
                    f"MimoQkvRope BMS kv_int {kv_int!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
                    f"got {self.page_rows}"
                )
            self.page_layout = integer_page_layout(
                self.kv_heads, self.head, self.v_head, kv_int, page_rows=self.page_rows
            )
            self.page_stride_bytes = self.page_layout.page_stride_bytes
            self.k_is_bms = is_bms_fmt(self.int_layout.k_fmt)
            self.v_is_bms = is_bms_fmt(self.int_layout.v_fmt)
            self.bms_channels = integer_bms_channels(self.int_layout)
            self.k_stage_bytes = (self.kv_heads * self.head * 2) if self.k_is_bms else 0
            self.v_stage_bytes = (self.kv_heads * self.v_head * 2) if self.v_is_bms else 0
            self.stage_row_bytes = self.k_stage_bytes + self.v_stage_bytes
        else:
            self.page_layout = None
            self.page_stride_bytes = self.page_rows * self.record_bytes
            self.k_is_bms = False
            self.v_is_bms = False
            self.bms_channels = 0
            self.k_stage_bytes = 0
            self.v_stage_bytes = 0
            self.stage_row_bytes = 0
        # Key heads are k_stride apart in qkv (zero padding past each 192-wide key).
        self.k_stride = self.head if k_stride is None else int(k_stride)
        self.v_scale = float(v_scale)
        self.q_width = self.heads * self.head
        self.record = self.kv_heads * (self.head + self.v_head)
        self.width = self.q_width + self.kv_heads * (self.k_stride + self.v_head)

    @cute.jit
    def _launch(self, qkv: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer, rows: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None, staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None, staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None,
                rht_v_signs: cute.Pointer | None = None):
        m = Int64(rows)
        qkv_t = cute.make_tensor(qkv, cute.make_layout((m, self.width), stride=(self.width, 1)))
        pos_t = cute.make_tensor(positions, cute.make_layout((m,)))
        slots_t = cute.make_tensor(slots, cute.make_layout((m,)))
        query_t = cute.make_tensor(query, cute.make_layout((m, self.q_width), stride=(self.q_width, 1)))
        if const_expr(self.is_bms):
            if const_expr(
                staging is None
                or staging_slots is None
                or launch_rows is None
                or staging_slot_stride is None
                or launch_rows_stride is None
            ):
                raise ValueError(
                    "MimoQkvRope BMS requires staging, staging_slots, launch_rows, "
                    "staging_slot_stride, and launch_rows_stride"
                )
            if const_expr(rht_v_signs is not None):
                if const_expr(not self.v_is_bms or self.v_head not in (128, 256)):
                    raise ValueError("MimoQkvRope rht_v_signs requires 128/256-dim BMS values")
                if const_expr(live_rows_ptr is not None):
                    raise ValueError("MimoQkvRope rht_v_signs requires live_rows=False")
                if rows > Int32(0):
                    stage_slots_t = cute.make_tensor(staging_slots, cute.make_layout((m,)))
                    self.bms_kernel(
                        qkv_t, pos_t, cos_sin, slots_t, query_t, cache,
                        staging, stage_slots_t, launch_rows, staging_slot_stride, launch_rows_stride,
                        rht_v_signs=rht_v_signs,
                    ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
            elif rows > Int32(0):
                stage_slots_t = cute.make_tensor(staging_slots, cute.make_layout((m,)))
                if const_expr(live_rows_ptr is None):
                    self.bms_kernel(
                        qkv_t, pos_t, cos_sin, slots_t, query_t, cache,
                        staging, stage_slots_t, launch_rows, staging_slot_stride, launch_rows_stride,
                    ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
                else:
                    self.bms_kernel(
                        qkv_t, pos_t, cos_sin, slots_t, query_t, cache,
                        staging, stage_slots_t, launch_rows, staging_slot_stride, launch_rows_stride,
                        rows, live_rows_ptr,
                    ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            if const_expr(rht_v_signs is not None):
                raise ValueError("non-BMS MimoQkvRope does not accept rht_v_signs")
            if const_expr(
                staging is not None
                or staging_slots is not None
                or launch_rows is not None
                or staging_slot_stride is not None
                or launch_rows_stride is not None
            ):
                raise ValueError("non-BMS MimoQkvRope does not accept BMS staging operands")
            if const_expr(live_rows_ptr is None):
                self.kernel(qkv_t, pos_t, cos_sin, slots_t, query_t, cache).launch(
                    grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
            else:
                if rows > Int32(0):
                    self.kernel(qkv_t, pos_t, cos_sin, slots_t, query_t, cache, rows, live_rows_ptr).launch(
                        grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self._launch(qkv, positions, cos_sin, slots, query, cache, rows, stream)

    @cute.jit
    def _rope(self, src: cute.Tensor, token: Int64, src_base: Int64, dst: cute.Tensor, dst_row: Int64,
              dst_base: Int64, cos_v: Float32, sin_v: Float32, i: Int64):
        x1 = Float32(src[token, src_base + i])
        x2 = Float32(src[token, src_base + Int64(ROPE_HALF) + i])
        dst[dst_row, dst_base + i] = (x1 * cos_v - x2 * sin_v).to(BFloat16)
        dst[dst_row, dst_base + Int64(ROPE_HALF) + i] = (x2 * cos_v + x1 * sin_v).to(BFloat16)

    @cute.kernel
    def kernel(self, qkv: cute.Tensor, positions: cute.Tensor, cos_sin: cute.Pointer, slots: cute.Tensor,
               query: cute.Tensor, cache: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        token = Int64(cute.arch.block_idx()[0])
        if const_expr(live_rows_ptr is not None):
            if token >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int32(cute.arch.thread_idx()[0])
        position = Int64(positions[token])
        cs = cute.make_ptr(Float32, Int64(cos_sin.toint()) + position * Int64(64 * 4),
                           cute.AddressSpace.gmem, assumed_align=4)
        pass_width = self.head - 2 * ROPE_HALF
        # Query: RoPE pairs, then the pass-through dims.
        for it in cutlass.range_constexpr(_ceil(self.heads * ROPE_HALF, self.threads)):
            idx = Int32(it * self.threads) + tidx
            if idx < Int32(self.heads * ROPE_HALF):
                h = Int64(idx // Int32(ROPE_HALF))
                i = Int32(idx % Int32(ROPE_HALF))
                cos_v = Float32(cs[i])
                sin_v = Float32(cs[Int32(ROPE_HALF) + i])
                self._rope(qkv, token, h * Int64(self.head), query, token, h * Int64(self.head), cos_v, sin_v,
                           Int64(i))
        for it in cutlass.range_constexpr(_ceil(self.heads * pass_width, self.threads)):
            idx = Int32(it * self.threads) + tidx
            if idx < Int32(self.heads * pass_width):
                h = Int64(idx // Int32(pass_width))
                d = Int64(2 * ROPE_HALF) + Int64(idx % Int32(pass_width))
                query[token, h * Int64(self.head) + d] = qkv[token, h * Int64(self.head) + d]
        slot = Int64(slots[token])
        if const_expr(self.int_layout is not None):
            if slot >= Int64(0):
                rec = Int64(cache.toint()) + slot * Int64(self.record_bytes)
                self._record_fp8(qkv, token, rec, cs, tidx)
                zero_record_pad(rec, tidx, self.int_layout)
        elif const_expr(self.kv_fp8):
            if slot >= Int64(0):
                self._record_fp8(qkv, token, Int64(cache.toint()) + slot * Int64(self.record_bytes), cs, tidx)
        elif slot >= Int64(0):
            record = cute.make_tensor(
                cute.make_ptr(BFloat16, Int64(cache.toint()) + slot * Int64(self.record * 2),
                              cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((1, self.record), stride=(self.record, 1)))
            k0 = Int64(self.q_width)
            for it in cutlass.range_constexpr(_ceil(self.kv_heads * ROPE_HALF, self.threads)):
                idx = Int32(it * self.threads) + tidx
                if idx < Int32(self.kv_heads * ROPE_HALF):
                    h = Int64(idx // Int32(ROPE_HALF))
                    i = Int32(idx % Int32(ROPE_HALF))
                    cos_v = Float32(cs[i])
                    sin_v = Float32(cs[Int32(ROPE_HALF) + i])
                    self._rope(qkv, token, k0 + h * Int64(self.k_stride), record, Int64(0), h * Int64(self.head),
                               cos_v, sin_v, Int64(i))
            for it in cutlass.range_constexpr(_ceil(self.kv_heads * pass_width, self.threads)):
                idx = Int32(it * self.threads) + tidx
                if idx < Int32(self.kv_heads * pass_width):
                    h = Int64(idx // Int32(pass_width))
                    d = Int64(2 * ROPE_HALF) + Int64(idx % Int32(pass_width))
                    record[Int64(0), h * Int64(self.head) + d] = qkv[token, k0 + h * Int64(self.k_stride) + d]
            v0 = Int64(self.kv_heads * self.head)
            v_src = k0 + Int64(self.kv_heads * self.k_stride)
            for it in cutlass.range_constexpr(_ceil(self.kv_heads * self.v_head, self.threads)):
                idx = Int32(it * self.threads) + tidx
                if idx < Int32(self.kv_heads * self.v_head):
                    value = Float32(qkv[token, v_src + Int64(idx)])
                    record[Int64(0), v0 + Int64(idx)] = (value * Float32(self.v_scale)).to(BFloat16)

    @cute.kernel
    def bms_kernel(self, qkv: cute.Tensor, positions: cute.Tensor, cos_sin: cute.Pointer, slots: cute.Tensor,
                   query: cute.Tensor, cache: cute.Pointer, staging: cute.Pointer,
                   staging_slots: cute.Tensor, launch_rows: cute.Pointer, staging_slot_stride: Int64,
                   launch_rows_stride: Int64,
                   rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
                   rht_v_signs: cute.Pointer | None = None):
        token = Int64(cute.arch.block_idx()[0])
        if const_expr(live_rows_ptr is not None):
            if token >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int32(cute.arch.thread_idx()[0])
        position = Int64(positions[token])
        cs = cute.make_ptr(Float32, Int64(cos_sin.toint()) + position * Int64(64 * 4),
                           cute.AddressSpace.gmem, assumed_align=4)
        pass_width = self.head - 2 * ROPE_HALF
        for it in cutlass.range_constexpr(_ceil(self.heads * ROPE_HALF, self.threads)):
            idx = Int32(it * self.threads) + tidx
            if idx < Int32(self.heads * ROPE_HALF):
                h = Int64(idx // Int32(ROPE_HALF))
                i = Int32(idx % Int32(ROPE_HALF))
                cos_v = Float32(cs[i])
                sin_v = Float32(cs[Int32(ROPE_HALF) + i])
                self._rope(qkv, token, h * Int64(self.head), query, token, h * Int64(self.head), cos_v, sin_v,
                           Int64(i))
        for it in cutlass.range_constexpr(_ceil(self.heads * pass_width, self.threads)):
            idx = Int32(it * self.threads) + tidx
            if idx < Int32(self.heads * pass_width):
                h = Int64(idx // Int32(pass_width))
                d = Int64(2 * ROPE_HALF) + Int64(idx % Int32(pass_width))
                query[token, h * Int64(self.head) + d] = qkv[token, h * Int64(self.head) + d]
        slot = Int64(slots[token])
        if slot >= Int64(0):
            page_id = slot // Int64(KV_BMS_SEAL_ROWS)
            in_page = slot - page_id * Int64(KV_BMS_SEAL_ROWS)
            page_base = Int64(cache.toint()) + page_id * Int64(self.page_stride_bytes)
            rec = page_base + in_page * Int64(self.record_bytes)
            stage_slot = Int64(staging_slots[token])
            stage_valid = stage_slot >= Int64(0)
            stage_row = (
                Int64(staging.toint())
                + stage_slot * (staging_slot_stride * Int64(2))
                + in_page * Int64(self.stage_row_bytes)
            )
            launch_valid = launch_rows_stride > Int64(0)
            launch_row = Int64(launch_rows.toint()) + token * (launch_rows_stride * Int64(2))
            if const_expr(rht_v_signs is not None):
                self._record_bms_rht_v(
                    qkv, token, rec, cs, tidx, stage_row, stage_valid, launch_row, launch_valid,
                    rht_v_signs,
                )
            else:
                self._record_bms(qkv, token, rec, cs, tidx, stage_row, stage_valid, launch_row, launch_valid)
            zero_record_pad(rec, tidx, self.int_layout)
            if in_page == Int64(0):
                zero_bms_page_headers(
                    page_base,
                    self.page_layout.headers_offset,
                    self.page_layout.headers_per_page * self.page_layout.header_bytes,
                    tidx,
                    self.threads,
                )

    @cute.jit
    def _record_bms(self, qkv: cute.Tensor, token: Int64, record: Int64, cs: cute.Pointer, tidx: Int32,
                    stage_row: Int64, stage_valid, launch_row: Int64, launch_valid):
        """Open-page BMS record write + Option (a) BF16 staging & launch-rows mirror."""
        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        k0 = Int64(self.q_width)
        v_src = k0 + Int64(self.kv_heads * self.k_stride)
        k_per = self.head // 32
        v_per = self.v_head // 32
        cos_v = Float32(cs[lane])
        sin_v = Float32(cs[Int32(ROPE_HALF) + lane])
        units = 2 * self.kv_heads
        for it in cutlass.range_constexpr(_ceil(units, self.threads // 32)):
            unit = Int32(it * (self.threads // 32)) + warp_id
            if unit < Int32(self.kv_heads):
                h = Int64(unit)
                src = k0 + h * Int64(self.k_stride)
                vals = cute.make_rmem_tensor(cute.make_layout((k_per,)), Float32)
                x1 = Float32(qkv[token, src + Int64(lane)])
                x2 = Float32(qkv[token, src + Int64(ROPE_HALF) + Int64(lane)])
                vals[0] = _bf16(x1 * cos_v - x2 * sin_v)
                vals[1] = _bf16(x2 * cos_v + x1 * sin_v)
                for j in cutlass.range_constexpr(2, k_per):
                    vals[j] = Float32(qkv[token, src + Int64(32 * j) + Int64(lane)])
                store_bms_open_head_strided32(vals, record, unit, lane, self.int_layout, True)
                if const_expr(self.k_is_bms):
                    if stage_valid:
                        dst_s = cute.make_tensor(
                            cute.make_ptr(BFloat16, stage_row + h * Int64(self.head * 2),
                                          cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((self.head,)),
                        )
                        for j in cutlass.range_constexpr(k_per):
                            dst_s[Int32(32 * j) + lane] = vals[j].to(BFloat16)
                    if launch_valid:
                        dst_l = cute.make_tensor(
                            cute.make_ptr(BFloat16, launch_row + h * Int64(self.head * 2),
                                          cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((self.head,)),
                        )
                        for j in cutlass.range_constexpr(k_per):
                            dst_l[Int32(32 * j) + lane] = vals[j].to(BFloat16)
            elif unit < Int32(units):
                h = Int64(unit - Int32(self.kv_heads))
                vals = cute.make_rmem_tensor(cute.make_layout((v_per,)), Float32)
                for j in cutlass.range_constexpr(v_per):
                    vals[j] = _bf16(Float32(qkv[token, v_src + h * Int64(self.v_head) + Int64(32 * j) + Int64(lane)])
                                    * Float32(self.v_scale))
                store_bms_open_head_strided32(vals, record, Int32(h), lane, self.int_layout, False)
                if const_expr(self.v_is_bms):
                    if stage_valid:
                        dst_s = cute.make_tensor(
                            cute.make_ptr(BFloat16,
                                          stage_row + Int64(self.k_stage_bytes) + h * Int64(self.v_head * 2),
                                          cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((self.v_head,)),
                        )
                        for j in cutlass.range_constexpr(v_per):
                            dst_s[Int32(32 * j) + lane] = vals[j].to(BFloat16)
                    if launch_valid:
                        dst_l = cute.make_tensor(
                            cute.make_ptr(BFloat16,
                                          launch_row + Int64(self.k_stage_bytes) + h * Int64(self.v_head * 2),
                                          cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((self.v_head,)),
                        )
                        for j in cutlass.range_constexpr(v_per):
                            dst_l[Int32(32 * j) + lane] = vals[j].to(BFloat16)

    @cute.jit
    def _record_bms_rht_v(self, qkv: cute.Tensor, token: Int64, record: Int64, cs: cute.Pointer, tidx: Int32,
                          stage_row: Int64, stage_valid, launch_row: Int64, launch_valid,
                          rht_v_signs: cute.Pointer):
        """V-only RHT_128 open-page BMS record write (K untouched INT8, V rotated before pack & mirror)."""
        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        k0 = Int64(self.q_width)
        v_src = k0 + Int64(self.kv_heads * self.k_stride)
        k_per = self.head // 32
        v_per = self.v_head // 32
        cos_v = Float32(cs[lane])
        sin_v = Float32(cs[Int32(ROPE_HALF) + lane])
        units = 2 * self.kv_heads
        for it in cutlass.range_constexpr(_ceil(units, self.threads // 32)):
            unit = Int32(it * (self.threads // 32)) + warp_id
            if unit < Int32(self.kv_heads):
                h = Int64(unit)
                src = k0 + h * Int64(self.k_stride)
                k_vals = cute.make_rmem_tensor(cute.make_layout((k_per,)), Float32)
                x1 = Float32(qkv[token, src + Int64(lane)])
                x2 = Float32(qkv[token, src + Int64(ROPE_HALF) + Int64(lane)])
                k_vals[0] = _bf16(x1 * cos_v - x2 * sin_v)
                k_vals[1] = _bf16(x2 * cos_v + x1 * sin_v)
                for j in cutlass.range_constexpr(2, k_per):
                    k_vals[j] = Float32(qkv[token, src + Int64(32 * j) + Int64(lane)])
                store_bms_open_head_strided32(k_vals, record, unit, lane, self.int_layout, True)
            elif unit < Int32(units):
                h = Int64(unit - Int32(self.kv_heads))
                v_vals = cute.make_rmem_tensor(cute.make_layout((v_per,)), Float32)
                for j in cutlass.range_constexpr(v_per):
                    v_vals[j] = _bf16(Float32(qkv[token, v_src + h * Int64(self.v_head) + Int64(32 * j) + Int64(lane)])
                                      * Float32(self.v_scale))
                rht_bms_head_strided32(v_vals, Int64(rht_v_signs.toint()), lane, self.v_head, False)
                for j in cutlass.range_constexpr(v_per):
                    v_vals[j] = _bf16(v_vals[j])
                store_bms_open_head_strided32(v_vals, record, Int32(h), lane, self.int_layout, False)
                if stage_valid:
                    dst_s = cute.make_tensor(
                        cute.make_ptr(BFloat16,
                                      stage_row + Int64(self.k_stage_bytes) + h * Int64(self.v_head * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((self.v_head,)),
                    )
                    for j in cutlass.range_constexpr(v_per):
                        dst_s[Int32(32 * j) + lane] = v_vals[j].to(BFloat16)
                if launch_valid:
                    dst_l = cute.make_tensor(
                        cute.make_ptr(BFloat16,
                                      launch_row + Int64(self.k_stage_bytes) + h * Int64(self.v_head * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((self.v_head,)),
                    )
                    for j in cutlass.range_constexpr(v_per):
                        dst_l[Int32(32 * j) + lane] = v_vals[j].to(BFloat16)


    @cute.jit
    def _record_fp8(self, qkv: cute.Tensor, token: Int64, record: Int64, cs: cute.Pointer, tidx: Int32):
        """Quantized record: one warp per (KV head, key | value); lane ``l`` holds dims
        ``l + 32 j`` (RoPE pairs stay in one lane), BF16-rounded before quantization."""
        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        k0 = Int64(self.q_width)
        v_src = k0 + Int64(self.kv_heads * self.k_stride)
        k_scales = record + Int64(self.kv_heads * (self.head + self.v_head))
        v_scales = k_scales + Int64(4 * self.kv_heads * self.k_scales)
        k_per = self.head // 32
        v_per = self.v_head // 32
        cos_v = Float32(cs[lane])
        sin_v = Float32(cs[Int32(ROPE_HALF) + lane])
        units = 2 * self.kv_heads
        for it in cutlass.range_constexpr(_ceil(units, self.threads // 32)):
            unit = Int32(it * (self.threads // 32)) + warp_id
            if unit < Int32(self.kv_heads):
                # Key of KV head `unit`: RoPE on dims 0:64 (lane, 32 + lane), the rest passed through.
                h = Int64(unit)
                src = k0 + h * Int64(self.k_stride)
                vals = cute.make_rmem_tensor(cute.make_layout((k_per,)), Float32)
                x1 = Float32(qkv[token, src + Int64(lane)])
                x2 = Float32(qkv[token, src + Int64(ROPE_HALF) + Int64(lane)])
                vals[0] = _bf16(x1 * cos_v - x2 * sin_v)
                vals[1] = _bf16(x2 * cos_v + x1 * sin_v)
                for j in cutlass.range_constexpr(2, k_per):
                    vals[j] = Float32(qkv[token, src + Int64(32 * j) + Int64(lane)])
                if const_expr(self.int_layout is not None):
                    store_int_head_strided32(vals, record, unit, lane, self.int_layout, True)
                else:
                    self._store_fp8(vals, k_per, record + h * Int64(self.head), k_scales + h * Int64(4 * self.k_scales),
                                    lane)
            elif unit < Int32(units):
                h = Int64(unit - Int32(self.kv_heads))
                vals = cute.make_rmem_tensor(cute.make_layout((v_per,)), Float32)
                for j in cutlass.range_constexpr(v_per):
                    vals[j] = _bf16(Float32(qkv[token, v_src + h * Int64(self.v_head) + Int64(32 * j) + Int64(lane)])
                                    * Float32(self.v_scale))
                if const_expr(self.int_layout is not None):
                    store_int_head_strided32(vals, record, Int32(h), lane, self.int_layout, False)
                else:
                    self._store_fp8(vals, v_per, record + Int64(self.kv_heads * self.head) + h * Int64(self.v_head),
                                    v_scales + h * Int64(4 * self.v_scales), lane)

    @cute.jit
    def _store_fp8(self, vals: cute.Tensor, per: cutlass.Constexpr, dst: Int64, scale_dst: Int64, lane: Int32):
        """8-bit ``vals`` (lane's dims ``l + 32 j``) at ``dst`` with one scale ``amax / max`` per
        ``kv_group`` dims (E4M3: RN to E4M3; s8: round to nearest even, clamped to +-127)."""
        scales = cute.make_tensor(cute.make_ptr(Float32, scale_dst, cute.AddressSpace.gmem, assumed_align=4),
                                  cute.make_layout((per,)))
        group = per if self.kv_group == 0 else self.kv_group // 32
        for g0 in cutlass.range_constexpr(per // group):
            local = Float32(0.0)
            for j in cutlass.range_constexpr(group):
                local = fmax_f32(local, fabs_f32(vals[g0 * group + j]))
            amax = _warp_max(local)
            scale = Float32(1.0)
            if amax > Float32(0.0):
                scale = div_rn_f32(amax, Float32(KV8_MAX[self.kv8]))
            for j in cutlass.range_constexpr(group):
                q = div_rn_f32(vals[g0 * group + j], scale)
                if const_expr(self.kv8 == "e4m3"):
                    out = cute.make_tensor(cute.make_ptr(cutlass.Float8E4M3FN, dst, cute.AddressSpace.gmem,
                                                         assumed_align=1), cute.make_layout((per * 32,)))
                    out[Int32(32 * (g0 * group + j)) + lane] = q.to(cutlass.Float8E4M3FN)
                else:
                    out = cute.make_tensor(cute.make_ptr(cutlass.Int8, dst, cute.AddressSpace.gmem, assumed_align=1),
                                           cute.make_layout((per * 32,)))
                    out[Int32(32 * (g0 * group + j)) + lane] = _f32_to_s8(q).to(cutlass.Int8)
            if lane == Int32(0):
                scales[g0] = scale


# ---------------------------------------------------------------------------
# GQA attention over KV records
# ---------------------------------------------------------------------------


class MimoGqaAttention:
    """Causal (``window == 0``) or sliding-window GQA over BF16 KV records.

    One CTA per (``tokens`` consecutive rows, KV head, split). Its M tile is
    ``tokens * group`` query rows (token-major, the group's heads inside;
    padded to 16 per QK warp); a multi-token CTA's rows must belong to one
    sequence with consecutive positions (the prefill route runs one sequence).
    Keys stream in ``tile_n`` tiles over the CTA's key range ``[lo, hi]``
    (``hi`` = last row's position; ``lo`` = 0, or first position - window + 1),
    tile ``t`` going to split ``t % splits``; each (row, key) pair is masked
    to ``k <= p`` (and ``k > p - window``).

    ``paged``: keys live in a paged cache (``cache + (page_table[row *
    table_stride + k / page_rows] * page_rows + k % page_rows) * R``), or with
    ``contiguous`` at ``cache + k * R`` (a :class:`MimoKvWiden` copy).
    Otherwise (SWA): keys at or past the row's sequence start ``s =
    positions[seq_first[row]]`` come from this step's records (``kv_step``
    row ``seq_first[row] + k - s``), older keys from the sequence's ring
    (slot ``ring_slots[row] - p % ring + k % ring``).

    ``direct``: BF16 output ``[rows, N, 128]`` with the sink (when ``sink``)
    in the softmax denominator. Otherwise normalized FP32 partials
    ``[rows, splits, N, 128]`` and natural-log LSE ``[rows, splits, N]``
    (empty splits: LSE -inf, zero partial) for :class:`MimoSplitMerge`.

    FP32 scores (MMA m16n8k16, FP32 accumulation), online softmax in base 2,
    BF16 probabilities into the PV MMA. Loads are cp.async per tile (not yet
    double-buffered).
    """

    allow_scalar_page_tile = True
    dec_k_row_strided = False
    use_dec_k_row_strided = False
    _bms_sink_supported = False
    staged_open_page = False

    def __init__(self, *, heads: int, kv_heads: int, tokens: int, window: int, paged: bool, sink: bool,
                 direct: bool, softmax_scale: float, page_rows: int = 64, ring_rows: int = 256,
                 head: int = 192, v_head: int = 128, kv_warps: int = 4, kv8: str | None = None,
                 kv_group: int = 64, contiguous: bool = False, kv_int: str | None = None,
                 per_row_splits: bool = False, split_chunk: int = 0, split_cap: int = 0):
        self.heads, self.kv_heads = int(heads), int(kv_heads)
        self.contiguous = bool(contiguous)
        self.per_row_splits, self.split_chunk = bool(per_row_splits), int(split_chunk)
        self.split_cap = int(split_cap)
        if self.per_row_splits and (int(tokens) != 1 or direct or sink or self.split_chunk <= 0
                                    or not 1 <= self.split_cap <= MAX_SPLITS):
            raise ValueError("per_row_splits requires single-row sinkless split partials, a positive "
                             f"split_chunk and a split_cap in 1..{MAX_SPLITS}")
        if kv8 is not None and kv8 not in KV8_FORMATS:
            raise ValueError(f"kv8 is one of {KV8_FORMATS}")
        self.kv8, self.kv_fp8, self.kv_group = kv8, kv8 is not None, int(kv_group)
        if kv_int is not None and (kv8 is not None or kv_group != 64):
            raise ValueError("integer KV requires group 64 and no legacy KV format")
        if kv_int in ("i4mr", "i8:i4mr"):
            raise ValueError(
                f"rotated BMS KV format {kv_int!r} (+RHT_128) is not yet supported in MimoGqaAttention"
            )
        if kv_int is not None and kv_int not in GQA_ALL_INT_FORMATS:
            raise ValueError(
                f"unsupported integer KV format {kv_int!r}; supported: {GQA_ALL_INT_FORMATS}"
            )
        self.int_layout = (integer_record_layout(self.kv_heads, head, v_head, kv_int)
                           if kv_int is not None else None)
        self.k_is_bms = self.int_layout is not None and is_bms_fmt(self.int_layout.k_fmt)
        self.v_is_bms = self.int_layout is not None and is_bms_fmt(self.int_layout.v_fmt)
        self.is_bms = self.k_is_bms or self.v_is_bms
        self.hdr_layout = (
            sealkv_i4_gqa_header_layout(self.int_layout) if self.is_bms else None
        )
        self.group = self.heads // self.kv_heads
        self.tokens = int(tokens)
        self.window = int(window)
        self.paged, self.sink, self.direct = bool(paged), bool(sink), bool(direct)
        if self.staged_open_page and not (self.paged and self.direct and self.tokens == 1 and self.is_bms):
            raise ValueError("staged open pages require single-token paged direct BMS attention")
        self.softmax_scale = float(softmax_scale)
        self.page_rows, self.ring_rows = int(page_rows), int(ring_rows)
        self.head, self.v_head = int(head), int(v_head)
        self.record = self.kv_heads * (self.head + self.v_head)
        self.k_scales, self.v_scales = fp8_scale_counts(self.kv_group, self.head, self.v_head)
        self.record_bytes = fp8_record_bytes(self.kv_heads, self.kv_group, self.head, self.v_head) if self.kv_fp8 \
            else self.record * 2
        if self.int_layout is not None:
            self.record_bytes = self.int_layout.record_bytes
            if contiguous or (window > 0 and kv_int != "i8"):
                raise ValueError("integer attention requires paged or i8 ring storage")
        if self.is_bms:
            if not self.paged or self.contiguous or self.window > 0:
                raise ValueError(f"{type(self).__name__} BMS requires paged full attention (window == 0)")
            if self.sink and not self._bms_sink_supported:
                raise ValueError(f"{type(self).__name__} BMS does not support sink=True")
            if self.page_rows != KV_BMS_SEAL_ROWS:
                raise ValueError(
                    f"MimoGqaAttention BMS kv_int {kv_int!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
                    f"got {self.page_rows}"
                )
            self.page_layout = integer_page_layout(
                self.kv_heads, head, v_head, kv_int, page_rows=self.page_rows
            )
            self.page_stride_bytes = self.page_layout.page_stride_bytes
            self.k_hdr_slot_bytes = (
                self.hdr_layout.k_plane.head_payload_bytes + 16 if self.k_is_bms else 0
            )
            self.v_hdr_slot_bytes = (
                self.hdr_layout.v_plane.head_payload_bytes + 16 if self.v_is_bms else 0
            )
        else:
            self.page_layout = None
            self.page_stride_bytes = self.page_rows * self.record_bytes
            self.k_hdr_slot_bytes = 0
            self.v_hdr_slot_bytes = 0
        self.tile_n = 16 * int(kv_warps)
        self.qk_warps = _ceil(self.tokens * self.group, 16)
        # Wide compact decode prefetches both K/V into registers. Multi-query
        # tiles already spread those vectors and reuse each 64-key tile.
        if self.kv_fp8 and self.head >= 256 and self.v_head >= 256:
            if self.tokens == 1:
                self.tile_n = min(self.tile_n, 32)
            # Power-of-two CTA widths divide the K/V vector loads; extra M
            # rows are masked by the existing tokens*group predicates.
            self.qk_warps = max(2, 1 << (self.qk_warps - 1).bit_length())
        if self.int_layout is not None and (self.head >= 256 or self.v_head >= 256):
            # Wide K1 raw + widened SMEM tiles exceed the 101,376 B opt-in limit at N=64.
            self.tile_n = min(self.tile_n, 32)
        if self.is_bms and (self.tile_n % 16 != 0 or self.page_rows % self.tile_n != 0):
            raise ValueError(
                f"MimoGqaAttention BMS requires tile_n divisible by 16 and dividing {self.page_rows}, "
                f"got tile_n={self.tile_n}"
            )
        self.tile_m = 16 * self.qk_warps
        self.pv_warps = 4 * self.qk_warps
        self.threads = 32 * self.pv_warps
        # 8-bit records: each thread loads whole 16-byte pieces (8-byte when 16 do not divide
        # across the CTA) of the next tile into registers while the current one computes.
        self.chunk = 16
        if (self.tile_n * self.head // 16) % self.threads or (self.tile_n * self.v_head // 16) % self.threads:
            self.chunk = 8
        self.k_iters = self.tile_n * self.head // self.chunk // self.threads
        self.v_iters = self.tile_n * self.v_head // self.chunk // self.threads
        self.one_page_per_tile = (
            self.window == 0 and self.paged and not self.contiguous and self.tile_n == self.page_rows
        )
        if self.head % 64 or self.v_head % 64:
            raise ValueError("head dims must be multiples of 64")
        if (self.tile_n * self.head // 8) % self.threads or (self.tile_n * self.v_head // 8) % self.threads:
            raise ValueError("K/V tile vectors must divide across the CTA")
        if self.tile_n > self.threads:
            raise ValueError("tile_n must not exceed the CTA width")
        # SWA decode spans at most two key tiles: resolve both tiles branchlessly in parallel
        # across the CTA halves during the Q copy, split K and V into separate cp.async commit
        # groups per tile (s_q, K0, V0, K1, V1), drain progressively (wait_group(3->2->1->0)),
        # and fuse sink prefetch + softmax.finalize into the last tile's QK phase before wait_v.
        # Subclasses (e.g. MuseGqaAttention) override _tile and must stay on the _tile path.
        self.pipe2 = (type(self) is MimoGqaAttention and self.tokens == 1 and self.window > 0
                      and not self.kv_fp8 and not self.paged and self.direct
                      and self.window <= 2 * self.tile_n and self.threads >= 2 * self.tile_n)
        # Overlapped SMEM async pipeline for non-pipe2 K1 integer routes (MiMo full/SWA
        # prefill + full decode, and Muse full/SWA decode + prefill). Subclasses with
        # <= 24 KiB 4-CTA occupancy budget (Muse) keep 8B/token metadata in allocator,
        # stage i4 planes unaliased (reusing dead s_q + up to 2 KiB s_v_raw within 24 KiB),
        # and keep row-strided raw staging inside s_k/s_v for i8 planes.
        self.smem_int_pipe = (self.int_layout is not None and not self.pipe2)
        self.scalar_page_tile = (
            self.smem_int_pipe and self.one_page_per_tile and self.allow_scalar_page_tile
        )
        self.scalar_key_bounds = (self.smem_int_pipe and (self.tokens == 1 or self.scalar_page_tile))
        L = self.int_layout
        meta_fits_8b = (
            L is not None
            and L.k_groups_per_head <= 2
            and L.v_groups_per_head <= 2
            and all(
                ((off + h * stride) & 3) + stride <= 4
                for h in range(self.kv_heads)
                for off, stride in (
                    (L.k_scales_offset, 2 * L.k_groups_per_head),
                    (L.v_scales_offset, 2 * L.v_groups_per_head),
                    (L.k_zps_offset, L.k_zp_bytes_per_head),
                    (L.v_zps_offset, L.v_zp_bytes_per_head),
                )
            )
        )
        self.int_meta_bytes = 8 if meta_fits_8b else 16
        k_is_i4 = self.int_layout is not None and self.int_layout.k_fmt in ("i4", "i4m")
        v_is_i4 = self.int_layout is not None and self.int_layout.v_fmt in ("i4", "i4m")
        muse_sram = (
            self.smem_int_pipe and self.head == 64 and self.v_head == 64 and self.tokens == 1
        )
        self.int_k_in_sq = (muse_sram and k_is_i4)
        self.int_v_in_sq = (muse_sram and v_is_i4 and not self.int_k_in_sq)
        self.int_v_alloc = (muse_sram and v_is_i4 and self.int_k_in_sq and self.scalar_key_bounds)
        self.int_v_sq_tail = (
            muse_sram and self.scalar_key_bounds and not k_is_i4 and not v_is_i4
        )
        self.dec_k_row_strided = (
            bool(self.use_dec_k_row_strided)
            and self.smem_int_pipe
            and self.head == 128
            and self.tile_n == 64
            and self.threads == 128
            and self.int_layout is not None
            and self.int_layout.k_fmt == "i8"
            and self.int_layout.k_groups_per_head == 2
        )
        self.int_k_unaliased = (
            (self.smem_int_pipe and self.head > 64 and not self.dec_k_row_strided)
            or self.int_k_in_sq
        )
        self.int_v_unaliased = (
            (self.smem_int_pipe and self.head > 64)
            or self.int_v_in_sq
            or self.int_v_alloc
            or self.int_v_sq_tail
        )
        self.int_uses_sq = (self.int_k_in_sq or self.int_v_in_sq or self.int_v_sq_tail)
        self.int_row_strided_widen = (
            muse_sram and self.threads == 128
            and (self.tile_n * (self.head // 16)) % self.threads == 0
            and not (self.int_k_unaliased and self.int_v_unaliased)
        )
        self.pipe_v_in_qk_warps = (
            self.smem_int_pipe
            and not self.staged_open_page
            and self.qk_warps == 1
            and self.threads == 128
            and self.int_v_unaliased
        )
        self.use_m_row0_only = (
            self.smem_int_pipe
            and self.tokens * self.group <= 8
            and self.tile_m == 16
        )
        self.min_blocks_per_mp_hint = 4 if (muse_sram and self.threads == 128) else 0
        self.use_d256_verify_i8 = (
            (type(self) is MimoGqaAttention)
            and (self.head == 256)
            and (self.v_head == 256)
            and self.paged
            and (not self.contiguous)
            and (not self.sink)
            and (not self.direct)
            and (self.window == 0)
            and (self.tokens == 1)
            and (self.page_rows == 64)
            and (self.group <= 8)
            and (self.int_layout is not None)
            and (self.int_layout.k_fmt == "i8")
            and (self.int_layout.v_fmt == "i8")
        )

    def _supports_rht_v(self) -> bool:
        # Keep this static predicate outside the CuTe preprocessor. Rewriting
        # its long boolean chain expands the AST even for non-RHT launches.
        return (
            (self.direct or self.per_row_splits) and not self.pipe2 and self.is_bms and self.v_is_bms
            and not self.sink and not self.use_d256_verify_i8
            and not self.use_m_row0_only and self.v_head in (128, 256)
            and self.head >= self.v_head and self.tile_m <= self.tile_n
        )

    def _int_plane_unaliased(self, is_k: cutlass.Constexpr) -> bool:
        return self.int_k_unaliased if is_k else self.int_v_unaliased

    def key(self) -> tuple:
        return (self.heads, self.kv_heads, self.tokens, self.window, self.paged, self.sink, self.direct,
                self.softmax_scale, self.page_rows, self.ring_rows, self.head, self.v_head, self.tile_n,
                self.kv8, self.kv_group, self.contiguous) + (
                    (self.int_layout, self.pipe_v_in_qk_warps, "mimo_int_v9") if self.int_layout is not None else ()) + (
                    ("dec_k_row_strided_v1",) if (self.use_dec_k_row_strided and self.dec_k_row_strided) else ()) + (
                    ("bms_sealkv_i4_v1",) if self.is_bms else ()) + (
                    ("row_splits_v4", self.split_chunk, self.split_cap) if self.per_row_splits else ()) + (
                    ("d256_mismatch_reduction_v1",) if self.use_d256_verify_i8 else ())

    def _tiled_mma_qk(self):
        return cute.make_tiled_mma(warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (self.qk_warps, 1, 1),
                                   permutation_mnk=(self.tile_m, self.tile_n, 16))

    def _tiled_mma_pv(self):
        return cute.make_tiled_mma(warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (self.qk_warps, 4, 1),
                                   permutation_mnk=(self.tile_m, self.v_head, 16))

    def _layouts(self):
        def atom(width):
            return warpgroup.make_smem_layout_atom(
                sm90_utils_basic.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BFloat16, width), BFloat16)

        return (cute.tile_to_shape(atom(self.head), (self.tile_m, self.head), order=(0, 1)),
                cute.tile_to_shape(atom(self.head), (self.tile_n, self.head), order=(0, 1)),
                cute.tile_to_shape(atom(self.v_head), (self.tile_n, self.v_head), order=(0, 1)),
                cute.tile_to_shape(atom(self.tile_n), (self.tile_m, self.tile_n), order=(0, 1)))

    @cute.jit
    def _launch(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
                page_table: cute.Pointer, ring_slots: cute.Pointer, seq_first: cute.Pointer,
                sinks: cute.Pointer, out: cute.Pointer, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                rht_v_signs: cute.Pointer | None = None,
                staging_slot_stride: Int64 | None = None):
        if const_expr(live_rows_ptr is not None and self.tokens != 1):
            raise ValueError("MimoGqaAttention live_rows is supported only for decode (tokens == 1)")
        if const_expr(rht_v_signs is not None):
            if const_expr(not self._supports_rht_v()):
                raise ValueError(
                    "MimoGqaAttention rht_v_signs requires direct or per_row_splits non-pipe2 sinkless "
                    "BMS attention with v_head in (128, 256), head >= v_head, and tile_m <= tile_n"
                )
        grid_splits = splits
        if const_expr(self.per_row_splits and self.paged and not self.contiguous):
            if table_stride > Int32(0):
                cap_s = (table_stride * Int32(self.page_rows) + Int32(self.split_chunk - 1)) // Int32(self.split_chunk)
                cap_s = cutlass.select_(cap_s < Int32(1), Int32(1), cap_s)
                grid_splits = cutlass.select_(splits < cap_s, splits, cap_s)
        if const_expr(self.use_d256_verify_i8):
            if (rows > Int32(0)) & (splits > Int32(0)):
                if const_expr(live_rows_ptr is None):
                    self.verify_i8_d256_kernel(
                        q, cache, positions, page_table, out, partial_out, partial_lse, rows, table_stride, splits,
                    ).launch(grid=(rows, self.kv_heads, grid_splits), block=(128, 1, 1), stream=stream)
                else:
                    self.verify_i8_d256_kernel(
                        q, cache, positions, page_table, out, partial_out, partial_lse, rows, table_stride, splits,
                        live_rows_ptr,
                    ).launch(grid=(rows, self.kv_heads, grid_splits), block=(128, 1, 1), stream=stream)
        else:
            q_layout, k_layout, v_layout, p_layout = self._layouts()
            if const_expr(rht_v_signs is not None):
                if const_expr(live_rows_ptr is None):
                    if (rows > Int32(0)) & (grid_splits > Int32(0)):
                        k = self.kernel(q, cache, kv_step, positions, page_table, ring_slots, seq_first, sinks, out, partial_out,
                                        partial_lse, rows, table_stride, splits, q_layout, k_layout, v_layout, p_layout,
                                        self._tiled_mma_qk(), self._tiled_mma_pv(), rht_v_signs=rht_v_signs)
                        k.launch(
                            grid=((rows + Int32(self.tokens - 1)) // Int32(self.tokens), self.kv_heads, grid_splits),
                            block=(self.threads, 1, 1), stream=stream)
                else:
                    if (rows > Int32(0)) & (grid_splits > Int32(0)):
                        k = self.kernel(q, cache, kv_step, positions, page_table, ring_slots, seq_first, sinks, out, partial_out,
                                        partial_lse, rows, table_stride, splits, q_layout, k_layout, v_layout, p_layout,
                                        self._tiled_mma_qk(), self._tiled_mma_pv(), live_rows_ptr, rht_v_signs=rht_v_signs)
                        k.launch(
                            grid=((rows + Int32(self.tokens - 1)) // Int32(self.tokens), self.kv_heads, grid_splits),
                            block=(self.threads, 1, 1), stream=stream)
            elif const_expr(live_rows_ptr is None):
                k = self.kernel(q, cache, kv_step, positions, page_table, ring_slots, seq_first, sinks, out, partial_out,
                                partial_lse, rows, table_stride, splits, q_layout, k_layout, v_layout, p_layout,
                                self._tiled_mma_qk(), self._tiled_mma_pv(), staging_slot_stride=staging_slot_stride)
                if const_expr(self.min_blocks_per_mp_hint > 0):
                    k.launch(
                        grid=((rows + Int32(self.tokens - 1)) // Int32(self.tokens), self.kv_heads, grid_splits),
                        block=(self.threads, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp_hint, stream=stream)
                else:
                    k.launch(
                        grid=((rows + Int32(self.tokens - 1)) // Int32(self.tokens), self.kv_heads, grid_splits),
                        block=(self.threads, 1, 1), stream=stream)
            else:
                if (rows > Int32(0)) & (grid_splits > Int32(0)):
                    k = self.kernel(q, cache, kv_step, positions, page_table, ring_slots, seq_first, sinks, out, partial_out,
                                    partial_lse, rows, table_stride, splits, q_layout, k_layout, v_layout, p_layout,
                                    self._tiled_mma_qk(), self._tiled_mma_pv(), live_rows_ptr)
                    if const_expr(self.min_blocks_per_mp_hint > 0):
                        k.launch(
                            grid=((rows + Int32(self.tokens - 1)) // Int32(self.tokens), self.kv_heads, grid_splits),
                            block=(self.threads, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp_hint, stream=stream)
                    else:
                        k.launch(
                            grid=((rows + Int32(self.tokens - 1)) // Int32(self.tokens), self.kv_heads, grid_splits),
                            block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, ring_slots: cute.Pointer, seq_first: cute.Pointer,
                 sinks: cute.Pointer, out: cute.Pointer, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self._launch(q, cache, kv_step, positions, page_table, ring_slots, seq_first, sinks, out, partial_out,
                     partial_lse, rows, table_stride, splits, stream)

    @cute.jit
    def _d256_pair_scalar_ok(
        self,
        p_prev: Int64,
        p_cur: Int64,
        splits: Int32,
        max_chunk_tokens: cutlass.Constexpr,
    ) -> Int32:
        """Purely scalar position/alignment/split-count check for merging consecutive rows."""
        can = Int32(0)
        aligned_ok = (
            ((p_cur & Int64(7)) != Int64(0))
            if const_expr(max_chunk_tokens == 8)
            else ((p_cur & Int64(3)) != Int64(0))
        )
        if (p_prev >= Int64(0)) & (p_cur == p_prev + Int64(1)) & aligned_ok:
            if const_expr(self.per_row_splits):
                if row_split_count(p_cur, splits, self.split_chunk, self.window) == row_split_count(
                    p_prev, splits, self.split_chunk, self.window
                ):
                    can = Int32(1)
            else:
                can = Int32(1)
        return can

    @cute.jit
    def _stage_i8_d256_n32_kv_cpasync(
        self,
        tile: Int32,
        hi_max: Int64,
        kv_head: Int32,
        cache: cute.Pointer,
        pt_t: cute.Tensor,
        table_base: Int64,
        s_k0_base: Int32,
        s_k1_base: Int32,
        s_v_raw_base: Int32,
        s_k_meta_base: Int32,
        s_v_meta_base: Int32,
        thread: Int32,
        is_v_worker,
        v_tid: Int32,
        v_stride: Int32,
        v_iters: cutlass.Constexpr = 8,
    ):
        """Stage Group 1 (`K_i8 + meta` on 128 threads) and Group 2 (`V_i8` on V-worker threads)."""
        L = self.int_layout
        fallback = Int64(cache.toint())
        k0 = Int64(tile) * Int64(32)
        page = Int64(pt_t[table_base + Int64(tile >> Int32(1))])
        row_in_page = (tile & Int32(1)) * Int32(32)
        valid_page = page >= Int64(0)
        page_base = fallback + page * Int64(64) * Int64(self.record_bytes)
        k_pay_base = Int64(L.k_payload_offset) + Int64(kv_head * L.k_head_payload_bytes)
        v_pay_base = Int64(L.v_payload_offset) + Int64(kv_head * L.v_head_payload_bytes)

        # 128 threads -> 1 quad (q_lane = 0..3) per token (tok = 0..31).
        tok = thread >> Int32(2)
        q_lane = thread & Int32(3)
        sub_half = q_lane >> Int32(1)
        sub_s = q_lane & Int32(1)
        hi_bit = sub_half * Int32(8)
        raw_c0 = hi_bit | (sub_s * Int32(2))
        raw_c1 = raw_c0 + Int32(1)
        rec = Int64(-1)
        if valid_page & ((k0 + Int64(tok)) <= hi_max):
            rec = page_base + Int64(row_in_page + tok) * Int64(self.record_bytes)
        v_ok_k = rec >= Int64(0)
        fill_k = cutlass.select_(v_ok_k, Int32(16), Int32(0))
        row_off = tok * Int32(256)
        for half in cutlass.range_constexpr(2):
            sk_row = (s_k0_base if const_expr(half == 0) else s_k1_base) + row_off
            g_off = Int64(half * 128) + Int64(q_lane * Int32(32))
            src_k0 = cutlass.select_(v_ok_k, rec + k_pay_base + g_off, fallback)
            src_k1 = cutlass.select_(v_ok_k, rec + k_pay_base + g_off + Int64(16), fallback)
            _cp_async_load_128b_zfill(sk_row + raw_c0 * Int32(16), src_k0, fill_k)
            _cp_async_load_128b_zfill(sk_row + raw_c1 * Int32(16), src_k1, fill_k)

        if q_lane == Int32(0):
            stage_int_head_meta_async(rec, fallback, kv_head, s_k_meta_base + tok * Int32(16), L, True, meta_bytes=16)
        elif q_lane == Int32(1):
            stage_int_head_meta_async(rec, fallback, kv_head, s_v_meta_base + tok * Int32(16), L, False, meta_bytes=16)
        cute.arch.cp_async_commit_group()

        if is_v_worker:
            v_step_tok = v_stride >> Int32(4)
            v_str = v_tid & Int32(15)
            v_tok0 = v_tid >> Int32(4)
            v_rec_off = v_pay_base + Int64(v_str * 16)
            for it in cutlass.range_constexpr(v_iters):
                v_lin = v_tid + Int32(it) * v_stride
                if cutlass.const_expr(it < 5) or (v_lin < Int32(512)):
                    v_tok = v_tok0 + Int32(it) * v_step_tok
                    v_rec = Int64(-1)
                    if valid_page & ((k0 + Int64(v_tok)) <= hi_max):
                        v_rec = page_base + Int64(row_in_page + v_tok) * Int64(self.record_bytes)
                    v_ok = v_rec >= Int64(0)
                    _cp_async_load_128b_zfill(
                        s_v_raw_base + v_lin * Int32(16),
                        cutlass.select_(v_ok, v_rec + v_rec_off, fallback),
                        cutlass.select_(v_ok, Int32(16), Int32(0)),
                    )
            cute.arch.cp_async_commit_group()

    @cute.jit
    def _widen_i8_d256_n32_k_inplace(
        self,
        kv_head: Int32,
        s_k0_base: Int32,
        s_k1_base: Int32,
        s_k_meta_base: Int32,
        thread: Int32,
    ):
        """Widen raw `K_i8` in-place across both halves with a single warp barrier."""
        L = self.int_layout
        tok = thread >> Int32(2)
        q_lane = thread & Int32(3)
        sub_half = q_lane >> Int32(1)
        sub_s = q_lane & Int32(1)
        hi_bit = sub_half * Int32(8)
        raw_c0 = hi_bit | (sub_s * Int32(2))
        raw_c1 = raw_c0 + Int32(1)
        row_swiz = tok & Int32(7)
        row_off = tok * Int32(256)
        meta_ptr = s_k_meta_base + tok * Int32(16)
        sk0_row = s_k0_base + row_off
        sk1_row = s_k1_base + row_off
        a0_0, b0_0, c0_0, d0_0 = ld_shared_v4_u32(sk0_row + raw_c0 * Int32(16))
        a1_0, b1_0, c1_0, d1_0 = ld_shared_v4_u32(sk0_row + raw_c1 * Int32(16))
        a0_1, b0_1, c0_1, d0_1 = ld_shared_v4_u32(sk1_row + raw_c0 * Int32(16))
        a1_1, b1_1, c1_1, d1_1 = ld_shared_v4_u32(sk1_row + raw_c1 * Int32(16))
        xs0, xb0 = load_staged_int_group_scale_f16_bias(meta_ptr, kv_head, sub_half, L, True, meta_bytes=16)
        xs1, xb1 = load_staged_int_group_scale_f16_bias(meta_ptr, kv_head, Int32(2) + sub_half, L, True, meta_bytes=16)
        cute.arch.sync_warp()
        dst_0 = hi_bit | ((sub_s * Int32(4)) ^ row_swiz)
        dst_1 = hi_bit | ((sub_s * Int32(4) + Int32(1)) ^ row_swiz)
        dst_2 = hi_bit | ((sub_s * Int32(4) + Int32(2)) ^ row_swiz)
        dst_3 = hi_bit | ((sub_s * Int32(4) + Int32(3)) ^ row_swiz)
        w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a0_0, b0_0, xs0, xb0)
        w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c0_0, d0_0, xs0, xb0)
        st_shared_v4_u32(sk0_row + dst_0 * Int32(16), w0, w1, w2, w3)
        st_shared_v4_u32(sk0_row + dst_1 * Int32(16), w4, w5, w6, w7)
        u0, u1, u2, u3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a1_0, b1_0, xs0, xb0)
        u4, u5, u6, u7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c1_0, d1_0, xs0, xb0)
        st_shared_v4_u32(sk0_row + dst_2 * Int32(16), u0, u1, u2, u3)
        st_shared_v4_u32(sk0_row + dst_3 * Int32(16), u4, u5, u6, u7)
        x0, x1, x2, x3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a0_1, b0_1, xs1, xb1)
        x4, x5, x6, x7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c0_1, d0_1, xs1, xb1)
        st_shared_v4_u32(sk1_row + dst_0 * Int32(16), x0, x1, x2, x3)
        st_shared_v4_u32(sk1_row + dst_1 * Int32(16), x4, x5, x6, x7)
        y0, y1, y2, y3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a1_1, b1_1, xs1, xb1)
        y4, y5, y6, y7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c1_1, d1_1, xs1, xb1)
        st_shared_v4_u32(sk1_row + dst_2 * Int32(16), y0, y1, y2, y3)
        st_shared_v4_u32(sk1_row + dst_3 * Int32(16), y4, y5, y6, y7)

    @cute.jit
    def _widen_i8_d256_n32_v(
        self,
        kv_head: Int32,
        s_v_raw_base: Int32,
        s_v0_base: Int32,
        s_v1_base: Int32,
        s_v_meta_base: Int32,
        w_tid: Int32,
        stride_threads: Int32,
        iters: cutlass.Constexpr,
    ):
        """Widen raw ``32 x 256`` ``V_i8`` from ``s_v_raw`` into Swizzle<3,3,3> BF16 halves."""
        L = self.int_layout
        sub = w_tid & Int32(3)
        quad_base = w_tid & Int32(28)
        for batch_start in cutlass.range_constexpr(0, iters, 4):
            batch_sz: cutlass.Constexpr = min(4, iters - batch_start)
            linear_m = w_tid + (Int32(batch_start) + sub) * stride_threads
            xs_m = Float32(0.0)
            xb_m = Float32(0.0)
            if (const_expr(batch_sz == 4) or sub < Int32(batch_sz)) and (linear_m < Int32(512)):
                tok_m = linear_m >> Int32(4)
                grp_m = (linear_m & Int32(15)) >> Int32(2)
                xs_m, xb_m = load_staged_int_group_scale_f16_bias(
                    s_v_meta_base + tok_m * Int32(16), kv_head, grp_m, L, False, meta_bytes=16
                )
            for k in cutlass.range_constexpr(batch_sz):
                it = batch_start + k
                linear = w_tid + Int32(it) * stride_threads
                xs = shfl_idx_f32(xs_m, quad_base + Int32(k))
                xb = shfl_idx_f32(xb_m, quad_base + Int32(k))
                if const_expr(it < 5) or (linear < Int32(512)):
                    tok = linear >> Int32(4)
                    stripe = linear & Int32(15)
                    half = stripe >> Int32(3)
                    sub_half = (stripe >> Int32(2)) & Int32(1)
                    sub_s = stripe & Int32(3)
                    a, b, c, d = ld_shared_v4_u32(s_v_raw_base + linear * Int32(16))
                    w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a, b, xs, xb)
                    w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c, d, xs, xb)
                    row_swiz = tok & Int32(7)
                    hi_bit = sub_half * Int32(8)
                    c0 = hi_bit | ((sub_s * Int32(2)) ^ row_swiz)
                    c1 = hi_bit | ((sub_s * Int32(2) + Int32(1)) ^ row_swiz)
                    dst_row = cutlass.select_(half == Int32(0), s_v0_base, s_v1_base) + tok * Int32(256)
                    st_shared_v4_u32(dst_row + c0 * Int32(16), w0, w1, w2, w3)
                    st_shared_v4_u32(dst_row + c1 * Int32(16), w4, w5, w6, w7)

    @cute.kernel
    def verify_i8_d256_kernel(
        self,
        q: cute.Pointer,
        cache: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        out: cute.Pointer,
        partial_out: cute.Pointer,
        partial_lse: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        depth: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        """Fused D=256 i8 paged decode/verify kernel with per-row splits and M-burst coalescing."""
        splits = depth
        if const_expr(self.per_row_splits):
            splits = Int32(self.split_cap)
        row_i, kv_head_idx, split_idx = cute.arch.block_idx()
        live_rows = rows
        if const_expr(live_rows_ptr is not None):
            live_rows = load_live_rows(rows, live_rows_ptr)
            if Int64(row_i) >= Int64(live_rows):
                exit_thread()
        thread = Int32(cute.arch.thread_idx()[0])
        row0 = Int64(row_i)
        kv_head = Int32(kv_head_idx)
        split = Int32(split_idx)

        max_chunk_tokens: cutlass.Constexpr = 8 if self.group <= 4 else 4
        m_cap: cutlass.Constexpr = max_chunk_tokens * self.group
        pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
        pt_t = cute.make_tensor(page_table, cute.make_layout((Int64(1) << Int64(50),)))

        p_self = Int64(pos_t[row0])
        row_splits = splits
        if const_expr(self.per_row_splits):
            row_splits = row_split_count(
                cutlass.select_(p_self >= Int64(0), p_self, Int64(0)),
                splits,
                self.split_chunk,
                self.window,
            )

        if split < row_splits:
            off_k0: cutlass.Constexpr = 0
            off_k1: cutlass.Constexpr = 8192
            off_v0: cutlass.Constexpr = 16384
            off_v1: cutlass.Constexpr = 24576
            off_v_raw: cutlass.Constexpr = 32768
            # Group-1 PV unconditionally executes 16x32 ldmatrix reads on s_p_base + 1024.
            sp_bytes: cutlass.Constexpr = 2048
            off_p: cutlass.Constexpr = 40960
            off_k_meta: cutlass.Constexpr = off_p + sp_bytes
            off_v_meta: cutlass.Constexpr = off_k_meta + 512
            off_alpha: cutlass.Constexpr = off_v_meta + 512
            off_q_hi: cutlass.Constexpr = _ceil(off_alpha + 128, 128) * 128
            off_inv: cutlass.Constexpr = off_v_raw
            off_flag: cutlass.Constexpr = off_v_raw
            total_smem: cutlass.Constexpr = off_q_hi + m_cap * 256

            allocator = cutlass.utils.SmemAllocator()
            smem = allocator.allocate_tensor(
                element_type=cutlass.Uint8, layout=cute.make_layout((total_smem,)), byte_alignment=1024
            )
            smem_base = shared_ptr_to_u32(smem.iterator)
            s_flag = cute.make_tensor(
                cute.recast_ptr(smem.iterator + off_flag, dtype=Int32), cute.make_layout((8,))
            )
            s_k0_base = smem_base + Int32(off_k0)
            s_k1_base = smem_base + Int32(off_k1)
            s_v0_base = smem_base + Int32(off_v0)
            s_v1_base = smem_base + Int32(off_v1)
            s_v_raw_base = smem_base + Int32(off_v_raw)
            s_p_base = smem_base + Int32(off_p)
            s_k_meta_base = smem_base + Int32(off_k_meta)
            s_v_meta_base = smem_base + Int32(off_v_meta)
            s_alpha_base = smem_base + Int32(off_alpha)
            s_inv_base = smem_base + Int32(off_inv)
            s_q_hi_base = smem_base + Int32(off_q_hi)

            non_leader = Int32(0)
            if (row0 > Int64(0)) & ((p_self & Int64(max_chunk_tokens - 1)) != Int64(0)):
                p_prev = Int64(pos_t[row0 - Int64(1)])
                non_leader = self._d256_pair_scalar_ok(p_prev, p_self, splits, max_chunk_tokens)
                if (non_leader != Int32(0)) & (table_stride != Int32(0)):
                    base_prev = (row0 - Int64(1)) * Int64(table_stride)
                    base_cur = row0 * Int64(table_stride)
                    num_pages = Int32(p_self // Int64(self.page_rows)) + Int32(1)
                    num_pages_prev = Int32(p_prev // Int64(self.page_rows)) + Int32(1)
                    if (pt_t[base_prev] != pt_t[base_cur]) | (
                        pt_t[base_prev + Int64(num_pages_prev - Int32(1))]
                        != pt_t[base_cur + Int64(num_pages - Int32(1))]
                    ):
                        non_leader = Int32(0)
                    else:
                        # Each thread reduces its mismatching pages locally;
                        # only atomic updates reach the shared counter.
                        if thread == Int32(0):
                            s_flag[0] = Int32(0)
                        cute.arch.sync_threads()
                        mismatch = Int32(0)
                        for it in cutlass.range((num_pages + Int32(127)) // Int32(128), unroll=1):
                            p_idx = Int32(it * 128) + thread
                            if p_idx < num_pages:
                                if pt_t[base_prev + Int64(p_idx)] != pt_t[base_cur + Int64(p_idx)]:
                                    mismatch = Int32(1)
                        if mismatch != Int32(0):
                            atomic_add_shared_i32(smem_base + Int32(off_flag), Int32(1))
                        cute.arch.sync_threads()
                        non_leader = cutlass.select_(Int32(s_flag[0]) == Int32(0), Int32(1), Int32(0))
                        cute.arch.sync_threads()

            if non_leader == Int32(0):
                rem_chunk = (
                    (Int64(8) - (p_self & Int64(7)))
                    if const_expr(max_chunk_tokens == 8)
                    else (Int64(4) - (p_self & Int64(3)))
                )
                rem_rows = Int64(live_rows) - row0
                max_cand = Int32(cutlass.select_(rem_chunk < rem_rows, rem_chunk, rem_rows))
                if p_self < Int64(0):
                    max_cand = Int32(1)
                scalar_cand = Int32(1)
                sc_keep = Int32(1)
                for off in cutlass.range(Int32(1), max_cand, unroll=1):
                    if sc_keep != Int32(0):
                        p_p = Int64(pos_t[row0 + Int64(off - Int32(1))])
                        p_c = Int64(pos_t[row0 + Int64(off)])
                        if self._d256_pair_scalar_ok(p_p, p_c, splits, max_chunk_tokens) != Int32(0):
                            scalar_cand = off + Int32(1)
                        else:
                            sc_keep = Int32(0)

                chunk_tokens = scalar_cand
                if (scalar_cand > Int32(1)) & (table_stride != Int32(0)):
                    if thread < Int32(8):
                        s_flag[thread] = Int32(0)
                    cute.arch.sync_threads()
                    max_p = Int32(pos_t[row0 + Int64(scalar_cand - Int32(1))] // Int64(self.page_rows)) + Int32(1)
                    base0 = row0 * Int64(table_stride)
                    mismatches = Int32(0)
                    for it in cutlass.range((max_p + Int32(127)) // Int32(128), unroll=1):
                        p_idx = Int32(it * 128) + thread
                        if p_idx < max_p:
                            p_ref = pt_t[base0 + Int64(p_idx)]
                            for off in cutlass.range(Int32(1), scalar_cand, unroll=1):
                                if p_idx <= Int32(pos_t[row0 + Int64(off)] // Int64(self.page_rows)):
                                    if pt_t[(row0 + Int64(off)) * Int64(table_stride) + Int64(p_idx)] != p_ref:
                                        mismatches = mismatches | (Int32(1) << off)
                    # At most one atomic increment per mismatching thread and
                    # candidate, not one per page (matching tables stay free).
                    if mismatches != Int32(0):
                        for off in cutlass.range(Int32(1), scalar_cand, unroll=1):
                            if (mismatches & (Int32(1) << off)) != Int32(0):
                                atomic_add_shared_i32(smem_base + Int32(off_flag) + off * Int32(4), Int32(1))
                    cute.arch.sync_threads()
                    chunk_tokens = Int32(1)
                    pt_keep = Int32(1)
                    for off in cutlass.range(Int32(1), scalar_cand, unroll=1):
                        if pt_keep != Int32(0):
                            if Int32(s_flag[off]) == Int32(0):
                                chunk_tokens = off + Int32(1)
                            else:
                                pt_keep = Int32(0)
                    cute.arch.sync_threads()

                hi_max = cutlass.select_(p_self >= Int64(0), p_self + Int64(chunk_tokens - Int32(1)), Int64(-1))
                table_base = row0 * Int64(table_stride)
                tile_count = Int32(0)
                if p_self >= Int64(0):
                    tile_count = Int32((hi_max + Int64(32)) // Int64(32))
                my_tiles = (tile_count - split + row_splits - Int32(1)) // row_splits

                warp_id = thread >> Int32(5)
                lane = thread & Int32(31)
                d_half = warp_id >> Int32(1)
                d_q_half = warp_id & Int32(1)
                group_id = lane >> Int32(2)
                tid_in_group = lane & Int32(3)
                b_row = lane & Int32(7)
                b_chunk = lane >> Int32(3)
                v_row = lane & Int32(15)
                v_row_lo = lane & Int32(7)
                v_chunk = lane >> Int32(4)

                scale_log2 = Float32(self.softmax_scale * LOG2_E)

                m0_fast_limit: cutlass.Constexpr = 2 if self.group <= 4 else 1
                if chunk_tokens <= Int32(m0_fast_limit):
                    # Fast 128-thread m0 path (`m <= 8`, up to chunk=2 when group <= 4): full D=256 Q in regs.
                    acc_o = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
                    acc_o.fill(Float32(0.0))
                    r_q0_f = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
                    r_q1_f = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
                    r_q2_f = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
                    r_q3_f = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
                    m0_max = Float32(-Float32.inf)
                    l0_sum = Float32(0.0)
                    tl0_1 = Int32(0) if const_expr(self.group > 4) else (group_id // Int32(self.group))
                    valid0_1 = (
                        Int32(tl0_1 < chunk_tokens)
                        if const_expr(self.group <= 4)
                        else (Int32(group_id < Int32(self.group)) if const_expr(self.group < 8) else Int32(1))
                    )
                    head0_1 = kv_head * Int32(self.group) + (
                        group_id if const_expr(self.group > 4) else (group_id % Int32(self.group))
                    )
                    pos0_1 = cutlass.select_((valid0_1 != Int32(0)) & (p_self >= Int64(0)), p_self + Int64(tl0_1), Int64(-1))

                    is_v_w1 = thread >= Int32(32)
                    v_tid1 = thread - Int32(32)
                    if my_tiles > Int32(0):
                        self._stage_i8_d256_n32_kv_cpasync(
                            split, hi_max, kv_head, cache, pt_t, table_base,
                            s_k0_base, s_k1_base, s_v_raw_base, s_k_meta_base, s_v_meta_base, thread,
                            is_v_w1, v_tid1, Int32(96), v_iters=6,
                        )
                        if (warp_id == Int32(0)) & (p_self >= Int64(0)):
                            load_q_regs_slice(
                                Int64(q.toint()), row0, tl0_1, Int32(0), head0_1, Int32(0), valid0_1, Int32(0),
                                tid_in_group, r_q0_f, r_q1_f, r_q2_f, r_q3_f, self.heads, 256, 256, 0,
                            )
                        if is_v_w1:
                            cute.arch.cp_async_wait_group(1)
                        else:
                            cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_warp()
                        self._widen_i8_d256_n32_k_inplace(kv_head, s_k0_base, s_k1_base, s_k_meta_base, thread)
                        cute.arch.sync_threads()

                        for local_idx in cutlass.range(my_tiles, unroll=1):
                            cur_tile = split + local_idx * row_splits
                            next_tile = cur_tile + row_splits
                            has_next = (local_idx + Int32(1)) < my_tiles

                            if warp_id == Int32(0):
                                acc_s1 = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
                                qk_bf16_swiz_warp_d256_n32(
                                    r_q0_f, r_q1_f, r_q2_f, r_q3_f, acc_s1,
                                    s_k0_base, s_k1_base, b_row, b_chunk,
                                )
                                k0 = Int64(cur_tile) * Int64(32)
                                if (valid0_1 == Int32(0)) | (pos0_1 < k0 + Int64(31)):
                                    klim0 = cutlass.select_(
                                        (valid0_1 != Int32(0)) & (pos0_1 >= k0), Int32(pos0_1 - k0), Int32(-1)
                                    )
                                    for nt in cutlass.range_constexpr(4):
                                        c0 = Int32(nt * 8) + tid_in_group * Int32(2)
                                        c1 = c0 + Int32(1)
                                        if c0 > klim0:
                                            acc_s1[nt * 4 + 0] = -Float32.inf
                                        if c1 > klim0:
                                            acc_s1[nt * 4 + 1] = -Float32.inf
                                m0_max, l0_sum, alpha0 = online_softmax_pack_m0_n32_sp(
                                    acc_s1, acc_o, s_p_base, lane, m0_max, l0_sum, scale_log2, 16
                                )
                                if tid_in_group == Int32(0):
                                    st_shared_f32(s_alpha_base + group_id * Int32(4), alpha0)
                            else:
                                cute.arch.cp_async_wait_group(0)
                                self._widen_i8_d256_n32_v(
                                    kv_head, s_v_raw_base, s_v0_base, s_v1_base, s_v_meta_base,
                                    v_tid1, Int32(96), 6,
                                )
                            cute.arch.sync_threads()

                            if has_next:
                                self._stage_i8_d256_n32_kv_cpasync(
                                    next_tile, hi_max, kv_head, cache, pt_t, table_base,
                                    s_k0_base, s_k1_base, s_v_raw_base, s_k_meta_base, s_v_meta_base, thread,
                                    is_v_w1, v_tid1, Int32(96), v_iters=6,
                                )

                            if (warp_id != Int32(0)) & (local_idx > Int32(0)):
                                a0 = ld_shared_f32(s_alpha_base + group_id * Int32(4))
                                if cute.arch.vote_any_sync(a0 != Float32(1.0)):
                                    for i in cutlass.range_constexpr(16):
                                        acc_o[i] = acc_o[i] * a0
                            sv_half_base = cutlass.select_(d_half == Int32(0), s_v0_base, s_v1_base)
                            pv_bf16_sp_m0_swiz_warp_n32_q64(
                                s_p_base, acc_o, sv_half_base, lane, v_row, v_row_lo, v_chunk, d_q_half
                            )
                            if has_next:
                                if is_v_w1:
                                    cute.arch.cp_async_wait_group(1)
                                else:
                                    cute.arch.cp_async_wait_group(0)
                                cute.arch.sync_warp()
                                self._widen_i8_d256_n32_k_inplace(kv_head, s_k0_base, s_k1_base, s_k_meta_base, thread)
                                cute.arch.sync_threads()

                    if warp_id == Int32(0):
                        inv0 = Float32(0.0)
                        lse0 = -Float32.inf
                        if my_tiles > Int32(0):
                            inv0, lse0 = finalize_scale_m0_warp(m0_max, l0_sum, valid0_1, Float32(0.0), False)
                        if tid_in_group == Int32(0):
                            st_shared_f32(s_inv_base + group_id * Int32(4), inv0)
                            lse_t = cute.make_tensor(partial_lse, cute.make_layout((Int64(1) << Int64(40),)))
                            if valid0_1 != Int32(0):
                                row_s0 = (row0 + Int64(tl0_1)) * Int64(splits) + Int64(split)
                                lse_t[row_s0 * Int64(self.heads) + Int64(head0_1)] = lse0
                    cute.arch.sync_threads()

                    if valid0_1 != Int32(0):
                        inv0 = ld_shared_f32(s_inv_base + group_id * Int32(4))
                        col_off = Int64(warp_id * Int32(64)) + Int64(tid_in_group * Int32(2))
                        is_fin = Int32(0)
                        if const_expr(self.per_row_splits):
                            if row_splits == Int32(1):
                                is_fin = Int32(1)
                        if is_fin != Int32(0):
                            ob0 = Int64(out.toint()) + (((row0 + Int64(tl0_1)) * Int64(self.heads) + Int64(head0_1)) * Int64(256) + col_off) * Int64(2)
                            for nt in cutlass.range_constexpr(8):
                                st_global_u32(
                                    ob0 + Int64(nt * 16),
                                    pack_f32x2_to_bfloat2(acc_o[nt * 2 + 0] * inv0, acc_o[nt * 2 + 1] * inv0),
                                )
                        else:
                            row_s0 = (row0 + Int64(tl0_1)) * Int64(splits) + Int64(split)
                            pb0 = Int64(partial_out.toint()) + ((row_s0 * Int64(self.heads) + Int64(head0_1)) * Int64(256) + col_off) * Int64(4)
                            for nt in cutlass.range_constexpr(8):
                                st_global_v2_f32(
                                    pb0 + Int64(nt * 32), acc_o[nt * 2 + 0] * inv0, acc_o[nt * 2 + 1] * inv0
                                )
                else:
                    # Coalesced multi-token verify path (`chunk_tokens = 2..8`, 128 threads, up to 2 M-groups).
                    r_q0 = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                    r_q1 = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                    r_q2 = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                    r_q3 = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                    acc_o = cute.make_rmem_tensor(cute.make_layout((64,)), Float32)
                    need_2_groups = Int32(Int32(16) < (chunk_tokens * Int32(self.group)))
                    qk_active = Int32((warp_id == Int32(0)) | ((warp_id == Int32(1)) & (need_2_groups != Int32(0))))
                    v_off = cutlass.select_(need_2_groups != Int32(0), Int32(64), Int32(32))
                    v_str = cutlass.select_(need_2_groups != Int32(0), Int32(64), Int32(96))
                    is_v_w2 = thread >= v_off
                    v_tid2 = thread - v_off
                    qm0 = warp_id * Int32(16) + group_id
                    qm1 = qm0 + Int32(8)
                    q_tl0 = qm0 // Int32(self.group)
                    q_tl1 = qm1 // Int32(self.group)
                    q_h0 = kv_head * Int32(self.group) + (qm0 % Int32(self.group))
                    q_h1 = kv_head * Int32(self.group) + (qm1 % Int32(self.group))
                    q_v0 = Int32(q_tl0 < chunk_tokens)
                    q_v1 = Int32(q_tl1 < chunk_tokens)
                    s_p_qk = s_p_base + warp_id * Int32(1024)
                    acc_o.fill(0.0)
                    m0_max = Float32(-Float32.inf)
                    m1_max = Float32(-Float32.inf)
                    l0_sum = Float32(0.0)
                    l1_sum = Float32(0.0)
                    pos0 = cutlass.select_((q_v0 != Int32(0)) & (p_self >= Int64(0)), p_self + Int64(q_tl0), Int64(-1))
                    pos1 = cutlass.select_((q_v1 != Int32(0)) & (p_self >= Int64(0)), p_self + Int64(q_tl1), Int64(-1))

                    if my_tiles > Int32(0):
                        qh_vecs2 = chunk_tokens * Int32(self.group * 16)
                        for qh_it in cutlass.range_constexpr(_ceil(m_cap * 16, 128)):
                            qh_lin = thread + Int32(qh_it * 128)
                            if qh_lin < qh_vecs2:
                                qh_m = qh_lin >> Int32(4)
                                qh_c = qh_lin & Int32(15)
                                qh_tl = qh_m // Int32(self.group)
                                qh_hd = kv_head * Int32(self.group) + (qh_m % Int32(self.group))
                                qh_valid = (p_self >= Int64(0)) & (qh_tl < chunk_tokens)
                                qh_src = Int64(q.toint()) + (
                                    ((row0 + Int64(qh_tl)) * Int64(self.heads) + Int64(qh_hd)) * Int64(256)
                                    + Int64(128) + Int64(qh_c * 8)
                                ) * Int64(2)
                                _cp_async_load_128b_zfill(
                                    s_q_hi_base + qh_m * Int32(256) + (qh_c ^ (qh_m & Int32(7))) * Int32(16),
                                    cutlass.select_(qh_valid, qh_src, Int64(q.toint())),
                                    cutlass.select_(qh_valid, Int32(16), Int32(0)),
                                )
                        self._stage_i8_d256_n32_kv_cpasync(
                            split, hi_max, kv_head, cache, pt_t, table_base,
                            s_k0_base, s_k1_base, s_v_raw_base, s_k_meta_base, s_v_meta_base, thread,
                            is_v_w2, v_tid2, v_str,
                        )
                        if (qk_active != Int32(0)) & (p_self >= Int64(0)):
                            load_q_regs_slice(
                                Int64(q.toint()), row0, q_tl0, q_tl1, q_h0, q_h1, q_v0, q_v1,
                                tid_in_group, r_q0, r_q1, r_q2, r_q3, self.heads, 256, 128, 0,
                            )
                        if is_v_w2:
                            cute.arch.cp_async_wait_group(1)
                        else:
                            cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_warp()
                        self._widen_i8_d256_n32_k_inplace(kv_head, s_k0_base, s_k1_base, s_k_meta_base, thread)
                        cute.arch.sync_threads()

                        for local_idx in cutlass.range(my_tiles, unroll=1):
                            cur_tile = split + local_idx * row_splits
                            next_tile = cur_tile + row_splits
                            has_next = (local_idx + Int32(1)) < my_tiles

                            if qk_active != Int32(0):
                                acc_s = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
                                qk_bf16_swiz_warp_d256_n32_splitq(
                                    r_q0, r_q1, r_q2, r_q3, s_q_hi_base, warp_id, acc_s,
                                    s_k0_base, s_k1_base, lane, b_row, b_chunk,
                                    reg_half1_slabs=0, m_cap=m_cap,
                                )
                                k0 = Int64(cur_tile) * Int64(32)
                                if (q_v0 == Int32(0)) | (pos0 < k0 + Int64(31)):
                                    klim0 = cutlass.select_(
                                        (q_v0 != Int32(0)) & (pos0 >= k0), Int32(pos0 - k0), Int32(-1)
                                    )
                                    for nt in cutlass.range_constexpr(4):
                                        c0 = Int32(nt * 8) + tid_in_group * Int32(2)
                                        c1 = c0 + Int32(1)
                                        if c0 > klim0:
                                            acc_s[nt * 4 + 0] = -Float32.inf
                                        if c1 > klim0:
                                            acc_s[nt * 4 + 1] = -Float32.inf
                                if (q_v1 == Int32(0)) | (pos1 < k0 + Int64(31)):
                                    klim1 = cutlass.select_(
                                        (q_v1 != Int32(0)) & (pos1 >= k0), Int32(pos1 - k0), Int32(-1)
                                    )
                                    for nt in cutlass.range_constexpr(4):
                                        c0 = Int32(nt * 8) + tid_in_group * Int32(2)
                                        c1 = c0 + Int32(1)
                                        if c0 > klim1:
                                            acc_s[nt * 4 + 2] = -Float32.inf
                                        if c1 > klim1:
                                            acc_s[nt * 4 + 3] = -Float32.inf
                                m0_max, m1_max, l0_sum, l1_sum, alpha0, alpha1 = online_softmax_pack_warp_n32_sp(
                                    acc_s, acc_o, s_p_qk, lane, m0_max, m1_max, l0_sum, l1_sum, scale_log2, 0,
                                    write_row1=(warp_id == Int32(0)) if const_expr(m_cap <= 24) else True,
                                )
                                if tid_in_group == Int32(0):
                                    st_shared_f32(s_alpha_base + qm0 * Int32(4), alpha0)
                                    st_shared_f32(s_alpha_base + qm1 * Int32(4), alpha1)
                            else:
                                cute.arch.cp_async_wait_group(0)
                                self._widen_i8_d256_n32_v(
                                    kv_head, s_v_raw_base, s_v0_base, s_v1_base, s_v_meta_base,
                                    v_tid2, v_str, 8,
                                )
                            cute.arch.sync_threads()

                            if has_next:
                                self._stage_i8_d256_n32_kv_cpasync(
                                    next_tile, hi_max, kv_head, cache, pt_t, table_base,
                                    s_k0_base, s_k1_base, s_v_raw_base, s_k_meta_base, s_v_meta_base, thread,
                                    is_v_w2, v_tid2, v_str,
                                )

                            sv_half_base = cutlass.select_(d_half == Int32(0), s_v0_base, s_v1_base)
                            if local_idx > Int32(0):
                                a0 = ld_shared_f32(s_alpha_base + group_id * Int32(4))
                                if cute.arch.vote_any_sync(a0 != Float32(1.0)):
                                    for nt in cutlass.range_constexpr(8):
                                        acc_o[nt * 4 + 0] = acc_o[nt * 4 + 0] * a0
                                        acc_o[nt * 4 + 1] = acc_o[nt * 4 + 1] * a0
                                a1 = ld_shared_f32(s_alpha_base + (group_id + Int32(8)) * Int32(4))
                                if cute.arch.vote_any_sync(a1 != Float32(1.0)):
                                    for nt in cutlass.range_constexpr(8):
                                        acc_o[nt * 4 + 2] = acc_o[nt * 4 + 2] * a1
                                        acc_o[nt * 4 + 3] = acc_o[nt * 4 + 3] * a1
                            pv_bf16_sp_swiz_warp_n32_q64(
                                s_p_base, acc_o, sv_half_base, lane, v_row, v_row_lo, v_chunk, d_q_half, o_base=0
                            )
                            if (warp_id == Int32(0)) & (m0_max == -Float32.inf):
                                for nt in cutlass.range_constexpr(8):
                                    acc_o[nt * 4 + 0] = Float32(0.0)
                                    acc_o[nt * 4 + 1] = Float32(0.0)
                            if (warp_id == Int32(0)) & (m1_max == -Float32.inf):
                                for nt in cutlass.range_constexpr(8):
                                    acc_o[nt * 4 + 2] = Float32(0.0)
                                    acc_o[nt * 4 + 3] = Float32(0.0)

                            if need_2_groups != Int32(0):
                                if local_idx > Int32(0):
                                    b0 = ld_shared_f32(s_alpha_base + (Int32(16) + group_id) * Int32(4))
                                    if cute.arch.vote_any_sync(b0 != Float32(1.0)):
                                        for nt in cutlass.range_constexpr(8):
                                            acc_o[32 + nt * 4 + 0] = acc_o[32 + nt * 4 + 0] * b0
                                            acc_o[32 + nt * 4 + 1] = acc_o[32 + nt * 4 + 1] * b0
                                    b1 = ld_shared_f32(s_alpha_base + (Int32(24) + group_id) * Int32(4))
                                    if cute.arch.vote_any_sync(b1 != Float32(1.0)):
                                        for nt in cutlass.range_constexpr(8):
                                            acc_o[32 + nt * 4 + 2] = acc_o[32 + nt * 4 + 2] * b1
                                            acc_o[32 + nt * 4 + 3] = acc_o[32 + nt * 4 + 3] * b1
                                pv_bf16_sp_swiz_warp_n32_q64(
                                    s_p_base + Int32(1024), acc_o, sv_half_base, lane, v_row, v_row_lo, v_chunk, d_q_half, o_base=32
                                )
                                if (warp_id == Int32(1)) & (m0_max == -Float32.inf):
                                    for nt in cutlass.range_constexpr(8):
                                        acc_o[32 + nt * 4 + 0] = Float32(0.0)
                                        acc_o[32 + nt * 4 + 1] = Float32(0.0)
                                if (warp_id == Int32(1)) & (m1_max == -Float32.inf):
                                    for nt in cutlass.range_constexpr(8):
                                        acc_o[32 + nt * 4 + 2] = Float32(0.0)
                                        acc_o[32 + nt * 4 + 3] = Float32(0.0)

                            if has_next:
                                if is_v_w2:
                                    cute.arch.cp_async_wait_group(1)
                                else:
                                    cute.arch.cp_async_wait_group(0)
                                cute.arch.sync_warp()
                                self._widen_i8_d256_n32_k_inplace(kv_head, s_k0_base, s_k1_base, s_k_meta_base, thread)
                                cute.arch.sync_threads()

                    if qk_active != Int32(0):
                        inv0 = Float32(0.0)
                        inv1 = Float32(0.0)
                        lse0 = -Float32.inf
                        lse1 = -Float32.inf
                        if my_tiles > Int32(0):
                            inv0, inv1, lse0, lse1 = finalize_scale_warp(
                                m0_max, m1_max, l0_sum, l1_sum, q_v0, q_v1, Float32(0.0), Float32(0.0), False
                            )
                        if tid_in_group == Int32(0):
                            st_shared_f32(s_inv_base + qm0 * Int32(4), inv0)
                            st_shared_f32(s_inv_base + qm1 * Int32(4), inv1)
                            lse_t = cute.make_tensor(partial_lse, cute.make_layout((Int64(1) << Int64(40),)))
                            if q_v0 != Int32(0):
                                row_s0 = (row0 + Int64(q_tl0)) * Int64(splits) + Int64(split)
                                lse_t[row_s0 * Int64(self.heads) + Int64(q_h0)] = lse0
                            if q_v1 != Int32(0):
                                row_s1 = (row0 + Int64(q_tl1)) * Int64(splits) + Int64(split)
                                lse_t[row_s1 * Int64(self.heads) + Int64(q_h1)] = lse1
                    cute.arch.sync_threads()

                    col_off = Int64(warp_id * Int32(64)) + Int64(tid_in_group * Int32(2))
                    is_fin = Int32(0)
                    if const_expr(self.per_row_splits):
                        if row_splits == Int32(1):
                            is_fin = Int32(1)
                    ep_pass_max = Int32(2) if need_2_groups != Int32(0) else Int32(1)
                    # Pass 0: m_grp = 0 (`acc_o[0..31]`); Pass 1 (if need_2_groups): m_grp = 1 (`acc_o[32..63]`).
                    em0_0 = group_id
                    em1_0 = group_id + Int32(8)
                    etl0_0 = em0_0 // Int32(self.group)
                    etl1_0 = em1_0 // Int32(self.group)
                    eh0_0 = kv_head * Int32(self.group) + (em0_0 % Int32(self.group))
                    eh1_0 = kv_head * Int32(self.group) + (em1_0 % Int32(self.group))
                    ev0_0 = Int32(etl0_0 < chunk_tokens)
                    ev1_0 = Int32(etl1_0 < chunk_tokens)
                    inv0_0 = ld_shared_f32(s_inv_base + em0_0 * Int32(4))
                    inv1_0 = ld_shared_f32(s_inv_base + em1_0 * Int32(4))
                    if is_fin != Int32(0):
                        o_ptr = Int64(out.toint())
                        if ev0_0 != Int32(0):
                            ob0 = o_ptr + (((row0 + Int64(etl0_0)) * Int64(self.heads) + Int64(eh0_0)) * Int64(256) + col_off) * Int64(2)
                            for nt in cutlass.range_constexpr(8):
                                st_global_u32(
                                    ob0 + Int64(nt * 16),
                                    pack_f32x2_to_bfloat2(acc_o[nt * 4 + 0] * inv0_0, acc_o[nt * 4 + 1] * inv0_0),
                                )
                        if ev1_0 != Int32(0):
                            ob1 = o_ptr + (((row0 + Int64(etl1_0)) * Int64(self.heads) + Int64(eh1_0)) * Int64(256) + col_off) * Int64(2)
                            for nt in cutlass.range_constexpr(8):
                                st_global_u32(
                                    ob1 + Int64(nt * 16),
                                    pack_f32x2_to_bfloat2(acc_o[nt * 4 + 2] * inv1_0, acc_o[nt * 4 + 3] * inv1_0),
                                )
                    else:
                        po_ptr = Int64(partial_out.toint())
                        if ev0_0 != Int32(0):
                            row_s0 = (row0 + Int64(etl0_0)) * Int64(splits) + Int64(split)
                            pb0 = po_ptr + ((row_s0 * Int64(self.heads) + Int64(eh0_0)) * Int64(256) + col_off) * Int64(4)
                            for nt in cutlass.range_constexpr(8):
                                st_global_v2_f32(
                                    pb0 + Int64(nt * 32), acc_o[nt * 4 + 0] * inv0_0, acc_o[nt * 4 + 1] * inv0_0
                                )
                        if ev1_0 != Int32(0):
                            row_s1 = (row0 + Int64(etl1_0)) * Int64(splits) + Int64(split)
                            pb1 = po_ptr + ((row_s1 * Int64(self.heads) + Int64(eh1_0)) * Int64(256) + col_off) * Int64(4)
                            for nt in cutlass.range_constexpr(8):
                                st_global_v2_f32(
                                    pb1 + Int64(nt * 32), acc_o[nt * 4 + 2] * inv1_0, acc_o[nt * 4 + 3] * inv1_0
                                )
                    if ep_pass_max > Int32(1):
                        em0_1 = Int32(16) + group_id
                        em1_1 = em0_1 + Int32(8)
                        etl0_1 = em0_1 // Int32(self.group)
                        etl1_1 = em1_1 // Int32(self.group)
                        eh0_1 = kv_head * Int32(self.group) + (em0_1 % Int32(self.group))
                        eh1_1 = kv_head * Int32(self.group) + (em1_1 % Int32(self.group))
                        ev0_1 = Int32(etl0_1 < chunk_tokens)
                        ev1_1 = Int32(etl1_1 < chunk_tokens)
                        inv0_1 = ld_shared_f32(s_inv_base + em0_1 * Int32(4))
                        inv1_1 = ld_shared_f32(s_inv_base + em1_1 * Int32(4))
                        if is_fin != Int32(0):
                            o_ptr = Int64(out.toint())
                            if ev0_1 != Int32(0):
                                ob0 = o_ptr + (((row0 + Int64(etl0_1)) * Int64(self.heads) + Int64(eh0_1)) * Int64(256) + col_off) * Int64(2)
                                for nt in cutlass.range_constexpr(8):
                                    st_global_u32(
                                        ob0 + Int64(nt * 16),
                                        pack_f32x2_to_bfloat2(acc_o[32 + nt * 4 + 0] * inv0_1, acc_o[32 + nt * 4 + 1] * inv0_1),
                                    )
                            if ev1_1 != Int32(0):
                                ob1 = o_ptr + (((row0 + Int64(etl1_1)) * Int64(self.heads) + Int64(eh1_1)) * Int64(256) + col_off) * Int64(2)
                                for nt in cutlass.range_constexpr(8):
                                    st_global_u32(
                                        ob1 + Int64(nt * 16),
                                        pack_f32x2_to_bfloat2(acc_o[32 + nt * 4 + 2] * inv1_1, acc_o[32 + nt * 4 + 3] * inv1_1),
                                    )
                        else:
                            po_ptr = Int64(partial_out.toint())
                            if ev0_1 != Int32(0):
                                row_s0 = (row0 + Int64(etl0_1)) * Int64(splits) + Int64(split)
                                pb0 = po_ptr + ((row_s0 * Int64(self.heads) + Int64(eh0_1)) * Int64(256) + col_off) * Int64(4)
                                for nt in cutlass.range_constexpr(8):
                                    st_global_v2_f32(
                                        pb0 + Int64(nt * 32), acc_o[32 + nt * 4 + 0] * inv0_1, acc_o[32 + nt * 4 + 1] * inv0_1
                                    )
                            if ev1_1 != Int32(0):
                                row_s1 = (row0 + Int64(etl1_1)) * Int64(splits) + Int64(split)
                                pb1 = po_ptr + ((row_s1 * Int64(self.heads) + Int64(eh1_1)) * Int64(256) + col_off) * Int64(4)
                                for nt in cutlass.range_constexpr(8):
                                    st_global_v2_f32(
                                        pb1 + Int64(nt * 32), acc_o[32 + nt * 4 + 2] * inv1_1, acc_o[32 + nt * 4 + 3] * inv1_1
                                    )

    @cute.jit
    def _ring_offset(self, position: Int64, extent: Int64):
        # A zero construction-time ring extent selects the launch's stride.
        # Existing fixed-ring exports retain constant-divisor addressing.
        if const_expr(self.ring_rows == 0):
            return position % extent
        else:
            return position % Int64(self.ring_rows)

    @cute.jit
    def _resolve(self, tile: Int32, buf: Int32, lo: Int64, hi: Int64, cache: cute.Pointer, kv_step: cute.Pointer,
                 page_table: cute.Pointer, table_base: Int64, seq_start: Int64, step_first: Int64, ring_base: Int64,
                 key_addr: cute.Tensor, key_pos: cute.Tensor, thread: Int32):
        """Tile ``tile``'s keys into slot ``buf``: absolute record address (or -1) and position."""
        if const_expr(self.scalar_page_tile):
            if thread == Int32(0):
                page = Int64(cute.make_ptr(Int32, Int64(page_table.toint()) + (table_base + Int64(tile)) * Int64(4),
                                           cute.AddressSpace.gmem, assumed_align=4)[0])
                if const_expr(self.is_bms):
                    key_addr[buf, Int32(0)] = cutlass.select_(
                        page >= Int64(0),
                        Int64(cache.toint()) + page * Int64(self.page_stride_bytes),
                        Int64(-1),
                    )
                else:
                    key_addr[buf, Int32(0)] = (
                        Int64(cache.toint()) + page * Int64(self.page_rows) * Int64(self.record_bytes)
                    )
        elif const_expr(self.int_layout is not None and self.one_page_per_tile):
            page = Int64(cute.make_ptr(Int32, Int64(page_table.toint()) + (table_base + Int64(tile)) * Int64(4),
                                       cute.AddressSpace.gmem, assumed_align=4)[0])
            if const_expr(self.is_bms):
                page_rec_base = cutlass.select_(
                    page >= Int64(0),
                    Int64(cache.toint()) + page * Int64(self.page_stride_bytes),
                    Int64(-1),
                )
            else:
                page_rec_base = Int64(cache.toint()) + page * Int64(self.page_rows) * Int64(self.record_bytes)
            if thread < Int32(self.tile_n):
                k = Int64(tile) * Int64(self.tile_n) + Int64(thread)
                valid = (k <= hi) & (page_rec_base >= Int64(0)) if const_expr(self.is_bms) else (k <= hi)
                key_addr[buf, thread] = cutlass.select_(
                    valid, page_rec_base + Int64(thread) * Int64(self.record_bytes), Int64(-1))
                if const_expr(not self.scalar_key_bounds):
                    key_pos[buf, thread] = cutlass.select_(valid, k, Int64(-1))
        elif thread < Int32(self.tile_n):
            k = lo + Int64(tile) * Int64(self.tile_n) + Int64(thread)
            address = Int64(-1)
            if k <= hi:
                record_bytes = Int64(self.record_bytes)
                if const_expr(self.paged and self.contiguous):
                    address = Int64(cache.toint()) + k * record_bytes
                elif const_expr(self.paged):
                    page = Int64(cute.make_ptr(Int32, Int64(page_table.toint()) + (table_base + k // Int64(
                        self.page_rows)) * Int64(4), cute.AddressSpace.gmem, assumed_align=4)[0])
                    if const_expr(self.is_bms):
                        if page >= Int64(0):
                            address = (
                                Int64(cache.toint())
                                + page * Int64(self.page_stride_bytes)
                                + (k % Int64(self.page_rows)) * record_bytes
                            )
                    else:
                        address = Int64(cache.toint()) + (page * Int64(self.page_rows) + k % Int64(self.page_rows)) \
                            * record_bytes
                else:
                    if k >= seq_start:
                        address = Int64(kv_step.toint()) + (step_first + k - seq_start) * record_bytes
                    else:
                        address = Int64(cache.toint()) + (ring_base + self._ring_offset(k, table_base)) * record_bytes
            key_addr[buf, thread] = address
            if const_expr(not self.scalar_key_bounds):
                key_pos[buf, thread] = cutlass.select_(address >= Int64(0), k, Int64(-1))

    @cute.jit
    def _tile(self, tile: Int32, next_tile: Int32, has_next, buf: Int32, lo: Int64, hi: Int64, row0: Int64,
              kv_head: Int32, cache: cute.Pointer,
              kv_step: cute.Pointer, page_table: cute.Pointer, table_base: Int64, seq_start: Int64,
              step_first: Int64, ring_base: Int64, token_pos: cute.Tensor, key_addr: cute.Tensor,
              key_pos: cute.Tensor, s_k: cute.Tensor, s_v: cute.Tensor, s_p: cute.Tensor, s_scale: cute.Tensor,
              thread: Int32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, r_q: cute.Tensor,
              r_k: cute.Tensor, r_p: cute.Tensor, r_v: cute.Tensor, c_q: cute.TiledCopy, c_k: cute.TiledCopy,
              c_p: cute.TiledCopy, c_v: cute.TiledCopy, cs_q: cute.Tensor, cs_k: cute.Tensor, cs_p: cute.Tensor,
              cs_v: cute.Tensor, acc_o: cute.Tensor, softmax: Softmax, raw: cute.Tensor, raw_s: cute.Tensor,
              is_first: cutlass.Constexpr):
        if const_expr(self.kv_fp8):
            # `raw` holds this tile's bytes (slot `buf`); widen them, then start the next tile's loads.
            self._widen(raw, raw_s, s_k, s_v, thread)
            if has_next:
                self._resolve(next_tile, Int32(1) - buf, lo, hi, cache, kv_step, page_table, table_base, seq_start,
                              step_first, ring_base, key_addr, key_pos, thread)
            cute.arch.sync_threads()
            if has_next:
                self._load_raw(key_addr, Int32(1) - buf, kv_head, cache, raw, raw_s, thread)
        else:
            self._resolve(tile, buf, lo, hi, cache, kv_step, page_table, table_base, seq_start, step_first,
                          ring_base, key_addr, key_pos, thread)
            cute.arch.sync_threads()
            self._load_bf16(key_addr, kv_head, cache, s_k, s_v, buf=buf)
            cute.arch.sync_threads()
        self._mask(buf, token_pos, key_pos, s_p, s_scale, thread, tiled_mma_qk, tiled_mma_pv, r_q, r_k, r_p, r_v,
                   c_q, c_k, c_p, c_v, cs_q, cs_k, cs_p, cs_v, acc_o, softmax, is_first)

    @cute.jit
    def _round_qk_scores(self, s_mn: cute.Tensor):
        """Hook for subclasses requiring score rounding before causal/window masking."""
        pass

    @cute.jit
    def _mask(self, buf: Int32, token_pos: cute.Tensor, key_pos: cute.Tensor, s_p: cute.Tensor,
              s_scale: cute.Tensor, thread: Int32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
              r_q: cute.Tensor, r_k: cute.Tensor, r_p: cute.Tensor, r_v: cute.Tensor, c_q: cute.TiledCopy,
              c_k: cute.TiledCopy, c_p: cute.TiledCopy, c_v: cute.TiledCopy, cs_q: cute.Tensor, cs_k: cute.Tensor,
              cs_p: cute.Tensor, cs_v: cute.Tensor, acc_o: cute.Tensor, softmax: Softmax,
              is_first: cutlass.Constexpr, wait_v: cutlass.Constexpr = -1,
              wait_next_k: cutlass.Constexpr = -1, use_row_pos_reg: cutlass.Constexpr = False,
              row_pos_reg: Int64 = Int64(-1), is_last: cutlass.Constexpr = False,
              kv_head: Int32 = Int32(0), sinks: cute.Pointer = None,
              s_v_widen: cute.Tensor = None, s_v_meta: cute.Tensor = None,
              widen_v: cutlass.Constexpr = False):
        """QK over the staged tile in slot ``buf``'s positions: mask, online softmax, PV accumulate."""
        if thread < Int32(self.qk_warps * 32):
            if const_expr(is_last and self.direct and self.sink):
                coords_pre = layout_utils.reshape_acc_to_mn(
                    tiled_mma_qk.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n))))
                sink_vals = cute.make_rmem_tensor(cute.size(coords_pre.shape[0]), Float32)
                for m in cutlass.range_constexpr(cute.size(coords_pre.shape[0])):
                    sink_head = kv_head * Int32(self.group) + coords_pre[m, 0][0] % Int32(self.group)
                    sink_vals[m] = Float32(cute.make_tensor(sinks, cute.make_layout((self.heads,)))[sink_head])
            acc_s = cute.make_rmem_tensor(
                tiled_mma_qk.get_slice(thread).partition_shape_C((self.tile_m, self.tile_n)), Float32)
            acc_s.fill(0.0)
            warp_mma_gemm(tiled_mma_qk, acc_s, r_q, r_k, cs_q, cs_k, c_q, c_k, A_in_regs=not is_first)
            s_mn = layout_utils.reshape_acc_to_mn(acc_s)
            self._round_qk_scores(s_mn)
            coords = layout_utils.reshape_acc_to_mn(
                tiled_mma_qk.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n))))
            for m in cutlass.range_constexpr(cute.size(s_mn.shape[0])):
                t_local = coords[m, 0][0] // Int32(self.group)
                if const_expr(use_row_pos_reg):
                    p = cutlass.select_(t_local < Int32(self.tokens), row_pos_reg, Int64(-1))
                else:
                    p = Int64(-1)
                    if t_local < Int32(self.tokens):
                        p = Int64(token_pos[t_local])
                for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                    kp = Int64(key_pos[buf, coords[m, n][1]])
                    masked = (p < Int64(0)) | (kp < Int64(0)) | (kp > p)
                    if const_expr(self.window > 0):
                        masked = masked | (kp <= p - Int64(self.window))
                    if masked:
                        s_mn[m, n] = -Float32.inf
            row_scale = softmax.online_softmax(acc_s, is_first=is_first, check_inf=True)
            for m in cutlass.range_constexpr(cute.size(s_mn.shape[0])):
                for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                    c = coords[m, n]
                    s_p[c[0], c[1]] = BFloat16(s_mn[m, n])
                if coords[m, 0][1] == Int32(0):
                    s_scale[coords[m, 0][0]] = row_scale[m]
            if const_expr(is_last):
                if const_expr(self.direct and self.sink):
                    fin_scale = softmax.finalize(sink_val=sink_vals)
                else:
                    fin_scale = softmax.finalize()
                if coords[0, 0][1] == Int32(0):
                    for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                        s_scale[Int32(self.tile_m) + coords[m, 0][0]] = fin_scale[m]
        if const_expr(wait_v >= 0):
            cute.arch.cp_async_wait_group(wait_v)
        cute.arch.sync_threads()
        if const_expr(widen_v and self.int_layout is not None):
            self._widen_int_plane(kv_head, s_v_widen, s_v_widen, s_v_meta, thread, False)

        o_mn = layout_utils.reshape_acc_to_mn(acc_o)
        o_coords = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.v_head))))
        if const_expr(not is_first):
            for m in cutlass.range_constexpr(cute.size(o_mn.shape[0])):
                scale = Float32(s_scale[o_coords[m, 0][0]])
                o_mn[m, None].store(o_mn[m, None].load() * scale)
        warp_mma_gemm(tiled_mma_pv, acc_o, r_p, r_v, cs_p, cs_v, c_p, c_v)
        if const_expr(wait_next_k >= 0):
            cute.arch.cp_async_wait_group(wait_next_k)
        if const_expr(not is_last):
            cute.arch.sync_threads()

    @cute.jit
    def _load_bf16(self, key_addr: cute.Tensor, kv_head: Int32, cache: cute.Pointer, s_k: cute.Tensor,
                   s_v: cute.Tensor, buf: Int32 = Int32(0), wait: cutlass.Constexpr = True,
                   split_kv: cutlass.Constexpr = False):
        """BF16 records: each key's and value's 16-byte vectors by cp.async from slot ``buf``'s
        addresses; committed as one group (or separate K and V groups when ``split_kv``)."""
        thread = Int32(cute.arch.thread_idx()[0])
        k_vectors = self.head // 8
        for it in cutlass.range_constexpr(self.tile_n * k_vectors // self.threads):
            linear = thread + Int32(it * self.threads)
            token = linear // Int32(k_vectors)
            dim = (linear % Int32(k_vectors)) * Int32(8)
            base = Int64(key_addr[buf, token])
            valid = base >= Int64(0)
            source = cutlass.select_(valid, base + (Int64(kv_head) * Int64(self.head) + Int64(dim)) * Int64(2),
                                     Int64(cache.toint()))
            _cp_async_load_128b_zfill(shared_ptr_to_u32(s_k.iterator + cute.crd2idx((token, dim), s_k.layout)),
                                      source, cutlass.select_(valid, Int32(16), Int32(0)))
        if const_expr(split_kv):
            cute.arch.cp_async_commit_group()
        v_vectors = self.v_head // 8
        v0 = self.kv_heads * self.head
        for it in cutlass.range_constexpr(self.tile_n * v_vectors // self.threads):
            linear = thread + Int32(it * self.threads)
            token = linear // Int32(v_vectors)
            dim = (linear % Int32(v_vectors)) * Int32(8)
            base = Int64(key_addr[buf, token])
            valid = base >= Int64(0)
            source = cutlass.select_(
                valid, base + (Int64(v0) + Int64(kv_head) * Int64(self.v_head) + Int64(dim)) * Int64(2),
                Int64(cache.toint()))
            _cp_async_load_128b_zfill(shared_ptr_to_u32(s_v.iterator + cute.crd2idx((token, dim), s_v.layout)),
                                      source, cutlass.select_(valid, Int32(16), Int32(0)))
        cute.arch.cp_async_commit_group()
        if const_expr(wait):
            cute.arch.cp_async_wait_group(0)

    @cute.jit
    def _stage_bms_tile_headers_async(
        self,
        key_addr: cute.Tensor,
        buf: Int32,
        kv_head: Int32,
        cache_fallback: Int64,
        hdr_smem_base: Int32,
        thread: Int32,
        is_k: cutlass.Constexpr,
        stage_tile: Int32,
        hi: Int64,
    ):
        """Stage ``tile_n // 16`` ``sealkv_i4`` block headers for one BMS tile via ``cp.async``."""
        tile_blocks: cutlass.Constexpr = self.tile_n // 16
        hdr_plane = self.hdr_layout.k_plane if is_k else self.hdr_layout.v_plane
        hdr_plane_off: cutlass.Constexpr = (
            self.hdr_layout.k_header_offset if is_k else self.hdr_layout.v_header_offset
        )
        hdr_slot_bytes: cutlass.Constexpr = self.k_hdr_slot_bytes if is_k else self.v_hdr_slot_bytes
        warp_id = thread >> Int32(5)
        lane = thread & Int32(31)
        if warp_id < Int32(tile_blocks):
            tile_k0 = Int64(stage_tile) * Int64(self.tile_n)
            if const_expr(self.one_page_per_tile):
                page_base = Int64(key_addr[buf, Int32(0)])
                page_blk = warp_id
            else:
                tiles_per_page: cutlass.Constexpr = self.page_rows // self.tile_n
                sub_tile = stage_tile & Int32(tiles_per_page - 1)
                in_page_0 = sub_tile * Int32(self.tile_n)
                rec0 = Int64(key_addr[buf, Int32(0)])
                page_base = cutlass.select_(
                    rec0 >= Int64(0),
                    rec0 - Int64(in_page_0) * Int64(self.record_bytes),
                    Int64(-1),
                )
                page_blk = (in_page_0 >> Int32(4)) + warp_id
            blk_k0 = tile_k0 + Int64(warp_id * Int32(16))
            blk_valid = (page_base >= Int64(0)) & (blk_k0 <= hi)
            hdr_ptr = cutlass.select_(
                blk_valid,
                page_base
                + Int64(self.page_layout.headers_offset)
                + Int64(page_blk) * Int64(self.hdr_layout.header_bytes)
                + Int64(hdr_plane_off),
                Int64(-1),
            )
            slot_base = hdr_smem_base + warp_id * Int32(hdr_slot_bytes)
            stage_sealkv_i4_head_async(
                hdr_ptr,
                cache_fallback,
                kv_head,
                slot_base,
                slot_base + Int32(hdr_plane.head_payload_bytes),
                hdr_plane,
                lane,
            )

    @cute.jit
    def _stage_int_plane_async(self, key_addr: cute.Tensor, buf: Int32, kv_head: Int32, cache: cute.Pointer,
                               shared: cute.Tensor, s_plane_meta: cute.Tensor, thread: Int32,
                               is_k: cutlass.Constexpr, stage_tile: Int32 = Int32(0),
                               hi: Int64 = Int64(0), stage_threads: cutlass.Constexpr = 0,
                               stage_meta: cutlass.Constexpr = True, s_extra_meta: cute.Tensor = None):
        """Stage raw K1/BMS K or V plane into ``shared`` and 8B/16B per-token metadata via ``cp.async``."""
        L = self.int_layout
        payload_offset = L.k_payload_offset if is_k else L.v_payload_offset
        head_bytes = L.k_head_payload_bytes if is_k else L.v_head_payload_bytes
        width: cutlass.Constexpr = self.head if is_k else self.v_head
        fmt = L.k_fmt if is_k else L.v_fmt
        active_threads: cutlass.Constexpr = stage_threads if stage_threads > 0 else self.threads
        chunks16_per_row: cutlass.Constexpr = head_bytes // 16
        total_chunks16: cutlass.Constexpr = self.tile_n * chunks16_per_row
        payload_off = Int64(payload_offset) + Int64(kv_head) * Int64(head_bytes)
        dst_base = shared_ptr_to_u32(shared.iterator)
        cache_fallback = Int64(cache.toint())
        plane_unaliased: cutlass.Constexpr = self._int_plane_unaliased(is_k)
        plane_i4_half_bankfree: cutlass.Constexpr = (
            plane_unaliased and fmt in ("i4", "i4m") and width == 128 and self.tile_n == 64 and active_threads % 8 == 0
        )
        plane_row_strided: cutlass.Constexpr = (
            self.int_row_strided_widen and not plane_unaliased
        )
        plane_dec_k_strided: cutlass.Constexpr = (is_k and self.dec_k_row_strided)
        page_rec_base = Int64(0)
        tile_k0 = Int64(0)
        if const_expr(self.scalar_page_tile):
            page_rec_base = Int64(key_addr[buf, Int32(0)])
            tile_k0 = Int64(stage_tile) * Int64(self.tile_n)
        for it in cutlass.range_constexpr(_ceil(total_chunks16, active_threads)):
            linear = thread + Int32(it * active_threads)
            if const_expr(total_chunks16 % active_threads == 0) or linear < Int32(total_chunks16):
                if const_expr(plane_i4_half_bankfree):
                    token, stripe = _i4_bankfree_tok_stripe(linear)
                else:
                    token = linear // Int32(chunks16_per_row)
                    stripe = linear % Int32(chunks16_per_row)
                if const_expr(self.scalar_page_tile):
                    valid = (tile_k0 + Int64(token)) <= hi
                    if const_expr(self.is_bms):
                        valid = valid & (page_rec_base >= Int64(0))
                    base = page_rec_base + Int64(token) * Int64(self.record_bytes)
                else:
                    base = Int64(key_addr[buf, token])
                    valid = base >= Int64(0)
                src = cutlass.select_(valid, base + payload_off + Int64(stripe * 16), cache_fallback)
                if const_expr(plane_dec_k_strided):
                    # `s_k` (`order=(0, 1)`, `K_SW128`) stores dim 0..63 in [0..8191] (`128B/tok`)
                    # and dim 64..127 in [8192..16383] (`128B/tok`). Place each 64B raw half strictly
                    # inside its matching `(token, half)` 128B widened BF16 slot (`(token & 1) * 64`)
                    # so 4-thread groups widening `(token, half)` never race across warps and stay 0-conflict.
                    half = stripe >> Int32(2)
                    sub_stripe = stripe & Int32(3)
                    dst = (
                        dst_base
                        + half * Int32(8192)
                        + token * Int32(128)
                        + (token & Int32(1)) * Int32(64)
                        + sub_stripe * Int32(16)
                    )
                elif const_expr(plane_row_strided):
                    # Stagger raw offsets inside each 128B token row so warp-local reads avoid
                    # bank conflicts while keeping token rows strictly disjoint for sync_warp.
                    if const_expr(fmt == "i8" and width == 64 and self.tile_n == 64 and self.threads == 128):
                        dst = (
                            dst_base
                            + token * Int32(128)
                            + (token & Int32(1)) * Int32(64)
                            + (stripe ^ ((token >> Int32(1)) & Int32(3))) * Int32(16)
                        )
                    else:
                        row_sub = (
                            ((token & Int32(1)) * Int32(64))
                            if const_expr(fmt == "i8")
                            else ((token & Int32(3)) * Int32(32))
                        )
                        dst = dst_base + token * Int32(width * 2) + row_sub + stripe * Int32(16)
                else:
                    dst = dst_base + linear * Int32(16)
                _cp_async_load_128b_zfill(
                    dst,
                    src,
                    cutlass.select_(valid, Int32(16), Int32(0)),
                )
        if const_expr(stage_meta or s_extra_meta is not None) and thread < Int32(self.tile_n):
            if const_expr(self.scalar_page_tile):
                m_valid = (tile_k0 + Int64(thread)) <= hi
                if const_expr(self.is_bms):
                    m_valid = m_valid & (page_rec_base >= Int64(0))
                meta_rec = cutlass.select_(
                    m_valid, page_rec_base + Int64(thread) * Int64(self.record_bytes), Int64(-1)
                )
            else:
                meta_rec = Int64(key_addr[buf, thread])
            if const_expr(stage_meta):
                stage_int_head_meta_async(
                    meta_rec,
                    cache_fallback,
                    kv_head,
                    shared_ptr_to_u32(s_plane_meta.iterator) + thread * Int32(self.int_meta_bytes),
                    L,
                    is_k,
                    meta_bytes=self.int_meta_bytes,
                )
            if const_expr(s_extra_meta is not None):
                stage_int_head_meta_async(
                    meta_rec,
                    cache_fallback,
                    kv_head,
                    shared_ptr_to_u32(s_extra_meta.iterator) + thread * Int32(self.int_meta_bytes),
                    L,
                    not is_k,
                    meta_bytes=self.int_meta_bytes,
                )
        if const_expr(stage_meta and (self.k_is_bms if is_k else self.v_is_bms)):
            self._stage_bms_tile_headers_async(
                key_addr, buf, kv_head, cache_fallback,
                shared_ptr_to_u32(s_plane_meta.iterator) + Int32(self.tile_n * self.int_meta_bytes),
                thread, is_k, stage_tile, hi,
            )
        if const_expr(s_extra_meta is not None and (self.v_is_bms if is_k else self.k_is_bms)):
            self._stage_bms_tile_headers_async(
                key_addr, buf, kv_head, cache_fallback,
                shared_ptr_to_u32(s_extra_meta.iterator) + Int32(self.tile_n * self.int_meta_bytes),
                thread, not is_k, stage_tile, hi,
            )

    @cute.jit
    def _stage_int_split(self, key_addr: cute.Tensor, buf: Int32, kv_head: Int32, cache: cute.Pointer,
                         s_k: cute.Tensor, s_v: cute.Tensor, s_k_meta: cute.Tensor, s_v_meta: cute.Tensor,
                         thread: Int32):
        """Stage K and V K1 records as separate ``cp.async`` commit groups for progressive SWA ``pipe2`` drain."""
        self._stage_int_plane_async(key_addr, buf, kv_head, cache, s_k, s_k_meta, thread, True)
        cute.arch.cp_async_commit_group()
        self._stage_int_plane_async(key_addr, buf, kv_head, cache, s_v, s_v_meta, thread, False)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _widen_int_chunk16_vals(self, dst_shared: cute.Tensor, token: Int32, dim: Int32,
                                fmt: cutlass.Constexpr, s: Float32, neg_b: Float32,
                                a: Uint32, b: Uint32, c: Uint32 = Uint32(0), d: Uint32 = Uint32(0)):
        """Widen one 16-element K1 chunk into swizzled BF16 ``dst_shared`` using predecoded ``(s, neg_b)``."""
        if const_expr(fmt == "i8"):
            w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a, b, s, neg_b)
            w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c, d, s, neg_b)
        else:
            w0, w1, w2, w3 = u4x8_asym_f16_1024_fma_to_bf16x2x4(a, s, neg_b)
            w4, w5, w6, w7 = u4x8_asym_f16_1024_fma_to_bf16x2x4(b, s, neg_b)
        st_shared_v4_u32(
            shared_ptr_to_u32(dst_shared.iterator + cute.crd2idx((token, dim), dst_shared.layout)),
            w0, w1, w2, w3,
        )
        st_shared_v4_u32(
            shared_ptr_to_u32(dst_shared.iterator + cute.crd2idx((token, dim + Int32(8)), dst_shared.layout)),
            w4, w5, w6, w7,
        )

    @cute.jit
    def _load_meta_f16_bias(self, meta_addr: Int32, kv_head: Int32, group_idx,
                            L: cutlass.Constexpr, is_k: cutlass.Constexpr):
        """Read ``(scale, -(1024 + zp) * scale)`` using 8B packed vector load when eligible."""
        if const_expr(self.int_meta_bytes == 8):
            s_w, z_w = ld_shared_v2_u32(meta_addr)
            return decode_packed_int_group_scale_f16_bias(s_w, z_w, kv_head, group_idx, L, is_k)
        return load_staged_int_group_scale_f16_bias(
            meta_addr, kv_head, group_idx, L, is_k, meta_bytes=self.int_meta_bytes,
        )

    @cute.jit
    def _widen_int_chunk16_vals_bms(
        self, dst_shared: cute.Tensor, token: Int32, dim: Int32,
        s: Float32, neg_b: Float32, a: Uint32, b: Uint32,
        mu_a: Uint32, mu_b: Uint32, mu_scale: Float32,
    ):
        """Widen one 16-element ``i4m`` chunk into swizzled BF16 ``dst_shared`` with ``sealkv_i4`` mean fold."""
        w0, w1, w2, w3 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(a, s, neg_b, mu_a, mu_scale)
        st_shared_v4_u32(
            shared_ptr_to_u32(dst_shared.iterator + cute.crd2idx((token, dim), dst_shared.layout)),
            w0, w1, w2, w3,
        )
        w4, w5, w6, w7 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(b, s, neg_b, mu_b, mu_scale)
        st_shared_v4_u32(
            shared_ptr_to_u32(dst_shared.iterator + cute.crd2idx((token, dim + Int32(8)), dst_shared.layout)),
            w4, w5, w6, w7,
        )

    @cute.jit
    def _widen_int_chunk16_vals_maybe_bms(
        self, dst_shared: cute.Tensor, token: Int32, dim: Int32, fmt: cutlass.Constexpr,
        s: Float32, neg_b: Float32, a: Uint32, b: Uint32, c: Uint32, d: Uint32,
        plane_is_bms: cutlass.Constexpr, hdr_base: Int32, hdr_plane: cutlass.Constexpr,
        hdr_slot_bytes: cutlass.Constexpr, kv_head: Int32,
    ):
        if const_expr(plane_is_bms):
            hdr_slot = hdr_base + (token >> Int32(4)) * Int32(hdr_slot_bytes)
            mu_scale = load_staged_sealkv_i4_scale(
                hdr_slot + Int32(hdr_plane.head_payload_bytes), kv_head, hdr_plane
            )
            if mu_scale != Float32(0.0):
                mu_a, mu_b = ld_shared_v2_u32(hdr_slot + (dim >> Int32(1)))
                self._widen_int_chunk16_vals_bms(dst_shared, token, dim, s, neg_b, a, b, mu_a, mu_b, mu_scale)
            else:
                self._widen_int_chunk16_vals(dst_shared, token, dim, fmt, s, neg_b, a, b, c, d)
        else:
            self._widen_int_chunk16_vals(dst_shared, token, dim, fmt, s, neg_b, a, b, c, d)

    @cute.jit
    def _widen_int_chunk16(self, dst_shared: cute.Tensor, meta_addr: Int32, kv_head: Int32,
                           token: Int32, grp: Int32, dim: Int32, L: cutlass.Constexpr,
                           is_k: cutlass.Constexpr, fmt: cutlass.Constexpr,
                           a: Uint32, b: Uint32, c: Uint32 = Uint32(0), d: Uint32 = Uint32(0),
                           plane_is_bms: cutlass.Constexpr = False, hdr_base: Int32 = Int32(0),
                           hdr_plane: cutlass.Constexpr = None, hdr_slot_bytes: cutlass.Constexpr = 0):
        """Widen one 16-element K1/BMS chunk into swizzled BF16 ``dst_shared`` using FP16->FMA."""
        s, neg_b = self._load_meta_f16_bias(meta_addr, kv_head, grp, L, is_k)
        self._widen_int_chunk16_vals_maybe_bms(
            dst_shared, token, dim, fmt, s, neg_b, a, b, c, d,
            plane_is_bms, hdr_base, hdr_plane, hdr_slot_bytes, kv_head,
        )

    @cute.jit
    def _widen_int_plane(self, kv_head: Int32, src_shared: cute.Tensor, dst_shared: cute.Tensor,
                         s_plane_meta: cute.Tensor, thread: Int32, is_k: cutlass.Constexpr,
                         unaliased: cutlass.Constexpr = False, sync: cutlass.Constexpr = True,
                         widen_threads: cutlass.Constexpr = 0):
        """Widen staged K1/BMS payload + metadata from ``src_shared`` into swizzled BF16 ``dst_shared``."""
        L = self.int_layout
        fmt = L.k_fmt if is_k else L.v_fmt
        plane_is_bms: cutlass.Constexpr = self.k_is_bms if is_k else self.v_is_bms
        hdr_plane = (self.hdr_layout.k_plane if is_k else self.hdr_layout.v_plane) if plane_is_bms else None
        hdr_slot_bytes: cutlass.Constexpr = (self.k_hdr_slot_bytes if is_k else self.v_hdr_slot_bytes) if plane_is_bms else 0
        width: cutlass.Constexpr = self.head if is_k else self.v_head
        active_threads: cutlass.Constexpr = widen_threads if widen_threads > 0 else self.threads
        chunks16_per_row: cutlass.Constexpr = width // 16
        total_chunks: cutlass.Constexpr = self.tile_n * chunks16_per_row
        iters: cutlass.Constexpr = _ceil(total_chunks, active_threads)
        src_base = shared_ptr_to_u32(src_shared.iterator)
        meta_base = shared_ptr_to_u32(s_plane_meta.iterator)
        hdr_base = meta_base + Int32(self.tile_n * self.int_meta_bytes) if const_expr(plane_is_bms) else Int32(0)
        groups: cutlass.Constexpr = L.k_groups_per_head if is_k else L.v_groups_per_head
        if const_expr(
            not unaliased and width == 64 and self.tile_n == 64 and active_threads == 128
            and groups == 1 and self.int_row_strided_widen and fmt == "i8"
        ):
            sub = thread & Int32(3)
            quad_base = thread & Int32(28)
            stripe = sub
            s_m = Float32(0.0)
            nb_m = Float32(0.0)
            if sub < Int32(2):
                tok_m = (thread >> Int32(2)) + sub * Int32(32)
                s_m, nb_m = self._load_meta_f16_bias(
                    meta_base + tok_m * Int32(self.int_meta_bytes), kv_head, Int32(0), L, is_k,
                )
            tok0 = thread >> Int32(2)
            tok1 = tok0 + Int32(32)
            raw_base0 = src_base + tok0 * Int32(128) + (tok0 & Int32(1)) * Int32(64)
            raw_base1 = src_base + tok1 * Int32(128) + (tok1 & Int32(1)) * Int32(64)
            swiz0 = stripe ^ ((tok0 >> Int32(1)) & Int32(3))
            swiz1 = stripe ^ ((tok1 >> Int32(1)) & Int32(3))
            a0, b0, c0, d0 = ld_shared_v4_u32(raw_base0 + swiz0 * Int32(16))
            a1, b1, c1, d1 = ld_shared_v4_u32(raw_base1 + swiz1 * Int32(16))
            cute.arch.sync_warp()
            s0 = shfl_idx_f32(s_m, quad_base)
            nb0 = shfl_idx_f32(nb_m, quad_base)
            s1 = shfl_idx_f32(s_m, quad_base + Int32(1))
            nb1 = shfl_idx_f32(nb_m, quad_base + Int32(1))
            self._widen_int_chunk16_vals(
                dst_shared, tok0, stripe * Int32(16), fmt, s0, nb0, a0, b0, c0, d0,
            )
            self._widen_int_chunk16_vals(
                dst_shared, tok1, stripe * Int32(16), fmt, s1, nb1, a1, b1, c1, d1,
            )
        elif const_expr(is_k and self.dec_k_row_strided and not unaliased):
            sub_stripe = thread & Int32(3)
            quad_base = thread & Int32(28)
            half = (thread >> Int32(3)) & Int32(1)
            tok_base = ((thread >> Int32(4)) << Int32(1)) | ((thread >> Int32(2)) & Int32(1))
            stripe = half * Int32(4) + sub_stripe
            tok_m = tok_base + sub_stripe * Int32(16)
            s_m, nb_m = self._load_meta_f16_bias(
                meta_base + tok_m * Int32(self.int_meta_bytes), kv_head, half, L, is_k,
            )
            half_off = half * Int32(8192) + sub_stripe * Int32(16)
            t0, t1 = tok_base, tok_base + Int32(16)
            t2, t3 = tok_base + Int32(32), tok_base + Int32(48)
            a0, b0, c0, d0 = ld_shared_v4_u32(src_base + half_off + t0 * Int32(128) + (t0 & Int32(1)) * Int32(64))
            a1, b1, c1, d1 = ld_shared_v4_u32(src_base + half_off + t1 * Int32(128) + (t1 & Int32(1)) * Int32(64))
            a2, b2, c2, d2 = ld_shared_v4_u32(src_base + half_off + t2 * Int32(128) + (t2 & Int32(1)) * Int32(64))
            a3, b3, c3, d3 = ld_shared_v4_u32(src_base + half_off + t3 * Int32(128) + (t3 & Int32(1)) * Int32(64))
            cute.arch.sync_warp()
            s0, nb0 = shfl_idx_f32(s_m, quad_base + Int32(0)), shfl_idx_f32(nb_m, quad_base + Int32(0))
            s1, nb1 = shfl_idx_f32(s_m, quad_base + Int32(1)), shfl_idx_f32(nb_m, quad_base + Int32(1))
            s2, nb2 = shfl_idx_f32(s_m, quad_base + Int32(2)), shfl_idx_f32(nb_m, quad_base + Int32(2))
            s3, nb3 = shfl_idx_f32(s_m, quad_base + Int32(3)), shfl_idx_f32(nb_m, quad_base + Int32(3))
            self._widen_int_chunk16_vals(dst_shared, t0, stripe * Int32(16), fmt, s0, nb0, a0, b0, c0, d0)
            self._widen_int_chunk16_vals(dst_shared, t1, stripe * Int32(16), fmt, s1, nb1, a1, b1, c1, d1)
            self._widen_int_chunk16_vals(dst_shared, t2, stripe * Int32(16), fmt, s2, nb2, a2, b2, c2, d2)
            self._widen_int_chunk16_vals(dst_shared, t3, stripe * Int32(16), fmt, s3, nb3, a3, b3, c3, d3)
        elif const_expr(
            unaliased and fmt in ("i4", "i4m") and width % 32 == 0 and active_threads % 2 == 0
            and (width // 32) % 2 == 0
        ):
            chunks32_per_row: cutlass.Constexpr = width // 32
            total_chunks32: cutlass.Constexpr = self.tile_n * chunks32_per_row
            iters32: cutlass.Constexpr = _ceil(total_chunks32, active_threads)
            plane_i4_half_bankfree: cutlass.Constexpr = (
                width == 128 and self.tile_n == 64 and active_threads % 8 == 0
            )
            sub2 = thread & Int32(1)
            pair_base = thread & Int32(30)
            for batch_start in cutlass.range_constexpr(0, iters32, 2):
                batch_sz: cutlass.Constexpr = min(2, iters32 - batch_start)
                linear_m = thread + Int32((batch_start + sub2) * active_threads)
                s_m = Float32(0.0)
                nb_m = Float32(0.0)
                if (const_expr(batch_sz == 2) or sub2 == Int32(0)) and (
                    const_expr(total_chunks32 % active_threads == 0) or linear_m < Int32(total_chunks32)
                ):
                    if const_expr(plane_i4_half_bankfree):
                        tok_m, stripe_m = _i4_bankfree_tok_stripe(linear_m)
                        grp_m = Int32(0) if const_expr(groups == 1) else (stripe_m >> Int32(1))
                    else:
                        tok_m = linear_m // Int32(chunks32_per_row)
                        grp_m = (
                            Int32(0)
                            if const_expr(groups == 1)
                            else ((linear_m % Int32(chunks32_per_row)) >> Int32(1))
                        )
                    s_m, nb_m = self._load_meta_f16_bias(
                        meta_base + tok_m * Int32(self.int_meta_bytes), kv_head, grp_m, L, is_k,
                    )
                for k in cutlass.range_constexpr(batch_sz):
                    it = batch_start + k
                    linear32 = thread + Int32(it * active_threads)
                    s = shfl_idx_f32(s_m, pair_base + Int32(k))
                    nb = shfl_idx_f32(nb_m, pair_base + Int32(k))
                    if const_expr(total_chunks32 % active_threads == 0) or linear32 < Int32(total_chunks32):
                        if const_expr(plane_i4_half_bankfree):
                            token, stripe32 = _i4_bankfree_tok_stripe(linear32)
                            dim32 = stripe32 * Int32(32)
                        else:
                            token = linear32 // Int32(chunks32_per_row)
                            dim32 = (linear32 % Int32(chunks32_per_row)) * Int32(32)
                        if const_expr(plane_is_bms):
                            hdr_slot = hdr_base + (token >> Int32(4)) * Int32(hdr_slot_bytes)
                            mu_scale = load_staged_sealkv_i4_scale(
                                hdr_slot + Int32(hdr_plane.head_payload_bytes), kv_head, hdr_plane
                            )
                            src_off = src_base + linear32 * Int32(16)
                            hdr_off = hdr_slot + (dim32 >> Int32(1))
                            for w_idx in cutlass.range_constexpr(4):
                                w_q = ld_shared_u32(src_off + Int32(w_idx * 4))
                                w_mu = ld_shared_u32(hdr_off + Int32(w_idx * 4))
                                o0, o1, o2, o3 = _u4x8_asym_f16_1024_fma_mu_to_bf16x2x4_lowreg(
                                    w_q, s, nb, w_mu, mu_scale,
                                )
                                st_shared_v4_u32(
                                    shared_ptr_to_u32(
                                        dst_shared.iterator
                                        + cute.crd2idx((token, dim32 + Int32(w_idx * 8)), dst_shared.layout)
                                    ),
                                    o0, o1, o2, o3,
                                )
                        else:
                            a, b, c, d = ld_shared_v4_u32(src_base + linear32 * Int32(16))
                            self._widen_int_chunk16_vals(
                                dst_shared, token, dim32, fmt, s, nb, a, b,
                            )
                            self._widen_int_chunk16_vals(
                                dst_shared, token, dim32 + Int32(16), fmt, s, nb, c, d,
                            )
        elif const_expr(unaliased and active_threads % 4 == 0 and chunks16_per_row % 4 == 0):
            sub = thread & Int32(3)
            quad_base = thread & Int32(28)
            for batch_start in cutlass.range_constexpr(0, iters, 4):
                batch_sz: cutlass.Constexpr = min(4, iters - batch_start)
                linear_m = thread + Int32((batch_start + sub) * active_threads)
                s_m = Float32(0.0)
                nb_m = Float32(0.0)
                if (sub < Int32(batch_sz)) and (
                    const_expr(total_chunks % active_threads == 0) or linear_m < Int32(total_chunks)
                ):
                    tok_m = linear_m // Int32(chunks16_per_row)
                    grp_m = (
                        Int32(0)
                        if const_expr(groups == 1)
                        else ((linear_m % Int32(chunks16_per_row)) >> Int32(2))
                    )
                    s_m, nb_m = self._load_meta_f16_bias(
                        meta_base + tok_m * Int32(self.int_meta_bytes), kv_head, grp_m, L, is_k,
                    )
                for k in cutlass.range_constexpr(batch_sz):
                    it = batch_start + k
                    linear = thread + Int32(it * active_threads)
                    s = shfl_idx_f32(s_m, quad_base + Int32(k))
                    nb = shfl_idx_f32(nb_m, quad_base + Int32(k))
                    if const_expr(total_chunks % active_threads == 0) or linear < Int32(total_chunks):
                        token = linear // Int32(chunks16_per_row)
                        dim = (linear % Int32(chunks16_per_row)) * Int32(16)
                        if const_expr(fmt == "i8"):
                            a, b, c, d = ld_shared_v4_u32(src_base + linear * Int32(16))
                        else:
                            a, b = ld_shared_v2_u32(src_base + linear * Int32(8))
                            c, d = Uint32(0), Uint32(0)
                        self._widen_int_chunk16_vals_maybe_bms(
                            dst_shared, token, dim, fmt, s, nb, a, b, c, d,
                            plane_is_bms, hdr_base, hdr_plane, hdr_slot_bytes, kv_head,
                        )
        elif const_expr(unaliased):
            for it in cutlass.range_constexpr(iters):
                linear = thread + Int32(it * active_threads)
                if const_expr(total_chunks % active_threads == 0) or linear < Int32(total_chunks):
                    token = linear // Int32(chunks16_per_row)
                    vec16 = linear % Int32(chunks16_per_row)
                    grp = Int32(0) if const_expr(groups == 1) else (vec16 >> Int32(2))
                    dim = vec16 * Int32(16)
                    if const_expr(fmt == "i8"):
                        a, b, c, d = ld_shared_v4_u32(src_base + linear * Int32(16))
                    else:
                        a, b = ld_shared_v2_u32(src_base + linear * Int32(8))
                        c, d = Uint32(0), Uint32(0)
                    self._widen_int_chunk16(
                        dst_shared, meta_base + token * Int32(self.int_meta_bytes),
                        kv_head, token, grp, dim, L, is_k, fmt, a, b, c, d,
                        plane_is_bms=plane_is_bms, hdr_base=hdr_base,
                        hdr_plane=hdr_plane, hdr_slot_bytes=hdr_slot_bytes,
                    )
        elif const_expr(self.int_row_strided_widen):
            for it in cutlass.range_constexpr(iters):
                linear = thread + Int32(it * self.threads)
                token = linear // Int32(chunks16_per_row)
                vec16 = linear % Int32(chunks16_per_row)
                grp = Int32(0) if const_expr(groups == 1) else (vec16 >> Int32(2))
                dim = vec16 * Int32(16)
                row_sub = (
                    ((token & Int32(1)) * Int32(64))
                    if const_expr(fmt == "i8")
                    else ((token & Int32(3)) * Int32(32))
                )
                row_raw_base = src_base + token * Int32(width * 2) + row_sub
                if const_expr(fmt == "i8"):
                    a, b, c, d = ld_shared_v4_u32(row_raw_base + vec16 * Int32(16))
                else:
                    a, b = ld_shared_v2_u32(row_raw_base + vec16 * Int32(8))
                    c, d = Uint32(0), Uint32(0)
                # Every 4-thread token quad shares one warp; sync_warp replaces a mid-widen
                # CTA barrier and frees the packed words register array.
                cute.arch.sync_warp()
                self._widen_int_chunk16(
                    dst_shared, meta_base + token * Int32(self.int_meta_bytes),
                    kv_head, token, grp, dim, L, is_k, fmt, a, b, c, d,
                    plane_is_bms=plane_is_bms, hdr_base=hdr_base,
                    hdr_plane=hdr_plane, hdr_slot_bytes=hdr_slot_bytes,
                )
        else:
            words_per_chunk: cutlass.Constexpr = 4 if fmt == "i8" else 2
            words = cute.make_rmem_tensor(cute.make_layout((iters, words_per_chunk)), Uint32)
            for it in cutlass.range_constexpr(iters):
                linear = thread + Int32(it * self.threads)
                if const_expr(total_chunks % self.threads == 0) or linear < Int32(total_chunks):
                    if const_expr(fmt == "i8"):
                        a, b, c, d = ld_shared_v4_u32(src_base + linear * Int32(16))
                        words[it, 0], words[it, 1], words[it, 2], words[it, 3] = a, b, c, d
                    else:
                        a, b = ld_shared_v2_u32(src_base + linear * Int32(8))
                        words[it, 0], words[it, 1] = a, b
            cute.arch.sync_threads()
            for it in cutlass.range_constexpr(iters):
                linear = thread + Int32(it * self.threads)
                if const_expr(total_chunks % self.threads == 0) or linear < Int32(total_chunks):
                    token = linear // Int32(chunks16_per_row)
                    vec16 = linear % Int32(chunks16_per_row)
                    grp = Int32(0) if const_expr(groups == 1) else (vec16 >> Int32(2))
                    dim = vec16 * Int32(16)
                    # Metadata lives in a disjoint SMEM buffer, so loading it after sync
                    # avoids holding live scale/bias registers across the barrier.
                    c_w = words[it, 2] if const_expr(fmt == "i8") else Uint32(0)
                    d_w = words[it, 3] if const_expr(fmt == "i8") else Uint32(0)
                    self._widen_int_chunk16(
                        dst_shared, meta_base + token * Int32(self.int_meta_bytes),
                        kv_head, token, grp, dim, L, is_k, fmt,
                        words[it, 0], words[it, 1], c_w, d_w,
                        plane_is_bms=plane_is_bms, hdr_base=hdr_base,
                        hdr_plane=hdr_plane, hdr_slot_bytes=hdr_slot_bytes,
                    )
        if const_expr(sync):
            cute.arch.sync_threads()

    @cute.jit
    def _tile_smem_int(self, cur_tile: Int32, next_tile: Int32, has_next, buf: Int32, lo: Int64, hi: Int64,
                       kv_head: Int32, cache: cute.Pointer, kv_step: cute.Pointer, page_table: cute.Pointer,
                       table_base: Int64, seq_start: Int64, step_first: Int64, ring_base: Int64,
                       token_pos: cute.Tensor, key_addr: cute.Tensor, key_pos: cute.Tensor,
                       s_k: cute.Tensor, s_v: cute.Tensor, s_k_stage: cute.Tensor, s_v_stage: cute.Tensor,
                       s_k_meta: cute.Tensor, s_v_meta: cute.Tensor, s_p: cute.Tensor, s_scale: cute.Tensor,
                       thread: Int32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, r_q: cute.Tensor,
                       r_k: cute.Tensor, r_p: cute.Tensor, r_v: cute.Tensor, c_q: cute.TiledCopy,
                       c_k: cute.TiledCopy, c_p: cute.TiledCopy, c_v: cute.TiledCopy, cs_q: cute.Tensor,
                       cs_k: cute.Tensor, cs_p: cute.Tensor, cs_v: cute.Tensor, acc_o: cute.Tensor,
                       softmax: Softmax, is_first: cutlass.Constexpr):
        """Overlapped K/V SMEM-staged tile for non-pipe2 K1 integer routes."""
        if const_expr(self.staged_open_page and self.k_is_bms):
            self._replace_open(s_k, step_first, kv_head, thread, hi, has_next, True)
        if thread < Int32(self.qk_warps * 32):
            acc_s = cute.make_rmem_tensor(
                tiled_mma_qk.get_slice(thread).partition_shape_C((self.tile_m, self.tile_n)), Float32)
            acc_s.fill(0.0)
            warp_mma_gemm(
                tiled_mma_qk, acc_s, r_q, r_k, cs_q, cs_k, c_q, c_k,
                A_in_regs=(
                    False
                    if const_expr(self.is_bms and self.threads >= 512 and not self.int_uses_sq)
                    else ((not is_first) or self.int_uses_sq)
                ),
            )
            s_mn = layout_utils.reshape_acc_to_mn(acc_s)
            coords = layout_utils.reshape_acc_to_mn(
                tiled_mma_qk.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n))))
            qk_m_rows: cutlass.Constexpr = 1 if self.use_m_row0_only else cute.size(s_mn.shape[0])
            self._round_qk_scores(s_mn)
            k0_cur = lo + Int64(cur_tile) * Int64(self.tile_n)
            if const_expr(self.scalar_key_bounds):
                for m in cutlass.range_constexpr(qk_m_rows):
                    t_local = coords[m, 0][0] // Int32(self.group)
                    p = Int64(-1)
                    if t_local < Int32(self.tokens):
                        p = Int64(token_pos[t_local])
                    k_lim = cutlass.select_(
                        p >= k0_cur + Int64(self.tile_n - 1),
                        Int32(self.tile_n),
                        cutlass.select_(p >= k0_cur, Int32(p - k0_cur), Int32(-1)),
                    )
                    if k_lim < Int32(self.tile_n):
                        for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                            s_mn[m, n] = cutlass.select_(Int32(coords[m, n][1]) > k_lim, -Float32.inf, s_mn[m, n])
            else:
                n_cols: cutlass.Constexpr = cute.size(s_mn.shape[1])
                kp_arr = cute.make_rmem_tensor((n_cols,), Int64)
                for n in cutlass.range_constexpr(n_cols):
                    kp_arr[n] = Int64(key_pos[buf, coords[0, n][1]])
                for m in cutlass.range_constexpr(qk_m_rows):
                    t_local = coords[m, 0][0] // Int32(self.group)
                    p = Int64(-1)
                    if t_local < Int32(self.tokens):
                        p = Int64(token_pos[t_local])
                    p_bad = p < Int64(0)
                    p_win = p - Int64(self.window)
                    for n in cutlass.range_constexpr(n_cols):
                        kp = kp_arr[n]
                        masked = p_bad | (kp < Int64(0)) | (kp > p)
                        if const_expr(self.window > 0):
                            masked = masked | (kp <= p_win)
                        s_mn[m, n] = cutlass.select_(masked, -Float32.inf, s_mn[m, n])
            row_scale = softmax.online_softmax(acc_s, is_first=is_first, check_inf=True)
            for m in cutlass.range_constexpr(qk_m_rows):
                for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                    c = coords[m, n]
                    s_p[c[0], c[1]] = BFloat16(s_mn[m, n])
                if coords[m, 0][1] == Int32(0):
                    s_scale[coords[m, 0][0]] = row_scale[m]
        else:
            r_thread = thread - Int32(self.qk_warps * 32)
            if has_next:
                self._resolve(next_tile, Int32(1) - buf, lo, hi, cache, kv_step, page_table, table_base,
                              seq_start, step_first, ring_base, key_addr, key_pos, r_thread)
            if const_expr(self.pipe_v_in_qk_warps):
                # Warps 1-3 exclusively own V payload cp.async (16B chunk-matched for both
                # i8 and i4) and s_v_meta (+ BMS header tail) came in Group 1, so no mid-CTA barrier is needed.
                cute.arch.cp_async_wait_group(0)
                self._widen_int_plane(
                    kv_head, s_v_stage, s_v, s_v_meta, r_thread, False, unaliased=True, sync=False,
                    widen_threads=self.threads - self.qk_warps * 32,
                )
        if const_expr(self.pipe_v_in_qk_warps):
            cute.arch.sync_threads()
            if has_next:
                self._stage_int_plane_async(
                    key_addr, Int32(1) - buf, kv_head, cache, s_k_stage, s_k_meta, thread, True,
                    stage_tile=next_tile, hi=hi, s_extra_meta=s_v_meta,
                )
                cute.arch.cp_async_commit_group()
                qk_threads: cutlass.Constexpr = self.qk_warps * 32
                if thread >= Int32(qk_threads):
                    self._stage_int_plane_async(
                        key_addr, Int32(1) - buf, kv_head, cache, s_v_stage, s_v_meta,
                        thread - Int32(qk_threads), False, stage_tile=next_tile, hi=hi,
                        stage_threads=self.threads - qk_threads, stage_meta=False,
                    )
                    cute.arch.cp_async_commit_group()
            o_mn = layout_utils.reshape_acc_to_mn(acc_o)
            o_coords = layout_utils.reshape_acc_to_mn(
                tiled_mma_pv.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.v_head))))
            if const_expr(not is_first):
                o_rows: cutlass.Constexpr = 1 if self.use_m_row0_only else cute.size(o_mn.shape[0])
                for m in cutlass.range_constexpr(o_rows):
                    scale = Float32(s_scale[o_coords[m, 0][0]])
                    o_mn[m, None].store(o_mn[m, None].load() * scale)
            warp_mma_gemm(tiled_mma_pv, acc_o, r_p, r_v, cs_p, cs_v, c_p, c_v)
            if has_next:
                if thread < Int32(self.qk_warps * 32):
                    cute.arch.cp_async_wait_group(0)
                else:
                    cute.arch.cp_async_wait_group(1)
                cute.arch.sync_threads()
                self._widen_int_plane(
                    kv_head, s_k_stage, s_k, s_k_meta, thread, True,
                    unaliased=self.int_k_unaliased,
                )
        else:
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            if has_next:
                self._stage_int_plane_async(
                    key_addr, Int32(1) - buf, kv_head, cache, s_k_stage, s_k_meta, thread, True,
                    stage_tile=next_tile, hi=hi,
                )
                cute.arch.cp_async_commit_group()
            self._widen_int_plane(kv_head, s_v_stage, s_v, s_v_meta, thread, False, unaliased=self.int_v_unaliased)
            if const_expr(self.staged_open_page and self.v_is_bms):
                self._replace_open(s_v, step_first, kv_head, thread, hi, has_next, False)
            if const_expr(self.int_v_unaliased):
                if has_next:
                    self._stage_int_plane_async(
                        key_addr, Int32(1) - buf, kv_head, cache, s_v_stage, s_v_meta, thread, False,
                        stage_tile=next_tile, hi=hi,
                    )
                    cute.arch.cp_async_commit_group()
            o_mn = layout_utils.reshape_acc_to_mn(acc_o)
            o_coords = layout_utils.reshape_acc_to_mn(
                tiled_mma_pv.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.v_head))))
            if const_expr(not is_first):
                o_rows: cutlass.Constexpr = 1 if self.use_m_row0_only else cute.size(o_mn.shape[0])
                for m in cutlass.range_constexpr(o_rows):
                    scale = Float32(s_scale[o_coords[m, 0][0]])
                    o_mn[m, None].store(o_mn[m, None].load() * scale)
            warp_mma_gemm(tiled_mma_pv, acc_o, r_p, r_v, cs_p, cs_v, c_p, c_v)
            if const_expr(self.int_v_unaliased):
                if has_next:
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
                    self._widen_int_plane(
                        kv_head, s_k_stage, s_k, s_k_meta, thread, True,
                        unaliased=self.int_k_unaliased,
                    )
                elif const_expr(not is_first):
                    cute.arch.sync_threads()
            else:
                cute.arch.sync_threads()
                if has_next:
                    self._stage_int_plane_async(
                        key_addr, Int32(1) - buf, kv_head, cache, s_v_stage, s_v_meta, thread, False,
                        stage_tile=next_tile, hi=hi,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
                    self._widen_int_plane(
                        kv_head, s_k_stage, s_k, s_k_meta, thread, True,
                        unaliased=self.int_k_unaliased,
                    )

    @cute.jit
    def _load_raw(self, key_addr: cute.Tensor, buf: Int32, kv_head: Int32, cache: cute.Pointer, raw: cute.Tensor,
                  raw_s: cute.Tensor, thread: Int32):
        """8-bit records of slot ``buf``'s keys: this thread's ``chunk``-byte pieces of every key and
        value and their scales into registers (missing keys: zeros), all loads in flight together."""
        k_vectors = self.head // self.chunk
        v_vectors = self.v_head // self.chunk
        words = self.chunk // 4
        k_scale_off = self.kv_heads * (self.head + self.v_head)
        v_scale_off = k_scale_off + 4 * self.kv_heads * self.k_scales
        k_group = self.head if self.kv_group == 0 else self.kv_group
        v_group = self.v_head if self.kv_group == 0 else self.kv_group
        fallback = Int64(cache.toint())
        for it in cutlass.range_constexpr(self.k_iters + self.v_iters):
            is_k = it < self.k_iters
            vectors = k_vectors if is_k else v_vectors
            linear = thread + Int32((it if is_k else it - self.k_iters) * self.threads)
            token = linear // Int32(vectors)
            dim = (linear % Int32(vectors)) * Int32(self.chunk)
            base = Int64(key_addr[buf, token])
            valid = base >= Int64(0)
            if const_expr(is_k):
                offset = Int64(kv_head) * Int64(self.head) + Int64(dim)
                scale_off = Int64(k_scale_off) + Int64(4) * (Int64(kv_head) * Int64(self.k_scales)
                                                             + Int64(dim // Int32(k_group)))
            else:
                offset = Int64(self.kv_heads * self.head) + Int64(kv_head) * Int64(self.v_head) + Int64(dim)
                scale_off = Int64(v_scale_off) + Int64(4) * (Int64(kv_head) * Int64(self.v_scales)
                                                             + Int64(dim // Int32(v_group)))
            src = cutlass.select_(valid, base + offset, fallback)
            if const_expr(words == 4):
                w0, w1, w2, w3 = ld_global_nc_v4_u32(src)
                raw[it * 4 + 0] = cutlass.select_(valid, w0, Uint32(0))
                raw[it * 4 + 1] = cutlass.select_(valid, w1, Uint32(0))
                raw[it * 4 + 2] = cutlass.select_(valid, w2, Uint32(0))
                raw[it * 4 + 3] = cutlass.select_(valid, w3, Uint32(0))
            else:
                w0, w1 = ld_global_nc_v2_u32(src)
                raw[it * 2 + 0] = cutlass.select_(valid, w0, Uint32(0))
                raw[it * 2 + 1] = cutlass.select_(valid, w1, Uint32(0))
            raw_s[it] = cutlass.select_(valid, _ld_f32(cutlass.select_(valid, base + scale_off, fallback)),
                                        Float32(0.0))

    @cute.jit
    def _widen(self, raw: cute.Tensor, raw_s: cute.Tensor, s_k: cute.Tensor, s_v: cute.Tensor, thread: Int32):
        """The registers of :meth:`_load_raw` as ``bf16(q * scale)`` into the swizzled BF16 tiles."""
        k_vectors = self.head // self.chunk
        v_vectors = self.v_head // self.chunk
        words = self.chunk // 4
        widen = _e4m3x8_scaled_bf16 if self.kv8 == "e4m3" else _s8x8_scaled_bf16
        for it in cutlass.range_constexpr(self.k_iters + self.v_iters):
            is_k = it < self.k_iters
            vectors = k_vectors if is_k else v_vectors
            linear = thread + Int32((it if is_k else it - self.k_iters) * self.threads)
            token = linear // Int32(vectors)
            dim = (linear % Int32(vectors)) * Int32(self.chunk)
            for half in cutlass.range_constexpr(words // 2):
                w0, w1, w2, w3 = widen(raw[it * words + 2 * half], raw[it * words + 2 * half + 1], raw_s[it])
                tile = s_k if is_k else s_v
                st_shared_v4_u32(shared_ptr_to_u32(tile.iterator + cute.crd2idx((token, dim + Int32(8 * half)),
                                                                                tile.layout)), w0, w1, w2, w3)

    @cute.kernel
    def kernel(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
               page_table: cute.Pointer, ring_slots: cute.Pointer, seq_first: cute.Pointer, sinks: cute.Pointer,
               out: cute.Pointer, partial_out: cute.Pointer, partial_lse: cute.Pointer, rows: Int32,
               table_stride: Int32, depth: Int32, q_layout: cute.ComposedLayout, k_layout: cute.ComposedLayout,
               v_layout: cute.ComposedLayout, p_layout: cute.ComposedLayout, tiled_mma_qk: cute.TiledMma,
               tiled_mma_pv: cute.TiledMma, live_rows_ptr: cute.Pointer | None = None,
               rht_v_signs: cute.Pointer | None = None,
               staging_slot_stride: Int64 | None = None):
        if const_expr(live_rows_ptr is not None):
            if Int64(cute.arch.block_idx()[0]) >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        if const_expr(self.per_row_splits):
            # One row per CTA: CTAs past the row's own split count leave before touching
            # shared memory.
            row_idx, _, split_z = cute.arch.block_idx()
            row_pos = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
            cap = Int32(self.split_cap)
            row_splits = row_split_count(Int64(row_pos[Int64(row_idx)]), cap, self.split_chunk, self.window)
            if Int32(split_z) < row_splits:
                self._cta(q, cache, kv_step, positions, page_table, ring_slots, seq_first, sinks, out, partial_out,
                          partial_lse, rows, table_stride, cap, row_splits, q_layout, k_layout, v_layout,
                          p_layout, tiled_mma_qk, tiled_mma_pv, rht_v_signs=rht_v_signs)
        elif const_expr(rht_v_signs is not None):
            self._cta(q, cache, kv_step, positions, page_table, ring_slots, seq_first, sinks, out, partial_out,
                      partial_lse, rows, table_stride, depth, depth, q_layout, k_layout, v_layout, p_layout,
                      tiled_mma_qk, tiled_mma_pv, rht_v_signs=rht_v_signs)
        else:
            self._cta(q, cache, kv_step, positions, page_table, ring_slots, seq_first, sinks, out, partial_out,
                      partial_lse, rows, table_stride, depth, depth, q_layout, k_layout, v_layout, p_layout,
                      tiled_mma_qk, tiled_mma_pv, staging_slot_stride=staging_slot_stride)

    @cute.jit
    def _cta(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
             page_table: cute.Pointer, ring_slots: cute.Pointer, seq_first: cute.Pointer, sinks: cute.Pointer,
             out: cute.Pointer, partial_out: cute.Pointer, partial_lse: cute.Pointer, rows: Int32,
             table_stride: Int32, splits: Int32, row_splits: Int32, q_layout: cute.ComposedLayout,
             k_layout: cute.ComposedLayout, v_layout: cute.ComposedLayout, p_layout: cute.ComposedLayout,
             tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
             rht_v_signs: cute.Pointer | None = None,
             staging_slot_stride: Int64 | None = None):
        """One CTA. Tile ``t`` of the row belongs to split ``t % row_splits``; partials and LSE
        are laid out with the launch-wide ``splits`` stride."""
        block, kv_head_idx, split_idx = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        kv_head = Int32(kv_head_idx)
        split = Int32(split_idx)
        row0 = Int64(block) * Int64(self.tokens)
        live = Int32(rows) - Int32(row0)
        if live > Int32(self.tokens):
            live = Int32(self.tokens)

        allocator = cutlass.utils.SmemAllocator()
        if const_expr(self.int_v_sq_tail):
            # Reuse dead s_q (2 KiB) + 2 KiB tail as contiguous 4 KiB unaliased V_i8 raw staging.
            s_v_raw = allocator.allocate_tensor(
                element_type=cutlass.Uint8,
                layout=cute.make_layout((self.tile_n * self.int_layout.v_head_payload_bytes,)),
                byte_alignment=1024,
            )
            s_q = cute.make_tensor(cute.recast_ptr(s_v_raw.iterator, dtype=BFloat16), q_layout)
        else:
            s_q = allocator.allocate_tensor(element_type=BFloat16, layout=q_layout, byte_alignment=1024)
        s_k = allocator.allocate_tensor(element_type=BFloat16, layout=k_layout, byte_alignment=1024)
        s_v = allocator.allocate_tensor(element_type=BFloat16, layout=v_layout, byte_alignment=1024)
        # Second K/V slot for the two-tile SWA decode pipeline; every other shape stages one tile.
        s_k1, s_v1 = s_k, s_v
        if const_expr(self.pipe2):
            s_k1 = allocator.allocate_tensor(element_type=BFloat16, layout=k_layout, byte_alignment=1024)
            s_v1 = allocator.allocate_tensor(element_type=BFloat16, layout=v_layout, byte_alignment=1024)
        s_p = allocator.allocate_tensor(element_type=BFloat16, layout=p_layout, byte_alignment=1024)
        s_scale = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((2 * self.tile_m if self.pipe2 else self.tile_m,)),
            byte_alignment=16)
        # Two slots: an 8-bit-record CTA resolves the next tile's keys while this one computes.
        if const_expr(self.scalar_page_tile):
            key_addr = allocator.allocate_tensor(element_type=Int64, layout=cute.make_layout(
                (2, 1), stride=(1, 1)), byte_alignment=16)
        else:
            key_addr = allocator.allocate_tensor(element_type=Int64, layout=cute.make_layout(
                (2, self.tile_n), stride=(self.tile_n, 1)), byte_alignment=16)
        if const_expr(self.scalar_key_bounds):
            key_pos = allocator.allocate_tensor(element_type=Int64, layout=cute.make_layout(
                (1, 1), stride=(1, 1)), byte_alignment=16)
        else:
            key_pos = allocator.allocate_tensor(element_type=Int64, layout=cute.make_layout(
                (2, self.tile_n), stride=(self.tile_n, 1)), byte_alignment=16)
        token_pos = allocator.allocate_tensor(element_type=Int64, layout=cute.make_layout((self.tokens,)),
                                              byte_alignment=16)
        s_k0_meta = s_v0_meta = s_k1_meta = s_v1_meta = s_scale
        s_k_raw = s_k
        if const_expr(not self.int_v_sq_tail):
            s_v_raw = s_v
        if const_expr(self.pipe2 and self.int_layout is not None):
            meta_layout = cute.make_layout((self.tile_n * 4,))
            s_k0_meta = allocator.allocate_tensor(element_type=Float32, layout=meta_layout, byte_alignment=16)
            s_v0_meta = allocator.allocate_tensor(element_type=Float32, layout=meta_layout, byte_alignment=16)
            s_k1_meta = allocator.allocate_tensor(element_type=Float32, layout=meta_layout, byte_alignment=16)
            s_v1_meta = allocator.allocate_tensor(element_type=Float32, layout=meta_layout, byte_alignment=16)
        elif const_expr(self.smem_int_pipe):
            base_meta_f32: cutlass.Constexpr = self.tile_n * (self.int_meta_bytes // 4)
            k_meta_f32: cutlass.Constexpr = base_meta_f32 + (
                ((self.tile_n // 16) * self.k_hdr_slot_bytes) // 4 if self.k_is_bms else 0
            )
            v_meta_f32: cutlass.Constexpr = base_meta_f32 + (
                ((self.tile_n // 16) * self.v_hdr_slot_bytes) // 4 if self.v_is_bms else 0
            )
            s_k0_meta = allocator.allocate_tensor(
                element_type=Float32, layout=cute.make_layout((k_meta_f32,)), byte_alignment=16
            )
            s_v0_meta = allocator.allocate_tensor(
                element_type=Float32, layout=cute.make_layout((v_meta_f32,)), byte_alignment=16
            )
            if const_expr(self.head > 64):
                if const_expr(not self.dec_k_row_strided):
                    s_k_raw = allocator.allocate_tensor(
                        element_type=cutlass.Uint8,
                        layout=cute.make_layout((self.tile_n * self.int_layout.k_head_payload_bytes,)),
                        byte_alignment=128,
                    )
                s_v_raw = allocator.allocate_tensor(
                    element_type=cutlass.Uint8,
                    layout=cute.make_layout((self.tile_n * self.int_layout.v_head_payload_bytes,)),
                    byte_alignment=128,
                )
            else:
                if const_expr(self.int_k_in_sq):
                    s_k_raw = cute.make_tensor(
                        cute.recast_ptr(s_q.iterator, dtype=cutlass.Uint8),
                        cute.make_layout((self.tile_n * self.int_layout.k_head_payload_bytes,)),
                    )
                if const_expr(self.int_v_in_sq):
                    s_v_raw = cute.make_tensor(
                        cute.recast_ptr(s_q.iterator, dtype=cutlass.Uint8),
                        cute.make_layout((self.tile_n * self.int_layout.v_head_payload_bytes,)),
                    )
                elif const_expr(self.int_v_alloc):
                    s_v_raw = allocator.allocate_tensor(
                        element_type=cutlass.Uint8,
                        layout=cute.make_layout((self.tile_n * self.int_layout.v_head_payload_bytes,)),
                        byte_alignment=128,
                    )

        pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
        if const_expr(not self.pipe2):
            if thread < Int32(self.tokens):
                p = Int64(-1)
                if thread < live:
                    p = Int64(pos_t[row0 + Int64(thread)])
                token_pos[thread] = p
        # SWA decode: issue the dependent key-base loads before the Q copy so their latency
        # overlaps the Q issue, and consume them unconditionally in the entry block so LLVM
        # cannot sink them into conditional branches.
        if const_expr(self.pipe2):
            p_first_pre = Int64(pos_t[row0])
            first_t_pre = cute.make_tensor(seq_first, cute.make_layout((Int64(rows),)))
            ring_t_pre = cute.make_tensor(ring_slots, cute.make_layout((Int64(rows),)))
            step_first_pre = Int64(first_t_pre[row0])
            seq_start_pre = Int64(pos_t[step_first_pre])
            ring_base_pre = Int64(ring_t_pre[row0]) - self._ring_offset(p_first_pre, Int64(table_stride))
        # Query tile: M row m = (token m / group, head kv_head * group + m % group).
        q_t = cute.make_tensor(q, cute.make_layout((Int64(rows) * Int64(self.heads * self.head),)))
        for it in cutlass.range_constexpr(_ceil(self.tile_m * self.head // 8, self.threads)):
            linear = thread + Int32(it * self.threads)
            if linear < Int32(self.tile_m * self.head // 8):
                m = linear // Int32(self.head // 8)
                dim = (linear % Int32(self.head // 8)) * Int32(8)
                t_local = m // Int32(self.group)
                valid = (t_local < live) & (m < Int32(self.tokens * self.group))
                source = Int64(q.toint()) + (((row0 + Int64(t_local)) * Int64(self.heads) + Int64(
                    kv_head * Int32(self.group) + m % Int32(self.group))) * Int64(self.head) + Int64(dim)) * Int64(2)
                source = cutlass.select_(valid, source, Int64(q.toint()))
                _cp_async_load_128b_zfill(shared_ptr_to_u32(s_q.iterator + cute.crd2idx((m, dim), s_q.layout)),
                                          source, cutlass.select_(valid, Int32(16), Int32(0)))
        if const_expr(self.use_m_row0_only):
            for it_p in cutlass.range_constexpr(_ceil(self.tile_m * self.tile_n // 8, self.threads)):
                linear_p = thread + Int32(it_p * self.threads)
                if const_expr((self.tile_m * self.tile_n // 8) % self.threads == 0) or linear_p < Int32(self.tile_m * self.tile_n // 8):
                    st_shared_v4_u32(
                        shared_ptr_to_u32(s_p.iterator) + linear_p * Int32(16),
                        Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                    )
        cute.arch.cp_async_commit_group()
        if const_expr(not self.pipe2):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        # Key range and addressing bases of this CTA's sequence.
        if const_expr(self.pipe2):
            # Loaded ahead of the Q issue above; SWA decode has one token and a ring cache.
            p_first = cutlass.select_(live > Int32(0), p_first_pre, Int64(-1))
            hi = p_first
            lo = cutlass.select_(p_first - Int64(self.window - 1) >= Int64(0),
                                 p_first - Int64(self.window - 1), Int64(0))
            table_base = Int64(table_stride) if const_expr(self.ring_rows == 0) else Int64(0)
            seq_start, step_first, ring_base = seq_start_pre, step_first_pre, ring_base_pre
            # Unconditional branchless parallel CTA-half resolve in the entry basic block:
            # Warps 0-1 (r_buf=0) and Warps 2-3 (r_buf=1) resolve Tile 0 and Tile 1 without
            # splitting the basic block, keeping first_t[row0], pos_t[step_first], and
            # ring_t[row0] hoisted above the Q LDGSTS issue.
            r_buf = thread // Int32(self.tile_n)
            r_lane = thread % Int32(self.tile_n)
            r_k = lo + Int64(r_buf * Int32(self.tile_n) + r_lane)
            r_rec = Int64(self.record_bytes)
            r_step = Int64(kv_step.toint()) + (step_first + r_k - seq_start) * r_rec
            r_ring = Int64(cache.toint()) + (ring_base + self._ring_offset(r_k, Int64(table_stride))) * r_rec
            r_addr = cutlass.select_(r_k <= hi, cutlass.select_(r_k >= seq_start, r_step, r_ring), Int64(-1))
            if thread < Int32(2 * self.tile_n):
                key_addr[r_buf, r_lane] = r_addr
                key_pos[r_buf, r_lane] = cutlass.select_(r_addr >= Int64(0), r_k, Int64(-1))
        else:
            p_first = Int64(token_pos[0])
            p_last = Int64(token_pos[0])
            for t in cutlass.range_constexpr(self.tokens):
                if Int32(t) < live:
                    p_last = Int64(token_pos[t])
            hi = p_last
            lo = Int64(0)
            if const_expr(self.window > 0):
                lo = p_first - Int64(self.window - 1)
                if lo < Int64(0):
                    lo = Int64(0)
            table_base = Int64(table_stride) if const_expr(self.ring_rows == 0) else Int64(0)
            seq_start = Int64(0)
            step_first = Int64(0)
            ring_base = Int64(0)
            if const_expr(self.paged):
                table_base = row0 * Int64(table_stride)
                if const_expr(self.staged_open_page):
                    # Paged attention has no ring. Carry the current page address
                    # through the otherwise unused step_first argument.
                    step_first = self._open_page(kv_step, seq_first, ring_slots, row0, hi, staging_slot_stride)
            else:
                first_t = cute.make_tensor(seq_first, cute.make_layout((Int64(rows),)))
                ring_t = cute.make_tensor(ring_slots, cute.make_layout((Int64(rows),)))
                step_first = Int64(first_t[row0])
                seq_start = Int64(pos_t[step_first])
                ring_base = Int64(ring_t[row0]) - self._ring_offset(p_first, Int64(table_stride))

        qk_thread = thread % Int32(self.qk_warps * 32)
        thr_qk = tiled_mma_qk.get_slice(qk_thread)
        thr_pv = tiled_mma_pv.get_slice(thread)
        r_q = thr_qk.make_fragment_A(thr_qk.partition_A(s_q))
        r_k = thr_qk.make_fragment_B(thr_qk.partition_B(s_k))
        s_vt = layout_utils.transpose_view(s_v)
        r_p = thr_pv.make_fragment_A(thr_pv.partition_A(s_p))
        r_v = thr_pv.make_fragment_B(thr_pv.partition_B(s_vt))
        atom_qk = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16)
        atom_v = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
        c_q = cute.make_tiled_copy_A(atom_qk, tiled_mma_qk).get_slice(qk_thread)
        c_k = cute.make_tiled_copy_B(atom_qk, tiled_mma_qk).get_slice(qk_thread)
        c_p = cute.make_tiled_copy_A(atom_qk, tiled_mma_pv).get_slice(thread)
        c_v = cute.make_tiled_copy_B(atom_v, tiled_mma_pv).get_slice(thread)
        cs_q = c_q.partition_S(s_q)
        cs_k = c_k.partition_S(s_k)
        cs_p = c_p.partition_S(s_p)
        cs_v = c_v.partition_S(s_vt)
        cs_k1, cs_v1 = cs_k, cs_v
        if const_expr(self.pipe2):
            cs_k1 = c_k.partition_S(s_k1)
            cs_v1 = c_v.partition_S(layout_utils.transpose_view(s_v1))
        acc_o = cute.make_rmem_tensor(thr_pv.partition_shape_C((self.tile_m, self.v_head)), Float32)
        acc_o.fill(0.0)
        s_layout = layout_utils.convert_layout_acc_mn(
            thr_qk.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n))).layout)
        sm_rows: cutlass.Constexpr = 1 if self.use_m_row0_only else cute.size(s_layout.shape[0])
        softmax = Softmax.create(Float32(self.softmax_scale * LOG2_E), sm_rows, arch=120)
        softmax.reset()

        tile_count = Int32((hi - lo + Int64(self.tile_n)) // Int64(self.tile_n))
        if live <= Int32(0):
            tile_count = Int32(0)
        my_tiles = tile_count if const_expr(self.pipe2) else (tile_count - split + row_splits - Int32(1)) // row_splits
        raw_words = (
            max((self.k_iters + self.v_iters) * self.chunk // 4, 1) if self.kv_fp8 else 1
        )
        raw = cute.make_rmem_tensor(cute.make_layout((raw_words,)), Uint32)
        raw_s = cute.make_rmem_tensor(
            cute.make_layout((max(self.k_iters + self.v_iters, 1) if self.kv_fp8 else 1,)),
            Float32,
        )
        if const_expr(self.pipe2):
            cute.arch.sync_threads()
            if my_tiles > Int32(0):
                if const_expr(self.int_layout is not None):
                    self._stage_int_split(key_addr, Int32(0), kv_head, cache, s_k, s_v, s_k0_meta, s_v0_meta, thread)
                    if my_tiles > Int32(1):
                        self._stage_int_split(
                            key_addr, Int32(1), kv_head, cache, s_k1, s_v1, s_k1_meta, s_v1_meta, thread
                        )
                        cute.arch.cp_async_wait_group(3)
                        cute.arch.sync_threads()
                        self._widen_int_plane(kv_head, s_k, s_k, s_k0_meta, thread, True)
                        self._mask(Int32(0), token_pos, key_pos, s_p, s_scale, thread, tiled_mma_qk, tiled_mma_pv,
                                   r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k, cs_p, cs_v, acc_o, softmax,
                                   is_first=True, wait_v=2, wait_next_k=1, use_row_pos_reg=True, row_pos_reg=p_first,
                                   kv_head=kv_head, s_v_widen=s_v, s_v_meta=s_v0_meta, widen_v=True)
                        self._widen_int_plane(kv_head, s_k1, s_k1, s_k1_meta, thread, True)
                        self._mask(Int32(1), token_pos, key_pos, s_p, s_scale, thread, tiled_mma_qk, tiled_mma_pv,
                                   r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k1, cs_p, cs_v1, acc_o,
                                   softmax, is_first=False, wait_v=0, wait_next_k=-1, use_row_pos_reg=True,
                                   row_pos_reg=p_first, is_last=True, kv_head=kv_head, sinks=sinks,
                                   s_v_widen=s_v1, s_v_meta=s_v1_meta, widen_v=True)
                    else:
                        cute.arch.cp_async_wait_group(1)
                        cute.arch.sync_threads()
                        self._widen_int_plane(kv_head, s_k, s_k, s_k0_meta, thread, True)
                        self._mask(Int32(0), token_pos, key_pos, s_p, s_scale, thread, tiled_mma_qk, tiled_mma_pv,
                                   r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k, cs_p, cs_v, acc_o, softmax,
                                   is_first=True, wait_v=0, wait_next_k=-1, use_row_pos_reg=True, row_pos_reg=p_first,
                                   is_last=True, kv_head=kv_head, sinks=sinks,
                                   s_v_widen=s_v, s_v_meta=s_v0_meta, widen_v=True)
                else:
                    self._load_bf16(key_addr, kv_head, cache, s_k, s_v, buf=Int32(0), wait=False, split_kv=True)
                    if my_tiles > Int32(1):
                        self._load_bf16(key_addr, kv_head, cache, s_k1, s_v1, buf=Int32(1), wait=False, split_kv=True)
                        cute.arch.cp_async_wait_group(3)
                        cute.arch.sync_threads()
                        self._mask(Int32(0), token_pos, key_pos, s_p, s_scale, thread, tiled_mma_qk, tiled_mma_pv,
                                   r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k, cs_p, cs_v, acc_o, softmax,
                                   is_first=True, wait_v=2, wait_next_k=1, use_row_pos_reg=True, row_pos_reg=p_first)
                        self._mask(Int32(1), token_pos, key_pos, s_p, s_scale, thread, tiled_mma_qk, tiled_mma_pv,
                                   r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k1, cs_p, cs_v1, acc_o,
                                   softmax, is_first=False, wait_v=0, wait_next_k=-1, use_row_pos_reg=True,
                                   row_pos_reg=p_first, is_last=True, kv_head=kv_head, sinks=sinks)
                    else:
                        cute.arch.cp_async_wait_group(1)
                        cute.arch.sync_threads()
                        self._mask(Int32(0), token_pos, key_pos, s_p, s_scale, thread, tiled_mma_qk, tiled_mma_pv,
                                   r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k, cs_p, cs_v, acc_o, softmax,
                                   is_first=True, wait_v=0, wait_next_k=-1, use_row_pos_reg=True, row_pos_reg=p_first,
                                   is_last=True, kv_head=kv_head, sinks=sinks)
            else:
                if thread < Int32(self.tile_m):
                    s_scale[Int32(self.tile_m) + thread] = Float32(0.0)
                cute.arch.sync_threads()
        elif const_expr(self.smem_int_pipe):
            if my_tiles > Int32(0):
                if const_expr(self.int_uses_sq):
                    if thread < Int32(self.qk_warps * 32):
                        r_q_copy = c_q.retile(r_q)
                        for k in cutlass.range_constexpr(cute.size(cs_q.shape[2])):
                            cute.copy(c_q, cs_q[None, None, k], r_q_copy[None, None, k])
                self._resolve(split, Int32(0), lo, hi, cache, kv_step, page_table, table_base, seq_start,
                              step_first, ring_base, key_addr, key_pos, thread)
                cute.arch.sync_threads()
                self._stage_int_plane_async(
                    key_addr, Int32(0), kv_head, cache, s_k_raw, s_k0_meta, thread, True,
                    stage_tile=split, hi=hi, s_extra_meta=s_v0_meta if self.pipe_v_in_qk_warps else None,
                )
                cute.arch.cp_async_commit_group()
                if const_expr(self.pipe_v_in_qk_warps):
                    qk_threads: cutlass.Constexpr = self.qk_warps * 32
                    if thread >= Int32(qk_threads):
                        self._stage_int_plane_async(
                            key_addr, Int32(0), kv_head, cache, s_v_raw, s_v0_meta,
                            thread - Int32(qk_threads), False, stage_tile=split, hi=hi,
                            stage_threads=self.threads - qk_threads, stage_meta=False,
                        )
                        cute.arch.cp_async_commit_group()
                    if thread < Int32(qk_threads):
                        cute.arch.cp_async_wait_group(0)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    self._stage_int_plane_async(
                        key_addr, Int32(0), kv_head, cache, s_v_raw, s_v0_meta, thread, False,
                        stage_tile=split, hi=hi,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                cute.arch.sync_threads()
                self._widen_int_plane(
                    kv_head, s_k_raw, s_k, s_k0_meta, thread, True,
                    unaliased=self.int_k_unaliased,
                )
                self._tile_smem_int(split, split + row_splits, my_tiles > Int32(1), Int32(0), lo, hi, kv_head, cache,
                                    kv_step, page_table, table_base, seq_start, step_first, ring_base, token_pos,
                                    key_addr, key_pos, s_k, s_v, s_k_raw, s_v_raw, s_k0_meta, s_v0_meta, s_p,
                                    s_scale, thread, tiled_mma_qk, tiled_mma_pv, r_q, r_k, r_p, r_v, c_q, c_k,
                                    c_p, c_v, cs_q, cs_k, cs_p, cs_v, acc_o, softmax, is_first=True)
                for local in cutlass.range(my_tiles - Int32(1), unroll=1):
                    tile = split + (Int32(local) + Int32(1)) * row_splits
                    buf = (Int32(local) + Int32(1)) % Int32(2)
                    self._tile_smem_int(tile, tile + row_splits, Int32(local) + Int32(2) < my_tiles, buf, lo, hi,
                                        kv_head, cache, kv_step, page_table, table_base, seq_start, step_first,
                                        ring_base, token_pos, key_addr, key_pos, s_k, s_v, s_k_raw, s_v_raw,
                                        s_k0_meta, s_v0_meta, s_p, s_scale, thread, tiled_mma_qk, tiled_mma_pv,
                                        r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k, cs_p, cs_v, acc_o,
                                        softmax, is_first=False)
        else:
            if my_tiles > Int32(0):
                if const_expr(self.kv_fp8):
                    self._resolve(split, Int32(0), lo, hi, cache, kv_step, page_table, table_base, seq_start,
                                  step_first, ring_base, key_addr, key_pos, thread)
                    cute.arch.sync_threads()
                    self._load_raw(key_addr, Int32(0), kv_head, cache, raw, raw_s, thread)
                self._tile(split, split + row_splits, my_tiles > Int32(1), Int32(0), lo, hi, row0, kv_head, cache,
                           kv_step, page_table, table_base, seq_start,
                           step_first, ring_base, token_pos, key_addr, key_pos, s_k, s_v, s_p, s_scale, thread,
                           tiled_mma_qk, tiled_mma_pv, r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k,
                           cs_p, cs_v, acc_o, softmax, raw, raw_s, is_first=True)
                for local in cutlass.range(my_tiles - Int32(1), unroll=1):
                    tile = split + (Int32(local) + Int32(1)) * row_splits
                    buf = (Int32(local) + Int32(1)) % Int32(2)
                    if const_expr(not self.kv_fp8):
                        buf = Int32(0)
                    self._tile(tile, tile + row_splits, Int32(local) + Int32(2) < my_tiles, buf, lo, hi, row0,
                               kv_head, cache, kv_step, page_table, table_base, seq_start,
                               step_first, ring_base, token_pos, key_addr, key_pos, s_k, s_v, s_p, s_scale,
                               thread, tiled_mma_qk, tiled_mma_pv, r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v,
                               cs_q, cs_k, cs_p, cs_v, acc_o, softmax, raw, raw_s, is_first=False)

        # Final scale per M row (and LSE for split partials).
        if const_expr(not self.pipe2):
            if my_tiles > Int32(1):
                cute.arch.sync_threads()
            if thread < Int32(self.qk_warps * 32):
                coords = layout_utils.reshape_acc_to_mn(
                    tiled_mma_qk.get_slice(qk_thread).partition_C(
                        cute.make_identity_tensor((self.tile_m, self.tile_n))))
                if const_expr(self.direct and self.sink):
                    sink_vals = cute.make_rmem_tensor(sm_rows, Float32)
                    for m in cutlass.range_constexpr(sm_rows):
                        sink_head = kv_head * Int32(self.group) + coords[m, 0][0] % Int32(self.group)
                        sink_vals[m] = Float32(cute.make_tensor(sinks, cute.make_layout((self.heads,)))[sink_head])
                    scale = softmax.finalize(sink_val=sink_vals)
                else:
                    scale = softmax.finalize()
                if my_tiles <= Int32(0):
                    for m in cutlass.range_constexpr(sm_rows):
                        scale[m] = Float32(0.0)
                        softmax.row_sum[m] = -Float32.inf
                if coords[0, 0][1] == Int32(0):
                    for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                        m_row = coords[m, 0][0]
                        s_scale[m_row] = scale[m]
                        if const_expr(not self.direct):
                            lse_token = m_row // Int32(self.group)
                            if (lse_token < live) & (m_row < Int32(self.tokens * self.group)):
                                lse_head = kv_head * Int32(self.group) + m_row % Int32(self.group)
                                lse_t = cute.make_tensor(partial_lse, cute.make_layout((Int64(rows) * Int64(
                                    MAX_SPLITS * self.heads),)))
                                lse_t[((row0 + Int64(lse_token)) * Int64(splits) + Int64(split)) * Int64(self.heads)
                                      + Int64(lse_head)] = Float32(softmax.row_sum[m])
            cute.arch.sync_threads()

        o_mn = layout_utils.reshape_acc_to_mn(acc_o)
        o_coords = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.v_head))))
        o_rows: cutlass.Constexpr = 1 if self.use_m_row0_only else cute.size(o_mn.shape[0])
        if const_expr(rht_v_signs is not None):
            # Fuse inverse RHT_128 directly before BF16 store via dead s_k / s_v SMEM
            # (0 extra SMEM, 0 extra global scratch, single BF16 rounding).
            # Under per_row_splits, 1-split rows take this exact fused direct path (matching
            # direct=True bit for bit), while multi-split rows emit normalized FP32 partials
            # for _RhtRowSplitMerge128.
            write_direct_rht = True if const_expr(self.direct) else (row_splits == Int32(1))
            if write_direct_rht:
                half_rows: cutlass.Constexpr = self.tile_n // 2
                s_out_lo_addr = shared_ptr_to_u32(s_k.iterator)
                s_out_hi_addr = shared_ptr_to_u32(s_v.iterator)
                for m in cutlass.range_constexpr(o_rows):
                    o_row = o_coords[m, 0][0]
                    o_scale = Float32(s_scale[o_row])
                    o_token = o_row // Int32(self.group)
                    if (o_token < live) & (o_row < Int32(self.tokens * self.group)):
                        if const_expr(self.tile_m <= half_rows):
                            row_base_addr = s_out_lo_addr + o_row * Int32(self.v_head * 4)
                        else:
                            is_hi = o_row >= Int32(half_rows)
                            row_in_buf = cutlass.select_(is_hi, o_row - Int32(half_rows), o_row)
                            buf_base = cutlass.select_(is_hi, s_out_hi_addr, s_out_lo_addr)
                            row_base_addr = buf_base + row_in_buf * Int32(self.v_head * 4)
                        for n in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                            col = o_coords[m, n][1]
                            st_shared_f32(row_base_addr + col * Int32(4), Float32(o_mn[m, n]) * o_scale)
                cute.arch.sync_threads()
                warp_id = thread // Int32(32)
                lane = thread % Int32(32)
                signs_addr = Int64(rht_v_signs.toint())
                v_per: cutlass.Constexpr = self.v_head // 32
                o_t = cute.make_tensor(out, cute.make_layout((Int64(rows) * Int64(self.heads * self.v_head),)))
                for r_iter in cutlass.range_constexpr((self.tile_m + self.pv_warps - 1) // self.pv_warps):
                    m_row = warp_id + Int32(r_iter * self.pv_warps)
                    if m_row < Int32(self.tile_m):
                        o_token = m_row // Int32(self.group)
                        if (o_token < live) & (m_row < Int32(self.tokens * self.group)):
                            if const_expr(self.tile_m <= half_rows):
                                row_base_addr = s_out_lo_addr + m_row * Int32(self.v_head * 4)
                            else:
                                is_hi = m_row >= Int32(half_rows)
                                row_in_buf = cutlass.select_(is_hi, m_row - Int32(half_rows), m_row)
                                buf_base = cutlass.select_(is_hi, s_out_hi_addr, s_out_lo_addr)
                                row_base_addr = buf_base + row_in_buf * Int32(self.v_head * 4)
                            vals = cute.make_rmem_tensor((v_per,), Float32)
                            for j in cutlass.range_constexpr(v_per):
                                vals[j] = ld_shared_f32(row_base_addr + (lane + Int32(32 * j)) * Int32(4))
                            rht_bms_head_strided32(vals, signs_addr, lane, self.v_head, inverse=True)
                            o_head = Int64(kv_head * Int32(self.group) + m_row % Int32(self.group))
                            row = row0 + Int64(o_token)
                            out_base = (row * Int64(self.heads) + o_head) * Int64(self.v_head)
                            for j in cutlass.range_constexpr(v_per):
                                o_t[out_base + Int64(lane + Int32(32 * j))] = BFloat16(vals[j])
            else:
                po = cute.make_tensor(partial_out, cute.make_layout((Int64(rows) * Int64(
                    MAX_SPLITS * self.heads * self.v_head),)))
                for m in cutlass.range_constexpr(o_rows):
                    o_row = o_coords[m, 0][0]
                    o_scale = Float32(s_scale[o_row])
                    o_token = o_row // Int32(self.group)
                    if (o_token < live) & (o_row < Int32(self.tokens * self.group)):
                        o_head = Int64(kv_head * Int32(self.group) + o_row % Int32(self.group))
                        row = row0 + Int64(o_token)
                        for n in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                            dim = Int64(o_coords[m, n][1])
                            po[((row * Int64(splits) + Int64(split)) * Int64(self.heads) + o_head)
                               * Int64(self.v_head) + dim] = Float32(o_mn[m, n]) * o_scale
        else:
            for m in cutlass.range_constexpr(o_rows):
                o_row = o_coords[m, 0][0]
                o_scale = Float32(s_scale[Int32(self.tile_m) + o_row]) if const_expr(self.pipe2) \
                    else Float32(s_scale[o_row])
                o_token = o_row // Int32(self.group)
                if (o_token < live) & (o_row < Int32(self.tokens * self.group)):
                    o_head = Int64(kv_head * Int32(self.group) + o_row % Int32(self.group))
                    row = row0 + Int64(o_token)
                    for n in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                        dim = Int64(o_coords[m, n][1])
                        value = Float32(o_mn[m, n]) * o_scale
                        if const_expr(self.direct):
                            o_t = cute.make_tensor(out, cute.make_layout((Int64(rows) * Int64(self.heads * self.v_head),)))
                            o_t[(row * Int64(self.heads) + o_head) * Int64(self.v_head) + dim] = BFloat16(value)
                        elif const_expr(self.per_row_splits):
                            # A one-split row is final here (its merge CTAs exit); longer rows leave
                            # normalized FP32 partials for MimoRowSplitMerge.
                            if row_splits == Int32(1):
                                o_t = cute.make_tensor(
                                    out, cute.make_layout((Int64(rows) * Int64(self.heads * self.v_head),)))
                                o_t[(row * Int64(self.heads) + o_head) * Int64(self.v_head) + dim] = BFloat16(value)
                            else:
                                po = cute.make_tensor(partial_out, cute.make_layout((Int64(rows) * Int64(
                                    MAX_SPLITS * self.heads * self.v_head),)))
                                po[((row * Int64(splits) + Int64(split)) * Int64(self.heads) + o_head)
                                   * Int64(self.v_head) + dim] = value
                        else:
                            po = cute.make_tensor(partial_out, cute.make_layout((Int64(rows) * Int64(
                                MAX_SPLITS * self.heads * self.v_head),)))
                            po[((row * Int64(splits) + Int64(split)) * Int64(self.heads) + o_head) * Int64(self.v_head)
                               + dim] = value


class MimoKvWiden:
    """BF16 copy of one sequence's 8-bit full-attention records: key ``k < keys`` (paged at
    ``page_table[k / page_rows] * page_rows + k % page_rows``) to ``wide + k * R`` as
    ``bf16(q * scale)``, the values :class:`MimoGqaAttention` widens in shared memory. A
    prefill CTA re-reads every earlier key, so widening once per step and running the BF16
    attention over the copy costs one pass instead of one per CTA. ``keys_per_cta`` keys per
    CTA; each thread loads all its 8-byte pieces before widening any."""

    threads = 256

    def __init__(self, *, kv_heads: int, kv8: str, kv_group: int, page_rows: int = 64, head: int = 192,
                 v_head: int = 128, keys_per_cta: int = 8):
        if kv8 not in KV8_FORMATS:
            raise ValueError(f"kv8 is one of {KV8_FORMATS}")
        self.kv_heads, self.kv8, self.kv_group = int(kv_heads), kv8, int(kv_group)
        self.page_rows, self.head, self.v_head = int(page_rows), int(head), int(v_head)
        self.k_scales, self.v_scales = fp8_scale_counts(self.kv_group, self.head, self.v_head)
        self.record_bytes = fp8_record_bytes(self.kv_heads, self.kv_group, self.head, self.v_head)
        self.k_chunks = self.kv_heads * self.head // 8
        self.chunks = self.kv_heads * (self.head + self.v_head) // 8
        self.keys_per_cta = int(keys_per_cta)
        if page_rows % self.keys_per_cta:
            raise ValueError("keys_per_cta must divide page_rows")
        self.iters = _ceil(self.chunks * self.keys_per_cta, self.threads)

    @cute.jit
    def __call__(self, cache: cute.Pointer, page_table: cute.Pointer, wide: cute.Pointer, keys: Int32,
                 stream: cuda.CUstream):
        self.kernel(cache, page_table, wide, keys).launch(
            grid=((keys + Int32(self.keys_per_cta - 1)) // Int32(self.keys_per_cta), 1, 1),
            block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, cache: cute.Pointer, page_table: cute.Pointer, wide: cute.Pointer, keys: Int32):
        k0 = Int64(cute.arch.block_idx()[0]) * Int64(self.keys_per_cta)
        tidx = Int32(cute.arch.thread_idx()[0])
        # The CTA's keys share one page (keys_per_cta divides page_rows).
        page = Int64(cute.make_ptr(Int32, Int64(page_table.toint()) + (k0 // Int64(self.page_rows)) * Int64(4),
                                   cute.AddressSpace.gmem, assumed_align=4)[0])
        base = Int64(cache.toint()) + (page * Int64(self.page_rows) + k0 % Int64(self.page_rows)) \
            * Int64(self.record_bytes)
        wide_row = Int64(self.kv_heads * (self.head + self.v_head) * 2)
        k_group = self.head if self.kv_group == 0 else self.kv_group
        v_group = self.v_head if self.kv_group == 0 else self.kv_group
        widen = _e4m3x8_scaled_bf16 if self.kv8 == "e4m3" else _s8x8_scaled_bf16
        lo = cute.make_rmem_tensor(cute.make_layout((self.iters,)), Uint32)
        hi = cute.make_rmem_tensor(cute.make_layout((self.iters,)), Uint32)
        sc = cute.make_rmem_tensor(cute.make_layout((self.iters,)), Float32)
        for it in cutlass.range_constexpr(self.iters):
            linear = Int32(it * self.threads) + tidx
            key = linear // Int32(self.chunks)
            c = linear % Int32(self.chunks)
            live = (key < Int32(self.keys_per_cta)) & (k0 + Int64(key) < Int64(keys))
            src = base + Int64(key) * Int64(self.record_bytes)
            k_scales = src + Int64(self.kv_heads * (self.head + self.v_head))
            v_scales = k_scales + Int64(4 * self.kv_heads * self.k_scales)
            scale_at = Int64(0)
            if c < Int32(self.k_chunks):
                h = c // Int32(self.head // 8)
                d = (c % Int32(self.head // 8)) * Int32(8)
                scale_at = k_scales + Int64(4) * Int64(h * Int32(self.k_scales) + d // Int32(k_group))
            else:
                v = c - Int32(self.k_chunks)
                h = v // Int32(self.v_head // 8)
                d = (v % Int32(self.v_head // 8)) * Int32(8)
                scale_at = v_scales + Int64(4) * Int64(h * Int32(self.v_scales) + d // Int32(v_group))
            lo[it] = Uint32(0)
            hi[it] = Uint32(0)
            sc[it] = Float32(0.0)
            if live:
                a, b = ld_global_nc_v2_u32(src + Int64(c) * Int64(8))
                lo[it] = a
                hi[it] = b
                sc[it] = _ld_f32(scale_at)
        for it in cutlass.range_constexpr(self.iters):
            linear = Int32(it * self.threads) + tidx
            key = linear // Int32(self.chunks)
            c = linear % Int32(self.chunks)
            if (key < Int32(self.keys_per_cta)) & (k0 + Int64(key) < Int64(keys)):
                w0, w1, w2, w3 = widen(lo[it], hi[it], sc[it])
                st_global_v4_u32(Int64(wide.toint()) + (k0 + Int64(key)) * wide_row + Int64(c) * Int64(16),
                                 w0, w1, w2, w3)


class MimoSplitMerge:
    """Merge split partials: ``out = sum_s w_s o_s / (sum_s w_s + [exp(sink - M)])``
    with ``w_s = exp(lse_s - M)``, ``M`` the max over the splits (and the
    sink). With empty_rows_zero, an empty row produces zero without reading its
    partials. Uses a vectorized 32-thread warp merge for ``v_head == 256``."""

    def __init__(self, *, heads: int, v_head: int = 128, sink: bool = False,
                 empty_rows_zero: bool = False):
        self.heads, self.v_head, self.sink = int(heads), int(v_head), bool(sink)
        self.empty_rows_zero = bool(empty_rows_zero)

    @cute.jit
    def _launch(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, sinks: cute.Pointer,
                out: cute.Pointer, rows: Int32, splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if const_expr(self.v_head == 256):
            if (rows > Int32(0)) & (splits > Int32(0)):
                if const_expr(live_rows_ptr is None):
                    self.warp_kernel_d256(partial_out, partial_lse, sinks, out, splits).launch(
                        grid=(self.heads, rows, 1), block=(32, 1, 1), stream=stream
                    )
                else:
                    self.warp_kernel_d256(partial_out, partial_lse, sinks, out, splits, rows, live_rows_ptr).launch(
                        grid=(self.heads, rows, 1), block=(32, 1, 1), stream=stream
                    )
        else:
            if const_expr(live_rows_ptr is None):
                self.kernel(partial_out, partial_lse, sinks, out, splits).launch(
                    grid=(self.heads, rows, 1), block=(self.v_head, 1, 1), stream=stream)
            else:
                if rows > Int32(0):
                    self.kernel(partial_out, partial_lse, sinks, out, splits, rows, live_rows_ptr).launch(
                        grid=(self.heads, rows, 1), block=(self.v_head, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, sinks: cute.Pointer,
                 out: cute.Pointer, rows: Int32, splits: Int32, stream: cuda.CUstream):
        self._launch(partial_out, partial_lse, sinks, out, rows, splits, stream)

    @cute.kernel
    def warp_kernel_d256(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, sinks: cute.Pointer,
                         out: cute.Pointer, splits: Int32,
                         rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        """One-warp-per-(head, row) split-K merge for ``v_head == 256``."""
        head_i, row_i, _ = cute.arch.block_idx()
        if const_expr(live_rows_ptr is not None):
            if Int64(row_i) >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        head, row = Int64(head_i), Int64(row_i)
        lse_ptr = Int64(partial_lse.toint())
        po_ptr = Int64(partial_out.toint())
        dim_base = Int64(lane * Int32(8))
        out_base = Int64(out.toint()) + ((row * Int64(self.heads) + head) * Int64(256) + dim_base) * Int64(2)

        lse_base = row * Int64(splits) * Int64(self.heads) + head
        lse_step = Int64(self.heads) * Int64(4)
        top = Float32(-Float32.inf)
        sink = Float32(0.0)
        if const_expr(self.sink):
            sink = Float32(cute.make_tensor(sinks, cute.make_layout((self.heads,)))[head])
            top = sink

        for p in cutlass.range((splits + Int32(31)) // Int32(32), unroll=1):
            s = p * Int32(32) + lane
            if s < splits:
                v = ld_global_nc_f32(lse_ptr + lse_base * Int64(4) + Int64(s) * lse_step)
                if v > top:
                    top = v
        for off in cutlass.range_constexpr(5):
            other = Float32(cute.arch.shuffle_sync_bfly(top, offset=1 << off))
            if other > top:
                top = other

        total = Float32(0.0)
        if const_expr(self.sink):
            total = cute.math.exp2((sink - top) * Float32(LOG2_E), fastmath=False)
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for p in cutlass.range((splits + Int32(31)) // Int32(32), unroll=1):
            s_lane = p * Int32(32) + lane
            w_lane = Float32(0.0)
            if s_lane < splits:
                v = ld_global_nc_f32(lse_ptr + lse_base * Int64(4) + Int64(s_lane) * lse_step)
                if v > -Float32.inf:
                    w_lane = cute.math.exp2((v - top) * Float32(LOG2_E), fastmath=False)
            w_sum = w_lane
            for off in cutlass.range_constexpr(5):
                w_sum = w_sum + Float32(cute.arch.shuffle_sync_bfly(w_sum, offset=1 << off))
            total = total + w_sum
            valid_in_pass = splits - p * Int32(32)
            if valid_in_pass > Int32(32):
                valid_in_pass = Int32(32)
            for s_off in cutlass.range(valid_in_pass, unroll=1):
                w = shfl_idx_f32(w_lane, s_off)
                if w > Float32(0.0):
                    s_cur = Int64(p * Int32(32) + s_off)
                    src = po_ptr + (((row * Int64(splits) + s_cur) * Int64(self.heads) + head) * Int64(256) + dim_base) * Int64(4)
                    u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
                    u4, u5, u6, u7 = ld_global_nc_v4_u32(src + Int64(16))
                    a0 = a0 + w * u32_as_f32(u0)
                    a1 = a1 + w * u32_as_f32(u1)
                    a2 = a2 + w * u32_as_f32(u2)
                    a3 = a3 + w * u32_as_f32(u3)
                    a4 = a4 + w * u32_as_f32(u4)
                    a5 = a5 + w * u32_as_f32(u5)
                    a6 = a6 + w * u32_as_f32(u6)
                    a7 = a7 + w * u32_as_f32(u7)

        if const_expr(self.empty_rows_zero):
            inv = cutlass.select_(total > Float32(0.0), rcp_approx_ftz_f32(total), Float32(0.0))
        else:
            inv = Float32(1.0) / total
        st_global_v4_u32(
            out_base,
            pack_f32x2_to_bfloat2(a0 * inv, a1 * inv),
            pack_f32x2_to_bfloat2(a2 * inv, a3 * inv),
            pack_f32x2_to_bfloat2(a4 * inv, a5 * inv),
            pack_f32x2_to_bfloat2(a6 * inv, a7 * inv),
        )

    @cute.kernel
    def kernel(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, sinks: cute.Pointer,
               out: cute.Pointer, splits: Int32,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        head_i, row_i, _ = cute.arch.block_idx()
        if const_expr(live_rows_ptr is not None):
            if Int64(row_i) >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        dim = Int64(cute.arch.thread_idx()[0])
        head, row = Int64(head_i), Int64(row_i)
        lse = cute.make_tensor(partial_lse, cute.make_layout((Int64(1) << Int64(40),)))
        po = cute.make_tensor(partial_out, cute.make_layout((Int64(1) << Int64(40),)))
        top = Float32(-Float32.inf)
        sink = Float32(0.0)
        if const_expr(self.sink):
            sink = Float32(cute.make_tensor(sinks, cute.make_layout((self.heads,)))[head])
            top = sink
        for s in cutlass.range(splits, unroll=1):
            value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
            if value > top:
                top = value
        total = Float32(0.0)
        acc = Float32(0.0)
        for s in cutlass.range(splits, unroll=1):
            value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
            if value > -Float32.inf:
                w = cute.math.exp2((value - top) * Float32(LOG2_E), fastmath=False)
                total = total + w
                acc = acc + w * Float32(po[((row * Int64(splits) + Int64(s)) * Int64(self.heads) + head)
                                           * Int64(self.v_head) + dim])
        if const_expr(self.sink):
            total = total + cute.math.exp2((sink - top) * Float32(LOG2_E), fastmath=False)
        o = cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(40),)))
        if const_expr(self.empty_rows_zero):
            result = Float32(0.0)
            if total > Float32(0.0):
                result = acc / total
            o[(row * Int64(self.heads) + head) * Int64(self.v_head) + dim] = BFloat16(result)
        else:
            o[(row * Int64(self.heads) + head) * Int64(self.v_head) + dim] = BFloat16(acc / total)


class _RhtMimoSplitMerge128:
    """MiMo full-attention ordered split merge with fused register-block inverse RHT_128 before BF16."""

    def __init__(self, *, heads: int):
        self.heads = int(heads)

    @cute.jit
    def _launch(self, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                out: cute.Pointer, v_signs: cute.Pointer,
                rows: Int32, splits: Int32, stream: cuda.CUstream):
        if (rows > Int32(0)) & (splits > Int32(0)):
            self.kernel(partial_out, partial_lse, out, v_signs, splits).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(self, partial_out: cute.Pointer, partial_lse: cute.Pointer,
               out: cute.Pointer, v_signs: cute.Pointer, splits: Int32):
        row_i, head_i, _ = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        head, row = Int64(head_i), Int64(row_i)
        lse = cute.make_tensor(partial_lse, cute.make_layout((Int64(1) << Int64(40),)))
        po = cute.make_tensor(partial_out, cute.make_layout((Int64(1) << Int64(40),)))
        o = cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(40),)))
        top = Float32(-Float32.inf)
        for s in cutlass.range(splits, unroll=1):
            value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
            if value > top:
                top = value
        total = Float32(0.0)
        acc = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            acc[j] = Float32(0.0)
        for s in cutlass.range(splits, unroll=1):
            base = (row * Int64(splits) + Int64(s)) * Int64(self.heads) + head
            value = Float32(lse[base])
            if value > -Float32.inf:
                w = cute.math.exp2((value - top) * Float32(LOG2_E), fastmath=False)
                total = total + w
                for j in cutlass.range_constexpr(4):
                    acc[j] = acc[j] + w * Float32(po[base * Int64(128) + Int64(32 * j) + Int64(lane)])
        for j in cutlass.range_constexpr(4):
            result = Float32(0.0)
            if total > Float32(0.0):
                result = acc[j] / total
            acc[j] = result
        rht_bms_head_strided32(acc, Int64(v_signs.toint()), lane, 128, inverse=True)
        out_base = (row * Int64(self.heads) + head) * Int64(128)
        for j in cutlass.range_constexpr(4):
            o[out_base + Int64(32 * j) + Int64(lane)] = BFloat16(acc[j])


class MimoRowSplitMerge:
    """Merge of a per-row split program (:class:`MimoGqaAttention` ``per_row_splits``).

    Each row derives its split count with :func:`row_split_count`, exactly as
    its attention CTAs did. A one-split row was written by the attention CTA
    and exits here; a longer row is ``out = sum_s w_s o_s / sum_s w_s`` with
    ``w_s = exp(lse_s - M)``, ``M`` the max over its splits, summed in split
    order. Uses a vectorized 32-thread warp merge for ``v_head`` in
    ``(64, 128, 256)``.
    """

    MAX_LIVE_MERGE_CTAS = 2048

    def __init__(self, *, heads: int, v_head: int, split_chunk: int, split_cap: int, window: int = 0):
        self.heads, self.v_head = int(heads), int(v_head)
        self.split_chunk, self.split_cap, self.window = int(split_chunk), int(split_cap), int(window)
        if self.split_chunk <= 0:
            raise ValueError("split_chunk must be positive")
        if not 1 <= self.split_cap <= MAX_SPLITS:
            raise ValueError(f"split_cap must be in 1..{MAX_SPLITS}")

    def key(self) -> tuple:
        return ("mimo_row_split_merge_v4", self.heads, self.v_head, self.split_chunk, self.split_cap, self.window)

    @cute.jit
    def _launch(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, positions: cute.Pointer,
                out: cute.Pointer, rows: Int32, depth: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if (rows > Int32(0)) & (depth > Int32(0)):
            if const_expr(self.v_head in (64, 128, 256)):
                if const_expr(live_rows_ptr is None):
                    self.warp_kernel(partial_out, partial_lse, positions, out, rows, depth).launch(
                        grid=(self.heads, rows, 1), block=(32, 1, 1), stream=stream)
                else:
                    grid_x = Int32(min(Int64(self.heads) * Int64(rows), Int64(self.MAX_LIVE_MERGE_CTAS)))
                    self.warp_kernel(partial_out, partial_lse, positions, out, rows, depth, live_rows_ptr).launch(
                        grid=(grid_x, 1, 1), block=(32, 1, 1), stream=stream)
            else:
                if const_expr(live_rows_ptr is None):
                    self.kernel(partial_out, partial_lse, positions, out, rows, depth).launch(
                        grid=(self.heads, rows, 1), block=(self.v_head, 1, 1), stream=stream)
                else:
                    grid_x = Int32(min(Int64(self.heads) * Int64(rows), Int64(self.MAX_LIVE_MERGE_CTAS)))
                    self.kernel(partial_out, partial_lse, positions, out, rows, depth, live_rows_ptr).launch(
                        grid=(grid_x, 1, 1), block=(self.v_head, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, positions: cute.Pointer,
                 out: cute.Pointer, rows: Int32, depth: Int32, stream: cuda.CUstream):
        self._launch(partial_out, partial_lse, positions, out, rows, depth, stream)

    @cute.kernel
    def warp_kernel(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, positions: cute.Pointer,
                    out: cute.Pointer, rows: Int32, depth: Int32,
                    live_rows_ptr: cute.Pointer | None = None):
        """One-warp-per-(head, row) per-row split-K merge kernel."""
        splits = Int32(self.split_cap)
        if const_expr(live_rows_ptr is None):
            head_i, row_i, _ = cute.arch.block_idx()
            lane = Int32(cute.arch.thread_idx()[0])
            head, row = Int64(head_i), Int64(row_i)
            pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
            row_splits = row_split_count(Int64(pos_t[row]), splits, self.split_chunk, self.window)
            if row_splits > Int32(1):
                lse_ptr = Int64(partial_lse.toint())
                po_ptr = Int64(partial_out.toint())
                dims_per_lane: cutlass.Constexpr = self.v_head // 32
                dim_base = Int64(lane * Int32(dims_per_lane))
                out_base = Int64(out.toint()) + ((row * Int64(self.heads) + head) * Int64(self.v_head) + dim_base) * Int64(2)

                total = Float32(0.0)
                acc = cute.make_rmem_tensor(cute.make_layout((dims_per_lane,)), Float32)
                acc.fill(0.0)
                too_shallow = row_splits > depth
                # A missing split has no LSE or output in scratch. All lanes take
                # this row-uniform branch before loading any partial.
                if row_splits <= depth:
                    lse_base = row * Int64(splits) * Int64(self.heads) + head
                    lse_step = Int64(self.heads) * Int64(4)
                    top = Float32(-Float32.inf)
                    for p in cutlass.range((row_splits + Int32(31)) // Int32(32), unroll=1):
                        s = p * Int32(32) + lane
                        if s < row_splits:
                            v = ld_global_nc_f32(lse_ptr + lse_base * Int64(4) + Int64(s) * lse_step)
                            if v > top:
                                top = v
                    for off in cutlass.range_constexpr(5):
                        other = Float32(cute.arch.shuffle_sync_bfly(top, offset=1 << off))
                        if other > top:
                            top = other

                    for p in cutlass.range((row_splits + Int32(31)) // Int32(32), unroll=1):
                        s_lane = p * Int32(32) + lane
                        w_lane = Float32(0.0)
                        if s_lane < row_splits:
                            v = ld_global_nc_f32(lse_ptr + lse_base * Int64(4) + Int64(s_lane) * lse_step)
                            if v > -Float32.inf:
                                w_lane = cute.math.exp2((v - top) * Float32(LOG2_E), fastmath=False)
                        w_sum = w_lane
                        for off in cutlass.range_constexpr(5):
                            w_sum = w_sum + Float32(cute.arch.shuffle_sync_bfly(w_sum, offset=1 << off))
                        total = total + w_sum
                        valid_in_pass = row_splits - p * Int32(32)
                        if valid_in_pass > Int32(32):
                            valid_in_pass = Int32(32)
                        for s_off in cutlass.range(valid_in_pass, unroll=1):
                            w = shfl_idx_f32(w_lane, s_off)
                            if w > Float32(0.0):
                                s_cur = Int64(p * Int32(32) + s_off)
                                src = po_ptr + (((row * Int64(splits) + s_cur) * Int64(self.heads) + head) * Int64(self.v_head) + dim_base) * Int64(4)
                                if const_expr(dims_per_lane == 2):
                                    u0, u1 = ld_global_nc_v2_u32(src)
                                    acc[0] = acc[0] + w * u32_as_f32(u0)
                                    acc[1] = acc[1] + w * u32_as_f32(u1)
                                elif const_expr(dims_per_lane == 4):
                                    u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
                                    acc[0] = acc[0] + w * u32_as_f32(u0)
                                    acc[1] = acc[1] + w * u32_as_f32(u1)
                                    acc[2] = acc[2] + w * u32_as_f32(u2)
                                    acc[3] = acc[3] + w * u32_as_f32(u3)
                                else:
                                    u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
                                    u4, u5, u6, u7 = ld_global_nc_v4_u32(src + Int64(16))
                                    acc[0] = acc[0] + w * u32_as_f32(u0)
                                    acc[1] = acc[1] + w * u32_as_f32(u1)
                                    acc[2] = acc[2] + w * u32_as_f32(u2)
                                    acc[3] = acc[3] + w * u32_as_f32(u3)
                                    acc[4] = acc[4] + w * u32_as_f32(u4)
                                    acc[5] = acc[5] + w * u32_as_f32(u5)
                                    acc[6] = acc[6] + w * u32_as_f32(u6)
                                    acc[7] = acc[7] + w * u32_as_f32(u7)

                inv = Float32(0.0)
                if total > Float32(0.0):
                    inv = Float32(1.0) / total
                nan_f = Float32(float("nan"))
                if const_expr(dims_per_lane == 2):
                    r0 = cutlass.select_(too_shallow, nan_f, acc[0] * inv)
                    r1 = cutlass.select_(too_shallow, nan_f, acc[1] * inv)
                    st_global_u32(out_base, pack_f32x2_to_bfloat2(r0, r1))
                elif const_expr(dims_per_lane == 4):
                    r0 = cutlass.select_(too_shallow, nan_f, acc[0] * inv)
                    r1 = cutlass.select_(too_shallow, nan_f, acc[1] * inv)
                    r2 = cutlass.select_(too_shallow, nan_f, acc[2] * inv)
                    r3 = cutlass.select_(too_shallow, nan_f, acc[3] * inv)
                    st_global_v2_u32(
                        out_base,
                        pack_f32x2_to_bfloat2(r0, r1),
                        pack_f32x2_to_bfloat2(r2, r3),
                    )
                else:
                    r0 = cutlass.select_(too_shallow, nan_f, acc[0] * inv)
                    r1 = cutlass.select_(too_shallow, nan_f, acc[1] * inv)
                    r2 = cutlass.select_(too_shallow, nan_f, acc[2] * inv)
                    r3 = cutlass.select_(too_shallow, nan_f, acc[3] * inv)
                    r4 = cutlass.select_(too_shallow, nan_f, acc[4] * inv)
                    r5 = cutlass.select_(too_shallow, nan_f, acc[5] * inv)
                    r6 = cutlass.select_(too_shallow, nan_f, acc[6] * inv)
                    r7 = cutlass.select_(too_shallow, nan_f, acc[7] * inv)
                    st_global_v4_u32(
                        out_base,
                        pack_f32x2_to_bfloat2(r0, r1),
                        pack_f32x2_to_bfloat2(r2, r3),
                        pack_f32x2_to_bfloat2(r4, r5),
                        pack_f32x2_to_bfloat2(r6, r7),
                    )
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_work = Int64(live) * Int64(self.heads)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_work:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            lane = Int32(cute.arch.thread_idx()[0])
            pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
            lse_ptr = Int64(partial_lse.toint())
            po_ptr = Int64(partial_out.toint())
            out_ptr = Int64(out.toint())
            dims_per_lane: cutlass.Constexpr = self.v_head // 32
            dim_base = Int64(lane * Int32(dims_per_lane))
            acc = cute.make_rmem_tensor(cute.make_layout((dims_per_lane,)), Float32)
            work_idx = bid
            while work_idx < active_work:
                row = work_idx // Int64(self.heads)
                head = work_idx - row * Int64(self.heads)
                row_splits = row_split_count(Int64(pos_t[row]), splits, self.split_chunk, self.window)
                if row_splits > Int32(1):
                    out_base = out_ptr + ((row * Int64(self.heads) + head) * Int64(self.v_head) + dim_base) * Int64(2)
                    total = Float32(0.0)
                    acc.fill(0.0)
                    too_shallow = row_splits > depth
                    if row_splits <= depth:
                        lse_base = row * Int64(splits) * Int64(self.heads) + head
                        lse_step = Int64(self.heads) * Int64(4)
                        top = Float32(-Float32.inf)
                        for p in cutlass.range((row_splits + Int32(31)) // Int32(32), unroll=1):
                            s = p * Int32(32) + lane
                            if s < row_splits:
                                v = ld_global_nc_f32(lse_ptr + lse_base * Int64(4) + Int64(s) * lse_step)
                                if v > top:
                                    top = v
                        for off in cutlass.range_constexpr(5):
                            other = Float32(cute.arch.shuffle_sync_bfly(top, offset=1 << off))
                            if other > top:
                                top = other

                        for p in cutlass.range((row_splits + Int32(31)) // Int32(32), unroll=1):
                            s_lane = p * Int32(32) + lane
                            w_lane = Float32(0.0)
                            if s_lane < row_splits:
                                v = ld_global_nc_f32(lse_ptr + lse_base * Int64(4) + Int64(s_lane) * lse_step)
                                if v > -Float32.inf:
                                    w_lane = cute.math.exp2((v - top) * Float32(LOG2_E), fastmath=False)
                            w_sum = w_lane
                            for off in cutlass.range_constexpr(5):
                                w_sum = w_sum + Float32(cute.arch.shuffle_sync_bfly(w_sum, offset=1 << off))
                            total = total + w_sum
                            valid_in_pass = row_splits - p * Int32(32)
                            if valid_in_pass > Int32(32):
                                valid_in_pass = Int32(32)
                            for s_off in cutlass.range(valid_in_pass, unroll=1):
                                w = shfl_idx_f32(w_lane, s_off)
                                if w > Float32(0.0):
                                    s_cur = Int64(p * Int32(32) + s_off)
                                    src = po_ptr + (((row * Int64(splits) + s_cur) * Int64(self.heads) + head) * Int64(self.v_head) + dim_base) * Int64(4)
                                    if const_expr(dims_per_lane == 2):
                                        u0, u1 = ld_global_nc_v2_u32(src)
                                        acc[0] = acc[0] + w * u32_as_f32(u0)
                                        acc[1] = acc[1] + w * u32_as_f32(u1)
                                    elif const_expr(dims_per_lane == 4):
                                        u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
                                        acc[0] = acc[0] + w * u32_as_f32(u0)
                                        acc[1] = acc[1] + w * u32_as_f32(u1)
                                        acc[2] = acc[2] + w * u32_as_f32(u2)
                                        acc[3] = acc[3] + w * u32_as_f32(u3)
                                    else:
                                        u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
                                        u4, u5, u6, u7 = ld_global_nc_v4_u32(src + Int64(16))
                                        acc[0] = acc[0] + w * u32_as_f32(u0)
                                        acc[1] = acc[1] + w * u32_as_f32(u1)
                                        acc[2] = acc[2] + w * u32_as_f32(u2)
                                        acc[3] = acc[3] + w * u32_as_f32(u3)
                                        acc[4] = acc[4] + w * u32_as_f32(u4)
                                        acc[5] = acc[5] + w * u32_as_f32(u5)
                                        acc[6] = acc[6] + w * u32_as_f32(u6)
                                        acc[7] = acc[7] + w * u32_as_f32(u7)

                    inv = Float32(0.0)
                    if total > Float32(0.0):
                        inv = Float32(1.0) / total
                    nan_f = Float32(float("nan"))
                    if const_expr(dims_per_lane == 2):
                        r0 = cutlass.select_(too_shallow, nan_f, acc[0] * inv)
                        r1 = cutlass.select_(too_shallow, nan_f, acc[1] * inv)
                        st_global_u32(out_base, pack_f32x2_to_bfloat2(r0, r1))
                    elif const_expr(dims_per_lane == 4):
                        r0 = cutlass.select_(too_shallow, nan_f, acc[0] * inv)
                        r1 = cutlass.select_(too_shallow, nan_f, acc[1] * inv)
                        r2 = cutlass.select_(too_shallow, nan_f, acc[2] * inv)
                        r3 = cutlass.select_(too_shallow, nan_f, acc[3] * inv)
                        st_global_v2_u32(
                            out_base,
                            pack_f32x2_to_bfloat2(r0, r1),
                            pack_f32x2_to_bfloat2(r2, r3),
                        )
                    else:
                        r0 = cutlass.select_(too_shallow, nan_f, acc[0] * inv)
                        r1 = cutlass.select_(too_shallow, nan_f, acc[1] * inv)
                        r2 = cutlass.select_(too_shallow, nan_f, acc[2] * inv)
                        r3 = cutlass.select_(too_shallow, nan_f, acc[3] * inv)
                        r4 = cutlass.select_(too_shallow, nan_f, acc[4] * inv)
                        r5 = cutlass.select_(too_shallow, nan_f, acc[5] * inv)
                        r6 = cutlass.select_(too_shallow, nan_f, acc[6] * inv)
                        r7 = cutlass.select_(too_shallow, nan_f, acc[7] * inv)
                        st_global_v4_u32(
                            out_base,
                            pack_f32x2_to_bfloat2(r0, r1),
                            pack_f32x2_to_bfloat2(r2, r3),
                            pack_f32x2_to_bfloat2(r4, r5),
                            pack_f32x2_to_bfloat2(r6, r7),
                        )
                work_idx += stride

    @cute.kernel
    def kernel(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, positions: cute.Pointer,
               out: cute.Pointer, rows: Int32, depth: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        splits = Int32(self.split_cap)
        if const_expr(live_rows_ptr is None):
            head_i, row_i, _ = cute.arch.block_idx()
            dim = Int64(cute.arch.thread_idx()[0])
            head, row = Int64(head_i), Int64(row_i)
            pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
            row_splits = row_split_count(Int64(pos_t[row]), splits, self.split_chunk, self.window)
            if row_splits > Int32(1):
                result = Float32(float("nan"))
                if row_splits <= depth:
                    lse = cute.make_tensor(partial_lse, cute.make_layout((Int64(1) << Int64(40),)))
                    po = cute.make_tensor(partial_out, cute.make_layout((Int64(1) << Int64(40),)))
                    top = Float32(-Float32.inf)
                    for s in cutlass.range(row_splits, unroll=1):
                        value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
                        if value > top:
                            top = value
                    total = Float32(0.0)
                    acc = Float32(0.0)
                    for s in cutlass.range(row_splits, unroll=1):
                        value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
                        if value > -Float32.inf:
                            w = cute.math.exp2((value - top) * Float32(LOG2_E), fastmath=False)
                            total = total + w
                            acc = acc + w * Float32(po[((row * Int64(splits) + Int64(s)) * Int64(self.heads) + head)
                                                       * Int64(self.v_head) + dim])
                    result = Float32(0.0)
                    if total > Float32(0.0):
                        result = acc / total
                o = cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(40),)))
                o[(row * Int64(self.heads) + head) * Int64(self.v_head) + dim] = BFloat16(result)
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_work = Int64(live) * Int64(self.heads)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_work:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            dim = Int64(cute.arch.thread_idx()[0])
            pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
            lse = cute.make_tensor(partial_lse, cute.make_layout((Int64(1) << Int64(40),)))
            po = cute.make_tensor(partial_out, cute.make_layout((Int64(1) << Int64(40),)))
            o = cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(40),)))
            work_idx = bid
            while work_idx < active_work:
                row = work_idx // Int64(self.heads)
                head = work_idx - row * Int64(self.heads)
                row_splits = row_split_count(Int64(pos_t[row]), splits, self.split_chunk, self.window)
                if row_splits > Int32(1):
                    result = Float32(float("nan"))
                    if row_splits <= depth:
                        top = Float32(-Float32.inf)
                        for s in cutlass.range(row_splits, unroll=1):
                            value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
                            if value > top:
                                top = value
                        total = Float32(0.0)
                        acc = Float32(0.0)
                        for s in cutlass.range(row_splits, unroll=1):
                            value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
                            if value > -Float32.inf:
                                w = cute.math.exp2((value - top) * Float32(LOG2_E), fastmath=False)
                                total = total + w
                                acc = acc + w * Float32(po[((row * Int64(splits) + Int64(s)) * Int64(self.heads) + head)
                                                           * Int64(self.v_head) + dim])
                        result = Float32(0.0)
                        if total > Float32(0.0):
                            result = acc / total
                    o[(row * Int64(self.heads) + head) * Int64(self.v_head) + dim] = BFloat16(result)
                work_idx += stride


class _RhtRowSplitMerge128:
    """Per-row split-K merge for D128 with fused register-block inverse RHT_128 before BF16.

    One-split rows were already finalized with fused inverse RHT_128 in
    :class:`MimoGqaAttention` and exit here; longer rows reduce in exact split
    order, normalize in FP32, apply ``rht_bms_head_strided32(..., inverse=True)``
    in strided32 layout, and store BF16 once (failing loud with ``NaN`` when
    ``row_splits > depth``).
    """

    MAX_LIVE_MERGE_CTAS = 2048

    def __init__(self, *, heads: int, split_chunk: int, split_cap: int, window: int = 0):
        self.heads = int(heads)
        self.split_chunk, self.split_cap, self.window = int(split_chunk), int(split_cap), int(window)
        if self.split_chunk <= 0:
            raise ValueError("split_chunk must be positive")
        if not 1 <= self.split_cap <= MAX_SPLITS:
            raise ValueError(f"split_cap must be in 1..{MAX_SPLITS}")

    def key(self) -> tuple:
        return ("rht_row_split_merge_128_v1", self.heads, self.split_chunk, self.split_cap, self.window)

    @cute.jit
    def _launch(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, positions: cute.Pointer,
                out: cute.Pointer, v_signs: cute.Pointer, rows: Int32, depth: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if (rows > Int32(0)) & (depth > Int32(0)):
            if const_expr(live_rows_ptr is None):
                self.kernel(partial_out, partial_lse, positions, out, v_signs, rows, depth).launch(
                    grid=(self.heads, rows, 1), block=(32, 1, 1), stream=stream
                )
            else:
                grid_x = Int32(min(Int64(self.heads) * Int64(rows), Int64(self.MAX_LIVE_MERGE_CTAS)))
                self.kernel(
                    partial_out, partial_lse, positions, out, v_signs, rows, depth, live_rows_ptr
                ).launch(grid=(grid_x, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def _merge_head(self, lse_ptr: Int64, po_ptr: Int64, out_t: cute.Tensor, signs_addr: Int64,
                    row: Int64, head: Int64, row_splits: Int32, depth: Int32, lane: Int32):
        splits = Int32(self.split_cap)
        acc = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            acc[j] = Float32(0.0)
        too_shallow = row_splits > depth
        total = Float32(0.0)
        if row_splits <= depth:
            lse_base = row * Int64(splits) * Int64(self.heads) + head
            lse_step = Int64(self.heads) * Int64(4)
            top = Float32(-Float32.inf)
            for p in cutlass.range((row_splits + Int32(31)) // Int32(32), unroll=1):
                s = p * Int32(32) + lane
                if s < row_splits:
                    v = ld_global_nc_f32(lse_ptr + lse_base * Int64(4) + Int64(s) * lse_step)
                    if v > top:
                        top = v
            for off in cutlass.range_constexpr(5):
                other = Float32(cute.arch.shuffle_sync_bfly(top, offset=1 << off))
                if other > top:
                    top = other
            for p in cutlass.range((row_splits + Int32(31)) // Int32(32), unroll=1):
                s_lane = p * Int32(32) + lane
                w_lane = Float32(0.0)
                if s_lane < row_splits:
                    v = ld_global_nc_f32(lse_ptr + lse_base * Int64(4) + Int64(s_lane) * lse_step)
                    if v > -Float32.inf:
                        w_lane = cute.math.exp2((v - top) * Float32(LOG2_E), fastmath=False)
                w_sum = w_lane
                for off in cutlass.range_constexpr(5):
                    w_sum = w_sum + Float32(cute.arch.shuffle_sync_bfly(w_sum, offset=1 << off))
                total = total + w_sum
                valid_in_pass = row_splits - p * Int32(32)
                if valid_in_pass > Int32(32):
                    valid_in_pass = Int32(32)
                for s_off in cutlass.range(valid_in_pass, unroll=1):
                    w = shfl_idx_f32(w_lane, s_off)
                    if w > Float32(0.0):
                        s_cur = Int64(p * Int32(32) + s_off)
                        src = po_ptr + (((row * Int64(splits) + s_cur) * Int64(self.heads) + head) * Int64(128)) * Int64(4)
                        for j in cutlass.range_constexpr(4):
                            val = ld_global_nc_f32(src + Int64(32 * j + lane) * Int64(4))
                            acc[j] = acc[j] + w * val
            inv = Float32(0.0)
            if total > Float32(0.0):
                inv = Float32(1.0) / total
            for j in cutlass.range_constexpr(4):
                acc[j] = acc[j] * inv
            rht_bms_head_strided32(acc, signs_addr, lane, 128, inverse=True)
        out_base = (row * Int64(self.heads) + head) * Int64(128)
        nan_f = Float32(float("nan"))
        for j in cutlass.range_constexpr(4):
            res = cutlass.select_(too_shallow, nan_f, acc[j])
            out_t[out_base + Int64(32 * j) + Int64(lane)] = BFloat16(res)

    @cute.kernel
    def kernel(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, positions: cute.Pointer,
               out: cute.Pointer, v_signs: cute.Pointer, rows: Int32, depth: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        splits = Int32(self.split_cap)
        lane = Int32(cute.arch.thread_idx()[0])
        pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
        lse_ptr = Int64(partial_lse.toint())
        po_ptr = Int64(partial_out.toint())
        out_t = cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(40),)))
        signs_addr = Int64(v_signs.toint())
        if const_expr(live_rows_ptr is None):
            head_i, row_i, _ = cute.arch.block_idx()
            head, row = Int64(head_i), Int64(row_i)
            row_splits = row_split_count(Int64(pos_t[row]), splits, self.split_chunk, self.window)
            if row_splits > Int32(1):
                self._merge_head(lse_ptr, po_ptr, out_t, signs_addr, row, head, row_splits, depth, lane)
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_work = Int64(live) * Int64(self.heads)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_work:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            work_idx = bid
            while work_idx < active_work:
                row = work_idx // Int64(self.heads)
                head = work_idx - row * Int64(self.heads)
                row_splits = row_split_count(Int64(pos_t[row]), splits, self.split_chunk, self.window)
                if row_splits > Int32(1):
                    self._merge_head(lse_ptr, po_ptr, out_t, signs_addr, row, head, row_splits, depth, lane)
                work_idx += stride


class MimoRingCommit:
    """Copy each row's step record into its sequence's ring (``ring_slots[row]``)
    unless a later row of the same step (``seq_first`` equal) lands on the
    same slot (``row + ring_rows``). One CTA per row, 16-byte vectors."""

    threads = 128

    def __init__(self, *, record: int, ring_rows: int, record_bytes: int | None = None):
        self.record, self.ring_rows = int(record), int(ring_rows)
        self.record_bytes = self.record * 2 if record_bytes is None else int(record_bytes)
        if self.record_bytes % 16:
            raise ValueError("records must be whole 16-byte vectors")
        self.vectors = self.record_bytes // 16

    @cute.jit
    def _launch(self, kv_step: cute.Pointer, ring: cute.Pointer, ring_slots: cute.Pointer,
                seq_first: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if const_expr(live_rows_ptr is None):
            self.kernel(kv_step, ring, ring_slots, seq_first, rows).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(kv_step, ring, ring_slots, seq_first, rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, kv_step: cute.Pointer, ring: cute.Pointer, ring_slots: cute.Pointer,
                 seq_first: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(kv_step, ring, ring_slots, seq_first, rows, stream)

    @cute.kernel
    def kernel(self, kv_step: cute.Pointer, ring: cute.Pointer, ring_slots: cute.Pointer,
               seq_first: cute.Pointer, rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        effective_rows = rows
        if const_expr(live_rows_ptr is not None):
            # The row's ring slot and sequence load with the header, ahead of the exit; their
            # values are used only for a live row.
            raw_live = issue_live_rows(rows, live_rows_ptr)
            slot = load_row_held(ring_slots, row)
            row_first = load_row_held(seq_first, row)
            effective_rows = resolve_live_rows(raw_live, rows)
            if row >= Int64(effective_rows):
                exit_thread()
        tidx = Int64(cute.arch.thread_idx()[0])
        first = cute.make_tensor(seq_first, cute.make_layout((Int64(rows),)))
        slots = cute.make_tensor(ring_slots, cute.make_layout((Int64(rows),)))
        later = row + Int64(self.ring_rows)
        later_first = Int64(-1)
        if later < Int64(effective_rows):
            later_first = Int64(first[later])
        if const_expr(live_rows_ptr is None):
            slot = Int64(slots[row])
            row_first = Int64(first[row])
        if (later_first != row_first) & (slot >= Int64(0)):
            src = Int64(kv_step.toint()) + row * Int64(self.record_bytes)
            dst = Int64(ring.toint()) + slot * Int64(self.record_bytes)
            for it in cutlass.range_constexpr(_ceil(self.vectors, self.threads)):
                v = Int64(it * self.threads) + tidx
                if v < Int64(self.vectors):
                    w = ld_global_v4_u32(src + v * Int64(16))
                    st_global_v4_u32(dst + v * Int64(16), w[0], w[1], w[2], w[3])


class RouterHiLoAdd:
    """``logits[r, e] = hilo[r, e] + hilo[r, E + e]``: the FP32 router weight
    split into BF16 high and low parts (``w_hi = bf16(w)``, ``w_lo = bf16(w -
    w_hi)``), each product accumulated in FP32."""

    threads = 256

    def __init__(self, experts: int):
        self.experts = int(experts)

    @cute.jit
    def _launch(self, hilo: cute.Pointer, logits: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        m = Int64(rows)
        e = self.experts
        hilo_t = cute.make_tensor(hilo, cute.make_layout((m, 2 * e), stride=(2 * e, 1)))
        logits_t = cute.make_tensor(logits, cute.make_layout((m, e), stride=(e, 1)))
        if const_expr(live_rows_ptr is None):
            self.kernel(hilo_t, logits_t).launch(
                grid=(rows, _ceil(e, self.threads), 1), block=(self.threads, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(hilo_t, logits_t, rows, live_rows_ptr).launch(
                    grid=(rows, _ceil(e, self.threads), 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, hilo: cute.Pointer, logits: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(hilo, logits, rows, stream)

    @cute.kernel
    def kernel(self, hilo: cute.Tensor, logits: cute.Tensor,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        col = Int64(cute.arch.block_idx()[1]) * Int64(self.threads) + Int64(cute.arch.thread_idx()[0])
        if col < Int64(self.experts):
            logits[row, col] = Float32(hilo[row, col]) + Float32(hilo[row, Int64(self.experts) + col])
