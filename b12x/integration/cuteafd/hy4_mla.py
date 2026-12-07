"""Native AOT absorbed MLA kernels for Hy4-flash (32-head DSA and 64-head SWA-512).

Hy4-flash uses absorbed MLA with a 576-dim KV record (512 normalized latent +
64 interleaved-RoPE k_rope), identical in layout to Kimi/GLM (1152 B BF16 or
656 B FP8-DS), so it directly reuses ``DenseMlaForwardKernel`` + ``DenseMlaMergeKernel``:

- DSA layers (12): 32 heads (16/GPU TP2), ``page_size=1`` selected-token sparse gather
  over up to 2048 physical slots, ``softmax_scale = 256^-0.5 = 1/16``.
- SWA layers (30): 64 heads (32/GPU TP2), ``window_size=512``, ``page_size=64``
  circular ring, ``softmax_scale = 256^-0.5 = 1/16``.
- Exact F32 per-head learnable sinks: since causal attention always has >=1 visible
  key, ``O_sink = O_no_sink * sigmoid(lse_e - sink[h])`` is algebraically exact and
  folds directly into ``W_UV`` + ``sigmoid(linear_gate)`` with zero extra HBM pass.

Linear projections (``q_a``, ``kv_a``, ``q_b``, ``linear_gate``, ``o_proj``) remain
caller-invoked so BF16, EXL3 K8/K6 MUL1, and block-FP8 views share one attention ABI.

Numeric range limits (i8 / i8:i8 fast attention paths):
- Per-head query scaling: ``_Hy4I8MlaForward`` stages ``Q_nope`` either as exact
  IEEE-754 power-of-2 scaled FP16 (putting ``amax`` in ``[16, 32)`` for ``|Q| > 32768``
  or ``< 0.25``) or as register-resident residual 2x INT8 scaled with
  ``div_full_f32(16128.0, amax)`` (avoiding FTZ reciprocal flush for finite BF16
  ``amax > 2^126``). Within a single head, channels smaller than ``~2^-26 * amax``
  underflow the shared FP16 exponent (intrinsic to single head-wide FP16 Q scaling).
- Softmax probability & PV range: FP16 softmax probabilities flush ``p < 2^-25`` to
  zero before PV MMA (standard FP16 MMA attention bound; negligible unless a flushed
  key carries extreme adversarial value magnitude such as ``~1e7``). Valid tiny
  subnormal FP16 KV scales down to ``2^-24`` are preserved by per-key exact
  ``2^14 / 2^-14`` split-exponent balancing in ``prescale_f16_pair_and_neg`` /
  ``u8x4_to_half2x2``, and multi-split partials are stored in BF16 so values above
  ``65504`` never overflow during split merge.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import LayoutEnum

from b12x._lib.intrinsics import (
    bfloat2_to_float2_scaled,
    byte_perm,
    cp_async_bulk_g2s_mbar,
    cvt_f32x4_to_e4m3x4,
    div_full_f32,
    div_rn_f32,
    f16_mma_m16n8k16_f32,
    f32_to_raw_bits,
    fabs_f32,
    fmax_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_u32,
    ld_global_nc_u8,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_i32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m16n16x1_trans_b8,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_half2,
    rcp_approx_ftz,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_f32,
    st_shared_i32,
    st_shared_u32,
    st_shared_u64,
    st_shared_u8,
    st_shared_v4_f32,
    st_shared_v4_u32,
    store_bf16x2,
    u32_as_f32,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_BLOCK_ROWS,
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    MlaRecordLayout,
    canonical_mla_kv_cache,
    cvt_f16_bits_to_f32,
    finish_mla_int_i4_zps,
    ld_global_nc_u16,
    ld_shared_u8_zext,
    ld_shared_u16_zext,
    ld_shared_v2_f32,
    mla_bms_page_layout,
    mla_kv_cache_tag,
    mla_record_layout,
    parse_mla_kv_cache,
    shfl_idx_u32,
    store_mla_int_latent_group64,
    store_mla_rope_and_pad,
    u4x8_asym_sub_zp_to_bf16x2x4,
    u8x2_rope_to_bf16x2,
    u8x4_asym_sub_zp_to_bf16x2x2,
    u8x4_per_elem_asym_to_bf16x2x2,
    u8x4_rope_to_bf16x2x2,
)
from b12x.attention._shared.mla.bms import mla_bms_decode_pair
from b12x.attention.sparse_mla.inline_bms import (
    BMS_HEADER_BYTES,
    BMS_HEADER_SCALE_OFFSET,
    u4x4_cand_asym_f32_fma_mu,
    u4x16_asym_bf16x2_fma_mu,
)
from b12x.attention.dense_mla._forward import DenseMlaForwardKernel, _exit_thread
from b12x.attention.dense_mla._layout import choose_layout, make_smem_layout
from b12x.attention.dense_mla._math import (
    bf16x16_reduce_amax,
    bf16x2_pair_to_2i8_s8x4,
    coalesced_emit_16x512_u16_from_smem,
    dp4a_s32,
    dp4a_u32,
    exp2_approx,
    f32x4_to_u8x4,
    imma_m16n8k32_s8_u8,
    imma_m16n8k32_u8,
    ld_shared_u64,
    log2_approx,
    prescale_f16_pair_and_neg,
    u8_zp_word_to_neg_half2,
    u8_zps_to_neg_half2x2,
    u8x4_to_half2x2,
)
from b12x.attention.dense_mla._merge import DenseMlaMergeKernel
from b12x.attention.dense_mla._prefill_int import DenseMlaIntPrefillKernel
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo, _ld_stream
from ._common import Operand, Scalar, compile_program
from ._ernie55_attn_common import (
    ballot_sync,
    ctz_u32,
    fence_mbarrier_init_release_cluster,
    popc_u32,
    qk_mask_and_local_softmax_1row,
    shfl_idx_f32,
    split_chunk_range,
    st_shared_v2_f32,
    st_shared_v2_u32,
    zero_smem_bytes,
)
from ._glm_kernels import BatchedBf16Gemm, _bf16, _block_sum, _fp8_scale, _reduction_storage, _rsqrt, _warp_max, _warp_sum
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .kimi_mla import _ContextPartialMerge, _LiveDenseMlaForwardKernel, _LiveDenseMlaMergeKernel

__all__ = [
    "Hy4MlaGeometry",
    "compile_hy4_draft_attention_aot",
    "compile_hy4_draft_gather_bms_aot",
    "compile_hy4_mla_attention_aot",
    "compile_hy4_mla_bms_latent_aot",
    "compile_hy4_mla_bms_open_write_aot",
    "compile_hy4_mla_bms_seal_aot",
    "compile_hy4_mla_bms_seal_from_launch_rows_aot",
    "compile_hy4_mla_dsa_partial_aot",
    "compile_hy4_mla_gate_uv_aot",
    "compile_hy4_mla_q_absorb_aot",
    "compile_hy4_mla_rank_norm_pack_aot",
    "compile_hy4_mla_sink_gate_uv_aot",
    "compile_hy4_paged_staging_gather_kv_aot",
    "hy4_attention_layout",
    "hy4_bms_program_inventory",
    "hy4_dsa_partial_scratch_bytes",
]


_LN2 = 0.6931471805599453
_LOG2E = 1.4426950408889634
_INV_TWO_PI = 0.15915494309189535
_TWO_PI_HI = 6.25
_TWO_PI_MID = 0.032958984375
_TWO_PI_LO = 0.00022632280888501555
_FP8_RECORD_BYTES = 656


@dsl_user_op
def _rint_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "cvt.rni.f32.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fma_rn_f32(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cos_approx_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "cos.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sin_approx_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "sin.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _fast_cos_sin(angle: Float32):
    """3-term Cody-Waite range reduction + hardware cos/sin.approx (STACK: 0, <5e-7 err to 262K)."""
    k = _rint_f32(angle * Float32(_INV_TWO_PI))
    r = _fma_rn_f32(-k, Float32(_TWO_PI_HI), angle)
    r = _fma_rn_f32(-k, Float32(_TWO_PI_MID), r)
    r = _fma_rn_f32(-k, Float32(_TWO_PI_LO), r)
    return _cos_approx_f32(r), _sin_approx_f32(r)


@cute.jit
def _fast_sigmoid(x: Float32) -> Float32:
    """Hardware-exp2 sigmoid (STACK: 0, ~1e-7 accuracy)."""
    return Float32(1.0) / (Float32(1.0) + exp2_approx(-x * Float32(_LOG2E)))


def _check_live_rows(live_rows: bool) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


@cute.jit
def _warp_sum_i32(v: Int32) -> Int32:
    for shift in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << shift)
    return v


_HY4_ALLOWED_KV_CACHES = (
    "bf16", "fp8", "i8", "i8:bf16", "i8:i8", "i4", "i4:bf16", "i4:i8",
    "i4m", "i4m:bf16", "i4m:i8",
)
HY4_BMS_KV_CACHES = ("i4m:bf16", "i4m:i8")


@dataclass(frozen=True)
class Hy4MlaGeometry:
    heads: int = 32
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    qk_nope_dim: int = 192
    qk_rope_dim: int = 64
    v_head_dim: int = 256
    norm_eps: float = 1e-5
    page_rows: int = 64
    window_size: int | None = None
    kv_cache: str = "bf16"
    mrope_section: tuple = (12, 10, 10)

    def __post_init__(self) -> None:
        if isinstance(self.kv_cache, str) and "i4mr" in self.kv_cache:
            raise ValueError(
                f"rotated BMS kv_cache {self.kv_cache!r} (+RHT_128) is unsupported for Hy4 MLA"
            )
        if self.kv_cache not in _HY4_ALLOWED_KV_CACHES and self.kv_cache not in ("bf16:bf16", "fp8:bf16"):
            raise ValueError(
                f"Hy4 MLA kv_cache must be one of {_HY4_ALLOWED_KV_CACHES}; got {self.kv_cache!r}"
            )
        object.__setattr__(
            self,
            "kv_cache",
            canonical_mla_kv_cache(self.kv_cache, latent_dim=self.kv_lora_rank, rope_dim=self.qk_rope_dim),
        )
        if self.heads not in (16, 32, 64):
            raise ValueError(f"Hy4 MLA heads must be 16, 32, or 64; got {self.heads}")
        if self.q_lora_rank not in (1024, 2048):
            raise ValueError(f"Hy4 MLA q_lora_rank must be 1024 or 2048; got {self.q_lora_rank}")
        if (self.kv_lora_rank, self.qk_nope_dim, self.qk_rope_dim,
                self.v_head_dim, self.page_rows) != (512, 192, 64, 256, 64):
            raise ValueError("unsupported Hy4 MLA dimensions")
        if self.window_size not in (None, 512):
            raise ValueError("Hy4 MLA window_size must be None (DSA) or 512 (SWA)")
        if self.window_size is not None and self.kv_layout.content_fmt == "i4m":
            raise ValueError(
                f"Hy4-flash SWA-512 rings do not support BMS kv_cache {self.kv_cache!r} (RFC #402 C2)"
            )
        _validate_mrope(self.mrope_section, self.qk_rope_dim // 2)

    @property
    def kv_layout(self) -> MlaRecordLayout:
        return parse_mla_kv_cache(self.kv_cache, latent_dim=self.kv_lora_rank, rope_dim=self.qk_rope_dim)

    @property
    def kv_cache_tag(self) -> str:
        return mla_kv_cache_tag(self.kv_cache, rope_dim=self.qk_rope_dim)

    @property
    def is_bms(self) -> bool:
        return self.kv_layout.content_fmt == "i4m"

    @property
    def is_int_kv(self) -> bool:
        return self.kv_layout.content_fmt in ("i8", "i4", "i4m")

    @property
    def record_bytes(self) -> int:
        return self.kv_layout.record_bytes

    @property
    def page_stride_bytes(self) -> int:
        if self.is_bms:
            return mla_bms_page_layout(self.kv_layout, page_rows=KV_BMS_SEAL_ROWS).page_stride_bytes
        return self.page_rows * self.record_bytes

    def bms_manifest_geometry(self, *, mode: str) -> dict[str, object]:
        if not self.is_bms:
            return {}
        page = mla_bms_page_layout(self.kv_layout, page_rows=KV_BMS_SEAL_ROWS)
        return {
            "kv_cache": self.kv_cache,
            "kv_format": self.kv_cache,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "page_rows": KV_BMS_SEAL_ROWS,
            "record_bytes": self.record_bytes,
            "header_bytes": page.header_bytes,
            "page_stride_bytes": page.page_stride_bytes,
            "rope_fmt": self.kv_layout.rope_fmt,
            "mode": mode,
        }

    @property
    def softmax_scale(self) -> float:
        return 256.0 ** -0.5


def _validate_mrope(section, pairs):
    if (not isinstance(section, tuple) or len(section) != 3
            or any(not isinstance(s, int) or s < 0 for s in section) or sum(section) != pairs):
        raise ValueError(f"Hy4 mrope_section must be three non-negative ints summing to {pairs}")


@cute.jit
def _mrope_position(positions: cute.Pointer, row: Int64, pair: Int64, s1: cutlass.Constexpr, s2: cutlass.Constexpr):
    """Interleaved M-RoPE: pair p reads H when p%3==1 and p<3*s1, W when p%3==2
    and p<3*s2, otherwise T, from ``positions[row, 3]``. Equal axes (text rows)
    give exactly the scalar-position angle."""
    axis = Int64(0)
    remainder = pair % Int64(3)
    if remainder == Int64(1):
        if pair < Int64(3 * s1):
            axis = Int64(1)
    if remainder == Int64(2):
        if pair < Int64(3 * s2):
            axis = Int64(2)
    return Float32(positions[row * Int64(3) + axis])


def _use_fast_mla(g: Hy4MlaGeometry) -> bool:
    # Enable fused Q-absorb, fused sink-gate-UV, and raw-FP8 MLA across both
    # TP1 and TP2 head counts for Hy4-flash (q_lora_rank=1024: 32H/16H DSA,
    # 64H/32H SWA) and Hy4 (q_lora_rank=2048: 64H/32H DSA).
    if g.q_lora_rank == 2048:
        return g.heads in (32, 64)
    return g.heads in ((16, 32) if g.window_size is None else (32, 64))


def _align(n: int) -> int:
    return (int(n) + 1023) // 1024 * 1024


@cute.jit
def _offset(n: Int64) -> Int64:
    return (n + Int64(1023)) // Int64(1024) * Int64(1024)


def hy4_dense_mla_layout(g: Hy4MlaGeometry, rows: int, *, mode: str):
    return choose_layout(
        mode=mode,
        fp8=False,
        qk_dim=576,
        value_dim=512,
        single_request=True,
        windowed=g.window_size is not None,
        query_rows=rows,
    )


def hy4_attention_layout(g: Hy4MlaGeometry, rows: int, *, max_context: int, mode: str) -> dict:
    if mode not in ("decode", "extend"):
        raise ValueError("mode must be 'decode' or 'extend'")
    chunk = hy4_dense_mla_layout(g, rows, mode=mode).candidates_per_chunk
    chunks_total = (int(max_context) + chunk - 1) // chunk
    splits = min(16, chunks_total) if mode == "decode" else 1
    chunks = (chunks_total + splits - 1) // splits
    part = _align(rows * g.heads * splits * 512 * 2) if splits > 1 else 0
    lse = _align(rows * g.heads * splits * 4) if splits > 1 else 0
    return dict(
        num_splits=splits,
        chunks_per_split=chunks,
        partial_output_bytes=part,
        partial_lse_bytes=lse,
        scratch_bytes=part + lse,
    )


def hy4_dsa_partial_scratch_bytes(
    rows: int,
    *,
    head_count: int = 16,
    num_splits: int = 16,
    row_chunk_size: int = 64,
) -> int:
    chunk_rows = min(max(int(rows), 1), int(row_chunk_size))
    n = chunk_rows * int(head_count) * int(num_splits)
    return _align(n * 512 * 2) + _align(n * 4)


class _Hy4RankNormPack:
    """RMSNorm q_a (1024 or 2048) + kv_a (512), interleaved RoPE-64 on k_rope, write KV cache."""

    def __init__(self, g: Hy4MlaGeometry):
        self.g = g
        self.kv_layout = g.kv_layout
        self.q_rank = int(g.q_lora_rank)
        self.q_iters = self.q_rank // 256

    @cute.jit
    def _launch(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        kv_cache: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            if cutlass.const_expr(self.g.is_bms):
                if rows > Int32(0):
                    self.kernel(q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache).launch(
                        grid=(rows, 1, 1), block=(256, 1, 1), stream=stream
                    )
            else:
                self.kernel(q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache).launch(
                    grid=(rows, 1, 1), block=(256, 1, 1), stream=stream
                )
        else:
            if rows > Int32(0):
                self.kernel(
                    q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache, rows, live_rows_ptr
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        kv_cache: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache, rows, stream)

    @cute.kernel
    def kernel(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        cache: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        storage = utils.SmemAllocator().allocate(_reduction_storage(2, 8))
        sums = storage.sums.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))

        q = cute.make_rmem_tensor((self.q_iters,), Float32)
        kv = cute.make_rmem_tensor((2,), Float32)
        qs, ks = Float32(0.0), Float32(0.0)
        for j in cutlass.range_constexpr(self.q_iters):
            d = Int64(j * 256) + Int64(tid)
            q[j] = Float32(q_a[row * Int64(self.q_rank) + d])
            qs += q[j] * q[j]
        for j in cutlass.range_constexpr(2):
            d = Int64(j * 256) + Int64(tid)
            kv[j] = Float32(kv_a[row * Int64(576) + d])
            ks += kv[j] * kv[j]

        qi = _rsqrt(_block_sum(qs, sums, Int32(0), 8) / Float32(float(self.q_rank)) + Float32(self.g.norm_eps))
        ki = _rsqrt(_block_sum(ks, sums, Int32(1), 8) / Float32(512.0) + Float32(self.g.norm_eps))

        for j in cutlass.range_constexpr(self.q_iters):
            d = Int64(j * 256) + Int64(tid)
            q_resid[row * Int64(self.q_rank) + d] = (q[j] * qi * Float32(q_norm[d])).to(BFloat16)

        slot = Int64(slots[row])
        if slot >= Int64(0):
            if cutlass.const_expr(self.kv_layout.content_fmt in ("i8", "i4", "i4m")):
                record = Int64(cache.toint()) + slot * Int64(self.kv_layout.record_bytes)
                warp_id = tid >> Int32(5)
                lane = tid & Int32(31)
                d0 = warp_id.to(Int64) * Int64(64) + lane.to(Int64) * Int64(2)
                d1 = d0 + Int64(1)
                v0 = _bf16(Float32(kv_a[row * Int64(576) + d0]) * ki * Float32(kv_norm[d0]))
                v1 = _bf16(Float32(kv_a[row * Int64(576) + d1]) * ki * Float32(kv_norm[d1]))
                zp_smem_addr = shared_ptr_to_u32(storage.sums.data_ptr())
                if cutlass.const_expr(self.kv_layout.content_fmt in ("i4", "i4m")):
                    cute.arch.barrier()
                store_mla_int_latent_group64(
                    record, v0, v1, warp_id, lane, zp_smem_addr, layout=self.kv_layout
                )
                if cutlass.const_expr(self.kv_layout.content_fmt in ("i4", "i4m")):
                    cute.arch.barrier()
                    finish_mla_int_i4_zps(record, tid, zp_smem_addr, layout=self.kv_layout)
                if tid < Int32(32):
                    pair = Int64(tid)
                    angle = _mrope_position(positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]) * Float32(inv_freq[pair])
                    if cutlass.const_expr(self.kv_layout.content_fmt == "i4m"):
                        c, s = _fast_cos_sin(angle)
                    else:
                        c = cute.math.cos(angle, fastmath=False)
                        s = cute.math.sin(angle, fastmath=False)
                    x0 = Float32(kv_a[row * Int64(576) + Int64(512) + pair * Int64(2)])
                    x1 = Float32(kv_a[row * Int64(576) + Int64(512) + pair * Int64(2) + Int64(1)])
                    r0 = _bf16(x0 * c - x1 * s)
                    r1 = _bf16(x1 * c + x0 * s)
                    store_mla_rope_and_pad(
                        record, r0, r1, tid, layout=self.kv_layout, strided32=False
                    )
            elif cutlass.const_expr(self.g.kv_cache == "fp8"):
                record = Int64(cache.toint()) + slot * Int64(self.g.record_bytes)
                if tid < Int32(128):
                    normalized = cute.make_rmem_tensor((4,), Float32)
                    local = Float32(0.0)
                    for j in cutlass.range_constexpr(4):
                        d = Int64(4) * Int64(tid) + Int64(j)
                        value = Float32(kv_a[row * Int64(576) + d])
                        normalized[j] = _bf16(value * ki * Float32(kv_norm[d]))
                        local = fmax_f32(local, fabs_f32(normalized[j]))
                    scale = _fp8_scale(_warp_max(local))
                    words = cute.make_ptr(Uint32, record, cute.AddressSpace.gmem, assumed_align=4)
                    words[tid] = cvt_f32x4_to_e4m3x4(
                        div_rn_f32(normalized[0], scale), div_rn_f32(normalized[1], scale),
                        div_rn_f32(normalized[2], scale), div_rn_f32(normalized[3], scale),
                    )
                    if tid % Int32(32) == Int32(0):
                        scales = cute.make_ptr(Float32, record + Int64(512), cute.AddressSpace.gmem, assumed_align=4)
                        scales[tid // Int32(32)] = scale
                if tid < Int32(32):
                    pair = Int64(tid)
                    angle = _mrope_position(positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]) * Float32(inv_freq[pair])
                    c = cute.math.cos(angle, fastmath=False)
                    s = cute.math.sin(angle, fastmath=False)
                    x0 = Float32(kv_a[row * Int64(576) + Int64(512) + pair * Int64(2)])
                    x1 = Float32(kv_a[row * Int64(576) + Int64(512) + pair * Int64(2) + Int64(1)])
                    tail = cute.make_ptr(BFloat16, record + Int64(528), cute.AddressSpace.gmem, assumed_align=2)
                    tail[pair * Int64(2)] = (x0 * c - x1 * s).to(BFloat16)
                    tail[pair * Int64(2) + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)
            else:
                for j in cutlass.range_constexpr(2):
                    d = Int64(j * 256) + Int64(tid)
                    cache[slot * Int64(576) + d] = (kv[j] * ki * Float32(kv_norm[d])).to(BFloat16)
                if tid < Int32(32):
                    pair = Int64(tid)
                    angle = _mrope_position(positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]) * Float32(inv_freq[pair])
                    c = cute.math.cos(angle, fastmath=False)
                    s = cute.math.sin(angle, fastmath=False)
                    x0 = Float32(kv_a[row * Int64(576) + Int64(512) + pair * Int64(2)])
                    x1 = Float32(kv_a[row * Int64(576) + Int64(512) + pair * Int64(2) + Int64(1)])
                    cache[slot * Int64(576) + Int64(512) + pair * Int64(2)] = (x0 * c - x1 * s).to(BFloat16)
                    cache[slot * Int64(576) + Int64(512) + pair * Int64(2) + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)


class _Hy4BmsLatent:
    """BF16 latent+RoPE BMS pre-pass for Hy4 / Hy4-flash (STACK: 0, strict Int64 offsets).

    Computes RMSNorm(q_a) -> q_resid [rows, q_lora_rank], RMSNorm(kv_a[:, :512]) -> latent [rows, 512]
    (Option (a) BmsLaunchRows), and interleaved M-RoPE-64(kv_a[:, 512:576]) -> rope [rows, 64]
    feeding ``{prefix}_mla_bms_open_write_{i4m,i4m_i8}``.
    """

    def __init__(self, g: Hy4MlaGeometry):
        self.g = g
        self.q_rank = int(g.q_lora_rank)
        self.q_iters = self.q_rank // 256

    @cute.jit
    def _launch(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    q_a, kv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            else:
                self.kernel(
                    q_a, kv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope, rows, live_rows_ptr
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q_a, kv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope, rows, stream)

    @cute.kernel
    def kernel(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        storage = utils.SmemAllocator().allocate(_reduction_storage(2, 8))
        sums = storage.sums.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))

        q = cute.make_rmem_tensor((self.q_iters,), Float32)
        kv = cute.make_rmem_tensor((2,), Float32)
        qs, ks = Float32(0.0), Float32(0.0)
        for j in cutlass.range_constexpr(self.q_iters):
            d = Int64(j * 256) + Int64(tid)
            q[j] = Float32(q_a[row * Int64(self.q_rank) + d])
            qs += q[j] * q[j]
        for j in cutlass.range_constexpr(2):
            d = Int64(j * 256) + Int64(tid)
            kv[j] = Float32(kv_a[row * Int64(576) + d])
            ks += kv[j] * kv[j]

        qi = _rsqrt(_block_sum(qs, sums, Int32(0), 8) / Float32(float(self.q_rank)) + Float32(self.g.norm_eps))
        ki = _rsqrt(_block_sum(ks, sums, Int32(1), 8) / Float32(512.0) + Float32(self.g.norm_eps))

        for j in cutlass.range_constexpr(self.q_iters):
            d = Int64(j * 256) + Int64(tid)
            q_resid[row * Int64(self.q_rank) + d] = (q[j] * qi * Float32(q_norm[d])).to(BFloat16)
        for j in cutlass.range_constexpr(2):
            d = Int64(j * 256) + Int64(tid)
            latent[row * Int64(512) + d] = (kv[j] * ki * Float32(kv_norm[d])).to(BFloat16)
        if tid < Int32(32):
            pair = Int64(tid)
            angle = _mrope_position(positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]) * Float32(inv_freq[pair])
            c, s = _fast_cos_sin(angle)
            x0 = Float32(kv_a[row * Int64(576) + Int64(512) + pair * Int64(2)])
            x1 = Float32(kv_a[row * Int64(576) + Int64(512) + pair * Int64(2) + Int64(1)])
            rope[row * Int64(64) + pair * Int64(2)] = (x0 * c - x1 * s).to(BFloat16)
            rope[row * Int64(64) + pair * Int64(2) + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)


class _Hy4BmsLatentLive:
    def __init__(self, inner: _Hy4BmsLatent):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q_a, kv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope,
            rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _Hy4QueryTailRope:
    """Interleaved M-RoPE-64 on q_rope [rows, H, 192..256] -> query [rows, H, 512..576]."""

    def __init__(self, heads: int, mrope_section: tuple = (12, 10, 10)):
        self.heads = heads
        self.mrope_section = mrope_section

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(q_raw, positions, inv_freq, query).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream
            )
        else:
            if rows > Int32(0):
                self.kernel(q_raw, positions, inv_freq, query, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream
                )

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q_raw, positions, inv_freq, query, rows, stream)

    @cute.kernel
    def kernel(
        self,
        q_raw: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        pair = Int64(cute.arch.thread_idx()[0])
        angle = _mrope_position(positions, Int64(row), pair, self.mrope_section[1], self.mrope_section[2]) * Float32(inv_freq[pair])
        c = cute.math.cos(angle, fastmath=False)
        s = cute.math.sin(angle, fastmath=False)
        h = Int64(row) * Int64(self.heads) + Int64(head)
        src = h * Int64(256) + Int64(192) + pair * Int64(2)
        dst = h * Int64(576) + Int64(512) + pair * Int64(2)
        x0 = Float32(q_raw[src])
        x1 = Float32(q_raw[src + Int64(1)])
        query[dst] = (x0 * c - x1 * s).to(BFloat16)
        query[dst + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)


class _Hy4QAbsorb:
    def __init__(self, g: Hy4MlaGeometry):
        self.uk = BatchedBf16Gemm(
            n=512, k=192, batch=g.heads,
            a_row=g.heads * 256, a_batch=256,
            o_row=g.heads * 576, o_batch=576,
        )
        self.tail = _Hy4QueryTailRope(g.heads, g.mrope_section)

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.uk(q_raw, w_uk, query, rows, stream)
            self.tail(q_raw, positions, inv_freq, query, rows, stream)
        else:
            if rows > Int32(0):
                self.uk(q_raw, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
                self.tail._launch(q_raw, positions, inv_freq, query, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q_raw, w_uk, positions, inv_freq, query, rows, stream)


class _Hy4SinkGateMul:
    """Fold exact F32 sink rescaling sigmoid(lse_e - sink[h]) * sigmoid(gate) into UV output."""

    def __init__(self, heads: int, v_dim: int = 256):
        self.heads = heads
        self.v_dim = v_dim

    @cute.jit
    def _launch(
        self,
        uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(uv, gate, lse, sink, out).launch(
                grid=(rows, self.heads, 1), block=(self.v_dim, 1, 1), stream=stream
            )
        else:
            if rows > Int32(0):
                self.kernel(uv, gate, lse, sink, out, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(self.v_dim, 1, 1), stream=stream
                )

    @cute.jit
    def __call__(
        self,
        uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(uv, gate, lse, sink, out, rows, stream)

    @cute.kernel
    def kernel(
        self,
        uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0])
        head = Int64(cute.arch.block_idx()[1])
        d = Int64(cute.arch.thread_idx()[0])
        rh = row * Int64(self.heads) + head
        idx = rh * Int64(self.v_dim) + d
        lse_val = Float32(lse[rh])
        sink_val = Float32(sink[head])
        # Exact causal sink weight: 1 / (1 + exp(sink - lse_e))
        sink_scale = Float32(1.0) / (Float32(1.0) + cute.math.exp(sink_val - lse_val, fastmath=False))
        g_val = Float32(gate[idx])
        g_sig = Float32(1.0) / (Float32(1.0) + cute.math.exp(-g_val, fastmath=False))
        out[idx] = (Float32(uv[idx]) * sink_scale * g_sig).to(BFloat16)


class _Hy4SinkGateUv:
    def __init__(self, g: Hy4MlaGeometry):
        self.uv = BatchedBf16Gemm(
            n=256, k=512, batch=g.heads,
            a_row=g.heads * 512, a_batch=512,
            o_row=g.heads * 256, o_batch=256,
        )
        self.mul = _Hy4SinkGateMul(g.heads, 256)

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.uv(attn, w_uv, out, rows, stream)
            self.mul(out, gate, lse, sink, out, rows, stream)
        else:
            if rows > Int32(0):
                self.uv(attn, w_uv, out, rows, stream, live_rows_ptr=live_rows_ptr)
                self.mul._launch(out, gate, lse, sink, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, w_uv, gate, lse, sink, out, rows, stream)


# ---------------------------------------------------------------------------
# Fused Q-absorb: q_nope @ W_UK^T + interleaved tail-64 RoPE in ONE launch
# ---------------------------------------------------------------------------


@cute.jit
def _apply_tail_rope_rows(
    q_raw_base: Int64,
    query_base: Int64,
    positions: cute.Pointer,
    inv_freq: cute.Pointer,
    head: Int64,
    heads: cutlass.Constexpr,
    row_start: Int32,
    row_end: Int32,
    warp_idx: Int32,
    lane: Int32,
    num_warps: cutlass.Constexpr,
    mrope_section: cutlass.Constexpr,
):
    """Rotate the query tail across warps using the shared three-axis position ABI."""
    freq = Float32(inv_freq[Int64(lane)])
    r = row_start + warp_idx
    while r < row_end:
        angle = _mrope_position(positions, Int64(r), Int64(lane), mrope_section[1], mrope_section[2]) * freq
        c, s = _fast_cos_sin(angle)
        h = Int64(r) * Int64(heads) + head
        src = q_raw_base + (h * Int64(256) + Int64(192) + Int64(lane) * Int64(2)) * Int64(2)
        dst = query_base + (h * Int64(576) + Int64(512) + Int64(lane) * Int64(2)) * Int64(2)
        packed = ld_global_nc_u32(src)
        x0 = _bf16_lo(packed)
        x1 = _bf16_hi(packed)
        st_global_u32(dst, pack_f32x2_to_bfloat2(x0 * c - x1 * s, x1 * c + x0 * s))
        r = r + Int32(num_warps)


class _Hy4QAbsorbGemvFused:
    """Coalesced 128B-cache-line streaming BF16 GEMV + STACK:0 fused RoPE for rows <= 4.

    128 threads (4 warps) = 16 output columns/CTA (8 lanes/col = 128B contiguous cache line,
    all 3 streaming weight loads issued up front). Grid ``(32, heads, 1)`` launches 1024/2048 CTAs.
    """

    def __init__(self, heads: int, mrope_section: tuple):
        self.heads = int(heads)
        self.mrope_section = mrope_section

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "q_s": cute.struct.Align[cute.struct.MemRange[Uint32, 4 * 96], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(q_raw, w_uk, positions, inv_freq, query, rows).launch(
            grid=(32, self.heads, 1), block=(128, 1, 1), stream=stream
        )

    @cute.jit
    def _accum_rows(
        self,
        acc: cute.Tensor,
        w0: cute.Tensor,
        w1: cute.Tensor,
        w2: cute.Tensor,
        q_s_addr: Int32,
        k_lane: Int32,
        live: cutlass.Constexpr,
    ):
        lane_off = k_lane * Int32(16)
        for m in cutlass.range_constexpr(live):
            row_off = Int32(m * 384) + lane_off
            a = acc[m]
            q0 = ld_shared_v4_u32(q_s_addr + row_off)
            for j in cutlass.range_constexpr(4):
                a = a + w0[2 * j] * _bf16_lo(q0[j]) + w0[2 * j + 1] * _bf16_hi(q0[j])
            q1 = ld_shared_v4_u32(q_s_addr + row_off + Int32(128))
            for j in cutlass.range_constexpr(4):
                a = a + w1[2 * j] * _bf16_lo(q1[j]) + w1[2 * j + 1] * _bf16_hi(q1[j])
            q2 = ld_shared_v4_u32(q_s_addr + row_off + Int32(256))
            for j in cutlass.range_constexpr(4):
                a = a + w2[2 * j] * _bf16_lo(q2[j]) + w2[2 * j + 1] * _bf16_hi(q2[j])
            acc[m] = a

    @cute.kernel
    def kernel(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
    ):
        n_tile = Int32(cute.arch.block_idx()[0])
        head = Int64(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_idx = tid >> Int32(5)
        lane = tid & Int32(31)
        sub_col = tid >> Int32(3)      # 0..15
        k_lane = tid & Int32(7)        # 0..7 (128B contiguous line)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        q_s_addr = shared_ptr_to_u32(st.q_s.data_ptr())

        q_raw_base = Int64(q_raw.toint())
        query_base = Int64(query.toint())
        total_vecs = rows * Int32(24)
        v_idx = tid
        while v_idx < total_vecs:
            r = v_idx // Int32(24)
            c16 = v_idx - r * Int32(24)
            src = q_raw_base + ((Int64(r) * Int64(self.heads) + head) * Int64(256) * Int64(2)) + Int64(c16) * Int64(16)
            u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
            st_shared_v4_u32(q_s_addr + r * Int32(384) + c16 * Int32(16), u0, u1, u2, u3)
            v_idx = v_idx + Int32(128)
        cute.arch.sync_threads()

        col = Int64(n_tile * Int32(16) + sub_col)
        w_addr = Int64(w_uk.toint()) + (head * Int64(512) + col) * Int64(384) + Int64(k_lane) * Int64(16)
        wv0 = _ld_stream(w_addr)
        wv1 = _ld_stream(w_addr + Int64(128))
        wv2 = _ld_stream(w_addr + Int64(256))
        w0 = cute.make_rmem_tensor((8,), Float32)
        w1 = cute.make_rmem_tensor((8,), Float32)
        w2 = cute.make_rmem_tensor((8,), Float32)
        for j in cutlass.range_constexpr(4):
            w0[2 * j] = _bf16_lo(wv0[j])
            w0[2 * j + 1] = _bf16_hi(wv0[j])
            w1[2 * j] = _bf16_lo(wv1[j])
            w1[2 * j + 1] = _bf16_hi(wv1[j])
            w2[2 * j] = _bf16_lo(wv2[j])
            w2[2 * j + 1] = _bf16_hi(wv2[j])

        acc = cute.make_rmem_tensor((4,), Float32)
        for m in cutlass.range_constexpr(4):
            acc[m] = Float32(0.0)

        if rows == Int32(1):
            self._accum_rows(acc, w0, w1, w2, q_s_addr, k_lane, 1)
        elif rows == Int32(2):
            self._accum_rows(acc, w0, w1, w2, q_s_addr, k_lane, 2)
        elif rows == Int32(3):
            self._accum_rows(acc, w0, w1, w2, q_s_addr, k_lane, 3)
        else:
            self._accum_rows(acc, w0, w1, w2, q_s_addr, k_lane, 4)

        for m in cutlass.range_constexpr(4):
            if Int32(m) < rows:
                v = acc[m]
                v = v + cute.arch.shuffle_sync_bfly(v, offset=4)
                v = v + cute.arch.shuffle_sync_bfly(v, offset=2)
                v = v + cute.arch.shuffle_sync_bfly(v, offset=1)
                v_next = cute.arch.shuffle_sync(v, (lane & Int32(24)) ^ Int32(8))
                if k_lane == Int32(0) and (sub_col & Int32(1)) == Int32(0):
                    dst = query_base + ((Int64(m) * Int64(self.heads) + head) * Int64(576) + col) * Int64(2)
                    st_global_u32(dst, pack_f32x2_to_bfloat2(v, v_next))

        if n_tile == Int32(0):
            _apply_tail_rope_rows(
                q_raw_base, query_base, positions, inv_freq, head, self.heads,
                Int32(0), rows, warp_idx, lane, 4, self.mrope_section,
            )


class _Hy4QAbsorbCoalescedMma:
    """100%-coalesced 128B-cache-line Tensor-Core BF16 GEMM + STACK:0 RoPE for rows 1..64.

    128 threads (4 warps) own 32 output columns (1024 CTAs for H=64, 512 for H=32).
    All 6 contiguous 128B-line weight loads are issued back-to-back into padded SMEM
    (STS.128, zero bank conflicts on ldmatrix_m8n8x2_b16), then reused across all M-tiles.
    """

    def __init__(self, heads: int, num_m_tiles: int, mrope_section: tuple):
        self.heads = int(heads)
        self.mrope_section = mrope_section
        self.num_m_tiles = int(num_m_tiles)
        self.tile_m = 16 * self.num_m_tiles
        self.warps_per_cta = 4
        self.num_threads = 128
        self.cols_per_cta = 32
        self.n_tiles = 512 // self.cols_per_cta  # 16 -> 1024 CTAs (H=64), 512 (H=32)
        self.row_stride_bytes = 400              # 192 * 2 + 16 pad (100 % 32 == 4 banks -> 0 conflicts)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sA": cute.struct.Align[cute.struct.MemRange[Uint8, self.tile_m * self.row_stride_bytes], 128],
            "sB": cute.struct.Align[cute.struct.MemRange[Uint8, self.cols_per_cta * self.row_stride_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(q_raw, w_uk, positions, inv_freq, query, rows).launch(
                grid=(self.n_tiles, self.heads, 1), block=(self.num_threads, 1, 1), stream=stream
            )
        else:
            self.kernel(q_raw, w_uk, positions, inv_freq, query, rows, live_rows_ptr).launch(
                grid=(self.n_tiles, self.heads, 1), block=(self.num_threads, 1, 1), stream=stream
            )

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q_raw, w_uk, positions, inv_freq, query, rows, stream)

    @cute.kernel
    def kernel(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        eff_rows = load_live_rows(rows, live_rows_ptr) if cutlass.const_expr(live_rows_ptr is not None) else rows
        if cutlass.const_expr(live_rows_ptr is not None):
            if eff_rows <= Int32(0):
                exit_thread()
        n_tile = Int32(cute.arch.block_idx()[0])
        head = Int64(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_idx = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        sA_addr = shared_ptr_to_u32(st.sA.data_ptr())
        sB_addr = shared_ptr_to_u32(st.sB.data_ptr())

        q_raw_base = Int64(q_raw.toint())
        query_base = Int64(query.toint())

        # Issue ALL 6 coalesced 128B-line weight loads (32 cols x 384 B) up front!
        c_loc = tid >> Int32(3)   # 0..15
        k_vec = tid & Int32(7)    # 0..7 -> 128B contiguous cache line
        col0 = Int64(n_tile * Int32(32) + c_loc)
        w_ptr0 = Int64(w_uk.toint()) + (head * Int64(512) + col0) * Int64(384) + Int64(k_vec) * Int64(16)
        w_ptr1 = w_ptr0 + Int64(16 * 384)
        b00 = _ld_stream(w_ptr0)
        b01 = _ld_stream(w_ptr0 + Int64(128))
        b02 = _ld_stream(w_ptr0 + Int64(256))
        b10 = _ld_stream(w_ptr1)
        b11 = _ld_stream(w_ptr1 + Int64(128))
        b12 = _ld_stream(w_ptr1 + Int64(256))

        # Stage q_raw[0..eff_rows-1, head, 0:192] directly with STS.128 while weights are in flight.
        total_vecs = eff_rows * Int32(24)
        v_idx = tid
        while v_idx < total_vecs:
            r = v_idx // Int32(24)
            c16 = v_idx - r * Int32(24)
            src = q_raw_base + ((Int64(r) * Int64(self.heads) + head) * Int64(256) * Int64(2)) + Int64(c16) * Int64(16)
            u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
            st_shared_v4_u32(sA_addr + r * Int32(self.row_stride_bytes) + c16 * Int32(16), u0, u1, u2, u3)
            v_idx = v_idx + Int32(128)

        sb_dst0 = sB_addr + c_loc * Int32(self.row_stride_bytes) + k_vec * Int32(16)
        sb_dst1 = sb_dst0 + Int32(16 * self.row_stride_bytes)
        st_shared_v4_u32(sb_dst0, b00[0], b00[1], b00[2], b00[3])
        st_shared_v4_u32(sb_dst0 + Int32(128), b01[0], b01[1], b01[2], b01[3])
        st_shared_v4_u32(sb_dst0 + Int32(256), b02[0], b02[1], b02[2], b02[3])
        st_shared_v4_u32(sb_dst1, b10[0], b10[1], b10[2], b10[3])
        st_shared_v4_u32(sb_dst1 + Int32(128), b11[0], b11[1], b11[2], b11[3])
        st_shared_v4_u32(sb_dst1 + Int32(256), b12[0], b12[1], b12[2], b12[3])
        cute.arch.sync_threads()

        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col_byte = (lane >> Int32(4)) * Int32(16)
        b_row = warp_idx * Int32(8) + (lane & Int32(7))
        b_col_byte = ((lane >> Int32(3)) & Int32(1)) * Int32(16)
        sA_lane_base = sA_addr + a_row * Int32(self.row_stride_bytes) + a_col_byte
        sB_lane_base = sB_addr + b_row * Int32(self.row_stride_bytes) + b_col_byte

        acc = cute.make_rmem_tensor((self.num_m_tiles * 4,), Float32)
        for i in cutlass.range_constexpr(self.num_m_tiles * 4):
            acc[i] = Float32(0.0)

        for ks in cutlass.range_constexpr(12):
            b0, b1 = ldmatrix_m8n8x2_b16(sB_lane_base + Int32(ks * 32))
            for mt in cutlass.range_constexpr(self.num_m_tiles):
                if cutlass.const_expr(live_rows_ptr is None) or Int32(mt * 16) < eff_rows:
                    bi: cutlass.Constexpr = mt * 4
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                        sA_lane_base + Int32(mt * 16 * self.row_stride_bytes + ks * 32)
                    )
                    d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                        acc[bi + 0], acc[bi + 1], acc[bi + 2], acc[bi + 3],
                        a0, a1, a2, a3, b0, b1,
                    )
                    acc[bi + 0] = d0
                    acc[bi + 1] = d1
                    acc[bi + 2] = d2
                    acc[bi + 3] = d3

        out_col = Int64(n_tile * Int32(32) + warp_idx * Int32(8) + ltid * Int32(2))
        for mt in cutlass.range_constexpr(self.num_m_tiles):
            bi: cutlass.Constexpr = mt * 4
            r0 = Int32(mt * 16) + gid
            r1 = r0 + Int32(8)
            if r0 < eff_rows:
                dst0 = query_base + ((Int64(r0) * Int64(self.heads) + head) * Int64(576) + out_col) * Int64(2)
                st_global_u32(dst0, pack_f32x2_to_bfloat2(acc[bi + 0], acc[bi + 1]))
            if r1 < eff_rows:
                dst1 = query_base + ((Int64(r1) * Int64(self.heads) + head) * Int64(576) + out_col) * Int64(2)
                st_global_u32(dst1, pack_f32x2_to_bfloat2(acc[bi + 2], acc[bi + 3]))

        if n_tile == Int32(0):
            _apply_tail_rope_rows(
                q_raw_base, query_base, positions, inv_freq, head, self.heads,
                Int32(0), eff_rows, warp_idx, lane, 4, self.mrope_section,
            )


class _Hy4QAbsorbMmaFused:
    """Row-tiled TMA Tensor-Core BF16 batched GEMM + fused tail-64 RoPE on n_tile==0."""

    tile_k = 64
    buffer_align_bytes = 1024

    def __init__(self, *, heads: int, warp_m: int, warp_n: int, tile_n: int, mrope_section: tuple, num_stages: int = 3):
        self.heads = int(heads)
        self.mrope_section = mrope_section
        self.n = 512
        self.k = 192
        self.a_row = self.heads * 256
        self.a_batch = 256
        self.o_row = self.heads * 576
        self.o_batch = 576
        self.warp_m = int(warp_m)
        self.warp_n = int(warp_n)
        self.num_compute_warps = self.warp_m * self.warp_n
        self.producer_warp = self.num_compute_warps
        self.num_threads = 32 * (self.num_compute_warps + 1)
        self.tile_m = 16 * self.warp_m
        self.tile_n = int(tile_n)
        self.num_stages = int(num_stages)
        self.k_tiles = self.k // self.tile_k
        self.n_tiles = self.n // self.tile_n

    def _tiled_mma(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.warp_m, self.warp_n, 1),
            permutation_mnk=(self.tile_m, self.tile_n, 16),
        )

    def _smem_layouts(self):
        atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BFloat16, self.tile_k),
            BFloat16,
        )
        s_a = cute.tile_to_shape(atom, (self.tile_m, self.tile_k, self.num_stages), order=(0, 1, 2))
        s_b = cute.tile_to_shape(atom, (self.tile_n, self.tile_k, self.num_stages), order=(0, 1, 2))
        return s_a, s_b

    def _storage(self, s_a, s_b):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "mbar_ptr": cute.struct.MemRange[cutlass.Int64, self.num_stages * 2],
            "sA": cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s_a)], self.buffer_align_bytes],
            "sB": cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s_b)], self.buffer_align_bytes],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        a_t = cute.make_tensor(q_raw, cute.make_layout((rows, self.k, self.heads), stride=(self.a_row, 1, self.a_batch)))
        w_t = cute.make_tensor(w_uk, cute.make_layout((self.n, self.k, self.heads), stride=(self.k, 1, self.n * self.k)))
        o_t = cute.make_tensor(query, cute.make_layout((rows, self.n, self.heads), stride=(self.o_row, 1, self.o_batch)))
        s_a, s_b = self._smem_layouts()
        tiled_mma = self._tiled_mma()
        storage = self._storage(s_a, s_b)
        tma_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), a_t, cute.slice_(s_a, (None, None, 0)),
            (self.tile_m, self.tile_k), num_multicast=1,
        )
        tma_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w_t, cute.slice_(s_b, (None, None, 0)),
            (self.tile_n, self.tile_k), num_multicast=1,
        )
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(
                tma_tensor_a, tma_tensor_b, q_raw, positions, inv_freq, o_t,
                tma_a, tma_b, s_a, s_b, tiled_mma, storage, rows,
            ).launch(grid=(grid_m, self.n_tiles, self.heads), block=[self.num_threads, 1, 1], stream=stream, min_blocks_per_mp=1)
        else:
            self.kernel(
                tma_tensor_a, tma_tensor_b, q_raw, positions, inv_freq, o_t,
                tma_a, tma_b, s_a, s_b, tiled_mma, storage, rows, live_rows_ptr,
            ).launch(grid=(grid_m, self.n_tiles, self.heads), block=[self.num_threads, 1, 1], stream=stream, min_blocks_per_mp=1)

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q_raw, w_uk, positions, inv_freq, query, rows, stream)

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        q_raw_ptr: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        output: cute.Tensor,
        tma_atom_a: cute.CopyAtom,
        tma_atom_b: cute.CopyAtom,
        s_a_layout: cute.ComposedLayout,
        s_b_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        num_tokens: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, n_tile, batch = cute.arch.block_idx()
        eff_tokens = load_live_rows(num_tokens, live_rows_ptr) if cutlass.const_expr(live_rows_ptr is not None) else num_tokens
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(m_tile) * Int32(self.tile_m) >= eff_tokens:
                exit_thread()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        s_a = storage.sA.get_tensor(s_a_layout.outer, swizzle=s_a_layout.inner)
        s_b = storage.sB.get_tensor(s_b_layout.outer, swizzle=s_b_layout.inner)
        tma_bytes = (self.tile_m + self.tile_n) * self.tile_k * BFloat16.width // 8
        load_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_compute_warps),
            tx_count=tma_bytes,
            barrier_storage=storage.mbar_ptr.data_ptr(),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        cute.arch.sync_threads()
        g_a = cute.local_tile(source, (self.tile_m, self.tile_k), (None, None, None))
        g_b = cute.local_tile(weight, (self.tile_n, self.tile_k), (None, None, None))
        cta_layout = cute.make_layout(1)
        t_as, t_ag = cpasync.tma_partition(tma_atom_a, 0, cta_layout, cute.group_modes(s_a, 0, 2), cute.group_modes(g_a, 0, 2))
        t_bs, t_bg = cpasync.tma_partition(tma_atom_b, 0, cta_layout, cute.group_modes(s_b, 0, 2), cute.group_modes(g_b, 0, 2))
        if warp_idx < Int32(self.num_compute_warps):
            consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
            thr_mma = tiled_mma.get_slice(tidx)
            t_csa = thr_mma.partition_A(s_a)
            t_csb = thr_mma.partition_B(s_b)
            t_cra = thr_mma.make_fragment_A(t_csa[None, None, None, 0])
            t_crb = thr_mma.make_fragment_B(t_csb[None, None, None, 0])
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.tile_m, self.tile_n)), Float32)
            acc.fill(0.0)
            copy_a = cute.make_tiled_copy_A(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16),
                tiled_mma,
            ).get_slice(tidx)
            copy_b = cute.make_tiled_copy_B(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16),
                tiled_mma,
            ).get_slice(tidx)
            t_ssa = copy_a.partition_S(s_a)
            t_ssb = copy_b.partition_S(s_b)
            for _k in cutlass.range(self.k_tiles, unroll_full=False):
                load_pipeline.consumer_wait(consumer_state)
                shared_a = t_ssa[None, None, None, consumer_state.index]
                shared_b = t_ssb[None, None, None, consumer_state.index]
                target_a = copy_a.retile(t_cra)
                target_b = copy_b.retile(t_crb)
                cute.copy(copy_a, shared_a[None, None, 0], target_a[None, None, 0])
                cute.copy(copy_b, shared_b[None, None, 0], target_b[None, None, 0])
                for kk in cutlass.range_constexpr(cute.size(shared_a.shape[2])):
                    if kk < cute.size(shared_a.shape[2]) - 1:
                        cute.copy(copy_a, shared_a[None, None, kk + 1], target_a[None, None, kk + 1])
                        cute.copy(copy_b, shared_b[None, None, kk + 1], target_b[None, None, kk + 1])
                    cute.gemm(thr_mma, acc, t_cra[None, None, kk], t_crb[None, None, kk], acc)
                cute.arch.fence_view_async_shared()
                load_pipeline.consumer_release(consumer_state)
                consumer_state.advance()
            coordinates = thr_mma.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n)))
            base = Int64(output.iterator.toint())
            for pair in cutlass.range_constexpr(cute.size(acc) // 2):
                coord = coordinates[2 * pair]
                token = m_tile * Int32(self.tile_m) + coord[0]
                column = n_tile * Int32(self.tile_n) + coord[1]
                if token < eff_tokens:
                    at = (Int64(token) * Int64(self.o_row) + Int64(batch) * Int64(self.o_batch) + Int64(column)) * Int64(2)
                    st_global_u32(base + at, pack_f32x2_to_bfloat2(acc[2 * pair], acc[2 * pair + 1]))
            if Int32(n_tile) == Int32(0):
                row_start = Int32(m_tile) * Int32(self.tile_m)
                row_end = row_start + Int32(self.tile_m)
                if row_end > eff_tokens:
                    row_end = eff_tokens
                _apply_tail_rope_rows(
                    Int64(q_raw_ptr.toint()), base, positions, inv_freq, Int64(batch), self.heads,
                    row_start, row_end, Int32(warp_idx), Int32(lane), self.num_compute_warps, self.mrope_section,
                )
        elif warp_idx == Int32(self.producer_warp):
            producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
            for k_tile in cutlass.range(self.k_tiles, unroll_full=False):
                load_pipeline.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_a, t_ag[(None, m_tile, k_tile, batch)], t_as[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                cute.copy(
                    tma_atom_b, t_bg[(None, n_tile, k_tile, batch)], t_bs[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                load_pipeline.producer_commit(producer_state)
                producer_state.advance()
            load_pipeline.producer_tail(producer_state)


class _Hy4Tp1QAbsorb:
    def __init__(self, g: Hy4MlaGeometry):
        h = g.heads
        self.mma16 = _Hy4QAbsorbCoalescedMma(heads=h, num_m_tiles=1, mrope_section=g.mrope_section)
        self.mma32 = _Hy4QAbsorbCoalescedMma(heads=h, num_m_tiles=2, mrope_section=g.mrope_section)
        self.mma64 = _Hy4QAbsorbCoalescedMma(heads=h, num_m_tiles=4, mrope_section=g.mrope_section)
        self.mma_prefill = _Hy4QAbsorbMmaFused(
            heads=h, warp_m=4, warp_n=1, tile_n=128, mrope_section=g.mrope_section,
        )

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        # Use one uniform m16n8k16 MMA reduction order across all rows 1..4096 so
        # decode (M=1) and speculative verify (M=2..64) match bitwise.
        if rows > Int32(0):
            if rows <= Int32(16):
                self.mma16._launch(q_raw, w_uk, positions, inv_freq, query, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(32):
                self.mma32._launch(q_raw, w_uk, positions, inv_freq, query, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(64):
                self.mma64._launch(q_raw, w_uk, positions, inv_freq, query, rows, stream, live_rows_ptr=live_rows_ptr)
            else:
                self.mma_prefill._launch(q_raw, w_uk, positions, inv_freq, query, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q_raw, w_uk, positions, inv_freq, query, rows, stream)


# ---------------------------------------------------------------------------
# Fused Sink-Gate-UV: attn @ W_UV^T * sigmoid(lse - sink) * sigmoid(gate)
# ---------------------------------------------------------------------------


class _Hy4SinkGateUvGemvFused:
    """Coalesced 512B/warp streaming BF16 GEMV + STACK:0 fused sink & gate for rows <= 4.

    256 threads (8 warps) = 8 output columns/CTA (32 lanes/col = 512B contiguous = 4 full
    128B cache lines per load, both loads issued up front). Grid ``(32, heads, 1)`` = 1024/2048 CTAs.
    """

    def __init__(self, heads: int):
        self.heads = int(heads)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "a_s": cute.struct.Align[cute.struct.MemRange[Uint32, 4 * 256], 16],
            "sink_s": cute.struct.Align[cute.struct.MemRange[Float32, 4], 16],
            "out_s": cute.struct.Align[cute.struct.MemRange[Float32, 32], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(attn, w_uv, gate, lse, sink, out, rows).launch(
            grid=(32, self.heads, 1), block=(256, 1, 1), stream=stream
        )

    @cute.jit
    def _accum_rows(
        self,
        acc: cute.Tensor,
        w0: cute.Tensor,
        w1: cute.Tensor,
        a_s_addr: Int32,
        lane: Int32,
        live: cutlass.Constexpr,
    ):
        lane_off = lane * Int32(16)
        for m in cutlass.range_constexpr(live):
            row_off = Int32(m * 1024) + lane_off
            a = acc[m]
            x0 = ld_shared_v4_u32(a_s_addr + row_off)
            for j in cutlass.range_constexpr(4):
                a = a + w0[2 * j] * _bf16_lo(x0[j]) + w0[2 * j + 1] * _bf16_hi(x0[j])
            x1 = ld_shared_v4_u32(a_s_addr + row_off + Int32(512))
            for j in cutlass.range_constexpr(4):
                a = a + w1[2 * j] * _bf16_lo(x1[j]) + w1[2 * j + 1] * _bf16_hi(x1[j])
            acc[m] = a

    @cute.kernel
    def kernel(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
    ):
        n_tile = Int32(cute.arch.block_idx()[0])
        head = Int64(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_idx = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        a_s_addr = shared_ptr_to_u32(st.a_s.data_ptr())
        sink_s = st.sink_s.get_tensor(cute.make_layout((4,)))
        out_s = st.out_s.get_tensor(cute.make_layout((4, 8), stride=(8, 1)))

        attn_base = Int64(attn.toint())
        total_vecs = rows * Int32(64)
        v_idx = tid
        while v_idx < total_vecs:
            r = v_idx >> Int32(6)
            c16 = v_idx & Int32(63)
            src = attn_base + ((Int64(r) * Int64(self.heads) + head) * Int64(1024)) + Int64(c16) * Int64(16)
            u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
            st_shared_v4_u32(a_s_addr + r * Int32(1024) + c16 * Int32(16), u0, u1, u2, u3)
            v_idx = v_idx + Int32(256)
        if tid < rows:
            rh = Int64(tid) * Int64(self.heads) + head
            sink_s[tid] = _fast_sigmoid(Float32(lse[rh]) - Float32(sink[head]))
        cute.arch.sync_threads()

        col = Int64(n_tile * Int32(8) + warp_idx)
        w_addr = Int64(w_uv.toint()) + (head * Int64(256) + col) * Int64(1024) + Int64(lane) * Int64(16)
        wv0 = _ld_stream(w_addr)
        wv1 = _ld_stream(w_addr + Int64(512))
        w0 = cute.make_rmem_tensor((8,), Float32)
        w1 = cute.make_rmem_tensor((8,), Float32)
        for j in cutlass.range_constexpr(4):
            w0[2 * j] = _bf16_lo(wv0[j])
            w0[2 * j + 1] = _bf16_hi(wv0[j])
            w1[2 * j] = _bf16_lo(wv1[j])
            w1[2 * j + 1] = _bf16_hi(wv1[j])

        acc = cute.make_rmem_tensor((4,), Float32)
        for m in cutlass.range_constexpr(4):
            acc[m] = Float32(0.0)

        if rows == Int32(1):
            self._accum_rows(acc, w0, w1, a_s_addr, lane, 1)
        elif rows == Int32(2):
            self._accum_rows(acc, w0, w1, a_s_addr, lane, 2)
        elif rows == Int32(3):
            self._accum_rows(acc, w0, w1, a_s_addr, lane, 3)
        else:
            self._accum_rows(acc, w0, w1, a_s_addr, lane, 4)

        for m in cutlass.range_constexpr(4):
            if Int32(m) < rows:
                v = _warp_sum(acc[m])
                if lane == Int32(0):
                    out_s[m, warp_idx] = v
        cute.arch.sync_threads()

        if tid < rows * Int32(4):
            m = tid >> Int32(2)
            c2 = (tid & Int32(3)) * Int32(2)
            col0 = Int64(n_tile * Int32(8) + c2)
            byte_off = ((Int64(m) * Int64(self.heads) + head) * Int64(256) + col0) * Int64(2)
            g_packed = ld_global_nc_u32(Int64(gate.toint()) + byte_off)
            sc = sink_s[m]
            s0 = _fast_sigmoid(_bf16_lo(g_packed))
            s1 = _fast_sigmoid(_bf16_hi(g_packed))
            st_global_u32(
                Int64(out.toint()) + byte_off,
                pack_f32x2_to_bfloat2(out_s[m, c2] * sc * s0, out_s[m, c2 + Int32(1)] * sc * s1),
            )


class _Hy4SinkGateUvCoalescedMma:
    """100%-coalesced 256B-line software-pipelined TC BF16 GEMM + fused sink & gate for rows 1..64.

    128 threads (4 warps: 2 col-tiles x 2 K-halves) own 16 output columns -> 1024 CTAs (H=64),
    512 CTAs (H=32). Double-buffered sB[2] + software-pipelined 256B contiguous `_ld_stream` loads
    overlap DRAM weight fetches 100% with m16n8k16 Tensor Core math (13-26 KB SMEM -> 3-7 CTAs/SM).
    """

    k_tile = 128
    k_tiles = 4
    k_tile_vecs = 16       # 128 BF16 / 8 = 16 x 16B vectors per row
    row_stride_bytes = 272  # 128 * 2 + 16 pad (68 % 32 == 4 banks -> 0 conflicts on ldmatrix)
    sb_stage_bytes = 16 * 272  # 4,352 B

    def __init__(self, heads: int, num_m_tiles: int):
        self.heads = int(heads)
        self.num_m_tiles = int(num_m_tiles)
        self.tile_m = 16 * self.num_m_tiles
        self.num_threads = 128
        self.cols_per_cta = 16
        self.n_tiles = 256 // self.cols_per_cta  # 16 -> 1024 CTAs (H=64), 512 (H=32)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "sA": cute.struct.Align[cute.struct.MemRange[Uint8, self.tile_m * self.row_stride_bytes], 128],
            "sB": cute.struct.Align[cute.struct.MemRange[Uint8, 2 * self.sb_stage_bytes], 128],
            "sink_s": cute.struct.Align[cute.struct.MemRange[Float32, self.tile_m], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        live_rows_max: Int32 | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(attn, w_uv, gate, lse, sink, out, rows).launch(
                grid=(self.n_tiles, self.heads, 1), block=(self.num_threads, 1, 1), stream=stream
            )
        elif cutlass.const_expr(live_rows_max is None):
            self.kernel(attn, w_uv, gate, lse, sink, out, rows, live_rows_ptr).launch(
                grid=(self.n_tiles, self.heads, 1), block=(self.num_threads, 1, 1), stream=stream
            )
        else:
            self.kernel(attn, w_uv, gate, lse, sink, out, rows, live_rows_ptr, live_rows_max).launch(
                grid=(self.n_tiles, self.heads, 1), block=(self.num_threads, 1, 1), stream=stream
            )

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, w_uv, gate, lse, sink, out, rows, stream)

    @cute.kernel
    def kernel(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
        live_rows_max: Int32 | None = None,
    ):
        eff_rows = load_live_rows(rows, live_rows_ptr) if cutlass.const_expr(live_rows_ptr is not None) else rows
        if cutlass.const_expr(live_rows_ptr is not None):
            if eff_rows <= Int32(0):
                exit_thread()
            if cutlass.const_expr(live_rows_max is not None):
                if eff_rows > live_rows_max:
                    exit_thread()
        n_tile = Int32(cute.arch.block_idx()[0])
        head = Int64(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_idx = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        w_n = warp_idx & Int32(1)   # 0 -> cols 0..7, 1 -> cols 8..15
        w_k = warp_idx >> Int32(1)  # 0 -> k 0..63, 1 -> k 64..127

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        sA_addr = shared_ptr_to_u32(st.sA.data_ptr())
        sB_base = shared_ptr_to_u32(st.sB.data_ptr())
        sink_s = st.sink_s.get_tensor(cute.make_layout((self.tile_m,)))

        if tid < eff_rows:
            rh = Int64(tid) * Int64(self.heads) + head
            sink_s[tid] = _fast_sigmoid(Float32(lse[rh]) - Float32(sink[head]))

        attn_base = Int64(attn.toint())
        # 128 threads = 8 cols (c8) x 16 lanes (256B contiguous = 2 full 128B cache lines!).
        c8 = tid >> Int32(4)    # 0..7
        k16 = tid & Int32(15)   # 0..15
        col0 = Int64(n_tile * Int32(16) + c8)
        w_ptr0 = Int64(w_uv.toint()) + (head * Int64(256) + col0) * Int64(1024) + Int64(k16) * Int64(16)
        w_ptr1 = w_ptr0 + Int64(8 * 1024)
        sb_off0 = c8 * Int32(self.row_stride_bytes) + k16 * Int32(16)
        sb_off1 = sb_off0 + Int32(8 * self.row_stride_bytes)

        # Prime kt = 0: issue 256B coalesced weight loads + stage sA(kt=0).
        bw0 = _ld_stream(w_ptr0)
        bw1 = _ld_stream(w_ptr1)
        total_vecs = eff_rows * Int32(self.k_tile_vecs)
        v_idx = tid
        while v_idx < total_vecs:
            r = v_idx >> Int32(4)
            c16 = v_idx & Int32(15)
            src = attn_base + ((Int64(r) * Int64(self.heads) + head) * Int64(1024)) + Int64(c16) * Int64(16)
            u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
            st_shared_v4_u32(sA_addr + r * Int32(self.row_stride_bytes) + c16 * Int32(16), u0, u1, u2, u3)
            v_idx = v_idx + Int32(128)
        st_shared_v4_u32(sB_base + sb_off0, bw0[0], bw0[1], bw0[2], bw0[3])
        st_shared_v4_u32(sB_base + sb_off1, bw1[0], bw1[1], bw1[2], bw1[3])
        cute.arch.sync_threads()

        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col_byte = (lane >> Int32(4)) * Int32(16)
        b_row = w_n * Int32(8) + (lane & Int32(7))
        b_col_byte = ((lane >> Int32(3)) & Int32(1)) * Int32(16)
        wk_byte_off = w_k * Int32(128)
        sA_lane_base = sA_addr + a_row * Int32(self.row_stride_bytes) + wk_byte_off + a_col_byte
        sB_lane_off = b_row * Int32(self.row_stride_bytes) + wk_byte_off + b_col_byte

        acc = cute.make_rmem_tensor((self.num_m_tiles * 4,), Float32)
        for i in cutlass.range_constexpr(self.num_m_tiles * 4):
            acc[i] = Float32(0.0)

        for kt in cutlass.range_constexpr(4):
            cur_sb = sB_base + Int32((kt & 1) * self.sb_stage_bytes)
            # Prefetch next K-tile's 256B coalesced weights into registers while computing kt!
            if cutlass.const_expr(kt < 3):
                nxt_off: cutlass.Constexpr = (kt + 1) * 256
                bw0 = _ld_stream(w_ptr0 + Int64(nxt_off))
                bw1 = _ld_stream(w_ptr1 + Int64(nxt_off))

            for ks in cutlass.range_constexpr(4):
                b0, b1 = ldmatrix_m8n8x2_b16(cur_sb + sB_lane_off + Int32(ks * 32))
                for mt in cutlass.range_constexpr(self.num_m_tiles):
                    if cutlass.const_expr(live_rows_ptr is None) or Int32(mt * 16) < eff_rows:
                        bi: cutlass.Constexpr = mt * 4
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                            sA_lane_base + Int32(mt * 16 * self.row_stride_bytes + ks * 32)
                        )
                        d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                            acc[bi + 0], acc[bi + 1], acc[bi + 2], acc[bi + 3],
                            a0, a1, a2, a3, b0, b1,
                        )
                        acc[bi + 0] = d0
                        acc[bi + 1] = d1
                        acc[bi + 2] = d2
                        acc[bi + 3] = d3

            if cutlass.const_expr(kt < 3):
                nxt_sb = sB_base + Int32(((kt + 1) & 1) * self.sb_stage_bytes)
                st_shared_v4_u32(nxt_sb + sb_off0, bw0[0], bw0[1], bw0[2], bw0[3])
                st_shared_v4_u32(nxt_sb + sb_off1, bw1[0], bw1[1], bw1[2], bw1[3])
                cute.arch.sync_threads()
                nxt_k_byte: cutlass.Constexpr = (kt + 1) * 256
                v_idx = tid
                while v_idx < total_vecs:
                    r = v_idx >> Int32(4)
                    c16 = v_idx & Int32(15)
                    src = (
                        attn_base
                        + ((Int64(r) * Int64(self.heads) + head) * Int64(1024))
                        + Int64(nxt_k_byte)
                        + Int64(c16) * Int64(16)
                    )
                    u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
                    st_shared_v4_u32(sA_addr + r * Int32(self.row_stride_bytes) + c16 * Int32(16), u0, u1, u2, u3)
                    v_idx = v_idx + Int32(128)
                cute.arch.sync_threads()

        # Fold K-half w_k==1 into w_k==0 inside dead sB (4096 B max <= 8704 B) in full FP32.
        cute.arch.sync_threads()
        if w_k == Int32(1):
            for mt in cutlass.range_constexpr(self.num_m_tiles):
                bi: cutlass.Constexpr = mt * 4
                red_off = ((Int32(mt * 2) + w_n) * Int32(32) + lane) * Int32(16)
                st_shared_v4_f32(sB_base + red_off, acc[bi + 0], acc[bi + 1], acc[bi + 2], acc[bi + 3])
        cute.arch.sync_threads()

        if w_k == Int32(0):
            gate_base = Int64(gate.toint())
            out_base = Int64(out.toint())
            out_col = Int64(n_tile * Int32(16) + w_n * Int32(8) + ltid * Int32(2))
            for mt in cutlass.range_constexpr(self.num_m_tiles):
                bi: cutlass.Constexpr = mt * 4
                red_off = ((Int32(mt * 2) + w_n) * Int32(32) + lane) * Int32(16)
                p0, p1, p2, p3 = ld_shared_v4_f32(sB_base + red_off)
                r0 = Int32(mt * 16) + gid
                r1 = r0 + Int32(8)
                if r0 < eff_rows:
                    at0 = ((Int64(r0) * Int64(self.heads) + head) * Int64(256) + out_col) * Int64(2)
                    g_p = ld_global_nc_u32(gate_base + at0)
                    sc = sink_s[r0]
                    s0 = _fast_sigmoid(_bf16_lo(g_p))
                    s1 = _fast_sigmoid(_bf16_hi(g_p))
                    st_global_u32(
                        out_base + at0,
                        pack_f32x2_to_bfloat2((acc[bi + 0] + p0) * sc * s0, (acc[bi + 1] + p1) * sc * s1),
                    )
                if r1 < eff_rows:
                    at1 = ((Int64(r1) * Int64(self.heads) + head) * Int64(256) + out_col) * Int64(2)
                    g_p = ld_global_nc_u32(gate_base + at1)
                    sc = sink_s[r1]
                    s0 = _fast_sigmoid(_bf16_lo(g_p))
                    s1 = _fast_sigmoid(_bf16_hi(g_p))
                    st_global_u32(
                        out_base + at1,
                        pack_f32x2_to_bfloat2((acc[bi + 2] + p2) * sc * s0, (acc[bi + 3] + p3) * sc * s1),
                    )


class _Hy4SinkGateUvMmaFused:
    """Row-tiled TMA Tensor-Core BF16 batched GEMM + fused sink & gate epilogue."""

    tile_k = 64
    buffer_align_bytes = 1024

    def __init__(self, *, heads: int, warp_m: int, warp_n: int, tile_n: int, num_stages: int = 3):
        self.heads = int(heads)
        self.n = 256
        self.k = 512
        self.a_row = self.heads * 512
        self.a_batch = 512
        self.o_row = self.heads * 256
        self.o_batch = 256
        self.warp_m = int(warp_m)
        self.warp_n = int(warp_n)
        self.num_compute_warps = self.warp_m * self.warp_n
        self.producer_warp = self.num_compute_warps
        self.num_threads = 32 * (self.num_compute_warps + 1)
        self.tile_m = 16 * self.warp_m
        self.tile_n = int(tile_n)
        self.num_stages = int(num_stages)
        self.k_tiles = self.k // self.tile_k
        self.n_tiles = self.n // self.tile_n

    def _tiled_mma(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.warp_m, self.warp_n, 1),
            permutation_mnk=(self.tile_m, self.tile_n, 16),
        )

    def _smem_layouts(self):
        atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BFloat16, self.tile_k),
            BFloat16,
        )
        s_a = cute.tile_to_shape(atom, (self.tile_m, self.tile_k, self.num_stages), order=(0, 1, 2))
        s_b = cute.tile_to_shape(atom, (self.tile_n, self.tile_k, self.num_stages), order=(0, 1, 2))
        return s_a, s_b

    def _storage(self, s_a, s_b):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "mbar_ptr": cute.struct.MemRange[cutlass.Int64, self.num_stages * 2],
            "sink_s": cute.struct.Align[cute.struct.MemRange[Float32, self.tile_m], 16],
            "sA": cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s_a)], self.buffer_align_bytes],
            "sB": cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s_b)], self.buffer_align_bytes],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        live_rows_min: Int32 | None = None,
    ):
        a_t = cute.make_tensor(attn, cute.make_layout((rows, self.k, self.heads), stride=(self.a_row, 1, self.a_batch)))
        w_t = cute.make_tensor(w_uv, cute.make_layout((self.n, self.k, self.heads), stride=(self.k, 1, self.n * self.k)))
        o_t = cute.make_tensor(out, cute.make_layout((rows, self.n, self.heads), stride=(self.o_row, 1, self.o_batch)))
        s_a, s_b = self._smem_layouts()
        tiled_mma = self._tiled_mma()
        storage = self._storage(s_a, s_b)
        tma_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), a_t, cute.slice_(s_a, (None, None, 0)),
            (self.tile_m, self.tile_k), num_multicast=1,
        )
        tma_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w_t, cute.slice_(s_b, (None, None, 0)),
            (self.tile_n, self.tile_k), num_multicast=1,
        )
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(
                tma_tensor_a, tma_tensor_b, gate, lse, sink, o_t,
                tma_a, tma_b, s_a, s_b, tiled_mma, storage, rows,
            ).launch(grid=(grid_m, self.n_tiles, self.heads), block=[self.num_threads, 1, 1], stream=stream, min_blocks_per_mp=1)
        elif cutlass.const_expr(live_rows_min is None):
            self.kernel(
                tma_tensor_a, tma_tensor_b, gate, lse, sink, o_t,
                tma_a, tma_b, s_a, s_b, tiled_mma, storage, rows, live_rows_ptr,
            ).launch(grid=(grid_m, self.n_tiles, self.heads), block=[self.num_threads, 1, 1], stream=stream, min_blocks_per_mp=1)
        else:
            self.kernel(
                tma_tensor_a, tma_tensor_b, gate, lse, sink, o_t,
                tma_a, tma_b, s_a, s_b, tiled_mma, storage, rows, live_rows_ptr, live_rows_min,
            ).launch(grid=(grid_m, self.n_tiles, self.heads), block=[self.num_threads, 1, 1], stream=stream, min_blocks_per_mp=1)

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, w_uv, gate, lse, sink, out, rows, stream)

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        output: cute.Tensor,
        tma_atom_a: cute.CopyAtom,
        tma_atom_b: cute.CopyAtom,
        s_a_layout: cute.ComposedLayout,
        s_b_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        num_tokens: Int32,
        live_rows_ptr: cute.Pointer | None = None,
        live_rows_min: Int32 | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, n_tile, batch = cute.arch.block_idx()
        eff_tokens = load_live_rows(num_tokens, live_rows_ptr) if cutlass.const_expr(live_rows_ptr is not None) else num_tokens
        if cutlass.const_expr(live_rows_ptr is not None):
            if cutlass.const_expr(live_rows_min is not None):
                if eff_tokens < live_rows_min:
                    exit_thread()
            if Int32(m_tile) * Int32(self.tile_m) >= eff_tokens:
                exit_thread()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        s_a = storage.sA.get_tensor(s_a_layout.outer, swizzle=s_a_layout.inner)
        s_b = storage.sB.get_tensor(s_b_layout.outer, swizzle=s_b_layout.inner)
        sink_s = storage.sink_s.get_tensor(cute.make_layout((self.tile_m,)))
        tma_bytes = (self.tile_m + self.tile_n) * self.tile_k * BFloat16.width // 8
        load_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_compute_warps),
            tx_count=tma_bytes,
            barrier_storage=storage.mbar_ptr.data_ptr(),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        cute.arch.sync_threads()
        g_a = cute.local_tile(source, (self.tile_m, self.tile_k), (None, None, None))
        g_b = cute.local_tile(weight, (self.tile_n, self.tile_k), (None, None, None))
        cta_layout = cute.make_layout(1)
        t_as, t_ag = cpasync.tma_partition(tma_atom_a, 0, cta_layout, cute.group_modes(s_a, 0, 2), cute.group_modes(g_a, 0, 2))
        t_bs, t_bg = cpasync.tma_partition(tma_atom_b, 0, cta_layout, cute.group_modes(s_b, 0, 2), cute.group_modes(g_b, 0, 2))
        if warp_idx < Int32(self.num_compute_warps):
            consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
            thr_mma = tiled_mma.get_slice(tidx)
            t_csa = thr_mma.partition_A(s_a)
            t_csb = thr_mma.partition_B(s_b)
            t_cra = thr_mma.make_fragment_A(t_csa[None, None, None, 0])
            t_crb = thr_mma.make_fragment_B(t_csb[None, None, None, 0])
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.tile_m, self.tile_n)), Float32)
            acc.fill(0.0)
            copy_a = cute.make_tiled_copy_A(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16),
                tiled_mma,
            ).get_slice(tidx)
            copy_b = cute.make_tiled_copy_B(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16),
                tiled_mma,
            ).get_slice(tidx)
            t_ssa = copy_a.partition_S(s_a)
            t_ssb = copy_b.partition_S(s_b)
            for _k in cutlass.range(self.k_tiles, unroll_full=False):
                load_pipeline.consumer_wait(consumer_state)
                shared_a = t_ssa[None, None, None, consumer_state.index]
                shared_b = t_ssb[None, None, None, consumer_state.index]
                target_a = copy_a.retile(t_cra)
                target_b = copy_b.retile(t_crb)
                cute.copy(copy_a, shared_a[None, None, 0], target_a[None, None, 0])
                cute.copy(copy_b, shared_b[None, None, 0], target_b[None, None, 0])
                for kk in cutlass.range_constexpr(cute.size(shared_a.shape[2])):
                    if kk < cute.size(shared_a.shape[2]) - 1:
                        cute.copy(copy_a, shared_a[None, None, kk + 1], target_a[None, None, kk + 1])
                        cute.copy(copy_b, shared_b[None, None, kk + 1], target_b[None, None, kk + 1])
                    cute.gemm(thr_mma, acc, t_cra[None, None, kk], t_crb[None, None, kk], acc)
                cute.arch.fence_view_async_shared()
                load_pipeline.consumer_release(consumer_state)
                consumer_state.advance()

            if Int32(tidx) < Int32(self.tile_m):
                tok_s = Int32(m_tile) * Int32(self.tile_m) + Int32(tidx)
                sc_val = Float32(0.0)
                if tok_s < eff_tokens:
                    rh = Int64(tok_s) * Int64(self.heads) + Int64(batch)
                    lse_val = Float32(lse[rh])
                    sink_val = Float32(sink[Int64(batch)])
                    sc_val = _fast_sigmoid(lse_val - sink_val)
                sink_s[Int32(tidx)] = sc_val
            cute.arch.barrier(barrier_id=1, number_of_threads=32 * self.num_compute_warps)

            coordinates = thr_mma.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n)))
            out_base = Int64(output.iterator.toint())
            gate_base = Int64(gate.toint())
            for pair in cutlass.range_constexpr(cute.size(acc) // 2):
                coord = coordinates[2 * pair]
                token = m_tile * Int32(self.tile_m) + coord[0]
                column = n_tile * Int32(self.tile_n) + coord[1]
                if token < eff_tokens:
                    at = (Int64(token) * Int64(self.o_row) + Int64(batch) * Int64(self.o_batch) + Int64(column)) * Int64(2)
                    g_packed = ld_global_nc_u32(gate_base + at)
                    g0 = _bf16_lo(g_packed)
                    g1 = _bf16_hi(g_packed)
                    sc = sink_s[coord[0]]
                    s0 = _fast_sigmoid(g0)
                    s1 = _fast_sigmoid(g1)
                    st_global_u32(
                        out_base + at,
                        pack_f32x2_to_bfloat2(acc[2 * pair] * sc * s0, acc[2 * pair + 1] * sc * s1),
                    )
        elif warp_idx == Int32(self.producer_warp):
            producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
            for k_tile in cutlass.range(self.k_tiles, unroll_full=False):
                load_pipeline.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_a, t_ag[(None, m_tile, k_tile, batch)], t_as[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                cute.copy(
                    tma_atom_b, t_bg[(None, n_tile, k_tile, batch)], t_bs[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                load_pipeline.producer_commit(producer_state)
                producer_state.advance()
            load_pipeline.producer_tail(producer_state)


class _Hy4Tp1SinkGateUv:
    def __init__(self, g: Hy4MlaGeometry):
        h = g.heads
        self.mma16 = _Hy4SinkGateUvCoalescedMma(heads=h, num_m_tiles=1)
        self.mma32 = _Hy4SinkGateUvCoalescedMma(heads=h, num_m_tiles=2)
        self.mma64 = _Hy4SinkGateUvCoalescedMma(heads=h, num_m_tiles=4)
        self.mma_prefill = _Hy4SinkGateUvMmaFused(heads=h, warp_m=4, warp_n=1, tile_n=64)

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        # Use one uniform 2-way K-split m16n8k16 MMA reduction order across all
        # decode/verify widths (rows 1..64) so decode and verify match bitwise.
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                if rows <= Int32(16):
                    self.mma16._launch(attn, w_uv, gate, lse, sink, out, rows, stream)
                elif rows <= Int32(32):
                    self.mma32._launch(attn, w_uv, gate, lse, sink, out, rows, stream)
                elif rows <= Int32(64):
                    self.mma64._launch(attn, w_uv, gate, lse, sink, out, rows, stream)
                else:
                    self.mma_prefill._launch(attn, w_uv, gate, lse, sink, out, rows, stream)
            else:
                if rows <= Int32(16):
                    self.mma16._launch(attn, w_uv, gate, lse, sink, out, rows, stream, live_rows_ptr=live_rows_ptr)
                elif rows <= Int32(32):
                    self.mma32._launch(attn, w_uv, gate, lse, sink, out, rows, stream, live_rows_ptr=live_rows_ptr)
                else:
                    # Single call site for mma64 so CuTe DSL emits it once: serves
                    # buckets 33..64 directly, and for buckets > 64 pairs with
                    # mma_prefill via disjoint device-side live_rows guards
                    # (mma64: 1..64, mma_prefill: >=65) to preserve exact-row bitwise parity.
                    run_prefill = Int32(0)
                    mma64_max_live = rows
                    if rows > Int32(64):
                        run_prefill = Int32(1)
                        mma64_max_live = Int32(64)
                    self.mma64._launch(
                        attn, w_uv, gate, lse, sink, out, rows, stream,
                        live_rows_ptr=live_rows_ptr, live_rows_max=mma64_max_live,
                    )
                    if run_prefill != Int32(0):
                        self.mma_prefill._launch(
                            attn, w_uv, gate, lse, sink, out, rows, stream,
                            live_rows_ptr=live_rows_ptr, live_rows_min=Int32(65),
                        )

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, w_uv, gate, lse, sink, out, rows, stream)


# ---------------------------------------------------------------------------
# Fast double-buffered raw-FP8-DS MLA Attention for Hy4-flash (hpb=16 / hpb=32)
# ---------------------------------------------------------------------------


class _Hy4GateMul:
    """Apply sigmoid(gate) to UV output when sink was already folded by lse_combine2."""

    def __init__(self, heads: int, v_dim: int = 256):
        self.heads = heads
        self.v_dim = v_dim

    @cute.jit
    def _launch(
        self,
        uv: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(uv, gate, out).launch(
                grid=(rows, self.heads, 1), block=(self.v_dim, 1, 1), stream=stream
            )
        else:
            if rows > Int32(0):
                self.kernel(uv, gate, out, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(self.v_dim, 1, 1), stream=stream
                )

    @cute.jit
    def __call__(
        self,
        uv: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(uv, gate, out, rows, stream)

    @cute.kernel
    def kernel(
        self,
        uv: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0])
        head = Int64(cute.arch.block_idx()[1])
        d = Int64(cute.arch.thread_idx()[0])
        rh = row * Int64(self.heads) + head
        idx = rh * Int64(self.v_dim) + d
        g_val = Float32(gate[idx])
        g_sig = Float32(1.0) / (Float32(1.0) + cute.math.exp(-g_val, fastmath=False))
        out[idx] = (Float32(uv[idx]) * g_sig).to(BFloat16)


class _Hy4GateUv:
    def __init__(self, g: Hy4MlaGeometry):
        self.uv = BatchedBf16Gemm(
            n=256, k=512, batch=g.heads,
            a_row=g.heads * 512, a_batch=512,
            o_row=g.heads * 256, o_batch=256,
        )
        self.mul = _Hy4GateMul(g.heads, 256)

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.uv(attn, w_uv, out, rows, stream)
            self.mul(out, gate, out, rows, stream)
        else:
            if rows > Int32(0):
                self.uv(attn, w_uv, out, rows, stream, live_rows_ptr=live_rows_ptr)
                self.mul._launch(out, gate, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, w_uv, gate, out, rows, stream)


@dataclass(frozen=True)
class _FastDsaPartialSmemInfo:
    query_tile: int = 1
    kv_stages: int = 3
    heads_per_tile: int = 16
    candidates_per_chunk: int = 32
    math_warps_per_query: int = 8


class _Hy4DsaPartial:
    """Sink-free DSA partial over owned page_size=1 slots with base-2 FP32 LSE.

    Reads a [head_begin, head_begin + head_count) slice from the full 32-head query
    and writes compact [rows, head_count, 512] BF16 partial output plus base-2 FP32
    LSE [rows, head_count]. Empty rows (cache_seqlens[r] == 0) emit zero and -inf.
    """

    def __init__(
        self,
        g: Hy4MlaGeometry,
        *,
        head_begin: int,
        head_count: int,
        num_splits: int,
        heads_per_tile: int = 8,
        pv_f16: bool = True,
        use_warp8_tma: bool = True,
        qk_f16: bool | None = None,
        reg_q: bool | None = None,
        stages_override: int | None = None,
        live_rows: bool = False,
    ):
        self.g = g
        self.begin = int(head_begin)
        self.heads = int(head_count)
        self.splits = int(num_splits)
        self.use_warp8_tma = bool(use_warp8_tma)
        self.pv_f16 = bool(pv_f16)
        self.reg_q = (not self.use_warp8_tma) if reg_q is None else bool(reg_q)
        self.qk_f16 = False if self.reg_q else (self.use_warp8_tma if qk_f16 is None else (bool(qk_f16) and self.use_warp8_tma))
        self.stages_override = stages_override
        self.use_fast_i8 = (g.kv_layout.content_fmt == "i8")
        self.use_fast_bms = (g.kv_layout.content_fmt == "i4m")
        if self.use_fast_i8:
            self.smem = _FastDsaPartialSmemInfo(kv_stages=2 if self.reg_q else 3)
            chunks_total = (2048 + self.smem.candidates_per_chunk - 1) // self.smem.candidates_per_chunk
            self.chunks_per_split = (chunks_total + self.splits - 1) // self.splits
            self.forward = _Hy4I8MlaForward(
                total_q_heads=g.heads,
                head_begin=self.begin,
                num_heads=self.heads,
                hpb=16,
                bi=32,
                page_size=1,
                window_size=None,
                max_splits=self.splits,
                kv_layout=g.kv_layout,
                base2_lse=True,
                emit_zero_on_empty=True,
                pv_f16=self.pv_f16,
                use_warp8_tma=self.use_warp8_tma,
                qk_f16=self.qk_f16,
                reg_q=self.reg_q,
                stages_override=self.stages_override,
            )
            self.merge = _Hy4I8MergeKernel(
                heads=self.heads,
                max_splits=self.splits,
                value_dim=512,
                base2_lse=True,
            )
        elif self.use_fast_bms:
            hpb = 32 if (self.heads >= 32 and self.heads % 32 == 0) else 16
            self.smem = _FastDsaPartialSmemInfo(kv_stages=2, heads_per_tile=hpb)
            chunks_total = (2048 + self.smem.candidates_per_chunk - 1) // self.smem.candidates_per_chunk
            self.chunks_per_split = (chunks_total + self.splits - 1) // self.splits
            self.forward = _Hy4Fp8MlaForward(
                num_heads=self.heads,
                hpb=hpb,
                bi=32,
                page_size=1,
                window_size=None,
                max_splits=self.splits,
                kv_layout=g.kv_layout,
                bms_paged=True,
                total_q_heads=g.heads,
                head_begin=self.begin,
                base2_lse=True,
                emit_zero_on_empty=True,
            )
            self.merge = _Hy4I8MergeKernel(
                heads=self.heads,
                max_splits=self.splits,
                value_dim=512,
                base2_lse=True,
            )
        else:
            self.smem = make_smem_layout(query_tile=1, fp8=False, heads_per_tile=heads_per_tile)
            chunks_total = (2048 + self.smem.candidates_per_chunk - 1) // self.smem.candidates_per_chunk
            self.chunks_per_split = (chunks_total + self.splits - 1) // self.splits
            forward_cls = _LiveDenseMlaForwardKernel if live_rows else DenseMlaForwardKernel
            self.forward = forward_cls(
                layout=self.smem,
                page_size=1,
                num_heads=self.heads,
                num_splits=self.splits,
                chunks_per_split=self.chunks_per_split,
                query_tile=1,
                fp8=False,
                qk_dim=576,
                value_dim=512,
                window_size=None,
                noncausal_block=False,
                ds_mla_record=(g.kv_cache == "fp8"),
                kv_record_layout=g.kv_layout if g.is_int_kv else None,
                dynamic_split_chunks=True,
                singleton_requests=True,
            )
            self.merge = _ContextPartialMerge(self.heads, self.splits)

    @cute.jit
    def run_partial(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        stream: cuda.CUstream,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        g, h, s = self.g, self.heads, self.splits
        # Partial kernels only write base-2 partial_lse when active_splits > 1;
        # clamp to [2, s] so single-split natural-log final output can never leak onto the wire.
        splits = active_splits if active_splits >= Int32(2) else Int32(2)
        if splits > Int32(s):
            splits = Int32(s)
        table = cute.make_tensor(page_table, cute.make_layout((Int64(rows) * page_table_width,)))
        lengths = cute.make_tensor(cache_seqlens, cute.make_layout((rows,)))
        cu = cute.make_tensor(cu_seqlens_q, cute.make_layout((rows + Int32(1),)))
        out = cute.make_tensor(attn, cute.make_layout((rows, h, 512), stride=(h * 512, 512, 1)))
        lo = cute.make_tensor(lse, cute.make_layout((rows, h), stride=(h, 1)))
        po = cute.make_tensor(
            cute.recast_ptr(scratch, dtype=BFloat16),
            cute.make_layout((rows, h, s, 512), stride=(h * s * 512, s * 512, 512, 1)),
        )
        pl_ptr = cute.make_ptr(
            Float32,
            Int64(scratch.toint()) + _offset(Int64(rows) * Int64(h * s * 512 * 2)),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        pl = cute.make_tensor(pl_ptr, cute.make_layout((rows, h, s), stride=(h * s, s, 1)))
        scale_log2 = Float32(g.softmax_scale * math.log2(math.e))
        if cutlass.const_expr(self.use_fast_i8 or self.use_fast_bms):
            if rows > Int32(0):
                self.forward._launch(
                    query, kv_cache, table, lengths, cu, out, lo, po, pl,
                    scale_log2, page_table_width, rows, rows, splits, stream,
                    total_rows=total_rows, row_offset=row_offset, live_rows_ptr=live_rows_ptr,
                )
                self.merge._launch(
                    po, pl, out, lo, rows, splits, stream,
                    total_rows=total_rows, row_offset=row_offset, live_rows_ptr=live_rows_ptr,
                )
        else:
            q = cute.make_tensor(
                cute.recast_ptr(query + Int64(self.begin * 576), dtype=cutlass.Uint8),
                cute.make_layout((1,)),
            )
            kv = cute.make_tensor(cute.recast_ptr(kv_cache, dtype=cutlass.Uint8), cute.make_layout((1,)))
            if cutlass.const_expr(live_rows_ptr is None):
                self.forward(
                    q, kv, table, lengths, cu, out, lo, po, pl, lo, lo,
                    scale_log2,
                    Int64(g.heads * 576 * 2),
                    Int64(576 * 2),
                    Int64(g.record_bytes),
                    Int64(g.record_bytes),
                    page_table_width,
                    rows,
                    rows,
                    splits,
                    stream,
                )
                self.merge(po, pl, attn, lse, rows, splits, stream)
            else:
                if rows > Int32(0):
                    self.forward(
                        q, kv, table, lengths, cu, out, lo, po, pl, lo, lo,
                        scale_log2,
                        Int64(g.heads * 576 * 2),
                        Int64(576 * 2),
                        Int64(g.record_bytes),
                        Int64(g.record_bytes),
                        page_table_width,
                        rows,
                        rows,
                        splits,
                        total_rows,
                        row_offset,
                        live_rows_ptr,
                        stream,
                    )
                    self.merge._launch(
                        po, pl, attn, lse, rows, splits, stream,
                        total_rows=total_rows, row_offset=row_offset, live_rows_ptr=live_rows_ptr,
                    )


class _Hy4DsaPartialChunks(_Hy4DsaPartial):
    def __init__(
        self,
        g: Hy4MlaGeometry,
        *,
        max_rows: int,
        head_begin: int,
        head_count: int,
        num_splits: int,
        row_chunk_size: int,
        heads_per_tile: int = 8,
        pv_f16: bool = True,
        use_warp8_tma: bool = True,
        qk_f16: bool | None = None,
        reg_q: bool | None = None,
        stages_override: int | None = None,
        live_rows: bool = False,
    ):
        self.row_chunk_size = min(int(max_rows), int(row_chunk_size))
        super().__init__(
            g,
            head_begin=head_begin,
            head_count=head_count,
            num_splits=num_splits,
            heads_per_tile=heads_per_tile,
            pv_f16=pv_f16,
            use_warp8_tma=use_warp8_tma,
            qk_f16=qk_f16,
            reg_q=reg_q,
            stages_override=stages_override,
            live_rows=live_rows,
        )

    def scratch_bytes(self, rows: int) -> int:
        return hy4_dsa_partial_scratch_bytes(
            rows,
            head_count=self.heads,
            num_splits=self.splits,
            row_chunk_size=self.row_chunk_size,
        )

    @cute.jit
    def _launch(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        for first in cutlass.range(0, rows, self.row_chunk_size):
            count = min(Int32(self.row_chunk_size), rows - first)
            row = Int64(first)
            if cutlass.const_expr(live_rows_ptr is None):
                self.run_partial(
                    query + row * Int64(self.g.heads * 576),
                    kv_cache,
                    page_table + row * page_table_width,
                    cache_seqlens + row,
                    cu_seqlens_q,
                    attn + row * Int64(self.heads * 512),
                    lse + row * Int64(self.heads),
                    scratch,
                    count,
                    page_table_width,
                    active_splits,
                    stream,
                )
            else:
                self.run_partial(
                    query + row * Int64(self.g.heads * 576),
                    kv_cache,
                    page_table + row * page_table_width,
                    cache_seqlens + row,
                    cu_seqlens_q,
                    attn + row * Int64(self.heads * 512),
                    lse + row * Int64(self.heads),
                    scratch,
                    count,
                    page_table_width,
                    active_splits,
                    stream,
                    total_rows=rows,
                    row_offset=Int32(first),
                    live_rows_ptr=live_rows_ptr,
                )

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse, scratch,
            rows, page_table_width, active_splits, stream,
        )


@cute.jit
def _zero_smem_bytes(dst_addr: Int32, *, num_bytes: cutlass.Constexpr):
    """Zero ``num_bytes`` (multiple of 16) of one masked KV record in SMEM."""
    z = Uint32(0)
    for i in cutlass.range_constexpr(num_bytes // 16):
        st_shared_v4_u32(dst_addr + Int32(i * 16), z, z, z, z)


@cute.jit
def _zero_smem_528(dst_addr: Int32):
    """Zero the 512 E4M3 + 16 FP32-scale bytes of one masked KV record in SMEM."""
    _zero_smem_bytes(dst_addr, num_bytes=528)


@cute.jit
def _resolve_row_bounds(
    query_row: Int32,
    batch: Int32,
    cache_seqlens: cute.Tensor,
    cu_seqlens_q: cute.Tensor,
    *,
    singleton_requests: cutlass.Constexpr,
    window_size: cutlass.Constexpr,
    warp_probe: cutlass.Constexpr = False,
):
    request = Int32(0)
    query_begin = Int32(0)
    query_end = Int32(1)
    cache_length = Int32(0)
    if cutlass.const_expr(singleton_requests):
        request = query_row
        query_begin = query_row
        query_end = query_row + Int32(1)
        cache_length = Int32(cache_seqlens[request])
    elif cutlass.const_expr(warp_probe):
        lane = Int32(cute.arch.thread_idx()[0]) & Int32(31)
        first = Int32(0)
        span = batch
        while span > Int32(32):
            step = (span + Int32(31)) // Int32(32)
            hit = Int32(0)
            if lane * step < span:
                if Int32(cu_seqlens_q[first + lane * step]) <= query_row:
                    hit = Int32(1)
            below = (_warp_sum_i32(hit) - Int32(1)) * step
            rest = span - below
            span = step if step < rest else rest
            first = first + below
        begin_l = Int32(0)
        end_l = Int32(0)
        length_l = Int32(0)
        hit = Int32(0)
        if lane < span:
            begin_l = Int32(cu_seqlens_q[first + lane])
            end_l = Int32(cu_seqlens_q[first + lane + Int32(1)])
            length_l = Int32(cache_seqlens[first + lane])
            if begin_l <= query_row:
                hit = Int32(1)
        winner = _warp_sum_i32(hit) - Int32(1)
        request = first + winner
        query_begin = Int32(shfl_idx_u32(Uint32(begin_l), winner))
        query_end = Int32(shfl_idx_u32(Uint32(end_l), winner))
        cache_length = Int32(shfl_idx_u32(Uint32(length_l), winner))
    else:
        lower = Int32(0)
        upper = batch
        while lower + Int32(1) < upper:
            middle = (lower + upper) // Int32(2)
            if query_row >= Int32(cu_seqlens_q[middle]):
                lower = middle
            else:
                upper = middle
        request = lower
        query_begin = Int32(cu_seqlens_q[request])
        query_end = Int32(cu_seqlens_q[request + Int32(1)])
        cache_length = Int32(cache_seqlens[request])
    query_length = query_end - query_begin
    local_query = query_row - query_begin
    visible_end = cache_length - query_length + local_query + Int32(1)
    if visible_end < Int32(0):
        visible_end = Int32(0)
    if visible_end > cache_length:
        visible_end = cache_length
    visible_begin = Int32(0)
    if cutlass.const_expr(window_size is not None):
        visible_begin = visible_end - Int32(window_size)
        if visible_begin < Int32(0):
            visible_begin = Int32(0)
    return request, visible_begin, visible_end


@cute.jit
def _io_gather_fp8_chunk(
    cache_base: Int64,
    page_table: cute.Tensor,
    row_table_offset: Int64,
    kv_dst_addr: Int32,
    tok_valid_addr: Int32,
    full_mbar_ptr,
    token_begin: Int32,
    visible_begin: Int32,
    visible_end: Int32,
    io_lane: Int32,
    *,
    bi: cutlass.Constexpr,
    page_size: cutlass.Constexpr,
    record_bytes: cutlass.Constexpr = _FP8_RECORD_BYTES,
    zero_bytes: cutlass.Constexpr = 528,
    kv_smem_stride: cutlass.Constexpr = 0,
    is_bms: cutlass.Constexpr = False,
    page_stride_bytes: cutlass.Constexpr = 0,
    warp_mbar: cutlass.Constexpr = False,
):
    """Gather one BI-token chunk of raw quantized MLA records with cp.async.bulk.

    Invalid / masked tokens issue zero global traffic and have their SMEM bytes
    zeroed, eliminating any NaN risk from uninitialized or poisoned slots.
    """
    row_stride: cutlass.Constexpr = kv_smem_stride if kv_smem_stride > 0 else record_bytes
    full_mbar_addr = shared_ptr_to_u32(full_mbar_ptr)
    if cutlass.const_expr(page_size == 64):
        # All BI (32 or 64) tokens in [token_begin, token_begin + BI) lie in one 64-token page.
        valid_lo = visible_begin - token_begin
        if valid_lo < Int32(0):
            valid_lo = Int32(0)
        if valid_lo > Int32(bi):
            valid_lo = Int32(bi)
        valid_hi = visible_end - token_begin
        if valid_hi < Int32(0):
            valid_hi = Int32(0)
        if valid_hi > Int32(bi):
            valid_hi = Int32(bi)
        valid_cnt = valid_hi - valid_lo
        if valid_cnt < Int32(0):
            valid_cnt = Int32(0)

        for rep in cutlass.range_constexpr(bi // 32):
            e = Int32(rep * 32) + io_lane
            is_v = Int32(1) if (e >= valid_lo and e < valid_hi) else Int32(0)
            st_shared_i32(tok_valid_addr + e * Int32(4), is_v)
            if is_v == Int32(0):
                _zero_smem_bytes(kv_dst_addr + e * Int32(record_bytes), num_bytes=zero_bytes)

        cute.arch.sync_warp()
        cute.arch.fence_acq_rel_cta()
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_mbar_ptr, valid_cnt * Int32(record_bytes)
            )
            if valid_cnt > Int32(0):
                logical_page = token_begin // Int32(64)
                in_page = token_begin - logical_page * Int32(64)
                phys_page = Int64(Int32(page_table[row_table_offset + Int64(logical_page)]))
                page_src = (
                    cache_base
                    + phys_page * Int64(64 * record_bytes)
                    + Int64(in_page + valid_lo) * Int64(record_bytes)
                )
                cp_async_bulk_g2s_mbar(
                    kv_dst_addr + valid_lo * Int32(record_bytes),
                    page_src,
                    valid_cnt * Int32(record_bytes),
                    full_mbar_addr,
                )
    else:
        # DSA page_size=1: per-token selected physical slot gather.
        slots_r = cute.make_rmem_tensor((bi // 32,), Int32)
        local_valid = Int32(0)
        for rep in cutlass.range_constexpr(bi // 32):
            e = Int32(rep * 32) + io_lane
            tok = token_begin + e
            slot = Int32(-1)
            if tok >= visible_begin and tok < visible_end:
                slot = Int32(page_table[row_table_offset + Int64(tok)])
            slots_r[rep] = slot
            is_v = Int32(1) if slot >= Int32(0) else Int32(0)
            st_shared_i32(tok_valid_addr + e * Int32(4), is_v)
            if is_v != Int32(0):
                local_valid = local_valid + Int32(1)
            else:
                _zero_smem_bytes(kv_dst_addr + e * Int32(row_stride), num_bytes=zero_bytes)

        total_valid = _warp_sum_i32(local_valid)
        per_tok_bytes: cutlass.Constexpr = (record_bytes + BMS_HEADER_BYTES) if is_bms else record_bytes
        if cutlass.const_expr(warp_mbar):
            if io_lane == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(
                    full_mbar_ptr, total_valid * Int32(per_tok_bytes)
                )
            cute.arch.sync_warp()
        else:
            cute.arch.sync_warp()
            cute.arch.fence_acq_rel_cta()
            if io_lane == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(
                    full_mbar_ptr, total_valid * Int32(per_tok_bytes)
                )
        for rep in cutlass.range_constexpr(bi // 32):
            slot = slots_r[rep]
            if slot >= Int32(0):
                e = Int32(rep * 32) + io_lane
                dst = kv_dst_addr + e * Int32(row_stride)
                if cutlass.const_expr(is_bms):
                    slot64 = Int64(slot)
                    page_id = slot64 >> Int64(6)
                    in_page = slot64 & Int64(63)
                    block_idx = in_page >> Int64(4)
                    page_base = cache_base + page_id * Int64(page_stride_bytes)
                    src = page_base + in_page * Int64(record_bytes)
                    hdr_src = page_base + Int64(64 * record_bytes) + block_idx * Int64(BMS_HEADER_BYTES)
                    cp_async_bulk_g2s_mbar(dst, src, Int32(record_bytes), full_mbar_addr)
                    cp_async_bulk_g2s_mbar(
                        dst + Int32(record_bytes), hdr_src, Int32(BMS_HEADER_BYTES), full_mbar_addr
                    )
                else:
                    src = cache_base + Int64(slot) * Int64(record_bytes)
                    cp_async_bulk_g2s_mbar(dst, src, Int32(record_bytes), full_mbar_addr)
        if cutlass.const_expr(warp_mbar):
            cute.arch.sync_warp()
            cute.arch.mbarrier_arrive(full_mbar_ptr)


class _Hy4Fp8MlaForward:
    """Double-buffered raw-record quantized MLA kernel (FP8-DS / i8 / i4 / i4m BMS, BF16 / i8 RoPE).

    Supports two compile-time specializations (both bi=32, 8 math + 1 IO warp = 288 threads):
    - ``hpb=16, bi=32`` (2-way K-split QK)
    - ``hpb=32, bi=32`` (2 head groups/CTA; collapses ``sm_p[4] -> sm_p[1]`` for ``i8``/``i4``/``i4m``,
      reclaiming 7,680 B with in-register 64-dim V dequant and zero widened V SMEM buffer).
    """

    def __init__(
        self,
        *,
        num_heads: int,
        hpb: int,
        bi: int,
        page_size: int,
        window_size: int | None,
        max_splits: int,
        kv_layout: MlaRecordLayout | None = None,
        bms_paged: bool | None = None,
        total_q_heads: int | None = None,
        head_begin: int = 0,
        base2_lse: bool = False,
        emit_zero_on_empty: bool = False,
    ):
        self.kv_layout = mla_record_layout("fp8", "bf16") if kv_layout is None else kv_layout
        self.record_bytes = int(self.kv_layout.record_bytes)
        self.content_fmt = self.kv_layout.content_fmt
        self.rope_fmt = self.kv_layout.rope_fmt
        self.is_bms = (self.content_fmt == "i4m") if bms_paged is None else bool(bms_paged)
        if self.is_bms and self.content_fmt != "i4m":
            raise ValueError(f"bms_paged=True requires content_fmt=='i4m', got {self.content_fmt!r}")
        self.is_int_kv = self.content_fmt in ("i8", "i4", "i4m")
        self.page_stride_bytes = (
            mla_bms_page_layout(self.kv_layout, page_rows=KV_BMS_SEAL_ROWS).page_stride_bytes
            if self.is_bms
            else 0
        )
        self.kv_smem_stride = (
            self.record_bytes + BMS_HEADER_BYTES if self.is_bms else self.record_bytes
        )
        self.zero_bytes = self.kv_smem_stride if self.is_int_kv else 528
        self.sm_p_copies = 1 if self.is_int_kv else 4
        self.num_heads = int(num_heads)
        self.total_q_heads = self.num_heads if total_q_heads is None else int(total_q_heads)
        self.head_begin = int(head_begin)
        self.base2_lse = bool(base2_lse)
        self.emit_zero_on_empty = bool(emit_zero_on_empty or self.is_bms)
        self.hpb = int(hpb)
        self.bi = int(bi)
        self.head_tiles = self.num_heads // self.hpb
        self.page_size = int(page_size)
        self.window_size = None if window_size is None else int(window_size)
        self.singleton_requests = (self.page_size == 1)
        self.max_splits = int(max_splits)
        self.n_hg = self.hpb // 16  # 1 or 2
        self.q_nope_smem_stride = 520  # 512 + 8 pad (1040 B -> 260 % 32 == 4 banks, 0 conflicts)
        self.q_rope_stride = 72
        self.sm_p_stride = self.bi + 8  # 40 (bi=32)
        self.sm_p_group_elems = self.hpb * self.sm_p_stride
        self.sm_p_group_bytes = self.sm_p_group_elems * 2

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, 2 * self.bi * self.kv_smem_stride], 128],
            "q_nope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * self.q_nope_smem_stride], 128],
            "q_rope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * self.q_rope_stride], 128],
            "sm_p": cute.struct.Align[cute.struct.MemRange[BFloat16, self.sm_p_copies * self.sm_p_group_elems], 128],
            "qk_part": cute.struct.Align[cute.struct.MemRange[Float32, 4 * 32 * 4 if self.n_hg == 1 else 4], 16],
            "reduce": cute.struct.Align[cute.struct.MemRange[Float32, 8 * 8 * 4], 16],
            "tok_valid": cute.struct.Align[cute.struct.MemRange[Int32, 2 * self.bi], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[cutlass.Uint64, 4], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        sm_scale_log2: Float32,
        page_table_width: Int64,
        rows: Int32,
        batch: Int32,
        eff_splits: Int32,
        stream: cuda.CUstream,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(
                query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                output, final_lse, partial_output, partial_lse,
                sm_scale_log2, page_table_width, batch, eff_splits,
            ).launch(
                grid=(rows, self.head_tiles, eff_splits),
                block=(288, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )
        else:
            tot = rows if cutlass.const_expr(total_rows is None) else total_rows
            if cutlass.const_expr(row_offset is None):
                self.kernel(
                    query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                    output, final_lse, partial_output, partial_lse,
                    sm_scale_log2, page_table_width, batch, eff_splits, tot, live_rows_ptr,
                ).launch(
                    grid=(rows, self.head_tiles, eff_splits),
                    block=(288, 1, 1),
                    min_blocks_per_mp=1,
                    stream=stream,
                )
            else:
                self.kernel(
                    query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                    output, final_lse, partial_output, partial_lse,
                    sm_scale_log2, page_table_width, batch, eff_splits, tot, live_rows_ptr, row_offset,
                ).launch(
                    grid=(rows, self.head_tiles, eff_splits),
                    block=(288, 1, 1),
                    min_blocks_per_mp=1,
                    stream=stream,
                )

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        sm_scale_log2: Float32,
        page_table_width: Int64,
        rows: Int32,
        batch: Int32,
        eff_splits: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            output, final_lse, partial_output, partial_lse,
            sm_scale_log2, page_table_width, rows, batch, eff_splits, stream,
        )

    @cute.jit
    def _write_lse_empty(
        self,
        query_row: Int32,
        head_base: Int32,
        split: Int32,
        eff_splits: Int32,
        tid: Int32,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_lse: cute.Tensor,
    ):
        if tid < Int32(self.hpb):
            if cutlass.const_expr(self.max_splits > 1):
                if eff_splits > Int32(1):
                    partial_lse[query_row, head_base + tid, split] = Float32(-Float32.inf)
                else:
                    final_lse[query_row, head_base + tid] = Float32(-Float32.inf)
            else:
                final_lse[query_row, head_base + tid] = Float32(-Float32.inf)
        if cutlass.const_expr(self.emit_zero_on_empty):
            if (cutlass.const_expr(self.max_splits == 1) or eff_splits <= Int32(1)) and split == Int32(0):
                z = Float32(0.0)
                idx = tid
                while idx < Int32(self.hpb * 256):
                    h_loc = idx >> Int32(8)
                    d0 = (idx & Int32(255)) * Int32(2)
                    off = cute.crd2idx((query_row, head_base + h_loc, d0), output.layout)
                    store_bf16x2(get_ptr_as_int64(output, off), z, z)
                    idx = idx + Int32(288)

    @cute.jit
    def _write_epilogue(
        self,
        acc,
        global_max,
        global_sum,
        out_o: cute.Tensor,
        out_lse: cute.Tensor,
        query_row: Int32,
        head_base: Int32,
        split: Int32,
        warp_id: Int32,
        lane: Int32,
        *,
        has_splits: cutlass.Constexpr,
    ):
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        for hg in cutlass.range_constexpr(self.n_hg):
            m0 = global_max[hg * 2 + 0]
            m1 = global_max[hg * 2 + 1]
            s0 = global_sum[hg * 2 + 0]
            s1 = global_sum[hg * 2 + 1]
            inv0 = Float32(1.0) / s0 if s0 > Float32(0.0) else Float32(0.0)
            inv1 = Float32(1.0) / s1 if s1 > Float32(0.0) else Float32(0.0)
            h0 = head_base + Int32(hg * 16) + gid
            h1 = h0 + Int32(8)
            if cutlass.const_expr(self.content_fmt in ("i4", "i4m")):
                for p in cutlass.range_constexpr(4):
                    d0 = warp_id * Int32(64) + Int32(p * 16) + tid * Int32(4)
                    ev: cutlass.Constexpr = (hg * 8 + p * 2) * 4
                    od: cutlass.Constexpr = (hg * 8 + p * 2 + 1) * 4
                    if cutlass.const_expr(has_splits):
                        off0a = cute.crd2idx((query_row, h0, split, d0), out_o.layout)
                        off0b = cute.crd2idx((query_row, h0, split, d0 + Int32(2)), out_o.layout)
                        off1a = cute.crd2idx((query_row, h1, split, d0), out_o.layout)
                        off1b = cute.crd2idx((query_row, h1, split, d0 + Int32(2)), out_o.layout)
                    else:
                        off0a = cute.crd2idx((query_row, h0, d0), out_o.layout)
                        off0b = cute.crd2idx((query_row, h0, d0 + Int32(2)), out_o.layout)
                        off1a = cute.crd2idx((query_row, h1, d0), out_o.layout)
                        off1b = cute.crd2idx((query_row, h1, d0 + Int32(2)), out_o.layout)
                    store_bf16x2(get_ptr_as_int64(out_o, off0a), acc[ev + 0] * inv0, acc[od + 0] * inv0)
                    store_bf16x2(get_ptr_as_int64(out_o, off0b), acc[ev + 1] * inv0, acc[od + 1] * inv0)
                    store_bf16x2(get_ptr_as_int64(out_o, off1a), acc[ev + 2] * inv1, acc[od + 2] * inv1)
                    store_bf16x2(get_ptr_as_int64(out_o, off1b), acc[ev + 3] * inv1, acc[od + 3] * inv1)
            else:
                for nt in cutlass.range_constexpr(8):
                    d0 = warp_id * Int32(64) + Int32(nt * 8) + tid * Int32(2)
                    base_idx: cutlass.Constexpr = (hg * 8 + nt) * 4
                    if cutlass.const_expr(has_splits):
                        off0 = cute.crd2idx((query_row, h0, split, d0), out_o.layout)
                        off1 = cute.crd2idx((query_row, h1, split, d0), out_o.layout)
                    else:
                        off0 = cute.crd2idx((query_row, h0, d0), out_o.layout)
                        off1 = cute.crd2idx((query_row, h1, d0), out_o.layout)
                    store_bf16x2(get_ptr_as_int64(out_o, off0), acc[base_idx + 0] * inv0, acc[base_idx + 1] * inv0)
                    store_bf16x2(get_ptr_as_int64(out_o, off1), acc[base_idx + 2] * inv1, acc[base_idx + 3] * inv1)
            if warp_id == Int32(0) and tid == Int32(0):
                lse0 = (log2_approx(s0) + m0) if s0 > Float32(0.0) else Float32(-Float32.inf)
                lse1 = (log2_approx(s1) + m1) if s1 > Float32(0.0) else Float32(-Float32.inf)
                if cutlass.const_expr(not has_splits):
                    if cutlass.const_expr(not self.base2_lse):
                        if s0 > Float32(0.0):
                            lse0 = lse0 * Float32(_LN2)
                        if s1 > Float32(0.0):
                            lse1 = lse1 * Float32(_LN2)
                    out_lse[query_row, h0] = lse0
                    out_lse[query_row, h1] = lse1
                else:
                    out_lse[query_row, h0, split] = lse0
                    out_lse[query_row, h1, split] = lse1

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        sm_scale_log2: Float32,
        page_table_width: Int64,
        batch: Int32,
        eff_splits: Int32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
        row_offset: Int32 | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            eff_q = (
                Int32(cute.arch.block_idx()[0])
                if cutlass.const_expr(row_offset is None)
                else (row_offset + Int32(cute.arch.block_idx()[0]))
            )
            if eff_q >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        # Note: `_Hy4DsaPartialChunks._launch` already advances `query`, `page_table`,
        # `cache_seqlens`, `output`, and `final_lse` by `row_offset` (while `partial_output` /
        # `partial_lse` scratch is sized for one chunk `count <= row_chunk_size`), so
        # `query_row` is intentionally chunk-local (matching `_Hy4I8MlaForward` & `_Hy4I8MergeKernel`).
        query_row = Int32(cute.arch.block_idx()[0])
        head_tile = Int32(cute.arch.block_idx()[1])
        split = Int32(cute.arch.block_idx()[2])
        head_base = head_tile * Int32(self.hpb)

        request, visible_begin, visible_end = _resolve_row_bounds(
            query_row, batch, cache_seqlens, cu_seqlens_q,
            singleton_requests=self.singleton_requests, window_size=self.window_size,
        )
        first_valid_chunk = visible_begin // Int32(self.bi)
        valid_chunks = (visible_end + Int32(self.bi - 1)) // Int32(self.bi)
        total_chunks = valid_chunks - first_valid_chunk
        if total_chunks < Int32(0):
            total_chunks = Int32(0)

        chunks_per_split = (total_chunks + eff_splits - Int32(1)) // eff_splits
        split_first_chunk = first_valid_chunk + split * chunks_per_split
        split_last_chunk = split_first_chunk + chunks_per_split
        if split_last_chunk > valid_chunks:
            split_last_chunk = valid_chunks
        active_chunks = split_last_chunk - split_first_chunk
        if active_chunks < Int32(0):
            active_chunks = Int32(0)

        if active_chunks == Int32(0):
            self._write_lse_empty(query_row, head_base, split, eff_splits, tid, output, final_lse, partial_lse)
            _exit_thread()

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        kv_base_addr = shared_ptr_to_u32(st.kv.data_ptr())
        q_nope_addr = shared_ptr_to_u32(st.q_nope.data_ptr())
        q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        qk_part_addr = shared_ptr_to_u32(st.qk_part.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        tok_valid_base_addr = shared_ptr_to_u32(st.tok_valid.data_ptr())
        mbar_base = st.mbar.data_ptr()

        use_warp_mbar: cutlass.Constexpr = self.content_fmt == "i4m"
        if tid == Int32(0):
            full_arr: cutlass.Constexpr = 33 if use_warp_mbar else 1
            empty_arr: cutlass.Constexpr = 256 if use_warp_mbar else 1
            cute.arch.mbarrier_init(mbar_base + Int32(0), Int32(full_arr))
            cute.arch.mbarrier_init(mbar_base + Int32(1), Int32(full_arr))
            cute.arch.mbarrier_init(mbar_base + Int32(2), Int32(empty_arr))
            cute.arch.mbarrier_init(mbar_base + Int32(3), Int32(empty_arr))
            if cutlass.const_expr(use_warp_mbar):
                fence_mbarrier_init_release_cluster()
        cute.arch.barrier()

        kv_stage_bytes = Int32(self.bi * self.kv_smem_stride)
        tok_stage_bytes = Int32(self.bi * 4)

        if warp_id == Int32(8):
            cache_base = Int64(kv_cache.toint())
            row_table_offset = Int64(request) * page_table_width
            prod_idx = Int32(0)
            prod_phase = Int32(1)
            for local_chunk in cutlass.range(active_chunks, unroll=1):
                chunk = split_first_chunk + Int32(local_chunk)
                token_begin = chunk * Int32(self.bi)
                cute.arch.mbarrier_wait(mbar_base + Int32(2) + prod_idx, phase=prod_phase)
                _io_gather_fp8_chunk(
                    cache_base, page_table, row_table_offset,
                    kv_base_addr + prod_idx * kv_stage_bytes,
                    tok_valid_base_addr + prod_idx * tok_stage_bytes,
                    mbar_base + prod_idx,
                    token_begin, visible_begin, visible_end, lane,
                    bi=self.bi, page_size=self.page_size,
                    record_bytes=self.record_bytes, zero_bytes=self.zero_bytes,
                    kv_smem_stride=self.kv_smem_stride,
                    is_bms=self.is_bms,
                    page_stride_bytes=self.page_stride_bytes,
                    warp_mbar=use_warp_mbar,
                )
                prod_idx = prod_idx ^ Int32(1)
                if prod_idx == Int32(0):
                    prod_phase = prod_phase ^ Int32(1)
        else:
            gid = lane >> Int32(2)
            ltid = lane & Int32(3)
            q_gmem_base = Int64(query.toint()) + (
                Int64(query_row) * Int64(self.total_q_heads) + Int64(self.head_begin) + Int64(head_base)
            ) * Int64(576 * 2)

            # S0: Stage permuted Q-NoPE (matching v4/v2 K load order within each 128-dim FP8 or 64-dim int group) + Q-RoPE.
            total_nope_vecs: cutlass.Constexpr = self.hpb * 64
            idx_q = tid
            while idx_q < Int32(total_nope_vecs):
                h_loc = idx_q >> Int32(6)
                v_loc = idx_q & Int32(63)
                src_q = q_gmem_base + Int64(h_loc) * Int64(576 * 2) + Int64(v_loc * 16)
                u0, u1, u2, u3 = ld_global_nc_v4_u32(src_q)
                if cutlass.const_expr(self.is_int_kv):
                    grp = v_loc >> Int32(3)
                    in_grp = v_loc & Int32(7)
                    l = in_grp >> Int32(1)
                    seg = in_grp & Int32(1)
                    tile0 = q_nope_addr + h_loc * Int32(self.q_nope_smem_stride * 2) + (grp * Int32(4) + seg * Int32(2)) * Int32(32)
                else:
                    blk = v_loc >> Int32(4)
                    in_blk = v_loc & Int32(15)
                    l = in_blk >> Int32(2)
                    seg = in_blk & Int32(3)
                    tile0 = q_nope_addr + h_loc * Int32(self.q_nope_smem_stride * 2) + (blk * Int32(8) + seg * Int32(2)) * Int32(32)
                st_shared_u32(tile0 + l * Int32(4), u0)
                st_shared_u32(tile0 + Int32(16) + l * Int32(4), u1)
                st_shared_u32(tile0 + Int32(32) + l * Int32(4), u2)
                st_shared_u32(tile0 + Int32(48) + l * Int32(4), u3)
                idx_q = idx_q + Int32(256)

            total_rope_vecs: cutlass.Constexpr = self.hpb * 8
            idx_r = tid
            while idx_r < Int32(total_rope_vecs):
                h_loc = idx_r >> Int32(3)
                v_loc = idx_r & Int32(7)
                src_r = q_gmem_base + Int64(h_loc) * Int64(576 * 2) + Int64(512 * 2 + v_loc * 16)
                dst_r = q_rope_addr + h_loc * Int32(self.q_rope_stride * 2) + v_loc * Int32(16)
                u0, u1, u2, u3 = ld_global_nc_v4_u32(src_r)
                st_shared_v4_u32(dst_r, u0, u1, u2, u3)
                idx_r = idx_r + Int32(256)
            cute.arch.barrier(barrier_id=3, number_of_threads=256)

            acc_slots: cutlass.Constexpr = self.n_hg * 8 * 4
            acc_frag = cute.make_rmem_tensor((acc_slots,), Float32)
            gmax_frag = cute.make_rmem_tensor((self.n_hg * 2,), Float32)
            gsum_frag = cute.make_rmem_tensor((self.n_hg * 2,), Float32)
            for i in cutlass.range_constexpr(acc_slots):
                acc_frag[i] = Float32(0.0)
            for i in cutlass.range_constexpr(self.n_hg * 2):
                gmax_frag[i] = Float32(-1.0e30)
                gsum_frag[i] = Float32(0.0)

            a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
            a_col_byte = (lane >> Int32(4)) * Int32(16)

            qk_group = warp_id >> Int32(2)       # hpb=16: K-half (0/1); hpb=32: head-group (0/1)
            qk_sub_warp = warp_id & Int32(3)     # 0..3 -> 32 candidates (8/warp)
            warp_first_cand = qk_sub_warp * Int32(8)
            q_nope_hg_addr = (
                q_nope_addr + qk_group * Int32(16 * self.q_nope_smem_stride * 2)
                if cutlass.const_expr(self.n_hg == 2) else q_nope_addr
            )
            q_rope_hg_addr = (
                q_rope_addr + qk_group * Int32(16 * self.q_rope_stride * 2)
                if cutlass.const_expr(self.n_hg == 2) else q_rope_addr
            )

            l16 = lane & Int32(15)
            v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
            p_ld_off = ((lane & Int32(15)) * Int32(self.sm_p_stride) + (lane >> Int32(4)) * Int32(8)) * Int32(2)
            sm_p_g_addr = (
                sm_p_addr
                if cutlass.const_expr(self.is_int_kv)
                else sm_p_addr + (warp_id >> Int32(1)) * Int32(self.sm_p_group_bytes)
            )

            cons_idx = Int32(0)
            cons_phase = Int32(0)
            for _local_chunk in cutlass.range(active_chunks, unroll=1):
                cute.arch.mbarrier_wait(mbar_base + cons_idx, phase=cons_phase)
                kv_buf = kv_base_addr + cons_idx * kv_stage_bytes
                tok_buf = tok_valid_base_addr + cons_idx * tok_stage_bytes

                # S1 + S2: QK-NoPE + QK-RoPE.
                qk0 = Float32(0.0)
                qk1 = Float32(0.0)
                qk2 = Float32(0.0)
                qk3 = Float32(0.0)
                c0 = warp_first_cand + ltid * Int32(2)
                c1 = c0 + Int32(1)
                cand_row_addr = kv_buf + (warp_first_cand + gid) * Int32(self.kv_smem_stride)
                k_words = cute.make_rmem_tensor((8,), Uint32)

                if cutlass.const_expr(self.n_hg == 1):
                    # hpb=16, bi=32: 2-way K-split.
                    if cutlass.const_expr(self.is_int_kv):
                        grp_start = qk_group * Int32(4)
                        q_nope_row_base = q_nope_addr + a_row * Int32(self.q_nope_smem_stride * 2) + a_col_byte
                        if cutlass.const_expr(self.is_bms):
                            mean_scale = cvt_f16_bits_to_f32(
                                ld_shared_u16_zext(cand_row_addr + Int32(self.record_bytes + BMS_HEADER_SCALE_OFFSET))
                            )
                            ms_bf16x2 = pack_f32x2_to_bfloat2(mean_scale, mean_scale)
                            scale0 = cute.arch.shuffle_sync(mean_scale, ltid * Int32(8))
                            scale1 = cute.arch.shuffle_sync(mean_scale, ltid * Int32(8) + Int32(4))
                        for grp_i in cutlass.range_constexpr(4):
                            grp = grp_start + Int32(grp_i)
                            t0 = Float32(0.0)
                            t1 = Float32(0.0)
                            t2 = Float32(0.0)
                            t3 = Float32(0.0)
                            if cutlass.const_expr(self.content_fmt == "i8"):
                                zp = ld_shared_u8_zext(cand_row_addr + Int32(self.kv_layout.latent_zps_offset) + grp)
                                kb = cand_row_addr + grp * Int32(64) + ltid * Int32(16)
                                u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                                k_words[0] = u0
                                k_words[1] = u1
                                k_words[2] = u2
                                k_words[3] = u3
                                for ks in cutlass.range_constexpr(4):
                                    b0, b1 = u8x4_asym_sub_zp_to_bf16x2x2(k_words[ks], zp)
                                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + (grp * Int32(4) + Int32(ks)) * Int32(32))
                                    t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                            else:
                                zp_byte = ld_shared_u8_zext(
                                    cand_row_addr + Int32(self.kv_layout.latent_zps_offset) + (grp >> Int32(1))
                                )
                                zp = (zp_byte >> Uint32((grp & Int32(1)) * Int32(4))) & Uint32(0xF)
                                kb = cand_row_addr + grp * Int32(32) + ltid * Int32(8)
                                u0, u1 = ld_shared_v2_u32(kb)
                                if cutlass.const_expr(self.is_bms):
                                    tok_scale = cvt_f16_bits_to_f32(
                                        ld_shared_u16_zext(
                                            cand_row_addr + Int32(self.kv_layout.latent_scales_offset) + grp * Int32(2)
                                        )
                                    )
                                    if mean_scale == Float32(0.0):
                                        tok_scale = Float32(1.0)
                                    s_bf16x2 = pack_f32x2_to_bfloat2(tok_scale, tok_scale)
                                    mu0, mu1 = ld_shared_v2_u32(
                                        cand_row_addr + Int32(self.record_bytes) + grp * Int32(32) + ltid * Int32(8)
                                    )
                                    b00, b01, b10, b11, b20, b21, b30, b31 = u4x16_asym_bf16x2_fma_mu(
                                        u0, u1, zp, s_bf16x2, mu0, mu1, ms_bf16x2
                                    )
                                else:
                                    b00, b01, b10, b11 = u4x8_asym_sub_zp_to_bf16x2x4(u0, zp)
                                    b20, b21, b30, b31 = u4x8_asym_sub_zp_to_bf16x2x4(u1, zp)
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + (grp * Int32(4) + Int32(0)) * Int32(32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b00, b01)
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + (grp * Int32(4) + Int32(1)) * Int32(32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b10, b11)
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + (grp * Int32(4) + Int32(2)) * Int32(32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b20, b21)
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + (grp * Int32(4) + Int32(3)) * Int32(32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b30, b31)
                            sc_off = Int32(self.kv_layout.latent_scales_offset) + grp * Int32(2)
                            ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_off))
                            ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c1 * Int32(self.kv_smem_stride) + sc_off))
                            if cutlass.const_expr(self.is_bms):
                                if scale0 != Float32(0.0):
                                    ks0 = Float32(1.0)
                                if scale1 != Float32(0.0):
                                    ks1 = Float32(1.0)
                            qk0 = qk0 + t0 * ks0
                            qk1 = qk1 + t1 * ks1
                            qk2 = qk2 + t2 * ks0
                            qk3 = qk3 + t3 * ks1
                    else:
                        blk_start = qk_group * Int32(2)
                        for blk_i in cutlass.range_constexpr(2):
                            blk = blk_start + Int32(blk_i)
                            kb = cand_row_addr + blk * Int32(128) + ltid * Int32(32)
                            u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                            u4, u5, u6, u7 = ld_shared_v4_u32(kb + Int32(16))
                            k_words[0] = u0
                            k_words[1] = u1
                            k_words[2] = u2
                            k_words[3] = u3
                            k_words[4] = u4
                            k_words[5] = u5
                            k_words[6] = u6
                            k_words[7] = u7
                            t0 = Float32(0.0)
                            t1 = Float32(0.0)
                            t2 = Float32(0.0)
                            t3 = Float32(0.0)
                            q_blk_base = q_nope_addr + a_row * Int32(self.q_nope_smem_stride * 2) + blk * Int32(256) + a_col_byte
                            for ks in cutlass.range_constexpr(8):
                                b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(k_words[ks])
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_blk_base + Int32(ks * 32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                            sc_off = Int32(512) + blk * Int32(4)
                            ks0 = ld_shared_f32(kv_buf + c0 * Int32(_FP8_RECORD_BYTES) + sc_off)
                            ks1 = ld_shared_f32(kv_buf + c1 * Int32(_FP8_RECORD_BYTES) + sc_off)
                            qk0 = qk0 + t0 * ks0
                            qk1 = qk1 + t1 * ks1
                            qk2 = qk2 + t2 * ks0
                            qk3 = qk3 + t3 * ks1

                    rope_row_addr = cand_row_addr + Int32(self.kv_layout.rope_payload_offset)
                    rope_start = qk_group * Int32(2)
                    q_rope_base = q_rope_addr + a_row * Int32(self.q_rope_stride * 2) + a_col_byte
                    if cutlass.const_expr(self.rope_fmt == "i8"):
                        r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.kv_layout.rope_meta_offset))
                        for rks_i in cutlass.range_constexpr(2):
                            rks = rope_start + Int32(rks_i)
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_base + rks * Int32(32))
                            b0 = u8x2_rope_to_bf16x2(
                                ld_shared_u16_zext(rope_row_addr + rks * Int32(16) + ltid * Int32(2)),
                                r_scale, r_offset,
                            )
                            b1 = u8x2_rope_to_bf16x2(
                                ld_shared_u16_zext(rope_row_addr + rks * Int32(16) + Int32(8) + ltid * Int32(2)),
                                r_scale, r_offset,
                            )
                            qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1)
                    else:
                        for rks_i in cutlass.range_constexpr(2):
                            rks = rope_start + Int32(rks_i)
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_base + rks * Int32(32))
                            b0 = ld_shared_u32(rope_row_addr + rks * Int32(32) + ltid * Int32(4))
                            b1 = ld_shared_u32(rope_row_addr + rks * Int32(32) + Int32(16) + ltid * Int32(4))
                            qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1)

                    if qk_group == Int32(1):
                        st_shared_v4_f32(qk_part_addr + (qk_sub_warp * Int32(32) + lane) * Int32(16), qk0, qk1, qk2, qk3)
                    cute.arch.barrier(barrier_id=3, number_of_threads=256)

                    lmax0 = Float32(-1.0e30)
                    lmax1 = Float32(-1.0e30)
                    p0 = Float32(0.0)
                    p1 = Float32(0.0)
                    p2 = Float32(0.0)
                    p3 = Float32(0.0)
                    if qk_group == Int32(0):
                        pq0, pq1, pq2, pq3 = ld_shared_v4_f32(qk_part_addr + (qk_sub_warp * Int32(32) + lane) * Int32(16))
                        qk0 = qk0 + pq0
                        qk1 = qk1 + pq1
                        qk2 = qk2 + pq2
                        qk3 = qk3 + pq3
                        v_c0 = ld_shared_i32(tok_buf + c0 * Int32(4))
                        v_c1 = ld_shared_i32(tok_buf + c1 * Int32(4))
                        qk0 = (qk0 * sm_scale_log2) if v_c0 != Int32(0) else Float32(-1.0e30)
                        qk2 = (qk2 * sm_scale_log2) if v_c0 != Int32(0) else Float32(-1.0e30)
                        qk1 = (qk1 * sm_scale_log2) if v_c1 != Int32(0) else Float32(-1.0e30)
                        qk3 = (qk3 * sm_scale_log2) if v_c1 != Int32(0) else Float32(-1.0e30)

                        lmax0 = fmax_f32(qk0, qk1)
                        lmax1 = fmax_f32(qk2, qk3)
                        lmax0 = fmax_f32(lmax0, cute.arch.shuffle_sync_bfly(lmax0, offset=2))
                        lmax1 = fmax_f32(lmax1, cute.arch.shuffle_sync_bfly(lmax1, offset=2))
                        lmax0 = fmax_f32(lmax0, cute.arch.shuffle_sync_bfly(lmax0, offset=1))
                        lmax1 = fmax_f32(lmax1, cute.arch.shuffle_sync_bfly(lmax1, offset=1))

                        p0 = exp2_approx(qk0 - lmax0) if (v_c0 != Int32(0) and lmax0 > Float32(-1.0e29)) else Float32(0.0)
                        p1 = exp2_approx(qk1 - lmax0) if (v_c1 != Int32(0) and lmax0 > Float32(-1.0e29)) else Float32(0.0)
                        p2 = exp2_approx(qk2 - lmax1) if (v_c0 != Int32(0) and lmax1 > Float32(-1.0e29)) else Float32(0.0)
                        p3 = exp2_approx(qk3 - lmax1) if (v_c1 != Int32(0) and lmax1 > Float32(-1.0e29)) else Float32(0.0)
                        lsum0 = p0 + p1
                        lsum1 = p2 + p3
                        lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=2)
                        lsum1 = lsum1 + cute.arch.shuffle_sync_bfly(lsum1, offset=2)
                        lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=1)
                        lsum1 = lsum1 + cute.arch.shuffle_sync_bfly(lsum1, offset=1)
                        if ltid == Int32(0):
                            st_shared_v4_f32(
                                reduce_addr + (qk_sub_warp * Int32(8) + gid) * Int32(16),
                                lmax0, lsum0, lmax1, lsum1,
                            )
                    cute.arch.barrier(barrier_id=3, number_of_threads=256)

                    # S4: All 8 warps reduce 4 candidate-warps and rescale acc_frag.
                    wm0 = cute.make_rmem_tensor((4,), Float32)
                    ws0 = cute.make_rmem_tensor((4,), Float32)
                    wm1 = cute.make_rmem_tensor((4,), Float32)
                    ws1 = cute.make_rmem_tensor((4,), Float32)
                    bmax0 = Float32(-1.0e30)
                    bmax1 = Float32(-1.0e30)
                    for w_i in cutlass.range_constexpr(4):
                        m0v, s0v, m1v, s1v = ld_shared_v4_f32(reduce_addr + (Int32(w_i * 8) + gid) * Int32(16))
                        wm0[w_i] = m0v
                        ws0[w_i] = s0v
                        wm1[w_i] = m1v
                        ws1[w_i] = s1v
                        bmax0 = fmax_f32(bmax0, m0v)
                        bmax1 = fmax_f32(bmax1, m1v)
                    bsum0 = Float32(0.0)
                    bsum1 = Float32(0.0)
                    for w_i in cutlass.range_constexpr(4):
                        if wm0[w_i] > Float32(-1.0e29):
                            bsum0 = bsum0 + ws0[w_i] * exp2_approx(wm0[w_i] - bmax0)
                        if wm1[w_i] > Float32(-1.0e29):
                            bsum1 = bsum1 + ws1[w_i] * exp2_approx(wm1[w_i] - bmax1)
                    old_m0 = gmax_frag[0]
                    old_m1 = gmax_frag[1]
                    new_m0 = fmax_f32(old_m0, bmax0)
                    new_m1 = fmax_f32(old_m1, bmax1)
                    alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
                    alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
                    bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
                    bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
                    for nt in cutlass.range_constexpr(8):
                        bi_idx: cutlass.Constexpr = nt * 4
                        acc_frag[bi_idx + 0] = acc_frag[bi_idx + 0] * alpha0
                        acc_frag[bi_idx + 1] = acc_frag[bi_idx + 1] * alpha0
                        acc_frag[bi_idx + 2] = acc_frag[bi_idx + 2] * alpha1
                        acc_frag[bi_idx + 3] = acc_frag[bi_idx + 3] * alpha1
                    gsum_frag[0] = gsum_frag[0] * alpha0 + bsum0 * bscale0
                    gsum_frag[1] = gsum_frag[1] * alpha1 + bsum1 * bscale1
                    gmax_frag[0] = new_m0
                    gmax_frag[1] = new_m1

                    # S5: Warps 0..3 write BF16 probabilities into sm_p[1] (int) or scale-premultiplied sm_p[4] (fp8).
                    if qk_group == Int32(0):
                        wr0 = exp2_approx(lmax0 - new_m0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
                        wr1 = exp2_approx(lmax1 - new_m1) if lmax1 > Float32(-1.0e29) else Float32(0.0)
                        p0w = p0 * wr0
                        p1w = p1 * wr0
                        p2w = p2 * wr1
                        p3w = p3 * wr1
                        p_off0 = (gid * Int32(self.sm_p_stride) + c0) * Int32(2)
                        p_off1 = ((gid + Int32(8)) * Int32(self.sm_p_stride) + c0) * Int32(2)
                        if cutlass.const_expr(self.is_int_kv):
                            st_shared_u32(sm_p_addr + p_off0, pack_f32x2_to_bfloat2(p0w, p1w))
                            st_shared_u32(sm_p_addr + p_off1, pack_f32x2_to_bfloat2(p2w, p3w))
                        else:
                            sc0_0, sc0_1, sc0_2, sc0_3 = ld_shared_v4_f32(kv_buf + c0 * Int32(_FP8_RECORD_BYTES) + Int32(512))
                            sc1_0, sc1_1, sc1_2, sc1_3 = ld_shared_v4_f32(kv_buf + c1 * Int32(_FP8_RECORD_BYTES) + Int32(512))
                            st_shared_u32(sm_p_addr + p_off0, pack_f32x2_to_bfloat2(p0w * sc0_0, p1w * sc1_0))
                            st_shared_u32(sm_p_addr + p_off1, pack_f32x2_to_bfloat2(p2w * sc0_0, p3w * sc1_0))
                            st_shared_u32(sm_p_addr + Int32(self.sm_p_group_bytes) + p_off0, pack_f32x2_to_bfloat2(p0w * sc0_1, p1w * sc1_1))
                            st_shared_u32(sm_p_addr + Int32(self.sm_p_group_bytes) + p_off1, pack_f32x2_to_bfloat2(p2w * sc0_1, p3w * sc1_1))
                            st_shared_u32(sm_p_addr + Int32(2 * self.sm_p_group_bytes) + p_off0, pack_f32x2_to_bfloat2(p0w * sc0_2, p1w * sc1_2))
                            st_shared_u32(sm_p_addr + Int32(2 * self.sm_p_group_bytes) + p_off1, pack_f32x2_to_bfloat2(p2w * sc0_2, p3w * sc1_2))
                            st_shared_u32(sm_p_addr + Int32(3 * self.sm_p_group_bytes) + p_off0, pack_f32x2_to_bfloat2(p0w * sc0_3, p1w * sc1_3))
                            st_shared_u32(sm_p_addr + Int32(3 * self.sm_p_group_bytes) + p_off1, pack_f32x2_to_bfloat2(p2w * sc0_3, p3w * sc1_3))
                    cute.arch.barrier(barrier_id=3, number_of_threads=256)
                else:
                    # hpb=32, bi=32: warps 0..3 -> hg=0, warps 4..7 -> hg=1.
                    q_nope_row_base = q_nope_hg_addr + a_row * Int32(self.q_nope_smem_stride * 2) + a_col_byte
                    if cutlass.const_expr(self.is_int_kv):
                        if cutlass.const_expr(self.is_bms):
                            mean_scale = cvt_f16_bits_to_f32(
                                ld_shared_u16_zext(cand_row_addr + Int32(self.record_bytes + BMS_HEADER_SCALE_OFFSET))
                            )
                            ms_bf16x2 = pack_f32x2_to_bfloat2(mean_scale, mean_scale)
                            scale0 = cute.arch.shuffle_sync(mean_scale, ltid * Int32(8))
                            scale1 = cute.arch.shuffle_sync(mean_scale, ltid * Int32(8) + Int32(4))
                        for grp in cutlass.range_constexpr(8):
                            t0 = Float32(0.0)
                            t1 = Float32(0.0)
                            t2 = Float32(0.0)
                            t3 = Float32(0.0)
                            if cutlass.const_expr(self.content_fmt == "i8"):
                                zp = ld_shared_u8_zext(cand_row_addr + Int32(self.kv_layout.latent_zps_offset + grp))
                                kb = cand_row_addr + Int32(grp * 64) + ltid * Int32(16)
                                u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                                k_words[0] = u0
                                k_words[1] = u1
                                k_words[2] = u2
                                k_words[3] = u3
                                for ks in cutlass.range_constexpr(4):
                                    b0, b1 = u8x4_asym_sub_zp_to_bf16x2x2(k_words[ks], zp)
                                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + Int32((grp * 4 + ks) * 32))
                                    t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                            else:
                                zp_byte = ld_shared_u8_zext(
                                    cand_row_addr + Int32(self.kv_layout.latent_zps_offset + (grp >> 1))
                                )
                                zp = (zp_byte >> Uint32((grp & 1) * 4)) & Uint32(0xF)
                                kb = cand_row_addr + Int32(grp * 32) + ltid * Int32(8)
                                u0, u1 = ld_shared_v2_u32(kb)
                                if cutlass.const_expr(self.is_bms):
                                    tok_scale = cvt_f16_bits_to_f32(
                                        ld_shared_u16_zext(
                                            cand_row_addr + Int32(self.kv_layout.latent_scales_offset + grp * 2)
                                        )
                                    )
                                    if mean_scale == Float32(0.0):
                                        tok_scale = Float32(1.0)
                                    s_bf16x2 = pack_f32x2_to_bfloat2(tok_scale, tok_scale)
                                    mu0, mu1 = ld_shared_v2_u32(
                                        cand_row_addr + Int32(self.record_bytes + grp * 32) + ltid * Int32(8)
                                    )
                                    b00, b01, b10, b11, b20, b21, b30, b31 = u4x16_asym_bf16x2_fma_mu(
                                        u0, u1, zp, s_bf16x2, mu0, mu1, ms_bf16x2
                                    )
                                else:
                                    b00, b01, b10, b11 = u4x8_asym_sub_zp_to_bf16x2x4(u0, zp)
                                    b20, b21, b30, b31 = u4x8_asym_sub_zp_to_bf16x2x4(u1, zp)
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + Int32((grp * 4 + 0) * 32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b00, b01)
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + Int32((grp * 4 + 1) * 32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b10, b11)
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + Int32((grp * 4 + 2) * 32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b20, b21)
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + Int32((grp * 4 + 3) * 32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b30, b31)
                            sc_off: cutlass.Constexpr = self.kv_layout.latent_scales_offset + grp * 2
                            ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c0 * Int32(self.kv_smem_stride) + Int32(sc_off)))
                            ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c1 * Int32(self.kv_smem_stride) + Int32(sc_off)))
                            if cutlass.const_expr(self.is_bms):
                                if scale0 != Float32(0.0):
                                    ks0 = Float32(1.0)
                                if scale1 != Float32(0.0):
                                    ks1 = Float32(1.0)
                            qk0 = qk0 + t0 * ks0
                            qk1 = qk1 + t1 * ks1
                            qk2 = qk2 + t2 * ks0
                            qk3 = qk3 + t3 * ks1
                    else:
                        for blk in cutlass.range_constexpr(4):
                            kb = cand_row_addr + Int32(blk * 128) + ltid * Int32(32)
                            u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                            u4, u5, u6, u7 = ld_shared_v4_u32(kb + Int32(16))
                            k_words[0] = u0
                            k_words[1] = u1
                            k_words[2] = u2
                            k_words[3] = u3
                            k_words[4] = u4
                            k_words[5] = u5
                            k_words[6] = u6
                            k_words[7] = u7
                            t0 = Float32(0.0)
                            t1 = Float32(0.0)
                            t2 = Float32(0.0)
                            t3 = Float32(0.0)
                            for ks in cutlass.range_constexpr(8):
                                b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(k_words[ks])
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_nope_row_base + Int32((blk * 8 + ks) * 32))
                                t0, t1, t2, t3 = mma_m16n8k16_f32_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                            sc_off: cutlass.Constexpr = 512 + blk * 4
                            ks0 = ld_shared_f32(kv_buf + c0 * Int32(_FP8_RECORD_BYTES) + Int32(sc_off))
                            ks1 = ld_shared_f32(kv_buf + c1 * Int32(_FP8_RECORD_BYTES) + Int32(sc_off))
                            qk0 = qk0 + t0 * ks0
                            qk1 = qk1 + t1 * ks1
                            qk2 = qk2 + t2 * ks0
                            qk3 = qk3 + t3 * ks1

                    rope_row_addr = cand_row_addr + Int32(self.kv_layout.rope_payload_offset)
                    q_rope_row_base = q_rope_hg_addr + a_row * Int32(self.q_rope_stride * 2) + a_col_byte
                    if cutlass.const_expr(self.rope_fmt == "i8"):
                        r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.kv_layout.rope_meta_offset))
                        for ks in cutlass.range_constexpr(4):
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row_base + Int32(ks * 32))
                            b0 = u8x2_rope_to_bf16x2(
                                ld_shared_u16_zext(rope_row_addr + Int32(ks * 16) + ltid * Int32(2)),
                                r_scale, r_offset,
                            )
                            b1 = u8x2_rope_to_bf16x2(
                                ld_shared_u16_zext(rope_row_addr + Int32(ks * 16 + 8) + ltid * Int32(2)),
                                r_scale, r_offset,
                            )
                            qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1)
                    else:
                        for ks in cutlass.range_constexpr(4):
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row_base + Int32(ks * 32))
                            b0 = ld_shared_u32(rope_row_addr + Int32(ks * 32) + ltid * Int32(4))
                            b1 = ld_shared_u32(rope_row_addr + Int32(ks * 32 + 16) + ltid * Int32(4))
                            qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1)

                    v_c0 = ld_shared_i32(tok_buf + c0 * Int32(4))
                    v_c1 = ld_shared_i32(tok_buf + c1 * Int32(4))
                    qk0 = (qk0 * sm_scale_log2) if v_c0 != Int32(0) else Float32(-1.0e30)
                    qk2 = (qk2 * sm_scale_log2) if v_c0 != Int32(0) else Float32(-1.0e30)
                    qk1 = (qk1 * sm_scale_log2) if v_c1 != Int32(0) else Float32(-1.0e30)
                    qk3 = (qk3 * sm_scale_log2) if v_c1 != Int32(0) else Float32(-1.0e30)

                    lmax0 = fmax_f32(qk0, qk1)
                    lmax1 = fmax_f32(qk2, qk3)
                    lmax0 = fmax_f32(lmax0, cute.arch.shuffle_sync_bfly(lmax0, offset=2))
                    lmax1 = fmax_f32(lmax1, cute.arch.shuffle_sync_bfly(lmax1, offset=2))
                    lmax0 = fmax_f32(lmax0, cute.arch.shuffle_sync_bfly(lmax0, offset=1))
                    lmax1 = fmax_f32(lmax1, cute.arch.shuffle_sync_bfly(lmax1, offset=1))

                    p0 = exp2_approx(qk0 - lmax0) if (v_c0 != Int32(0) and lmax0 > Float32(-1.0e29)) else Float32(0.0)
                    p1 = exp2_approx(qk1 - lmax0) if (v_c1 != Int32(0) and lmax0 > Float32(-1.0e29)) else Float32(0.0)
                    p2 = exp2_approx(qk2 - lmax1) if (v_c0 != Int32(0) and lmax1 > Float32(-1.0e29)) else Float32(0.0)
                    p3 = exp2_approx(qk3 - lmax1) if (v_c1 != Int32(0) and lmax1 > Float32(-1.0e29)) else Float32(0.0)
                    lsum0 = p0 + p1
                    lsum1 = p2 + p3
                    lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=2)
                    lsum1 = lsum1 + cute.arch.shuffle_sync_bfly(lsum1, offset=2)
                    lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=1)
                    lsum1 = lsum1 + cute.arch.shuffle_sync_bfly(lsum1, offset=1)

                    if ltid == Int32(0):
                        st_shared_v4_f32(
                            reduce_addr + (warp_id * Int32(8) + gid) * Int32(16),
                            lmax0, lsum0, lmax1, lsum1,
                        )
                    cute.arch.barrier(barrier_id=3, number_of_threads=256)

                    my_new_max0 = Float32(-1.0e30)
                    my_new_max1 = Float32(-1.0e30)
                    for hg in cutlass.range_constexpr(2):
                        wm0 = cute.make_rmem_tensor((4,), Float32)
                        ws0 = cute.make_rmem_tensor((4,), Float32)
                        wm1 = cute.make_rmem_tensor((4,), Float32)
                        ws1 = cute.make_rmem_tensor((4,), Float32)
                        bmax0 = Float32(-1.0e30)
                        bmax1 = Float32(-1.0e30)
                        for w_i in cutlass.range_constexpr(4):
                            w_slot: cutlass.Constexpr = hg * 4 + w_i
                            m0v, s0v, m1v, s1v = ld_shared_v4_f32(
                                reduce_addr + (Int32(w_slot * 8) + gid) * Int32(16)
                            )
                            wm0[w_i] = m0v
                            ws0[w_i] = s0v
                            wm1[w_i] = m1v
                            ws1[w_i] = s1v
                            bmax0 = fmax_f32(bmax0, m0v)
                            bmax1 = fmax_f32(bmax1, m1v)
                        bsum0 = Float32(0.0)
                        bsum1 = Float32(0.0)
                        for w_i in cutlass.range_constexpr(4):
                            if wm0[w_i] > Float32(-1.0e29):
                                bsum0 = bsum0 + ws0[w_i] * exp2_approx(wm0[w_i] - bmax0)
                            if wm1[w_i] > Float32(-1.0e29):
                                bsum1 = bsum1 + ws1[w_i] * exp2_approx(wm1[w_i] - bmax1)
                        old_m0 = gmax_frag[hg * 2 + 0]
                        old_m1 = gmax_frag[hg * 2 + 1]
                        new_m0 = fmax_f32(old_m0, bmax0)
                        new_m1 = fmax_f32(old_m1, bmax1)
                        alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
                        alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
                        bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
                        bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
                        for nt in cutlass.range_constexpr(8):
                            bi_idx: cutlass.Constexpr = (hg * 8 + nt) * 4
                            acc_frag[bi_idx + 0] = acc_frag[bi_idx + 0] * alpha0
                            acc_frag[bi_idx + 1] = acc_frag[bi_idx + 1] * alpha0
                            acc_frag[bi_idx + 2] = acc_frag[bi_idx + 2] * alpha1
                            acc_frag[bi_idx + 3] = acc_frag[bi_idx + 3] * alpha1
                        gsum_frag[hg * 2 + 0] = gsum_frag[hg * 2 + 0] * alpha0 + bsum0 * bscale0
                        gsum_frag[hg * 2 + 1] = gsum_frag[hg * 2 + 1] * alpha1 + bsum1 * bscale1
                        gmax_frag[hg * 2 + 0] = new_m0
                        gmax_frag[hg * 2 + 1] = new_m1
                        if qk_group == Int32(hg):
                            my_new_max0 = new_m0
                            my_new_max1 = new_m1

                    wr0 = exp2_approx(lmax0 - my_new_max0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
                    wr1 = exp2_approx(lmax1 - my_new_max1) if lmax1 > Float32(-1.0e29) else Float32(0.0)
                    p0w = p0 * wr0
                    p1w = p1 * wr0
                    p2w = p2 * wr1
                    p3w = p3 * wr1
                    p_row0 = qk_group * Int32(16) + gid
                    p_off0 = (p_row0 * Int32(self.sm_p_stride) + c0) * Int32(2)
                    p_off1 = ((p_row0 + Int32(8)) * Int32(self.sm_p_stride) + c0) * Int32(2)
                    if cutlass.const_expr(self.is_int_kv):
                        st_shared_u32(sm_p_addr + p_off0, pack_f32x2_to_bfloat2(p0w, p1w))
                        st_shared_u32(sm_p_addr + p_off1, pack_f32x2_to_bfloat2(p2w, p3w))
                    else:
                        sc0_0, sc0_1, sc0_2, sc0_3 = ld_shared_v4_f32(kv_buf + c0 * Int32(_FP8_RECORD_BYTES) + Int32(512))
                        sc1_0, sc1_1, sc1_2, sc1_3 = ld_shared_v4_f32(kv_buf + c1 * Int32(_FP8_RECORD_BYTES) + Int32(512))
                        st_shared_u32(sm_p_addr + p_off0, pack_f32x2_to_bfloat2(p0w * sc0_0, p1w * sc1_0))
                        st_shared_u32(sm_p_addr + p_off1, pack_f32x2_to_bfloat2(p2w * sc0_0, p3w * sc1_0))
                        st_shared_u32(sm_p_addr + Int32(self.sm_p_group_bytes) + p_off0, pack_f32x2_to_bfloat2(p0w * sc0_1, p1w * sc1_1))
                        st_shared_u32(sm_p_addr + Int32(self.sm_p_group_bytes) + p_off1, pack_f32x2_to_bfloat2(p2w * sc0_1, p3w * sc1_1))
                        st_shared_u32(sm_p_addr + Int32(2 * self.sm_p_group_bytes) + p_off0, pack_f32x2_to_bfloat2(p0w * sc0_2, p1w * sc1_2))
                        st_shared_u32(sm_p_addr + Int32(2 * self.sm_p_group_bytes) + p_off1, pack_f32x2_to_bfloat2(p2w * sc0_2, p3w * sc1_2))
                        st_shared_u32(sm_p_addr + Int32(3 * self.sm_p_group_bytes) + p_off0, pack_f32x2_to_bfloat2(p0w * sc0_3, p1w * sc1_3))
                        st_shared_u32(sm_p_addr + Int32(3 * self.sm_p_group_bytes) + p_off1, pack_f32x2_to_bfloat2(p2w * sc0_3, p3w * sc1_3))
                    cute.arch.barrier(barrier_id=3, number_of_threads=256)

                # S6: PV via ldmatrix_m16n16x1_trans_b8 + in-register V widen + m16n8k16 BF16 MMA.
                pv_k_steps: cutlass.Constexpr = self.bi // 16
                if cutlass.const_expr(self.is_int_kv):
                    v_grp_bytes: cutlass.Constexpr = 64 if self.content_fmt == "i8" else 32
                    vbase = kv_buf + v_perm_row * Int32(self.kv_smem_stride) + warp_id * Int32(v_grp_bytes)
                    s_off = Int32(self.kv_layout.latent_scales_offset) + warp_id * Int32(2)
                    if cutlass.const_expr(self.content_fmt == "i8"):
                        z_off = Int32(self.kv_layout.latent_zps_offset) + warp_id
                    else:
                        z_off = Int32(self.kv_layout.latent_zps_offset) + (warp_id >> Int32(1))
                        z_shift = Uint32((warp_id & Int32(1)) * Int32(4))
                    for ks in cutlass.range_constexpr(pv_k_steps):
                        pa0, pa1, pa2, pa3 = ldmatrix_m8n8x4_b16(sm_p_g_addr + p_ld_off + Int32(ks * 32))
                        if cutlass.const_expr(self.n_hg == 2):
                            pb0, pb1, pb2, pb3 = ldmatrix_m8n8x4_b16(
                                sm_p_g_addr + Int32(16 * self.sm_p_stride * 2) + p_ld_off + Int32(ks * 32)
                            )
                        k0 = Int32(ks * 16) + ltid * Int32(2)
                        k1 = k0 + Int32(1)
                        k2 = k0 + Int32(8)
                        k3 = k0 + Int32(9)
                        s0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + s_off))
                        s1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + s_off))
                        s2 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + s_off))
                        s3 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + s_off))
                        if cutlass.const_expr(self.content_fmt == "i8"):
                            z0 = ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off)
                            z1 = ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off)
                            z2 = ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off)
                            z3 = ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off)
                            next_code = Uint32(0)
                            for nt in cutlass.range_constexpr(8):
                                code = Uint32(0)
                                if cutlass.const_expr(nt % 2 == 0):
                                    code, next_code = ldmatrix_m16n16x1_trans_b8(
                                        vbase + Int32(ks * 16 * self.kv_smem_stride + (nt // 2) * 16)
                                    )
                                else:
                                    code = next_code
                                vb0, vb1 = u8x4_per_elem_asym_to_bf16x2x2(code, s0, s1, s2, s3, z0, z1, z2, z3)
                                bi0: cutlass.Constexpr = nt * 4
                                d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                                    acc_frag[bi0 + 0], acc_frag[bi0 + 1], acc_frag[bi0 + 2], acc_frag[bi0 + 3],
                                    pa0, pa1, pa2, pa3, vb0, vb1,
                                )
                                acc_frag[bi0 + 0] = d0
                                acc_frag[bi0 + 1] = d1
                                acc_frag[bi0 + 2] = d2
                                acc_frag[bi0 + 3] = d3
                                if cutlass.const_expr(self.n_hg == 2):
                                    bi1: cutlass.Constexpr = (8 + nt) * 4
                                    e0, e1, e2, e3 = mma_m16n8k16_f32_bf16(
                                        acc_frag[bi1 + 0], acc_frag[bi1 + 1], acc_frag[bi1 + 2], acc_frag[bi1 + 3],
                                        pb0, pb1, pb2, pb3, vb0, vb1,
                                    )
                                    acc_frag[bi1 + 0] = e0
                                    acc_frag[bi1 + 1] = e1
                                    acc_frag[bi1 + 2] = e2
                                    acc_frag[bi1 + 3] = e3
                        else:
                            z0 = (ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF)
                            z1 = (ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF)
                            z2 = (ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF)
                            z3 = (ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off) >> z_shift) & Uint32(0xF)
                            if cutlass.const_expr(self.is_bms):
                                fc0 = -(Float32(Int32(128) + Int32(z0)) * s0)
                                fc1 = -(Float32(Int32(128) + Int32(z1)) * s1)
                                fc2 = -(Float32(Int32(128) + Int32(z2)) * s2)
                                fc3 = -(Float32(Int32(128) + Int32(z3)) * s3)
                                ms_off = Int32(self.record_bytes + BMS_HEADER_SCALE_OFFSET)
                                ms0 = cvt_f16_bits_to_f32(
                                    ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + ms_off)
                                )
                                ms1 = cvt_f16_bits_to_f32(
                                    ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + ms_off)
                                )
                                ms2 = cvt_f16_bits_to_f32(
                                    ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + ms_off)
                                )
                                ms3 = cvt_f16_bits_to_f32(
                                    ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + ms_off)
                                )
                            next_code = Uint32(0)
                            next_mu = Uint32(0)
                            for p_idx in cutlass.range_constexpr(4):
                                code = Uint32(0)
                                mu_word = Uint32(0)
                                if cutlass.const_expr(p_idx % 2 == 0):
                                    code, next_code = ldmatrix_m16n16x1_trans_b8(
                                        vbase + Int32(ks * 16 * self.kv_smem_stride + (p_idx // 2) * 16)
                                    )
                                    if cutlass.const_expr(self.is_bms):
                                        mu_word, next_mu = ldmatrix_m16n16x1_trans_b8(
                                            vbase
                                            + Int32(
                                                ks * 16 * self.kv_smem_stride
                                                + self.record_bytes
                                                + (p_idx // 2) * 16
                                            )
                                        )
                                        mu_word = mu_word ^ Uint32(0x88888888)
                                        next_mu = next_mu ^ Uint32(0x88888888)
                                else:
                                    code = next_code
                                    if cutlass.const_expr(self.is_bms):
                                        mu_word = next_mu
                                lo_code = code & Uint32(0x0F0F0F0F)
                                hi_code = (code >> Uint32(4)) & Uint32(0x0F0F0F0F)
                                if cutlass.const_expr(self.is_bms):
                                    vb_e0, vb_e1 = u4x4_cand_asym_f32_fma_mu(
                                        lo_code, s0, s1, s2, s3, fc0, fc1, fc2, fc3,
                                        mu_word & Uint32(0x0F0F0F0F), ms0, ms1, ms2, ms3,
                                    )
                                else:
                                    vb_e0, vb_e1 = u8x4_per_elem_asym_to_bf16x2x2(
                                        lo_code, s0, s1, s2, s3, z0, z1, z2, z3
                                    )
                                bi_e0: cutlass.Constexpr = (p_idx * 2) * 4
                                d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                                    acc_frag[bi_e0 + 0], acc_frag[bi_e0 + 1], acc_frag[bi_e0 + 2], acc_frag[bi_e0 + 3],
                                    pa0, pa1, pa2, pa3, vb_e0, vb_e1,
                                )
                                acc_frag[bi_e0 + 0] = d0
                                acc_frag[bi_e0 + 1] = d1
                                acc_frag[bi_e0 + 2] = d2
                                acc_frag[bi_e0 + 3] = d3
                                if cutlass.const_expr(self.n_hg == 2):
                                    bi_e1: cutlass.Constexpr = (8 + p_idx * 2) * 4
                                    e0, e1, e2, e3 = mma_m16n8k16_f32_bf16(
                                        acc_frag[bi_e1 + 0], acc_frag[bi_e1 + 1], acc_frag[bi_e1 + 2], acc_frag[bi_e1 + 3],
                                        pb0, pb1, pb2, pb3, vb_e0, vb_e1,
                                    )
                                    acc_frag[bi_e1 + 0] = e0
                                    acc_frag[bi_e1 + 1] = e1
                                    acc_frag[bi_e1 + 2] = e2
                                    acc_frag[bi_e1 + 3] = e3
                                if cutlass.const_expr(self.is_bms):
                                    vb_o0, vb_o1 = u4x4_cand_asym_f32_fma_mu(
                                        hi_code, s0, s1, s2, s3, fc0, fc1, fc2, fc3,
                                        (mu_word >> Uint32(4)) & Uint32(0x0F0F0F0F), ms0, ms1, ms2, ms3,
                                    )
                                else:
                                    vb_o0, vb_o1 = u8x4_per_elem_asym_to_bf16x2x2(
                                        hi_code, s0, s1, s2, s3, z0, z1, z2, z3
                                    )
                                bi_o0: cutlass.Constexpr = (p_idx * 2 + 1) * 4
                                d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                                    acc_frag[bi_o0 + 0], acc_frag[bi_o0 + 1], acc_frag[bi_o0 + 2], acc_frag[bi_o0 + 3],
                                    pa0, pa1, pa2, pa3, vb_o0, vb_o1,
                                )
                                acc_frag[bi_o0 + 0] = d0
                                acc_frag[bi_o0 + 1] = d1
                                acc_frag[bi_o0 + 2] = d2
                                acc_frag[bi_o0 + 3] = d3
                                if cutlass.const_expr(self.n_hg == 2):
                                    bi_o1: cutlass.Constexpr = (8 + p_idx * 2 + 1) * 4
                                    e0, e1, e2, e3 = mma_m16n8k16_f32_bf16(
                                        acc_frag[bi_o1 + 0], acc_frag[bi_o1 + 1], acc_frag[bi_o1 + 2], acc_frag[bi_o1 + 3],
                                        pb0, pb1, pb2, pb3, vb_o0, vb_o1,
                                    )
                                    acc_frag[bi_o1 + 0] = e0
                                    acc_frag[bi_o1 + 1] = e1
                                    acc_frag[bi_o1 + 2] = e2
                                    acc_frag[bi_o1 + 3] = e3
                else:
                    vbase = kv_buf + v_perm_row * Int32(_FP8_RECORD_BYTES) + warp_id * Int32(64)
                    for ks in cutlass.range_constexpr(pv_k_steps):
                        pa0, pa1, pa2, pa3 = ldmatrix_m8n8x4_b16(sm_p_g_addr + p_ld_off + Int32(ks * 32))
                        if cutlass.const_expr(self.n_hg == 2):
                            pb0, pb1, pb2, pb3 = ldmatrix_m8n8x4_b16(
                                sm_p_g_addr + Int32(16 * self.sm_p_stride * 2) + p_ld_off + Int32(ks * 32)
                            )
                        next_code = Uint32(0)
                        for nt in cutlass.range_constexpr(8):
                            code = Uint32(0)
                            if cutlass.const_expr(nt % 2 == 0):
                                code, next_code = ldmatrix_m16n16x1_trans_b8(
                                    vbase + Int32(ks * 16 * _FP8_RECORD_BYTES + (nt // 2) * 16)
                                )
                            else:
                                code = next_code
                            vb0, vb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(code)
                            bi0: cutlass.Constexpr = nt * 4
                            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                                acc_frag[bi0 + 0], acc_frag[bi0 + 1], acc_frag[bi0 + 2], acc_frag[bi0 + 3],
                                pa0, pa1, pa2, pa3, vb0, vb1,
                            )
                            acc_frag[bi0 + 0] = d0
                            acc_frag[bi0 + 1] = d1
                            acc_frag[bi0 + 2] = d2
                            acc_frag[bi0 + 3] = d3
                            if cutlass.const_expr(self.n_hg == 2):
                                bi1: cutlass.Constexpr = (8 + nt) * 4
                                e0, e1, e2, e3 = mma_m16n8k16_f32_bf16(
                                    acc_frag[bi1 + 0], acc_frag[bi1 + 1], acc_frag[bi1 + 2], acc_frag[bi1 + 3],
                                    pb0, pb1, pb2, pb3, vb0, vb1,
                                )
                                acc_frag[bi1 + 0] = e0
                                acc_frag[bi1 + 1] = e1
                                acc_frag[bi1 + 2] = e2
                                acc_frag[bi1 + 3] = e3

                cute.arch.barrier(barrier_id=3, number_of_threads=256)
                if cutlass.const_expr(use_warp_mbar):
                    cute.arch.mbarrier_arrive(mbar_base + Int32(2) + cons_idx)
                elif tid == Int32(0):
                    cute.arch.mbarrier_arrive(mbar_base + Int32(2) + cons_idx)
                cons_idx = cons_idx ^ Int32(1)
                if cons_idx == Int32(0):
                    cons_phase = cons_phase ^ Int32(1)

            # S7: Epilogue.
            if cutlass.const_expr(self.max_splits > 1):
                if eff_splits > Int32(1):
                    self._write_epilogue(
                        acc_frag, gmax_frag, gsum_frag, partial_output, partial_lse,
                        query_row, head_base, split, warp_id, lane, has_splits=True,
                    )
                else:
                    self._write_epilogue(
                        acc_frag, gmax_frag, gsum_frag, output, final_lse,
                        query_row, head_base, split, warp_id, lane, has_splits=False,
                    )
            else:
                self._write_epilogue(
                    acc_frag, gmax_frag, gsum_frag, output, final_lse,
                    query_row, head_base, split, warp_id, lane, has_splits=False,
                )


@cute.jit
def _io_gather_fp8_bi32_no_tokbuf(
    cache_base: Int64,
    page_table: cute.Tensor,
    row_table_offset: Int64,
    kv_dst_addr: Int32,
    full_mbar_ptr,
    token_begin: Int32,
    visible_begin: Int32,
    visible_end: Int32,
    io_lane: Int32,
    *,
    record_bytes: cutlass.Constexpr = _FP8_RECORD_BYTES,
    zero_bytes: cutlass.Constexpr = 528,
):
    """Gather one 32-token half-page SWA chunk of raw quantized MLA records (no tok_valid SMEM)."""
    full_mbar_addr = shared_ptr_to_u32(full_mbar_ptr)
    valid_lo = visible_begin - token_begin
    if valid_lo < Int32(0):
        valid_lo = Int32(0)
    if valid_lo > Int32(32):
        valid_lo = Int32(32)
    valid_hi = visible_end - token_begin
    if valid_hi < Int32(0):
        valid_hi = Int32(0)
    if valid_hi > Int32(32):
        valid_hi = Int32(32)
    valid_cnt = valid_hi - valid_lo
    if valid_cnt < Int32(0):
        valid_cnt = Int32(0)

    if io_lane < valid_lo or io_lane >= valid_hi:
        _zero_smem_bytes(kv_dst_addr + io_lane * Int32(record_bytes), num_bytes=zero_bytes)

    cute.arch.sync_warp()
    cute.arch.fence_acq_rel_cta()
    if io_lane == Int32(0):
        cute.arch.mbarrier_arrive_and_expect_tx(
            full_mbar_ptr, valid_cnt * Int32(record_bytes)
        )
        if valid_cnt > Int32(0):
            logical_page = token_begin // Int32(64)
            in_page = token_begin - logical_page * Int32(64)
            phys_page = Int64(Int32(page_table[row_table_offset + Int64(logical_page)]))
            page_src = (
                cache_base
                + phys_page * Int64(64 * record_bytes)
                + Int64(in_page + valid_lo) * Int64(record_bytes)
            )
            cp_async_bulk_g2s_mbar(
                kv_dst_addr + valid_lo * Int32(record_bytes),
                page_src,
                valid_cnt * Int32(record_bytes),
                full_mbar_addr,
            )


class _Hy4Swa2WgForward:
    """True double-buffered 2-WG (16 math + 1 IO = 544 threads) raw-record SWA-512 kernel.

    ``hpb=8, bi=32, 4 KV stages``: WG0 double-buffers ``kv[0, 2]`` (even chunks)
    and WG1 double-buffers ``kv[1, 3]`` (odd chunks) with 100% IO overlap, 2-way K-split QK,
    XOR-swizzled SMEM ``q_nope`` + ``q_rope`` (zero global LDGs in loop), dedicated ``reduce``,
    XOR-swizzled ``sm_p[2][1]`` (``i8``/``i4``, reclaiming 3,072 B with in-register 64-dim V dequant
    so ``i8:bf16`` 672 B fits under 101,376 B!) or ``sm_p[2][4]`` (FP8), and full-FP32 in-SMEM
    merge inside dead ``kv``.
    """

    hpb = 8
    bi = 32
    sm_p_group_elems = 8 * 32
    sm_p_group_bytes = sm_p_group_elems * 2    # 512 B
    qk_part_wg_bytes = 4 * 32 * 2 * 4          # 1,024 B (4 cand-warps x 32 lanes x 2 floats)
    reduce_wg_bytes = 4 * 8 * 2 * 4            # 256 B (4 cand-warps x 8 heads x 2 floats)

    def __init__(
        self,
        *,
        num_heads: int,
        page_size: int,
        window_size: int | None,
        kv_layout: MlaRecordLayout | None = None,
    ):
        self.kv_layout = mla_record_layout("fp8", "bf16") if kv_layout is None else kv_layout
        self.record_bytes = int(self.kv_layout.record_bytes)
        self.content_fmt = self.kv_layout.content_fmt
        self.rope_fmt = self.kv_layout.rope_fmt
        self.is_int_kv = self.content_fmt in ("i8", "i4")
        self.zero_bytes = self.record_bytes if self.is_int_kv else 528
        self.sm_p_copies = 1 if self.is_int_kv else 4
        self.sm_p_wg_bytes = self.sm_p_copies * self.sm_p_group_bytes
        if 4 * self.bi * self.record_bytes < 16448:
            raise ValueError(
                f"dead kv buffer ({4 * self.bi * self.record_bytes} B) too small for 16,448 B in-SMEM merge"
            )
        self.num_heads = int(num_heads)
        self.head_tiles = self.num_heads // self.hpb
        self.page_size = int(page_size)
        self.window_size = None if window_size is None else int(window_size)
        self.singleton_requests = (self.page_size == 1)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, 4 * self.bi * self.record_bytes], 128],
            "q_nope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * 512], 128],
            "q_rope": cute.struct.Align[cute.struct.MemRange[BFloat16, self.hpb * 64], 128],
            "sm_p": cute.struct.Align[cute.struct.MemRange[BFloat16, 2 * self.sm_p_copies * self.sm_p_group_elems], 128],
            "qk_part": cute.struct.Align[cute.struct.MemRange[Float32, 2 * 4 * 32 * 2], 16],
            "reduce": cute.struct.Align[cute.struct.MemRange[Float32, 2 * 4 * 8 * 2], 16],
            "mbar": cute.struct.Align[cute.struct.MemRange[cutlass.Uint64, 8], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        sm_scale_log2: Float32,
        page_table_width: Int64,
        rows: Int32,
        batch: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            output, final_lse, sm_scale_log2, page_table_width, batch,
        ).launch(
            grid=(rows, self.head_tiles, 1),
            block=(544, 1, 1),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.jit
    def _run_wg_loop(
        self,
        wg_chunks: Int32,
        first_wg_chunk: Int32,
        visible_begin: Int32,
        visible_end: Int32,
        kv_base_addr: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        sm_p_wg_addr: Int32,
        qk_part_wg_addr: Int32,
        reduce_wg_addr: Int32,
        mbar_base,
        sm_scale_log2: Float32,
        w_in_wg: Int32,
        wg_tid: Int32,
        lane: Int32,
        gid: Int32,
        ltid: Int32,
        acc_frag,
        *,
        slot_bias: cutlass.Constexpr,
        barrier_id: cutlass.Constexpr,
    ):
        gmax0 = Float32(-1.0e30)
        gsum0 = Float32(0.0)
        qk_half = w_in_wg >> Int32(2)         # 0: blk 0..1 + rope 0..1; 1: blk 2..3 + rope 2..3
        qk_sub_warp = w_in_wg & Int32(3)      # 0..3 -> 32 candidates (8/warp)
        warp_first_cand = qk_sub_warp * Int32(8)
        c0 = warp_first_cand + ltid * Int32(2)
        c1 = c0 + Int32(1)
        cand_row_off = (warp_first_cand + gid) * Int32(self.record_bytes)

        a_row = lane & Int32(7)
        a_half = (lane >> Int32(3)) & Int32(1)
        l16 = lane & Int32(15)
        v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        sm_p_g_addr = (
            sm_p_wg_addr
            if cutlass.const_expr(self.is_int_kv)
            else sm_p_wg_addr + (w_in_wg >> Int32(1)) * Int32(self.sm_p_group_bytes)
        )
        v_grp_bytes: cutlass.Constexpr = 32 if self.content_fmt == "i4" else 64
        v_lane_off = v_perm_row * Int32(self.record_bytes) + w_in_wg * Int32(v_grp_bytes)
        p_write_off = gid * Int32(64) + (qk_sub_warp ^ (gid >> Int32(1))) * Int32(16) + ltid * Int32(4)
        qk_part_off = (qk_sub_warp * Int32(32) + lane) * Int32(8)
        kv_stage_bytes = Int32(self.bi * self.record_bytes)

        k_half = cute.make_rmem_tensor((4,), Uint32)
        cons_phase = Int32(0)
        for it in cutlass.range(wg_chunks, unroll=1):
            sub = Int32(it) & Int32(1)
            slot = Int32(slot_bias) + sub * Int32(2)
            cute.arch.mbarrier_wait(mbar_base + slot, phase=cons_phase)
            kv_buf = kv_base_addr + slot * kv_stage_bytes
            cand_row_addr = kv_buf + cand_row_off
            tok_base = (first_wg_chunk + Int32(it) * Int32(2)) * Int32(32)

            # S1 + S2: 2-way K-split QK (XOR-swizzled SMEM q_nope + q_rope, 0 global LDGs).
            qk0 = Float32(0.0)
            qk1 = Float32(0.0)
            if cutlass.const_expr(self.is_int_kv):
                grp_start = qk_half * Int32(4)
                for grp_i in cutlass.range(4, unroll=1):
                    grp = grp_start + Int32(grp_i)
                    t0 = Float32(0.0)
                    t1 = Float32(0.0)
                    if cutlass.const_expr(self.content_fmt == "i8"):
                        zp = ld_shared_u8_zext(cand_row_addr + Int32(self.kv_layout.latent_zps_offset) + grp)
                        kb = cand_row_addr + grp * Int32(64) + ltid * Int32(16)
                        u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                        k_half[0] = u0
                        k_half[1] = u1
                        k_half[2] = u2
                        k_half[3] = u3
                        for ks in cutlass.range_constexpr(4):
                            b0, b1 = u8x4_asym_sub_zp_to_bf16x2x2(k_half[ks], zp)
                            swiz_ch = (Int32(ks * 2) + a_half) ^ a_row
                            a0, a2 = ldmatrix_m8n8x2_b16(
                                q_nope_addr + (grp * Int32(8) + a_row) * Int32(128) + swiz_ch * Int32(16)
                            )
                            t0, t1, _, _ = mma_m16n8k16_f32_bf16(
                                t0, t1, Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                    else:
                        zp_byte = ld_shared_u8_zext(
                            cand_row_addr + Int32(self.kv_layout.latent_zps_offset) + (grp >> Int32(1))
                        )
                        zp = (zp_byte >> Uint32((grp & Int32(1)) * Int32(4))) & Uint32(0xF)
                        kb = cand_row_addr + grp * Int32(32) + ltid * Int32(8)
                        u0, u1 = ld_shared_v2_u32(kb)
                        b00, b01, b10, b11 = u4x8_asym_sub_zp_to_bf16x2x4(u0, zp)
                        q_grp_row = q_nope_addr + (grp * Int32(8) + a_row) * Int32(128)
                        a0, a2 = ldmatrix_m8n8x2_b16(q_grp_row + ((Int32(0) + a_half) ^ a_row) * Int32(16))
                        t0, t1, _, _ = mma_m16n8k16_f32_bf16(
                            t0, t1, Float32(0.0), Float32(0.0), a0, Uint32(0), a2, Uint32(0), b00, b01
                        )
                        a0, a2 = ldmatrix_m8n8x2_b16(q_grp_row + ((Int32(2) + a_half) ^ a_row) * Int32(16))
                        t0, t1, _, _ = mma_m16n8k16_f32_bf16(
                            t0, t1, Float32(0.0), Float32(0.0), a0, Uint32(0), a2, Uint32(0), b10, b11
                        )
                        b20, b21, b30, b31 = u4x8_asym_sub_zp_to_bf16x2x4(u1, zp)
                        a0, a2 = ldmatrix_m8n8x2_b16(q_grp_row + ((Int32(4) + a_half) ^ a_row) * Int32(16))
                        t0, t1, _, _ = mma_m16n8k16_f32_bf16(
                            t0, t1, Float32(0.0), Float32(0.0), a0, Uint32(0), a2, Uint32(0), b20, b21
                        )
                        a0, a2 = ldmatrix_m8n8x2_b16(q_grp_row + ((Int32(6) + a_half) ^ a_row) * Int32(16))
                        t0, t1, _, _ = mma_m16n8k16_f32_bf16(
                            t0, t1, Float32(0.0), Float32(0.0), a0, Uint32(0), a2, Uint32(0), b30, b31
                        )
                    sc_off = Int32(self.kv_layout.latent_scales_offset) + grp * Int32(2)
                    ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c0 * Int32(self.record_bytes) + sc_off))
                    ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + c1 * Int32(self.record_bytes) + sc_off))
                    qk0 = qk0 + t0 * ks0
                    qk1 = qk1 + t1 * ks1
            else:
                blk_start = qk_half * Int32(2)
                for blk_i in cutlass.range(2, unroll=1):
                    blk = blk_start + Int32(blk_i)
                    t0 = Float32(0.0)
                    t1 = Float32(0.0)
                    for hk in cutlass.range_constexpr(2):
                        kb = cand_row_addr + blk * Int32(128) + Int32(hk * 16) + ltid * Int32(32)
                        u0, u1, u2, u3 = ld_shared_v4_u32(kb)
                        k_half[0] = u0
                        k_half[1] = u1
                        k_half[2] = u2
                        k_half[3] = u3
                        for j in cutlass.range_constexpr(4):
                            ks: cutlass.Constexpr = hk * 4 + j
                            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(k_half[j])
                            swiz_ch = (Int32(ks * 2) + a_half) ^ a_row
                            a0, a2 = ldmatrix_m8n8x2_b16(
                                q_nope_addr + (blk * Int32(8) + a_row) * Int32(256) + swiz_ch * Int32(16)
                            )
                            t0, t1, _, _ = mma_m16n8k16_f32_bf16(
                                t0, t1, Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                    sc_off = Int32(512) + blk * Int32(4)
                    ks0 = ld_shared_f32(kv_buf + c0 * Int32(_FP8_RECORD_BYTES) + sc_off)
                    ks1 = ld_shared_f32(kv_buf + c1 * Int32(_FP8_RECORD_BYTES) + sc_off)
                    qk0 = qk0 + t0 * ks0
                    qk1 = qk1 + t1 * ks1

            rope_row_addr = cand_row_addr + Int32(self.kv_layout.rope_payload_offset)
            rope_start = qk_half * Int32(2)
            if cutlass.const_expr(self.rope_fmt == "i8"):
                r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.kv_layout.rope_meta_offset))
                for rks_i in cutlass.range_constexpr(2):
                    rks = rope_start + Int32(rks_i)
                    swiz_r = (rks * Int32(2) + a_half) ^ a_row
                    a0, a2 = ldmatrix_m8n8x2_b16(q_rope_addr + a_row * Int32(128) + swiz_r * Int32(16))
                    b0 = u8x2_rope_to_bf16x2(
                        ld_shared_u16_zext(rope_row_addr + rks * Int32(16) + ltid * Int32(2)),
                        r_scale, r_offset,
                    )
                    b1 = u8x2_rope_to_bf16x2(
                        ld_shared_u16_zext(rope_row_addr + rks * Int32(16) + Int32(8) + ltid * Int32(2)),
                        r_scale, r_offset,
                    )
                    qk0, qk1, _, _ = mma_m16n8k16_f32_bf16(
                        qk0, qk1, Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b0, b1,
                    )
            else:
                for rks_i in cutlass.range_constexpr(2):
                    rks = rope_start + Int32(rks_i)
                    swiz_r = (rks * Int32(2) + a_half) ^ a_row
                    a0, a2 = ldmatrix_m8n8x2_b16(q_rope_addr + a_row * Int32(128) + swiz_r * Int32(16))
                    b0 = ld_shared_u32(rope_row_addr + rks * Int32(32) + ltid * Int32(4))
                    b1 = ld_shared_u32(rope_row_addr + rks * Int32(32) + Int32(16) + ltid * Int32(4))
                    qk0, qk1, _, _ = mma_m16n8k16_f32_bf16(
                        qk0, qk1, Float32(0.0), Float32(0.0),
                        a0, Uint32(0), a2, Uint32(0), b0, b1,
                    )

            if qk_half == Int32(1):
                st_shared_f32(qk_part_wg_addr + qk_part_off, qk0)
                st_shared_f32(qk_part_wg_addr + qk_part_off + Int32(4), qk1)
            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)

            lmax0 = Float32(-1.0e30)
            p0 = Float32(0.0)
            p1 = Float32(0.0)
            if qk_half == Int32(0):
                qk0 = qk0 + ld_shared_f32(qk_part_wg_addr + qk_part_off)
                qk1 = qk1 + ld_shared_f32(qk_part_wg_addr + qk_part_off + Int32(4))
                t_c0 = tok_base + c0
                t_c1 = tok_base + c1
                v_c0 = Int32(1) if (t_c0 >= visible_begin and t_c0 < visible_end) else Int32(0)
                v_c1 = Int32(1) if (t_c1 >= visible_begin and t_c1 < visible_end) else Int32(0)
                qk0 = (qk0 * sm_scale_log2) if v_c0 != Int32(0) else Float32(-1.0e30)
                qk1 = (qk1 * sm_scale_log2) if v_c1 != Int32(0) else Float32(-1.0e30)

                lmax0 = fmax_f32(qk0, qk1)
                lmax0 = fmax_f32(lmax0, cute.arch.shuffle_sync_bfly(lmax0, offset=2))
                lmax0 = fmax_f32(lmax0, cute.arch.shuffle_sync_bfly(lmax0, offset=1))

                p0 = exp2_approx(qk0 - lmax0) if (v_c0 != Int32(0) and lmax0 > Float32(-1.0e29)) else Float32(0.0)
                p1 = exp2_approx(qk1 - lmax0) if (v_c1 != Int32(0) and lmax0 > Float32(-1.0e29)) else Float32(0.0)
                lsum0 = p0 + p1
                lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=2)
                lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=1)

                if ltid == Int32(0):
                    red_off = (qk_sub_warp * Int32(8) + gid) * Int32(8)
                    st_shared_f32(reduce_wg_addr + red_off, lmax0)
                    st_shared_f32(reduce_wg_addr + red_off + Int32(4), lsum0)
            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)

            # S4: All 8 warps in this WG reduce 4 candidate-warps from dedicated reduce_wg_addr.
            bmax0 = Float32(-1.0e30)
            for w_i in cutlass.range_constexpr(4):
                mv = ld_shared_f32(reduce_wg_addr + (Int32(w_i * 8) + gid) * Int32(8))
                bmax0 = fmax_f32(bmax0, mv)
            bsum0 = Float32(0.0)
            for w_i in cutlass.range_constexpr(4):
                r_off = (Int32(w_i * 8) + gid) * Int32(8)
                mv = ld_shared_f32(reduce_wg_addr + r_off)
                sv = ld_shared_f32(reduce_wg_addr + r_off + Int32(4))
                if mv > Float32(-1.0e29):
                    bsum0 = bsum0 + sv * exp2_approx(mv - bmax0)

            old_m0 = gmax0
            new_m0 = fmax_f32(old_m0, bmax0)
            alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
            bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
            for nt in cutlass.range_constexpr(8):
                acc_frag[nt * 2 + 0] = acc_frag[nt * 2 + 0] * alpha0
                acc_frag[nt * 2 + 1] = acc_frag[nt * 2 + 1] * alpha0
            gsum0 = gsum0 * alpha0 + bsum0 * bscale0
            gmax0 = new_m0

            # S5: Warps 0..3 write BF16 probabilities into XOR-swizzled sm_p[1] (int) or sm_p[4] (fp8).
            if qk_half == Int32(0):
                wr0 = exp2_approx(lmax0 - new_m0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
                p0w = p0 * wr0
                p1w = p1 * wr0
                if cutlass.const_expr(self.is_int_kv):
                    st_shared_u32(sm_p_wg_addr + p_write_off, pack_f32x2_to_bfloat2(p0w, p1w))
                else:
                    sc0_0, sc0_1, sc0_2, sc0_3 = ld_shared_v4_f32(kv_buf + c0 * Int32(_FP8_RECORD_BYTES) + Int32(512))
                    sc1_0, sc1_1, sc1_2, sc1_3 = ld_shared_v4_f32(kv_buf + c1 * Int32(_FP8_RECORD_BYTES) + Int32(512))
                    st_shared_u32(sm_p_wg_addr + p_write_off, pack_f32x2_to_bfloat2(p0w * sc0_0, p1w * sc1_0))
                    st_shared_u32(sm_p_wg_addr + Int32(self.sm_p_group_bytes) + p_write_off, pack_f32x2_to_bfloat2(p0w * sc0_1, p1w * sc1_1))
                    st_shared_u32(sm_p_wg_addr + Int32(2 * self.sm_p_group_bytes) + p_write_off, pack_f32x2_to_bfloat2(p0w * sc0_2, p1w * sc1_2))
                    st_shared_u32(sm_p_wg_addr + Int32(3 * self.sm_p_group_bytes) + p_write_off, pack_f32x2_to_bfloat2(p0w * sc0_3, p1w * sc1_3))
            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)

            # S6: PV via XOR-swizzled ldmatrix_x2 + ldmatrix_m16n16x1_trans_b8 + in-register V widen (ks=0..1).
            vbase = kv_buf + v_lane_off
            if cutlass.const_expr(self.is_int_kv):
                s_off = Int32(self.kv_layout.latent_scales_offset) + w_in_wg * Int32(2)
                if cutlass.const_expr(self.content_fmt == "i8"):
                    z_off = Int32(self.kv_layout.latent_zps_offset) + w_in_wg
                else:
                    z_off = Int32(self.kv_layout.latent_zps_offset) + (w_in_wg >> Int32(1))
                    z_shift = Uint32((w_in_wg & Int32(1)) * Int32(4))
                for ks in cutlass.range(2, unroll=1):
                    swiz_c = (ks * Int32(2) + a_half) ^ (a_row >> Int32(1))
                    pa0, pa2 = ldmatrix_m8n8x2_b16(sm_p_g_addr + a_row * Int32(64) + swiz_c * Int32(16))
                    k0 = ks * Int32(16) + ltid * Int32(2)
                    k1 = k0 + Int32(1)
                    k2 = k0 + Int32(8)
                    k3 = k0 + Int32(9)
                    s0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k0 * Int32(self.record_bytes) + s_off))
                    s1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k1 * Int32(self.record_bytes) + s_off))
                    s2 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k2 * Int32(self.record_bytes) + s_off))
                    s3 = cvt_f16_bits_to_f32(ld_shared_u16_zext(kv_buf + k3 * Int32(self.record_bytes) + s_off))
                    v_ks_base = vbase + ks * Int32(16 * self.record_bytes)
                    if cutlass.const_expr(self.content_fmt == "i8"):
                        z0 = ld_shared_u8_zext(kv_buf + k0 * Int32(self.record_bytes) + z_off)
                        z1 = ld_shared_u8_zext(kv_buf + k1 * Int32(self.record_bytes) + z_off)
                        z2 = ld_shared_u8_zext(kv_buf + k2 * Int32(self.record_bytes) + z_off)
                        z3 = ld_shared_u8_zext(kv_buf + k3 * Int32(self.record_bytes) + z_off)
                        next_code = Uint32(0)
                        for nt in cutlass.range_constexpr(8):
                            code = Uint32(0)
                            if cutlass.const_expr(nt % 2 == 0):
                                code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((nt // 2) * 16))
                            else:
                                code = next_code
                            vb0, vb1 = u8x4_per_elem_asym_to_bf16x2x2(code, s0, s1, s2, s3, z0, z1, z2, z3)
                            d0, d1, _, _ = mma_m16n8k16_f32_bf16(
                                acc_frag[nt * 2 + 0], acc_frag[nt * 2 + 1], Float32(0.0), Float32(0.0),
                                pa0, Uint32(0), pa2, Uint32(0), vb0, vb1,
                            )
                            acc_frag[nt * 2 + 0] = d0
                            acc_frag[nt * 2 + 1] = d1
                    else:
                        z0 = (ld_shared_u8_zext(kv_buf + k0 * Int32(self.record_bytes) + z_off) >> z_shift) & Uint32(0xF)
                        z1 = (ld_shared_u8_zext(kv_buf + k1 * Int32(self.record_bytes) + z_off) >> z_shift) & Uint32(0xF)
                        z2 = (ld_shared_u8_zext(kv_buf + k2 * Int32(self.record_bytes) + z_off) >> z_shift) & Uint32(0xF)
                        z3 = (ld_shared_u8_zext(kv_buf + k3 * Int32(self.record_bytes) + z_off) >> z_shift) & Uint32(0xF)
                        next_code = Uint32(0)
                        for p_idx in cutlass.range_constexpr(4):
                            code = Uint32(0)
                            if cutlass.const_expr(p_idx % 2 == 0):
                                code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((p_idx // 2) * 16))
                            else:
                                code = next_code
                            lo_code = code & Uint32(0x0F0F0F0F)
                            hi_code = (code >> Uint32(4)) & Uint32(0x0F0F0F0F)
                            vb_e0, vb_e1 = u8x4_per_elem_asym_to_bf16x2x2(lo_code, s0, s1, s2, s3, z0, z1, z2, z3)
                            ev: cutlass.Constexpr = (p_idx * 2) * 2
                            d0, d1, _, _ = mma_m16n8k16_f32_bf16(
                                acc_frag[ev + 0], acc_frag[ev + 1], Float32(0.0), Float32(0.0),
                                pa0, Uint32(0), pa2, Uint32(0), vb_e0, vb_e1,
                            )
                            acc_frag[ev + 0] = d0
                            acc_frag[ev + 1] = d1
                            vb_o0, vb_o1 = u8x4_per_elem_asym_to_bf16x2x2(hi_code, s0, s1, s2, s3, z0, z1, z2, z3)
                            od: cutlass.Constexpr = (p_idx * 2 + 1) * 2
                            d0, d1, _, _ = mma_m16n8k16_f32_bf16(
                                acc_frag[od + 0], acc_frag[od + 1], Float32(0.0), Float32(0.0),
                                pa0, Uint32(0), pa2, Uint32(0), vb_o0, vb_o1,
                            )
                            acc_frag[od + 0] = d0
                            acc_frag[od + 1] = d1
            else:
                for ks in cutlass.range(2, unroll=1):
                    swiz_c = (ks * Int32(2) + a_half) ^ (a_row >> Int32(1))
                    pa0, pa2 = ldmatrix_m8n8x2_b16(sm_p_g_addr + a_row * Int32(64) + swiz_c * Int32(16))
                    next_code = Uint32(0)
                    v_ks_base = vbase + ks * Int32(16 * _FP8_RECORD_BYTES)
                    for nt in cutlass.range_constexpr(8):
                        code = Uint32(0)
                        if cutlass.const_expr(nt % 2 == 0):
                            code, next_code = ldmatrix_m16n16x1_trans_b8(v_ks_base + Int32((nt // 2) * 16))
                        else:
                            code = next_code
                        vb0, vb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(code)
                        d0, d1, _, _ = mma_m16n8k16_f32_bf16(
                            acc_frag[nt * 2 + 0], acc_frag[nt * 2 + 1], Float32(0.0), Float32(0.0),
                            pa0, Uint32(0), pa2, Uint32(0), vb0, vb1,
                        )
                        acc_frag[nt * 2 + 0] = d0
                        acc_frag[nt * 2 + 1] = d1

            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)
            if wg_tid == Int32(0):
                cute.arch.mbarrier_arrive(mbar_base + Int32(4) + slot)
            if sub == Int32(1):
                cons_phase = cons_phase ^ Int32(1)
        return gmax0, gsum0

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        sm_scale_log2: Float32,
        page_table_width: Int64,
        batch: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        query_row = Int32(cute.arch.block_idx()[0])
        head_tile = Int32(cute.arch.block_idx()[1])
        head_base = head_tile * Int32(self.hpb)

        request, visible_begin, visible_end = _resolve_row_bounds(
            query_row, batch, cache_seqlens, cu_seqlens_q,
            singleton_requests=self.singleton_requests, window_size=self.window_size,
        )
        first_valid_chunk = visible_begin // Int32(self.bi)
        valid_chunks = (visible_end + Int32(self.bi - 1)) // Int32(self.bi)
        active_chunks = valid_chunks - first_valid_chunk
        if active_chunks < Int32(0):
            active_chunks = Int32(0)

        if active_chunks == Int32(0):
            if tid < Int32(self.hpb):
                final_lse[query_row, head_base + tid] = Float32(-Float32.inf)
            _exit_thread()

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        kv_base_addr = shared_ptr_to_u32(st.kv.data_ptr())
        q_nope_addr = shared_ptr_to_u32(st.q_nope.data_ptr())
        q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        qk_part_addr = shared_ptr_to_u32(st.qk_part.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        mbar_base = st.mbar.data_ptr()

        if tid == Int32(0):
            for mb_i in cutlass.range_constexpr(8):
                cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(1))
        cute.arch.barrier()

        kv_stage_bytes = Int32(self.bi * self.record_bytes)

        if warp_id == Int32(16):
            cache_base = Int64(kv_cache.toint())
            row_table_offset = Int64(request) * page_table_width
            prod_slot = Int32(0)
            prod_phase = Int32(1)
            for local_chunk in cutlass.range(active_chunks, unroll=1):
                chunk = first_valid_chunk + Int32(local_chunk)
                token_begin = chunk * Int32(self.bi)
                cute.arch.mbarrier_wait(mbar_base + Int32(4) + prod_slot, phase=prod_phase)
                _io_gather_fp8_bi32_no_tokbuf(
                    cache_base, page_table, row_table_offset,
                    kv_base_addr + prod_slot * kv_stage_bytes,
                    mbar_base + prod_slot,
                    token_begin, visible_begin, visible_end, lane,
                    record_bytes=self.record_bytes, zero_bytes=self.zero_bytes,
                )
                prod_slot = (prod_slot + Int32(1)) & Int32(3)
                if prod_slot == Int32(0):
                    prod_phase = prod_phase ^ Int32(1)
        else:
            gid = lane >> Int32(2)
            ltid = lane & Int32(3)
            wg = warp_id >> Int32(3)       # 0 or 1
            w_in_wg = warp_id & Int32(7)   # 0..7
            wg_tid = tid & Int32(255)
            q_gmem_base = Int64(query.toint()) + (Int64(query_row) * Int64(self.num_heads) + Int64(head_base)) * Int64(576 * 2)

            # S0: Stage all 512 Q-NoPE dims (1 vec/thread) + 64 Q-RoPE dims into XOR-swizzled SMEM.
            h_loc = tid >> Int32(6)          # 0..7
            v_loc = tid & Int32(63)          # 0..63
            src_q = q_gmem_base + Int64(h_loc) * Int64(576 * 2) + Int64(v_loc * 16)
            u0, u1, u2, u3 = ld_global_nc_v4_u32(src_q)
            if cutlass.const_expr(self.is_int_kv):
                grp = v_loc >> Int32(3)      # 0..7
                in_grp = v_loc & Int32(7)    # 0..7
                l = in_grp >> Int32(1)       # 0..3
                seg = in_grp & Int32(1)      # 0..1
                row_base = q_nope_addr + (grp * Int32(8) + h_loc) * Int32(128)
            else:
                blk = v_loc >> Int32(4)      # 0..3
                in_blk = v_loc & Int32(15)
                l = in_blk >> Int32(2)       # 0..3
                seg = in_blk & Int32(3)      # 0..3
                row_base = q_nope_addr + (blk * Int32(8) + h_loc) * Int32(256)
            ch0 = seg * Int32(4)
            st_shared_u32(row_base + ((ch0 + Int32(0)) ^ h_loc) * Int32(16) + l * Int32(4), u0)
            st_shared_u32(row_base + ((ch0 + Int32(1)) ^ h_loc) * Int32(16) + l * Int32(4), u1)
            st_shared_u32(row_base + ((ch0 + Int32(2)) ^ h_loc) * Int32(16) + l * Int32(4), u2)
            st_shared_u32(row_base + ((ch0 + Int32(3)) ^ h_loc) * Int32(16) + l * Int32(4), u3)

            if tid < Int32(64):
                rh = tid >> Int32(3)
                rc = tid & Int32(7)
                r0, r1, r2, r3 = ld_global_nc_v4_u32(q_gmem_base + Int64(rh) * Int64(576 * 2) + Int64(1024 + rc * 16))
                st_shared_v4_u32(q_rope_addr + rh * Int32(128) + (rc ^ rh) * Int32(16), r0, r1, r2, r3)
            cute.arch.barrier(barrier_id=5, number_of_threads=512)

            acc_frag = cute.make_rmem_tensor((16,), Float32)
            for i in cutlass.range_constexpr(16):
                acc_frag[i] = Float32(0.0)

            gmax0 = Float32(-1.0e30)
            gsum0 = Float32(0.0)
            if wg == Int32(0):
                wg0_chunks = (active_chunks + Int32(1)) >> Int32(1)
                gmax0, gsum0 = self._run_wg_loop(
                    wg0_chunks,
                    first_valid_chunk,
                    visible_begin, visible_end,
                    kv_base_addr,
                    q_nope_addr, q_rope_addr,
                    sm_p_addr, qk_part_addr, reduce_addr,
                    mbar_base,
                    sm_scale_log2, w_in_wg, wg_tid, lane, gid, ltid, acc_frag,
                    slot_bias=0, barrier_id=3,
                )
            else:
                wg1_chunks = active_chunks >> Int32(1)
                gmax0, gsum0 = self._run_wg_loop(
                    wg1_chunks,
                    first_valid_chunk + Int32(1),
                    visible_begin, visible_end,
                    kv_base_addr,
                    q_nope_addr, q_rope_addr,
                    sm_p_addr + Int32(self.sm_p_wg_bytes),
                    qk_part_addr + Int32(self.qk_part_wg_bytes),
                    reduce_addr + Int32(self.reduce_wg_bytes),
                    mbar_base,
                    sm_scale_log2, w_in_wg, wg_tid, lane, gid, ltid, acc_frag,
                    slot_bias=1, barrier_id=4,
                )

            # In-SMEM full-FP32 merge inside dead kv (16,384 B acc + 64 B max/sum <= 4 * 32 * record_bytes).
            cute.arch.barrier(barrier_id=5, number_of_threads=512)
            if wg == Int32(1):
                if cutlass.const_expr(self.content_fmt == "i4"):
                    for p_idx in cutlass.range_constexpr(4):
                        d0 = w_in_wg * Int32(64) + Int32(p_idx * 16) + ltid * Int32(4)
                        ev: cutlass.Constexpr = (p_idx * 2) * 2
                        od: cutlass.Constexpr = (p_idx * 2 + 1) * 2
                        st_shared_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4), acc_frag[ev + 0])
                        st_shared_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(1)) * Int32(4), acc_frag[od + 0])
                        st_shared_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(2)) * Int32(4), acc_frag[ev + 1])
                        st_shared_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(3)) * Int32(4), acc_frag[od + 1])
                else:
                    for nt in cutlass.range_constexpr(8):
                        d0 = w_in_wg * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                        st_shared_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4), acc_frag[nt * 2 + 0])
                        st_shared_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(1)) * Int32(4), acc_frag[nt * 2 + 1])
                if w_in_wg == Int32(0) and ltid == Int32(0):
                    st_shared_f32(kv_base_addr + Int32(16384) + gid * Int32(8), gmax0)
                    st_shared_f32(kv_base_addr + Int32(16384) + gid * Int32(8) + Int32(4), gsum0)
            cute.arch.barrier(barrier_id=5, number_of_threads=512)

            if wg == Int32(0):
                m1 = ld_shared_f32(kv_base_addr + Int32(16384) + gid * Int32(8))
                s1 = ld_shared_f32(kv_base_addr + Int32(16384) + gid * Int32(8) + Int32(4))
                m_fin = fmax_f32(gmax0, m1)
                w0 = exp2_approx(gmax0 - m_fin) if gmax0 > Float32(-1.0e29) else Float32(0.0)
                w1 = exp2_approx(m1 - m_fin) if m1 > Float32(-1.0e29) else Float32(0.0)
                s_fin = gsum0 * w0 + s1 * w1
                inv = Float32(1.0) / s_fin if s_fin > Float32(0.0) else Float32(0.0)
                h0 = head_base + gid
                if cutlass.const_expr(self.content_fmt == "i4"):
                    for p_idx in cutlass.range_constexpr(4):
                        d0 = w_in_wg * Int32(64) + Int32(p_idx * 16) + ltid * Int32(4)
                        ev: cutlass.Constexpr = (p_idx * 2) * 2
                        od: cutlass.Constexpr = (p_idx * 2 + 1) * 2
                        v1_0 = ld_shared_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4))
                        v1_1 = ld_shared_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(1)) * Int32(4))
                        v1_2 = ld_shared_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(2)) * Int32(4))
                        v1_3 = ld_shared_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(3)) * Int32(4))
                        o0 = (acc_frag[ev + 0] * w0 + v1_0 * w1) * inv
                        o1 = (acc_frag[od + 0] * w0 + v1_1 * w1) * inv
                        o2 = (acc_frag[ev + 1] * w0 + v1_2 * w1) * inv
                        o3 = (acc_frag[od + 1] * w0 + v1_3 * w1) * inv
                        off0 = cute.crd2idx((query_row, h0, d0), output.layout)
                        off2 = cute.crd2idx((query_row, h0, d0 + Int32(2)), output.layout)
                        store_bf16x2(get_ptr_as_int64(output, off0), o0, o1)
                        store_bf16x2(get_ptr_as_int64(output, off2), o2, o3)
                else:
                    for nt in cutlass.range_constexpr(8):
                        d0 = w_in_wg * Int32(64) + Int32(nt * 8) + ltid * Int32(2)
                        v1_0 = ld_shared_f32(kv_base_addr + (gid * Int32(512) + d0) * Int32(4))
                        v1_1 = ld_shared_f32(kv_base_addr + (gid * Int32(512) + d0 + Int32(1)) * Int32(4))
                        o0 = (acc_frag[nt * 2 + 0] * w0 + v1_0 * w1) * inv
                        o1 = (acc_frag[nt * 2 + 1] * w0 + v1_1 * w1) * inv
                        off0 = cute.crd2idx((query_row, h0, d0), output.layout)
                        store_bf16x2(get_ptr_as_int64(output, off0), o0, o1)
                if w_in_wg == Int32(0) and ltid == Int32(0):
                    lse_val = (
                        (log2_approx(s_fin) + m_fin) * Float32(_LN2)
                        if s_fin > Float32(0.0) else Float32(-Float32.inf)
                    )
                    final_lse[query_row, h0] = lse_val


class _Hy4MergeKernel:
    """Fast split-K reduction for Hy4 MLA partials (streaming nc loads, natural-log LSE)."""

    def __init__(self, num_splits: int, value_dim: int = 512):
        self.num_splits = int(num_splits)
        self.value_dim = int(value_dim)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "weight": cute.struct.Align[cute.struct.MemRange[Float32, self.num_splits], 16],
            "inverse": cute.struct.Align[cute.struct.MemRange[Float32, 1], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        active_splits: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial_output, partial_lse, output, final_lse, active_splits).launch(
                grid=(output.shape[0], output.shape[1], 1), block=(128, 1, 1), stream=stream
            )
        else:
            self.kernel(
                partial_output, partial_lse, output, final_lse, active_splits, Int32(output.shape[0]), live_rows_ptr
            ).launch(grid=(output.shape[0], output.shape[1], 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        active_splits: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(partial_output, partial_lse, output, final_lse, active_splits, stream)

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        active_splits: Int32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        thread = Int32(cute.arch.thread_idx()[0])
        lane = thread & Int32(31)
        warp_id = thread >> Int32(5)
        query = Int32(cute.arch.block_idx()[0])
        head = Int32(cute.arch.block_idx()[1])
        dimension = thread * Int32(4)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        split_weight = st.weight.get_tensor(cute.make_layout((self.num_splits,), stride=(1,)))
        inverse_storage = st.inverse.get_tensor(cute.make_layout((1,), stride=(1,)))

        if warp_id == Int32(0):
            merged_max = Float32(-Float32.inf)
            if lane < active_splits:
                merged_max = Float32(partial_lse[query, head, lane])
            for offset in (16, 8, 4, 2, 1):
                other_max = cute.arch.shuffle_sync_bfly(merged_max, offset=offset)
                if other_max > merged_max:
                    merged_max = other_max

            merged_sum = Float32(0.0)
            if lane < active_splits:
                part_lse = Float32(partial_lse[query, head, lane])
                weight = exp2_approx(part_lse - merged_max) if part_lse != Float32(-Float32.inf) else Float32(0.0)
                split_weight[lane] = weight
                merged_sum = weight
            for offset in (16, 8, 4, 2, 1):
                merged_sum = merged_sum + cute.arch.shuffle_sync_bfly(merged_sum, offset=offset)

            if lane == Int32(0):
                inverse = Float32(1.0) / merged_sum if merged_sum > Float32(0.0) else Float32(0.0)
                lse_val = (merged_max + log2_approx(merged_sum)) * Float32(_LN2) if merged_sum > Float32(0.0) else Float32(-Float32.inf)
                inverse_storage[0] = inverse
                final_lse[query, head] = lse_val

        cute.arch.barrier()

        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        acc2 = Float32(0.0)
        acc3 = Float32(0.0)
        head_base_off = (Int64(query) * Int64(partial_output.shape[1]) + Int64(head)) * Int64(self.num_splits)
        split = Int32(0)
        while split < active_splits:
            w = Float32(split_weight[split])
            if w > Float32(0.0):
                partial_offset = (head_base_off + Int64(split)) * Int64(self.value_dim) + Int64(dimension)
                packed0, packed1 = ld_global_nc_v2_u32(get_ptr_as_int64(partial_output, partial_offset))
                v0, v1 = bfloat2_to_float2_scaled(packed0, w)
                v2, v3 = bfloat2_to_float2_scaled(packed1, w)
                acc0 = acc0 + v0
                acc1 = acc1 + v1
                acc2 = acc2 + v2
                acc3 = acc3 + v3
            split = split + Int32(1)

        inverse = Float32(inverse_storage[0])
        out_off = cute.crd2idx((query, head, dimension), output.layout)
        st_global_v2_u32(
            get_ptr_as_int64(output, out_off),
            pack_f32x2_to_bfloat2(acc0 * inverse, acc1 * inverse),
            pack_f32x2_to_bfloat2(acc2 * inverse, acc3 * inverse),
        )


@cute.jit
def _io_gather_i8_mla_chunk_p1(
    cache_base: Int64,
    slot: Int32,
    kv_dst_addr: Int32,
    tok_mask_addr: Int32,
    full_mbar_ptr,
    io_lane: Int32,
    *,
    record_bytes: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
):
    """Gather one 32-token page_size=1 i8/i8:i8 MLA chunk into SMEM via TMA bulk async."""
    is_valid = Int32(1) if slot >= Int32(0) else Int32(0)
    valid_mask = ballot_sync(is_valid)
    if io_lane == Int32(0):
        st_shared_u32(tok_mask_addr, valid_mask)

    if valid_mask != Uint32(0xFFFFFFFF):
        if is_valid == Int32(0):
            zero_smem_bytes(kv_dst_addr + io_lane * Int32(kv_smem_stride), num_bytes=record_bytes)
        cute.arch.sync_warp()

    if (cache_base & Int64(15)) == Int64(0):
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, popc_u32(valid_mask) * Int32(record_bytes))
        cute.arch.sync_warp()
        if is_valid != Int32(0):
            cp_async_bulk_g2s_mbar(
                kv_dst_addr + io_lane * Int32(kv_smem_stride),
                cache_base + Int64(slot) * Int64(record_bytes),
                Int32(record_bytes),
                shared_ptr_to_u32(full_mbar_ptr),
            )
    else:
        for e in cutlass.range(32, unroll=1):
            if ((valid_mask >> Uint32(e)) & Uint32(1)) != Uint32(0):
                slot_e = Int64(Int32(cute.arch.shuffle_sync(slot, Int32(e))))
                src_e = cache_base + slot_e * Int64(record_bytes)
                dst_e = kv_dst_addr + Int32(e) * Int32(kv_smem_stride)
                idx_w = io_lane
                while idx_w < Int32(record_bytes // 4):
                    st_shared_u32(dst_e + idx_w * Int32(4), ld_global_nc_u32(src_e + Int64(idx_w) * Int64(4)))
                    idx_w = idx_w + Int32(32)
        cute.arch.sync_warp()
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, Int32(0))


@cute.jit
def _io_gather_i8_swa_chunk_p64(
    cache_base: Int64,
    page_table: cute.Tensor,
    row_table_offset: Int64,
    kv_dst_addr: Int32,
    tok_mask_addr: Int32,
    full_mbar_ptr,
    token_begin: Int32,
    visible_begin: Int32,
    visible_end: Int32,
    io_lane: Int32,
    *,
    record_bytes: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
):
    """Gather one contiguous 32-token page_size=64 SWA i8/i8:i8 chunk into SMEM (page-crossing safe)."""
    full_mbar_addr = shared_ptr_to_u32(full_mbar_ptr)
    tok = token_begin + io_lane
    is_v = Int32(1) if (tok >= visible_begin and tok < visible_end) else Int32(0)
    valid_mask = ballot_sync(is_v)
    if io_lane == Int32(0):
        st_shared_u32(tok_mask_addr, valid_mask)
    if valid_mask != Uint32(0xFFFFFFFF):
        if is_v == Int32(0):
            zero_smem_bytes(kv_dst_addr + io_lane * Int32(kv_smem_stride), num_bytes=record_bytes)
        cute.arch.sync_warp()
        cute.arch.fence_acq_rel_cta()

    valid_cnt = popc_u32(valid_mask)
    valid_lo = ctz_u32(valid_mask) if valid_mask != Uint32(0) else Int32(0)
    if (cache_base & Int64(15)) == Int64(0):
        tx_bytes = valid_cnt * Int32(record_bytes)
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, tx_bytes)
            if valid_cnt > Int32(0):
                first_token = token_begin + valid_lo
                logical_page = first_token // Int32(64)
                in_page = first_token - logical_page * Int32(64)
                head_cnt = Int32(64) - in_page
                if head_cnt > valid_cnt:
                    head_cnt = valid_cnt
                phys_page = Int64(Int32(page_table[row_table_offset + Int64(logical_page)]))
                src0 = (
                    cache_base
                    + phys_page * Int64(64 * record_bytes)
                    + Int64(in_page) * Int64(record_bytes)
                )
                cp_async_bulk_g2s_mbar(
                    kv_dst_addr + valid_lo * Int32(kv_smem_stride),
                    src0,
                    head_cnt * Int32(record_bytes),
                    full_mbar_addr,
                )
                if head_cnt < valid_cnt:
                    next_page = Int64(Int32(page_table[row_table_offset + Int64(logical_page) + Int64(1)]))
                    src1 = cache_base + next_page * Int64(64 * record_bytes)
                    cp_async_bulk_g2s_mbar(
                        kv_dst_addr + (valid_lo + head_cnt) * Int32(kv_smem_stride),
                        src1,
                        (valid_cnt - head_cnt) * Int32(record_bytes),
                        full_mbar_addr,
                    )
    else:
        if valid_cnt > Int32(0):
            e = valid_lo
            end_e = valid_lo + valid_cnt
            while e < end_e:
                tok_e = token_begin + e
                lp_e = tok_e // Int32(64)
                ip_e = tok_e - lp_e * Int32(64)
                pp_e = Int64(Int32(page_table[row_table_offset + Int64(lp_e)]))
                src_e = cache_base + pp_e * Int64(64 * record_bytes) + Int64(ip_e) * Int64(record_bytes)
                dst_e = kv_dst_addr + e * Int32(kv_smem_stride)
                idx_w = io_lane
                while idx_w < Int32(record_bytes // 4):
                    st_shared_u32(dst_e + idx_w * Int32(4), ld_global_nc_u32(src_e + Int64(idx_w) * Int64(4)))
                    idx_w = idx_w + Int32(32)
                e = e + Int32(1)
        cute.arch.sync_warp()
        cute.arch.fence_acq_rel_cta()
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, Int32(0))


class _Hy4I8MlaForward:
    """TMA + IMMA/FP16-MMA i8/i8:i8 Hy4 MLA decode/verify/draft/partial kernel.

    Specializes `bi=32` across two structural schedules:
    - 8-warp overlapped TMA (`use_warp8_tma=False`, `hpb=16`): register-resident ``2i8`` Q
      with ``IMMA.16832.S8.U8`` QK and ``IMMA.16832.U8.U8`` PV in `<= 49.5 KB` SMEM
      and `<= 128` regs/thread (`2 CTAs/SM` on SM120) for window-aligned `swa_decode`.
    - 9-warp warp-8 TMA producer-consumer (`use_warp8_tma=True`): 3-stage `hpb=16` FP16
      QK/PV with 1-copy scaled `sm_p` for TP2 `dsa_decode`/`draft` and `dsa_partial`,
      and 2-stage `hpb=32` 32-head K-sharing (`qk_kshare=True`) for TP1 `dsa_decode`/`draft`.
    """

    def __init__(
        self,
        *,
        total_q_heads: int,
        head_begin: int = 0,
        num_heads: int,
        hpb: int = 16,
        bi: int = 32,
        page_size: int,
        window_size: int | None,
        max_splits: int,
        kv_layout: MlaRecordLayout,
        base2_lse: bool = False,
        emit_zero_on_empty: bool = False,
        pv_f16: bool = True,
        use_warp8_tma: bool = False,
        qk_f16: bool | None = None,
        qk_kshare: bool = False,
        stages_override: int | None = None,
        reg_q: bool | None = None,
    ):
        if kv_layout.content_fmt != "i8" or kv_layout.rope_fmt not in ("bf16", "i8"):
            raise ValueError("_Hy4I8MlaForward requires i8:bf16 or i8:i8 MLA layout")
        if hpb not in (16, 32) or bi != 32 or num_heads % hpb != 0:
            raise ValueError("_Hy4I8MlaForward requires hpb in (16, 32), bi=32, and num_heads % hpb == 0")
        self.kv_layout = kv_layout
        self.kv_record_layout = kv_layout
        self.content_fmt = kv_layout.content_fmt
        self.rope_fmt = kv_layout.rope_fmt
        self.record_bytes = int(kv_layout.record_bytes)
        self.total_q_heads = int(total_q_heads)
        self.head_begin = int(head_begin)
        self.num_heads = int(num_heads)
        self.hpb = int(hpb)
        self.n_hg = self.hpb // 16
        self.bi = 32
        self.page_size = int(page_size)
        self.window_size = None if window_size is None else int(window_size)
        self.singleton_requests = (self.page_size == 1)
        self.max_splits = int(max_splits)
        self.base2_lse = bool(base2_lse)
        self.emit_zero_on_empty = bool(emit_zero_on_empty)
        self.use_warp8_tma = bool(use_warp8_tma)
        self.reg_q = (
            (not self.use_warp8_tma and self.n_hg == 1)
            if reg_q is None
            else (bool(reg_q) and not self.use_warp8_tma and self.n_hg == 1)
        )
        if not self.use_warp8_tma and not self.reg_q and self.hpb == 16:
            raise ValueError(
                "_Hy4I8MlaForward does not support use_warp8_tma=False with reg_q=False and hpb=16"
            )
        self.use_smem_q = not self.reg_q
        self.qk_f16 = (
            False
            if self.reg_q
            else (bool(self.use_warp8_tma) if qk_f16 is None else bool(qk_f16))
        )
        self.qk_kshare = bool(qk_kshare) and (self.n_hg == 2)
        default_stages = 2 if self.reg_q else (3 if (self.use_warp8_tma and self.n_hg == 1) else 2)
        self.stages = default_stages if stages_override is None else int(stages_override)
        min_stages = 1 if self.use_warp8_tma else 2
        if not (min_stages <= self.stages <= 4):
            raise ValueError(
                f"_Hy4I8MlaForward requires {min_stages} <= stages <= 4 for "
                f"use_warp8_tma={self.use_warp8_tma}, got {self.stages}"
            )
        self.pv_f16 = bool(pv_f16)
        self.head_tiles = self.num_heads // self.hpb
        self.kv_smem_stride = (
            self.record_bytes + 16
            if (self.page_size == 1 and (self.use_warp8_tma or self.n_hg == 2) and not self.reg_q)
            else self.record_bytes
        )
        self.math_warps = 8
        self.math_threads = 256
        self.num_threads = 288 if self.use_warp8_tma else 256
        self.acc_elems = 32 * self.n_hg
        if self.use_smem_q:
            if self.n_hg == 1:
                self.qk_part_bytes = 2048
            elif self.qk_kshare:
                self.qk_part_bytes = 4096
            elif self.use_warp8_tma:
                self.qk_part_bytes = 16
            else:
                self.qk_part_bytes = 4096
        else:
            self.qk_part_bytes = 6144
        self.qk_part_f32_count = self.qk_part_bytes // 4
        self.reduce_f32_count = (2 * 8 * 4) if (self.n_hg == 1 and not self.use_smem_q) else (8 * 8 * 4)
        self.sum_q_i32_count = (self.hpb * 8) if (not self.qk_f16 and self.use_smem_q) else 4
        self.sm_p_total_elems = (self.n_hg * 16 * 32) if self.use_smem_q else 4
        self.q_nope_hg_bytes = 16 * 512 * 2
        self.q_rope_hg_bytes = 16 * 64 * 2
        self.q_nope_smem_elems = (self.hpb * 512) if self.use_smem_q else 4
        self.q_rope_smem_elems = (self.hpb * 64) if self.use_smem_q else 4
        self.q_scale_f32_count = self.hpb
        self.red_off = self.qk_part_f32_count * 4
        if self.use_smem_q:
            self.sq_off = self.red_off + self.reduce_f32_count * 4
            self.qs_off = self.sq_off + self.sum_q_i32_count * 4
        else:
            self.sq_off = 0
            self.qs_off = self.red_off + self.reduce_f32_count * 4
        self.tm_off = self.qs_off + self.q_scale_f32_count * 4
        self.iom_off = self.tm_off + 16
        self.qr_off = (self.q_nope_smem_elems * 2) if self.use_smem_q else 0
        self.smp_off = (self.qr_off + self.q_rope_smem_elems * 2) if self.use_smem_q else 0
        self.mbar_count = (2 * self.stages) if self.use_warp8_tma else self.stages

    def _storage(self):
        if not self.use_smem_q:
            class StorageH16:
                pass

            total_misc_f32 = self.qk_part_f32_count + self.reduce_f32_count + self.q_scale_f32_count + 4 + 8
            StorageH16.__annotations__ = {
                "kv": cute.struct.Align[cute.struct.MemRange[Uint8, self.stages * self.bi * self.kv_smem_stride], 128],
                "qk_part": cute.struct.Align[cute.struct.MemRange[Float32, total_misc_f32], 128],
                "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, self.mbar_count], 16],
            }
            return cute.struct(StorageH16)

        class StorageSmemQ:
            pass

        total_misc_f32 = (
            self.qk_part_f32_count
            + self.reduce_f32_count
            + self.sum_q_i32_count
            + self.q_scale_f32_count
            + 4
            + 8
        )
        total_q_smem_bf16 = self.q_nope_smem_elems + self.q_rope_smem_elems + self.sm_p_total_elems
        StorageSmemQ.__annotations__ = {
            "kv": cute.struct.Align[cute.struct.MemRange[Uint8, self.stages * self.bi * self.kv_smem_stride], 128],
            "qk_part": cute.struct.Align[cute.struct.MemRange[Float32, total_misc_f32], 128],
            "q_nope": cute.struct.Align[cute.struct.MemRange[BFloat16, total_q_smem_bf16], 128],
            "mbar": cute.struct.Align[cute.struct.MemRange[Uint64, self.mbar_count], 16],
        }
        return cute.struct(StorageSmemQ)

    @cute.jit
    def _launch(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        sm_scale_log2: Float32,
        page_table_width: Int64,
        rows: Int32,
        batch: Int32,
        eff_splits: Int32,
        stream: cuda.CUstream,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(
                query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                output, final_lse, partial_output, partial_lse,
                sm_scale_log2, page_table_width, batch, eff_splits,
            ).launch(
                grid=(rows, self.head_tiles, eff_splits),
                block=(self.num_threads, 1, 1),
                min_blocks_per_mp=(2 if (self.reg_q and not self.use_warp8_tma) else 1),
                stream=stream,
            )
        else:
            if cutlass.const_expr(row_offset is None):
                self.kernel(
                    query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                    output, final_lse, partial_output, partial_lse,
                    sm_scale_log2, page_table_width, batch, eff_splits,
                    None, None, live_rows_ptr,
                ).launch(
                    grid=(rows, self.head_tiles, eff_splits),
                    block=(self.num_threads, 1, 1),
                    min_blocks_per_mp=(2 if (self.reg_q and not self.use_warp8_tma) else 1),
                    stream=stream,
                )
            else:
                tot = rows if cutlass.const_expr(total_rows is None) else total_rows
                self.kernel(
                    query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                    output, final_lse, partial_output, partial_lse,
                    sm_scale_log2, page_table_width, batch, eff_splits,
                    tot, row_offset, live_rows_ptr,
                ).launch(
                    grid=(rows, self.head_tiles, eff_splits),
                    block=(self.num_threads, 1, 1),
                    min_blocks_per_mp=(2 if (self.reg_q and not self.use_warp8_tma) else 1),
                    stream=stream,
                )

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        sm_scale_log2: Float32,
        page_table_width: Int64,
        rows: Int32,
        batch: Int32,
        eff_splits: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            output, final_lse, partial_output, partial_lse,
            sm_scale_log2, page_table_width, rows, batch, eff_splits, stream,
        )

    @cute.jit
    def _load_query_global(self, q_gmem_base: Int64, tid: Int32, warp_id: Int32, q_words, r_words):
        """Issue all global query loads for this thread so HBM latency overlaps with setup."""
        if warp_id < Int32(8):
            hw_base = tid >> Int32(4)
            t16 = tid & Int32(15)
            for hg_i in cutlass.range_constexpr(self.n_hg):
                h_loc = Int32(hg_i * 16) + hw_base
                row_q_ptr = q_gmem_base + Int64(h_loc) * Int64(576 * 2)
                for seg_i in cutlass.range_constexpr(4):
                    u0, u1, u2, u3 = ld_global_nc_v4_u32(
                        row_q_ptr + Int64((t16 + Int32(seg_i * 16)) * 16)
                    )
                    base_w: cutlass.Constexpr = (hg_i * 4 + seg_i) * 4
                    q_words[base_w + 0] = u0
                    q_words[base_w + 1] = u1
                    q_words[base_w + 2] = u2
                    q_words[base_w + 3] = u3
            if tid < Int32(self.hpb * 8):
                rh = tid >> Int32(3)
                rc = tid & Int32(7)
                u0, u1, u2, u3 = ld_global_nc_v4_u32(
                    q_gmem_base + Int64(rh) * Int64(576 * 2) + Int64(1024 + rc * 16)
                )
                r_words[0] = u0
                r_words[1] = u1
                r_words[2] = u2
                r_words[3] = u3

    @cute.jit
    def _stage_q_2i8_h16(
        self,
        stage_addr: Int32,
        qk_part_addr: Int32,
        q_scale_addr: Int32,
        tid: Int32,
        warp_id: Int32,
        lane: Int32,
        q_words,
        r_words,
        a_hi,
        a_lo,
        a_rope,
        sq_frag,
    ):
        """Quantize preloaded Q into residual 2x INT8 registers + RoPE SMEM via `kv[1]`."""
        hw = tid >> Int32(4)
        t16 = tid & Int32(15)
        h_xor = hw & Int32(7)
        amax_lo = bf16x16_reduce_amax(
            q_words[0], q_words[1], q_words[2], q_words[3],
            q_words[4], q_words[5], q_words[6], q_words[7], width=16,
        )
        amax_hi = bf16x16_reduce_amax(
            q_words[8], q_words[9], q_words[10], q_words[11],
            q_words[12], q_words[13], q_words[14], q_words[15], width=16,
        )
        amax = fmax_f32(amax_lo, amax_hi)
        has_nz = amax > Float32(1.0e-35)
        inv_s = div_full_f32(Float32(16128.0), amax) if has_nz else Float32(0.0)
        q_s = (amax * Float32(1.0 / 16128.0)) if has_nz else Float32(0.0)
        if t16 == Int32(0):
            st_shared_f32(q_scale_addr + hw * Int32(4), q_s)

        qk_k = warp_id >> Int32(1)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_half = (lane >> Int32(4)) & Int32(1)
        h_xor_l = lane & Int32(7)
        ch = t16 >> Int32(1)
        half_off = (t16 & Int32(1)) * Int32(8)
        swiz = (ch ^ h_xor) * Int32(16) + half_off

        for seg_i in cutlass.range_constexpr(4):
            bw: cutlass.Constexpr = seg_i * 4
            hi_a, lo_a = bf16x2_pair_to_2i8_s8x4(q_words[bw + 0], q_words[bw + 1], inv_s)
            hi_b, lo_b = bf16x2_pair_to_2i8_s8x4(q_words[bw + 2], q_words[bw + 3], inv_s)
            row_hi = stage_addr + (Int32(seg_i * 16) + hw) * Int32(128)
            row_lo = row_hi + Int32(8192)
            st_shared_v2_u32(row_hi + swiz, hi_a, hi_b)
            st_shared_v2_u32(row_lo + swiz, lo_a, lo_b)
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
        my_hi = stage_addr + (qk_k * Int32(16) + a_row) * Int32(128)
        my_lo = my_hi + Int32(8192)
        for g_loc in cutlass.range_constexpr(2):
            sh0 = Int32(0)
            sh1 = Int32(0)
            sl0 = Int32(0)
            sl1 = Int32(0)
            for sub32 in cutlass.range_constexpr(2):
                swiz_ch = (Int32(g_loc * 4 + sub32 * 2) + a_half) ^ h_xor_l
                ha0, ha1, ha2, ha3 = ldmatrix_m8n8x4_b16(my_hi + swiz_ch * Int32(16))
                la0, la1, la2, la3 = ldmatrix_m8n8x4_b16(my_lo + swiz_ch * Int32(16))
                fb: cutlass.Constexpr = (g_loc * 2 + sub32) * 4
                a_hi[fb + 0], a_hi[fb + 1], a_hi[fb + 2], a_hi[fb + 3] = ha0, ha1, ha2, ha3
                a_lo[fb + 0], a_lo[fb + 1], a_lo[fb + 2], a_lo[fb + 3] = la0, la1, la2, la3
                sh0 = dp4a_s32(ha2, Uint32(0x01010101), dp4a_s32(ha0, Uint32(0x01010101), sh0))
                sh1 = dp4a_s32(ha3, Uint32(0x01010101), dp4a_s32(ha1, Uint32(0x01010101), sh1))
                sl0 = dp4a_s32(la2, Uint32(0x01010101), dp4a_s32(la0, Uint32(0x01010101), sl0))
                sl1 = dp4a_s32(la3, Uint32(0x01010101), dp4a_s32(la1, Uint32(0x01010101), sl1))
            sq_h0 = (sh0 << Int32(7)) + sl0
            sq_h1 = (sh1 << Int32(7)) + sl1
            for off in (1, 2):
                sq_h0 = sq_h0 + cute.arch.shuffle_sync_bfly(sq_h0, offset=off)
                sq_h1 = sq_h1 + cute.arch.shuffle_sync_bfly(sq_h1, offset=off)
            sq_frag[g_loc * 2 + 0] = sq_h0
            sq_frag[g_loc * 2 + 1] = sq_h1
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

        if tid < Int32(128):
            rh = tid >> Int32(3)
            rc = tid & Int32(7)
            h_xor_r = rh & Int32(7)
            row_r = qk_part_addr + rh * Int32(128)
            if cutlass.const_expr(self.rope_fmt == "i8"):
                l_r = rc >> Int32(1)
                seg_r = rc & Int32(1)
                ch0_r = seg_r * Int32(4)
                st_shared_u32(row_r + ((ch0_r + Int32(0)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[0])
                st_shared_u32(row_r + ((ch0_r + Int32(1)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[1])
                st_shared_u32(row_r + ((ch0_r + Int32(2)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[2])
                st_shared_u32(row_r + ((ch0_r + Int32(3)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[3])
            else:
                st_shared_v4_u32(row_r + (rc ^ h_xor_r) * Int32(16), r_words[0], r_words[1], r_words[2], r_words[3])
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
        ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
            qk_part_addr + a_row * Int32(128) + ((qk_k * Int32(2) + a_half) ^ h_xor_l) * Int32(16)
        )
        a_rope[0], a_rope[1], a_rope[2], a_rope[3] = ar0, ar1, ar2, ar3

    @cute.jit
    def _stage_q_f16_smem(
        self,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        q_scale_addr: Int32,
        tid: Int32,
        q_words,
        r_words,
    ):
        """Quantize preloaded Q into SMEM `q_nope` (unscaled FP16 unless extreme) + exact `q_rope`."""
        hw = tid >> Int32(4)
        t16 = tid & Int32(15)
        h_xor = hw & Int32(7)
        for hg_i in cutlass.range_constexpr(self.n_hg):
            h_loc = Int32(hg_i * 16) + hw
            inv_s = Float32(1.0)
            q_s = Float32(1.0)
            bw0: cutlass.Constexpr = (hg_i * 4) * 4
            amax_lo = bf16x16_reduce_amax(
                q_words[bw0 + 0], q_words[bw0 + 1], q_words[bw0 + 2], q_words[bw0 + 3],
                q_words[bw0 + 4], q_words[bw0 + 5], q_words[bw0 + 6], q_words[bw0 + 7], width=16,
            )
            amax_hi = bf16x16_reduce_amax(
                q_words[bw0 + 8], q_words[bw0 + 9], q_words[bw0 + 10], q_words[bw0 + 11],
                q_words[bw0 + 12], q_words[bw0 + 13], q_words[bw0 + 14], q_words[bw0 + 15], width=16,
            )
            amax = fmax_f32(amax_lo, amax_hi)
            has_nz = amax > Float32(1.0e-35)
            need_scale = has_nz and ((amax > Float32(32768.0)) or (amax < Float32(0.25)))
            if need_scale:
                # Exact power-of-2 scaling puts |Q_nope| in [16, 32) so BF16->FP16 loses 0 mantissa bits.
                q_exp_bits = (f32_to_raw_bits(amax) & Uint32(0x7F800000)) - Uint32(4 << 23)
                inv_s = u32_as_f32(Uint32(254 << 23) - q_exp_bits)
                q_s = u32_as_f32(q_exp_bits)
            if t16 == Int32(0):
                st_shared_f32(q_scale_addr + h_loc * Int32(4), q_s)
            hg_off: cutlass.Constexpr = hg_i * self.q_nope_hg_bytes
            for seg_i in cutlass.range_constexpr(4):
                v_loc = t16 + Int32(seg_i * 16)
                grp = v_loc >> Int32(3)
                in_grp = v_loc & Int32(7)
                l = in_grp >> Int32(1)
                seg = in_grp & Int32(1)
                ch0 = seg * Int32(4)
                row_base = q_nope_addr + Int32(hg_off) + (grp * Int32(16) + hw) * Int32(128)
                bw: cutlass.Constexpr = (hg_i * 4 + seg_i) * 4
                w0, w1, w2, w3 = q_words[bw + 0], q_words[bw + 1], q_words[bw + 2], q_words[bw + 3]
                st_shared_u32(row_base + ((ch0 + Int32(0)) ^ h_xor) * Int32(16) + l * Int32(4), pack_f32x2_to_half2(_bf16_lo(w0) * inv_s, _bf16_hi(w0) * inv_s))
                st_shared_u32(row_base + ((ch0 + Int32(1)) ^ h_xor) * Int32(16) + l * Int32(4), pack_f32x2_to_half2(_bf16_lo(w1) * inv_s, _bf16_hi(w1) * inv_s))
                st_shared_u32(row_base + ((ch0 + Int32(2)) ^ h_xor) * Int32(16) + l * Int32(4), pack_f32x2_to_half2(_bf16_lo(w2) * inv_s, _bf16_hi(w2) * inv_s))
                st_shared_u32(row_base + ((ch0 + Int32(3)) ^ h_xor) * Int32(16) + l * Int32(4), pack_f32x2_to_half2(_bf16_lo(w3) * inv_s, _bf16_hi(w3) * inv_s))

        if tid < Int32(self.hpb * 8):
            rh = tid >> Int32(3)
            rc = tid & Int32(7)
            hg_r = rh >> Int32(4)
            h_r = rh & Int32(15)
            h_xor_r = h_r & Int32(7)
            row_base = q_rope_addr + hg_r * Int32(self.q_rope_hg_bytes) + h_r * Int32(128)
            if cutlass.const_expr(self.rope_fmt == "i8"):
                l_r = rc >> Int32(1)
                seg_r = rc & Int32(1)
                ch0_r = seg_r * Int32(4)
                st_shared_u32(row_base + ((ch0_r + Int32(0)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[0])
                st_shared_u32(row_base + ((ch0_r + Int32(1)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[1])
                st_shared_u32(row_base + ((ch0_r + Int32(2)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[2])
                st_shared_u32(row_base + ((ch0_r + Int32(3)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[3])
            else:
                st_shared_v4_u32(row_base + (rc ^ h_xor_r) * Int32(16), r_words[0], r_words[1], r_words[2], r_words[3])

    @cute.jit
    def _stage_q_2i8_smem(
        self,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        q_scale_addr: Int32,
        sum_q_addr: Int32,
        tid: Int32,
        q_words,
        r_words,
    ):
        """Quantize preloaded Q into SMEM q_nope (64B q_hi + 64B q_lo interleaved), q_rope, and sum_q."""
        hw = tid >> Int32(4)
        t16 = tid & Int32(15)
        h_xor = hw & Int32(7)
        for hg_i in cutlass.range_constexpr(self.n_hg):
            h_loc = Int32(hg_i * 16) + hw
            bw0: cutlass.Constexpr = (hg_i * 4) * 4
            amax_lo = bf16x16_reduce_amax(
                q_words[bw0 + 0], q_words[bw0 + 1], q_words[bw0 + 2], q_words[bw0 + 3],
                q_words[bw0 + 4], q_words[bw0 + 5], q_words[bw0 + 6], q_words[bw0 + 7], width=16,
            )
            amax_hi = bf16x16_reduce_amax(
                q_words[bw0 + 8], q_words[bw0 + 9], q_words[bw0 + 10], q_words[bw0 + 11],
                q_words[bw0 + 12], q_words[bw0 + 13], q_words[bw0 + 14], q_words[bw0 + 15], width=16,
            )
            amax = fmax_f32(amax_lo, amax_hi)
            has_nz = amax > Float32(1.0e-35)
            inv_s = div_full_f32(Float32(16128.0), amax) if has_nz else Float32(0.0)
            q_s = (amax * Float32(1.0 / 16128.0)) if has_nz else Float32(0.0)
            if t16 == Int32(0):
                st_shared_f32(q_scale_addr + h_loc * Int32(4), q_s)
            hg_off: cutlass.Constexpr = hg_i * 16384
            for seg_i in cutlass.range_constexpr(4):
                bw: cutlass.Constexpr = (hg_i * 4 + seg_i) * 4
                hi_a, lo_a = bf16x2_pair_to_2i8_s8x4(q_words[bw + 0], q_words[bw + 1], inv_s)
                hi_b, lo_b = bf16x2_pair_to_2i8_s8x4(q_words[bw + 2], q_words[bw + 3], inv_s)
                v_loc = t16 + Int32(seg_i * 16)
                grp = v_loc >> Int32(3)
                in_grp = v_loc & Int32(7)
                ch_hi = in_grp >> Int32(1)
                ch_lo = Int32(4) + ch_hi
                half_off = (in_grp & Int32(1)) * Int32(8)
                row_base = q_nope_addr + Int32(hg_off) + (grp * Int32(16) + hw) * Int32(128)
                st_shared_u32(row_base + (ch_hi ^ h_xor) * Int32(16) + half_off, hi_a)
                st_shared_u32(row_base + (ch_hi ^ h_xor) * Int32(16) + half_off + Int32(4), hi_b)
                st_shared_u32(row_base + (ch_lo ^ h_xor) * Int32(16) + half_off, lo_a)
                st_shared_u32(row_base + (ch_lo ^ h_xor) * Int32(16) + half_off + Int32(4), lo_b)
                sh = dp4a_s32(hi_b, Uint32(0x01010101), dp4a_s32(hi_a, Uint32(0x01010101), Int32(0)))
                sl = dp4a_s32(lo_b, Uint32(0x01010101), dp4a_s32(lo_a, Uint32(0x01010101), Int32(0)))
                sq = (sh << Int32(7)) + sl
                for off in (1, 2, 4):
                    sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=off)
                if in_grp == Int32(0):
                    st_shared_u32(sum_q_addr + (h_loc * Int32(8) + grp) * Int32(4), sq.to(Uint32))

        if tid < Int32(self.hpb * 8):
            rh = tid >> Int32(3)
            rc = tid & Int32(7)
            hg_r = rh >> Int32(4)
            h_r = rh & Int32(15)
            h_xor_r = h_r & Int32(7)
            row_base = q_rope_addr + hg_r * Int32(self.q_rope_hg_bytes) + h_r * Int32(128)
            if cutlass.const_expr(self.rope_fmt == "i8"):
                l_r = rc >> Int32(1)
                seg_r = rc & Int32(1)
                ch0_r = seg_r * Int32(4)
                st_shared_u32(row_base + ((ch0_r + Int32(0)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[0])
                st_shared_u32(row_base + ((ch0_r + Int32(1)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[1])
                st_shared_u32(row_base + ((ch0_r + Int32(2)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[2])
                st_shared_u32(row_base + ((ch0_r + Int32(3)) ^ h_xor_r) * Int32(16) + l_r * Int32(4), r_words[3])
            else:
                st_shared_v4_u32(row_base + (rc ^ h_xor_r) * Int32(16), r_words[0], r_words[1], r_words[2], r_words[3])

    @cute.jit
    def _pv_f16_chunk(
        self,
        kv_buf: Int32,
        sm_p_base: Int32,
        warp_id: Int32,
        lane: Int32,
        acc_frag,
        *,
        n_hg: cutlass.Constexpr,
    ):
        """32-candidate PV via scaled FP16 probabilities + `u8x4_to_half2x2` + `f16_mma_m16n8k16_f32`."""
        ltid = lane & Int32(3)
        l16 = lane & Int32(15)
        v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        vbase = kv_buf + v_perm_row * Int32(self.kv_smem_stride) + warp_id * Int32(64)
        s_off = Int32(self.kv_layout.latent_scales_offset) + warp_id * Int32(2)
        z_off = Int32(self.kv_layout.latent_zps_offset) + warp_id

        for slab in cutlass.range_constexpr(2):
            k0 = Int32(slab * 16) + ltid * Int32(2)
            k1 = k0 + Int32(1)
            k2 = k0 + Int32(8)
            k3 = k0 + Int32(9)
            s0 = ld_shared_u16_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + s_off)
            s1 = ld_shared_u16_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + s_off)
            s8 = ld_shared_u16_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + s_off)
            s9 = ld_shared_u16_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + s_off)
            sc01 = s0 | (s1 << Uint32(16))
            sc89 = s8 | (s9 << Uint32(16))

            z0 = ld_shared_u8_zext(kv_buf + k0 * Int32(self.kv_smem_stride) + z_off)
            z1 = ld_shared_u8_zext(kv_buf + k1 * Int32(self.kv_smem_stride) + z_off)
            z2 = ld_shared_u8_zext(kv_buf + k2 * Int32(self.kv_smem_stride) + z_off)
            z3 = ld_shared_u8_zext(kv_buf + k3 * Int32(self.kv_smem_stride) + z_off)
            neg01, neg23 = u8_zps_to_neg_half2x2(z0, z1, z2, z3)
            sc01, neg01 = prescale_f16_pair_and_neg(sc01, neg01)
            sc89, neg23 = prescale_f16_pair_and_neg(sc89, neg23)

            pa0_hg = cute.make_rmem_tensor((n_hg,), Uint32)
            pa1_hg = cute.make_rmem_tensor((n_hg,), Uint32)
            pa2_hg = cute.make_rmem_tensor((n_hg,), Uint32)
            pa3_hg = cute.make_rmem_tensor((n_hg,), Uint32)
            for hg_i in cutlass.range_constexpr(n_hg):
                p_base = sm_p_base + Int32(hg_i * 1024 + slab * 512) + lane * Int32(16)
                r0, r1, r2, r3 = ld_shared_v4_u32(p_base)
                pa0_hg[hg_i] = half2_mul(r0, sc01)
                pa1_hg[hg_i] = half2_mul(r1, sc01)
                pa2_hg[hg_i] = half2_mul(r2, sc89)
                pa3_hg[hg_i] = half2_mul(r3, sc89)

            v_s_base = vbase + Int32(slab * 16 * self.kv_smem_stride)
            nxt = Uint32(0)
            for nt in cutlass.range_constexpr(8):
                code = Uint32(0)
                if cutlass.const_expr(nt % 2 == 0):
                    code, nxt = ldmatrix_m16n16x1_trans_b8(v_s_base + Int32((nt // 2) * 16))
                else:
                    code = nxt
                vb0, vb1 = u8x4_to_half2x2(code, neg01, neg23)
                for hg_i in cutlass.range_constexpr(n_hg):
                    bi_i: cutlass.Constexpr = (hg_i * 8 + nt) * 4
                    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                        acc_frag[bi_i + 0], acc_frag[bi_i + 1], acc_frag[bi_i + 2], acc_frag[bi_i + 3],
                        pa0_hg[hg_i], pa1_hg[hg_i], pa2_hg[hg_i], pa3_hg[hg_i],
                        vb0, vb1,
                    )
                    acc_frag[bi_i + 0] = d0
                    acc_frag[bi_i + 1] = d1
                    acc_frag[bi_i + 2] = d2
                    acc_frag[bi_i + 3] = d3

    @cute.jit
    def _pv_imma_chunk(
        self,
        kv_buf: Int32,
        sm_p_base: Int32,
        warp_id: Int32,
        lane: Int32,
        acc_frag,
        *,
        n_hg: cutlass.Constexpr,
    ):
        """32-candidate PV via IMMA.16832.U8.U8 + dp4a ZP cancellation (zero V widening)."""
        ltid = lane & Int32(3)
        st_b: cutlass.Constexpr = self.kv_smem_stride
        row_a = kv_buf + (ltid * Int32(2)) * Int32(st_b)
        z_base = row_a + Int32(self.kv_layout.latent_zps_offset) + warp_id
        s_base = row_a + Int32(self.kv_layout.latent_scales_offset) + warp_id * Int32(2)

        z0_a = ld_shared_u8_zext(z_base)
        z1_a = ld_shared_u8_zext(z_base + Int32(st_b))
        z2_a = ld_shared_u8_zext(z_base + Int32(8 * st_b))
        z3_a = ld_shared_u8_zext(z_base + Int32(9 * st_b))
        zps_a = z0_a | (z1_a << Uint32(8)) | (z2_a << Uint32(16)) | (z3_a << Uint32(24))
        z0_b = ld_shared_u8_zext(z_base + Int32(16 * st_b))
        z1_b = ld_shared_u8_zext(z_base + Int32(17 * st_b))
        z2_b = ld_shared_u8_zext(z_base + Int32(24 * st_b))
        z3_b = ld_shared_u8_zext(z_base + Int32(25 * st_b))
        zps_b = z0_b | (z1_b << Uint32(8)) | (z2_b << Uint32(16)) | (z3_b << Uint32(24))

        qa0_hg = cute.make_rmem_tensor((n_hg,), Uint32)
        qa1_hg = cute.make_rmem_tensor((n_hg,), Uint32)
        qa2_hg = cute.make_rmem_tensor((n_hg,), Uint32)
        qa3_hg = cute.make_rmem_tensor((n_hg,), Uint32)
        nz0_hg = cute.make_rmem_tensor((n_hg,), Int32)
        nz1_hg = cute.make_rmem_tensor((n_hg,), Int32)
        u0_hg = cute.make_rmem_tensor((n_hg,), Float32)
        u1_hg = cute.make_rmem_tensor((n_hg,), Float32)

        for hg_i in cutlass.range_constexpr(n_hg):
            p_base = sm_p_base + Int32(hg_i * 1024) + lane * Int32(16)
            a0, a1, a2, a3 = ld_shared_v4_u32(p_base)
            s0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base))
            s1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(st_b)))
            s8 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(8 * st_b)))
            s9 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(9 * st_b)))
            w0_0, w0_1 = _bf16_lo(a0) * s0, _bf16_hi(a0) * s1
            w0_2, w0_3 = _bf16_lo(a2) * s8, _bf16_hi(a2) * s9
            w1_0, w1_1 = _bf16_lo(a1) * s0, _bf16_hi(a1) * s1
            w1_2, w1_3 = _bf16_lo(a3) * s8, _bf16_hi(a3) * s9

            b0, b1, b2, b3 = ld_shared_v4_u32(p_base + Int32(512))
            sb0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(16 * st_b)))
            sb1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(17 * st_b)))
            sb8 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(24 * st_b)))
            sb9 = cvt_f16_bits_to_f32(ld_shared_u16_zext(s_base + Int32(25 * st_b)))
            w2_0, w2_1 = _bf16_lo(b0) * sb0, _bf16_hi(b0) * sb1
            w2_2, w2_3 = _bf16_lo(b2) * sb8, _bf16_hi(b2) * sb9
            mx0 = fmax_f32(
                fmax_f32(fmax_f32(w0_0, w0_1), fmax_f32(w0_2, w0_3)),
                fmax_f32(fmax_f32(w2_0, w2_1), fmax_f32(w2_2, w2_3)),
            )
            for off in (1, 2):
                mx0 = fmax_f32(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=off))
            nz0 = mx0 > Float32(1.0e-30)
            inv0 = (rcp_approx_ftz(mx0) * Float32(254.5)) if nz0 else Float32(0.0)
            usc0 = (mx0 * Float32(1.0 / 254.5)) if nz0 else Float32(0.0)
            p0 = f32x4_to_u8x4(w0_0, w0_1, w0_2, w0_3, inv0)
            p2 = f32x4_to_u8x4(w2_0, w2_1, w2_2, w2_3, inv0)
            z0 = dp4a_u32(p2, zps_b, dp4a_u32(p0, zps_a, Int32(0)))
            for off in (1, 2):
                z0 = z0 + cute.arch.shuffle_sync_bfly(z0, offset=off)

            w3_0, w3_1 = _bf16_lo(b1) * sb0, _bf16_hi(b1) * sb1
            w3_2, w3_3 = _bf16_lo(b3) * sb8, _bf16_hi(b3) * sb9
            mx1 = fmax_f32(
                fmax_f32(fmax_f32(w1_0, w1_1), fmax_f32(w1_2, w1_3)),
                fmax_f32(fmax_f32(w3_0, w3_1), fmax_f32(w3_2, w3_3)),
            )
            for off in (1, 2):
                mx1 = fmax_f32(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=off))
            nz1 = mx1 > Float32(1.0e-30)
            inv1 = (rcp_approx_ftz(mx1) * Float32(254.5)) if nz1 else Float32(0.0)
            usc1 = (mx1 * Float32(1.0 / 254.5)) if nz1 else Float32(0.0)
            p1 = f32x4_to_u8x4(w1_0, w1_1, w1_2, w1_3, inv1)
            p3 = f32x4_to_u8x4(w3_0, w3_1, w3_2, w3_3, inv1)
            z1 = dp4a_u32(p3, zps_b, dp4a_u32(p1, zps_a, Int32(0)))
            for off in (1, 2):
                z1 = z1 + cute.arch.shuffle_sync_bfly(z1, offset=off)
            qa0_hg[hg_i] = p0
            qa1_hg[hg_i] = p1
            qa2_hg[hg_i] = p2
            qa3_hg[hg_i] = p3
            nz0_hg[hg_i] = Int32(0) - z0
            nz1_hg[hg_i] = Int32(0) - z1
            u0_hg[hg_i] = usc0
            u1_hg[hg_i] = usc1

        l16 = lane & Int32(15)
        v_perm_row = (l16 & Int32(1)) | ((l16 & Int32(12)) >> Int32(1)) | ((l16 & Int32(2)) << Int32(2))
        vbase = kv_buf + v_perm_row * Int32(st_b) + warp_id * Int32(64)
        v_s1_base = vbase + Int32(16 * st_b)
        nxt_a = Uint32(0)
        nxt_b = Uint32(0)
        for nt in cutlass.range_constexpr(8):
            ca = Uint32(0)
            cb = Uint32(0)
            if cutlass.const_expr(nt % 2 == 0):
                ca, nxt_a = ldmatrix_m16n16x1_trans_b8(vbase + Int32((nt // 2) * 16))
                cb, nxt_b = ldmatrix_m16n16x1_trans_b8(v_s1_base + Int32((nt // 2) * 16))
            else:
                ca = nxt_a
                cb = nxt_b
            for hg_i in cutlass.range_constexpr(n_hg):
                d0, d1, d2, d3 = imma_m16n8k32_u8(
                    nz0_hg[hg_i], nz0_hg[hg_i], nz1_hg[hg_i], nz1_hg[hg_i],
                    qa0_hg[hg_i], qa1_hg[hg_i], qa2_hg[hg_i], qa3_hg[hg_i],
                    ca, cb,
                )
                bi_i: cutlass.Constexpr = (hg_i * 8 + nt) * 4
                usc0 = u0_hg[hg_i]
                usc1 = u1_hg[hg_i]
                acc_frag[bi_i + 0] = acc_frag[bi_i + 0] + d0.to(Float32) * usc0
                acc_frag[bi_i + 1] = acc_frag[bi_i + 1] + d1.to(Float32) * usc0
                acc_frag[bi_i + 2] = acc_frag[bi_i + 2] + d2.to(Float32) * usc1
                acc_frag[bi_i + 3] = acc_frag[bi_i + 3] + d3.to(Float32) * usc1

    @cute.jit
    def _qk_rope_1hg(
        self,
        cand_row_addr: Int32,
        q_rope_hg: Int32,
        a_row: Int32,
        a_half: Int32,
        h_xor: Int32,
        ltid: Int32,
        qk0: Float32,
        qk1: Float32,
        qk2: Float32,
        qk3: Float32,
    ):
        rope_row_addr = cand_row_addr + Int32(self.kv_layout.rope_payload_offset)
        q_rope_row = q_rope_hg + a_row * Int32(128)
        if cutlass.const_expr(self.rope_fmt == "i8"):
            r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.kv_layout.rope_meta_offset))
            for ks in cutlass.range_constexpr(4):
                rw = ld_shared_u32(rope_row_addr + ltid * Int32(16) + Int32(ks * 4))
                rb0, rb1 = u8x4_rope_to_bf16x2x2(rw, r_scale, r_offset)
                swiz_rc = (Int32(ks * 2) + a_half) ^ h_xor
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
        else:
            for ks in cutlass.range_constexpr(4):
                rb0 = ld_shared_u32(rope_row_addr + Int32(ks * 32) + ltid * Int32(4))
                rb1 = ld_shared_u32(rope_row_addr + Int32(ks * 32 + 16) + ltid * Int32(4))
                swiz_rc = (Int32(ks * 2) + a_half) ^ h_xor
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
        return qk0, qk1, qk2, qk3

    @cute.jit
    def _compute_chunk_h16(
        self,
        kv_buf: Int32,
        qk_part_addr: Int32,
        reduce_addr: Int32,
        tok_mask_base_addr: Int32,
        q_scale_addr: Int32,
        sm_scale_log2: Float32,
        warp_id: Int32,
        lane: Int32,
        slot: Int32,
        a_hi,
        a_lo,
        a_rope,
        sq_frag,
        acc_frag,
        gmax_frag,
        gsum_frag,
    ):
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        qk_k = warp_id >> Int32(1)
        cand_half = warp_id & Int32(1)
        b_row = lane & Int32(7)
        b_col = (lane >> Int32(3)) * Int32(16)
        sc_base = Int32(self.kv_layout.latent_scales_offset)
        zp_base = Int32(self.kv_layout.latent_zps_offset)

        qk = cute.make_rmem_tensor((8,), Float32)
        for sub_c in cutlass.range_constexpr(2):
            c_base = cand_half * Int32(16) + Int32(sub_c * 8)
            k_lane = kv_buf + (c_base + b_row) * Int32(self.kv_smem_stride) + b_col
            cand_row_addr = kv_buf + (c_base + gid) * Int32(self.kv_smem_stride)
            c0 = c_base + ltid * Int32(2)
            rec0 = kv_buf + c0 * Int32(self.kv_smem_stride)
            rec1 = rec0 + Int32(self.kv_smem_stride)
            qkl0 = Float32(0.0)
            qkl1 = Float32(0.0)
            qkl2 = Float32(0.0)
            qkl3 = Float32(0.0)
            for g_loc in cutlass.range_constexpr(2):
                grp = qk_k * Int32(2) + Int32(g_loc)
                k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + grp * Int32(64))
                fb0: cutlass.Constexpr = (g_loc * 2 + 0) * 4
                fb1: cutlass.Constexpr = (g_loc * 2 + 1) * 4
                dh0, dh1, dh2, dh3 = imma_m16n8k32_s8_u8(
                    Int32(0), Int32(0), Int32(0), Int32(0),
                    a_hi[fb0 + 0], a_hi[fb0 + 1], a_hi[fb0 + 2], a_hi[fb0 + 3], k0, k1,
                )
                dh0, dh1, dh2, dh3 = imma_m16n8k32_s8_u8(
                    dh0, dh1, dh2, dh3,
                    a_hi[fb1 + 0], a_hi[fb1 + 1], a_hi[fb1 + 2], a_hi[fb1 + 3], k2, k3,
                )
                dl0, dl1, dl2, dl3 = imma_m16n8k32_s8_u8(
                    Int32(0), Int32(0), Int32(0), Int32(0),
                    a_lo[fb0 + 0], a_lo[fb0 + 1], a_lo[fb0 + 2], a_lo[fb0 + 3], k0, k1,
                )
                dl0, dl1, dl2, dl3 = imma_m16n8k32_s8_u8(
                    dl0, dl1, dl2, dl3,
                    a_lo[fb1 + 0], a_lo[fb1 + 1], a_lo[fb1 + 2], a_lo[fb1 + 3], k2, k3,
                )
                sq_h0 = sq_frag[g_loc * 2 + 0]
                sq_h1 = sq_frag[g_loc * 2 + 1]
                z0 = ld_shared_u8_zext(rec0 + zp_base + grp).to(Int32)
                z1 = ld_shared_u8_zext(rec1 + zp_base + grp).to(Int32)
                ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec0 + sc_base + grp * Int32(2)))
                ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec1 + sc_base + grp * Int32(2)))
                qkl0 = qkl0 + ((dh0 << Int32(7)) + dl0 - sq_h0 * z0).to(Float32) * ks0
                qkl1 = qkl1 + ((dh1 << Int32(7)) + dl1 - sq_h0 * z1).to(Float32) * ks1
                qkl2 = qkl2 + ((dh2 << Int32(7)) + dl2 - sq_h1 * z0).to(Float32) * ks0
                qkl3 = qkl3 + ((dh3 << Int32(7)) + dl3 - sq_h1 * z1).to(Float32) * ks1
            qs0 = ld_shared_f32(q_scale_addr + gid * Int32(4))
            qs1 = ld_shared_f32(q_scale_addr + (gid + Int32(8)) * Int32(4))
            qkl0 = qkl0 * qs0
            qkl1 = qkl1 * qs0
            qkl2 = qkl2 * qs1
            qkl3 = qkl3 * qs1

            rope_row_addr = cand_row_addr + Int32(self.kv_layout.rope_payload_offset)
            if cutlass.const_expr(self.rope_fmt == "i8"):
                r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.kv_layout.rope_meta_offset))
                rw = ld_shared_u32(rope_row_addr + ltid * Int32(16) + qk_k * Int32(4))
                rb0, rb1 = u8x4_rope_to_bf16x2x2(rw, r_scale, r_offset)
            else:
                r_off = qk_k * Int32(32)
                rb0 = ld_shared_u32(rope_row_addr + r_off + ltid * Int32(4))
                rb1 = ld_shared_u32(rope_row_addr + r_off + Int32(16) + ltid * Int32(4))
            qkl0, qkl1, qkl2, qkl3 = mma_m16n8k16_f32_bf16(
                qkl0, qkl1, qkl2, qkl3, a_rope[0], a_rope[1], a_rope[2], a_rope[3], rb0, rb1,
            )
            qb: cutlass.Constexpr = sub_c * 4
            qk[qb + 0], qk[qb + 1], qk[qb + 2], qk[qb + 3] = qkl0, qkl1, qkl2, qkl3

        if cutlass.const_expr(self.qk_part_bytes == 6144):
            if qk_k != Int32(0):
                st_off = ((qk_k - Int32(1)) * Int32(2) + cand_half) * Int32(1024) + lane * Int32(32)
                st_shared_v4_f32(qk_part_addr + st_off, qk[0], qk[1], qk[2], qk[3])
                st_shared_v4_f32(qk_part_addr + st_off + Int32(16), qk[4], qk[5], qk[6], qk[7])
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            if qk_k == Int32(0):
                for k_src in cutlass.range_constexpr(3):
                    rd_off = (Int32(k_src * 2) + cand_half) * Int32(1024) + lane * Int32(32)
                    p0, p1, p2, p3 = ld_shared_v4_f32(qk_part_addr + rd_off)
                    p4, p5, p6, p7 = ld_shared_v4_f32(qk_part_addr + rd_off + Int32(16))
                    qk[0] = qk[0] + p0
                    qk[1] = qk[1] + p1
                    qk[2] = qk[2] + p2
                    qk[3] = qk[3] + p3
                    qk[4] = qk[4] + p4
                    qk[5] = qk[5] + p5
                    qk[6] = qk[6] + p6
                    qk[7] = qk[7] + p7
        else:
            if (qk_k & Int32(1)) != Int32(0):
                st_off = ((qk_k >> Int32(1)) * Int32(2) + cand_half) * Int32(1024) + lane * Int32(32)
                st_shared_v4_f32(qk_part_addr + st_off, qk[0], qk[1], qk[2], qk[3])
                st_shared_v4_f32(qk_part_addr + st_off + Int32(16), qk[4], qk[5], qk[6], qk[7])
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            if (qk_k & Int32(1)) == Int32(0):
                slot_rd = ((qk_k >> Int32(1)) * Int32(2) + cand_half) * Int32(1024) + lane * Int32(32)
                p0, p1, p2, p3 = ld_shared_v4_f32(qk_part_addr + slot_rd)
                p4, p5, p6, p7 = ld_shared_v4_f32(qk_part_addr + slot_rd + Int32(16))
                qk[0] = qk[0] + p0
                qk[1] = qk[1] + p1
                qk[2] = qk[2] + p2
                qk[3] = qk[3] + p3
                qk[4] = qk[4] + p4
                qk[5] = qk[5] + p5
                qk[6] = qk[6] + p6
                qk[7] = qk[7] + p7
                if qk_k == Int32(2):
                    st_shared_v4_f32(qk_part_addr + slot_rd, qk[0], qk[1], qk[2], qk[3])
                    st_shared_v4_f32(qk_part_addr + slot_rd + Int32(16), qk[4], qk[5], qk[6], qk[7])
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            if qk_k == Int32(0):
                rd23 = (Int32(2) + cand_half) * Int32(1024) + lane * Int32(32)
                p0, p1, p2, p3 = ld_shared_v4_f32(qk_part_addr + rd23)
                p4, p5, p6, p7 = ld_shared_v4_f32(qk_part_addr + rd23 + Int32(16))
                qk[0] = qk[0] + p0
                qk[1] = qk[1] + p1
                qk[2] = qk[2] + p2
                qk[3] = qk[3] + p3
                qk[4] = qk[4] + p4
                qk[5] = qk[5] + p5
                qk[6] = qk[6] + p6
                qk[7] = qk[7] + p7

        lmax0 = Float32(-1.0e30)
        lmax1 = Float32(-1.0e30)
        p0, p1, p2, p3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        p4, p5, p6, p7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if qk_k == Int32(0):
            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            ca = cand_half * Int32(16) + ltid * Int32(2)
            cb = ca + Int32(8)
            va0 = (valid_mask >> Uint32(ca)) & Uint32(1)
            va1 = (valid_mask >> Uint32(ca + Int32(1))) & Uint32(1)
            vb0 = (valid_mask >> Uint32(cb)) & Uint32(1)
            vb1 = (valid_mask >> Uint32(cb + Int32(1))) & Uint32(1)
            s0 = (qk[0] * sm_scale_log2) if va0 != Uint32(0) else Float32(-1.0e30)
            s1 = (qk[1] * sm_scale_log2) if va1 != Uint32(0) else Float32(-1.0e30)
            s2 = (qk[2] * sm_scale_log2) if va0 != Uint32(0) else Float32(-1.0e30)
            s3 = (qk[3] * sm_scale_log2) if va1 != Uint32(0) else Float32(-1.0e30)
            s4 = (qk[4] * sm_scale_log2) if vb0 != Uint32(0) else Float32(-1.0e30)
            s5 = (qk[5] * sm_scale_log2) if vb1 != Uint32(0) else Float32(-1.0e30)
            s6 = (qk[6] * sm_scale_log2) if vb0 != Uint32(0) else Float32(-1.0e30)
            s7 = (qk[7] * sm_scale_log2) if vb1 != Uint32(0) else Float32(-1.0e30)
            lmax0 = fmax_f32(fmax_f32(s0, s1), fmax_f32(s4, s5))
            lmax1 = fmax_f32(fmax_f32(s2, s3), fmax_f32(s6, s7))
            for off in (2, 1):
                lmax0 = fmax_f32(lmax0, cute.arch.shuffle_sync_bfly(lmax0, offset=off))
                lmax1 = fmax_f32(lmax1, cute.arch.shuffle_sync_bfly(lmax1, offset=off))
            ok_m0 = lmax0 > Float32(-1.0e29)
            ok_m1 = lmax1 > Float32(-1.0e29)
            p0 = exp2_approx(s0 - lmax0) if (va0 != Uint32(0) and ok_m0) else Float32(0.0)
            p1 = exp2_approx(s1 - lmax0) if (va1 != Uint32(0) and ok_m0) else Float32(0.0)
            p4 = exp2_approx(s4 - lmax0) if (vb0 != Uint32(0) and ok_m0) else Float32(0.0)
            p5 = exp2_approx(s5 - lmax0) if (vb1 != Uint32(0) and ok_m0) else Float32(0.0)
            p2 = exp2_approx(s2 - lmax1) if (va0 != Uint32(0) and ok_m1) else Float32(0.0)
            p3 = exp2_approx(s3 - lmax1) if (va1 != Uint32(0) and ok_m1) else Float32(0.0)
            p6 = exp2_approx(s6 - lmax1) if (vb0 != Uint32(0) and ok_m1) else Float32(0.0)
            p7 = exp2_approx(s7 - lmax1) if (vb1 != Uint32(0) and ok_m1) else Float32(0.0)
            lsum0 = (p0 + p1) + (p4 + p5)
            lsum1 = (p2 + p3) + (p6 + p7)
            for off in (2, 1):
                lsum0 = lsum0 + cute.arch.shuffle_sync_bfly(lsum0, offset=off)
                lsum1 = lsum1 + cute.arch.shuffle_sync_bfly(lsum1, offset=off)
            if ltid == Int32(0):
                st_shared_v4_f32(reduce_addr + (cand_half * Int32(8) + gid) * Int32(16), lmax0, lsum0, lmax1, lsum1)
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

        m0a, s0a, m1a, s1a = ld_shared_v4_f32(reduce_addr + gid * Int32(16))
        m0b, s0b, m1b, s1b = ld_shared_v4_f32(reduce_addr + (Int32(8) + gid) * Int32(16))
        bmax0 = fmax_f32(m0a, m0b)
        bmax1 = fmax_f32(m1a, m1b)
        bsum0 = (
            (s0a * exp2_approx(m0a - bmax0) if m0a > Float32(-1.0e29) else Float32(0.0))
            + (s0b * exp2_approx(m0b - bmax0) if m0b > Float32(-1.0e29) else Float32(0.0))
        )
        bsum1 = (
            (s1a * exp2_approx(m1a - bmax1) if m1a > Float32(-1.0e29) else Float32(0.0))
            + (s1b * exp2_approx(m1b - bmax1) if m1b > Float32(-1.0e29) else Float32(0.0))
        )
        old_m0 = gmax_frag[0]
        old_m1 = gmax_frag[1]
        new_m0 = fmax_f32(old_m0, bmax0)
        new_m1 = fmax_f32(old_m1, bmax1)
        alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
        alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
        bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
        bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
        gsum_frag[0] = gsum_frag[0] * alpha0 + bsum0 * bscale0
        gsum_frag[1] = gsum_frag[1] * alpha1 + bsum1 * bscale1
        gmax_frag[0] = new_m0
        gmax_frag[1] = new_m1

        if qk_k == Int32(0):
            wr0 = exp2_approx(lmax0 - new_m0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
            wr1 = exp2_approx(lmax1 - new_m1) if lmax1 > Float32(-1.0e29) else Float32(0.0)
            dst_p = qk_part_addr + cand_half * Int32(512) + lane * Int32(16)
            if cutlass.const_expr(self.pv_f16):
                st_shared_v4_u32(
                    dst_p,
                    pack_f32x2_to_half2(p0 * wr0, p1 * wr0),
                    pack_f32x2_to_half2(p2 * wr1, p3 * wr1),
                    pack_f32x2_to_half2(p4 * wr0, p5 * wr0),
                    pack_f32x2_to_half2(p6 * wr1, p7 * wr1),
                )
            else:
                st_shared_v4_u32(
                    dst_p,
                    pack_f32x2_to_bfloat2(p0 * wr0, p1 * wr0),
                    pack_f32x2_to_bfloat2(p2 * wr1, p3 * wr1),
                    pack_f32x2_to_bfloat2(p4 * wr0, p5 * wr0),
                    pack_f32x2_to_bfloat2(p6 * wr1, p7 * wr1),
                )
        for nt in cutlass.range_constexpr(8):
            bi_i: cutlass.Constexpr = nt * 4
            acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
            acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
            acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
            acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
        if cutlass.const_expr(self.pv_f16):
            self._pv_f16_chunk(kv_buf, qk_part_addr, warp_id, lane, acc_frag, n_hg=1)
        else:
            self._pv_imma_chunk(kv_buf, qk_part_addr, warp_id, lane, acc_frag, n_hg=1)

    @cute.jit
    def _compute_chunk_h32(
        self,
        kv_buf: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        sm_p_addr: Int32,
        qk_part_addr: Int32,
        reduce_addr: Int32,
        tok_mask_base_addr: Int32,
        sm_scale_log2: Float32,
        warp_id: Int32,
        lane: Int32,
        slot: Int32,
        sum_q,
        qs_hg0_0: Float32,
        qs_hg0_1: Float32,
        qs_hg1_0: Float32,
        qs_hg1_1: Float32,
        acc_frag,
        gmax_frag,
        gsum_frag,
    ):
        """hpb=32 QK sharing (2i8 IMMA.16832.S8.U8 across both head groups) + IMMA.16832.U8.U8 PV."""
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_half = (lane >> Int32(4)) & Int32(1)
        h_xor = lane & Int32(7)
        qk_group = warp_id >> Int32(2)
        qk_sub_warp = warp_id & Int32(3)
        warp_first_cand = qk_sub_warp * Int32(8)
        cand_row_addr = kv_buf + (warp_first_cand + gid) * Int32(self.kv_smem_stride)
        k_lane = kv_buf + (warp_first_cand + (lane & Int32(7))) * Int32(self.kv_smem_stride) + (lane >> Int32(3)) * Int32(16)
        c0 = warp_first_cand + ltid * Int32(2)
        rec0 = kv_buf + c0 * Int32(self.kv_smem_stride)
        rec1 = rec0 + Int32(self.kv_smem_stride)
        sc_base = Int32(self.kv_layout.latent_scales_offset)
        zp_base = Int32(self.kv_layout.latent_zps_offset)

        qa = cute.make_rmem_tensor((8,), Float32)
        for i in cutlass.range_constexpr(8):
            qa[i] = Float32(0.0)

        nope_row0 = q_nope_addr + a_row * Int32(128)
        nope_row1 = nope_row0 + Int32(self.q_nope_hg_bytes)
        gid_base = lane & Int32(28)
        grp_start = qk_group * Int32(4)

        for grp_i in cutlass.range_constexpr(4):
            grp = grp_start + Int32(grp_i)
            k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + grp * Int32(64))
            dh0, dh1, dh2, dh3 = Int32(0), Int32(0), Int32(0), Int32(0)
            dl0, dl1, dl2, dl3 = Int32(0), Int32(0), Int32(0), Int32(0)
            eh0, eh1, eh2, eh3 = Int32(0), Int32(0), Int32(0), Int32(0)
            el0, el1, el2, el3 = Int32(0), Int32(0), Int32(0), Int32(0)
            grp_off = grp * Int32(16 * 128)
            for sub32 in cutlass.range_constexpr(2):
                kb0 = k0 if sub32 == 0 else k2
                kb1 = k1 if sub32 == 0 else k3
                ch_hi = (Int32(sub32 * 2) + a_half) ^ h_xor
                ch_lo = (Int32(4 + sub32 * 2) + a_half) ^ h_xor
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row0 + grp_off + ch_hi * Int32(16))
                dh0, dh1, dh2, dh3 = imma_m16n8k32_s8_u8(dh0, dh1, dh2, dh3, a0, a1, a2, a3, kb0, kb1)
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row0 + grp_off + ch_lo * Int32(16))
                dl0, dl1, dl2, dl3 = imma_m16n8k32_s8_u8(dl0, dl1, dl2, dl3, a0, a1, a2, a3, kb0, kb1)
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row1 + grp_off + ch_hi * Int32(16))
                eh0, eh1, eh2, eh3 = imma_m16n8k32_s8_u8(eh0, eh1, eh2, eh3, a0, a1, a2, a3, kb0, kb1)
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row1 + grp_off + ch_lo * Int32(16))
                el0, el1, el2, el3 = imma_m16n8k32_s8_u8(el0, el1, el2, el3, a0, a1, a2, a3, kb0, kb1)
            src_lane = gid_base + Int32(grp_i)
            sq_0a = cute.arch.shuffle_sync(sum_q[0], src_lane)
            sq_0b = cute.arch.shuffle_sync(sum_q[1], src_lane)
            sq_1a = cute.arch.shuffle_sync(sum_q[2], src_lane)
            sq_1b = cute.arch.shuffle_sync(sum_q[3], src_lane)
            z0 = ld_shared_u8_zext(rec0 + zp_base + grp).to(Int32)
            z1 = ld_shared_u8_zext(rec1 + zp_base + grp).to(Int32)
            ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec0 + sc_base + grp * Int32(2)))
            ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec1 + sc_base + grp * Int32(2)))
            qa[0] = qa[0] + ((dh0 << Int32(7)) + dl0 - sq_0a * z0).to(Float32) * ks0
            qa[1] = qa[1] + ((dh1 << Int32(7)) + dl1 - sq_0a * z1).to(Float32) * ks1
            qa[2] = qa[2] + ((dh2 << Int32(7)) + dl2 - sq_0b * z0).to(Float32) * ks0
            qa[3] = qa[3] + ((dh3 << Int32(7)) + dl3 - sq_0b * z1).to(Float32) * ks1
            qa[4] = qa[4] + ((eh0 << Int32(7)) + el0 - sq_1a * z0).to(Float32) * ks0
            qa[5] = qa[5] + ((eh1 << Int32(7)) + el1 - sq_1a * z1).to(Float32) * ks1
            qa[6] = qa[6] + ((eh2 << Int32(7)) + el2 - sq_1b * z0).to(Float32) * ks0
            qa[7] = qa[7] + ((eh3 << Int32(7)) + el3 - sq_1b * z1).to(Float32) * ks1

        qa[0] = qa[0] * qs_hg0_0
        qa[1] = qa[1] * qs_hg0_0
        qa[2] = qa[2] * qs_hg0_1
        qa[3] = qa[3] * qs_hg0_1
        qa[4] = qa[4] * qs_hg1_0
        qa[5] = qa[5] * qs_hg1_0
        qa[6] = qa[6] * qs_hg1_1
        qa[7] = qa[7] * qs_hg1_1

        rope_row_addr = cand_row_addr + Int32(self.kv_layout.rope_payload_offset)
        rope_row0 = q_rope_addr + a_row * Int32(128)
        rope_row1 = rope_row0 + Int32(self.q_rope_hg_bytes)
        r_scale = Float32(0.0)
        r_offset = Float32(0.0)
        if cutlass.const_expr(self.rope_fmt == "i8"):
            r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.kv_layout.rope_meta_offset))
            ru0, ru1 = ld_shared_v2_u32(rope_row_addr + ltid * Int32(16) + qk_group * Int32(8))
            r_words = (ru0, ru1)
        for rks_i in cutlass.range_constexpr(2):
            if cutlass.const_expr(self.rope_fmt == "i8"):
                rb0, rb1 = u8x4_rope_to_bf16x2x2(r_words[rks_i], r_scale, r_offset)
            else:
                r_off = qk_group * Int32(64) + Int32(rks_i * 32)
                rb0 = ld_shared_u32(rope_row_addr + r_off + ltid * Int32(4))
                rb1 = ld_shared_u32(rope_row_addr + r_off + Int32(16) + ltid * Int32(4))
            swiz_rc = (qk_group * Int32(4) + Int32(rks_i * 2) + a_half) ^ h_xor
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(rope_row0 + swiz_rc * Int32(16))
            qa[0], qa[1], qa[2], qa[3] = mma_m16n8k16_f32_bf16(qa[0], qa[1], qa[2], qa[3], a0, a1, a2, a3, rb0, rb1)
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(rope_row1 + swiz_rc * Int32(16))
            qa[4], qa[5], qa[6], qa[7] = mma_m16n8k16_f32_bf16(qa[4], qa[5], qa[6], qa[7], a0, a1, a2, a3, rb0, rb1)

        part_addr = qk_part_addr + (qk_sub_warp * Int32(32) + lane) * Int32(32)
        if qk_group == Int32(1):
            st_shared_v4_f32(part_addr, qa[0], qa[1], qa[2], qa[3])
            st_shared_v4_f32(part_addr + Int32(16), qa[4], qa[5], qa[6], qa[7])
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

        pr = cute.make_rmem_tensor((8,), Float32)
        lm = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(8):
            pr[i] = Float32(0.0)
        for i in cutlass.range_constexpr(4):
            lm[i] = Float32(-1.0e30)
        if qk_group == Int32(0):
            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            for hg in cutlass.range_constexpr(2):
                pq0, pq1, pq2, pq3 = ld_shared_v4_f32(part_addr + Int32(hg * 16))
                lmax0, lsum0, p0, p1 = qk_mask_and_local_softmax_1row(
                    qa[hg * 4 + 0] + pq0, qa[hg * 4 + 1] + pq1, valid_mask, c0, c0 + Int32(1), sm_scale_log2
                )
                lmax1, lsum1, p2, p3 = qk_mask_and_local_softmax_1row(
                    qa[hg * 4 + 2] + pq2, qa[hg * 4 + 3] + pq3, valid_mask, c0, c0 + Int32(1), sm_scale_log2
                )
                if ltid == Int32(0):
                    st_shared_v4_f32(
                        reduce_addr + ((qk_sub_warp + Int32(hg * 4)) * Int32(8) + gid) * Int32(16),
                        lmax0, lsum0, lmax1, lsum1,
                    )
                pr[hg * 4 + 0], pr[hg * 4 + 1], pr[hg * 4 + 2], pr[hg * 4 + 3] = p0, p1, p2, p3
                lm[hg * 2 + 0], lm[hg * 2 + 1] = lmax0, lmax1
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

        for hg_r in cutlass.range_constexpr(2):
            m0v, s0v, m1v, s1v = ld_shared_v4_f32(
                reduce_addr + ((Int32(hg_r * 4) + ltid) * Int32(8) + gid) * Int32(16)
            )
            bmax0 = fmax_f32(m0v, cute.arch.shuffle_sync_bfly(m0v, offset=2))
            bmax0 = fmax_f32(bmax0, cute.arch.shuffle_sync_bfly(bmax0, offset=1))
            bmax1 = fmax_f32(m1v, cute.arch.shuffle_sync_bfly(m1v, offset=2))
            bmax1 = fmax_f32(bmax1, cute.arch.shuffle_sync_bfly(bmax1, offset=1))
            w_s0 = (s0v * exp2_approx(m0v - bmax0)) if m0v > Float32(-1.0e29) else Float32(0.0)
            w_s1 = (s1v * exp2_approx(m1v - bmax1)) if m1v > Float32(-1.0e29) else Float32(0.0)
            bsum0 = w_s0 + cute.arch.shuffle_sync_bfly(w_s0, offset=2)
            bsum0 = bsum0 + cute.arch.shuffle_sync_bfly(bsum0, offset=1)
            bsum1 = w_s1 + cute.arch.shuffle_sync_bfly(w_s1, offset=2)
            bsum1 = bsum1 + cute.arch.shuffle_sync_bfly(bsum1, offset=1)
            old_m0 = gmax_frag[hg_r * 2 + 0]
            old_m1 = gmax_frag[hg_r * 2 + 1]
            new_m0 = fmax_f32(old_m0, bmax0)
            new_m1 = fmax_f32(old_m1, bmax1)
            alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
            alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
            bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
            bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
            gsum_frag[hg_r * 2 + 0] = gsum_frag[hg_r * 2 + 0] * alpha0 + bsum0 * bscale0
            gsum_frag[hg_r * 2 + 1] = gsum_frag[hg_r * 2 + 1] * alpha1 + bsum1 * bscale1
            gmax_frag[hg_r * 2 + 0] = new_m0
            gmax_frag[hg_r * 2 + 1] = new_m1
            for nt in cutlass.range_constexpr(8):
                bi_i: cutlass.Constexpr = (hg_r * 8 + nt) * 4
                acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
                acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
                acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
                acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1

        if qk_group == Int32(0):
            slab_p = qk_sub_warp >> Int32(1)
            sub_p = qk_sub_warp & Int32(1)
            for hg in cutlass.range_constexpr(2):
                nm0 = gmax_frag[hg * 2 + 0]
                nm1 = gmax_frag[hg * 2 + 1]
                wr0 = exp2_approx(lm[hg * 2 + 0] - nm0) if lm[hg * 2 + 0] > Float32(-1.0e29) else Float32(0.0)
                wr1 = exp2_approx(lm[hg * 2 + 1] - nm1) if lm[hg * 2 + 1] > Float32(-1.0e29) else Float32(0.0)
                dst_p = sm_p_addr + Int32(hg * 1024) + slab_p * Int32(512) + lane * Int32(16) + sub_p * Int32(8)
                if cutlass.const_expr(self.pv_f16):
                    st_shared_u32(dst_p, pack_f32x2_to_half2(pr[hg * 4 + 0] * wr0, pr[hg * 4 + 1] * wr0))
                    st_shared_u32(dst_p + Int32(4), pack_f32x2_to_half2(pr[hg * 4 + 2] * wr1, pr[hg * 4 + 3] * wr1))
                else:
                    st_shared_u32(dst_p, pack_f32x2_to_bfloat2(pr[hg * 4 + 0] * wr0, pr[hg * 4 + 1] * wr0))
                    st_shared_u32(dst_p + Int32(4), pack_f32x2_to_bfloat2(pr[hg * 4 + 2] * wr1, pr[hg * 4 + 3] * wr1))
        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
        if cutlass.const_expr(self.pv_f16):
            self._pv_f16_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)
        else:
            self._pv_imma_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)

    @cute.jit
    def _qk_2i8_groups(
        self,
        kv_buf: Int32,
        k_lane: Int32,
        rec0: Int32,
        rec1: Int32,
        q_nope_hg: Int32,
        sum_q_hg: Int32,
        a_row: Int32,
        a_half: Int32,
        h_xor: Int32,
        gid: Int32,
        qs0: Float32,
        qs1: Float32,
        grp_start: Int32,
        *,
        num_groups: cutlass.Constexpr,
    ):
        """Accumulate residual-2i8 IMMA scores over ``num_groups`` 64-dim latent groups."""
        sc_base = Int32(self.kv_layout.latent_scales_offset)
        zp_base = Int32(self.kv_layout.latent_zps_offset)
        nope_row = q_nope_hg + a_row * Int32(128)
        qkl0 = Float32(0.0)
        qkl1 = Float32(0.0)
        qkl2 = Float32(0.0)
        qkl3 = Float32(0.0)
        for grp_i in cutlass.range_constexpr(num_groups):
            grp = grp_start + Int32(grp_i)
            k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + grp * Int32(64))
            d0, d1, d2, d3 = Int32(0), Int32(0), Int32(0), Int32(0)
            grp_off = grp * Int32(16 * 128)
            for sub32 in cutlass.range_constexpr(2):
                kb0 = k0 if sub32 == 0 else k2
                kb1 = k1 if sub32 == 0 else k3
                ch_hi = (Int32(sub32 * 2) + a_half) ^ h_xor
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row + grp_off + ch_hi * Int32(16))
                d0, d1, d2, d3 = imma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, kb0, kb1)
            sq0 = ld_shared_i32(sum_q_hg + (gid * Int32(8) + grp) * Int32(4))
            sq1 = ld_shared_i32(sum_q_hg + ((gid + Int32(8)) * Int32(8) + grp) * Int32(4))
            z0 = ld_shared_u8_zext(rec0 + zp_base + grp).to(Int32)
            z1 = ld_shared_u8_zext(rec1 + zp_base + grp).to(Int32)
            d0 = (d0 << Int32(7)) - sq0 * z0
            d1 = (d1 << Int32(7)) - sq0 * z1
            d2 = (d2 << Int32(7)) - sq1 * z0
            d3 = (d3 << Int32(7)) - sq1 * z1
            for sub32 in cutlass.range_constexpr(2):
                kb0 = k0 if sub32 == 0 else k2
                kb1 = k1 if sub32 == 0 else k3
                ch_lo = (Int32(4 + sub32 * 2) + a_half) ^ h_xor
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row + grp_off + ch_lo * Int32(16))
                d0, d1, d2, d3 = imma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, kb0, kb1)
            ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec0 + sc_base + grp * Int32(2)))
            ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec1 + sc_base + grp * Int32(2)))
            qkl0 = qkl0 + d0.to(Float32) * ks0
            qkl1 = qkl1 + d1.to(Float32) * ks1
            qkl2 = qkl2 + d2.to(Float32) * ks0
            qkl3 = qkl3 + d3.to(Float32) * ks1
        return qkl0 * qs0, qkl1 * qs0, qkl2 * qs1, qkl3 * qs1

    @cute.jit
    def _qk_rope_hg_slice(
        self,
        cand_row_addr: Int32,
        q_rope_hg: Int32,
        a_row: Int32,
        a_half: Int32,
        h_xor: Int32,
        ltid: Int32,
        qk0: Float32,
        qk1: Float32,
        qk2: Float32,
        qk3: Float32,
        *,
        ks_start: Int32,
        ks_count: cutlass.Constexpr,
    ):
        rope_row_addr = cand_row_addr + Int32(self.kv_layout.rope_payload_offset)
        q_rope_row = q_rope_hg + a_row * Int32(128)
        if cutlass.const_expr(self.rope_fmt == "i8"):
            r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.kv_layout.rope_meta_offset))
            if cutlass.const_expr(ks_count == 4):
                rw0, rw1, rw2, rw3 = ld_shared_v4_u32(rope_row_addr + ltid * Int32(16))
                rw_tup = (rw0, rw1, rw2, rw3)
                for ks_i in cutlass.range_constexpr(4):
                    ks = ks_start + Int32(ks_i)
                    rb0, rb1 = u8x4_rope_to_bf16x2x2(rw_tup[ks_i], r_scale, r_offset)
                    swiz_rc = (ks * Int32(2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                    qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
            elif cutlass.const_expr(ks_count == 2):
                rw0, rw1 = ld_shared_v2_u32(rope_row_addr + ltid * Int32(16) + ks_start * Int32(4))
                rw_tup = (rw0, rw1)
                for ks_i in cutlass.range_constexpr(2):
                    ks = ks_start + Int32(ks_i)
                    rb0, rb1 = u8x4_rope_to_bf16x2x2(rw_tup[ks_i], r_scale, r_offset)
                    swiz_rc = (ks * Int32(2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                    qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
            else:
                for ks_i in cutlass.range_constexpr(ks_count):
                    ks = ks_start + Int32(ks_i)
                    rw = ld_shared_u32(rope_row_addr + ltid * Int32(16) + ks * Int32(4))
                    rb0, rb1 = u8x4_rope_to_bf16x2x2(rw, r_scale, r_offset)
                    swiz_rc = (ks * Int32(2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                    qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
        else:
            for ks_i in cutlass.range_constexpr(ks_count):
                ks = ks_start + Int32(ks_i)
                rb0 = ld_shared_u32(rope_row_addr + ks * Int32(32) + ltid * Int32(4))
                rb1 = ld_shared_u32(rope_row_addr + ks * Int32(32) + Int32(16) + ltid * Int32(4))
                swiz_rc = (ks * Int32(2) + a_half) ^ h_xor
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_row + swiz_rc * Int32(16))
                qk0, qk1, qk2, qk3 = mma_m16n8k16_f32_bf16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, rb0, rb1)
        return qk0, qk1, qk2, qk3

    @cute.jit
    def _compute_chunk_9w(
        self,
        kv_buf: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        sum_q_addr: Int32,
        sm_p_addr: Int32,
        qk_part_addr: Int32,
        reduce_addr: Int32,
        tok_mask_base_addr: Int32,
        sm_scale_log2: Float32,
        warp_id: Int32,
        lane: Int32,
        slot: Int32,
        q_scale_addr: Int32,
        acc_frag,
        gmax_frag,
        gsum_frag,
    ):
        """Decoupled 9-warp (8 math + 1 Warp-8 TMA) 2i8-IMMA chunk: 2-way K-split (h16) or SplitHG (h32)."""
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_half = (lane >> Int32(4)) & Int32(1)
        h_xor = lane & Int32(7)
        qk_group = warp_id >> Int32(2)
        qk_sub_warp = warp_id & Int32(3)
        warp_first_cand = qk_sub_warp * Int32(8)
        k_lane = kv_buf + (warp_first_cand + (lane & Int32(7))) * Int32(self.kv_smem_stride) + (lane >> Int32(3)) * Int32(16)
        c0 = warp_first_cand + ltid * Int32(2)
        rec0 = kv_buf + c0 * Int32(self.kv_smem_stride)
        slab_p = qk_sub_warp >> Int32(1)
        sub_p = qk_sub_warp & Int32(1)

        if cutlass.const_expr(self.n_hg == 1):
            cand_row_addr = kv_buf + (warp_first_cand + gid) * Int32(self.kv_smem_stride)
            qs0 = ld_shared_f32(q_scale_addr + gid * Int32(4))
            qs1 = ld_shared_f32(q_scale_addr + (gid + Int32(8)) * Int32(4))
            qk0, qk1, qk2, qk3 = self._qk_2i8_groups(
                kv_buf, k_lane, rec0, rec0 + Int32(self.kv_smem_stride), q_nope_addr, sum_q_addr,
                a_row, a_half, h_xor, gid, qs0, qs1, qk_group * Int32(4), num_groups=4,
            )
            qk0, qk1, qk2, qk3 = self._qk_rope_hg_slice(
                cand_row_addr, q_rope_addr, a_row, a_half, h_xor, ltid, qk0, qk1, qk2, qk3,
                ks_start=qk_group * Int32(2), ks_count=2,
            )
            qk_part_off = (qk_sub_warp * Int32(32) + lane) * Int32(8)
            if qk_group == Int32(1):
                st_shared_v2_f32(qk_part_addr + Int32(1024) + qk_part_off, qk0, qk1)
            else:
                st_shared_v2_f32(qk_part_addr + qk_part_off, qk2, qk3)
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            rd_off = qk_part_off + (Int32(1024) if qk_group == Int32(0) else Int32(0))
            pq0, pq1 = ld_shared_v2_f32(qk_part_addr + rd_off)
            qa = (qk0 + pq0) if qk_group == Int32(0) else (qk2 + pq0)
            qb = (qk1 + pq1) if qk_group == Int32(0) else (qk3 + pq1)
            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            lmax_r, lsum_r, pa, pb = qk_mask_and_local_softmax_1row(
                qa, qb, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            if ltid == Int32(0):
                st_shared_v2_f32(
                    reduce_addr + (qk_sub_warp * Int32(8) + gid) * Int32(16) + qk_group * Int32(8),
                    lmax_r, lsum_r,
                )
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            m0v, s0v, m1v, s1v = ld_shared_v4_f32(reduce_addr + (ltid * Int32(8) + gid) * Int32(16))
            bmax0 = fmax_f32(m0v, cute.arch.shuffle_sync_bfly(m0v, offset=2))
            bmax0 = fmax_f32(bmax0, cute.arch.shuffle_sync_bfly(bmax0, offset=1))
            bmax1 = fmax_f32(m1v, cute.arch.shuffle_sync_bfly(m1v, offset=2))
            bmax1 = fmax_f32(bmax1, cute.arch.shuffle_sync_bfly(bmax1, offset=1))
            w_s0 = (s0v * exp2_approx(m0v - bmax0)) if m0v > Float32(-1.0e29) else Float32(0.0)
            w_s1 = (s1v * exp2_approx(m1v - bmax1)) if m1v > Float32(-1.0e29) else Float32(0.0)
            bsum0 = w_s0 + cute.arch.shuffle_sync_bfly(w_s0, offset=2)
            bsum0 = bsum0 + cute.arch.shuffle_sync_bfly(bsum0, offset=1)
            bsum1 = w_s1 + cute.arch.shuffle_sync_bfly(w_s1, offset=2)
            bsum1 = bsum1 + cute.arch.shuffle_sync_bfly(bsum1, offset=1)
            old_m0 = gmax_frag[0]
            old_m1 = gmax_frag[1]
            new_m0 = fmax_f32(old_m0, bmax0)
            new_m1 = fmax_f32(old_m1, bmax1)
            alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
            alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
            bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
            bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
            gsum_frag[0] = gsum_frag[0] * alpha0 + bsum0 * bscale0
            gsum_frag[1] = gsum_frag[1] * alpha1 + bsum1 * bscale1
            gmax_frag[0] = new_m0
            gmax_frag[1] = new_m1
            for nt in cutlass.range_constexpr(8):
                bi_i: cutlass.Constexpr = nt * 4
                acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
                acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
                acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
                acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1
            new_m_r = new_m0 if qk_group == Int32(0) else new_m1
            wr_r = exp2_approx(lmax_r - new_m_r) if lmax_r > Float32(-1.0e29) else Float32(0.0)
            dst_p = sm_p_addr + slab_p * Int32(512) + lane * Int32(16) + sub_p * Int32(8) + qk_group * Int32(4)
            if cutlass.const_expr(self.pv_f16):
                st_shared_u32(dst_p, pack_f32x2_to_half2(pa * wr_r, pb * wr_r))
            else:
                st_shared_u32(dst_p, pack_f32x2_to_bfloat2(pa * wr_r, pb * wr_r))
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            if cutlass.const_expr(self.pv_f16):
                self._pv_f16_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=1)
            else:
                self._pv_imma_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=1)
        elif cutlass.const_expr(self.qk_kshare):
            sc_base = Int32(self.kv_layout.latent_scales_offset)
            zp_base = Int32(self.kv_layout.latent_zps_offset)
            qkl0, qkl1, qkl2, qkl3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            ekl0, ekl1, ekl2, ekl3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            nope_row0 = q_nope_addr + a_row * Int32(128)
            grp_start = qk_group * Int32(4)
            for grp_i in cutlass.range(4, unroll=1):
                grp = grp_start + Int32(grp_i)
                k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_lane + grp * Int32(64))
                grp_off = grp * Int32(16 * 128)
                z0 = ld_shared_u8_zext(rec0 + zp_base + grp).to(Int32)
                z1 = ld_shared_u8_zext(rec0 + Int32(self.kv_smem_stride) + zp_base + grp).to(Int32)
                ks0 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec0 + sc_base + grp * Int32(2)))
                ks1 = cvt_f16_bits_to_f32(ld_shared_u16_zext(rec0 + Int32(self.kv_smem_stride) + sc_base + grp * Int32(2)))

                d0, d1, d2, d3 = Int32(0), Int32(0), Int32(0), Int32(0)
                for sub32 in cutlass.range_constexpr(2):
                    kb0 = k0 if sub32 == 0 else k2
                    kb1 = k1 if sub32 == 0 else k3
                    ch_hi = (Int32(sub32 * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row0 + grp_off + ch_hi * Int32(16))
                    d0, d1, d2, d3 = imma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, kb0, kb1)
                sq_0a = ld_shared_i32(sum_q_addr + (gid * Int32(8) + grp) * Int32(4))
                sq_0b = ld_shared_i32(sum_q_addr + ((gid + Int32(8)) * Int32(8) + grp) * Int32(4))
                d0 = (d0 << Int32(7)) - sq_0a * z0
                d1 = (d1 << Int32(7)) - sq_0a * z1
                d2 = (d2 << Int32(7)) - sq_0b * z0
                d3 = (d3 << Int32(7)) - sq_0b * z1
                for sub32 in cutlass.range_constexpr(2):
                    kb0 = k0 if sub32 == 0 else k2
                    kb1 = k1 if sub32 == 0 else k3
                    ch_lo = (Int32(4 + sub32 * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row0 + grp_off + ch_lo * Int32(16))
                    d0, d1, d2, d3 = imma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, kb0, kb1)
                qkl0 = qkl0 + d0.to(Float32) * ks0
                qkl1 = qkl1 + d1.to(Float32) * ks1
                qkl2 = qkl2 + d2.to(Float32) * ks0
                qkl3 = qkl3 + d3.to(Float32) * ks1

                d0, d1, d2, d3 = Int32(0), Int32(0), Int32(0), Int32(0)
                for sub32 in cutlass.range_constexpr(2):
                    kb0 = k0 if sub32 == 0 else k2
                    kb1 = k1 if sub32 == 0 else k3
                    ch_hi = (Int32(sub32 * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row0 + Int32(self.q_nope_hg_bytes) + grp_off + ch_hi * Int32(16))
                    d0, d1, d2, d3 = imma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, kb0, kb1)
                sq_0a = ld_shared_i32(sum_q_addr + ((Int32(16) + gid) * Int32(8) + grp) * Int32(4))
                sq_0b = ld_shared_i32(sum_q_addr + ((Int32(24) + gid) * Int32(8) + grp) * Int32(4))
                d0 = (d0 << Int32(7)) - sq_0a * z0
                d1 = (d1 << Int32(7)) - sq_0a * z1
                d2 = (d2 << Int32(7)) - sq_0b * z0
                d3 = (d3 << Int32(7)) - sq_0b * z1
                for sub32 in cutlass.range_constexpr(2):
                    kb0 = k0 if sub32 == 0 else k2
                    kb1 = k1 if sub32 == 0 else k3
                    ch_lo = (Int32(4 + sub32 * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(nope_row0 + Int32(self.q_nope_hg_bytes) + grp_off + ch_lo * Int32(16))
                    d0, d1, d2, d3 = imma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, kb0, kb1)
                ekl0 = ekl0 + d0.to(Float32) * ks0
                ekl1 = ekl1 + d1.to(Float32) * ks1
                ekl2 = ekl2 + d2.to(Float32) * ks0
                ekl3 = ekl3 + d3.to(Float32) * ks1
            qs0 = ld_shared_f32(q_scale_addr + gid * Int32(4))
            qs1 = ld_shared_f32(q_scale_addr + (gid + Int32(8)) * Int32(4))
            qkl0, qkl1, qkl2, qkl3 = qkl0 * qs0, qkl1 * qs0, qkl2 * qs1, qkl3 * qs1
            qs0 = ld_shared_f32(q_scale_addr + (Int32(16) + gid) * Int32(4))
            qs1 = ld_shared_f32(q_scale_addr + (Int32(24) + gid) * Int32(4))
            ekl0, ekl1, ekl2, ekl3 = ekl0 * qs0, ekl1 * qs0, ekl2 * qs1, ekl3 * qs1

            cand_row_addr = kv_buf + (warp_first_cand + gid) * Int32(self.kv_smem_stride)
            rope_row_addr = cand_row_addr + Int32(self.kv_layout.rope_payload_offset)
            q_rope_0 = q_rope_addr + a_row * Int32(128)
            q_rope_1 = q_rope_0 + Int32(self.q_rope_hg_bytes)
            if cutlass.const_expr(self.rope_fmt == "i8"):
                r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.kv_layout.rope_meta_offset))
                for ks in cutlass.range_constexpr(2):
                    rw = ld_shared_u32(rope_row_addr + ltid * Int32(16) + qk_group * Int32(8) + Int32(ks * 4))
                    rb0, rb1 = u8x4_rope_to_bf16x2x2(rw, r_scale, r_offset)
                    swiz_rc = (qk_group * Int32(4) + Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_0 + swiz_rc * Int32(16))
                    qkl0, qkl1, qkl2, qkl3 = mma_m16n8k16_f32_bf16(qkl0, qkl1, qkl2, qkl3, a0, a1, a2, a3, rb0, rb1)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_1 + swiz_rc * Int32(16))
                    ekl0, ekl1, ekl2, ekl3 = mma_m16n8k16_f32_bf16(ekl0, ekl1, ekl2, ekl3, a0, a1, a2, a3, rb0, rb1)
            else:
                for ks in cutlass.range_constexpr(2):
                    r_off = qk_group * Int32(64) + Int32(ks * 32)
                    rb0 = ld_shared_u32(rope_row_addr + r_off + ltid * Int32(4))
                    rb1 = ld_shared_u32(rope_row_addr + r_off + Int32(16) + ltid * Int32(4))
                    swiz_rc = (qk_group * Int32(4) + Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_0 + swiz_rc * Int32(16))
                    qkl0, qkl1, qkl2, qkl3 = mma_m16n8k16_f32_bf16(qkl0, qkl1, qkl2, qkl3, a0, a1, a2, a3, rb0, rb1)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_1 + swiz_rc * Int32(16))
                    ekl0, ekl1, ekl2, ekl3 = mma_m16n8k16_f32_bf16(ekl0, ekl1, ekl2, ekl3, a0, a1, a2, a3, rb0, rb1)
                    if cutlass.const_expr(ks == 0):
                        cute.arch.sync_warp()

            part_lane_off = (qk_sub_warp * Int32(32) + lane) * Int32(16)
            if qk_group == Int32(0):
                st_shared_v4_f32(qk_part_addr + part_lane_off, ekl0, ekl1, ekl2, ekl3)
            else:
                st_shared_v4_f32(qk_part_addr + Int32(2048) + part_lane_off, qkl0, qkl1, qkl2, qkl3)
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            qk0, qk1, qk2, qk3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if qk_group == Int32(0):
                pq0, pq1, pq2, pq3 = ld_shared_v4_f32(qk_part_addr + Int32(2048) + part_lane_off)
                qk0, qk1, qk2, qk3 = qkl0 + pq0, qkl1 + pq1, qkl2 + pq2, qkl3 + pq3
            else:
                pq0, pq1, pq2, pq3 = ld_shared_v4_f32(qk_part_addr + part_lane_off)
                qk0, qk1, qk2, qk3 = ekl0 + pq0, ekl1 + pq1, ekl2 + pq2, ekl3 + pq3

            hg = qk_group
            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            lmax0, lsum0, p0, p1 = qk_mask_and_local_softmax_1row(
                qk0, qk1, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            lmax1, lsum1, p2, p3 = qk_mask_and_local_softmax_1row(
                qk2, qk3, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            if ltid == Int32(0):
                st_shared_v4_f32(
                    reduce_addr + (warp_id * Int32(8) + gid) * Int32(16),
                    lmax0, lsum0, lmax1, lsum1,
                )
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            for hg_r in cutlass.range_constexpr(2):
                red_row = reduce_addr + ((Int32(hg_r * 4) + ltid) * Int32(8) + gid) * Int32(16)
                m0v, s0v = ld_shared_v2_f32(red_row)
                bmax0 = fmax_f32(m0v, cute.arch.shuffle_sync_bfly(m0v, offset=2))
                bmax0 = fmax_f32(bmax0, cute.arch.shuffle_sync_bfly(bmax0, offset=1))
                w_s0 = (s0v * exp2_approx(m0v - bmax0)) if m0v > Float32(-1.0e29) else Float32(0.0)
                bsum0 = w_s0 + cute.arch.shuffle_sync_bfly(w_s0, offset=2)
                bsum0 = bsum0 + cute.arch.shuffle_sync_bfly(bsum0, offset=1)
                old_m0 = gmax_frag[hg_r * 2 + 0]
                new_m0 = fmax_f32(old_m0, bmax0)
                alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
                bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
                gsum_frag[hg_r * 2 + 0] = gsum_frag[hg_r * 2 + 0] * alpha0 + bsum0 * bscale0
                gmax_frag[hg_r * 2 + 0] = new_m0
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = (hg_r * 8 + nt) * 4
                    acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
                    acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
                cute.arch.sync_warp()

                m1v, s1v = ld_shared_v2_f32(red_row + Int32(8))
                bmax1 = fmax_f32(m1v, cute.arch.shuffle_sync_bfly(m1v, offset=2))
                bmax1 = fmax_f32(bmax1, cute.arch.shuffle_sync_bfly(bmax1, offset=1))
                w_s1 = (s1v * exp2_approx(m1v - bmax1)) if m1v > Float32(-1.0e29) else Float32(0.0)
                bsum1 = w_s1 + cute.arch.shuffle_sync_bfly(w_s1, offset=2)
                bsum1 = bsum1 + cute.arch.shuffle_sync_bfly(bsum1, offset=1)
                old_m1 = gmax_frag[hg_r * 2 + 1]
                new_m1 = fmax_f32(old_m1, bmax1)
                alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
                bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
                gsum_frag[hg_r * 2 + 1] = gsum_frag[hg_r * 2 + 1] * alpha1 + bsum1 * bscale1
                gmax_frag[hg_r * 2 + 1] = new_m1
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = (hg_r * 8 + nt) * 4
                    acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
                    acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1
                if cutlass.const_expr(hg_r == 0):
                    cute.arch.sync_warp()

            my_nm0 = gmax_frag[0] if hg == Int32(0) else gmax_frag[2]
            my_nm1 = gmax_frag[1] if hg == Int32(0) else gmax_frag[3]
            wr0 = exp2_approx(lmax0 - my_nm0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
            wr1 = exp2_approx(lmax1 - my_nm1) if lmax1 > Float32(-1.0e29) else Float32(0.0)
            dst_p = sm_p_addr + hg * Int32(1024) + slab_p * Int32(512) + lane * Int32(16) + sub_p * Int32(8)
            if cutlass.const_expr(self.pv_f16):
                st_shared_u32(dst_p, pack_f32x2_to_half2(p0 * wr0, p1 * wr0))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_half2(p2 * wr1, p3 * wr1))
            else:
                st_shared_u32(dst_p, pack_f32x2_to_bfloat2(p0 * wr0, p1 * wr0))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_bfloat2(p2 * wr1, p3 * wr1))
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            if cutlass.const_expr(self.pv_f16):
                self._pv_f16_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)
            else:
                self._pv_imma_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)
        else:
            cand_row_addr = kv_buf + (warp_first_cand + gid) * Int32(self.kv_smem_stride)
            hg = qk_group
            q_nope_hg = q_nope_addr + hg * Int32(self.q_nope_hg_bytes)
            q_rope_hg = q_rope_addr + hg * Int32(self.q_rope_hg_bytes)
            sum_q_hg = sum_q_addr + hg * Int32(16 * 8 * 4)
            qs0 = ld_shared_f32(q_scale_addr + (hg * Int32(16) + gid) * Int32(4))
            qs1 = ld_shared_f32(q_scale_addr + (hg * Int32(16) + gid + Int32(8)) * Int32(4))
            qk0, qk1, qk2, qk3 = self._qk_2i8_groups(
                kv_buf, k_lane, rec0, rec0 + Int32(self.kv_smem_stride), q_nope_hg, sum_q_hg,
                a_row, a_half, h_xor, gid,
                qs0, qs1,
                Int32(0), num_groups=8,
            )
            qk0, qk1, qk2, qk3 = self._qk_rope_hg_slice(
                cand_row_addr, q_rope_hg, a_row, a_half, h_xor, ltid, qk0, qk1, qk2, qk3,
                ks_start=Int32(0), ks_count=4,
            )
            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            lmax0, lsum0, p0, p1 = qk_mask_and_local_softmax_1row(
                qk0, qk1, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            lmax1, lsum1, p2, p3 = qk_mask_and_local_softmax_1row(
                qk2, qk3, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            if ltid == Int32(0):
                st_shared_v4_f32(
                    reduce_addr + (warp_id * Int32(8) + gid) * Int32(16),
                    lmax0, lsum0, lmax1, lsum1,
                )
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            for hg_r in cutlass.range_constexpr(2):
                red_row = reduce_addr + ((Int32(hg_r * 4) + ltid) * Int32(8) + gid) * Int32(16)
                m0v, s0v = ld_shared_v2_f32(red_row)
                bmax0 = fmax_f32(m0v, cute.arch.shuffle_sync_bfly(m0v, offset=2))
                bmax0 = fmax_f32(bmax0, cute.arch.shuffle_sync_bfly(bmax0, offset=1))
                w_s0 = (s0v * exp2_approx(m0v - bmax0)) if m0v > Float32(-1.0e29) else Float32(0.0)
                bsum0 = w_s0 + cute.arch.shuffle_sync_bfly(w_s0, offset=2)
                bsum0 = bsum0 + cute.arch.shuffle_sync_bfly(bsum0, offset=1)
                old_m0 = gmax_frag[hg_r * 2 + 0]
                new_m0 = fmax_f32(old_m0, bmax0)
                alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
                bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
                gsum_frag[hg_r * 2 + 0] = gsum_frag[hg_r * 2 + 0] * alpha0 + bsum0 * bscale0
                gmax_frag[hg_r * 2 + 0] = new_m0
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = (hg_r * 8 + nt) * 4
                    acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
                    acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
                cute.arch.sync_warp()

                m1v, s1v = ld_shared_v2_f32(red_row + Int32(8))
                bmax1 = fmax_f32(m1v, cute.arch.shuffle_sync_bfly(m1v, offset=2))
                bmax1 = fmax_f32(bmax1, cute.arch.shuffle_sync_bfly(bmax1, offset=1))
                w_s1 = (s1v * exp2_approx(m1v - bmax1)) if m1v > Float32(-1.0e29) else Float32(0.0)
                bsum1 = w_s1 + cute.arch.shuffle_sync_bfly(w_s1, offset=2)
                bsum1 = bsum1 + cute.arch.shuffle_sync_bfly(bsum1, offset=1)
                old_m1 = gmax_frag[hg_r * 2 + 1]
                new_m1 = fmax_f32(old_m1, bmax1)
                alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
                bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
                gsum_frag[hg_r * 2 + 1] = gsum_frag[hg_r * 2 + 1] * alpha1 + bsum1 * bscale1
                gmax_frag[hg_r * 2 + 1] = new_m1
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = (hg_r * 8 + nt) * 4
                    acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
                    acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1
                if cutlass.const_expr(hg_r == 0):
                    cute.arch.sync_warp()

            my_nm0 = gmax_frag[0] if hg == Int32(0) else gmax_frag[2]
            my_nm1 = gmax_frag[1] if hg == Int32(0) else gmax_frag[3]
            wr0 = exp2_approx(lmax0 - my_nm0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
            wr1 = exp2_approx(lmax1 - my_nm1) if lmax1 > Float32(-1.0e29) else Float32(0.0)
            dst_p = sm_p_addr + hg * Int32(1024) + slab_p * Int32(512) + lane * Int32(16) + sub_p * Int32(8)
            if cutlass.const_expr(self.pv_f16):
                st_shared_u32(dst_p, pack_f32x2_to_half2(p0 * wr0, p1 * wr0))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_half2(p2 * wr1, p3 * wr1))
            else:
                st_shared_u32(dst_p, pack_f32x2_to_bfloat2(p0 * wr0, p1 * wr0))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_bfloat2(p2 * wr1, p3 * wr1))
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            if cutlass.const_expr(self.pv_f16):
                self._pv_f16_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)
            else:
                self._pv_imma_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)

    @cute.jit
    def _qk_f16_latent_1hg(
        self,
        kv_buf: Int32,
        cand_row_addr: Int32,
        q_nope_hg: Int32,
        a_row: Int32,
        a_half: Int32,
        h_xor: Int32,
        ltid: Int32,
        c0: Int32,
        qs0: Float32,
        qs1: Float32,
        half_base: Int32,
        *,
        half_count: cutlass.Constexpr,
    ):
        sc_base = Int32(self.kv_layout.latent_scales_offset)
        zp_base = Int32(self.kv_layout.latent_zps_offset)
        qkl0, qkl1, qkl2, qkl3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for hg_off_i in cutlass.range_constexpr(half_count):
            half_g = half_base + Int32(hg_off_i)
            zp_w = ld_shared_u32(cand_row_addr + zp_base + half_g * Int32(4))
            sc0_lo, sc0_hi = ld_shared_v2_u32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_base + half_g * Int32(8))
            sc1_lo, sc1_hi = ld_shared_v2_u32(kv_buf + (c0 + Int32(1)) * Int32(self.kv_smem_stride) + sc_base + half_g * Int32(8))
            sc0_tup = (sc0_lo, sc0_hi)
            sc1_tup = (sc1_lo, sc1_hi)
            for sub_g in cutlass.range_constexpr(4):
                grp = half_g * Int32(4) + Int32(sub_g)
                t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                q_row_base = q_nope_hg + (grp * Int32(16) + a_row) * Int32(128)
                neg_g = u8_zp_word_to_neg_half2(zp_w, sub_g)
                u0, u1, u2, u3 = ld_shared_v4_u32(cand_row_addr + grp * Int32(64) + ltid * Int32(16))
                ks_words = (u0, u1, u2, u3)
                for ks in cutlass.range_constexpr(4):
                    b0, b1 = u8x4_to_half2x2(ks_words[ks], neg_g, neg_g)
                    swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_base + swiz_ch * Int32(16))
                    t0, t1, t2, t3 = f16_mma_m16n8k16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                sw_i: cutlass.Constexpr = sub_g // 2
                sw_sh: cutlass.Constexpr = (sub_g % 2) * 16
                ks0 = cvt_f16_bits_to_f32((sc0_tup[sw_i] >> Uint32(sw_sh)) & Uint32(0xFFFF))
                ks1 = cvt_f16_bits_to_f32((sc1_tup[sw_i] >> Uint32(sw_sh)) & Uint32(0xFFFF))
                qkl0 = qkl0 + t0 * ks0
                qkl1 = qkl1 + t1 * ks1
                qkl2 = qkl2 + t2 * ks0
                qkl3 = qkl3 + t3 * ks1
        return qkl0, qkl1, qkl2, qkl3

    @cute.jit
    def _compute_chunk_9w_f16(
        self,
        kv_buf: Int32,
        q_nope_addr: Int32,
        q_rope_addr: Int32,
        sm_p_addr: Int32,
        qk_part_addr: Int32,
        reduce_addr: Int32,
        tok_mask_base_addr: Int32,
        sm_scale_log2: Float32,
        warp_id: Int32,
        lane: Int32,
        slot: Int32,
        qs0: Float32,
        qs1: Float32,
        qs2: Float32,
        qs3: Float32,
        acc_frag,
        gmax_frag,
        gsum_frag,
        q_scale_addr: Int32 | None = None,
    ):
        """Decoupled 9-warp FP16-QK chunk with 1-copy scaled `sm_p` + optional 32-head K-sharing."""
        gid = lane >> Int32(2)
        ltid = lane & Int32(3)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_half = (lane >> Int32(4)) & Int32(1)
        h_xor = lane & Int32(7)
        qk_group = warp_id >> Int32(2)
        qk_sub_warp = warp_id & Int32(3)
        warp_first_cand = qk_sub_warp * Int32(8)
        cand_row_addr = kv_buf + (warp_first_cand + gid) * Int32(self.kv_smem_stride)
        c0 = warp_first_cand + ltid * Int32(2)
        slab_p = qk_sub_warp >> Int32(1)
        sub_p = qk_sub_warp & Int32(1)

        if cutlass.const_expr(self.n_hg == 1):
            qk0, qk1, qk2, qk3 = self._qk_f16_latent_1hg(
                kv_buf, cand_row_addr, q_nope_addr,
                a_row, a_half, h_xor, ltid, c0, Float32(1.0), Float32(1.0),
                qk_group, half_count=1,
            )
            qk0, qk1, qk2, qk3 = qk0 * qs0, qk1 * qs0, qk2 * qs1, qk3 * qs1
            qk0, qk1, qk2, qk3 = self._qk_rope_hg_slice(
                cand_row_addr, q_rope_addr, a_row, a_half, h_xor, ltid, qk0, qk1, qk2, qk3,
                ks_start=qk_group * Int32(2), ks_count=2,
            )
            qk_part_off = (qk_sub_warp * Int32(32) + lane) * Int32(8)
            if qk_group == Int32(1):
                st_shared_v2_f32(qk_part_addr + Int32(1024) + qk_part_off, qk0, qk1)
            else:
                st_shared_v2_f32(qk_part_addr + qk_part_off, qk2, qk3)
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            rd_off = qk_part_off + (Int32(1024) if qk_group == Int32(0) else Int32(0))
            pq0, pq1 = ld_shared_v2_f32(qk_part_addr + rd_off)
            qa = (qk0 + pq0) if qk_group == Int32(0) else (qk2 + pq0)
            qb = (qk1 + pq1) if qk_group == Int32(0) else (qk3 + pq1)
            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            lmax_r, lsum_r, pa, pb = qk_mask_and_local_softmax_1row(
                qa, qb, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            if ltid == Int32(0):
                st_shared_v2_f32(
                    reduce_addr + (qk_sub_warp * Int32(8) + gid) * Int32(16) + qk_group * Int32(8),
                    lmax_r, lsum_r,
                )
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            m0v, s0v, m1v, s1v = ld_shared_v4_f32(reduce_addr + (ltid * Int32(8) + gid) * Int32(16))
            bmax0 = fmax_f32(m0v, cute.arch.shuffle_sync_bfly(m0v, offset=2))
            bmax0 = fmax_f32(bmax0, cute.arch.shuffle_sync_bfly(bmax0, offset=1))
            bmax1 = fmax_f32(m1v, cute.arch.shuffle_sync_bfly(m1v, offset=2))
            bmax1 = fmax_f32(bmax1, cute.arch.shuffle_sync_bfly(bmax1, offset=1))
            w_s0 = (s0v * exp2_approx(m0v - bmax0)) if m0v > Float32(-1.0e29) else Float32(0.0)
            w_s1 = (s1v * exp2_approx(m1v - bmax1)) if m1v > Float32(-1.0e29) else Float32(0.0)
            bsum0 = w_s0 + cute.arch.shuffle_sync_bfly(w_s0, offset=2)
            bsum0 = bsum0 + cute.arch.shuffle_sync_bfly(bsum0, offset=1)
            bsum1 = w_s1 + cute.arch.shuffle_sync_bfly(w_s1, offset=2)
            bsum1 = bsum1 + cute.arch.shuffle_sync_bfly(bsum1, offset=1)
            old_m0 = gmax_frag[0]
            old_m1 = gmax_frag[1]
            new_m0 = fmax_f32(old_m0, bmax0)
            new_m1 = fmax_f32(old_m1, bmax1)
            alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
            alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
            bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
            bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
            gsum_frag[0] = gsum_frag[0] * alpha0 + bsum0 * bscale0
            gsum_frag[1] = gsum_frag[1] * alpha1 + bsum1 * bscale1
            gmax_frag[0] = new_m0
            gmax_frag[1] = new_m1
            for nt in cutlass.range_constexpr(8):
                bi_i: cutlass.Constexpr = nt * 4
                acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
                acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
                acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
                acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1
            new_m_r = new_m0 if qk_group == Int32(0) else new_m1
            wr_r = exp2_approx(lmax_r - new_m_r) if lmax_r > Float32(-1.0e29) else Float32(0.0)
            dst_p = sm_p_addr + slab_p * Int32(512) + lane * Int32(16) + sub_p * Int32(8) + qk_group * Int32(4)
            if cutlass.const_expr(self.pv_f16):
                st_shared_u32(dst_p, pack_f32x2_to_half2(pa * wr_r, pb * wr_r))
            else:
                st_shared_u32(dst_p, pack_f32x2_to_bfloat2(pa * wr_r, pb * wr_r))
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            if cutlass.const_expr(self.pv_f16):
                self._pv_f16_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=1)
            else:
                self._pv_imma_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=1)
        elif cutlass.const_expr(self.qk_kshare):
            sc_base = Int32(self.kv_layout.latent_scales_offset)
            zp_base = Int32(self.kv_layout.latent_zps_offset)
            zp_w = ld_shared_u32(cand_row_addr + zp_base + qk_group * Int32(4))
            sc0_lo, sc0_hi = ld_shared_v2_u32(kv_buf + c0 * Int32(self.kv_smem_stride) + sc_base + qk_group * Int32(8))
            sc1_lo, sc1_hi = ld_shared_v2_u32(kv_buf + (c0 + Int32(1)) * Int32(self.kv_smem_stride) + sc_base + qk_group * Int32(8))
            sc0_tup = (sc0_lo, sc0_hi)
            sc1_tup = (sc1_lo, sc1_hi)
            qkl0, qkl1, qkl2, qkl3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            ekl0, ekl1, ekl2, ekl3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            for sub_g in cutlass.range_constexpr(4):
                grp = qk_group * Int32(4) + Int32(sub_g)
                t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                e0, e1, e2, e3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                q_row_0 = q_nope_addr + (grp * Int32(16) + a_row) * Int32(128)
                q_row_1 = q_row_0 + Int32(self.q_nope_hg_bytes)
                neg_g = u8_zp_word_to_neg_half2(zp_w, sub_g)
                u0, u1, u2, u3 = ld_shared_v4_u32(cand_row_addr + grp * Int32(64) + ltid * Int32(16))
                ks_words = (u0, u1, u2, u3)
                for ks in cutlass.range_constexpr(4):
                    b0, b1 = u8x4_to_half2x2(ks_words[ks], neg_g, neg_g)
                    swiz_ch = (Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_0 + swiz_ch * Int32(16))
                    t0, t1, t2, t3 = f16_mma_m16n8k16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_row_1 + swiz_ch * Int32(16))
                    e0, e1, e2, e3 = f16_mma_m16n8k16_f32(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1)
                sw_i: cutlass.Constexpr = sub_g // 2
                sw_sh: cutlass.Constexpr = (sub_g % 2) * 16
                ks0 = cvt_f16_bits_to_f32((sc0_tup[sw_i] >> Uint32(sw_sh)) & Uint32(0xFFFF))
                ks1 = cvt_f16_bits_to_f32((sc1_tup[sw_i] >> Uint32(sw_sh)) & Uint32(0xFFFF))
                qkl0, qkl1, qkl2, qkl3 = qkl0 + t0 * ks0, qkl1 + t1 * ks1, qkl2 + t2 * ks0, qkl3 + t3 * ks1
                ekl0, ekl1, ekl2, ekl3 = ekl0 + e0 * ks0, ekl1 + e1 * ks1, ekl2 + e2 * ks0, ekl3 + e3 * ks1
            if cutlass.const_expr(q_scale_addr is not None):
                s0 = ld_shared_f32(q_scale_addr + gid * Int32(4))
                s1 = ld_shared_f32(q_scale_addr + (gid + Int32(8)) * Int32(4))
                qkl0, qkl1, qkl2, qkl3 = qkl0 * s0, qkl1 * s0, qkl2 * s1, qkl3 * s1
                s2 = ld_shared_f32(q_scale_addr + (Int32(16) + gid) * Int32(4))
                s3 = ld_shared_f32(q_scale_addr + (Int32(24) + gid) * Int32(4))
                ekl0, ekl1, ekl2, ekl3 = ekl0 * s2, ekl1 * s2, ekl2 * s3, ekl3 * s3
            else:
                qkl0, qkl1, qkl2, qkl3 = qkl0 * qs0, qkl1 * qs0, qkl2 * qs1, qkl3 * qs1
                ekl0, ekl1, ekl2, ekl3 = ekl0 * qs2, ekl1 * qs2, ekl2 * qs3, ekl3 * qs3

            rope_row_addr = cand_row_addr + Int32(self.kv_layout.rope_payload_offset)
            q_rope_0 = q_rope_addr + a_row * Int32(128)
            q_rope_1 = q_rope_0 + Int32(self.q_rope_hg_bytes)
            if cutlass.const_expr(self.rope_fmt == "i8"):
                r_scale, r_offset = ld_shared_v2_f32(cand_row_addr + Int32(self.kv_layout.rope_meta_offset))
                rw0, rw1 = ld_shared_v2_u32(rope_row_addr + ltid * Int32(16) + qk_group * Int32(8))
                rw_tup = (rw0, rw1)
                for ks in cutlass.range_constexpr(2):
                    rb0, rb1 = u8x4_rope_to_bf16x2x2(rw_tup[ks], r_scale, r_offset)
                    swiz_rc = (qk_group * Int32(4) + Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_0 + swiz_rc * Int32(16))
                    qkl0, qkl1, qkl2, qkl3 = mma_m16n8k16_f32_bf16(qkl0, qkl1, qkl2, qkl3, a0, a1, a2, a3, rb0, rb1)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_1 + swiz_rc * Int32(16))
                    ekl0, ekl1, ekl2, ekl3 = mma_m16n8k16_f32_bf16(ekl0, ekl1, ekl2, ekl3, a0, a1, a2, a3, rb0, rb1)
            else:
                for ks in cutlass.range_constexpr(2):
                    r_off = qk_group * Int32(64) + Int32(ks * 32)
                    rb0 = ld_shared_u32(rope_row_addr + r_off + ltid * Int32(4))
                    rb1 = ld_shared_u32(rope_row_addr + r_off + Int32(16) + ltid * Int32(4))
                    swiz_rc = (qk_group * Int32(4) + Int32(ks * 2) + a_half) ^ h_xor
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_0 + swiz_rc * Int32(16))
                    qkl0, qkl1, qkl2, qkl3 = mma_m16n8k16_f32_bf16(qkl0, qkl1, qkl2, qkl3, a0, a1, a2, a3, rb0, rb1)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_rope_1 + swiz_rc * Int32(16))
                    ekl0, ekl1, ekl2, ekl3 = mma_m16n8k16_f32_bf16(ekl0, ekl1, ekl2, ekl3, a0, a1, a2, a3, rb0, rb1)
                    if cutlass.const_expr(ks == 0):
                        cute.arch.sync_warp()

            part_lane_off = (qk_sub_warp * Int32(32) + lane) * Int32(16)
            if qk_group == Int32(0):
                st_shared_v4_f32(qk_part_addr + part_lane_off, ekl0, ekl1, ekl2, ekl3)
            else:
                st_shared_v4_f32(qk_part_addr + Int32(2048) + part_lane_off, qkl0, qkl1, qkl2, qkl3)
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            qk0, qk1, qk2, qk3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if qk_group == Int32(0):
                pq0, pq1, pq2, pq3 = ld_shared_v4_f32(qk_part_addr + Int32(2048) + part_lane_off)
                qk0, qk1, qk2, qk3 = qkl0 + pq0, qkl1 + pq1, qkl2 + pq2, qkl3 + pq3
            else:
                pq0, pq1, pq2, pq3 = ld_shared_v4_f32(qk_part_addr + part_lane_off)
                qk0, qk1, qk2, qk3 = ekl0 + pq0, ekl1 + pq1, ekl2 + pq2, ekl3 + pq3

            hg = qk_group
            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            lmax0, lsum0, p0, p1 = qk_mask_and_local_softmax_1row(
                qk0, qk1, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            lmax1, lsum1, p2, p3 = qk_mask_and_local_softmax_1row(
                qk2, qk3, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            if ltid == Int32(0):
                st_shared_v4_f32(
                    reduce_addr + (warp_id * Int32(8) + gid) * Int32(16),
                    lmax0, lsum0, lmax1, lsum1,
                )
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            for hg_r in cutlass.range_constexpr(2):
                red_row = reduce_addr + ((Int32(hg_r * 4) + ltid) * Int32(8) + gid) * Int32(16)
                m0v, s0v = ld_shared_v2_f32(red_row)
                bmax0 = fmax_f32(m0v, cute.arch.shuffle_sync_bfly(m0v, offset=2))
                bmax0 = fmax_f32(bmax0, cute.arch.shuffle_sync_bfly(bmax0, offset=1))
                w_s0 = (s0v * exp2_approx(m0v - bmax0)) if m0v > Float32(-1.0e29) else Float32(0.0)
                bsum0 = w_s0 + cute.arch.shuffle_sync_bfly(w_s0, offset=2)
                bsum0 = bsum0 + cute.arch.shuffle_sync_bfly(bsum0, offset=1)
                old_m0 = gmax_frag[hg_r * 2 + 0]
                new_m0 = fmax_f32(old_m0, bmax0)
                alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
                bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
                gsum_frag[hg_r * 2 + 0] = gsum_frag[hg_r * 2 + 0] * alpha0 + bsum0 * bscale0
                gmax_frag[hg_r * 2 + 0] = new_m0
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = (hg_r * 8 + nt) * 4
                    acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
                    acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
                cute.arch.sync_warp()

                m1v, s1v = ld_shared_v2_f32(red_row + Int32(8))
                bmax1 = fmax_f32(m1v, cute.arch.shuffle_sync_bfly(m1v, offset=2))
                bmax1 = fmax_f32(bmax1, cute.arch.shuffle_sync_bfly(bmax1, offset=1))
                w_s1 = (s1v * exp2_approx(m1v - bmax1)) if m1v > Float32(-1.0e29) else Float32(0.0)
                bsum1 = w_s1 + cute.arch.shuffle_sync_bfly(w_s1, offset=2)
                bsum1 = bsum1 + cute.arch.shuffle_sync_bfly(bsum1, offset=1)
                old_m1 = gmax_frag[hg_r * 2 + 1]
                new_m1 = fmax_f32(old_m1, bmax1)
                alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
                bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
                gsum_frag[hg_r * 2 + 1] = gsum_frag[hg_r * 2 + 1] * alpha1 + bsum1 * bscale1
                gmax_frag[hg_r * 2 + 1] = new_m1
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = (hg_r * 8 + nt) * 4
                    acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
                    acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1
                if cutlass.const_expr(hg_r == 0):
                    cute.arch.sync_warp()

            my_nm0 = gmax_frag[0] if hg == Int32(0) else gmax_frag[2]
            my_nm1 = gmax_frag[1] if hg == Int32(0) else gmax_frag[3]
            wr0 = exp2_approx(lmax0 - my_nm0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
            wr1 = exp2_approx(lmax1 - my_nm1) if lmax1 > Float32(-1.0e29) else Float32(0.0)
            dst_p = sm_p_addr + hg * Int32(1024) + slab_p * Int32(512) + lane * Int32(16) + sub_p * Int32(8)
            if cutlass.const_expr(self.pv_f16):
                st_shared_u32(dst_p, pack_f32x2_to_half2(p0 * wr0, p1 * wr0))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_half2(p2 * wr1, p3 * wr1))
            else:
                st_shared_u32(dst_p, pack_f32x2_to_bfloat2(p0 * wr0, p1 * wr0))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_bfloat2(p2 * wr1, p3 * wr1))
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            if cutlass.const_expr(self.pv_f16):
                self._pv_f16_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)
            else:
                self._pv_imma_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)
        else:
            hg = qk_group
            q_nope_hg = q_nope_addr + hg * Int32(self.q_nope_hg_bytes)
            q_rope_hg = q_rope_addr + hg * Int32(self.q_rope_hg_bytes)
            qk0, qk1, qk2, qk3 = self._qk_f16_latent_1hg(
                kv_buf, cand_row_addr, q_nope_hg,
                a_row, a_half, h_xor, ltid, c0, Float32(1.0), Float32(1.0),
                Int32(0), half_count=2,
            )
            qk0, qk1, qk2, qk3 = qk0 * qs0, qk1 * qs0, qk2 * qs1, qk3 * qs1
            qk0, qk1, qk2, qk3 = self._qk_rope_hg_slice(
                cand_row_addr, q_rope_hg, a_row, a_half, h_xor, ltid, qk0, qk1, qk2, qk3,
                ks_start=Int32(0), ks_count=4,
            )
            valid_mask = ld_shared_u32(tok_mask_base_addr + slot * Int32(4))
            lmax0, lsum0, p0, p1 = qk_mask_and_local_softmax_1row(
                qk0, qk1, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            lmax1, lsum1, p2, p3 = qk_mask_and_local_softmax_1row(
                qk2, qk3, valid_mask, c0, c0 + Int32(1), sm_scale_log2
            )
            if ltid == Int32(0):
                st_shared_v4_f32(
                    reduce_addr + (warp_id * Int32(8) + gid) * Int32(16),
                    lmax0, lsum0, lmax1, lsum1,
                )
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

            for hg_r in cutlass.range_constexpr(2):
                red_row = reduce_addr + ((Int32(hg_r * 4) + ltid) * Int32(8) + gid) * Int32(16)
                m0v, s0v = ld_shared_v2_f32(red_row)
                bmax0 = fmax_f32(m0v, cute.arch.shuffle_sync_bfly(m0v, offset=2))
                bmax0 = fmax_f32(bmax0, cute.arch.shuffle_sync_bfly(bmax0, offset=1))
                w_s0 = (s0v * exp2_approx(m0v - bmax0)) if m0v > Float32(-1.0e29) else Float32(0.0)
                bsum0 = w_s0 + cute.arch.shuffle_sync_bfly(w_s0, offset=2)
                bsum0 = bsum0 + cute.arch.shuffle_sync_bfly(bsum0, offset=1)
                old_m0 = gmax_frag[hg_r * 2 + 0]
                new_m0 = fmax_f32(old_m0, bmax0)
                alpha0 = exp2_approx(old_m0 - new_m0) if old_m0 > Float32(-1.0e29) else Float32(0.0)
                bscale0 = exp2_approx(bmax0 - new_m0) if bmax0 > Float32(-1.0e29) else Float32(0.0)
                gsum_frag[hg_r * 2 + 0] = gsum_frag[hg_r * 2 + 0] * alpha0 + bsum0 * bscale0
                gmax_frag[hg_r * 2 + 0] = new_m0
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = (hg_r * 8 + nt) * 4
                    acc_frag[bi_i + 0] = acc_frag[bi_i + 0] * alpha0
                    acc_frag[bi_i + 1] = acc_frag[bi_i + 1] * alpha0
                cute.arch.sync_warp()

                m1v, s1v = ld_shared_v2_f32(red_row + Int32(8))
                bmax1 = fmax_f32(m1v, cute.arch.shuffle_sync_bfly(m1v, offset=2))
                bmax1 = fmax_f32(bmax1, cute.arch.shuffle_sync_bfly(bmax1, offset=1))
                w_s1 = (s1v * exp2_approx(m1v - bmax1)) if m1v > Float32(-1.0e29) else Float32(0.0)
                bsum1 = w_s1 + cute.arch.shuffle_sync_bfly(w_s1, offset=2)
                bsum1 = bsum1 + cute.arch.shuffle_sync_bfly(bsum1, offset=1)
                old_m1 = gmax_frag[hg_r * 2 + 1]
                new_m1 = fmax_f32(old_m1, bmax1)
                alpha1 = exp2_approx(old_m1 - new_m1) if old_m1 > Float32(-1.0e29) else Float32(0.0)
                bscale1 = exp2_approx(bmax1 - new_m1) if bmax1 > Float32(-1.0e29) else Float32(0.0)
                gsum_frag[hg_r * 2 + 1] = gsum_frag[hg_r * 2 + 1] * alpha1 + bsum1 * bscale1
                gmax_frag[hg_r * 2 + 1] = new_m1
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = (hg_r * 8 + nt) * 4
                    acc_frag[bi_i + 2] = acc_frag[bi_i + 2] * alpha1
                    acc_frag[bi_i + 3] = acc_frag[bi_i + 3] * alpha1
                if cutlass.const_expr(hg_r == 0):
                    cute.arch.sync_warp()

            my_nm0 = gmax_frag[0] if hg == Int32(0) else gmax_frag[2]
            my_nm1 = gmax_frag[1] if hg == Int32(0) else gmax_frag[3]
            wr0 = exp2_approx(lmax0 - my_nm0) if lmax0 > Float32(-1.0e29) else Float32(0.0)
            wr1 = exp2_approx(lmax1 - my_nm1) if lmax1 > Float32(-1.0e29) else Float32(0.0)
            dst_p = sm_p_addr + hg * Int32(1024) + slab_p * Int32(512) + lane * Int32(16) + sub_p * Int32(8)
            if cutlass.const_expr(self.pv_f16):
                st_shared_u32(dst_p, pack_f32x2_to_half2(p0 * wr0, p1 * wr0))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_half2(p2 * wr1, p3 * wr1))
            else:
                st_shared_u32(dst_p, pack_f32x2_to_bfloat2(p0 * wr0, p1 * wr0))
                st_shared_u32(dst_p + Int32(4), pack_f32x2_to_bfloat2(p2 * wr1, p3 * wr1))
            cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            if cutlass.const_expr(self.pv_f16):
                self._pv_f16_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)
            else:
                self._pv_imma_chunk(kv_buf, sm_p_addr, warp_id, lane, acc_frag, n_hg=2)

    @cute.jit
    def _write_final_or_partial(
        self,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        kv_base_addr: Int32,
        eff_splits: Int32,
        w_in_wg: Int32,
        lane: Int32,
        gid: Int32,
        ltid: Int32,
        acc_frag,
        gmax_frag,
        gsum_frag,
    ):
        row64 = Int64(cute.arch.block_idx()[0])
        out_head_base = Int32(cute.arch.block_idx()[1]) * Int32(self.hpb)
        split_idx = Int32(cute.arch.block_idx()[2])
        h_xor0 = gid & Int32(7)
        sm_h0 = kv_base_addr + gid * Int32(1024)
        sm_h1 = kv_base_addr + (gid + Int32(8)) * Int32(1024)
        for hg_i in cutlass.range_constexpr(self.n_hg):
            if cutlass.const_expr(hg_i > 0):
                cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
            gm0 = gmax_frag[hg_i * 2 + 0]
            gm1 = gmax_frag[hg_i * 2 + 1]
            gs0 = gsum_frag[hg_i * 2 + 0]
            gs1 = gsum_frag[hg_i * 2 + 1]
            inv0 = div_full_f32(Float32(1.0), gs0) if gs0 > Float32(0.0) else Float32(0.0)
            inv1 = div_full_f32(Float32(1.0), gs1) if gs1 > Float32(0.0) else Float32(0.0)
            ok0 = (gs0 > Float32(0.0) and gm0 > Float32(-1.0e29))
            ok1 = (gs1 > Float32(0.0) and gm1 > Float32(-1.0e29))
            lse0 = (gm0 + log2_approx(gs0)) if ok0 else Float32(-Float32.inf)
            lse1 = (gm1 + log2_approx(gs1)) if ok1 else Float32(-Float32.inf)
            hg_head_base = out_head_base + Int32(hg_i * 16)
            base_f: cutlass.Constexpr = hg_i * 32

            if cutlass.const_expr(self.max_splits == 1) or eff_splits <= Int32(1):
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = base_f + nt * 4
                    swiz_c = (w_in_wg * Int32(8) + Int32(nt)) ^ h_xor0
                    c_off = swiz_c * Int32(16) + ltid * Int32(4)
                    st_shared_u32(sm_h0 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 0] * inv0, acc_frag[bi_i + 1] * inv0))
                    st_shared_u32(sm_h1 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 2] * inv1, acc_frag[bi_i + 3] * inv1))
                if w_in_wg == Int32(0) and ltid == Int32(0):
                    if cutlass.const_expr(not self.base2_lse):
                        if ok0:
                            lse0 = lse0 * Float32(_LN2)
                        if ok1:
                            lse1 = lse1 * Float32(_LN2)
                    lse_base = get_ptr_as_int64(final_lse, Int64(0)) + (row64 * Int64(self.num_heads) + Int64(hg_head_base)) * Int64(4)
                    st_global_f32(lse_base + Int64(gid * 4), lse0)
                    st_global_f32(lse_base + Int64((gid + Int32(8)) * 4), lse1)
                out_row_base = get_ptr_as_int64(output, Int64(0)) + (row64 * Int64(self.num_heads) + Int64(hg_head_base)) * Int64(512 * 2)
                coalesced_emit_16x512_u16_from_smem(kv_base_addr, out_row_base, Int64(512 * 2), w_in_wg, lane, barrier_id=3)
            else:
                for nt in cutlass.range_constexpr(8):
                    bi_i: cutlass.Constexpr = base_f + nt * 4
                    swiz_c = (w_in_wg * Int32(8) + Int32(nt)) ^ h_xor0
                    c_off = swiz_c * Int32(16) + ltid * Int32(4)
                    st_shared_u32(sm_h0 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 0] * inv0, acc_frag[bi_i + 1] * inv0))
                    st_shared_u32(sm_h1 + c_off, pack_f32x2_to_bfloat2(acc_frag[bi_i + 2] * inv1, acc_frag[bi_i + 3] * inv1))
                part_head_stride = Int64(self.max_splits * 512 * 2)
                part_head0 = (
                    get_ptr_as_int64(partial_output, Int64(0))
                    + ((row64 * Int64(self.num_heads) + Int64(hg_head_base)) * Int64(self.max_splits) + Int64(split_idx))
                    * Int64(512 * 2)
                )
                coalesced_emit_16x512_u16_from_smem(kv_base_addr, part_head0, part_head_stride, w_in_wg, lane, barrier_id=3)
                if w_in_wg == Int32(0) and ltid == Int32(0):
                    pl_base = get_ptr_as_int64(partial_lse, Int64(0))
                    pl_off0 = ((row64 * Int64(self.num_heads) + Int64(hg_head_base + gid)) * Int64(self.max_splits) + Int64(split_idx)) * Int64(4)
                    pl_off1 = ((row64 * Int64(self.num_heads) + Int64(hg_head_base + gid + Int32(8))) * Int64(self.max_splits) + Int64(split_idx)) * Int64(4)
                    st_global_f32(pl_base + pl_off0, lse0)
                    st_global_f32(pl_base + pl_off1, lse1)

    @cute.jit
    def _prefetch_p1_slot(
        self,
        page_table: cute.Tensor,
        io_meta_addr: Int32,
        page_table_width: Int64,
        chunk_offset: Int32,
        lane: Int32,
    ) -> Int32:
        io_req_c = ld_shared_i32(io_meta_addr)
        io_vb_c = ld_shared_i32(io_meta_addr + Int32(4)) if cutlass.const_expr(self.window_size is not None) else Int32(0)
        io_ve_c = ld_shared_i32(io_meta_addr + Int32(8))
        io_co_c = ld_shared_i32(io_meta_addr + Int32(12)) if cutlass.const_expr(self.window_size is not None) else Int32(0)
        io_sf_c = ld_shared_i32(io_meta_addr + Int32(16))
        t_p = io_co_c + (io_sf_c + chunk_offset) * Int32(self.bi) + lane
        return (
            Int32(page_table[Int64(io_req_c) * page_table_width + Int64(t_p)])
            if (t_p >= io_vb_c and t_p < io_ve_c)
            else Int32(-1)
        )

    @cute.jit
    def _issue_chunk_tma(
        self,
        kv_cache: cute.Pointer,
        page_table: cute.Tensor,
        kv_base_addr: Int32,
        tok_mask_base_addr: Int32,
        mbar_base,
        io_meta_addr: Int32,
        page_table_width: Int64,
        kv_stage_bytes: Int32,
        chunk_offset: Int32,
        slot: Int32,
        lane: Int32,
    ):
        io_req = ld_shared_i32(io_meta_addr)
        io_ve = ld_shared_i32(io_meta_addr + Int32(8))
        io_sf = ld_shared_i32(io_meta_addr + Int32(16))
        io_vb = ld_shared_i32(io_meta_addr + Int32(4)) if cutlass.const_expr(self.window_size is not None) else Int32(0)
        io_co = ld_shared_i32(io_meta_addr + Int32(12)) if cutlass.const_expr(self.window_size is not None) else Int32(0)
        io_cbase = Int64(kv_cache.toint())
        io_rtoff = Int64(io_req) * page_table_width
        tok_base = io_co + (io_sf + chunk_offset) * Int32(self.bi)
        dst_kv = kv_base_addr + slot * kv_stage_bytes
        dst_mask = tok_mask_base_addr + slot * Int32(4)
        dst_mbar = mbar_base + slot
        if cutlass.const_expr(self.page_size == 1):
            tok = tok_base + lane
            in_b = (tok >= io_vb and tok < io_ve) if cutlass.const_expr(self.window_size is not None) else (tok >= Int32(0) and tok < io_ve)
            tok_slot = Int32(page_table[io_rtoff + Int64(tok)]) if in_b else Int32(-1)
            _io_gather_i8_mla_chunk_p1(
                io_cbase, tok_slot, dst_kv, dst_mask, dst_mbar, lane,
                record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride,
            )
        else:
            _io_gather_i8_swa_chunk_p64(
                io_cbase, page_table, io_rtoff, dst_kv, dst_mask, dst_mbar,
                tok_base, io_vb, io_ve, lane,
                record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride,
            )

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        sm_scale_log2: Float32,
        page_table_width: Int64,
        batch: Int32,
        eff_splits: Int32,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            eff_cap = Int32(cute.arch.grid_dim()[0]) if cutlass.const_expr(total_rows is None) else total_rows
            eff_qrow = (
                Int32(cute.arch.block_idx()[0])
                if cutlass.const_expr(row_offset is None)
                else (row_offset + Int32(cute.arch.block_idx()[0]))
            )
            eff_live = cute.arch.make_warp_uniform(load_live_rows(eff_cap, live_rows_ptr))
            if eff_qrow >= eff_live:
                _exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        query_row = Int32(cute.arch.block_idx()[0])
        head_tile = Int32(cute.arch.block_idx()[1])
        split = Int32(cute.arch.block_idx()[2])
        row64 = Int64(query_row)
        out_head_base = head_tile * Int32(self.hpb)
        q_head_base = Int32(self.head_begin) + out_head_base
        q_gmem_base = Int64(query.toint()) + (row64 * Int64(self.total_q_heads) + Int64(q_head_base)) * Int64(576 * 2)

        nope_vecs: cutlass.Constexpr = self.n_hg * 4
        q_words = cute.make_rmem_tensor((nope_vecs * 4,), Uint32)
        r_words = cute.make_rmem_tensor((4,), Uint32)

        request, visible_begin, visible_end = _resolve_row_bounds(
            query_row, batch, cache_seqlens, cu_seqlens_q,
            singleton_requests=self.singleton_requests, window_size=self.window_size,
            warp_probe=(self.page_size == 1),
        )
        chunk_origin = Int32(0)
        first_chunk = visible_begin // Int32(self.bi)
        end_chunk = (visible_end + Int32(self.bi - 1)) // Int32(self.bi)
        if cutlass.const_expr(self.window_size is not None):
            chunk_origin = visible_begin
            first_chunk = Int32(0)
            end_chunk = (visible_end - visible_begin + Int32(self.bi - 1)) // Int32(self.bi)
        total_chunks = end_chunk - first_chunk
        if total_chunks < Int32(0):
            total_chunks = Int32(0)

        if total_chunks <= Int32(0):
            if cutlass.const_expr(self.max_splits == 1) or eff_splits <= Int32(1):
                if split == Int32(0):
                    if cutlass.const_expr(self.emit_zero_on_empty):
                        out_base = get_ptr_as_int64(output, Int64(0)) + (row64 * Int64(self.num_heads) + Int64(out_head_base)) * Int64(512 * 2)
                        z = Uint32(0)
                        idx = tid
                        while idx < Int32((self.hpb * 512) // 8):
                            st_global_v4_u32(out_base + Int64(idx) * Int64(16), z, z, z, z)
                            idx = idx + Int32(self.num_threads)
                    if tid < Int32(self.hpb):
                        lse_base = get_ptr_as_int64(final_lse, Int64(0)) + (row64 * Int64(self.num_heads) + Int64(out_head_base + tid)) * Int64(4)
                        st_global_f32(lse_base, Float32(-Float32.inf))
            else:
                if tid < Int32(self.hpb):
                    pl_base = get_ptr_as_int64(partial_lse, Int64(0))
                    pl_off = ((row64 * Int64(self.num_heads) + Int64(out_head_base + tid)) * Int64(self.max_splits) + Int64(split)) * Int64(4)
                    st_global_f32(pl_base + pl_off, Float32(-Float32.inf))
            _exit_thread()

        chunk_off, chunk_count = split_chunk_range(total_chunks, eff_splits, split)
        split_first_chunk = first_chunk + chunk_off
        if chunk_count <= Int32(0):
            if cutlass.const_expr(self.max_splits > 1) and eff_splits > Int32(1):
                if tid < Int32(self.hpb):
                    pl_base = get_ptr_as_int64(partial_lse, Int64(0))
                    pl_off = ((row64 * Int64(self.num_heads) + Int64(out_head_base + tid)) * Int64(self.max_splits) + Int64(split)) * Int64(4)
                    st_global_f32(pl_base + pl_off, Float32(-Float32.inf))
            _exit_thread()

        if warp_id < Int32(8):
            self._load_query_global(q_gmem_base, tid, warp_id, q_words, r_words)

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage())
        kv_base_addr = shared_ptr_to_u32(st.kv.data_ptr())
        qk_part_addr = shared_ptr_to_u32(st.qk_part.data_ptr())
        if cutlass.const_expr(self.use_smem_q):
            red_off: cutlass.Constexpr = self.qk_part_f32_count * 4
            sq_off: cutlass.Constexpr = red_off + self.reduce_f32_count * 4
            qs_off: cutlass.Constexpr = sq_off + self.sum_q_i32_count * 4
            tm_off: cutlass.Constexpr = qs_off + self.q_scale_f32_count * 4
            iom_off: cutlass.Constexpr = tm_off + 16
            reduce_addr = qk_part_addr + Int32(red_off)
            sum_q_addr = qk_part_addr + Int32(sq_off)
            q_scale_addr = qk_part_addr + Int32(qs_off)
            tok_mask_base_addr = qk_part_addr + Int32(tm_off)
            io_meta_addr = qk_part_addr + Int32(iom_off)
            q_nope_addr = shared_ptr_to_u32(st.q_nope.data_ptr())
            qr_off: cutlass.Constexpr = self.q_nope_smem_elems * 2
            smp_off: cutlass.Constexpr = qr_off + self.q_rope_smem_elems * 2
            q_rope_addr = q_nope_addr + Int32(qr_off)
            sm_p_addr = q_nope_addr + Int32(smp_off)
        else:
            red_off: cutlass.Constexpr = self.qk_part_f32_count * 4
            qs_off: cutlass.Constexpr = red_off + self.reduce_f32_count * 4
            tm_off: cutlass.Constexpr = qs_off + self.q_scale_f32_count * 4
            iom_off: cutlass.Constexpr = tm_off + 16
            reduce_addr = qk_part_addr + Int32(red_off)
            q_nope_addr = Int32(0)
            q_rope_addr = Int32(0)
            sm_p_addr = qk_part_addr
            sum_q_addr = qk_part_addr
            q_scale_addr = qk_part_addr + Int32(qs_off)
            tok_mask_base_addr = qk_part_addr + Int32(tm_off)
            io_meta_addr = qk_part_addr + Int32(iom_off)
        mbar_base = st.mbar.data_ptr()
        kv_stage_bytes = Int32(self.bi * self.kv_smem_stride)

        if cutlass.const_expr(self.use_warp8_tma):
            if tid == Int32(0):
                for mb_i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(1))
                    cute.arch.mbarrier_init(mbar_base + Int32(self.stages + mb_i), Int32(1))
                fence_mbarrier_init_release_cluster()
            cute.arch.barrier()

            if warp_id == Int32(self.math_warps):
                cache_base = Int64(kv_cache.toint())
                row_table_offset = Int64(request) * page_table_width
                prod_slot = Int32(0)
                prod_phase = Int32(1)
                if cutlass.const_expr(self.page_size == 1):
                    next_tok = chunk_origin + split_first_chunk * Int32(self.bi) + lane
                    next_slot = Int32(-1)
                    if next_tok >= visible_begin and next_tok < visible_end:
                        next_slot = Int32(page_table[row_table_offset + Int64(next_tok)])
                    for local_chunk in cutlass.range(chunk_count, unroll=1):
                        slot_cur = next_slot
                        nxt_tok = chunk_origin + (split_first_chunk + Int32(local_chunk) + Int32(1)) * Int32(self.bi) + lane
                        if (Int32(local_chunk) + Int32(1)) < chunk_count and nxt_tok >= visible_begin and nxt_tok < visible_end:
                            next_slot = Int32(page_table[row_table_offset + Int64(nxt_tok)])
                        else:
                            next_slot = Int32(-1)
                        cute.arch.mbarrier_wait(mbar_base + Int32(self.stages) + prod_slot, phase=prod_phase)
                        _io_gather_i8_mla_chunk_p1(
                            cache_base, slot_cur,
                            kv_base_addr + prod_slot * kv_stage_bytes,
                            tok_mask_base_addr + prod_slot * Int32(4),
                            mbar_base + prod_slot,
                            lane,
                            record_bytes=self.record_bytes,
                            kv_smem_stride=self.kv_smem_stride,
                        )
                        prod_slot = prod_slot + Int32(1)
                        if prod_slot == Int32(self.stages):
                            prod_slot = Int32(0)
                            prod_phase = prod_phase ^ Int32(1)
                else:
                    for local_chunk in cutlass.range(chunk_count, unroll=1):
                        token_begin = chunk_origin + (split_first_chunk + Int32(local_chunk)) * Int32(self.bi)
                        cute.arch.mbarrier_wait(mbar_base + Int32(self.stages) + prod_slot, phase=prod_phase)
                        _io_gather_i8_swa_chunk_p64(
                            cache_base, page_table, row_table_offset,
                            kv_base_addr + prod_slot * kv_stage_bytes,
                            tok_mask_base_addr + prod_slot * Int32(4),
                            mbar_base + prod_slot,
                            token_begin, visible_begin, visible_end, lane,
                            record_bytes=self.record_bytes,
                            kv_smem_stride=self.kv_smem_stride,
                        )
                        prod_slot = prod_slot + Int32(1)
                        if prod_slot == Int32(self.stages):
                            prod_slot = Int32(0)
                            prod_phase = prod_phase ^ Int32(1)
            else:
                gid = lane >> Int32(2)
                ltid = lane & Int32(3)
                if cutlass.const_expr(self.qk_f16):
                    self._stage_q_f16_smem(
                        q_nope_addr, q_rope_addr, q_scale_addr, tid, q_words, r_words
                    )
                else:
                    self._stage_q_2i8_smem(
                        q_nope_addr, q_rope_addr, q_scale_addr, sum_q_addr, tid, q_words, r_words
                    )
                cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

                qs0, qs1, qs2, qs3 = Float32(1.0), Float32(1.0), Float32(1.0), Float32(1.0)
                if cutlass.const_expr(self.qk_f16):
                    qk_group_q = warp_id >> Int32(2)
                    if cutlass.const_expr(self.qk_kshare):
                        if cutlass.const_expr(live_rows_ptr is None):
                            qs0 = ld_shared_f32(q_scale_addr + gid * Int32(4))
                            qs1 = ld_shared_f32(q_scale_addr + (gid + Int32(8)) * Int32(4))
                            qs2 = ld_shared_f32(q_scale_addr + (Int32(16) + gid) * Int32(4))
                            qs3 = ld_shared_f32(q_scale_addr + (Int32(24) + gid) * Int32(4))
                    else:
                        hg_q = qk_group_q if cutlass.const_expr(self.n_hg == 2) else Int32(0)
                        qs0 = ld_shared_f32(q_scale_addr + (hg_q * Int32(16) + gid) * Int32(4))
                        qs1 = ld_shared_f32(q_scale_addr + (hg_q * Int32(16) + gid + Int32(8)) * Int32(4))

                acc_frag = cute.make_rmem_tensor((self.acc_elems,), Float32)
                for i in cutlass.range_constexpr(self.acc_elems):
                    acc_frag[i] = Float32(0.0)
                gmax_frag = cute.make_rmem_tensor((2 * self.n_hg,), Float32)
                gsum_frag = cute.make_rmem_tensor((2 * self.n_hg,), Float32)
                for i in cutlass.range_constexpr(2 * self.n_hg):
                    gmax_frag[i] = Float32(-1.0e30)
                    gsum_frag[i] = Float32(0.0)

                cons_slot = Int32(0)
                cons_phase = Int32(0)
                for _it in cutlass.range(chunk_count, unroll=1):
                    cute.arch.mbarrier_wait(mbar_base + cons_slot, phase=cons_phase)
                    kv_buf = kv_base_addr + cons_slot * kv_stage_bytes
                    if cutlass.const_expr(self.qk_f16):
                        if cutlass.const_expr(live_rows_ptr is not None and self.qk_kshare):
                            self._compute_chunk_9w_f16(
                                kv_buf, q_nope_addr,
                                q_nope_addr + Int32(self.qr_off),
                                q_nope_addr + Int32(self.smp_off),
                                qk_part_addr,
                                qk_part_addr + Int32(self.red_off),
                                qk_part_addr + Int32(self.tm_off),
                                sm_scale_log2, warp_id, lane, cons_slot,
                                qs0, qs1, qs2, qs3, acc_frag, gmax_frag, gsum_frag,
                                qk_part_addr + Int32(self.qs_off),
                            )
                        else:
                            self._compute_chunk_9w_f16(
                                kv_buf, q_nope_addr, q_rope_addr, sm_p_addr, qk_part_addr,
                                reduce_addr, tok_mask_base_addr, sm_scale_log2, warp_id, lane, cons_slot,
                                qs0, qs1, qs2, qs3, acc_frag, gmax_frag, gsum_frag,
                            )
                    else:
                        self._compute_chunk_9w(
                            kv_buf, q_nope_addr,
                            q_nope_addr + Int32(self.qr_off),
                            qk_part_addr + Int32(self.sq_off),
                            q_nope_addr + Int32(self.smp_off),
                            qk_part_addr,
                            qk_part_addr + Int32(self.red_off),
                            qk_part_addr + Int32(self.tm_off),
                            sm_scale_log2, warp_id, lane, cons_slot,
                            qk_part_addr + Int32(self.qs_off),
                            acc_frag, gmax_frag, gsum_frag,
                        )
                    cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                    if tid == Int32(0):
                        cute.arch.mbarrier_arrive(mbar_base + Int32(self.stages) + cons_slot)
                    cons_slot = cons_slot + Int32(1)
                    if cons_slot == Int32(self.stages):
                        cons_slot = Int32(0)
                        cons_phase = cons_phase ^ Int32(1)
                self._write_final_or_partial(
                    output, final_lse, partial_output, partial_lse,
                    kv_base_addr, eff_splits,
                    warp_id, lane, gid, ltid, acc_frag, gmax_frag, gsum_frag,
                )
        else:
            if tid == Int32(0):
                for mb_i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(mbar_base + Int32(mb_i), Int32(1))
                st_shared_v4_u32(
                    io_meta_addr,
                    request.to(Uint32),
                    visible_begin.to(Uint32),
                    visible_end.to(Uint32),
                    chunk_origin.to(Uint32),
                )
                st_shared_i32(io_meta_addr + Int32(16), split_first_chunk)
                fence_mbarrier_init_release_cluster()
            cute.arch.barrier()

            gid = lane >> Int32(2)
            ltid = lane & Int32(3)
            if cutlass.const_expr(self.n_hg == 1):
                if warp_id == Int32(0):
                    self._issue_chunk_tma(
                        kv_cache, page_table, kv_base_addr, tok_mask_base_addr, mbar_base, io_meta_addr,
                        page_table_width, kv_stage_bytes, Int32(0), Int32(0), lane,
                    )

                a_hi = cute.make_rmem_tensor((16,), Uint32)
                a_lo = cute.make_rmem_tensor((16,), Uint32)
                a_rope = cute.make_rmem_tensor((4,), Uint32)
                sq_frag = cute.make_rmem_tensor((4,), Int32)
                self._stage_q_2i8_h16(
                    kv_base_addr + kv_stage_bytes, qk_part_addr, q_scale_addr, tid, warp_id, lane,
                    q_words, r_words, a_hi, a_lo, a_rope, sq_frag,
                )
                acc_frag = cute.make_rmem_tensor((self.acc_elems,), Float32)
                for i in cutlass.range_constexpr(self.acc_elems):
                    acc_frag[i] = Float32(0.0)
                gmax_frag = cute.make_rmem_tensor((2 * self.n_hg,), Float32)
                gsum_frag = cute.make_rmem_tensor((2 * self.n_hg,), Float32)
                for i in cutlass.range_constexpr(2 * self.n_hg):
                    gmax_frag[i] = Float32(-1.0e30)
                    gsum_frag[i] = Float32(0.0)
                if cutlass.const_expr(self.stages >= 2):
                    if chunk_count > Int32(1) and warp_id == Int32(0):
                        self._issue_chunk_tma(
                            kv_cache, page_table, kv_base_addr, tok_mask_base_addr, mbar_base, io_meta_addr,
                            page_table_width, kv_stage_bytes, Int32(1), Int32(1), lane,
                        )
                cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                pref_slot = Int32(-1)
                for local_chunk in cutlass.range(chunk_count, unroll=1):
                    slot = Int32(local_chunk) & Int32(1)
                    phase = (Int32(local_chunk) >> Int32(1)) & Int32(1)
                    cute.arch.mbarrier_wait(mbar_base + slot, phase=phase)
                    next2 = Int32(local_chunk) + Int32(2)
                    if cutlass.const_expr(self.page_size == 1):
                        if next2 < chunk_count and warp_id == Int32(0):
                            pref_slot = self._prefetch_p1_slot(page_table, io_meta_addr, page_table_width, next2, lane)
                    kv_buf = kv_base_addr + slot * kv_stage_bytes
                    self._compute_chunk_h16(
                        kv_buf, qk_part_addr, reduce_addr, tok_mask_base_addr, q_scale_addr,
                        sm_scale_log2, warp_id, lane, slot,
                        a_hi, a_lo, a_rope, sq_frag,
                        acc_frag, gmax_frag, gsum_frag,
                    )
                    cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                    if next2 < chunk_count and warp_id == Int32(0):
                        if cutlass.const_expr(self.page_size == 1):
                            _io_gather_i8_mla_chunk_p1(
                                Int64(kv_cache.toint()), pref_slot,
                                kv_base_addr + slot * kv_stage_bytes,
                                tok_mask_base_addr + slot * Int32(4),
                                mbar_base + slot, lane,
                                record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride,
                            )
                        else:
                            self._issue_chunk_tma(
                                kv_cache, page_table, kv_base_addr, tok_mask_base_addr, mbar_base, io_meta_addr,
                                page_table_width, kv_stage_bytes, next2, slot, lane,
                            )
                self._write_final_or_partial(
                    output, final_lse, partial_output, partial_lse,
                    kv_base_addr, eff_splits,
                    warp_id, lane, gid, ltid, acc_frag, gmax_frag, gsum_frag,
                )
            else:
                if warp_id == Int32(0):
                    self._issue_chunk_tma(
                        kv_cache, page_table, kv_base_addr, tok_mask_base_addr, mbar_base, io_meta_addr,
                        page_table_width, kv_stage_bytes, Int32(0), Int32(0), lane,
                    )
                pref_slot = Int32(-1)
                if cutlass.const_expr(self.page_size == 1):
                    if chunk_count > Int32(1) and warp_id == Int32(0):
                        pref_slot = self._prefetch_p1_slot(page_table, io_meta_addr, page_table_width, Int32(1), lane)
                acc_frag = cute.make_rmem_tensor((self.acc_elems,), Float32)
                for i in cutlass.range_constexpr(self.acc_elems):
                    acc_frag[i] = Float32(0.0)
                gmax_frag = cute.make_rmem_tensor((2 * self.n_hg,), Float32)
                gsum_frag = cute.make_rmem_tensor((2 * self.n_hg,), Float32)
                for i in cutlass.range_constexpr(2 * self.n_hg):
                    gmax_frag[i] = Float32(-1.0e30)
                    gsum_frag[i] = Float32(0.0)
                if cutlass.const_expr(self.qk_f16):
                    self._stage_q_f16_smem(
                        q_nope_addr, q_rope_addr, q_scale_addr, tid, q_words, r_words
                    )
                    cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                    qs0, qs1, qs2, qs3 = Float32(1.0), Float32(1.0), Float32(1.0), Float32(1.0)
                    qk_group_q = warp_id >> Int32(2)
                    if cutlass.const_expr(self.qk_kshare):
                        qs0 = ld_shared_f32(q_scale_addr + gid * Int32(4))
                        qs1 = ld_shared_f32(q_scale_addr + (gid + Int32(8)) * Int32(4))
                        qs2 = ld_shared_f32(q_scale_addr + (Int32(16) + gid) * Int32(4))
                        qs3 = ld_shared_f32(q_scale_addr + (Int32(24) + gid) * Int32(4))
                    else:
                        qs0 = ld_shared_f32(q_scale_addr + (qk_group_q * Int32(16) + gid) * Int32(4))
                        qs1 = ld_shared_f32(q_scale_addr + (qk_group_q * Int32(16) + gid + Int32(8)) * Int32(4))
                    for local_chunk in cutlass.range(chunk_count, unroll=1):
                        slot = Int32(local_chunk) & Int32(1)
                        phase = (Int32(local_chunk) >> Int32(1)) & Int32(1)
                        next_idx = Int32(local_chunk) + Int32(1)
                        if next_idx < chunk_count and warp_id == Int32(0):
                            next_slot = slot ^ Int32(1)
                            if cutlass.const_expr(self.page_size == 1):
                                _io_gather_i8_mla_chunk_p1(
                                    Int64(kv_cache.toint()), pref_slot,
                                    kv_base_addr + next_slot * kv_stage_bytes,
                                    tok_mask_base_addr + next_slot * Int32(4),
                                    mbar_base + next_slot, lane,
                                    record_bytes=self.record_bytes, kv_smem_stride=self.kv_smem_stride,
                                )
                            else:
                                self._issue_chunk_tma(
                                    kv_cache, page_table, kv_base_addr, tok_mask_base_addr, mbar_base, io_meta_addr,
                                    page_table_width, kv_stage_bytes, next_idx, next_slot, lane,
                                )
                        cute.arch.mbarrier_wait(mbar_base + slot, phase=phase)
                        next2 = Int32(local_chunk) + Int32(2)
                        if cutlass.const_expr(self.page_size == 1):
                            if next2 < chunk_count and warp_id == Int32(0):
                                pref_slot = self._prefetch_p1_slot(page_table, io_meta_addr, page_table_width, next2, lane)
                        kv_buf = kv_base_addr + slot * kv_stage_bytes
                        self._compute_chunk_9w_f16(
                            kv_buf, q_nope_addr, q_rope_addr, sm_p_addr, qk_part_addr,
                            reduce_addr, tok_mask_base_addr, sm_scale_log2, warp_id, lane, slot,
                            qs0, qs1, qs2, qs3, acc_frag, gmax_frag, gsum_frag,
                        )
                        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                else:
                    self._stage_q_2i8_smem(
                        q_nope_addr, q_rope_addr, q_scale_addr, sum_q_addr, tid, q_words, r_words
                    )
                    cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                    qk_group = warp_id >> Int32(2)
                    grp_own = qk_group * Int32(4) + ltid
                    sum_q = cute.make_rmem_tensor((4,), Int32)
                    sum_q[0] = ld_shared_i32(sum_q_addr + (gid * Int32(8) + grp_own) * Int32(4))
                    sum_q[1] = ld_shared_i32(sum_q_addr + ((gid + Int32(8)) * Int32(8) + grp_own) * Int32(4))
                    sum_q[2] = ld_shared_i32(sum_q_addr + ((Int32(16) + gid) * Int32(8) + grp_own) * Int32(4))
                    sum_q[3] = ld_shared_i32(sum_q_addr + ((Int32(24) + gid) * Int32(8) + grp_own) * Int32(4))
                    qs_hg0_0 = ld_shared_f32(q_scale_addr + gid * Int32(4))
                    qs_hg0_1 = ld_shared_f32(q_scale_addr + (gid + Int32(8)) * Int32(4))
                    qs_hg1_0 = ld_shared_f32(q_scale_addr + (Int32(16) + gid) * Int32(4))
                    qs_hg1_1 = ld_shared_f32(q_scale_addr + (Int32(24) + gid) * Int32(4))
                    cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

                    for local_chunk in cutlass.range(chunk_count, unroll=1):
                        slot = Int32(local_chunk) & Int32(1)
                        phase = (Int32(local_chunk) >> Int32(1)) & Int32(1)
                        next_idx = Int32(local_chunk) + Int32(1)
                        if next_idx < chunk_count and warp_id == Int32(0):
                            next_slot = slot ^ Int32(1)
                            self._issue_chunk_tma(
                                kv_cache, page_table, kv_base_addr, tok_mask_base_addr, mbar_base, io_meta_addr,
                                page_table_width, kv_stage_bytes, next_idx, next_slot, lane,
                            )
                        cute.arch.mbarrier_wait(mbar_base + slot, phase=phase)
                        kv_buf = kv_base_addr + slot * kv_stage_bytes
                        self._compute_chunk_h32(
                            kv_buf, q_nope_addr, q_rope_addr, sm_p_addr, qk_part_addr,
                            reduce_addr, tok_mask_base_addr, sm_scale_log2, warp_id, lane, slot,
                            sum_q, qs_hg0_0, qs_hg0_1, qs_hg1_0, qs_hg1_1,
                            acc_frag, gmax_frag, gsum_frag,
                        )
                        cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                self._write_final_or_partial(
                    output, final_lse, partial_output, partial_lse,
                    kv_base_addr, eff_splits,
                    warp_id, lane, gid, ltid, acc_frag, gmax_frag, gsum_frag,
                )


class _Hy4I8MergeKernel:
    """Zero-SMEM, barrier-free 4-warp-per-head BF16 partial merge kernel for Hy4 i8/i8:i8."""

    def __init__(self, heads: int, max_splits: int, value_dim: int = 512, *, base2_lse: bool = False):
        self.heads = int(heads)
        self.max_splits = int(max_splits)
        self.value_dim = int(value_dim)
        self.base2_lse = bool(base2_lse)
        if not 1 <= self.max_splits <= 32:
            raise ValueError(f"_Hy4I8MergeKernel expects 1 <= max_splits <= 32, got {self.max_splits}")
        if self.value_dim != 512:
            raise ValueError(f"_Hy4I8MergeKernel expects value_dim=512, got {self.value_dim}")

    @cute.jit
    def _launch(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        rows: Int32,
        active_splits: Int32,
        stream: cuda.CUstream,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(partial_output, partial_lse, output, final_lse, active_splits).launch(
                    grid=(rows, self.heads, 1), block=(128, 1, 1), stream=stream
                )
            else:
                tot = rows if cutlass.const_expr(total_rows is None) else total_rows
                if cutlass.const_expr(row_offset is None):
                    self.kernel(
                        partial_output, partial_lse, output, final_lse, active_splits, tot, None, live_rows_ptr
                    ).launch(grid=(rows, self.heads, 1), block=(128, 1, 1), stream=stream)
                else:
                    self.kernel(
                        partial_output, partial_lse, output, final_lse, active_splits, tot, row_offset, live_rows_ptr
                    ).launch(grid=(rows, self.heads, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        rows: Int32,
        active_splits: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(partial_output, partial_lse, output, final_lse, rows, active_splits, stream)

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        active_splits: Int32,
        total_rows: Int32 | None = None,
        row_offset: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            eff_q = (
                Int32(cute.arch.block_idx()[0])
                if cutlass.const_expr(row_offset is None)
                else (row_offset + Int32(cute.arch.block_idx()[0]))
            )
            if eff_q >= load_live_rows(total_rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        query = Int32(cute.arch.block_idx()[0])
        head = Int32(cute.arch.block_idx()[1])
        row64 = Int64(query)

        pl_base = (
            get_ptr_as_int64(partial_lse, Int64(0))
            + (row64 * Int64(self.heads) + Int64(head)) * Int64(self.max_splits) * Int64(4)
        )
        pl_s = Float32(-Float32.inf)
        if lane < active_splits:
            pl_s = u32_as_f32(ld_global_nc_u32(pl_base + Int64(lane) * Int64(4)))

        is_active = Int32(1) if (lane < active_splits and pl_s > Float32(-1.0e29)) else Int32(0)
        m_lane = pl_s if is_active != Int32(0) else Float32(-1.0e30)
        merged_max = m_lane
        for shift in cutlass.range_constexpr(5):
            merged_max = fmax_f32(merged_max, Float32(cute.arch.shuffle_sync_bfly(merged_max, offset=1 << shift)))

        w_lane = (
            exp2_approx(m_lane - merged_max)
            if (is_active != Int32(0) and merged_max > Float32(-1.0e29))
            else Float32(0.0)
        )
        merged_sum = w_lane
        for shift in cutlass.range_constexpr(5):
            merged_sum = merged_sum + Float32(cute.arch.shuffle_sync_bfly(merged_sum, offset=1 << shift))

        has_valid = (merged_sum > Float32(0.0) and merged_max > Float32(-1.0e29))
        inv = div_full_f32(Float32(1.0), merged_sum) if has_valid else Float32(0.0)
        if tid == Int32(0):
            lse_val = (merged_max + log2_approx(merged_sum)) if has_valid else Float32(-Float32.inf)
            if cutlass.const_expr(not self.base2_lse):
                if has_valid:
                    lse_val = lse_val * Float32(_LN2)
            lse_ptr = get_ptr_as_int64(final_lse, Int64(0)) + (row64 * Int64(self.heads) + Int64(head)) * Int64(4)
            st_global_f32(lse_ptr, lse_val)

        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        acc2 = Float32(0.0)
        acc3 = Float32(0.0)

        if has_valid:
            row_head_base = (
                get_ptr_as_int64(partial_output, Int64(0))
                + (row64 * Int64(self.heads) + Int64(head)) * Int64(self.max_splits * 512 * 2)
            )
            split_stride = Int64(512 * 2)
            d_base = row_head_base + Int64(tid * 8)
            is_nz = Int32(1) if (lane < active_splits and w_lane > Float32(0.0)) else Int32(0)
            rem = ballot_sync(is_nz)
            while (rem & (rem - Uint32(1))) != Uint32(0):
                s0 = ctz_u32(rem)
                rem0 = rem & (rem - Uint32(1))
                s1 = ctz_u32(rem0)
                rem1 = rem0 & (rem0 - Uint32(1))
                if (rem1 & (rem1 - Uint32(1))) != Uint32(0):
                    s2 = ctz_u32(rem1)
                    rem2 = rem1 & (rem1 - Uint32(1))
                    s3 = ctz_u32(rem2)
                    rem = rem2 & (rem2 - Uint32(1))
                    w0 = shfl_idx_f32(w_lane, s0)
                    w1 = shfl_idx_f32(w_lane, s1)
                    w2 = shfl_idx_f32(w_lane, s2)
                    w3 = shfl_idx_f32(w_lane, s3)
                    u0_0, u0_1 = ld_global_nc_v2_u32(d_base + Int64(s0) * split_stride)
                    u1_0, u1_1 = ld_global_nc_v2_u32(d_base + Int64(s1) * split_stride)
                    u2_0, u2_1 = ld_global_nc_v2_u32(d_base + Int64(s2) * split_stride)
                    u3_0, u3_1 = ld_global_nc_v2_u32(d_base + Int64(s3) * split_stride)
                    a0, a1 = _bf16_lo(u0_0) * w0, _bf16_hi(u0_0) * w0
                    a2, a3 = _bf16_lo(u0_1) * w0, _bf16_hi(u0_1) * w0
                    b0, b1 = _bf16_lo(u1_0) * w1, _bf16_hi(u1_0) * w1
                    b2, b3 = _bf16_lo(u1_1) * w1, _bf16_hi(u1_1) * w1
                    c0, c1 = _bf16_lo(u2_0) * w2, _bf16_hi(u2_0) * w2
                    c2, c3 = _bf16_lo(u2_1) * w2, _bf16_hi(u2_1) * w2
                    d0, d1 = _bf16_lo(u3_0) * w3, _bf16_hi(u3_0) * w3
                    d2, d3 = _bf16_lo(u3_1) * w3, _bf16_hi(u3_1) * w3
                    acc0 = acc0 + ((a0 + b0) + (c0 + d0))
                    acc1 = acc1 + ((a1 + b1) + (c1 + d1))
                    acc2 = acc2 + ((a2 + b2) + (c2 + d2))
                    acc3 = acc3 + ((a3 + b3) + (c3 + d3))
                else:
                    rem = rem1
                    w0 = shfl_idx_f32(w_lane, s0)
                    w1 = shfl_idx_f32(w_lane, s1)
                    u0_0, u0_1 = ld_global_nc_v2_u32(d_base + Int64(s0) * split_stride)
                    u1_0, u1_1 = ld_global_nc_v2_u32(d_base + Int64(s1) * split_stride)
                    a0, a1 = _bf16_lo(u0_0) * w0, _bf16_hi(u0_0) * w0
                    a2, a3 = _bf16_lo(u0_1) * w0, _bf16_hi(u0_1) * w0
                    b0, b1 = _bf16_lo(u1_0) * w1, _bf16_hi(u1_0) * w1
                    b2, b3 = _bf16_lo(u1_1) * w1, _bf16_hi(u1_1) * w1
                    acc0 = (acc0 + a0) + b0
                    acc1 = (acc1 + a1) + b1
                    acc2 = (acc2 + a2) + b2
                    acc3 = (acc3 + a3) + b3
            if rem != Uint32(0):
                s0 = ctz_u32(rem)
                w0 = shfl_idx_f32(w_lane, s0)
                u0_0, u0_1 = ld_global_nc_v2_u32(d_base + Int64(s0) * split_stride)
                a0, a1 = _bf16_lo(u0_0) * w0, _bf16_hi(u0_0) * w0
                a2, a3 = _bf16_lo(u0_1) * w0, _bf16_hi(u0_1) * w0
                acc0 = acc0 + a0
                acc1 = acc1 + a1
                acc2 = acc2 + a2
                acc3 = acc3 + a3

        out_base = (
            get_ptr_as_int64(output, Int64(0))
            + (row64 * Int64(self.heads) + Int64(head)) * Int64(512 * 2)
            + Int64(tid * 8)
        )
        st_global_v2_u32(
            out_base,
            pack_f32x2_to_bfloat2(acc0 * inv, acc1 * inv),
            pack_f32x2_to_bfloat2(acc2 * inv, acc3 * inv),
        )


class _Hy4Attention:
    def __init__(
        self,
        g: Hy4MlaGeometry,
        rows: int,
        max_context: int,
        mode: str,
        *,
        page_size: int,
        pv_f16: bool | None = None,
        i8_force_h32: bool | None = None,
        use_warp8_tma: bool | None = None,
        qk_f16: bool | None = None,
        qk_kshare: bool | None = None,
        stages_override: int | None = None,
        reg_q: bool | None = None,
        max_swa_splits: int | None = None,
        live_rows: bool = False,
        bms_paged: bool | None = None,
    ):
        self.g = g
        self.page_size = int(page_size)
        self.max_context = int(max_context)
        self.bms_paged = g.is_bms if bms_paged is None else bool(bms_paged)
        if self.bms_paged and not g.is_bms:
            raise ValueError(f"bms_paged=True requires BMS kv_cache (i4m / i4m:i8), got {g.kv_cache!r}")
        self.layout = hy4_attention_layout(g, rows, max_context=max_context, mode=mode)
        self.splits = self.layout["num_splits"]
        self.use_fast_fp8 = g.kv_layout.content_fmt in ("fp8", "i8", "i4", "i4m") and _use_fast_mla(g)
        self.use_swa_i8_prefill = (
            self.use_fast_fp8
            and self.page_size == 64
            and self.splits == 1
            and g.kv_layout.content_fmt == "i8"
            and not live_rows
        )
        self.use_i8_decode_fast = (
            self.use_fast_fp8
            and not self.use_swa_i8_prefill
            and g.kv_layout.content_fmt == "i8"
        )
        default_h32 = (self.page_size == 1 and g.heads >= 32 and g.heads % 32 == 0)
        want_h32 = default_h32 if i8_force_h32 is None else bool(i8_force_h32)
        if use_warp8_tma is not None:
            self.i8_use_warp8 = bool(use_warp8_tma)
        else:
            self.i8_use_warp8 = (self.page_size == 1)
        self.i8_reg_q = (
            (not self.i8_use_warp8 and not want_h32)
            if reg_q is None
            else (bool(reg_q) and not want_h32)
        )
        self.i8_pv_f16 = (not self.i8_reg_q) if pv_f16 is None else bool(pv_f16)
        self.i8_qk_f16 = False if self.i8_reg_q else (self.i8_use_warp8 if qk_f16 is None else bool(qk_f16))
        self.i8_qk_kshare = (want_h32 if qk_kshare is None else bool(qk_kshare)) and not self.i8_reg_q
        self.i8_stages_override = stages_override
        self.max_swa_splits = 4 if max_swa_splits is None else int(max_swa_splits)
        if self.use_swa_i8_prefill:
            self.swa_i8_prefill = DenseMlaIntPrefillKernel(
                num_heads=g.heads,
                kv_layout=g.kv_layout,
                page_size=self.page_size,
                window_size=g.window_size,
                use_f16_i8=True,
                coalesced_epilogue=True,
                min_blocks=1,
            )
            self.fwd_h16 = None
            self.fwd_h32 = None
            self.merge = None
        elif self.use_i8_decode_fast:
            self.i8_has_h32 = want_h32 and (self.page_size == 1 and g.heads >= 32 and g.heads % 32 == 0) and not self.i8_reg_q
            self.i8_has_h16 = not self.i8_has_h32
            self.i8_fwd_h16 = (
                _Hy4I8MlaForward(
                    total_q_heads=g.heads,
                    head_begin=0,
                    num_heads=g.heads,
                    hpb=16,
                    bi=32,
                    page_size=self.page_size,
                    window_size=g.window_size,
                    max_splits=self.splits,
                    kv_layout=g.kv_layout,
                    base2_lse=False,
                    emit_zero_on_empty=True,
                    pv_f16=self.i8_pv_f16,
                    use_warp8_tma=self.i8_use_warp8,
                    qk_f16=self.i8_qk_f16,
                    stages_override=self.i8_stages_override,
                    reg_q=self.i8_reg_q,
                )
                if self.i8_has_h16
                else None
            )
            self.i8_fwd_h32 = (
                _Hy4I8MlaForward(
                    total_q_heads=g.heads,
                    head_begin=0,
                    num_heads=g.heads,
                    hpb=32,
                    bi=32,
                    page_size=self.page_size,
                    window_size=g.window_size,
                    max_splits=self.splits,
                    kv_layout=g.kv_layout,
                    base2_lse=False,
                    emit_zero_on_empty=True,
                    pv_f16=self.i8_pv_f16,
                    use_warp8_tma=self.i8_use_warp8,
                    qk_f16=self.i8_qk_f16,
                    qk_kshare=self.i8_qk_kshare,
                    stages_override=self.i8_stages_override,
                    reg_q=False,
                )
                if self.i8_has_h32
                else None
            )
            self.i8_merge = (
                _Hy4I8MergeKernel(heads=g.heads, max_splits=self.splits, value_dim=512, base2_lse=False)
                if self.splits > 1
                else None
            )
            self.fwd_h16 = None
            self.fwd_h32 = None
            self.merge = None
        elif self.use_fast_fp8:
            self.has_h32 = (g.heads >= 32 and g.heads % 32 == 0)
            self.fwd_h16 = (
                _Hy4Fp8MlaForward(
                    num_heads=g.heads, hpb=16, bi=32, page_size=self.page_size,
                    window_size=g.window_size, max_splits=self.splits,
                    kv_layout=g.kv_layout, bms_paged=self.bms_paged,
                )
                if (not self.has_h32 or (self.page_size != 1 and self.splits > 1)) else None
            )
            self.fwd_h32 = (
                _Hy4Fp8MlaForward(
                    num_heads=g.heads, hpb=32, bi=32, page_size=self.page_size,
                    window_size=g.window_size, max_splits=self.splits,
                    kv_layout=g.kv_layout, bms_paged=self.bms_paged,
                )
                if self.has_h32 else None
            )
            self.merge = _Hy4MergeKernel(num_splits=self.splits, value_dim=512) if self.splits > 1 else None
        else:
            self.smem = hy4_dense_mla_layout(g, rows, mode=mode)
            forward_cls = _LiveDenseMlaForwardKernel if live_rows else DenseMlaForwardKernel
            merge_cls = _LiveDenseMlaMergeKernel if live_rows else DenseMlaMergeKernel
            self.forward = forward_cls(
                layout=self.smem,
                page_size=self.page_size,
                num_heads=g.heads,
                num_splits=self.splits,
                chunks_per_split=self.layout["chunks_per_split"],
                query_tile=self.smem.query_tile,
                fp8=False,
                qk_dim=576,
                value_dim=512,
                window_size=g.window_size,
                noncausal_block=False,
                ds_mla_record=g.kv_cache == "fp8",
                kv_record_layout=g.kv_layout if g.is_int_kv else None,
                dynamic_split_chunks=True,
                singleton_requests=(self.page_size == 1),
            )
            self.merge = merge_cls(num_splits=self.splits, value_dim=512) if self.splits > 1 else None

    @cute.jit
    def _launch(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        batch: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        g = self.g
        table = cute.make_tensor(page_table, cute.make_layout((Int64(batch) * page_table_width,)))
        lengths = cute.make_tensor(cache_seqlens, cute.make_layout((batch,)))
        cu = cute.make_tensor(cu_seqlens_q, cute.make_layout((batch + Int32(1),)))
        out = cute.make_tensor(attn, cute.make_layout((rows, g.heads, 512), stride=(g.heads * 512, 512, 1)))
        lse_out = cute.make_tensor(lse, cute.make_layout((rows, g.heads), stride=(g.heads, 1)))
        if cutlass.const_expr(self.splits > 1):
            po = cute.make_tensor(
                cute.recast_ptr(scratch, dtype=BFloat16),
                cute.make_layout(
                    (rows, g.heads, self.splits, 512),
                    stride=(g.heads * self.splits * 512, self.splits * 512, 512, 1),
                ),
            )
            pl_ptr = cute.make_ptr(
                Float32,
                Int64(scratch.toint()) + _offset(Int64(rows) * Int64(g.heads * self.splits * 512 * 2)),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            pl = cute.make_tensor(
                pl_ptr,
                cute.make_layout((rows, g.heads, self.splits), stride=(g.heads * self.splits, self.splits, 1)),
            )
        else:
            po, pl = out, lse_out
        scale_log2 = Float32(g.softmax_scale * math.log2(math.e))

        if cutlass.const_expr(self.use_swa_i8_prefill):
            if rows > Int32(0):
                q = cute.make_tensor(cute.recast_ptr(query, dtype=Uint8), cute.make_layout((1,)))
                kv = cute.make_tensor(cute.recast_ptr(kv_cache, dtype=Uint8), cute.make_layout((1,)))
                self.swa_i8_prefill(
                    q, kv, table, lengths, cu, out, lse_out,
                    scale_log2, Int64(g.heads * 576 * 2),
                    Int64(self.page_size * g.record_bytes), page_table_width,
                    rows, batch, stream,
                )
        elif cutlass.const_expr(self.use_i8_decode_fast):
            if rows > Int32(0):
                max_i8_splits: cutlass.Constexpr = (
                    min(self.max_swa_splits, self.splits) if (self.page_size == 64 and self.splits >= 4) else self.splits
                )
                eff = active_splits
                if eff > Int32(max_i8_splits):
                    eff = Int32(max_i8_splits)
                if eff < Int32(1):
                    eff = Int32(1)
                if cutlass.const_expr(self.i8_has_h32):
                    self.i8_fwd_h32._launch(
                        query, kv_cache, table, lengths, cu, out, lse_out, po, pl,
                        scale_log2, page_table_width, rows, batch, eff, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
                else:
                    self.i8_fwd_h16._launch(
                        query, kv_cache, table, lengths, cu, out, lse_out, po, pl,
                        scale_log2, page_table_width, rows, batch, eff, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
                if cutlass.const_expr(self.splits > 1):
                    if eff > Int32(1):
                        self.i8_merge._launch(
                            po, pl, out, lse_out, rows, eff, stream,
                            live_rows_ptr=live_rows_ptr,
                        )
        elif cutlass.const_expr(self.use_fast_fp8):
            if rows > Int32(0):
                if cutlass.const_expr(self.page_size == 1):
                    # DSA selected-token gather: one row- and SM-count-invariant kernel
                    # and split count across all decode/verify widths (rows 1..64).
                    # Honors active_splits (16 in decode/verify, 1 in prefill).
                    eff = active_splits
                    if eff > Int32(self.splits):
                        eff = Int32(self.splits)
                    if eff < Int32(1):
                        eff = Int32(1)
                    if cutlass.const_expr(self.has_h32):
                        self.fwd_h32._launch(
                            query, kv_cache, table, lengths, cu, out, lse_out, po, pl,
                            scale_log2, page_table_width, rows, batch, eff, stream,
                            live_rows_ptr=live_rows_ptr,
                        )
                    else:
                        self.fwd_h16._launch(
                            query, kv_cache, table, lengths, cu, out, lse_out, po, pl,
                            scale_log2, page_table_width, rows, batch, eff, stream,
                            live_rows_ptr=live_rows_ptr,
                        )
                    if cutlass.const_expr(self.splits > 1):
                        if eff > Int32(1):
                            self.merge._launch(po, pl, out, lse_out, eff, stream, live_rows_ptr=live_rows_ptr)
                else:
                    # SWA-512 (page_size=64): decode (splits>1) or extend (splits=1).
                    if cutlass.const_expr(self.splits > 1):
                        # swa_decode: one fixed split-K (4) across every decode/verify width
                        # (rows 1..64) so decode and verify share one reduction order.
                        max_swa_splits: cutlass.Constexpr = 4 if self.splits >= 4 else self.splits
                        eff = active_splits
                        if eff > Int32(max_swa_splits):
                            eff = Int32(max_swa_splits)
                        if eff < Int32(1):
                            eff = Int32(1)
                        self.fwd_h16._launch(
                            query, kv_cache, table, lengths, cu, out, lse_out, po, pl,
                            scale_log2, page_table_width, rows, batch, eff, stream,
                            live_rows_ptr=live_rows_ptr,
                        )
                        if eff > Int32(1):
                            self.merge._launch(po, pl, out, lse_out, eff, stream, live_rows_ptr=live_rows_ptr)
                    else:
                        # SWA extend uses one static reduction order for every batch
                        # width. Selecting on live rows changes QK accumulation
                        # (h16 split-K versus h32 unsplit) for identical requests.
                        if cutlass.const_expr(self.has_h32):
                            self.fwd_h32._launch(
                                query, kv_cache, table, lengths, cu, out, lse_out, po, pl,
                                scale_log2, page_table_width, rows, batch, Int32(1), stream,
                                live_rows_ptr=live_rows_ptr,
                            )
                        else:
                            self.fwd_h16._launch(
                                query, kv_cache, table, lengths, cu, out, lse_out, po, pl,
                                scale_log2, page_table_width, rows, batch, Int32(1), stream,
                                live_rows_ptr=live_rows_ptr,
                            )
        else:
            q = cute.make_tensor(cute.recast_ptr(query, dtype=Uint8), cute.make_layout((1,)))
            kv = cute.make_tensor(cute.recast_ptr(kv_cache, dtype=Uint8), cute.make_layout((1,)))
            if cutlass.const_expr(live_rows_ptr is None):
                self.forward(
                    q, kv, table, lengths, cu, out, lse_out, po, pl, lse_out, lse_out,
                    scale_log2, Int64(g.heads * 576 * 2), Int64(576 * 2),
                    Int64(self.page_size * g.record_bytes), Int64(g.record_bytes),
                    page_table_width, rows, batch, active_splits, stream,
                )
                if cutlass.const_expr(self.splits > 1):
                    if active_splits > Int32(1):
                        self.merge(po, pl, out, lse_out, active_splits, stream)
            else:
                if rows > Int32(0):
                    self.forward(
                        q, kv, table, lengths, cu, out, lse_out, po, pl, lse_out, lse_out,
                        scale_log2, Int64(g.heads * 576 * 2), Int64(576 * 2),
                        Int64(self.page_size * g.record_bytes), Int64(g.record_bytes),
                        page_table_width, rows, batch, active_splits,
                        rows, Int32(0), live_rows_ptr, stream,
                    )
                    if cutlass.const_expr(self.splits > 1):
                        if active_splits > Int32(1):
                            self.merge(
                                po, pl, out, lse_out, active_splits,
                                rows, Int32(0), live_rows_ptr, stream,
                            )

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        batch: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse, scratch,
            rows, batch, page_table_width, active_splits, stream,
        )


class _Hy4RankNormPackLive:
    def __init__(self, inner: _Hy4RankNormPack):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        kv_cache: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache,
            rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _Hy4QAbsorbLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(q_raw, w_uk, positions, inv_freq, query, rows, stream, live_rows_ptr=live_rows_ptr)


class _Hy4SinkGateUvLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        lse: cute.Pointer,
        sink: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(attn, w_uv, gate, lse, sink, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _Hy4GateUvLive:
    def __init__(self, inner: _Hy4GateUv):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(attn, w_uv, gate, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _Hy4DsaPartialChunksLive:
    def __init__(self, inner: _Hy4DsaPartialChunks):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse, scratch,
            rows, page_table_width, active_splits, stream, live_rows_ptr=live_rows_ptr,
        )


class _Hy4AttentionLive:
    def __init__(self, inner: _Hy4Attention):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        batch: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse, scratch,
            rows, batch, page_table_width, active_splits, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_hy4_mla_rank_norm_pack_aot(
    g: Hy4MlaGeometry,
    *,
    live_rows: bool = False,
    name: str | None = None,
):
    _check_live_rows(live_rows)
    is_bf16 = g.kv_cache == "bf16"
    kv_shape = (
        "[pages,64,576]"
        if is_bf16
        else (f"[draft_tokens,{g.record_bytes}]" if g.is_bms else f"[pages,64,{g.record_bytes}]")
    )
    operands = with_live_rows(
        (
            Operand("q_a", torch.bfloat16, f"[rows,{g.q_lora_rank}]"),
            Operand("kv_a", torch.bfloat16, "[rows,576]"),
            Operand("q_norm", torch.bfloat16, f"[{g.q_lora_rank}]"),
            Operand("kv_norm", torch.bfloat16, "[512]"),
            Operand("slots", torch.int64, "[rows]", align=8),
            Operand("positions", torch.int64, "[rows,3]", align=8, note="M-RoPE (T,H,W) rotary positions"),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            Operand("q_resid", torch.bfloat16, f"[rows,{g.q_lora_rank}]", "out"),
            Operand(
                "kv_cache",
                torch.bfloat16 if is_bf16 else torch.uint8,
                kv_shape,
                "inout",
            ),
        ),
        live_rows,
    )
    key = (
        (g.kv_cache, g.norm_eps, "rank_norm_pack", g.mrope_section)
        if g.q_lora_rank == 1024
        else (g.q_lora_rank, g.kv_cache, g.norm_eps, "rank_norm_pack", g.mrope_section)
    ) + (("live_rows",) if live_rows else ())
    geometry = {
        "kv_cache": g.kv_cache,
        "norm_eps": g.norm_eps,
        "record_bytes": g.record_bytes,
        "mrope_section": list(g.mrope_section),
        **({"q_lora_rank": g.q_lora_rank} if g.q_lora_rank != 1024 else {}),
        **({"live_rows": True} if live_rows else {}),
    }
    if g.is_bms:
        geometry.update(g.bms_manifest_geometry(mode="draft_pack"))
    inner = _Hy4RankNormPack(g)
    launch = _Hy4RankNormPackLive(inner) if live_rows else inner
    return compile_program(
        launch,
        name=f"hy4_mla_rank_norm_pack_{g.kv_cache_tag}" if name is None else name,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=key,
        geometry=geometry,
        doc=__doc__,
    )


def compile_hy4_mla_bms_latent_aot(
    g: Hy4MlaGeometry,
    *,
    live_rows: bool = False,
    name: str = "hy4_mla_bms_latent",
):
    """Compile Hy4 / Hy4-flash BF16 latent+RoPE BMS pre-pass feeding ``{prefix}_mla_bms_open_write_*``."""
    _check_live_rows(live_rows)
    if g.window_size is not None:
        raise ValueError("Hy4-flash SWA-512 rings do not support BMS latent pre-pass (RFC #402 C2)")
    operands = with_live_rows(
        (
            Operand("q_a", torch.bfloat16, f"[rows,{g.q_lora_rank}]"),
            Operand("kv_a", torch.bfloat16, "[rows,576]"),
            Operand("q_norm", torch.bfloat16, f"[{g.q_lora_rank}]"),
            Operand("kv_norm", torch.bfloat16, "[512]"),
            Operand("positions", torch.int64, "[rows,3]", align=8, note="M-RoPE (T,H,W) rotary positions"),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            Operand("q_resid", torch.bfloat16, f"[rows,{g.q_lora_rank}]", "out"),
            Operand("latent", torch.bfloat16, "[rows,512]", "out"),
            Operand("rope", torch.bfloat16, "[rows,64]", "out"),
        ),
        live_rows,
    )
    inner = _Hy4BmsLatent(g)
    launch = _Hy4BmsLatentLive(inner) if live_rows else inner
    return compile_program(
        launch,
        name=name,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=(g.q_lora_rank, g.norm_eps, g.mrope_section, "bms_latent") + (("live_rows",) if live_rows else ()),
        geometry={
            "q_lora_rank": g.q_lora_rank,
            "kv_lora_rank": 512,
            "qk_rope_dim": 64,
            "norm_eps": g.norm_eps,
            "mrope_section": list(g.mrope_section),
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "page_rows": KV_BMS_SEAL_ROWS,
            "mode": "latent_prepass",
            **({"live_rows": True} if live_rows else {}),
        },
        doc=compile_hy4_mla_bms_latent_aot.__doc__,
    )


def compile_hy4_mla_q_absorb_aot(g: Hy4MlaGeometry, *, live_rows: bool = False):
    _check_live_rows(live_rows)
    operands = with_live_rows(
        (
            Operand("q_raw", torch.bfloat16, f"[rows,{g.heads},256]"),
            Operand("w_uk", torch.bfloat16, f"[{g.heads},512,192]"),
            Operand("positions", torch.int64, "[rows,3]", align=8, note="M-RoPE (T,H,W) rotary positions"),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            Operand("query", torch.bfloat16, f"[rows,{g.heads},576]", "out"),
        ),
        live_rows,
    )
    fast = _use_fast_mla(g)
    key = (g.heads, "q_absorb", g.mrope_section, fast) + (("live_rows",) if live_rows else ())
    inner = _Hy4Tp1QAbsorb(g) if fast else _Hy4QAbsorb(g)
    launch = _Hy4QAbsorbLive(inner) if live_rows else inner
    return compile_program(
        launch,
        name=f"hy4_mla_q_absorb_h{g.heads}",
        operands=operands,
        scalars=(Scalar("rows"),),
        key=key,
        geometry={
            "heads": g.heads,
            "qk_nope_dim": 192,
            "qk_rope_dim": 64,
            "mrope_section": list(g.mrope_section),
            **({"live_rows": True} if live_rows else {}),
        },
        doc=__doc__,
    )


def compile_hy4_mla_sink_gate_uv_aot(g: Hy4MlaGeometry, *, live_rows: bool = False):
    _check_live_rows(live_rows)
    operands = with_live_rows(
        (
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
            Operand("w_uv", torch.bfloat16, f"[{g.heads},256,512]"),
            Operand("gate", torch.bfloat16, f"[rows,{g.heads},256]"),
            Operand("lse", torch.float32, f"[rows,{g.heads}]", align=4),
            Operand("sink", torch.float32, f"[{g.heads}]", align=4),
            Operand("out", torch.bfloat16, f"[rows,{g.heads},256]", "out"),
        ),
        live_rows,
    )
    fast = _use_fast_mla(g)
    key = (g.heads, "sink_gate_uv", fast) + (("live_rows",) if live_rows else ())
    inner = _Hy4Tp1SinkGateUv(g) if fast else _Hy4SinkGateUv(g)
    launch = _Hy4SinkGateUvLive(inner) if live_rows else inner
    return compile_program(
        launch,
        name=f"hy4_mla_sink_gate_uv_h{g.heads}",
        operands=operands,
        scalars=(Scalar("rows"),),
        key=key,
        geometry={
            "heads": g.heads,
            "v_head_dim": 256,
            "kv_lora_rank": 512,
            **({"live_rows": True} if live_rows else {}),
        },
        doc=__doc__,
    )


def compile_hy4_mla_gate_uv_aot(g: Hy4MlaGeometry, *, live_rows: bool = False):
    _check_live_rows(live_rows)
    operands = with_live_rows(
        (
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
            Operand("w_uv", torch.bfloat16, f"[{g.heads},256,512]"),
            Operand("gate", torch.bfloat16, f"[rows,{g.heads},256]"),
            Operand("out", torch.bfloat16, f"[rows,{g.heads},256]", "out"),
        ),
        live_rows,
    )
    inner = _Hy4GateUv(g)
    launch = _Hy4GateUvLive(inner) if live_rows else inner
    return compile_program(
        launch,
        name=f"hy4_mla_gate_uv_h{g.heads}",
        operands=operands,
        scalars=(Scalar("rows"),),
        key=(g.heads, "gate_uv") + (("live_rows",) if live_rows else ()),
        geometry={
            "heads": g.heads,
            "v_head_dim": 256,
            "kv_lora_rank": 512,
            **({"live_rows": True} if live_rows else {}),
        },
        doc=__doc__,
    )


def compile_hy4_mla_dsa_partial_aot(
    g: Hy4MlaGeometry,
    *,
    max_rows: int = 4096,
    head_begin: int = 0,
    head_count: int = 16,
    num_splits: int = 16,
    row_chunk_size: int = 64,
    live_rows: bool = False,
    name: str | None = None,
):
    """Sink-free Hy4 DSA ContextSplit partial + base-2 FP32 LSE over owned page_size=1 slots.

    For every DSA layer on 2 GPUs, each rank launches both ``head_begin=0`` and ``head_begin=16``
    over its own parity-owned pages (32 heads total over local context), keeps its own 16-head
    partial, and pushes the peer's 16-head partial before ``lse_combine2(heads=16, has_sink=True)``.
    ``active_splits`` is clamped to ``[2, num_splits]`` at launch so base-2 partial LSE is always
    emitted. Empty rows (``cache_seqlens[r] == 0``) produce zero output and ``-inf`` LSE.
    """
    _check_live_rows(live_rows)
    if g.heads not in (32, 64) or g.window_size is not None:
        raise ValueError("Hy4 DSA partial requires 32-head or 64-head full-context DSA geometry")
    half = g.heads // 2
    if head_begin not in (0, half) or head_count != half:
        raise ValueError(f"Hy4 DSA partial requires head_begin in (0, {half}) and head_count == {half}")
    if num_splits != 16:
        raise ValueError("Hy4 DSA partial requires num_splits == 16")
    if not 1 <= int(max_rows) <= 4096 or not 1 <= int(row_chunk_size) <= 4096:
        raise ValueError("Hy4 DSA partial requires 1 <= max_rows, row_chunk_size <= 4096")
    inner = _Hy4DsaPartialChunks(
        g,
        max_rows=int(max_rows),
        head_begin=int(head_begin),
        head_count=int(head_count),
        num_splits=int(num_splits),
        row_chunk_size=int(row_chunk_size),
        live_rows=live_rows,
    )
    launch = _Hy4DsaPartialChunksLive(inner) if live_rows else inner
    kv_shape = (
        f"[pages,{g.page_stride_bytes}]"
        if g.is_bms
        else ("[pool_tokens,576]" if g.kv_cache == "bf16" else f"[pool_tokens,{g.record_bytes}]")
    )
    operands = with_live_rows(
        (
            Operand("query", torch.bfloat16, f"[rows,{g.heads},576]"),
            Operand(
                "kv_cache",
                torch.bfloat16 if g.kv_cache == "bf16" else torch.uint8,
                kv_shape,
            ),
            Operand("page_table", torch.int32, "[rows,page_table_width]", align=4),
            Operand("cache_seqlens", torch.int32, "[rows]", align=4),
            Operand("cu_seqlens_q", torch.int32, "[rows+1]", align=4),
            Operand("attn", torch.bfloat16, f"[rows,{head_count},512]", "out"),
            Operand("lse", torch.float32, f"[rows,{head_count}]", "out", align=4),
            Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    geometry = {
        **vars(g),
        "head_begin": int(head_begin),
        "head_count": int(head_count),
        "heads_per_tile": inner.smem.heads_per_tile,
        "num_splits": int(num_splits),
        "chunks_per_split": inner.chunks_per_split,
        "max_rows": int(max_rows),
        "topk": 2048,
        "page_size": 1,
        "row_chunk_size": inner.row_chunk_size,
        "lse_base": 2,
        **({"record_bytes": g.record_bytes} if g.is_int_kv else {}),
        **({"live_rows": True} if live_rows else {}),
    }
    if g.is_bms:
        geometry.update(g.bms_manifest_geometry(mode="partial"))
    return compile_program(
        launch,
        name=f"hy4_mla_dsa_partial_{g.kv_cache_tag}_h{head_begin}" if name is None else name,
        operands=operands,
        scalars=(Scalar("rows"), Scalar("page_table_width", "int64"), Scalar("active_splits")),
        key=(
            g,
            int(max_rows),
            int(head_begin),
            int(head_count),
            int(num_splits),
            inner.row_chunk_size,
            inner.smem.query_tile,
            inner.smem.kv_stages,
            inner.smem.heads_per_tile,
            inner.smem.candidates_per_chunk,
            inner.smem.math_warps_per_query,
            (inner.use_warp8_tma, inner.pv_f16, inner.qk_f16, inner.reg_q, inner.stages_override) if inner.use_fast_i8 else (False, False, False, False, None),
            "dsa_partial_base2_bf16_v2",
        ) + (("bms_partial",) if inner.use_fast_bms else ()) + (("live_rows",) if live_rows else ()),
        geometry=geometry,
        scratch={"scratch": inner.scratch_bytes},
        doc=compile_hy4_mla_dsa_partial_aot.__doc__,
    )


def compile_hy4_mla_attention_aot(g: Hy4MlaGeometry, *, max_rows: int = 64, max_context: int = 2048,
                                  mode: str = "decode", page_size: int | None = None,
                                  live_rows: bool = False, bms_paged: bool | None = None,
                                  name: str | None = None):
    _check_live_rows(live_rows)
    ps = (64 if g.window_size is not None else 1) if page_size is None else int(page_size)
    if ps == 1 and mode != "decode":
        raise ValueError("DSA page_size=1 selected-token gather uses mode='decode' (singleton requests)")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for mode='decode'")
    eff_bms_paged = g.is_bms if bms_paged is None else bool(bms_paged)
    inner = _Hy4Attention(
        g, int(max_rows), int(max_context), mode, page_size=ps, live_rows=live_rows, bms_paged=eff_bms_paged,
    )
    launch = _Hy4AttentionLive(inner) if live_rows else inner
    tag = f"swa{g.window_size}" if g.window_size is not None else f"dsa_p{ps}"
    is_bf16 = g.kv_cache == "bf16"
    kv_shape = (
        f"[pages,{g.page_stride_bytes}]"
        if eff_bms_paged
        else ("[pool_tokens,576]" if is_bf16 else f"[pool_tokens,{g.record_bytes}]")
    )
    operands = with_live_rows(
        (
            Operand("query", torch.bfloat16, f"[rows,{g.heads},576]"),
            Operand(
                "kv_cache",
                torch.bfloat16 if is_bf16 else torch.uint8,
                kv_shape,
            ),
            Operand("page_table", torch.int32, "[batch,page_table_width]", align=4),
            Operand("cache_seqlens", torch.int32, "[batch]", align=4),
            Operand("cu_seqlens_q", torch.int32, "[batch+1]", align=4),
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]", "out"),
            Operand("lse", torch.float32, f"[rows,{g.heads}]", "out", align=4),
            Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    key_hpb = (
        (
            inner.i8_has_h16,
            inner.i8_has_h32,
            inner.i8_use_warp8,
            inner.i8_pv_f16,
            inner.i8_qk_f16,
            inner.i8_qk_kshare,
            inner.i8_stages_override,
            inner.i8_reg_q,
            inner.max_swa_splits,
        )
        if inner.use_i8_decode_fast
        else (1 if inner.use_swa_i8_prefill else 0)
    )
    geometry = {
        **vars(g),
        **inner.layout,
        "mode": mode,
        "page_size": ps,
        "max_rows": int(max_rows),
        "max_context": int(max_context),
        "lse_base": "e",
        **({"live_rows": True} if live_rows else {}),
    }
    if g.is_bms:
        geometry.update(g.bms_manifest_geometry(mode="decode" if eff_bms_paged else "draft_attention"))
        geometry["bms_paged"] = eff_bms_paged
    return compile_program(
        launch,
        name=f"hy4_mla_{tag}_{mode}_h{g.heads}_{g.kv_cache_tag}" if name is None else name,
        operands=operands,
        scalars=(Scalar("rows"), Scalar("batch"), Scalar("page_table_width", "int64"), Scalar("active_splits")),
        key=(
            g, int(max_rows), int(max_context), mode, ps, inner.use_fast_fp8, inner.use_swa_i8_prefill,
            inner.use_i8_decode_fast, key_hpb, "i8_bf16_partials_v2",
        ) + ((("bms_paged", eff_bms_paged),) if g.is_bms else ()) + (("live_rows",) if live_rows else ()),
        geometry=geometry,
        scratch={"scratch": lambda rows: hy4_attention_layout(g, rows, max_context=max_context, mode=mode)["scratch_bytes"]},
        doc=__doc__,
    )


def compile_hy4_draft_attention_aot(
    g: Hy4MlaGeometry,
    *,
    max_rows: int = 7 * 64,
    max_context: int = 2048 + 7,
    live_rows: bool = False,
    name: str | None = None,
):
    """Compile Hy4 / Hy4-flash DFly2 draft attention over flat K1 draft staging (``bms_paged=False``)."""
    return compile_hy4_mla_attention_aot(
        g,
        max_rows=max_rows,
        max_context=max_context,
        mode="decode",
        page_size=1,
        live_rows=live_rows,
        bms_paged=False if g.is_bms else None,
        name=f"hy4_draft_attention_{g.kv_cache_tag}" if name is None else name,
    )


class _Hy4PagedStagingGatherBms:
    """Gather whole 64-token BMS pages (records + all 4 x 272 B headers) with strict Int64 offsets."""

    def __init__(self, g: Hy4MlaGeometry):
        if not g.is_bms:
            raise ValueError(f"_Hy4PagedStagingGatherBms requires BMS kv_cache, got {g.kv_cache!r}")
        self.page_stride_bytes = int(g.page_stride_bytes)
        if self.page_stride_bytes % 16 != 0:
            raise ValueError(f"BMS page_stride_bytes must be 16-byte aligned, got {self.page_stride_bytes}")
        self.page_v4 = self.page_stride_bytes // 16

    @cute.jit
    def __call__(
        self,
        pool: cute.Pointer,
        table: cute.Pointer,
        staging: cute.Pointer,
        rows: Int32,
        page_stride: Int32,
        page_offset: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            pages = (rows + Int32(KV_BMS_SEAL_ROWS - 1)) // Int32(KV_BMS_SEAL_ROWS)
            if pages > Int32(0):
                self.kernel(pool, table, staging, page_stride, page_offset).launch(
                    grid=(pages, 1, 1), block=(256, 1, 1), stream=stream
                )

    @cute.kernel
    def kernel(
        self,
        pool: cute.Pointer,
        table: cute.Pointer,
        staging: cute.Pointer,
        page_stride: Int32,
        page_offset: Int32,
    ):
        col = Int64(cute.arch.block_idx()[0])
        page = Int64(table[col])
        if page >= Int64(0):
            logical_page = col * Int64(page_stride) + Int64(page_offset)
            src = Int64(pool.toint()) + page * Int64(self.page_stride_bytes)
            dst = Int64(staging.toint()) + logical_page * Int64(self.page_stride_bytes)
            tid = Int32(cute.arch.thread_idx()[0])
            i = tid
            while i < Int32(self.page_v4):
                off = Int64(i) * Int64(16)
                a, b, c, d = ld_global_nc_v4_u32(src + off)
                st_global_v4_u32(dst + off, a, b, c, d)
                i = i + Int32(256)


def compile_hy4_paged_staging_gather_kv_aot(
    g: Hy4MlaGeometry,
    *,
    name: str | None = None,
):
    """Compile Hy4 / Hy4-flash ContextSplit BMS page staging gather preserving all 4 x 272 B headers."""
    if not g.is_bms:
        raise ValueError(f"compile_hy4_paged_staging_gather_kv_aot requires BMS kv_cache, got {g.kv_cache!r}")
    geometry = g.bms_manifest_geometry(mode="paged_staging_gather")
    geometry.update({
        "row_bytes": g.record_bytes,
        "page_bytes": g.page_stride_bytes,
    })
    return compile_program(
        _Hy4PagedStagingGatherBms(g),
        name=f"hy42_paged_staging_gather_kv_{g.kv_cache_tag}" if name is None else name,
        operands=(
            Operand("pool", torch.uint8, f"[pages,{g.page_stride_bytes}]"),
            Operand("table", torch.int32, "[pages_local]", align=4),
            Operand("staging", torch.uint8, f"[pages_logical,{g.page_stride_bytes}]", "out"),
        ),
        scalars=(Scalar("rows"), Scalar("page_stride"), Scalar("page_offset")),
        key=("hy4_bms_paged_staging_gather", g.kv_cache, g.page_stride_bytes),
        geometry=geometry,
        doc=compile_hy4_paged_staging_gather_kv_aot.__doc__,
    )


class _Hy4DraftGatherBms:
    """Gather scattered target BMS tokens into flat DFly2 K1 staging (``[rows, record_bytes]``).

    - Open target BMS pages (``header_scale == 0``): copies ``record_bytes`` verbatim (G3 bitwise!).
    - Sealed target BMS pages (``header_scale != 0``): reconstructs exact ``residual + mu`` in BF16,
      re-packs 512 latent channels as a self-contained K1 ``i4`` record, and copies RoPE bytes +
      metadata/padding ``[276 .. record_bytes)`` verbatim.
    - Negative ``table[row]`` skips with zero dereference; ``rows <= 0`` is a safe no-op.
    - All pool and staging offsets are computed in strict ``Int64``.
    """

    def __init__(self, g: Hy4MlaGeometry):
        if not g.is_bms:
            raise ValueError(f"_Hy4DraftGatherBms requires BMS kv_cache, got {g.kv_cache!r}")
        self.layout = g.kv_layout
        self.record_bytes = int(g.record_bytes)
        self.page_stride_bytes = int(g.page_stride_bytes)
        self.rec_v4 = self.record_bytes // 16
        if (
            self.record_bytes % 16 != 0
            or self.layout.rope_payload_offset % 4 != 0
            or self.layout.rope_payload_bytes % 4 != 0
            or self.layout.rope_meta_offset % 4 != 0
            or self.layout.rope_meta_bytes % 4 != 0
            or self.layout.unaligned_bytes % 4 != 0
            or self.layout.pad_bytes % 4 != 0
            or self.layout.rope_meta_gap_bytes != 0
        ):
            raise ValueError("unexpected MLA i4 record alignment")
        self.rope_words = self.layout.rope_payload_bytes // 4
        self.rope_meta_words = self.layout.rope_meta_bytes // 4
        self.pad_words = self.layout.pad_bytes // 4

    @cute.jit
    def __call__(
        self,
        pool: cute.Pointer,
        table: cute.Pointer,
        staging: cute.Pointer,
        rows: Int32,
        page_stride: Int32,
        page_offset: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            self.kernel(pool, table, staging, page_stride, page_offset).launch(
                grid=(rows, 1, 1), block=(256, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        pool: cute.Pointer,
        table: cute.Pointer,
        staging: cute.Pointer,
        page_stride: Int32,
        page_offset: Int32,
    ):
        smem = utils.SmemAllocator()
        zp_tmp = smem.allocate_tensor(Int32, cute.make_layout(8))
        zp_addr = shared_ptr_to_u32(zp_tmp.iterator)

        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        slot = Int64(table[row])
        if slot >= Int64(0):
            dst_idx = row * Int64(page_stride) + Int64(page_offset)
            page_id = slot >> Int64(6)
            in_page = slot & Int64(63)
            block_idx = in_page >> Int64(4)
            page_base = Int64(pool.toint()) + page_id * Int64(self.page_stride_bytes)
            src_rec = page_base + in_page * Int64(self.record_bytes)
            hdr = page_base + Int64(KV_BMS_SEAL_ROWS * self.record_bytes) + block_idx * Int64(BMS_HEADER_BYTES)
            dst_rec = Int64(staging.toint()) + dst_idx * Int64(self.record_bytes)

            mean_scale = cvt_f16_bits_to_f32(ld_global_nc_u16(hdr + Int64(BMS_HEADER_SCALE_OFFSET)))
            if mean_scale == Float32(0.0):
                # Open page: exact verbatim copy (G3 bitwise parity with K1 draft_gather).
                if tid < Int32(self.rec_v4):
                    off = Int64(tid) * Int64(16)
                    a, b, c, d = ld_global_nc_v4_u32(src_rec + off)
                    st_global_v4_u32(dst_rec + off, a, b, c, d)
            else:
                # Sealed page: reconstruct exact residual + mu -> BF16 and re-pack K1 i4 latent.
                warp_id = tid >> Int32(5)
                lane = tid & Int32(31)
                r_byte = ld_global_nc_u8(src_rec + Int64(tid))
                tok_scale = cvt_f16_bits_to_f32(
                    ld_global_nc_u16(src_rec + Int64(self.layout.latent_scales_offset) + Int64(warp_id * Int32(2)))
                )
                zp_byte = ld_global_nc_u8(
                    src_rec + Int64(self.layout.latent_zps_offset) + Int64(warp_id >> Int32(1))
                )
                zp = Int32((zp_byte >> Uint32((warp_id & Int32(1)) * Int32(4))) & Uint32(0xF))
                q_r0 = Int32(r_byte & Uint32(0xF))
                q_r1 = Int32((r_byte >> Uint32(4)) & Uint32(0xF))
                m_byte = ld_global_nc_u8(hdr + Int64(tid))
                mu0, mu1 = mla_bms_decode_pair(m_byte, mean_scale)
                v0 = _bf16(Float32(q_r0 - zp) * tok_scale + mu0)
                v1 = _bf16(Float32(q_r1 - zp) * tok_scale + mu1)
                store_mla_int_latent_group64(dst_rec, v0, v1, warp_id, lane, zp_addr, layout=self.layout)
                if cutlass.const_expr(self.rope_words > 0):
                    if tid < Int32(self.rope_words):
                        r_off = Int64(self.layout.rope_payload_offset) + Int64(tid) * Int64(4)
                        st_global_u32(dst_rec + r_off, ld_global_nc_u32(src_rec + r_off))
                if cutlass.const_expr(self.rope_meta_words > 0):
                    if tid < Int32(self.rope_meta_words):
                        m_off = Int64(self.layout.rope_meta_offset) + Int64(tid) * Int64(4)
                        st_global_u32(dst_rec + m_off, ld_global_nc_u32(src_rec + m_off))
                if cutlass.const_expr(self.pad_words > 0):
                    if tid < Int32(self.pad_words):
                        p_off = Int64(self.layout.unaligned_bytes) + Int64(tid) * Int64(4)
                        st_global_u32(dst_rec + p_off, Uint32(0))
                cute.arch.barrier()
                finish_mla_int_i4_zps(dst_rec, tid, zp_addr, layout=self.layout)


def compile_hy4_draft_gather_bms_aot(
    g: Hy4MlaGeometry,
    *,
    name: str | None = None,
):
    """Compile Hy4 / Hy4-flash DFly2 draft gather reading scattered target BMS pages into flat K1 staging."""
    if not g.is_bms:
        raise ValueError(f"compile_hy4_draft_gather_bms_aot requires BMS kv_cache, got {g.kv_cache!r}")
    geometry = g.bms_manifest_geometry(mode="draft_gather")
    geometry.update({
        "row_bytes": g.record_bytes,
        "page_bytes": g.page_stride_bytes,
        "dst_record_bytes": g.record_bytes,
    })
    return compile_program(
        _Hy4DraftGatherBms(g),
        name=f"hy4_draft_gather_{g.kv_cache_tag}" if name is None else name,
        operands=(
            Operand("pool", torch.uint8, f"[pages,{g.page_stride_bytes}]"),
            Operand("table", torch.int32, "[rows]", align=4),
            Operand("staging", torch.uint8, f"[rows,{g.record_bytes}]", "out"),
        ),
        scalars=(Scalar("rows"), Scalar("page_stride"), Scalar("page_offset")),
        key=("hy4_bms_draft_gather", g.kv_cache, g.record_bytes, g.page_stride_bytes),
        geometry=geometry,
        doc=compile_hy4_draft_gather_bms_aot.__doc__,
    )


def _with_bms_kv_format(program):
    geom = dict(program.geometry)
    if "kv_cache" in geom and "kv_format" not in geom:
        geom["kv_format"] = geom["kv_cache"]
    return replace(program, geometry=geom)


def compile_hy4_mla_bms_open_write_aot(g: Hy4MlaGeometry, *, name: str | None = None):
    from .mla_bms import compile_mla_bms_open_write_aot

    if not g.is_bms:
        raise ValueError(f"Hy4 BMS open_write requires i4m / i4m:i8, got {g.kv_cache!r}")
    sym = f"hy4_mla_bms_open_write_{g.kv_cache_tag}" if name is None else name
    return _with_bms_kv_format(compile_mla_bms_open_write_aot(rope_fmt=g.kv_layout.rope_fmt, name=sym))


def compile_hy4_mla_bms_seal_aot(g: Hy4MlaGeometry, *, name: str | None = None):
    from .mla_bms import compile_mla_bms_seal_aot

    if not g.is_bms:
        raise ValueError(f"Hy4 BMS seal requires i4m / i4m:i8, got {g.kv_cache!r}")
    sym = f"hy4_mla_bms_seal_{g.kv_cache_tag}" if name is None else name
    return _with_bms_kv_format(compile_mla_bms_seal_aot(rope_fmt=g.kv_layout.rope_fmt, name=sym))


def compile_hy4_mla_bms_seal_from_launch_rows_aot(g: Hy4MlaGeometry, *, name: str | None = None):
    from .mla_bms import compile_mla_bms_seal_from_launch_rows_aot

    if not g.is_bms:
        raise ValueError(f"Hy4 BMS seal_from requires i4m / i4m:i8, got {g.kv_cache!r}")
    sym = f"hy4_mla_bms_seal_from_{g.kv_cache_tag}" if name is None else name
    return _with_bms_kv_format(compile_mla_bms_seal_from_launch_rows_aot(rope_fmt=g.kv_layout.rope_fmt, name=sym))


def hy4_bms_program_inventory(
    *,
    family: str = "hy4",
    tp: int = 1,
    include_bms: bool = False,
    max_rows: int = 4096,
    decode_rows: int = 64,
    include_live: bool = True,
):
    """Opt-in Hy4 / Hy4-flash BMS (#421) AOT program inventory.

    Returns an empty mapping when ``include_bms=False`` so default non-BMS inventories stay untouched.
    SWA-512 rings never use BMS (RFC #402 C2) and remain on their existing ``i8`` / ``i8:i8`` exports.
    """
    if family not in ("hy4", "hy4f"):
        raise ValueError(f"family must be 'hy4' or 'hy4f', got {family!r}")
    if tp not in (1, 2):
        raise ValueError(f"tp must be 1 or 2, got {tp!r}")
    if not include_bms:
        return {}

    flash = (family == "hy4f")
    prefix = ("hy4f" if tp == 1 else "hy4f2") if flash else ("hy4" if tp == 1 else "hy42")
    gather_prefix = "hy4f" if flash else "hy4"
    dsa_heads = (32 if tp == 1 else 16) if flash else (64 if tp == 1 else 32)
    full_heads = 32 if flash else 64
    half = full_heads // 2
    draft_width = 6 if flash else 7
    draft_rows = draft_width * decode_rows
    draft_context = 2048 + draft_width
    dims = {"q_lora_rank": 1024, "norm_eps": 1e-5} if flash else {"q_lora_rank": 2048, "norm_eps": 1e-6}

    def geom(kv_cache: str, *, heads: int = dsa_heads) -> Hy4MlaGeometry:
        return Hy4MlaGeometry(heads=heads, window_size=None, kv_cache=kv_cache, **dims)

    items = {}
    latent_g = geom("i4m:bf16")
    items[f"{prefix}_mla_bms_latent"] = (
        max_rows,
        partial(compile_hy4_mla_bms_latent_aot, latent_g, live_rows=False, name=f"{prefix}_mla_bms_latent"),
    )
    if include_live:
        items[f"{prefix}_mla_bms_latent_live"] = (
            decode_rows,
            partial(compile_hy4_mla_bms_latent_aot, latent_g, live_rows=True, name=f"{prefix}_mla_bms_latent"),
        )

    for kv_cache in HY4_BMS_KV_CACHES:
        g = geom(kv_cache)
        tag = g.kv_cache_tag
        items[f"{prefix}_mla_bms_open_write_{tag}"] = (
            max_rows,
            partial(compile_hy4_mla_bms_open_write_aot, g, name=f"{prefix}_mla_bms_open_write_{tag}"),
        )
        items[f"{prefix}_mla_bms_seal_{tag}"] = (
            decode_rows,
            partial(compile_hy4_mla_bms_seal_aot, g, name=f"{prefix}_mla_bms_seal_{tag}"),
        )
        items[f"{prefix}_mla_bms_seal_from_{tag}"] = (
            max_rows,
            partial(compile_hy4_mla_bms_seal_from_launch_rows_aot, g, name=f"{prefix}_mla_bms_seal_from_{tag}"),
        )
        items[f"{prefix}_mla_dsa_decode_{tag}"] = (
            max_rows,
            partial(
                compile_hy4_mla_attention_aot,
                g,
                max_rows=max_rows,
                max_context=2048,
                mode="decode",
                page_size=1,
                live_rows=False,
                bms_paged=True,
                name=f"{prefix}_mla_dsa_decode_{tag}",
            ),
        )
        if include_live:
            items[f"{prefix}_mla_dsa_decode_{tag}_live"] = (
                decode_rows,
                partial(
                    compile_hy4_mla_attention_aot,
                    g,
                    max_rows=max_rows,
                    max_context=2048,
                    mode="decode",
                    page_size=1,
                    live_rows=True,
                    bms_paged=True,
                    name=f"{prefix}_mla_dsa_decode_{tag}",
                ),
            )
        if tp == 2:
            g_full = geom(kv_cache, heads=full_heads)
            for begin in (0, half):
                items[f"{prefix}_mla_dsa_partial_{tag}_h{begin}"] = (
                    max_rows,
                    partial(
                        compile_hy4_mla_dsa_partial_aot,
                        g_full,
                        max_rows=max_rows,
                        head_begin=begin,
                        head_count=half,
                        num_splits=16,
                        row_chunk_size=64,
                        live_rows=False,
                        name=f"{prefix}_mla_dsa_partial_{tag}_h{begin}",
                    ),
                )
                if include_live:
                    items[f"{prefix}_mla_dsa_partial_{tag}_h{begin}_live"] = (
                        decode_rows,
                        partial(
                            compile_hy4_mla_dsa_partial_aot,
                            g_full,
                            max_rows=max_rows,
                            head_begin=begin,
                            head_count=half,
                            num_splits=16,
                            row_chunk_size=64,
                            live_rows=True,
                            name=f"{prefix}_mla_dsa_partial_{tag}_h{begin}",
                        ),
                    )
            items[f"{prefix}_paged_staging_gather_kv_{tag}"] = (
                max_rows,
                partial(
                    compile_hy4_paged_staging_gather_kv_aot,
                    g_full,
                    name=f"{prefix}_paged_staging_gather_kv_{tag}",
                ),
            )
        # DFly2 draft pack + draft attention (flat K1 staging, bms_paged=False) + TP1 recall gather
        items[f"{prefix}_mla_rank_norm_pack_{tag}"] = (
            draft_rows,
            partial(
                compile_hy4_mla_rank_norm_pack_aot,
                g,
                live_rows=False,
                name=f"{prefix}_mla_rank_norm_pack_{tag}",
            ),
        )
        if include_live:
            items[f"{prefix}_mla_rank_norm_pack_{tag}_live"] = (
                draft_rows,
                partial(
                    compile_hy4_mla_rank_norm_pack_aot,
                    g,
                    live_rows=True,
                    name=f"{prefix}_mla_rank_norm_pack_{tag}",
                ),
            )
        items[f"{prefix}_draft_attention_{tag}"] = (
            draft_rows,
            partial(
                compile_hy4_draft_attention_aot,
                g,
                max_rows=draft_rows,
                max_context=draft_context,
                live_rows=False,
                name=f"{prefix}_draft_attention_{tag}",
            ),
        )
        if include_live:
            items[f"{prefix}_draft_attention_{tag}_live"] = (
                draft_rows,
                partial(
                    compile_hy4_draft_attention_aot,
                    g,
                    max_rows=draft_rows,
                    max_context=draft_context,
                    live_rows=True,
                    name=f"{prefix}_draft_attention_{tag}",
                ),
            )
        if tp == 1:
            items[f"{gather_prefix}_draft_gather_{tag}"] = (
                draft_rows,
                partial(
                    compile_hy4_draft_gather_bms_aot,
                    g,
                    name=f"{gather_prefix}_draft_gather_{tag}",
                ),
            )
    return items
