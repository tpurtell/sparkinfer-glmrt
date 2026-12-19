"""Mistral 5 NemoChonk native AOT (raw-pointer C ABI) attention, wide-residual, indexer, and FFN programs.

Additive companion to ``nemochonk_gdp.py`` (M2-A GDP linear attention) and
``nemochonk_router.py`` (M2-B router, latent RMSNorm, and MXFP8 wire-row quant).
Together with existing shared ``b12x.integration.cuteafd`` programs
(``native_projection.compile_bf16_projection_aot``, ``dense_mxfp8``,
``native_dense.compile_f32_narrow_pack_aot``, ``fp8_moe``), this closes the
complete AOT packaging surface for NemoChonk Nano-95B and Flash-422B (plus MTP):

1. **3-Stream Wide Residual** (wrapping ``b12x.norm.wide_residual._cute``):
   - ``compile_nemochonk_wide_residual_read_norm_aot``: pre-norm / residual read
     (single or dual read for parallel mixer + shortcut MoE, optional MXFP8 quant)
   - ``compile_nemochonk_wide_residual_write_aot``: exact FP32 ``fma.rn.f32``
     residual write, supporting both single update and ``update + extra_update``
     FP32 combine before single BF16 cast (M0-GPU bisect Fix #1)
   - ``compile_nemochonk_wide_residual_write_read_norm_aot``: fused write +
     single/dual read_norm (+ optional MXFP8 quant) in one CTA pass
   - ``compile_nemochonk_add_rmsnorm_aot``: MTP single-stream BF16 residual add
     (+ optional extra delta) + exact single-cast FP32 RMSNorm

2. **DSA FP8 Indexer** (wrapping ``b12x.attention.dsa_indexer``):
   - ``compile_nemochonk_layernorm_bf16_aot``: ``q_input_norm`` FP32 LayerNorm -> BF16
   - ``compile_nemochonk_index_q_quant_aot``: NoPE Q ``[rows, H_idx, 128]`` upward-pow2
     E4M3 quant + ``weights * q_scale * weights_scale`` fold
   - ``compile_nemochonk_index_k_write_aot``: fused NoPE K LayerNorm (BF16 round) +
     E4M3 quant + planar 132 B/tok paged cache write (``8448 B/page``, ``Int64`` big-pid safe)
   - ``nemochonk_index_topk_scratch_bytes`` / ``compile_nemochonk_index_topk_aot``:
     FP8 scoring + deterministic lower-ID-tie-break Top-K (``topk=2048``, decode ``m64``/``m128``
     with ``live_rows=True`` + prefill, ``output_index_space="logical"`` default for direct
     Sparse MQA consumption or ``"physical"``, ``Int64`` big-pid safe)

3. **NoPE Sparse / Dense MQA** (wrapping ``b12x.attention.sparse_mqa``):
   - ``compile_nemochonk_kv_cache_write_aot``: paged MQA KV write (``n_kv_heads=1,
     head_dim=256``) for both ``"fp8"`` (528 B/tok: 256B K_e4m3 | 256B V_e4m3 | 4xF32
     block-128 scales) and ``"bf16"`` (1024 B/tok), ``Int64`` big-pid safe
   - ``nemochonk_sparse_mqa_scratch_bytes`` / ``compile_nemochonk_sparse_mqa_aot``:
     NoPE Sparse & Dense MQA attention (both ``"fp8"`` and ``"bf16"`` KV, decode
     ``num_splits=8`` with ``m64 == m128`` bitwise invariance + prefill ``num_splits=1``,
     ``live_rows=True/False``, ``Int64`` big-pid safe)

4. **Dense / Shared FFN Activation**:
   - ``compile_nemochonk_clamped_relu2_aot``: ``(relu(clamp_scale * tanh(x / clamp_scale)))^2``
     matching ``families.nemochonk.ops.clamped_relu2(..., round_before_relu=False)``
     (with ``clamp_scale=16.0`` and optional ``round_before_relu=True`` parameterized)

All kernels use 64-bit ``Int64`` row/page addressing, zero runtime allocation,
guard ``rows == 0`` cleanly, and support ``live_rows=True`` for CUDA-graphed
decode/verify buckets with ``live_rows == 0`` no-op safety.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bfloat2_to_float2_scaled,
    block_reduce,
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2_rn,
    st_global_f32,
    st_global_u32,
    st_global_v4_u32,
    u32_as_f32,
    warp_reduce,
)
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x.attention.dsa_indexer._gather_cute import (
    SharedSupertileGather,
    WriteLiveActiveWidth,
)
from b12x.attention.sparse_mqa._cute import (
    BF16_KV_ROW_BYTES,
    FP8_KV_ROW_BYTES,
    HEAD_DIM as _MQA_HEAD_DIM,
    _SparseMqaForwardKernel,
    _SparseMqaMergeKernel,
)
from b12x.norm.wide_residual._cute import (
    _WideResidualFusedKernel,
    _WideResidualWriteKernel,
)

from ._common import AotProgram, Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows

__all__ = [
    "NEMOCHONK_FLASH_ATTN",
    "NEMOCHONK_NANO_ATTN",
    "NemoChonkAttnGeometry",
    "compile_nemochonk_add_rmsnorm_aot",
    "compile_nemochonk_clamped_relu2_aot",
    "compile_nemochonk_index_k_write_aot",
    "compile_nemochonk_index_q_quant_aot",
    "compile_nemochonk_index_topk_aot",
    "compile_nemochonk_kv_cache_write_aot",
    "compile_nemochonk_layernorm_bf16_aot",
    "compile_nemochonk_sparse_mqa_aot",
    "compile_nemochonk_wide_residual_read_norm_aot",
    "compile_nemochonk_wide_residual_write_aot",
    "compile_nemochonk_wide_residual_write_read_norm_aot",
    "nemochonk_index_topk_scratch_bytes",
    "nemochonk_sparse_mqa_scratch_bytes",
]

_THREADS = 256
_WARPS = _THREADS // 32
_PACK = 8  # 8 BF16 elements = 16 bytes (128-bit coalesced vector)
_FP8_E4M3_MAX = 448.0
_INDEX_HEAD_DIM = 128
_INDEX_PAGE_SIZE = 64
_INDEX_PAGE_BYTES = _INDEX_PAGE_SIZE * (_INDEX_HEAD_DIM + 4)  # 8448 bytes/page
_INDEX_DATA_BYTES = _INDEX_PAGE_SIZE * _INDEX_HEAD_DIM  # 8192 bytes/page
_TILE_BLOCK_Q = 32
_PAGED_TILE_BLOCK_K = 512
_DEFAULT_DECODE_SPLITS = 8
_CUDA_MAX_GRID_YZ = 65535


def _check_positive_f32(
    value: object,
    name: str,
    *,
    require_finite_reciprocal: bool = False,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive float32, got {value!r}")
    try:
        raw = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive float32, got {value!r}") from exc
    if not math.isfinite(raw) or raw <= 0.0:
        raise ValueError(f"{name} must be a finite positive float32, got {value!r}")
    try:
        val_f32 = struct.unpack("<f", struct.pack("<f", raw))[0]
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float32, got {value!r}") from exc
    if not math.isfinite(val_f32) or val_f32 <= 0.0:
        raise ValueError(
            f"{name} must be positive after float32 conversion, got {value!r}"
        )
    if require_finite_reciprocal:
        try:
            inv_f32 = struct.unpack("<f", struct.pack("<f", 1.0 / val_f32))[0]
        except OverflowError as exc:
            raise ValueError(f"1 / {name} overflows float32, got {value!r}") from exc
        if not math.isfinite(inv_f32) or inv_f32 <= 0.0:
            raise ValueError(
                f"1 / {name} must be finite and positive in float32, got {value!r}"
            )
    return val_f32


# ---------------------------------------------------------------------------
# Static geometry descriptors (additive; does not touch NemoChonkGeometry)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NemoChonkAttnGeometry:
    """Static NemoChonk attention, wide-residual, indexer, and FFN geometry.

    Kept separate from :class:`b12x.integration.cuteafd.NemoChonkGeometry` so
    existing ``nemochonk_gdp`` compile keys are unchanged.

    Note on head counts:
    * DSA Sparse MQA query heads (``dsa_q_heads``): ``16`` (Nano) / ``32`` (Flash).
    * GDP linear-attention heads (in ``NemoChonkGeometry.gdp_heads``): ``24`` / ``40``.
    * DSA FP8 Indexer heads (``index_heads``): ``4`` (Nano) / ``8`` (Flash).
    """

    name: str = "nemochonk_nano"
    hidden: int = 3072
    wide_streams: int = 3
    dsa_q_heads: int = 16
    dsa_kv_heads: int = 1
    head_dim: int = 256
    index_heads: int = 4
    index_head_dim: int = 128
    index_topk: int = 2048
    dense_inter: int = 12288
    shared_inter: int = 4096
    norm_eps: float = 1.0e-5
    index_norm_eps: float = 1.0e-6
    clamp_scale: float = 16.0
    page_rows: int = 64

    def __post_init__(self) -> None:
        if (self.dsa_kv_heads, self.head_dim, self.index_head_dim, self.page_rows) != (
            1,
            256,
            128,
            64,
        ):
            raise ValueError(
                "NemoChonk DSA requires kv_heads=1, head_dim=256, index_head_dim=128, page_rows=64"
            )
        if self.hidden <= 0 or self.hidden % 64 != 0:
            raise ValueError(f"hidden must be a positive multiple of 64, got {self.hidden}")
        if self.wide_streams <= 0:
            raise ValueError(f"wide_streams must be positive, got {self.wide_streams}")
        if not 1 <= self.dsa_q_heads <= 128:
            raise ValueError(f"dsa_q_heads must be in [1, 128], got {self.dsa_q_heads}")
        if not 1 <= self.index_heads <= 64:
            raise ValueError(f"index_heads must be in [1, 64], got {self.index_heads}")
        if self.index_topk not in (512, 1024, 2048):
            raise ValueError(f"index_topk must be 512, 1024, or 2048, got {self.index_topk}")
        if self.dense_inter <= 0 or self.shared_inter <= 0:
            raise ValueError("dense_inter and shared_inter must be positive")
        _check_positive_f32(self.norm_eps, "norm_eps")
        _check_positive_f32(self.index_norm_eps, "index_norm_eps")
        _check_positive_f32(
            self.clamp_scale, "clamp_scale", require_finite_reciprocal=True
        )

    @property
    def wide_width(self) -> int:
        return self.wide_streams * self.hidden

    @property
    def softmax_scale(self) -> float:
        return self.head_dim ** -0.5

    @property
    def index_weights_scale(self) -> float:
        return (self.index_head_dim * self.index_heads) ** -0.5

    @property
    def fp8_kv_page_bytes(self) -> int:
        return self.page_rows * FP8_KV_ROW_BYTES

    @property
    def bf16_kv_page_bytes(self) -> int:
        return self.page_rows * BF16_KV_ROW_BYTES

    @property
    def index_page_bytes(self) -> int:
        return self.page_rows * (self.index_head_dim + 4)


NEMOCHONK_NANO_ATTN = NemoChonkAttnGeometry()
NEMOCHONK_FLASH_ATTN = NemoChonkAttnGeometry(
    name="nemochonk_flash",
    hidden=5632,
    dsa_q_heads=32,
    index_heads=8,
    dense_inter=22528,
    shared_inter=7168,
)


# ---------------------------------------------------------------------------
# Shared validation & CuTe DSL helpers
# ---------------------------------------------------------------------------


def _check_bool(value: object, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {value!r}")


def _check_positive_int(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _check_logit_dtype(logit_dtype: torch.dtype) -> int:
    if logit_dtype == torch.bfloat16:
        return 2
    if logit_dtype == torch.float32:
        return 4
    raise TypeError(
        f"logit_dtype must be torch.bfloat16 or torch.float32, got {logit_dtype!r}"
    )


def _check_slot_dtype(slot_dtype: torch.dtype) -> int:
    if slot_dtype == torch.int32:
        return 4
    if slot_dtype == torch.int64:
        return 8
    raise TypeError(
        f"slot_dtype must be torch.int32 or torch.int64, got {slot_dtype!r}"
    )


def _add_f32(left: Float32, right: Float32) -> Float32:
    return left + right


@dsl_user_op
def _f32_as_u32(value: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.bitcast(
            T.i32(), Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
    )


@cute.jit
def _pow2_scale_up(amax: Float32, amax_floor: Float32) -> tuple[Float32, Float32]:
    clamped = fmax_f32(amax, amax_floor)
    raw = clamped / Float32(_FP8_E4M3_MAX)
    bits = (_f32_as_u32(raw) + Uint32(0x7FFFFF)) & Uint32(0x7F800000)
    scale = u32_as_f32(bits)
    inv_scale = Float32(
        cutlass.select_(
            scale == Float32(0.0), Float32(0.0), Float32(1.0) / scale
        )
    )
    return scale, inv_scale


@cute.jit
def _round_bf16_rn_f32(value: Float32) -> Float32:
    """Round FP32 to BF16 (IEEE RNE) without letting the compiler elide the cast."""
    lo, _ = bfloat2_to_float2_scaled(
        pack_f32x2_to_bfloat2_rn(value, Float32(0.0)), Float32(1.0)
    )
    return lo


@cute.jit
def _as_u8_ptr(ptr: cute.Pointer, align: cutlass.Constexpr = 16) -> cute.Pointer:
    return cute.make_ptr(
        Uint8, Int64(ptr.toint()), cute.AddressSpace.gmem, assumed_align=align
    )


# ---------------------------------------------------------------------------
# 1. 3-Stream Wide Residual AOT wrappers (b12x.norm.wide_residual._cute)
# ---------------------------------------------------------------------------


class _WideResWriteLaunch:
    def __init__(self, streams: int, hidden: int, has_extra_update: bool) -> None:
        self.streams = int(streams)
        self.hidden = int(hidden)
        self.inner = _WideResidualWriteKernel(
            self.streams, self.hidden, bool(has_extra_update)
        )

    @cute.jit
    def _run(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            s_stride = Int64(self.streams * self.hidden)
            h_stride = Int64(self.hidden)
            self.inner(
                streams,
                update,
                extra_update,
                write_logit,
                retention_logit,
                new_streams,
                max_forget,
                rows,
                s_stride,
                h_stride,
                h_stride,
                s_stride,
                stream,
                live_rows_ptr=live_rows_ptr,
            )


class _WideResWriteS:
    def __init__(self, base: _WideResWriteLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, update, update, write_logit, retention_logit, new_streams,
            rows, max_forget, stream,
        )


class _WideResWriteSLive:
    def __init__(self, base: _WideResWriteLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, update, update, write_logit, retention_logit, new_streams,
            rows, max_forget, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResWriteE:
    def __init__(self, base: _WideResWriteLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, update, extra_update, write_logit, retention_logit, new_streams,
            rows, max_forget, stream,
        )


class _WideResWriteELive:
    def __init__(self, base: _WideResWriteLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, update, extra_update, write_logit, retention_logit, new_streams,
            rows, max_forget, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResFusedLaunch:
    def __init__(
        self,
        *,
        streams: int,
        hidden: int,
        do_write: bool,
        has_extra_update: bool,
        dual_read: bool,
        store_normed: bool,
        quantize: bool,
        store_scale_rows: bool,
        store_scale_mma: bool,
    ) -> None:
        self.streams = int(streams)
        self.hidden = int(hidden)
        self.inner = _WideResidualFusedKernel(
            streams=self.streams,
            hidden_size=self.hidden,
            do_write=bool(do_write),
            has_extra_update=bool(has_extra_update),
            dual_read=bool(dual_read),
            store_normed=bool(store_normed),
            quantize=bool(quantize),
            store_scale_rows=bool(store_scale_rows),
            store_scale_mma=bool(store_scale_mma),
            store_normed2=bool(dual_read),
            quantize2=False,
            store_scale_rows2=False,
            store_scale_mma2=False,
        )
        self.needs_mma_pad = self.inner.needs_mma_pad

    @cute.jit
    def _run(
        self,
        streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        eps: Float32,
        eps2: Float32,
        max_forget: Float32,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            grid_rows = rows
            if const_expr(self.needs_mma_pad):
                grid_rows = ((rows + Int32(127)) // Int32(128)) * Int32(128)
            s_stride = Int64(self.streams * self.hidden)
            h_stride = Int64(self.hidden)
            q_u8 = _as_u8_ptr(q_out, 16)
            sr_u8 = _as_u8_ptr(scale_rows, 4)
            smma_u8 = _as_u8_ptr(scale_mma, 16)
            self.inner(
                streams,
                read_logit,
                weight,
                out,
                q_u8,
                sr_u8,
                smma_u8,
                read_logit2,
                weight2,
                out2,
                q_u8,
                sr_u8,
                smma_u8,
                update,
                extra_update,
                write_logit,
                retention_logit,
                new_streams,
                eps,
                eps2,
                max_forget,
                rows,
                grid_rows,
                s_stride,
                h_stride,
                h_stride,
                h_stride,
                h_stride,
                s_stride,
                stream,
                live_rows_ptr=live_rows_ptr,
            )


# -- Read+Norm launchers (dual_read x quantize x live_rows) -----------------


class _WideResRead1:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit, weight, out, streams, streams, read_logit, read_logit, streams,
            eps, eps, Float32(0.0), rows, stream,
        )


class _WideResRead1Live:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit, weight, out, streams, streams, read_logit, read_logit, streams,
            eps, eps, Float32(0.0), rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResRead1Q:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit, weight, out, streams, streams, read_logit, read_logit, streams,
            eps, eps, Float32(0.0), rows, stream,
        )


class _WideResRead1QLive:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit, weight, out, streams, streams, read_logit, read_logit, streams,
            eps, eps, Float32(0.0), rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResRead2:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        rows: Int32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit2, weight2, out2, streams, streams, read_logit, read_logit, streams,
            eps, eps2, Float32(0.0), rows, stream,
        )


class _WideResRead2Live:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit2, weight2, out2, streams, streams, read_logit, read_logit, streams,
            eps, eps2, Float32(0.0), rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResRead2Q:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        rows: Int32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit2, weight2, out2, streams, streams, read_logit, read_logit, streams,
            eps, eps2, Float32(0.0), rows, stream,
        )


class _WideResRead2QLive:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit2, weight2, out2, streams, streams, read_logit, read_logit, streams,
            eps, eps2, Float32(0.0), rows, stream, live_rows_ptr=live_rows_ptr,
        )


# -- Fused Write+Read+Norm launchers (extra x dual_read x quantize x live) --


class _WideResWR1:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit, weight, out, update, update, write_logit, retention_logit, new_streams,
            eps, eps, max_forget, rows, stream,
        )


class _WideResWR1Live:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit, weight, out, update, update, write_logit, retention_logit, new_streams,
            eps, eps, max_forget, rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResWR1Q:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit, weight, out, update, update, write_logit, retention_logit, new_streams,
            eps, eps, max_forget, rows, stream,
        )


class _WideResWR1QLive:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit, weight, out, update, update, write_logit, retention_logit, new_streams,
            eps, eps, max_forget, rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResWR2:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit2, weight2, out2, update, update, write_logit, retention_logit, new_streams,
            eps, eps2, max_forget, rows, stream,
        )


class _WideResWR2Live:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit2, weight2, out2, update, update, write_logit, retention_logit, new_streams,
            eps, eps2, max_forget, rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResWR2Q:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit2, weight2, out2, update, update, write_logit, retention_logit, new_streams,
            eps, eps2, max_forget, rows, stream,
        )


class _WideResWR2QLive:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit2, weight2, out2, update, update, write_logit, retention_logit, new_streams,
            eps, eps2, max_forget, rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResWER1:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit, weight, out, update, extra_update, write_logit, retention_logit, new_streams,
            eps, eps, max_forget, rows, stream,
        )


class _WideResWER1Live:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit, weight, out, update, extra_update, write_logit, retention_logit, new_streams,
            eps, eps, max_forget, rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResWER1Q:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit, weight, out, update, extra_update, write_logit, retention_logit, new_streams,
            eps, eps, max_forget, rows, stream,
        )


class _WideResWER1QLive:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit, weight, out, update, extra_update, write_logit, retention_logit, new_streams,
            eps, eps, max_forget, rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResWER2:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit2, weight2, out2, update, extra_update, write_logit, retention_logit, new_streams,
            eps, eps2, max_forget, rows, stream,
        )


class _WideResWER2Live:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, streams, streams, streams,
            read_logit2, weight2, out2, update, extra_update, write_logit, retention_logit, new_streams,
            eps, eps2, max_forget, rows, stream, live_rows_ptr=live_rows_ptr,
        )


class _WideResWER2Q:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit2, weight2, out2, update, extra_update, write_logit, retention_logit, new_streams,
            eps, eps2, max_forget, rows, stream,
        )


class _WideResWER2QLive:
    def __init__(self, base: _WideResFusedLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        streams: cute.Pointer,
        update: cute.Pointer,
        extra_update: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        new_streams: cute.Pointer,
        read_logit: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        read_logit2: cute.Pointer,
        weight2: cute.Pointer,
        out2: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        max_forget: Float32,
        eps: Float32,
        eps2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            streams, read_logit, weight, out, q_out, scale_rows, scale_mma,
            read_logit2, weight2, out2, update, extra_update, write_logit, retention_logit, new_streams,
            eps, eps2, max_forget, rows, stream, live_rows_ptr=live_rows_ptr,
        )


def _validate_wide_residual_read_args(
    *,
    hidden: int,
    streams: int,
    dual_read: bool,
    store_normed: bool,
    quantize: bool,
    store_scale_rows: bool,
    store_scale_mma: bool,
    logit_dtype: torch.dtype,
    live_rows: bool,
) -> tuple[int, int]:
    _check_positive_int(hidden, "hidden")
    _check_positive_int(streams, "streams")
    if streams > 16:
        raise ValueError(f"streams must be in [1, 16], got {streams}")
    _check_bool(dual_read, "dual_read")
    _check_bool(store_normed, "store_normed")
    _check_bool(quantize, "quantize")
    _check_bool(store_scale_rows, "store_scale_rows")
    _check_bool(store_scale_mma, "store_scale_mma")
    _check_bool(live_rows, "live_rows")
    logit_align = _check_logit_dtype(logit_dtype)
    if not (store_normed or quantize):
        raise ValueError("wide_residual read_norm requires store_normed=True or quantize=True")
    if quantize:
        if hidden % 128 != 0:
            raise ValueError(f"MXFP8 activation quantization requires hidden % 128 == 0, got {hidden}")
        if not (store_scale_rows or store_scale_mma):
            raise ValueError("quantize=True requires store_scale_rows=True or store_scale_mma=True")
    vec_align = 16 if (hidden % _PACK == 0) else 2
    return vec_align, logit_align


def compile_nemochonk_wide_residual_write_aot(
    *,
    hidden: int,
    streams: int = 3,
    has_extra_update: bool = False,
    logit_dtype: torch.dtype = torch.bfloat16,
    live_rows: bool = False,
) -> AotProgram:
    """3-stream Wide Residual exact FP32 ``fma.rn.f32`` write (single or ``update + extra_update``)."""
    _check_positive_int(hidden, "hidden")
    _check_positive_int(streams, "streams")
    if streams > 16:
        raise ValueError(f"streams must be in [1, 16], got {streams}")
    _check_bool(has_extra_update, "has_extra_update")
    _check_bool(live_rows, "live_rows")
    logit_align = _check_logit_dtype(logit_dtype)
    vec_align = 16 if (hidden % _PACK == 0) else 2
    wide_w = streams * hidden

    base = _WideResWriteLaunch(streams, hidden, has_extra_update)
    if has_extra_update:
        callable_ = _WideResWriteELive(base) if live_rows else _WideResWriteE(base)
        ops = (
            Operand("streams", torch.bfloat16, f"[rows,{wide_w}]", "in", align=vec_align),
            Operand("update", torch.bfloat16, f"[rows,{hidden}]", "in", align=vec_align),
            Operand("extra_update", torch.bfloat16, f"[rows,{hidden}]", "in", align=vec_align),
            Operand("write_logit", logit_dtype, f"[{streams}]", "in", align=logit_align),
            Operand("retention_logit", logit_dtype, f"[{streams}]", "in", align=logit_align),
            Operand(
                "new_streams",
                torch.bfloat16,
                f"[rows,{wide_w}]",
                "out",
                align=vec_align,
                note="may alias streams for in-place write",
            ),
        )
    else:
        callable_ = _WideResWriteSLive(base) if live_rows else _WideResWriteS(base)
        ops = (
            Operand("streams", torch.bfloat16, f"[rows,{wide_w}]", "in", align=vec_align),
            Operand("update", torch.bfloat16, f"[rows,{hidden}]", "in", align=vec_align),
            Operand("write_logit", logit_dtype, f"[{streams}]", "in", align=logit_align),
            Operand("retention_logit", logit_dtype, f"[{streams}]", "in", align=logit_align),
            Operand(
                "new_streams",
                torch.bfloat16,
                f"[rows,{wide_w}]",
                "out",
                align=vec_align,
                note="may alias streams for in-place write",
            ),
        )

    def _validate(scalars) -> None:
        rows_v, mf_v = int(scalars[0]), float(scalars[1])
        if rows_v < 0:
            raise ValueError(f"rows must be non-negative, got {rows_v}")
        if not math.isfinite(mf_v) or not 0.0 <= mf_v <= 1.0:
            raise ValueError(f"max_forget must be finite in [0, 1], got {mf_v}")

    suffix = "_extra" if has_extra_update else ""
    return compile_program(
        callable_,
        name=f"nemochonk_wide_residual_write_s{streams}_h{hidden}{suffix}",
        operands=with_live_rows(ops, live_rows),
        scalars=(Scalar("rows"), Scalar("max_forget", "float32")),
        key=(
            "nemochonk_wide_residual_write",
            1,
            streams,
            hidden,
            has_extra_update,
            str(logit_dtype),
        )
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            streams=streams,
            hidden=hidden,
            has_extra_update=has_extra_update,
            logit_dtype=str(logit_dtype).removeprefix("torch."),
            **({"live_rows": True} if live_rows else {}),
        ),
        doc="3-stream Wide Residual exact FP32 fma.rn.f32 write (supports routed+shared FP32 combine).",
        validate_scalars=_validate,
    )


def compile_nemochonk_wide_residual_read_norm_aot(
    *,
    hidden: int,
    streams: int = 3,
    dual_read: bool = False,
    quantize: bool = False,
    store_normed: bool = True,
    store_scale_rows: bool = True,
    store_scale_mma: bool = False,
    logit_dtype: torch.dtype = torch.bfloat16,
    live_rows: bool = False,
) -> AotProgram:
    """3-stream Wide Residual pre-norm / residual read (single or dual read, optional MXFP8 quant)."""
    vec_align, logit_align = _validate_wide_residual_read_args(
        hidden=hidden,
        streams=streams,
        dual_read=dual_read,
        store_normed=store_normed,
        quantize=quantize,
        store_scale_rows=store_scale_rows,
        store_scale_mma=store_scale_mma,
        logit_dtype=logit_dtype,
        live_rows=live_rows,
    )
    wide_w = streams * hidden
    base = _WideResFusedLaunch(
        streams=streams,
        hidden=hidden,
        do_write=False,
        has_extra_update=False,
        dual_read=dual_read,
        store_normed=store_normed,
        quantize=quantize,
        store_scale_rows=store_scale_rows,
        store_scale_mma=store_scale_mma,
    )
    dispatch = {
        (False, False, False): _WideResRead1,
        (False, False, True): _WideResRead1Live,
        (False, True, False): _WideResRead1Q,
        (False, True, True): _WideResRead1QLive,
        (True, False, False): _WideResRead2,
        (True, False, True): _WideResRead2Live,
        (True, True, False): _WideResRead2Q,
        (True, True, True): _WideResRead2QLive,
    }
    callable_ = dispatch[(dual_read, quantize, live_rows)](base)
    ops: list[Operand] = [
        Operand("streams", torch.bfloat16, f"[rows,{wide_w}]", "in", align=vec_align),
        Operand("read_logit", logit_dtype, f"[{streams}]", "in", align=logit_align),
        Operand("weight", torch.bfloat16, f"[{hidden}]", "in", align=vec_align),
        Operand(
            "out",
            torch.bfloat16,
            f"[rows,{hidden}]",
            "out",
            align=vec_align,
            note="" if store_normed else "unused when store_normed=False",
        ),
    ]
    if quantize:
        groups = hidden // 32
        ops.extend(
            [
                Operand("q_out", torch.float8_e4m3fn, f"[rows,{hidden}]", "out", align=16),
                Operand(
                    "scale_rows",
                    torch.uint8,
                    f"[rows,{groups}]",
                    "out",
                    align=4,
                    note="" if store_scale_rows else "unused when store_scale_rows=False",
                ),
                Operand(
                    "scale_mma",
                    torch.uint8,
                    f"[ceil(rows/128)*128,{groups}] (swizzled 128x4)",
                    "out",
                    align=16,
                    note="" if store_scale_mma else "unused when store_scale_mma=False",
                ),
            ]
        )
    if dual_read:
        ops.extend(
            [
                Operand("read_logit2", logit_dtype, f"[{streams}]", "in", align=logit_align),
                Operand("weight2", torch.bfloat16, f"[{hidden}]", "in", align=vec_align),
                Operand("out2", torch.bfloat16, f"[rows,{hidden}]", "out", align=vec_align),
            ]
        )
    scalars = (
        (Scalar("rows"), Scalar("eps", "float32"), Scalar("eps2", "float32"))
        if dual_read
        else (Scalar("rows"), Scalar("eps", "float32"))
    )

    def _validate(s_vals) -> None:
        rows_v = int(s_vals[0])
        if rows_v < 0:
            raise ValueError(f"rows must be non-negative, got {rows_v}")
        _check_positive_f32(s_vals[1], "eps")
        if dual_read:
            _check_positive_f32(s_vals[2], "eps2")

    tags = ("_dual" if dual_read else "") + ("_mxfp8" if quantize else "")
    return compile_program(
        callable_,
        name=f"nemochonk_wide_residual_read_norm_s{streams}_h{hidden}{tags}",
        operands=with_live_rows(tuple(ops), live_rows),
        scalars=scalars,
        key=(
            "nemochonk_wide_residual_read_norm",
            1,
            streams,
            hidden,
            dual_read,
            store_normed,
            quantize,
            bool(quantize and store_scale_rows),
            bool(quantize and store_scale_mma),
            str(logit_dtype),
        )
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            streams=streams,
            hidden=hidden,
            dual_read=dual_read,
            store_normed=store_normed,
            quantize=quantize,
            store_scale_rows=bool(quantize and store_scale_rows),
            store_scale_mma=bool(quantize and store_scale_mma),
            logit_dtype=str(logit_dtype).removeprefix("torch."),
            **({"live_rows": True} if live_rows else {}),
        ),
        doc="3-stream Wide Residual read + BF16 rounding point + FP32 RMSNorm (+ optional dual read / MXFP8 quant).",
        validate_scalars=_validate,
    )


def compile_nemochonk_wide_residual_write_read_norm_aot(
    *,
    hidden: int,
    streams: int = 3,
    has_extra_update: bool = False,
    dual_read: bool = False,
    quantize: bool = False,
    store_normed: bool = True,
    store_scale_rows: bool = True,
    store_scale_mma: bool = False,
    logit_dtype: torch.dtype = torch.bfloat16,
    live_rows: bool = False,
) -> AotProgram:
    """Fused 3-stream Wide Residual write (+ optional extra_update) -> single/dual read_norm (+ optional MXFP8)."""
    _check_bool(has_extra_update, "has_extra_update")
    vec_align, logit_align = _validate_wide_residual_read_args(
        hidden=hidden,
        streams=streams,
        dual_read=dual_read,
        store_normed=store_normed,
        quantize=quantize,
        store_scale_rows=store_scale_rows,
        store_scale_mma=store_scale_mma,
        logit_dtype=logit_dtype,
        live_rows=live_rows,
    )
    wide_w = streams * hidden
    base = _WideResFusedLaunch(
        streams=streams,
        hidden=hidden,
        do_write=True,
        has_extra_update=has_extra_update,
        dual_read=dual_read,
        store_normed=store_normed,
        quantize=quantize,
        store_scale_rows=store_scale_rows,
        store_scale_mma=store_scale_mma,
    )
    dispatch = {
        (False, False, False, False): _WideResWR1,
        (False, False, False, True): _WideResWR1Live,
        (False, False, True, False): _WideResWR1Q,
        (False, False, True, True): _WideResWR1QLive,
        (False, True, False, False): _WideResWR2,
        (False, True, False, True): _WideResWR2Live,
        (False, True, True, False): _WideResWR2Q,
        (False, True, True, True): _WideResWR2QLive,
        (True, False, False, False): _WideResWER1,
        (True, False, False, True): _WideResWER1Live,
        (True, False, True, False): _WideResWER1Q,
        (True, False, True, True): _WideResWER1QLive,
        (True, True, False, False): _WideResWER2,
        (True, True, False, True): _WideResWER2Live,
        (True, True, True, False): _WideResWER2Q,
        (True, True, True, True): _WideResWER2QLive,
    }
    callable_ = dispatch[(has_extra_update, dual_read, quantize, live_rows)](base)
    ops: list[Operand] = [
        Operand("streams", torch.bfloat16, f"[rows,{wide_w}]", "in", align=vec_align),
        Operand("update", torch.bfloat16, f"[rows,{hidden}]", "in", align=vec_align),
    ]
    if has_extra_update:
        ops.append(Operand("extra_update", torch.bfloat16, f"[rows,{hidden}]", "in", align=vec_align))
    ops.extend(
        [
            Operand("write_logit", logit_dtype, f"[{streams}]", "in", align=logit_align),
            Operand("retention_logit", logit_dtype, f"[{streams}]", "in", align=logit_align),
            Operand(
                "new_streams",
                torch.bfloat16,
                f"[rows,{wide_w}]",
                "out",
                align=vec_align,
                note="may alias streams for in-place write",
            ),
            Operand("read_logit", logit_dtype, f"[{streams}]", "in", align=logit_align),
            Operand("weight", torch.bfloat16, f"[{hidden}]", "in", align=vec_align),
            Operand(
                "out",
                torch.bfloat16,
                f"[rows,{hidden}]",
                "out",
                align=vec_align,
                note="" if store_normed else "unused when store_normed=False",
            ),
        ]
    )
    if quantize:
        groups = hidden // 32
        ops.extend(
            [
                Operand("q_out", torch.float8_e4m3fn, f"[rows,{hidden}]", "out", align=16),
                Operand(
                    "scale_rows",
                    torch.uint8,
                    f"[rows,{groups}]",
                    "out",
                    align=4,
                    note="" if store_scale_rows else "unused when store_scale_rows=False",
                ),
                Operand(
                    "scale_mma",
                    torch.uint8,
                    f"[ceil(rows/128)*128,{groups}] (swizzled 128x4)",
                    "out",
                    align=16,
                    note="" if store_scale_mma else "unused when store_scale_mma=False",
                ),
            ]
        )
    if dual_read:
        ops.extend(
            [
                Operand("read_logit2", logit_dtype, f"[{streams}]", "in", align=logit_align),
                Operand("weight2", torch.bfloat16, f"[{hidden}]", "in", align=vec_align),
                Operand("out2", torch.bfloat16, f"[rows,{hidden}]", "out", align=vec_align),
            ]
        )
    scalars = (
        (
            Scalar("rows"),
            Scalar("max_forget", "float32"),
            Scalar("eps", "float32"),
            Scalar("eps2", "float32"),
        )
        if dual_read
        else (Scalar("rows"), Scalar("max_forget", "float32"), Scalar("eps", "float32"))
    )

    def _validate(s_vals) -> None:
        rows_v = int(s_vals[0])
        mf_v = float(s_vals[1])
        if rows_v < 0:
            raise ValueError(f"rows must be non-negative, got {rows_v}")
        if not math.isfinite(mf_v) or not 0.0 <= mf_v <= 1.0:
            raise ValueError(f"max_forget must be finite in [0, 1], got {mf_v}")
        _check_positive_f32(s_vals[2], "eps")
        if dual_read:
            _check_positive_f32(s_vals[3], "eps2")

    tags = (
        ("_extra" if has_extra_update else "")
        + ("_dual" if dual_read else "")
        + ("_mxfp8" if quantize else "")
    )
    return compile_program(
        callable_,
        name=f"nemochonk_wide_residual_write_read_norm_s{streams}_h{hidden}{tags}",
        operands=with_live_rows(tuple(ops), live_rows),
        scalars=scalars,
        key=(
            "nemochonk_wide_residual_write_read_norm",
            1,
            streams,
            hidden,
            has_extra_update,
            dual_read,
            store_normed,
            quantize,
            bool(quantize and store_scale_rows),
            bool(quantize and store_scale_mma),
            str(logit_dtype),
        )
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            streams=streams,
            hidden=hidden,
            has_extra_update=has_extra_update,
            dual_read=dual_read,
            store_normed=store_normed,
            quantize=quantize,
            store_scale_rows=bool(quantize and store_scale_rows),
            store_scale_mma=bool(quantize and store_scale_mma),
            logit_dtype=str(logit_dtype).removeprefix("torch."),
            **({"live_rows": True} if live_rows else {}),
        ),
        doc="Fused 3-stream Wide Residual write -> single/dual read_norm (+ optional MXFP8 quant).",
        validate_scalars=_validate,
    )


# ---------------------------------------------------------------------------
# 1b. MTP Single-Stream BF16 Residual Add + Exact Single-Cast RMSNorm
# ---------------------------------------------------------------------------


class _NemoChonkAddRmsNorm:
    """Single-stream BF16 residual add (+ optional extra_delta) + single-cast FP32 RMSNorm.

    Matches ``NemoChonkMTPDecoderLayer`` & ``NemoChonkMTP`` (``model.py:1279-1391``):
    - ``has_extra_delta=False``:
        ``residual = bf16(residual.f32 + delta.f32)``
        ``normed = bf16(residual.f32 * rsqrt(mean(residual.f32^2) + eps) * weight.f32)``
    - ``has_extra_delta=True`` (MoE MTP ``routed_out + shared_out`` -> ``+ residual`` -> ``mtp_norm``):
        ``combined = bf16(delta.f32 + extra_delta.f32)``
        ``residual = bf16(residual.f32 + combined.f32)``
        ``normed = bf16(residual.f32 * rsqrt(mean(residual.f32^2) + eps) * weight.f32)``
    """

    def __init__(self, hidden: int, has_extra_delta: bool) -> None:
        self.hidden = int(hidden)
        self.has_extra_delta = bool(has_extra_delta)
        self.packed = (self.hidden % _PACK) == 0
        self.packs = self.hidden // _PACK if self.packed else self.hidden
        self.iters = (self.packs + _THREADS - 1) // _THREADS

    @cute.jit
    def _launch(
        self,
        residual: cute.Pointer,
        delta: cute.Pointer,
        extra_delta: cute.Pointer,
        weight: cute.Pointer,
        normed: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            self.kernel(
                residual, delta, extra_delta, weight, normed, rows, eps, live_rows_ptr
            ).launch(
                grid=(rows, 1, 1),
                block=(_THREADS, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        delta: cute.Pointer,
        extra_delta: cute.Pointer,
        weight: cute.Pointer,
        normed: cute.Pointer,
        rows: Int32,
        eps: Float32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        tid = Int32(tid_u)
        if const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()

        allocator = cutlass.memory.SmemAllocator()
        red = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, _WARPS)),
            byte_alignment=16,
        )
        inv_smem = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1,)),
            byte_alignment=16,
        )

        row64 = row.to(Int64)
        if const_expr(self.packed):
            row_bytes = row64 * Int64(self.hidden * 2)
            r_base = Int64(residual.toint()) + row_bytes
            d_base = Int64(delta.toint()) + row_bytes
            e_base = Int64(extra_delta.toint()) + row_bytes
            w_base = Int64(weight.toint())
            n_base = Int64(normed.toint()) + row_bytes

            rounded = cute.make_rmem_tensor((self.iters, _PACK), Float32)
            sq_sum = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * _THREADS)
                for e in cutlass.range_constexpr(_PACK):
                    rounded[it, e] = Float32(0.0)
                if const_expr(self.packs % _THREADS == 0) or (pack < Int32(self.packs)):
                    off = pack.to(Int64) * Int64(16)
                    rw = ld_global_v4_u32(r_base + off)
                    dw = ld_global_v4_u32(d_base + off)
                    out_r = cute.make_rmem_tensor((4,), Uint32)
                    if const_expr(self.has_extra_delta):
                        ew = ld_global_v4_u32(e_base + off)
                        for w in cutlass.range_constexpr(4):
                            r0, r1 = bfloat2_to_float2_scaled(rw[w], Float32(1.0))
                            d0, d1 = bfloat2_to_float2_scaled(dw[w], Float32(1.0))
                            e0, e1 = bfloat2_to_float2_scaled(ew[w], Float32(1.0))
                            de_pair = pack_f32x2_to_bfloat2_rn(d0 + e0, d1 + e1)
                            de0, de1 = bfloat2_to_float2_scaled(de_pair, Float32(1.0))
                            res_pair = pack_f32x2_to_bfloat2_rn(r0 + de0, r1 + de1)
                            out_r[w] = res_pair
                            v0, v1 = bfloat2_to_float2_scaled(res_pair, Float32(1.0))
                            rounded[it, w * 2] = v0
                            rounded[it, w * 2 + 1] = v1
                            sq_sum += v0 * v0 + v1 * v1
                    else:
                        for w in cutlass.range_constexpr(4):
                            r0, r1 = bfloat2_to_float2_scaled(rw[w], Float32(1.0))
                            d0, d1 = bfloat2_to_float2_scaled(dw[w], Float32(1.0))
                            res_pair = pack_f32x2_to_bfloat2_rn(r0 + d0, r1 + d1)
                            out_r[w] = res_pair
                            v0, v1 = bfloat2_to_float2_scaled(res_pair, Float32(1.0))
                            rounded[it, w * 2] = v0
                            rounded[it, w * 2 + 1] = v1
                            sq_sum += v0 * v0 + v1 * v1
                    st_global_v4_u32(r_base + off, out_r[0], out_r[1], out_r[2], out_r[3])

            total = block_reduce(warp_reduce(sq_sum, _add_f32), _add_f32, red, Float32(0.0))
            if tid == Int32(0):
                inv_smem[0] = cute.math.rsqrt(
                    div_rn_f32(total, Float32(self.hidden)) + eps, fastmath=False
                )
            cute.arch.sync_threads()
            inv = Float32(inv_smem[0])

            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * _THREADS)
                if const_expr(self.packs % _THREADS == 0) or (pack < Int32(self.packs)):
                    off = pack.to(Int64) * Int64(16)
                    ww = ld_global_v4_u32(w_base + off)
                    ow = cute.make_rmem_tensor((4,), Uint32)
                    for w in cutlass.range_constexpr(4):
                        w0, w1 = bfloat2_to_float2_scaled(ww[w], Float32(1.0))
                        ow[w] = pack_f32x2_to_bfloat2_rn(
                            rounded[it, w * 2] * inv * w0,
                            rounded[it, w * 2 + 1] * inv * w1,
                        )
                    st_global_v4_u32(n_base + off, ow[0], ow[1], ow[2], ow[3])
        else:
            row_e = row64 * Int64(self.hidden)
            rounded = cute.make_rmem_tensor((self.iters,), Float32)
            sq_sum = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                col = tid + Int32(it * _THREADS)
                rv = Float32(0.0)
                if col < Int32(self.hidden):
                    c64 = col.to(Int64)
                    r_val = Float32(residual[row_e + c64])
                    d_val = Float32(delta[row_e + c64])
                    if const_expr(self.has_extra_delta):
                        d_val = _round_bf16_rn_f32(d_val + Float32(extra_delta[row_e + c64]))
                    res_bf16 = BFloat16(r_val + d_val)
                    residual[row_e + c64] = res_bf16
                    rv = Float32(res_bf16)
                rounded[it] = rv
                sq_sum += rv * rv

            total = block_reduce(warp_reduce(sq_sum, _add_f32), _add_f32, red, Float32(0.0))
            if tid == Int32(0):
                inv_smem[0] = cute.math.rsqrt(
                    div_rn_f32(total, Float32(self.hidden)) + eps, fastmath=False
                )
            cute.arch.sync_threads()
            inv = Float32(inv_smem[0])

            for it in cutlass.range_constexpr(self.iters):
                col = tid + Int32(it * _THREADS)
                if col < Int32(self.hidden):
                    c64 = col.to(Int64)
                    normed[row_e + c64] = BFloat16(rounded[it] * inv * Float32(weight[c64]))


class _AddRmsNormS:
    def __init__(self, inner: _NemoChonkAddRmsNorm) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        delta: cute.Pointer,
        weight: cute.Pointer,
        normed: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(residual, delta, delta, weight, normed, rows, eps, stream)


class _AddRmsNormSLive:
    def __init__(self, inner: _NemoChonkAddRmsNorm) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        delta: cute.Pointer,
        weight: cute.Pointer,
        normed: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(
            residual, delta, delta, weight, normed, rows, eps, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _AddRmsNormE:
    def __init__(self, inner: _NemoChonkAddRmsNorm) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        delta: cute.Pointer,
        extra_delta: cute.Pointer,
        weight: cute.Pointer,
        normed: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(residual, delta, extra_delta, weight, normed, rows, eps, stream)


class _AddRmsNormELive:
    def __init__(self, inner: _NemoChonkAddRmsNorm) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        delta: cute.Pointer,
        extra_delta: cute.Pointer,
        weight: cute.Pointer,
        normed: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(
            residual, delta, extra_delta, weight, normed, rows, eps, stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_nemochonk_add_rmsnorm_aot(
    *,
    hidden: int,
    has_extra_delta: bool = False,
    live_rows: bool = False,
) -> AotProgram:
    """MTP single-stream BF16 residual add (+ optional extra_delta) + exact single-cast RMSNorm."""
    _check_positive_int(hidden, "hidden")
    _check_bool(has_extra_delta, "has_extra_delta")
    _check_bool(live_rows, "live_rows")
    vec_align = 16 if (hidden % _PACK == 0) else 2
    inner = _NemoChonkAddRmsNorm(hidden, has_extra_delta)
    if has_extra_delta:
        callable_ = _AddRmsNormELive(inner) if live_rows else _AddRmsNormE(inner)
        ops = (
            Operand("residual", torch.bfloat16, f"[rows,{hidden}]", "inout", align=vec_align),
            Operand("delta", torch.bfloat16, f"[rows,{hidden}]", "in", align=vec_align),
            Operand("extra_delta", torch.bfloat16, f"[rows,{hidden}]", "in", align=vec_align),
            Operand("weight", torch.bfloat16, f"[{hidden}]", "in", align=vec_align),
            Operand("normed", torch.bfloat16, f"[rows,{hidden}]", "out", align=vec_align),
        )
    else:
        callable_ = _AddRmsNormSLive(inner) if live_rows else _AddRmsNormS(inner)
        ops = (
            Operand("residual", torch.bfloat16, f"[rows,{hidden}]", "inout", align=vec_align),
            Operand("delta", torch.bfloat16, f"[rows,{hidden}]", "in", align=vec_align),
            Operand("weight", torch.bfloat16, f"[{hidden}]", "in", align=vec_align),
            Operand("normed", torch.bfloat16, f"[rows,{hidden}]", "out", align=vec_align),
        )

    def _validate(s_vals) -> None:
        rows_v = int(s_vals[0])
        if rows_v < 0:
            raise ValueError(f"rows must be non-negative, got {rows_v}")
        _check_positive_f32(s_vals[1], "eps")

    suffix = "_extra" if has_extra_delta else ""
    return compile_program(
        callable_,
        name=f"nemochonk_add_rmsnorm_h{hidden}{suffix}",
        operands=with_live_rows(ops, live_rows),
        scalars=(Scalar("rows"), Scalar("eps", "float32")),
        key=("nemochonk_add_rmsnorm", 1, hidden, has_extra_delta)
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            hidden=hidden,
            has_extra_delta=has_extra_delta,
            **({"live_rows": True} if live_rows else {}),
        ),
        doc="Single-stream BF16 residual add (+ optional extra_delta) + exact single-cast FP32 RMSNorm (MTP).",
        validate_scalars=_validate,
    )


# ---------------------------------------------------------------------------
# 2. DSA FP8 Indexer Prep & Deterministic Top-K AOT programs
# ---------------------------------------------------------------------------


class _NemoChonkLayerNormBf16:
    """128-bit vectorized two-pass FP32 LayerNorm -> BF16 (``q_input_norm``) with ``live_rows``."""

    def __init__(self, hidden: int) -> None:
        self.hidden = int(hidden)
        self.packed = (self.hidden % _PACK) == 0
        self.packs = self.hidden // _PACK if self.packed else self.hidden
        self.iters = (self.packs + _THREADS - 1) // _THREADS

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            self.kernel(x, weight, bias, out, rows, eps, live_rows_ptr).launch(
                grid=(rows, 1, 1),
                block=(_THREADS, 1, 1),
                stream=stream,
            )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(x, weight, bias, out, rows, eps, stream)

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        eps: Float32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        tid = Int32(tid_u)
        if const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()

        allocator = cutlass.memory.SmemAllocator()
        red_sum = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        red_var = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        stats = allocator.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((2,)), byte_alignment=16
        )

        row64 = row.to(Int64)
        inv_d = Float32(1.0 / float(self.hidden))
        if const_expr(self.packed):
            row_bytes = row64 * Int64(self.hidden * 2)
            x_base = Int64(x.toint()) + row_bytes
            out_base = Int64(out.toint()) + row_bytes
            w_base = Int64(weight.toint())
            b_base = Int64(bias.toint())
            vals = cute.make_rmem_tensor((self.iters, _PACK), Float32)
            s_acc = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * _THREADS)
                for e in cutlass.range_constexpr(_PACK):
                    vals[it, e] = Float32(0.0)
                if const_expr(self.packs % _THREADS == 0) or (pack < Int32(self.packs)):
                    xw = ld_global_v4_u32(x_base + pack.to(Int64) * Int64(16))
                    for w in cutlass.range_constexpr(4):
                        v0, v1 = bfloat2_to_float2_scaled(xw[w], Float32(1.0))
                        vals[it, w * 2] = v0
                        vals[it, w * 2 + 1] = v1
                        s_acc += v0 + v1
            mean_total = block_reduce(
                warp_reduce(s_acc, _add_f32), _add_f32, red_sum, Float32(0.0)
            )
            if tid == Int32(0):
                stats[0] = mean_total * inv_d
            cute.arch.sync_threads()
            mean = Float32(stats[0])

            v_acc = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * _THREADS)
                if const_expr(self.packs % _THREADS == 0) or (pack < Int32(self.packs)):
                    for e in cutlass.range_constexpr(_PACK):
                        diff = vals[it, e] - mean
                        vals[it, e] = diff
                        v_acc += diff * diff
            var_total = block_reduce(
                warp_reduce(v_acc, _add_f32), _add_f32, red_var, Float32(0.0)
            )
            if tid == Int32(0):
                stats[1] = cute.math.rsqrt(var_total * inv_d + eps, fastmath=False)
            cute.arch.sync_threads()
            rstd = Float32(stats[1])

            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * _THREADS)
                if const_expr(self.packs % _THREADS == 0) or (pack < Int32(self.packs)):
                    off = pack.to(Int64) * Int64(16)
                    ww = ld_global_v4_u32(w_base + off)
                    bw = ld_global_v4_u32(b_base + off)
                    ow = cute.make_rmem_tensor((4,), Uint32)
                    for w in cutlass.range_constexpr(4):
                        w0, w1 = bfloat2_to_float2_scaled(ww[w], Float32(1.0))
                        b0, b1 = bfloat2_to_float2_scaled(bw[w], Float32(1.0))
                        ow[w] = pack_f32x2_to_bfloat2_rn(
                            vals[it, w * 2] * rstd * w0 + b0,
                            vals[it, w * 2 + 1] * rstd * w1 + b1,
                        )
                    st_global_v4_u32(out_base + off, ow[0], ow[1], ow[2], ow[3])
        else:
            row_e = row64 * Int64(self.hidden)
            vals = cute.make_rmem_tensor((self.iters,), Float32)
            s_acc = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                col = tid + Int32(it * _THREADS)
                v = Float32(0.0)
                if col < Int32(self.hidden):
                    v = Float32(x[row_e + col.to(Int64)])
                vals[it] = v
                s_acc += v
            mean_total = block_reduce(
                warp_reduce(s_acc, _add_f32), _add_f32, red_sum, Float32(0.0)
            )
            if tid == Int32(0):
                stats[0] = mean_total * inv_d
            cute.arch.sync_threads()
            mean = Float32(stats[0])
            v_acc = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                col = tid + Int32(it * _THREADS)
                if col < Int32(self.hidden):
                    diff = vals[it] - mean
                    vals[it] = diff
                    v_acc += diff * diff
            var_total = block_reduce(
                warp_reduce(v_acc, _add_f32), _add_f32, red_var, Float32(0.0)
            )
            if tid == Int32(0):
                stats[1] = cute.math.rsqrt(var_total * inv_d + eps, fastmath=False)
            cute.arch.sync_threads()
            rstd = Float32(stats[1])
            for it in cutlass.range_constexpr(self.iters):
                col = tid + Int32(it * _THREADS)
                if col < Int32(self.hidden):
                    col64 = col.to(Int64)
                    out[row_e + col64] = BFloat16(
                        vals[it] * rstd * Float32(weight[col64]) + Float32(bias[col64])
                    )


class _NemoChonkLayerNormBf16Live:
    def __init__(self, inner: _NemoChonkLayerNormBf16) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(
            x, weight, bias, out, rows, eps, stream, live_rows_ptr=live_rows_ptr
        )


def compile_nemochonk_layernorm_bf16_aot(
    *,
    hidden: int,
    live_rows: bool = False,
) -> AotProgram:
    """NoPE DSA indexer ``q_input_norm`` FP32 LayerNorm -> BF16 (weight + bias)."""
    _check_positive_int(hidden, "hidden")
    _check_bool(live_rows, "live_rows")
    vec_align = 16 if (hidden % _PACK == 0) else 2
    inner = _NemoChonkLayerNormBf16(hidden)

    def _validate(s_vals) -> None:
        rows_v = int(s_vals[0])
        if rows_v < 0:
            raise ValueError(f"rows must be non-negative, got {rows_v}")
        _check_positive_f32(s_vals[1], "eps")

    return compile_program(
        _NemoChonkLayerNormBf16Live(inner) if live_rows else inner,
        name=f"nemochonk_layernorm_bf16_h{hidden}",
        operands=with_live_rows(
            (
                Operand("x", torch.bfloat16, f"[rows,{hidden}]", "in", align=vec_align),
                Operand("weight", torch.bfloat16, f"[{hidden}]", "in", align=vec_align),
                Operand("bias", torch.bfloat16, f"[{hidden}]", "in", align=vec_align),
                Operand(
                    "out",
                    torch.bfloat16,
                    f"[rows,{hidden}]",
                    "out",
                    align=vec_align,
                    note="may alias x for in-place LayerNorm",
                ),
            ),
            live_rows,
        ),
        scalars=(Scalar("rows"), Scalar("eps", "float32")),
        key=("nemochonk_layernorm_bf16", 1, hidden)
        + (("live_rows",) if live_rows else ()),
        geometry=dict(hidden=hidden, **({"live_rows": True} if live_rows else {})),
        doc="Two-pass FP32 LayerNorm -> BF16 (matches b12x.attention.dsa_indexer.layernorm_bf16).",
        validate_scalars=_validate,
    )


class _NemoChonkIndexQQuant:
    """Per-(token, head) upward-pow2 E4M3 quant for NoPE indexer Q ``[rows, H, 128]`` + weight scaling."""

    def __init__(self, num_heads: int) -> None:
        self.num_heads = int(num_heads)

    @cute.jit
    def _launch(
        self,
        query: cute.Pointer,
        weights: cute.Pointer,
        q_fp8: cute.Pointer,
        weights_out: cute.Pointer,
        rows: Int32,
        weights_scale: Float32,
        amax_floor: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            self.kernel(
                query,
                weights,
                _as_u8_ptr(q_fp8, 16),
                weights_out,
                rows,
                weights_scale,
                amax_floor,
                live_rows_ptr,
            ).launch(
                grid=(rows, self.num_heads, 1),
                block=(32, 1, 1),
                stream=stream,
            )

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        weights: cute.Pointer,
        q_fp8: cute.Pointer,
        weights_out: cute.Pointer,
        rows: Int32,
        weights_scale: Float32,
        amax_floor: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(
            query, weights, q_fp8, weights_out, rows, weights_scale, amax_floor, stream
        )

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        weights: cute.Pointer,
        q_fp8: cute.Pointer,
        weights_out: cute.Pointer,
        rows: Int32,
        weights_scale: Float32,
        amax_floor: Float32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_u, head_u, _ = cute.arch.block_idx()
        lane_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        if const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row64 = row.to(Int64)
        head64 = Int32(head_u).to(Int64)
        lane = Int32(lane_u)

        src = (
            Int64(query.toint())
            + row64 * Int64(self.num_heads * _INDEX_HEAD_DIM * 2)
            + head64 * Int64(_INDEX_HEAD_DIM * 2)
            + lane.to(Int64) * Int64(8)
        )
        w0, w1 = ld_global_v2_u32(src)
        x0, x1 = bfloat2_to_float2_scaled(w0, Float32(1.0))
        x2, x3 = bfloat2_to_float2_scaled(w1, Float32(1.0))

        amax = fmax_f32(
            fmax_f32(fabs_f32(x0), fabs_f32(x1)),
            fmax_f32(fabs_f32(x2), fabs_f32(x3)),
        )
        for shift in cutlass.range_constexpr(5):
            amax = fmax_f32(
                amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
            )
        q_scale, q_inv = _pow2_scale_up(amax, amax_floor)
        packed = cvt_f32x4_to_e4m3x4(
            x0 * q_inv, x1 * q_inv, x2 * q_inv, x3 * q_inv
        )
        dst = (
            Int64(q_fp8.toint())
            + row64 * Int64(self.num_heads * _INDEX_HEAD_DIM)
            + head64 * Int64(_INDEX_HEAD_DIM)
            + lane.to(Int64) * Int64(4)
        )
        st_global_u32(dst, packed)
        if lane == Int32(0):
            w_idx = row64 * Int64(self.num_heads) + head64
            weights_out[w_idx] = Float32(weights[w_idx]) * q_scale * weights_scale


class _NemoChonkIndexQQuantLive:
    def __init__(self, inner: _NemoChonkIndexQQuant) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        weights: cute.Pointer,
        q_fp8: cute.Pointer,
        weights_out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        weights_scale: Float32,
        amax_floor: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(
            query,
            weights,
            q_fp8,
            weights_out,
            rows,
            weights_scale,
            amax_floor,
            stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_nemochonk_index_q_quant_aot(
    *,
    num_heads: int,
    weights_dtype: torch.dtype = torch.bfloat16,
    live_rows: bool = False,
) -> AotProgram:
    """NoPE DSA indexer Q ``[rows, H_idx, 128]`` FP8 quant + weight scaling (Nano ``H=4``, Flash ``H=8``)."""
    _check_positive_int(num_heads, "num_heads")
    if num_heads > 64:
        raise ValueError(f"num_heads must be in [1, 64], got {num_heads}")
    _check_bool(live_rows, "live_rows")
    w_align = _check_logit_dtype(weights_dtype)
    inner = _NemoChonkIndexQQuant(num_heads)

    def _validate(s_vals) -> None:
        rows_v, ws_v, af_v = int(s_vals[0]), float(s_vals[1]), float(s_vals[2])
        if rows_v < 0:
            raise ValueError(f"rows must be non-negative, got {rows_v}")
        if not math.isfinite(ws_v):
            raise ValueError(f"weights_scale must be finite, got {ws_v}")
        if not math.isfinite(af_v) or af_v < 0.0:
            raise ValueError(f"amax_floor must be finite and non-negative, got {af_v}")

    return compile_program(
        _NemoChonkIndexQQuantLive(inner) if live_rows else inner,
        name=f"nemochonk_index_q_quant_h{num_heads}",
        operands=with_live_rows(
            (
                Operand("query", torch.bfloat16, f"[rows,{num_heads},128]", "in", align=16),
                Operand("weights", weights_dtype, f"[rows,{num_heads}]", "in", align=w_align),
                Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{num_heads},128]", "out", align=16),
                Operand("weights_out", torch.float32, f"[rows,{num_heads}]", "out", align=4),
            ),
            live_rows,
        ),
        scalars=(
            Scalar("rows"),
            Scalar("weights_scale", "float32"),
            Scalar("amax_floor", "float32"),
        ),
        key=("nemochonk_index_q_quant", 1, num_heads, str(weights_dtype))
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            num_heads=num_heads,
            head_dim=_INDEX_HEAD_DIM,
            weights_dtype=str(weights_dtype).removeprefix("torch."),
            default_weights_scale=(_INDEX_HEAD_DIM * num_heads) ** -0.5,
            **({"live_rows": True} if live_rows else {}),
        ),
        doc="NoPE DSA indexer Q FP8 quant + weight scaling (matches quantize_nope_q_fp8).",
        validate_scalars=_validate,
    )


class _NemoChonkIndexKWrite:
    """Fused NoPE K LayerNorm (BF16 round) + E4M3 quant + planar 132 B/tok paged cache write."""

    def __init__(self, page_size: int) -> None:
        self.page_size = int(page_size)
        self.page_stride_bytes = self.page_size * (_INDEX_HEAD_DIM + 4)

    @cute.jit
    def _launch(
        self,
        keys: cute.Pointer,
        norm_weight: cute.Pointer,
        norm_bias: cute.Pointer,
        index_k_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        rows: Int32,
        eps: Float32,
        amax_floor: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            self.kernel(
                keys,
                norm_weight,
                norm_bias,
                index_k_cache,
                slot_mapping,
                rows,
                eps,
                amax_floor,
                live_rows_ptr,
            ).launch(
                grid=(rows, 1, 1),
                block=(32, 1, 1),
                stream=stream,
            )

    @cute.jit
    def __call__(
        self,
        keys: cute.Pointer,
        norm_weight: cute.Pointer,
        norm_bias: cute.Pointer,
        index_k_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        rows: Int32,
        eps: Float32,
        amax_floor: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(
            keys, norm_weight, norm_bias, index_k_cache, slot_mapping,
            rows, eps, amax_floor, stream,
        )

    @cute.kernel
    def kernel(
        self,
        keys: cute.Pointer,
        norm_weight: cute.Pointer,
        norm_bias: cute.Pointer,
        index_k_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        rows: Int32,
        eps: Float32,
        amax_floor: Float32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_u, _, _ = cute.arch.block_idx()
        lane_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        lane = Int32(lane_u)
        if const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()

        slot64 = slot_mapping[row].to(Int64)
        if slot64 >= Int64(0):
            row64 = row.to(Int64)
            lane_off_b = lane.to(Int64) * Int64(8)
            kw0, kw1 = ld_global_v2_u32(
                Int64(keys.toint()) + row64 * Int64(_INDEX_HEAD_DIM * 2) + lane_off_b
            )
            x0, x1 = bfloat2_to_float2_scaled(kw0, Float32(1.0))
            x2, x3 = bfloat2_to_float2_scaled(kw1, Float32(1.0))

            s_sum = x0 + x1 + x2 + x3
            for shift in cutlass.range_constexpr(5):
                s_sum += cute.arch.shuffle_sync_bfly(s_sum, offset=1 << shift)
            mean = s_sum * Float32(1.0 / float(_INDEX_HEAD_DIM))

            d0 = x0 - mean
            d1 = x1 - mean
            d2 = x2 - mean
            d3 = x3 - mean
            v_sum = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
            for shift in cutlass.range_constexpr(5):
                v_sum += cute.arch.shuffle_sync_bfly(v_sum, offset=1 << shift)
            rstd = cute.math.rsqrt(
                v_sum * Float32(1.0 / float(_INDEX_HEAD_DIM)) + eps, fastmath=False
            )

            ww0, ww1 = ld_global_v2_u32(Int64(norm_weight.toint()) + lane_off_b)
            bw0, bw1 = ld_global_v2_u32(Int64(norm_bias.toint()) + lane_off_b)
            w0, w1 = bfloat2_to_float2_scaled(ww0, Float32(1.0))
            w2, w3 = bfloat2_to_float2_scaled(ww1, Float32(1.0))
            b0, b1 = bfloat2_to_float2_scaled(bw0, Float32(1.0))
            b2, b3 = bfloat2_to_float2_scaled(bw1, Float32(1.0))

            # Round LayerNorm output to BF16 before FP8 quant (ops.py:322,756 & indexer.py:345).
            n01 = pack_f32x2_to_bfloat2_rn(d0 * rstd * w0 + b0, d1 * rstd * w1 + b1)
            n23 = pack_f32x2_to_bfloat2_rn(d2 * rstd * w2 + b2, d3 * rstd * w3 + b3)
            y0, y1 = bfloat2_to_float2_scaled(n01, Float32(1.0))
            y2, y3 = bfloat2_to_float2_scaled(n23, Float32(1.0))

            amax = fmax_f32(
                fmax_f32(fabs_f32(y0), fabs_f32(y1)),
                fmax_f32(fabs_f32(y2), fabs_f32(y3)),
            )
            for shift in cutlass.range_constexpr(5):
                amax = fmax_f32(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                )
            k_scale, k_inv = _pow2_scale_up(amax, amax_floor)
            packed = cvt_f32x4_to_e4m3x4(
                y0 * k_inv, y1 * k_inv, y2 * k_inv, y3 * k_inv
            )

            # Planar page layout (cache.rs): [page_size * 128 B E4M3 | page_size * 4 B FP32 scales].
            page_id = slot64 // Int64(self.page_size)
            slot_in_page = slot64 - page_id * Int64(self.page_size)
            page_base = Int64(index_k_cache.toint()) + page_id * Int64(self.page_stride_bytes)
            data_addr = (
                page_base
                + slot_in_page * Int64(_INDEX_HEAD_DIM)
                + lane.to(Int64) * Int64(4)
            )
            st_global_u32(data_addr, packed)
            if lane == Int32(0):
                scale_addr = (
                    page_base
                    + Int64(self.page_size * _INDEX_HEAD_DIM)
                    + slot_in_page * Int64(4)
                )
                st_global_f32(scale_addr, k_scale)


class _NemoChonkIndexKWriteLive:
    def __init__(self, inner: _NemoChonkIndexKWrite) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        keys: cute.Pointer,
        norm_weight: cute.Pointer,
        norm_bias: cute.Pointer,
        index_k_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        eps: Float32,
        amax_floor: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(
            keys,
            norm_weight,
            norm_bias,
            index_k_cache,
            slot_mapping,
            rows,
            eps,
            amax_floor,
            stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_nemochonk_index_k_write_aot(
    *,
    page_size: int = 64,
    slot_dtype: torch.dtype = torch.int32,
    live_rows: bool = False,
) -> AotProgram:
    """Fused NoPE K LayerNorm + E4M3 quant + planar 132 B/tok paged cache write (``Int64`` big-pid safe)."""
    _check_positive_int(page_size, "page_size")
    _check_bool(live_rows, "live_rows")
    slot_align = _check_slot_dtype(slot_dtype)
    inner = _NemoChonkIndexKWrite(page_size)
    page_bytes = page_size * (_INDEX_HEAD_DIM + 4)

    def _validate(s_vals) -> None:
        rows_v, af_v = int(s_vals[0]), float(s_vals[2])
        if rows_v < 0:
            raise ValueError(f"rows must be non-negative, got {rows_v}")
        _check_positive_f32(s_vals[1], "eps")
        if not math.isfinite(af_v) or af_v < 0.0:
            raise ValueError(f"amax_floor must be finite and non-negative, got {af_v}")

    return compile_program(
        _NemoChonkIndexKWriteLive(inner) if live_rows else inner,
        name=f"nemochonk_index_k_write_p{page_size}",
        operands=with_live_rows(
            (
                Operand("keys", torch.bfloat16, "[rows,128]", "in", align=16),
                Operand("norm_weight", torch.bfloat16, "[128]", "in", align=16),
                Operand("norm_bias", torch.bfloat16, "[128]", "in", align=16),
                Operand("index_k_cache", torch.uint8, f"[pool_pages,{page_bytes}]", "inout", align=16),
                Operand("slot_mapping", slot_dtype, "[rows]", "in", align=slot_align),
            ),
            live_rows,
        ),
        scalars=(
            Scalar("rows"),
            Scalar("eps", "float32"),
            Scalar("amax_floor", "float32"),
        ),
        key=("nemochonk_index_k_write", 1, page_size, str(slot_dtype))
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            page_size=page_size,
            head_dim=_INDEX_HEAD_DIM,
            record_bytes=_INDEX_HEAD_DIM + 4,
            page_bytes=page_bytes,
            slot_dtype=str(slot_dtype).removeprefix("torch."),
            **({"live_rows": True} if live_rows else {}),
        ),
        doc="Fused NoPE K LayerNorm + FP8 quant + planar 132B/tok paged cache write (matches cache.rs & layernorm_quantize_write_index_k_fp8).",
        validate_scalars=_validate,
    )


def _descriptor(shape, dtype, strides=None):
    if strides is None:
        strides, step = [], 1
        for dim in reversed(shape):
            strides.append(step)
            step *= dim
        strides = tuple(reversed(strides))
    return {"shape": tuple(shape), "strides": tuple(strides), "dtype": dtype, "alignment": 16}


def _validate_index_topk_args(
    *,
    num_heads: int,
    max_rows: int,
    max_pages: int,
    mode: str,
    topk: int,
    output_index_space: str,
    live_rows: bool = False,
) -> None:
    _check_positive_int(num_heads, "num_heads")
    if num_heads > 64:
        raise ValueError(f"num_heads must be in [1, 64], got {num_heads}")
    _check_positive_int(max_rows, "max_rows")
    _check_positive_int(max_pages, "max_pages")
    if mode not in ("decode", "prefill"):
        raise ValueError(f"mode must be 'decode' or 'prefill', got {mode!r}")
    if type(topk) is not int or topk not in (512, 1024, 2048):
        raise ValueError(f"topk must be 512, 1024, or 2048, got {topk!r}")
    if output_index_space not in ("logical", "physical"):
        raise ValueError(
            f"output_index_space must be 'logical' or 'physical', got {output_index_space!r}"
        )
    _check_bool(live_rows, "live_rows")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for mode='decode'")


@dataclass(frozen=True)
class _NarrowFusedAotScratchLayout:
    """Compact context-independent scratch layout for narrow-head fused decode AOT."""

    route: str
    supertile_tokens: int
    prefill_block_k: int
    stream_scorer_ctas: int
    max_chunks: int
    fused_pack_elements: int
    fused_state_words: int
    fused_pack_values_offset_bytes: int
    fused_pack_indices_offset_bytes: int
    fused_merge_state_offset_bytes: int
    nbytes: int


def _uses_narrow_fused_decode(
    *,
    num_heads: int,
    max_rows: int,
    mode: str,
    topk: int,
) -> bool:
    from b12x.attention.dsa_indexer._narrow_fused import (
        _NARROW_HEAD_FUSED_MAX_ROWS,
        is_narrow_head_fused_indexer,
    )

    return (
        mode == "decode"
        and int(max_rows) <= _NARROW_HEAD_FUSED_MAX_ROWS
        and is_narrow_head_fused_indexer(num_heads=int(num_heads), topk=int(topk))
    )


def _nemochonk_narrow_fused_scratch_layout(
    *,
    max_rows: int,
    topk: int,
) -> _NarrowFusedAotScratchLayout:
    from b12x.attention.dsa_indexer._narrow_fused import (
        _NARROW_AOT_GRID_CTAS,
        _NARROW_STATE_WORDS,
    )

    pack_elems = _NARROW_AOT_GRID_CTAS * int(topk)
    state_words = max(int(max_rows), 1) * _NARROW_STATE_WORDS
    cursor = 0
    pack_v_off = cursor
    cursor = align_up(cursor + pack_elems * 4, SCRATCH_ALIGN_BYTES)
    pack_i_off = cursor
    cursor = align_up(cursor + pack_elems * 4, SCRATCH_ALIGN_BYTES)
    state_off = cursor
    cursor = align_up(cursor + state_words * 4, SCRATCH_ALIGN_BYTES)
    return _NarrowFusedAotScratchLayout(
        route="paged_fused",
        supertile_tokens=0,
        prefill_block_k=0,
        stream_scorer_ctas=0,
        max_chunks=1,
        fused_pack_elements=pack_elems,
        fused_state_words=state_words,
        fused_pack_values_offset_bytes=pack_v_off,
        fused_pack_indices_offset_bytes=pack_i_off,
        fused_merge_state_offset_bytes=state_off,
        nbytes=cursor,
    )


def _nemochonk_prepared_indexer_layout(
    *,
    num_heads: int,
    max_rows: int,
    max_pages: int,
    mode: str,
    topk: int,
    output_index_space: str,
    sm_count: int | None = None,
):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer import _preparation as prep
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.attention.dsa_indexer.scratch import plan_indexer_scratch
    from b12x.preparation import detect_device

    device = torch.device("cuda", torch.cuda.current_device())
    # Deterministic tie-break & canonical ascending output order: always paged_tiled for decode.
    route = "paged_tiled" if mode == "decode" else "auto"
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=int(num_heads),
        max_q_rows=int(max_rows),
        max_page_table_width=int(max_pages),
        topk=int(topk),
        mode=mode,
        output_index_space=output_index_space,
        route=route,
    )
    operands = dict(
        q_fp8=_descriptor((max_rows, num_heads, _INDEX_HEAD_DIM), "float8_e4m3fn"),
        query_weights=_descriptor((max_rows, num_heads), "float32"),
        index_k_cache=_descriptor((max_pages, _INDEX_PAGE_BYTES), "uint8"),
        page_table=_descriptor(
            (max_rows, max_pages), "int32", (0, 1) if mode == "prefill" else None
        ),
        cache_lengths=_descriptor((max_rows,), "int32"),
        active_width=_descriptor((1,), "int32"),
        output_indices=_descriptor((max_rows, topk), "int32"),
        output_scores=None,
    )
    query = prep._query(caps, prep.invocation_from_descriptors(caps, operands=operands))
    configuration = TUNING.configure(query, device=detect_device(device).identity)
    config = configuration.default if configuration.pinned is None else configuration.pinned
    plan = plan_indexer_scratch(
        prep._scratch_caps(query, device=device, config=config),
        fused_merge=config.fused_merge,
        sm_count=sm_count,
    )
    layout = plan.layout
    if layout.route == "paged_fused":
        raise RuntimeError(
            "deterministic NemoChonk index_topk refused non-deterministic route 'paged_fused'"
        )
    return layout


def nemochonk_index_topk_scratch_bytes(
    *,
    num_heads: int,
    max_rows: int,
    max_pages: int,
    mode: str = "decode",
    topk: int = 2048,
    output_index_space: str = "logical",
) -> int:
    """Byte size of the caller-owned ``scratch`` buffer for ``compile_nemochonk_index_topk_aot``."""
    _validate_index_topk_args(
        num_heads=num_heads,
        max_rows=max_rows,
        max_pages=max_pages,
        mode=mode,
        topk=topk,
        output_index_space=output_index_space,
    )
    if _uses_narrow_fused_decode(
        num_heads=num_heads,
        max_rows=max_rows,
        mode=mode,
        topk=topk,
    ):
        return int(
            _nemochonk_narrow_fused_scratch_layout(
                max_rows=max_rows, topk=topk
            ).nbytes
        )
    layout = _nemochonk_prepared_indexer_layout(
        num_heads=num_heads,
        max_rows=max_rows,
        max_pages=max_pages,
        mode=mode,
        topk=topk,
        output_index_space=output_index_space,
    )
    if layout.route == "paged_tiled" and mode == "decode" and max_rows < 64:
        layout = _nemochonk_prepared_indexer_layout(
            num_heads=num_heads,
            max_rows=max_rows,
            max_pages=max_pages,
            mode=mode,
            topk=topk,
            output_index_space=output_index_space,
            sm_count=256,
        )
    return int(layout.nbytes)


class _NemoChonkIndexTopK:
    """Deterministic FP8 DSA scorer + tiled top-K (logical or physical output, ``Int64`` big-pid safe)."""

    def __init__(
        self,
        *,
        num_heads: int,
        max_rows: int,
        max_pages: int,
        mode: str,
        topk: int,
        output_index_space: str,
    ) -> None:
        from b12x.attention.dsa_indexer.tiled_topk import (
            _build_tiled_topk_kernel,
            _resolve_smem_candidate_capacity,
        )

        self.heads = int(num_heads)
        self.max_rows = int(max_rows)
        self.max_pages = int(max_pages)
        self.mode = mode
        self.topk = int(topk)
        self.output_index_space = output_index_space
        self.emit_physical = output_index_space == "physical"

        if _uses_narrow_fused_decode(
            num_heads=self.heads,
            max_rows=self.max_rows,
            mode=self.mode,
            topk=self.topk,
        ):
            from b12x.attention.dsa_indexer._narrow_fused import (
                _NARROW_AOT_GRID_CTAS,
                _ZeroNarrowMergeState,
                _build_narrow_head_fused_indexer_kernel,
            )

            self.layout = _nemochonk_narrow_fused_scratch_layout(
                max_rows=self.max_rows,
                topk=self.topk,
            )
            self.route = "paged_fused"
            self.runtime_tiled = False
            self.runtime_sm_count = False
            self.supertile = 0
            self.supertile_pages = 0
            self.narrow_aot_grid_ctas = int(_NARROW_AOT_GRID_CTAS)
            self.zero_merge_state = _ZeroNarrowMergeState(self.max_rows)
            self.fused = _build_narrow_head_fused_indexer_kernel(
                self.heads,
                self.topk,
                self.emit_physical,
                write_values=False,
                k_quant_page_stride=_INDEX_PAGE_BYTES,
                k_scales_row_stride=_INDEX_PAGE_BYTES // 4,
                vectorized_q_load=True,
                q_row_stride_bytes=self.heads * _INDEX_HEAD_DIM,
            )
            return

        layout = _nemochonk_prepared_indexer_layout(
            num_heads=self.heads,
            max_rows=self.max_rows,
            max_pages=self.max_pages,
            mode=self.mode,
            topk=self.topk,
            output_index_space=self.output_index_space,
        )
        self.runtime_tiled = (
            layout.route == "paged_tiled" and self.mode == "decode" and self.max_rows < 64
        )
        if self.runtime_tiled:
            layout = _nemochonk_prepared_indexer_layout(
                num_heads=self.heads,
                max_rows=self.max_rows,
                max_pages=self.max_pages,
                mode=self.mode,
                topk=self.topk,
                output_index_space=self.output_index_space,
                sm_count=256,
            )
        self.layout = layout
        self.route = layout.route
        self.runtime_sm_count = self.runtime_tiled
        self.supertile = int(layout.supertile_tokens)
        self.supertile_pages = max(1, self.supertile // _INDEX_PAGE_SIZE)

        if self.route == "packed_contiguous":
            from b12x.attention.dsa_indexer.contiguous_kernel import (
                _PREFILL512_BLOCK_K,
                _build_dsa_contiguous_prefill512_kernel,
                _build_dsa_contiguous_prefill_kernel,
            )

            self.block_k = int(layout.prefill_block_k)
            self.prefill512 = self.block_k == _PREFILL512_BLOCK_K
            self.scorer = (
                _build_dsa_contiguous_prefill512_kernel(
                    tiled_output=True, num_heads=self.heads
                )
                if self.prefill512
                else _build_dsa_contiguous_prefill_kernel(tiled_output=True)
            )
            self.gather = SharedSupertileGather(supertile_tokens=self.supertile)
        elif self.route == "paged_tiled":
            from b12x.attention.dsa_indexer.kernel import (
                _build_dsa_paged_stream_supertile_kernel,
            )

            if not layout.stream_scorer:
                raise NotImplementedError(
                    "non-streaming paged scorer is not exported for NemoChonk"
                )
            self.block_k = _PAGED_TILE_BLOCK_K
            self.scorer = _build_dsa_paged_stream_supertile_kernel(
                int(layout.stream_scorer_ctas),
                self.heads,
                _TILE_BLOCK_Q,
                _PAGED_TILE_BLOCK_K,
                _INDEX_PAGE_BYTES,
                _INDEX_PAGE_BYTES // 4,
                runtime_ctas=self.runtime_tiled,
            )
            self.active_width = WriteLiveActiveWidth()
        else:
            raise NotImplementedError(f"unsupported indexer route {self.route!r}")

        self.k_tiles = self.supertile // self.block_k
        capacity = _resolve_smem_candidate_capacity(topk=self.topk)
        # Always deterministic=True (exact lower-ID tie-break, canonical ascending order).
        # Intermediate chunks write carry values + logical indices; final chunk omits values.
        self.topk_kernels = {
            (first, is_last): _build_tiled_topk_kernel(
                _TILE_BLOCK_Q,
                self.block_k,
                self.topk,
                True,
                first,
                bool(is_last and self.emit_physical),
                1,
                capacity,
                not is_last,
                True,
            )
            for first in (True, False)
            for is_last in (True, False)
        }

    def key(self) -> tuple:
        L = self.layout
        return (
            "nemochonk_index_topk",
            1,
            self.route,
            self.heads,
            self.topk,
            self.max_rows,
            self.max_pages,
            self.supertile,
            self.output_index_space,
            L.prefill_block_k,
            L.stream_scorer_ctas,
            L.max_chunks,
            L.nbytes,
            self.runtime_sm_count,
        )

    @cute.jit
    def _ptr(
        self,
        dtype: cutlass.Constexpr,
        base: Int64,
        offset: cutlass.Constexpr,
        align: cutlass.Constexpr = 16,
    ):
        return cute.make_ptr(
            dtype, base + Int64(offset), cute.AddressSpace.gmem, assumed_align=align
        )

    @cute.jit
    def _flat(
        self,
        dtype: cutlass.Constexpr,
        base: Int64,
        offset: cutlass.Constexpr,
        size,
        align: cutlass.Constexpr = 4,
    ):
        return cute.make_tensor(
            self._ptr(dtype, base, offset, align), cute.make_layout((size,))
        )

    @cute.jit
    def __call__(
        self,
        q_fp8: cute.Pointer,
        weights: cute.Pointer,
        index_k_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_lengths: cute.Pointer,
        output_indices: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        table_width: Int32,
        table_stride: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(
            q_fp8,
            weights,
            index_k_cache,
            page_table,
            cache_lengths,
            output_indices,
            scratch,
            rows,
            table_width,
            table_stride,
            stream,
            Int32(0),
        )

    @cute.jit
    def _launch(
        self,
        q_fp8: cute.Pointer,
        weights: cute.Pointer,
        index_k_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_lengths: cute.Pointer,
        output_indices: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        table_width: Int32,
        table_stride: Int32,
        stream: cuda.CUstream,
        device_sm_count: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            L = self.layout
            base = Int64(scratch.toint())
            cache = Int64(index_k_cache.toint())
            m = rows
            topk = self.topk
            q_bytes = cute.make_tensor(
                cute.make_ptr(
                    Uint8, Int64(q_fp8.toint()), cute.AddressSpace.gmem, assumed_align=16
                ),
                cute.make_layout(
                    (m, self.heads, _INDEX_HEAD_DIM),
                    stride=(self.heads * _INDEX_HEAD_DIM, _INDEX_HEAD_DIM, 1),
                ),
            )
            w = cute.make_tensor(
                weights, cute.make_layout((m, self.heads), stride=(self.heads, 1))
            )
            lengths = cute.make_tensor(cache_lengths, cute.make_layout((m,)))
            if const_expr(self.route == "paged_fused"):
                k_quant = cute.make_tensor(
                    cute.make_ptr(
                        Uint8, cache, cute.AddressSpace.gmem, assumed_align=16
                    ),
                    cute.make_layout(
                        (Int32(1 << 30), _INDEX_PAGE_SIZE, _INDEX_HEAD_DIM),
                        stride=(_INDEX_PAGE_BYTES, _INDEX_HEAD_DIM, 1),
                    ),
                )
                k_scales = cute.make_tensor(
                    cute.make_ptr(
                        Float32,
                        cache + Int64(_INDEX_DATA_BYTES),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout(
                        (Int32(1 << 30), _INDEX_PAGE_SIZE),
                        stride=(_INDEX_PAGE_BYTES // 4, 1),
                    ),
                )
                table = cute.make_tensor(
                    page_table,
                    cute.make_layout((m, table_width), stride=(table_stride, 1)),
                )
                out_2d = cute.make_tensor(
                    output_indices, cute.make_layout((m, topk), stride=(topk, 1))
                )
                dummy_out_values = cute.make_tensor(
                    self._ptr(Float32, base, L.fused_pack_values_offset_bytes),
                    cute.make_layout((1, 1), stride=(1, 1)),
                )
                pack_values = self._flat(
                    Float32,
                    base,
                    L.fused_pack_values_offset_bytes,
                    L.fused_pack_elements,
                    align=16,
                )
                pack_indices = self._flat(
                    Int32,
                    base,
                    L.fused_pack_indices_offset_bytes,
                    L.fused_pack_elements,
                    align=16,
                )
                merge_state = self._flat(
                    Int32,
                    base,
                    L.fused_merge_state_offset_bytes,
                    L.fused_state_words,
                    align=16,
                )
                self.zero_merge_state(
                    self._ptr(Int32, base, L.fused_merge_state_offset_bytes, 16),
                    rows,
                    stream,
                    live_rows_ptr=live_rows_ptr,
                )
                self.fused(
                    q_bytes,
                    w,
                    k_quant,
                    k_scales,
                    table,
                    lengths,
                    out_2d,
                    dummy_out_values,
                    pack_values,
                    pack_indices,
                    merge_state,
                    Int32(self.narrow_aot_grid_ctas),
                    stream,
                    live_rows_ptr=live_rows_ptr,
                )
            else:
                tile_logits = self._flat(
                    Float32, base, L.tile_logits_offset_bytes, L.tile_logits_elements
                )
                live = Int32(m) * Int32(topk)
                final_values = cute.make_tensor(
                    self._ptr(Float32, base, L.topk_values_offset_bytes),
                    cute.make_layout((live,)),
                )
                final_indices = cute.make_tensor(
                    output_indices, cute.make_layout((live,))
                )
                half = self.max_rows * topk
                carry_v0 = cute.make_tensor(
                    self._ptr(Float32, base, L.candidate_values_offset_bytes),
                    cute.make_layout((live,)),
                )
                carry_v1 = cute.make_tensor(
                    self._ptr(
                        Float32, base, L.candidate_values_offset_bytes + half * 4
                    ),
                    cute.make_layout((live,)),
                )
                carry_i0 = cute.make_tensor(
                    self._ptr(Int32, base, L.candidate_indices_offset_bytes),
                    cute.make_layout((live,)),
                )
                carry_i1 = cute.make_tensor(
                    self._ptr(
                        Int32, base, L.candidate_indices_offset_bytes + half * 4
                    ),
                    cute.make_layout((live,)),
                )
                if const_expr(self.route == "packed_contiguous"):
                    table_flat = cute.make_tensor(
                        page_table, cute.make_layout((table_width,))
                    )
                    table_row_stride = Int32(0)
                else:
                    table_flat = cute.make_tensor(
                        page_table, cute.make_layout((m * table_stride,))
                    )
                    table_row_stride = table_stride
                    self.active_width(
                        self._ptr(Int32, base, L.active_width_offset_bytes, 4),
                        cache_lengths,
                        rows,
                        table_width,
                        stream,
                        live_rows_ptr=live_rows_ptr,
                    )
                dummy_desc = cute.make_tensor(
                    self._ptr(Int64, base, L.active_width_offset_bytes, 8),
                    cute.make_layout((1,)),
                )
                chunks = (table_width + Int32(self.supertile_pages - 1)) // Int32(
                    self.supertile_pages
                )
                chunk = Int32(0)
                while chunk < chunks:
                    page_begin = chunk * Int32(self.supertile_pages)
                    pages_here = table_width - page_begin
                    if pages_here > Int32(self.supertile_pages):
                        pages_here = Int32(self.supertile_pages)
                    token_begin = page_begin * Int32(_INDEX_PAGE_SIZE)
                    tokens_here = pages_here * Int32(_INDEX_PAGE_SIZE)
                    self._score(
                        q_fp8,
                        w,
                        cache,
                        q_bytes,
                        page_table,
                        lengths,
                        cache_lengths,
                        base,
                        rows,
                        table_width,
                        table_stride,
                        page_begin,
                        tile_logits,
                        dummy_desc,
                        Int32(self.supertile),
                        stream,
                        device_sm_count,
                        live_rows_ptr=live_rows_ptr,
                    )
                    is_first = chunk == Int32(0)
                    is_last = chunk == chunks - Int32(1)
                    odd = (chunk % Int32(2)) == Int32(1)
                    if is_first:
                        if is_last:
                            self._fold(
                                True,
                                True,
                                tile_logits,
                                lengths,
                                final_values,
                                final_indices,
                                final_values,
                                final_indices,
                                table_flat,
                                table_row_stride,
                                rows,
                                token_begin,
                                tokens_here,
                                Int32(self.k_tiles),
                                stream,
                                live_rows_ptr=live_rows_ptr,
                            )
                        else:
                            self._fold(
                                True,
                                False,
                                tile_logits,
                                lengths,
                                carry_v0,
                                carry_i0,
                                carry_v0,
                                carry_i0,
                                table_flat,
                                table_row_stride,
                                rows,
                                token_begin,
                                tokens_here,
                                Int32(self.k_tiles),
                                stream,
                                live_rows_ptr=live_rows_ptr,
                            )
                    else:
                        if is_last:
                            if odd:
                                self._fold(
                                    False,
                                    True,
                                    tile_logits,
                                    lengths,
                                    final_values,
                                    final_indices,
                                    carry_v0,
                                    carry_i0,
                                    table_flat,
                                    table_row_stride,
                                    rows,
                                    token_begin,
                                    tokens_here,
                                    Int32(self.k_tiles),
                                    stream,
                                    live_rows_ptr=live_rows_ptr,
                                )
                            else:
                                self._fold(
                                    False,
                                    True,
                                    tile_logits,
                                    lengths,
                                    final_values,
                                    final_indices,
                                    carry_v1,
                                    carry_i1,
                                    table_flat,
                                    table_row_stride,
                                    rows,
                                    token_begin,
                                    tokens_here,
                                    Int32(self.k_tiles),
                                    stream,
                                    live_rows_ptr=live_rows_ptr,
                                )
                        else:
                            if odd:
                                self._fold(
                                    False,
                                    False,
                                    tile_logits,
                                    lengths,
                                    carry_v1,
                                    carry_i1,
                                    carry_v0,
                                    carry_i0,
                                    table_flat,
                                    table_row_stride,
                                    rows,
                                    token_begin,
                                    tokens_here,
                                    Int32(self.k_tiles),
                                    stream,
                                    live_rows_ptr=live_rows_ptr,
                                )
                            else:
                                self._fold(
                                    False,
                                    False,
                                    tile_logits,
                                    lengths,
                                    carry_v0,
                                    carry_i0,
                                    carry_v1,
                                    carry_i1,
                                    table_flat,
                                    table_row_stride,
                                    rows,
                                    token_begin,
                                    tokens_here,
                                    Int32(self.k_tiles),
                                    stream,
                                    live_rows_ptr=live_rows_ptr,
                                )
                    chunk = chunk + Int32(1)

    @cute.jit
    def _score(
        self,
        q_fp8: cute.Pointer,
        w: cute.Tensor,
        cache: Int64,
        q_bytes: cute.Tensor,
        page_table: cute.Pointer,
        lengths: cute.Tensor,
        cache_lengths: cute.Pointer,
        base: Int64,
        rows: Int32,
        table_width: Int32,
        table_stride: Int32,
        page_begin: Int32,
        tile_logits: cute.Tensor,
        dummy_desc: cute.Tensor,
        width_tokens: Int32,
        stream: cuda.CUstream,
        device_sm_count: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        L = self.layout
        m = rows
        if const_expr(self.route == "packed_contiguous"):
            s = self.supertile
            self.gather(
                cute.make_ptr(Uint8, cache, cute.AddressSpace.gmem, assumed_align=16),
                page_table,
                cache_lengths,
                self._ptr(Uint8, base, L.gather_k_quant_offset_bytes),
                self._ptr(Uint8, base, L.gather_k_scale_offset_bytes),
                self._ptr(Int32, base, L.contiguous_lengths_offset_bytes, 4),
                self._ptr(Int32, base, L.runtime_lengths_offset_bytes, 4),
                rows,
                table_width,
                page_begin,
                stream,
            )
            q_u32 = cute.make_tensor(
                cute.make_ptr(
                    Uint32, Int64(q_fp8.toint()), cute.AddressSpace.gmem, assumed_align=16
                ),
                cute.make_layout(
                    (m, self.heads, _INDEX_HEAD_DIM // 4),
                    stride=(
                        self.heads * _INDEX_HEAD_DIM // 4,
                        _INDEX_HEAD_DIM // 4,
                        1,
                    ),
                ),
            )
            k_quant = cute.make_tensor(
                self._ptr(Uint8, base, L.gather_k_quant_offset_bytes),
                cute.make_layout((s, _INDEX_HEAD_DIM), stride=(_INDEX_HEAD_DIM, 1)),
            )
            k_scale = self._flat(Float32, base, L.gather_k_scale_offset_bytes, s)
            k_start = cute.make_tensor(
                self._ptr(Int32, base, L.contiguous_lengths_offset_bytes, 4),
                cute.make_layout((m,)),
            )
            k_end = cute.make_tensor(
                self._ptr(Int32, base, L.runtime_lengths_offset_bytes, 4),
                cute.make_layout((m,)),
            )
            dummy_out = cute.make_tensor(
                self._ptr(Float32, base, L.topk_values_offset_bytes),
                cute.make_layout((1, 1), stride=(1, 1)),
            )
            if const_expr(self.prefill512):
                self.scorer(
                    q_u32,
                    w,
                    k_quant,
                    dummy_desc,
                    k_scale,
                    k_start,
                    k_end,
                    dummy_out,
                    tile_logits,
                    rows,
                    Int32(s),
                    Int32(0),
                    Int32(self.k_tiles),
                    Int32(0),
                    stream,
                )
            else:
                dummy_blocks = cute.make_tensor(
                    self._ptr(Float32, base, L.topk_values_offset_bytes),
                    cute.make_layout((1, 1, 1), stride=(1, 1, 1)),
                )
                self.scorer(
                    q_u32,
                    w,
                    k_quant,
                    dummy_desc,
                    k_scale,
                    k_start,
                    k_end,
                    dummy_out,
                    tile_logits,
                    dummy_blocks,
                    rows,
                    Int32(s),
                    Int32(0),
                    Int32(0),
                    Int32(self.k_tiles),
                    Int32(0),
                    stream,
                )
        else:
            k_quant = cute.make_tensor(
                cute.make_ptr(Uint8, cache, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout(
                    (Int32(1 << 30), _INDEX_PAGE_SIZE, _INDEX_HEAD_DIM),
                    stride=(_INDEX_PAGE_BYTES, _INDEX_HEAD_DIM, 1),
                ),
            )
            k_scales = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    cache + Int64(_INDEX_DATA_BYTES),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout(
                    (Int32(1 << 30), _INDEX_PAGE_SIZE),
                    stride=(_INDEX_PAGE_BYTES // 4, 1),
                ),
            )
            table = cute.make_tensor(
                page_table, cute.make_layout((m, table_width), stride=(table_stride, 1))
            )
            active = cute.make_tensor(
                self._ptr(Int32, base, L.active_width_offset_bytes, 4),
                cute.make_layout((1,)),
            )
            if const_expr(self.runtime_tiled):
                self.scorer(
                    q_bytes,
                    w,
                    k_quant,
                    dummy_desc,
                    active,
                    k_scales,
                    table,
                    lengths,
                    active,
                    page_begin,
                    width_tokens,
                    tile_logits,
                    stream,
                    cute.max(
                        Int32(1),
                        (device_sm_count + Int32(self.max_rows - 1))
                        // Int32(self.max_rows),
                    ),
                    live_rows_ptr=live_rows_ptr,
                )
            else:
                self.scorer(
                    q_bytes,
                    w,
                    k_quant,
                    dummy_desc,
                    active,
                    k_scales,
                    table,
                    lengths,
                    active,
                    page_begin,
                    width_tokens,
                    tile_logits,
                    stream,
                    live_rows_ptr=live_rows_ptr,
                )

    @cute.jit
    def _fold(
        self,
        first: cutlass.Constexpr,
        is_last: cutlass.Constexpr,
        tile_logits: cute.Tensor,
        lengths: cute.Tensor,
        values: cute.Tensor,
        indices: cute.Tensor,
        carry_values: cute.Tensor,
        carry_indices: cute.Tensor,
        table_flat: cute.Tensor,
        table_row_stride: Int32,
        rows: Int32,
        token_begin: Int32,
        tokens_here: Int32,
        tiles: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        kernel = self.topk_kernels[(first, is_last)]
        if const_expr(is_last and self.emit_physical):
            kernel(
                tile_logits,
                lengths,
                lengths,
                values,
                indices,
                carry_values,
                carry_indices,
                table_flat,
                table_row_stride,
                rows,
                Int32(0),
                tiles,
                Int32(0),
                Int32(_TILE_BLOCK_Q),
                Int32(self.block_k),
                Int32(self.topk),
                token_begin,
                tokens_here,
                token_begin,
                Int32(_INDEX_PAGE_SIZE),
                Int32(1),
                Int32(0),
                stream,
                live_rows_ptr=live_rows_ptr,
            )
        else:
            kernel(
                tile_logits,
                lengths,
                lengths,
                values,
                indices,
                carry_values,
                carry_indices,
                lengths,
                Int32(0),
                rows,
                Int32(0),
                tiles,
                Int32(0),
                Int32(_TILE_BLOCK_Q),
                Int32(self.block_k),
                Int32(self.topk),
                token_begin,
                tokens_here,
                token_begin,
                Int32(1),
                Int32(1),
                Int32(0),
                stream,
                live_rows_ptr=live_rows_ptr,
            )


class _NemoChonkIndexTopKLive:
    def __init__(self, launch: _NemoChonkIndexTopK) -> None:
        self.launch = launch

    @cute.jit
    def __call__(
        self,
        q_fp8: cute.Pointer,
        weights: cute.Pointer,
        index_k_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_lengths: cute.Pointer,
        output_indices: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        table_width: Int32,
        table_stride: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.launch._launch(
            q_fp8,
            weights,
            index_k_cache,
            page_table,
            cache_lengths,
            output_indices,
            scratch,
            rows,
            table_width,
            table_stride,
            stream,
            Int32(0),
            live_rows_ptr=live_rows_ptr,
        )


class _NemoChonkIndexTopKRuntime:
    def __init__(self, launch: _NemoChonkIndexTopK) -> None:
        self.launch = launch

    @cute.jit
    def __call__(
        self,
        q_fp8: cute.Pointer,
        weights: cute.Pointer,
        index_k_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_lengths: cute.Pointer,
        output_indices: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        table_width: Int32,
        table_stride: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.launch._launch(
            q_fp8,
            weights,
            index_k_cache,
            page_table,
            cache_lengths,
            output_indices,
            scratch,
            rows,
            table_width,
            table_stride,
            stream,
            device_sm_count,
        )


class _NemoChonkIndexTopKRuntimeLive:
    def __init__(self, launch: _NemoChonkIndexTopK) -> None:
        self.launch = launch

    @cute.jit
    def __call__(
        self,
        q_fp8: cute.Pointer,
        weights: cute.Pointer,
        index_k_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_lengths: cute.Pointer,
        output_indices: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        table_width: Int32,
        table_stride: Int32,
        device_sm_count: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.launch._launch(
            q_fp8,
            weights,
            index_k_cache,
            page_table,
            cache_lengths,
            output_indices,
            scratch,
            rows,
            table_width,
            table_stride,
            stream,
            device_sm_count,
            live_rows_ptr=live_rows_ptr,
        )


def compile_nemochonk_index_topk_aot(
    *,
    num_heads: int,
    max_rows: int,
    max_pages: int,
    mode: str = "decode",
    topk: int = 2048,
    output_index_space: str = "logical",
    live_rows: bool = False,
) -> AotProgram:
    """Deterministic FP8 DSA scoring + Top-K selection (Nano ``H=4``, Flash ``H=8``, ``topk=2048``).

    Defaults ``output_index_space="logical"`` so ``output_indices`` feeds
    :func:`compile_nemochonk_sparse_mqa_aot` directly. Always enforces
    deterministic lower-ID tie-breaking and canonical ascending output order.
    """
    _validate_index_topk_args(
        num_heads=num_heads,
        max_rows=max_rows,
        max_pages=max_pages,
        mode=mode,
        topk=topk,
        output_index_space=output_index_space,
        live_rows=live_rows,
    )
    launch = _NemoChonkIndexTopK(
        num_heads=num_heads,
        max_rows=max_rows,
        max_pages=max_pages,
        mode=mode,
        topk=topk,
        output_index_space=output_index_space,
    )
    table_shape = "[table_width]" if mode == "prefill" else "[rows,table_stride]"
    operands = with_live_rows(
        (
            Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{num_heads},128]", "in", align=16),
            Operand("weights", torch.float32, f"[rows,{num_heads}]", "in", align=4),
            Operand("index_k_cache", torch.uint8, f"[pool_pages,{_INDEX_PAGE_BYTES}]", "in", align=16),
            Operand("page_table", torch.int32, table_shape, "in", align=4),
            Operand("cache_lengths", torch.int32, "[rows]", "in", align=4),
            Operand("output_indices", torch.int32, f"[rows,{topk}]", "out", align=4),
            Operand("scratch", torch.uint8, "[nemochonk_index_topk_scratch_bytes]", "scratch", align=16),
        ),
        live_rows,
    )
    scalars = (Scalar("rows"), Scalar("table_width"), Scalar("table_stride"))
    if launch.runtime_sm_count:
        callable_ = (
            _NemoChonkIndexTopKRuntimeLive(launch)
            if live_rows
            else _NemoChonkIndexTopKRuntime(launch)
        )
        scalars = scalars + (Scalar("device_sm_count"),)
    else:
        callable_ = _NemoChonkIndexTopKLive(launch) if live_rows else launch

    nbytes = int(launch.layout.nbytes)

    def _validate(s_vals) -> None:
        rows_v, tw_v, ts_v = int(s_vals[0]), int(s_vals[1]), int(s_vals[2])
        if not 0 <= rows_v <= max_rows:
            raise ValueError(f"rows {rows_v} out of range [0, {max_rows}]")
        if not 1 <= tw_v <= max_pages:
            raise ValueError(f"table_width {tw_v} out of range [1, {max_pages}]")
        if mode == "decode" and ts_v < tw_v:
            raise ValueError(f"decode table_stride {ts_v} < table_width {tw_v}")
        if mode == "prefill" and ts_v < 0:
            raise ValueError(f"table_stride must be non-negative, got {ts_v}")
        if launch.runtime_sm_count:
            sm_v = int(s_vals[3])
            ctas = max(1, (sm_v + max_rows - 1) // max_rows)
            if sm_v <= 0 or ctas > _CUDA_MAX_GRID_YZ:
                raise ValueError(
                    f"device_sm_count must be positive with gridDim.y <= {_CUDA_MAX_GRID_YZ}, got {sm_v}"
                )

    return compile_program(
        callable_,
        name=f"nemochonk_index_topk_{mode}_h{num_heads}_{output_index_space}",
        operands=operands,
        scalars=scalars,
        key=launch.key() + (("live_rows",) if live_rows else ()),
        geometry=dict(
            num_heads=num_heads,
            head_dim=_INDEX_HEAD_DIM,
            topk=topk,
            max_rows=max_rows,
            max_pages=max_pages,
            mode=mode,
            route=launch.route,
            output_index_space=output_index_space,
            deterministic=True,
            supertile_tokens=launch.supertile,
            runtime_sm_count=launch.runtime_sm_count,
            **({"live_rows": True} if live_rows else {}),
        ),
        scratch={"scratch": lambda _rows: nbytes},
        doc="Deterministic FP8 DSA indexer scoring + Top-K (Int64 big-pid safe, logical or physical output).",
        validate_scalars=_validate,
    )


# ---------------------------------------------------------------------------
# 3. NoPE Sparse / Dense MQA KV Cache Writers & Attention AOT programs
# ---------------------------------------------------------------------------


class _NemoChonkWriteBf16KvCache:
    """Paged 1024 B/tok ``[K(256) | V(256)]`` BF16 KV cache writer (``Int64`` big-pid safe, ``live_rows``)."""

    def __init__(self, page_size: int) -> None:
        self.page_size = int(page_size)
        self.page_stride_bytes = self.page_size * BF16_KV_ROW_BYTES

    @cute.jit
    def _launch(
        self,
        key: cute.Pointer,
        value: cute.Pointer,
        kv_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            self.kernel(
                key, value, _as_u8_ptr(kv_cache, 16), slot_mapping, rows, live_rows_ptr
            ).launch(
                grid=(rows, 1, 1),
                block=(64, 1, 1),
                stream=stream,
            )

    @cute.jit
    def __call__(
        self,
        key: cute.Pointer,
        value: cute.Pointer,
        kv_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(key, value, kv_cache, slot_mapping, rows, stream)

    @cute.kernel
    def kernel(
        self,
        key: cute.Pointer,
        value: cute.Pointer,
        kv_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        token_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        token = Int32(token_u)
        tid = Int32(tid_u)
        if const_expr(live_rows_ptr is not None):
            if token >= load_live_rows(rows, live_rows_ptr):
                exit_thread()

        slot64 = slot_mapping[token].to(Int64)
        if slot64 >= Int64(0):
            page_id = slot64 // Int64(self.page_size)
            slot_in_page = slot64 - page_id * Int64(self.page_size)
            dst_row = (
                Int64(kv_cache.toint())
                + page_id * Int64(self.page_stride_bytes)
                + slot_in_page * Int64(BF16_KV_ROW_BYTES)
            )
            token64 = token.to(Int64)
            if tid < Int32(32):
                off = tid.to(Int64) * Int64(16)
                w0, w1, w2, w3 = ld_global_v4_u32(
                    Int64(key.toint()) + token64 * Int64(_MQA_HEAD_DIM * 2) + off
                )
                st_global_v4_u32(dst_row + off, w0, w1, w2, w3)
            else:
                off = (tid - Int32(32)).to(Int64) * Int64(16)
                w0, w1, w2, w3 = ld_global_v4_u32(
                    Int64(value.toint()) + token64 * Int64(_MQA_HEAD_DIM * 2) + off
                )
                st_global_v4_u32(dst_row + Int64(512) + off, w0, w1, w2, w3)


class _NemoChonkWriteBf16KvCacheLive:
    def __init__(self, inner: _NemoChonkWriteBf16KvCache) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        key: cute.Pointer,
        value: cute.Pointer,
        kv_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(
            key, value, kv_cache, slot_mapping, rows, stream, live_rows_ptr=live_rows_ptr
        )


class _NemoChonkWriteFp8KvCache:
    """Paged 528 B/tok ``[256B K_e4m3 | 256B V_e4m3 | 4xF32 block-128 scales]`` FP8 KV writer."""

    def __init__(self, page_size: int) -> None:
        self.page_size = int(page_size)
        self.page_stride_bytes = self.page_size * FP8_KV_ROW_BYTES

    @cute.jit
    def _launch(
        self,
        key: cute.Pointer,
        value: cute.Pointer,
        kv_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        rows: Int32,
        scale_floor: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            amax_floor = Float32(_FP8_E4M3_MAX) * scale_floor
            self.kernel(
                key, value, kv_cache, slot_mapping, rows, amax_floor, live_rows_ptr
            ).launch(
                grid=(rows, 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.jit
    def __call__(
        self,
        key: cute.Pointer,
        value: cute.Pointer,
        kv_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        rows: Int32,
        scale_floor: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(key, value, kv_cache, slot_mapping, rows, scale_floor, stream)

    @cute.kernel
    def kernel(
        self,
        key: cute.Pointer,
        value: cute.Pointer,
        kv_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        rows: Int32,
        amax_floor: Float32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        token_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        token = Int32(token_u)
        tid = Int32(tid_u)
        if const_expr(live_rows_ptr is not None):
            if token >= load_live_rows(rows, live_rows_ptr):
                exit_thread()

        slot64 = slot_mapping[token].to(Int64)
        if slot64 >= Int64(0):
            page_id = slot64 // Int64(self.page_size)
            slot_in_page = slot64 - page_id * Int64(self.page_size)
            dst_row = (
                Int64(kv_cache.toint())
                + page_id * Int64(self.page_stride_bytes)
                + slot_in_page * Int64(FP8_KV_ROW_BYTES)
            )
            token64 = token.to(Int64)
            warp_id = tid // Int32(32)  # 0=K0, 1=K1, 2=V0, 3=V1
            lane = tid % Int32(32)

            src_k = (
                Int64(key.toint())
                + token64 * Int64(_MQA_HEAD_DIM * 2)
                + warp_id.to(Int64) * Int64(256)
            )
            src_v = (
                Int64(value.toint())
                + token64 * Int64(_MQA_HEAD_DIM * 2)
                + (warp_id - Int32(2)).to(Int64) * Int64(256)
            )
            src_base = Int64(cutlass.select_(warp_id < Int32(2), src_k, src_v))
            w0, w1 = ld_global_v2_u32(src_base + lane.to(Int64) * Int64(8))
            x0, x1 = bfloat2_to_float2_scaled(w0, Float32(1.0))
            x2, x3 = bfloat2_to_float2_scaled(w1, Float32(1.0))

            amax = fmax_f32(
                fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                fmax_f32(fabs_f32(x2), fabs_f32(x3)),
            )
            for shift in cutlass.range_constexpr(5):
                amax = fmax_f32(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                )
            scale, inv_scale = _pow2_scale_up(amax, amax_floor)
            packed = cvt_f32x4_to_e4m3x4(
                x0 * inv_scale, x1 * inv_scale, x2 * inv_scale, x3 * inv_scale
            )
            st_global_u32(
                dst_row + warp_id.to(Int64) * Int64(128) + lane.to(Int64) * Int64(4),
                packed,
            )
            if lane == Int32(0):
                st_global_f32(
                    dst_row + Int64(512) + warp_id.to(Int64) * Int64(4),
                    scale,
                )


class _NemoChonkWriteFp8KvCacheLive:
    def __init__(self, inner: _NemoChonkWriteFp8KvCache) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        key: cute.Pointer,
        value: cute.Pointer,
        kv_cache: cute.Pointer,
        slot_mapping: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        scale_floor: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(
            key,
            value,
            kv_cache,
            slot_mapping,
            rows,
            scale_floor,
            stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_nemochonk_kv_cache_write_aot(
    *,
    kv_format: str = "fp8",
    page_size: int = 64,
    slot_dtype: torch.dtype = torch.int32,
    live_rows: bool = False,
) -> AotProgram:
    """Paged NoPE MQA KV cache writer (``n_kv_heads=1, head_dim=256``) for ``'fp8'`` (528B) or ``'bf16'`` (1024B)."""
    if kv_format not in ("fp8", "bf16"):
        raise ValueError(f"kv_format must be 'fp8' or 'bf16', got {kv_format!r}")
    _check_positive_int(page_size, "page_size")
    _check_bool(live_rows, "live_rows")
    slot_align = _check_slot_dtype(slot_dtype)

    if kv_format == "bf16":
        inner = _NemoChonkWriteBf16KvCache(page_size)
        callable_ = _NemoChonkWriteBf16KvCacheLive(inner) if live_rows else inner
        operands = with_live_rows(
            (
                Operand("key", torch.bfloat16, "[rows,256]", "in", align=16),
                Operand("value", torch.bfloat16, "[rows,256]", "in", align=16),
                Operand("kv_cache", torch.bfloat16, f"[pool_pages,{page_size},512]", "inout", align=16),
                Operand("slot_mapping", slot_dtype, "[rows]", "in", align=slot_align),
            ),
            live_rows,
        )
        scalars = (Scalar("rows"),)

        def _validate(s_vals) -> None:
            if int(s_vals[0]) < 0:
                raise ValueError(f"rows must be non-negative, got {int(s_vals[0])}")

        row_bytes = BF16_KV_ROW_BYTES
    else:
        inner = _NemoChonkWriteFp8KvCache(page_size)
        callable_ = _NemoChonkWriteFp8KvCacheLive(inner) if live_rows else inner
        operands = with_live_rows(
            (
                Operand("key", torch.bfloat16, "[rows,256]", "in", align=16),
                Operand("value", torch.bfloat16, "[rows,256]", "in", align=16),
                Operand(
                    "kv_cache",
                    torch.uint8,
                    f"[pool_pages,{page_size},{FP8_KV_ROW_BYTES}]",
                    "inout",
                    align=16,
                ),
                Operand("slot_mapping", slot_dtype, "[rows]", "in", align=slot_align),
            ),
            live_rows,
        )
        scalars = (Scalar("rows"), Scalar("scale_floor", "float32"))

        def _validate(s_vals) -> None:
            rows_v, sf_v = int(s_vals[0]), float(s_vals[1])
            if rows_v < 0:
                raise ValueError(f"rows must be non-negative, got {rows_v}")
            if not math.isfinite(sf_v) or sf_v < 0.0:
                raise ValueError(f"scale_floor must be finite and non-negative, got {sf_v}")

        row_bytes = FP8_KV_ROW_BYTES

    return compile_program(
        callable_,
        name=f"nemochonk_kv_cache_write_{kv_format}_p{page_size}",
        operands=operands,
        scalars=scalars,
        key=("nemochonk_kv_cache_write", 1, kv_format, page_size, str(slot_dtype))
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            kv_format=kv_format,
            page_size=page_size,
            head_dim=_MQA_HEAD_DIM,
            row_bytes=row_bytes,
            page_bytes=page_size * row_bytes,
            slot_dtype=str(slot_dtype).removeprefix("torch."),
            **({"live_rows": True} if live_rows else {}),
        ),
        doc=f"Paged MQA KV cache writer ({kv_format}, {row_bytes} B/tok, Int64 big-pid safe; matches cache.rs).",
        validate_scalars=_validate,
    )


def _resolve_mqa_splits(mode: str, num_splits: int | None) -> int:
    if mode not in ("decode", "prefill"):
        raise ValueError(f"mode must be 'decode' or 'prefill', got {mode!r}")
    if num_splits is None:
        return _DEFAULT_DECODE_SPLITS if mode == "decode" else 1
    splits = _check_positive_int(num_splits, "num_splits")
    if splits > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            f"num_splits must be in [1, {_CUDA_MAX_GRID_YZ}], got {splits}"
        )
    return splits


def _mqa_scratch_layout(
    *, num_q_heads: int, max_rows: int, num_splits: int
) -> tuple[int, int]:
    """Return ``(partial_lse_offset_bytes, total_nbytes)`` matching ``sparse_mqa._preparation``."""
    if num_splits <= 1:
        return 0, 0
    pout_nbytes = max_rows * num_splits * num_q_heads * _MQA_HEAD_DIM * 4
    plse_offset = align_up(pout_nbytes, SCRATCH_ALIGN_BYTES)
    plse_nbytes = max_rows * num_splits * num_q_heads * 4
    total_nbytes = align_up(plse_offset + plse_nbytes, SCRATCH_ALIGN_BYTES)
    return int(plse_offset), int(total_nbytes)


def nemochonk_sparse_mqa_scratch_bytes(
    *,
    num_q_heads: int,
    max_rows: int,
    mode: str = "decode",
    num_splits: int | None = None,
) -> int:
    """Byte size of the ``scratch`` buffer for ``compile_nemochonk_sparse_mqa_aot`` (0 when ``num_splits==1``)."""
    _check_positive_int(num_q_heads, "num_q_heads")
    if num_q_heads > 128:
        raise ValueError(f"num_q_heads must be in [1, 128], got {num_q_heads}")
    _check_positive_int(max_rows, "max_rows")
    splits = _resolve_mqa_splits(mode, num_splits)
    _, total = _mqa_scratch_layout(
        num_q_heads=num_q_heads, max_rows=max_rows, num_splits=splits
    )
    return total


class _NemoChonkSparseMqaLaunch:
    """Fused AOT launcher wrapping ``_SparseMqaForwardKernel`` (+ ``_SparseMqaMergeKernel`` if split-K)."""

    def __init__(
        self,
        *,
        num_q_heads: int,
        max_rows: int,
        kv_format: str,
        selection_mode: str,
        page_size: int,
        num_splits: int,
        tile_n: int,
        has_cache_seqlens: bool,
        store_lse: bool,
        k1_layout=None,
    ) -> None:
        self.num_q_heads = int(num_q_heads)
        self.max_rows = int(max_rows)
        self.is_fp8 = kv_format == "fp8"
        self.is_dense = selection_mode == "dense"
        self.page_size = int(page_size)
        self.num_splits = int(num_splits)
        self.direct_output = self.num_splits <= 1
        self.row_stride_bytes = FP8_KV_ROW_BYTES if self.is_fp8 else BF16_KV_ROW_BYTES
        if k1_layout is not None:
            self.row_stride_bytes = k1_layout.record_bytes
        self.page_stride_bytes = self.page_size * self.row_stride_bytes
        if k1_layout is not None:
            from b12x.attention._shared.kv_int_quant import gqa_bms_page_layout
            self.page_stride_bytes = gqa_bms_page_layout(k1_layout).page_stride_bytes
        self.q_row_stride_elems = self.num_q_heads * _MQA_HEAD_DIM
        self.plse_offset, self.scratch_nbytes = _mqa_scratch_layout(
            num_q_heads=self.num_q_heads,
            max_rows=self.max_rows,
            num_splits=self.num_splits,
        )
        self.forward = _SparseMqaForwardKernel(
            num_q_heads=self.num_q_heads,
            page_size=self.page_size,
            is_fp8=self.is_fp8,
            k1_layout=k1_layout,
            is_dense=self.is_dense,
            direct_output=self.direct_output,
            tile_n=int(tile_n),
            has_cache_seqlens=bool(has_cache_seqlens),
            store_lse=bool(store_lse),
        )
        self.merge = (
            None
            if self.direct_output
            else _SparseMqaMergeKernel(
                num_q_heads=self.num_q_heads,
                num_splits=self.num_splits,
                store_lse=bool(store_lse),
            )
        )

    @cute.jit
    def _run(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        topk_indices: cute.Pointer,
        cache_seqlens: cute.Pointer,
        output: cute.Pointer,
        lse_out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        num_cache_pages: Int64,
        table_batch: Int32,
        table_width: Int32,
        topk_width: Int32,
        sm_scale: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            s_base = Int64(scratch.toint())
            pout_ptr = cute.make_ptr(
                Float32, s_base, cute.AddressSpace.gmem, assumed_align=16
            )
            plse_ptr = cute.make_ptr(
                Float32,
                s_base + Int64(self.plse_offset),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.forward(
                query,
                _as_u8_ptr(kv_cache, 16),
                block_table,
                request_ids,
                topk_indices,
                cache_seqlens,
                pout_ptr,
                plse_ptr,
                output,
                lse_out,
                num_cache_pages,
                Int64(self.page_stride_bytes),
                Int64(self.row_stride_bytes),
                table_batch.to(Int64),
                table_width.to(Int64),
                Int64(self.q_row_stride_elems),
                Int64(self.q_row_stride_elems),
                topk_width,
                sm_scale,
                rows,
                Int32(self.num_splits),
                stream,
                live_rows_ptr=live_rows_ptr,
            )
            if const_expr(not self.direct_output):
                self.merge(
                    pout_ptr,
                    plse_ptr,
                    output,
                    lse_out,
                    Int64(self.q_row_stride_elems),
                    rows,
                    stream,
                    live_rows_ptr=live_rows_ptr,
                )


class _MqaSparse:
    def __init__(self, base: _NemoChonkSparseMqaLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        topk_indices: cute.Pointer,
        cache_seqlens: cute.Pointer,
        output: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        num_cache_pages: Int64,
        table_batch: Int32,
        table_width: Int32,
        topk_width: Int32,
        sm_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        dummy_lse = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.base._run(
            query, kv_cache, block_table, request_ids, topk_indices, cache_seqlens,
            output, dummy_lse, scratch, rows, num_cache_pages, table_batch,
            table_width, topk_width, sm_scale, stream,
        )


class _MqaSparseLive:
    def __init__(self, base: _NemoChonkSparseMqaLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        topk_indices: cute.Pointer,
        cache_seqlens: cute.Pointer,
        output: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        num_cache_pages: Int64,
        table_batch: Int32,
        table_width: Int32,
        topk_width: Int32,
        sm_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        dummy_lse = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.base._run(
            query, kv_cache, block_table, request_ids, topk_indices, cache_seqlens,
            output, dummy_lse, scratch, rows, num_cache_pages, table_batch,
            table_width, topk_width, sm_scale, stream, live_rows_ptr=live_rows_ptr,
        )


class _MqaSparseLse:
    def __init__(self, base: _NemoChonkSparseMqaLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        topk_indices: cute.Pointer,
        cache_seqlens: cute.Pointer,
        output: cute.Pointer,
        lse_out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        num_cache_pages: Int64,
        table_batch: Int32,
        table_width: Int32,
        topk_width: Int32,
        sm_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            query, kv_cache, block_table, request_ids, topk_indices, cache_seqlens,
            output, lse_out, scratch, rows, num_cache_pages, table_batch,
            table_width, topk_width, sm_scale, stream,
        )


class _MqaSparseLseLive:
    def __init__(self, base: _NemoChonkSparseMqaLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        topk_indices: cute.Pointer,
        cache_seqlens: cute.Pointer,
        output: cute.Pointer,
        lse_out: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        num_cache_pages: Int64,
        table_batch: Int32,
        table_width: Int32,
        topk_width: Int32,
        sm_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            query, kv_cache, block_table, request_ids, topk_indices, cache_seqlens,
            output, lse_out, scratch, rows, num_cache_pages, table_batch,
            table_width, topk_width, sm_scale, stream, live_rows_ptr=live_rows_ptr,
        )


class _MqaDense:
    def __init__(self, base: _NemoChonkSparseMqaLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        cache_seqlens: cute.Pointer,
        output: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        num_cache_pages: Int64,
        table_batch: Int32,
        table_width: Int32,
        sm_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        dummy_lse = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.base._run(
            query, kv_cache, block_table, request_ids, request_ids, cache_seqlens,
            output, dummy_lse, scratch, rows, num_cache_pages, table_batch,
            table_width, Int32(0), sm_scale, stream,
        )


class _MqaDenseLive:
    def __init__(self, base: _NemoChonkSparseMqaLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        cache_seqlens: cute.Pointer,
        output: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        num_cache_pages: Int64,
        table_batch: Int32,
        table_width: Int32,
        sm_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        dummy_lse = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.base._run(
            query, kv_cache, block_table, request_ids, request_ids, cache_seqlens,
            output, dummy_lse, scratch, rows, num_cache_pages, table_batch,
            table_width, Int32(0), sm_scale, stream, live_rows_ptr=live_rows_ptr,
        )


class _MqaDenseLse:
    def __init__(self, base: _NemoChonkSparseMqaLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        cache_seqlens: cute.Pointer,
        output: cute.Pointer,
        lse_out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        num_cache_pages: Int64,
        table_batch: Int32,
        table_width: Int32,
        sm_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            query, kv_cache, block_table, request_ids, request_ids, cache_seqlens,
            output, lse_out, scratch, rows, num_cache_pages, table_batch,
            table_width, Int32(0), sm_scale, stream,
        )


class _MqaDenseLseLive:
    def __init__(self, base: _NemoChonkSparseMqaLaunch) -> None:
        self.base = base

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        cache_seqlens: cute.Pointer,
        output: cute.Pointer,
        lse_out: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        num_cache_pages: Int64,
        table_batch: Int32,
        table_width: Int32,
        sm_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.base._run(
            query, kv_cache, block_table, request_ids, request_ids, cache_seqlens,
            output, lse_out, scratch, rows, num_cache_pages, table_batch,
            table_width, Int32(0), sm_scale, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_nemochonk_sparse_mqa_aot(
    *,
    num_q_heads: int,
    max_rows: int,
    kv_format: str = "fp8",
    mode: str = "decode",
    selection_mode: str = "sparse",
    page_size: int = 64,
    topk: int = 2048,
    num_splits: int | None = None,
    tile_n: int = 64,
    has_cache_seqlens: bool = True,
    store_lse: bool = False,
    live_rows: bool = False,
) -> AotProgram:
    """NoPE Sparse / Dense MQA attention (``n_kv_heads=1, head_dim=256``, ``'fp8'`` 528B & ``'bf16'`` 1024B).

    Decode defaults to ``num_splits=8`` regardless of ``max_rows`` (guaranteeing
    ``m64 == m128`` bitwise invariance across ``1..=128`` live rows); prefill
    defaults to ``num_splits=1`` (0 scratch bytes). Consumes logical token indices
    directly from :func:`compile_nemochonk_index_topk_aot`.
    """
    if kv_format not in ("fp8", "bf16"):
        raise ValueError(f"kv_format must be 'fp8' or 'bf16', got {kv_format!r}")
    return _compile_sparse_mqa(
        num_q_heads=num_q_heads, max_rows=max_rows, kv_format=kv_format, mode=mode,
        selection_mode=selection_mode, page_size=page_size, topk=topk, num_splits=num_splits,
        tile_n=tile_n, has_cache_seqlens=has_cache_seqlens, store_lse=store_lse, live_rows=live_rows,
    )


def _compile_sparse_mqa(
    *,
    num_q_heads: int,
    max_rows: int,
    kv_format: str = "fp8",
    mode: str = "decode",
    selection_mode: str = "sparse",
    page_size: int = 64,
    topk: int = 2048,
    num_splits: int | None = None,
    tile_n: int = 64,
    has_cache_seqlens: bool = True,
    store_lse: bool = False,
    live_rows: bool = False,
) -> AotProgram:
    from b12x.attention._shared.gqa_int_cache import GQA_ALL_INT_FORMATS, GQA_BMS_FORMATS, integer_record_layout

    k1_layout = None
    if kv_format in GQA_ALL_INT_FORMATS:
        if kv_format in GQA_BMS_FORMATS and mode == "decode" and max_rows > 64:
            raise ValueError("BMS decode supports at most 64 rows")
        if page_size != 64:
            raise ValueError("NemoChonk K1 requires 64-token pages")
        k1_layout = integer_record_layout(1, _MQA_HEAD_DIM, _MQA_HEAD_DIM, kv_format)
    elif kv_format not in ("fp8", "bf16"):
        raise ValueError(f"unsupported MQA format {kv_format!r}")
    _check_positive_int(num_q_heads, "num_q_heads")
    if num_q_heads > 128:
        raise ValueError(f"num_q_heads must be in [1, 128], got {num_q_heads}")
    _check_positive_int(max_rows, "max_rows")
    splits = _resolve_mqa_splits(mode, num_splits)
    if selection_mode not in ("sparse", "dense"):
        raise ValueError(
            f"selection_mode must be 'sparse' or 'dense', got {selection_mode!r}"
        )
    _check_positive_int(page_size, "page_size")
    _check_positive_int(topk, "topk")
    if type(tile_n) is not int or tile_n not in (32, 64):
        raise ValueError(f"tile_n must be 32 or 64, got {tile_n!r}")
    _check_bool(has_cache_seqlens, "has_cache_seqlens")
    _check_bool(store_lse, "store_lse")
    _check_bool(live_rows, "live_rows")

    base = _NemoChonkSparseMqaLaunch(
        num_q_heads=num_q_heads,
        max_rows=max_rows,
        kv_format=kv_format,
        k1_layout=k1_layout,
        selection_mode=selection_mode,
        page_size=page_size,
        num_splits=splits,
        tile_n=tile_n,
        has_cache_seqlens=has_cache_seqlens,
        store_lse=store_lse,
    )
    is_sparse = selection_mode == "sparse"
    dispatch = {
        (True, False, False): _MqaSparse,
        (True, False, True): _MqaSparseLive,
        (True, True, False): _MqaSparseLse,
        (True, True, True): _MqaSparseLseLive,
        (False, False, False): _MqaDense,
        (False, False, True): _MqaDenseLive,
        (False, True, False): _MqaDenseLse,
        (False, True, True): _MqaDenseLseLive,
    }
    callable_ = dispatch[(is_sparse, store_lse, live_rows)](base)

    kv_operand = (
        Operand(
            "kv_cache",
            torch.uint8,
            (f"[num_cache_pages,{base.page_stride_bytes}]" if kv_format in GQA_BMS_FORMATS
             else f"[num_cache_pages,{page_size},{base.row_stride_bytes}]"),
            "in",
            align=16,
        )
        if kv_format != "bf16"
        else Operand(
            "kv_cache",
            torch.bfloat16,
            f"[num_cache_pages,{page_size},512]",
            "in",
            align=16,
        )
    )
    ops: list[Operand] = [
        Operand("query", torch.bfloat16, f"[rows,{num_q_heads},256]", "in", align=16),
        kv_operand,
        Operand("block_table", torch.int32, "[table_batch,table_width]", "in", align=4),
        Operand("request_ids", torch.int32, "[rows]", "in", align=4),
    ]
    if is_sparse:
        ops.append(
            Operand("topk_indices", torch.int32, "[rows,topk_width]", "in", align=4)
        )
    ops.extend(
        [
            Operand(
                "cache_seqlens",
                torch.int32,
                "[rows]",
                "in",
                align=4,
                note="" if has_cache_seqlens else "unused when has_cache_seqlens=False",
            ),
            Operand("output", torch.bfloat16, f"[rows,{num_q_heads},256]", "out", align=16),
        ]
    )
    if store_lse:
        ops.append(
            Operand("lse_out", torch.float32, f"[rows,{num_q_heads}]", "out", align=4)
        )
    ops.append(
        Operand(
            "scratch",
            torch.uint8,
            "[nemochonk_sparse_mqa_scratch_bytes]",
            "scratch",
            align=16,
            note="" if splits > 1 else "unused when num_splits==1",
        )
    )

    scalars: tuple[Scalar, ...] = (
        (
            Scalar("rows"),
            Scalar("num_cache_pages", "int64"),
            Scalar("table_batch"),
            Scalar("table_width"),
            Scalar("topk_width"),
            Scalar("sm_scale", "float32"),
        )
        if is_sparse
        else (
            Scalar("rows"),
            Scalar("num_cache_pages", "int64"),
            Scalar("table_batch"),
            Scalar("table_width"),
            Scalar("sm_scale", "float32"),
        )
    )

    def _validate(s_vals) -> None:
        rows_v = int(s_vals[0])
        pages_v = int(s_vals[1])
        tb_v = int(s_vals[2])
        tw_v = int(s_vals[3])
        if not 0 <= rows_v <= max_rows:
            raise ValueError(f"rows {rows_v} out of range [0, {max_rows}]")
        if pages_v <= 0:
            raise ValueError(f"num_cache_pages must be positive, got {pages_v}")
        if tb_v <= 0 or tw_v <= 0:
            raise ValueError(
                f"table_batch and table_width must be positive, got {(tb_v, tw_v)}"
            )
        if is_sparse:
            tk_v = int(s_vals[4])
            scale_v = float(s_vals[5])
            if tk_v <= 0:
                raise ValueError(f"topk_width must be positive, got {tk_v}")
        else:
            scale_v = float(s_vals[4])
        if not math.isfinite(scale_v):
            raise ValueError(f"sm_scale must be finite, got {scale_v}")

    nbytes = int(base.scratch_nbytes)
    lse_tag = "_lse" if store_lse else ""
    return compile_program(
        callable_,
        name=f"nemochonk_{selection_mode}_mqa_{kv_format.replace(':', '_')}_{mode}_h{num_q_heads}{lse_tag}",
        operands=with_live_rows(tuple(ops), live_rows),
        scalars=scalars,
        key=(
            "nemochonk_sparse_mqa",
            2,
            num_q_heads,
            max_rows,
            kv_format,
            mode,
            selection_mode,
            page_size,
            splits,
            tile_n,
            has_cache_seqlens,
            store_lse,
        )
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            num_q_heads=num_q_heads,
            num_kv_heads=1,
            head_dim=_MQA_HEAD_DIM,
            max_rows=max_rows,
            kv_format=kv_format,
            mode=mode,
            selection_mode=selection_mode,
            page_size=page_size,
            topk=topk,
            num_splits=splits,
            tile_n=tile_n,
            has_cache_seqlens=has_cache_seqlens,
            store_lse=store_lse,
            row_bytes=base.row_stride_bytes,
            page_bytes=base.page_stride_bytes,
            **({"live_rows": True} if live_rows else {}),
        ),
        scratch={"scratch": lambda _rows: nbytes},
        doc="NoPE Sparse/Dense MQA attention (matches b12x.attention.sparse_mqa; Int64 big-pid safe).",
        validate_scalars=_validate,
    )


# ---------------------------------------------------------------------------
# 4. Dense / Shared FFN `clamped_relu2` Pointwise AOT program
# ---------------------------------------------------------------------------


class _NemoChonkClampedRelu2:
    """128-bit vectorized BF16 ``(relu(clamp_scale * tanh(x / clamp_scale)))^2`` pointwise kernel.

    Matches ``families.nemochonk.ops.clamped_relu2(..., clamp_scale=16.0, round_before_relu=False)``
    (Dense FFN & MoE shared experts) and also supports ``round_before_relu=True``.
    Propagates NaN identically to ``torch.relu``, uses ``Int64`` row addressing,
    and is safe in-place (``out == x``).
    """

    def __init__(
        self, width: int, clamp_scale: float, round_before_relu: bool
    ) -> None:
        self.width = int(width)
        self.clamp_scale = float(clamp_scale)
        self.round_before_relu = bool(round_before_relu)
        self.packed = (self.width % _PACK) == 0
        self.packs = self.width // _PACK if self.packed else self.width
        self.blocks_x = (self.packs + _THREADS - 1) // _THREADS

    @cute.jit
    def _eval_one(self, val: Float32) -> Float32:
        scale = Float32(self.clamp_scale)
        clamped = scale * cute.math.tanh(div_rn_f32(val, scale), fastmath=False)
        if const_expr(self.round_before_relu):
            clamped = _round_bf16_rn_f32(clamped)
        pos = fmax_f32(clamped, Float32(0.0))
        if clamped != clamped:
            pos = clamped
        return pos * pos

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            self.kernel(x, out, rows, live_rows_ptr).launch(
                grid=(rows, self.blocks_x, 1),
                block=(_THREADS, 1, 1),
                stream=stream,
            )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(x, out, rows, stream)

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_u, bx_u, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        row = Int32(row_u)
        if const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()

        idx = Int32(bx_u) * Int32(_THREADS) + Int32(tid_u)
        row64 = row.to(Int64)
        if const_expr(self.packed):
            if const_expr(self.packs % _THREADS == 0) or (idx < Int32(self.packs)):
                byte_off = row64 * Int64(self.width * 2) + idx.to(Int64) * Int64(16)
                xw = ld_global_v4_u32(Int64(x.toint()) + byte_off)
                ow = cute.make_rmem_tensor((4,), Uint32)
                for w in cutlass.range_constexpr(4):
                    x0, x1 = bfloat2_to_float2_scaled(xw[w], Float32(1.0))
                    y0 = self._eval_one(x0)
                    y1 = self._eval_one(x1)
                    ow[w] = pack_f32x2_to_bfloat2_rn(y0, y1)
                st_global_v4_u32(
                    Int64(out.toint()) + byte_off, ow[0], ow[1], ow[2], ow[3]
                )
        else:
            if idx < Int32(self.width):
                elem_off = row64 * Int64(self.width) + idx.to(Int64)
                out[elem_off] = BFloat16(self._eval_one(Float32(x[elem_off])))


class _NemoChonkClampedRelu2Live:
    def __init__(self, inner: _NemoChonkClampedRelu2) -> None:
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.inner._launch(x, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_nemochonk_clamped_relu2_aot(
    *,
    width: int,
    clamp_scale: float = 16.0,
    round_before_relu: bool = False,
    live_rows: bool = False,
) -> AotProgram:
    """Dense / Shared FFN ``clamped_relu2`` pointwise (``round_before_relu=False`` matches ``ops.py``)."""
    _check_positive_int(width, "width")
    packs = width // _PACK if (width % _PACK == 0) else width
    blocks_x = (packs + _THREADS - 1) // _THREADS
    if blocks_x > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            f"width {width} requires gridDim.y={blocks_x} > {_CUDA_MAX_GRID_YZ}"
        )
    clamp_scale = _check_positive_f32(
        clamp_scale, "clamp_scale", require_finite_reciprocal=True
    )
    _check_bool(round_before_relu, "round_before_relu")
    _check_bool(live_rows, "live_rows")
    vec_align = 16 if (width % _PACK == 0) else 2
    inner = _NemoChonkClampedRelu2(width, clamp_scale, round_before_relu)

    def _validate(s_vals) -> None:
        if int(s_vals[0]) < 0:
            raise ValueError(f"rows must be non-negative, got {int(s_vals[0])}")

    rnd_tag = "_rnd" if round_before_relu else ""
    return compile_program(
        _NemoChonkClampedRelu2Live(inner) if live_rows else inner,
        name=f"nemochonk_clamped_relu2_w{width}{rnd_tag}",
        operands=with_live_rows(
            (
                Operand("x", torch.bfloat16, f"[rows,{width}]", "in", align=vec_align),
                Operand(
                    "out",
                    torch.bfloat16,
                    f"[rows,{width}]",
                    "out",
                    align=vec_align,
                    note="may alias x for in-place activation",
                ),
            ),
            live_rows,
        ),
        scalars=(Scalar("rows"),),
        key=("nemochonk_clamped_relu2", 1, width, clamp_scale, round_before_relu)
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            width=width,
            clamp_scale=clamp_scale,
            round_before_relu=round_before_relu,
            **({"live_rows": True} if live_rows else {}),
        ),
        doc=(
            "BF16 clamped squared-ReLU: (relu(clamp_scale * tanh(x / clamp_scale)))^2 "
            "(round_before_relu=False matches Dense/Shared FFN ops.py:343-355)."
        ),
        validate_scalars=_validate,
    )
