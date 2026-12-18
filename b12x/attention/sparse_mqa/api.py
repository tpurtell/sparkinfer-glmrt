"""Public API for NoPE DSA Sparse MQA (BF16 1024B & native FP8 528B KV)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from b12x._lib.gating import default_is_supported
from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from . import META, _cute, reference
from ._cute import FP8_KV_ROW_BYTES, HEAD_DIM
from ._preparation import Caps
from ._preparation import plan_sparse_mqa as plan
from ._tuning import SparseMqaConfig, SparseMqaQuery


@dataclass(frozen=True, kw_only=True)
class Binding:
    """Bound live tensors for one immutable prepared Sparse MQA plan."""

    plan: Plan
    query: torch.Tensor
    kv_cache: torch.Tensor
    block_table: torch.Tensor
    request_ids: torch.Tensor
    topk_indices: torch.Tensor | None
    cache_seqlens: torch.Tensor | None
    partial_output: torch.Tensor | None
    partial_lse: torch.Tensor | None
    output: torch.Tensor
    lse_out: torch.Tensor | None
    sm_scale: float
    live_rows: torch.Tensor | None = None


def _as_kv_2d(tensor: torch.Tensor, *, name: str) -> torch.Tensor:
    """Return a zero-copy `[T, 256]` view of `[T, 256]` or `[T, 1, 256]` K/V tensors."""
    if tensor.ndim == 2 and int(tensor.shape[1]) == HEAD_DIM:
        return tensor
    if tensor.ndim == 3 and int(tensor.shape[1]) == 1 and int(tensor.shape[2]) == HEAD_DIM:
        return tensor.squeeze(1)
    raise ValueError(
        f"{name} must have shape [T, {HEAD_DIM}] or [T, 1, {HEAD_DIM}], got {tuple(tensor.shape)}"
    )


def _require_aligned_2d(tensor: torch.Tensor, *, name: str, align_bytes: int) -> None:
    esize = tensor.element_size()
    row_stride_bytes = int(tensor.stride(0)) * esize
    if tensor.data_ptr() % align_bytes != 0 or row_stride_bytes % align_bytes != 0:
        raise ValueError(
            f"{name} requires {align_bytes}-byte aligned data_ptr and row stride, "
            f"got ptr={tensor.data_ptr():#x}, stride={tensor.stride()}, elem_bytes={esize}"
        )


def _require_aligned_kv_cache(kv_cache: torch.Tensor, *, align_bytes: int = 16) -> None:
    esize = kv_cache.element_size()
    page_stride_bytes = int(kv_cache.stride(0)) * esize
    row_stride_bytes = int(kv_cache.stride(1)) * esize
    if (
        kv_cache.data_ptr() % align_bytes != 0
        or page_stride_bytes % align_bytes != 0
        or row_stride_bytes % align_bytes != 0
    ):
        raise ValueError(
            f"kv_cache requires {align_bytes}-byte aligned data_ptr, page stride, and row stride, "
            f"got ptr={kv_cache.data_ptr():#x}, stride={kv_cache.stride()}, elem_bytes={esize}"
        )


def scratch_specs(plan: Plan, *, device: torch.device | None = None):
    if not isinstance(plan, Plan):
        raise TypeError("scratch_specs requires a session-prepared Plan")
    state = require_prepared(plan, "attention.sparse_mqa", device)
    return state.scratch_layout.specs


def warm_kv_writers(
    *,
    page_size: int = 64,
    slot_dtype: torch.dtype = torch.int32,
    kv_format: str | None = None,
    device: torch.device | str | int | None = None,
) -> None:
    """Precompile paged KV writer kernel(s) before frozen kernel resolution / CUDA graph capture."""
    if int(page_size) <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if slot_dtype not in (torch.int32, torch.int64):
        raise TypeError(f"slot_dtype must be int32 or int64, got {slot_dtype}")
    if kv_format not in (None, "bf16", "fp8"):
        raise ValueError(f"kv_format must be None, 'bf16', or 'fp8', got {kv_format!r}")
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else (torch.device("cuda", device) if isinstance(device, int) else torch.device(device))
    )
    if kv_format in (None, "bf16"):
        _cute.compile_write_bf16_kv(page_size=int(page_size), slot_dtype=slot_dtype, device=dev)
    if kv_format in (None, "fp8"):
        _cute.compile_write_fp8_kv(page_size=int(page_size), slot_dtype=slot_dtype, device=dev)


def write_bf16_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write `[T, 256]` BF16 K and V into paged `[num_pages, page_size, 512]` BF16 cache.

    Compiles lazily on first `(page_size, slot_dtype, device)` use; call
    ``warm_kv_writers(...)`` ahead of ``kernel_resolution_guard("frozen")`` or
    CUDA graph capture.
    """
    if not key.is_cuda or not value.is_cuda or not kv_cache.is_cuda or not slot_mapping.is_cuda:
        raise ValueError("write_bf16_kv_cache requires CUDA tensors")
    if key.device != kv_cache.device or value.device != kv_cache.device or slot_mapping.device != kv_cache.device:
        raise ValueError("write_bf16_kv_cache requires all tensors on the same CUDA device")
    if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16 or kv_cache.dtype != torch.bfloat16:
        raise TypeError("write_bf16_kv_cache requires torch.bfloat16 K, V, and kv_cache")
    if slot_mapping.dtype not in (torch.int32, torch.int64) or slot_mapping.ndim != 1 or not slot_mapping.is_contiguous():
        raise TypeError("slot_mapping must be contiguous 1D int32 or int64")
    k2 = _as_kv_2d(key, name="key")
    v2 = _as_kv_2d(value, name="value")
    if int(k2.stride(1)) != 1 or int(v2.stride(1)) != 1:
        raise ValueError("key and value must have unit inner stride")
    if int(k2.shape[0]) != int(slot_mapping.shape[0]) or int(v2.shape[0]) != int(slot_mapping.shape[0]):
        raise ValueError("key, value, and slot_mapping token counts must match")
    if kv_cache.ndim != 3 or int(kv_cache.shape[2]) != 2 * HEAD_DIM or int(kv_cache.stride(2)) != 1:
        raise ValueError(
            f"kv_cache must be rank-3 [num_pages, page_size, 512] with unit inner stride, got {tuple(kv_cache.shape)}"
        )
    _require_aligned_2d(k2, name="key", align_bytes=16)
    _require_aligned_2d(v2, name="value", align_bytes=16)
    _require_aligned_kv_cache(kv_cache, align_bytes=16)
    _cute.run_write_bf16_kv(key=k2, value=v2, kv_cache=kv_cache, slot_mapping=slot_mapping)


def write_fp8_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Pack `[T, 256]` BF16 K and V into paged `[num_pages, page_size, 528]` uint8 FP8 cache.

    Compiles lazily on first `(page_size, slot_dtype, device)` use; call
    ``warm_kv_writers(...)`` ahead of ``kernel_resolution_guard("frozen")`` or
    CUDA graph capture.
    """
    sf = float(scale_floor)
    if not math.isfinite(sf) or sf < 0.0:
        raise ValueError(f"Expected finite non-negative scale_floor, got {scale_floor!r}")
    if not key.is_cuda or not value.is_cuda or not kv_cache.is_cuda or not slot_mapping.is_cuda:
        raise ValueError("write_fp8_kv_cache requires CUDA tensors")
    if key.device != kv_cache.device or value.device != kv_cache.device or slot_mapping.device != kv_cache.device:
        raise ValueError("write_fp8_kv_cache requires all tensors on the same CUDA device")
    if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        raise TypeError("write_fp8_kv_cache requires torch.bfloat16 K and V")
    if kv_cache.dtype != torch.uint8:
        raise TypeError(f"write_fp8_kv_cache requires torch.uint8 kv_cache, got {kv_cache.dtype}")
    if slot_mapping.dtype not in (torch.int32, torch.int64) or slot_mapping.ndim != 1 or not slot_mapping.is_contiguous():
        raise TypeError("slot_mapping must be contiguous 1D int32 or int64")
    k2 = _as_kv_2d(key, name="key")
    v2 = _as_kv_2d(value, name="value")
    if int(k2.stride(1)) != 1 or int(v2.stride(1)) != 1:
        raise ValueError("key and value must have unit inner stride")
    if int(k2.shape[0]) != int(slot_mapping.shape[0]) or int(v2.shape[0]) != int(slot_mapping.shape[0]):
        raise ValueError("key, value, and slot_mapping token counts must match")
    if kv_cache.ndim != 3 or int(kv_cache.shape[2]) != FP8_KV_ROW_BYTES or int(kv_cache.stride(2)) != 1:
        raise ValueError(
            f"kv_cache must be rank-3 [num_pages, page_size, {FP8_KV_ROW_BYTES}] with unit inner stride, "
            f"got {tuple(kv_cache.shape)}"
        )
    _require_aligned_2d(k2, name="key", align_bytes=8)
    _require_aligned_2d(v2, name="value", align_bytes=8)
    _require_aligned_kv_cache(kv_cache, align_bytes=16)
    _cute.run_write_fp8_kv(
        key=k2,
        value=v2,
        kv_cache=kv_cache,
        slot_mapping=slot_mapping,
        scale_floor=sf,
    )


def bind(
    plan: Plan,
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    output: torch.Tensor,
    topk_indices: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor] | None = None,
    lse_out: torch.Tensor | None = None,
    sm_scale: float | None = None,
    live_rows: torch.Tensor | None = None,
) -> Binding:
    """Validate and bind live tensors to a session-prepared Sparse MQA plan."""
    if not isinstance(plan, Plan):
        raise TypeError("bind requires a session-prepared Plan")
    state = require_prepared(plan, "attention.sparse_mqa", q.device)
    caps = state.caps

    if q.device != caps.device or q.dtype != torch.bfloat16 or q.ndim != 3:
        raise ValueError("q must be CUDA bfloat16 [rows, num_q_heads, 256]")
    rows, h_q, d = map(int, q.shape)
    if h_q != caps.num_q_heads or d != HEAD_DIM:
        raise ValueError(f"q shape {tuple(q.shape)} incompatible with heads={caps.num_q_heads}, head_dim={HEAD_DIM}")
    if rows > caps.max_q_rows:
        raise ValueError(f"q rows {rows} exceeds planned max_q_rows {caps.max_q_rows}")
    if int(q.stride(2)) != 1 or int(q.stride(1)) != HEAD_DIM:
        raise ValueError("q must have contiguous [num_q_heads, 256] rows")
    _require_aligned_2d(q, name="q", align_bytes=16)

    if output.device != caps.device or output.dtype != torch.bfloat16 or tuple(output.shape) != (rows, h_q, HEAD_DIM):
        raise ValueError(f"output must be bfloat16 {(rows, h_q, HEAD_DIM)} on {caps.device}")
    if int(output.stride(2)) != 1 or int(output.stride(1)) != HEAD_DIM:
        raise ValueError("output must have contiguous [num_q_heads, 256] rows")
    _require_aligned_2d(output, name="output", align_bytes=8)

    if kv_cache.device != caps.device or kv_cache.ndim != 3 or int(kv_cache.stride(2)) != 1:
        raise ValueError("kv_cache must be rank-3 on plan device with unit inner stride")
    if int(kv_cache.shape[1]) != caps.page_size:
        raise ValueError(f"kv_cache page_size {kv_cache.shape[1]} != planned {caps.page_size}")
    if caps.kv_format == "bf16":
        if kv_cache.dtype != torch.bfloat16 or int(kv_cache.shape[2]) != 2 * HEAD_DIM:
            raise ValueError("BF16 kv_cache must be bfloat16 [num_pages, page_size, 512]")
    else:
        if kv_cache.dtype != torch.uint8 or int(kv_cache.shape[2]) != FP8_KV_ROW_BYTES:
            raise ValueError(f"FP8 kv_cache must be uint8 [num_pages, page_size, {FP8_KV_ROW_BYTES}]")
    _require_aligned_kv_cache(kv_cache, align_bytes=16)

    if block_table.device != caps.device or block_table.dtype != torch.int32 or block_table.ndim != 2 or not block_table.is_contiguous():
        raise ValueError("block_table must be contiguous int32 [num_reqs, max_blocks]")
    if request_ids.device != caps.device or request_ids.dtype != torch.int32 or tuple(request_ids.shape) != (rows,) or not request_ids.is_contiguous():
        raise ValueError(f"request_ids must be contiguous int32 ({rows},)")

    if caps.selection_mode == "sparse":
        if topk_indices is None:
            raise ValueError("sparse selection_mode requires topk_indices")
        if topk_indices.device != caps.device or topk_indices.dtype != torch.int32 or topk_indices.ndim != 2 or not topk_indices.is_contiguous():
            raise ValueError("topk_indices must be contiguous int32 [rows, topk]")
        if int(topk_indices.shape[0]) != rows or int(topk_indices.shape[1]) <= 0:
            raise ValueError(f"invalid topk_indices shape {tuple(topk_indices.shape)} for rows={rows}")
    elif topk_indices is not None:
        raise ValueError("dense selection_mode does not accept topk_indices")

    if caps.has_cache_seqlens:
        if cache_seqlens is None or cache_seqlens.device != caps.device or cache_seqlens.dtype != torch.int32 or tuple(cache_seqlens.shape) != (rows,) or not cache_seqlens.is_contiguous():
            raise ValueError(f"cache_seqlens must be contiguous int32 ({rows},)")
    elif cache_seqlens is not None:
        raise ValueError("cache_seqlens provided for plan with has_cache_seqlens=False")

    if caps.store_lse:
        if lse_out is None or lse_out.device != caps.device or lse_out.dtype != torch.float32 or tuple(lse_out.shape) != (rows, h_q) or not lse_out.is_contiguous():
            raise ValueError(f"lse_out must be contiguous float32 {(rows, h_q)}")
        if lse_out.data_ptr() % 4 != 0:
            raise ValueError(f"lse_out must be 4-byte aligned, got ptr={lse_out.data_ptr():#x}")
    elif lse_out is not None:
        raise ValueError("lse_out provided for plan with store_lse=False")

    if caps.has_live_rows:
        if live_rows is None or live_rows.device != caps.device or live_rows.dtype != torch.int32 or live_rows.numel() != 1 or not live_rows.is_contiguous():
            raise ValueError("live_rows must be contiguous 1-element int32 CUDA tensor")
        if live_rows.data_ptr() % 4 != 0:
            raise ValueError(f"live_rows must be 4-byte aligned, got ptr={live_rows.data_ptr():#x}")
    elif live_rows is not None:
        raise ValueError("live_rows provided for plan with has_live_rows=False")

    pout, plse = state.slice_scratch(scratch, rows=rows)
    if caps.num_splits > 1:
        if pout is None or not pout.is_contiguous() or pout.data_ptr() % 16 != 0:
            raise ValueError(
                "partial_output requires 16-byte aligned contiguous storage, "
                f"got ptr={0 if pout is None else pout.data_ptr():#x}"
            )
        if plse is None or not plse.is_contiguous() or plse.data_ptr() % 4 != 0:
            raise ValueError(
                "partial_lse requires 4-byte aligned contiguous storage, "
                f"got ptr={0 if plse is None else plse.data_ptr():#x}"
            )
    scale = (HEAD_DIM ** -0.5) if sm_scale is None else float(sm_scale)
    return Binding(
        plan=plan,
        query=q,
        kv_cache=kv_cache,
        block_table=block_table,
        request_ids=request_ids,
        topk_indices=topk_indices,
        cache_seqlens=cache_seqlens,
        partial_output=pout,
        partial_lse=plse,
        output=output,
        lse_out=lse_out,
        sm_scale=scale,
        live_rows=live_rows,
    )


def run(binding: Binding) -> torch.Tensor:
    """Execute one bound Sparse MQA invocation without runtime kernel resolution."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be sparse_mqa.Binding")
    state = require_prepared(binding.plan, "attention.sparse_mqa", binding.query.device)
    _cute.run_forward_and_merge(
        forward_compiled=state.forward_compiled,
        merge_compiled=state.merge_compiled,
        query=binding.query,
        kv_cache=binding.kv_cache,
        block_table=binding.block_table,
        request_ids=binding.request_ids,
        topk_indices=binding.topk_indices,
        cache_seqlens=binding.cache_seqlens,
        partial_output=binding.partial_output,
        partial_lse=binding.partial_lse,
        output=binding.output,
        lse_out=binding.lse_out,
        sm_scale=binding.sm_scale,
        num_splits=state.caps.num_splits,
        live_rows=binding.live_rows,
    )
    return binding.output


def is_supported(device=None) -> bool:
    """True on SM120/SM121 with nvidia-cutlass-dsl >= 4.6.0."""
    return default_is_supported(device, requires=META.requires)


def clear_caches() -> None:
    _cute.clear_caches()


__all__ = [
    "Caps",
    "Plan",
    "Binding",
    "SparseMqaConfig",
    "SparseMqaQuery",
    "FP8_KV_ROW_BYTES",
    "HEAD_DIM",
    "plan",
    "bind",
    "run",
    "scratch_specs",
    "warm_kv_writers",
    "write_bf16_kv_cache",
    "write_fp8_kv_cache",
    "reference",
    "is_supported",
    "clear_caches",
]
