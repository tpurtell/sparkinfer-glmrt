"""Public API for NoPE DSA Sparse MQA (BF16 1024B & native FP8 528B KV)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from b12x._lib.gating import has_cutlass_dsl
from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from . import _cute, reference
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


def scratch_specs(plan: Plan, *, device: torch.device | None = None):
    if not isinstance(plan, Plan):
        raise TypeError("scratch_specs requires a session-prepared Plan")
    state = require_prepared(plan, "attention.sparse_mqa", device)
    return state.scratch_layout.specs


def write_bf16_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write `[T, 256]` BF16 K and V into paged `[num_pages, page_size, 512]` BF16 cache."""
    if not key.is_cuda or not value.is_cuda or not kv_cache.is_cuda or not slot_mapping.is_cuda:
        raise ValueError("write_bf16_kv_cache requires CUDA tensors")
    if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16 or kv_cache.dtype != torch.bfloat16:
        raise TypeError("write_bf16_kv_cache requires torch.bfloat16 K, V, and kv_cache")
    if slot_mapping.dtype not in (torch.int32, torch.int64) or not slot_mapping.is_contiguous():
        raise TypeError("slot_mapping must be contiguous int32 or int64")
    k2 = key.reshape(-1, HEAD_DIM)
    v2 = value.reshape(-1, HEAD_DIM)
    if k2.stride(-1) != 1 or v2.stride(-1) != 1:
        raise ValueError("key and value must have unit inner stride")
    if int(k2.shape[0]) != int(slot_mapping.shape[0]) or int(v2.shape[0]) != int(slot_mapping.shape[0]):
        raise ValueError("key, value, and slot_mapping token counts must match")
    if kv_cache.ndim != 3 or int(kv_cache.shape[2]) != 2 * HEAD_DIM or int(kv_cache.stride(2)) != 1:
        raise ValueError(
            f"kv_cache must be rank-3 [num_pages, page_size, 512] with unit inner stride, got {tuple(kv_cache.shape)}"
        )
    _cute.run_write_bf16_kv(key=k2, value=v2, kv_cache=kv_cache, slot_mapping=slot_mapping)


def write_fp8_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Pack `[T, 256]` BF16 K and V into paged `[num_pages, page_size, 528]` uint8 FP8 cache."""
    if not key.is_cuda or not value.is_cuda or not kv_cache.is_cuda or not slot_mapping.is_cuda:
        raise ValueError("write_fp8_kv_cache requires CUDA tensors")
    if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        raise TypeError("write_fp8_kv_cache requires torch.bfloat16 K and V")
    if kv_cache.dtype != torch.uint8:
        raise TypeError(f"write_fp8_kv_cache requires torch.uint8 kv_cache, got {kv_cache.dtype}")
    if slot_mapping.dtype not in (torch.int32, torch.int64) or not slot_mapping.is_contiguous():
        raise TypeError("slot_mapping must be contiguous int32 or int64")
    k2 = key.reshape(-1, HEAD_DIM)
    v2 = value.reshape(-1, HEAD_DIM)
    if k2.stride(-1) != 1 or v2.stride(-1) != 1:
        raise ValueError("key and value must have unit inner stride")
    if int(k2.shape[0]) != int(slot_mapping.shape[0]) or int(v2.shape[0]) != int(slot_mapping.shape[0]):
        raise ValueError("key, value, and slot_mapping token counts must match")
    if kv_cache.ndim != 3 or int(kv_cache.shape[2]) != FP8_KV_ROW_BYTES or int(kv_cache.stride(2)) != 1:
        raise ValueError(
            f"kv_cache must be rank-3 [num_pages, page_size, {FP8_KV_ROW_BYTES}] with unit inner stride, "
            f"got {tuple(kv_cache.shape)}"
        )
    _cute.run_write_fp8_kv(
        key=k2,
        value=v2,
        kv_cache=kv_cache,
        slot_mapping=slot_mapping,
        scale_floor=float(scale_floor),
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

    if output.device != caps.device or output.dtype != torch.bfloat16 or tuple(output.shape) != (rows, h_q, HEAD_DIM):
        raise ValueError(f"output must be bfloat16 {(rows, h_q, HEAD_DIM)} on {caps.device}")
    if int(output.stride(2)) != 1 or int(output.stride(1)) != HEAD_DIM:
        raise ValueError("output must have contiguous [num_q_heads, 256] rows")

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
    elif lse_out is not None:
        raise ValueError("lse_out provided for plan with store_lse=False")

    if caps.has_live_rows:
        if live_rows is None or live_rows.device != caps.device or live_rows.dtype != torch.int32 or live_rows.numel() != 1 or not live_rows.is_contiguous():
            raise ValueError("live_rows must be contiguous 1-element int32 CUDA tensor")
    elif live_rows is not None:
        raise ValueError("live_rows provided for plan with has_live_rows=False")

    pout, plse = state.slice_scratch(scratch, rows=rows)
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
    del device
    return has_cutlass_dsl()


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
    "write_bf16_kv_cache",
    "write_fp8_kv_cache",
    "reference",
    "is_supported",
    "clear_caches",
]
