"""Native pointer ABIs for staged region compression and selected paged GQA.

Cache pages, selected logical positions and transaction publication belong to
callers. These adapters do not commit state or allocate Python workspaces.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
import torch

from ._common import Operand, Scalar, compile_program
from ._live_rows import with_live_rows


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


class _CompressRegionsLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, keys: cute.Pointer, logits: cute.Pointer,
                 starts: cute.Pointer, counts: cute.Pointer, output: cute.Pointer,
                 unrounded: cute.Pointer, live_rows_ptr: cute.Pointer,
                 regions: Int32, limit: Int64, stream: cuda.CUstream):
        self.inner._launch(keys, logits, starts, counts, output, unrounded,
                           regions, limit, stream, live_rows_ptr=live_rows_ptr)


class _WeightedRegionScoreLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer,
                 summaries: cute.Pointer, requests: cute.Pointer,
                 positions: cute.Pointer, scores: cute.Pointer,
                 live_rows_ptr: cute.Pointer,
                 rows: Int32, limit: Int64, stream: cuda.CUstream):
        self.inner._launch(query, weights, summaries, requests, positions, scores,
                           rows, limit, stream, live_rows_ptr=live_rows_ptr)


class _SelectedGqaLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, key_cache: cute.Pointer, value_cache: cute.Pointer,
                 k_descale: cute.Pointer, v_descale: cute.Pointer, block_table: cute.Pointer,
                 request_ids: cute.Pointer, selected_positions: cute.Pointer,
                 query_positions: cute.Pointer, partial_output: cute.Pointer,
                 partial_lse: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer,
                 num_cache_pages: Int64, table_batch: Int64, table_width: Int64,
                 softmax_scale: Float32, rows: Int32, splits: Int32, stream: cuda.CUstream):
        if (rows > Int32(0)) & (splits > Int32(0)):
            self.inner._launch(query, key_cache, value_cache, k_descale, v_descale, block_table,
                               request_ids, selected_positions, query_positions, partial_output,
                               partial_lse, output, num_cache_pages, table_batch, table_width,
                               softmax_scale, rows, splits, stream, live_rows_ptr=live_rows_ptr)


def compile_region_compress_aot(*, live_rows: bool = False):
    """Complete eight-token spans only; incomplete output slots stay untouched."""
    _validate_live_rows(live_rows)
    from b12x.attention.paged._weighted_regions import _CompressRegions

    inner = _CompressRegions()
    launch = _CompressRegionsLive(inner) if live_rows else inner
    return compile_program(launch, name="region_compress", operands=with_live_rows((
        Operand("keys", torch.bfloat16, "[tokens,256]"),
        Operand("logits", torch.bfloat16, "[tokens,256]"),
        Operand("starts", torch.int32, "[regions]", align=4),
        Operand("counts", torch.int32, "[regions] (eight or ignored)", align=4),
        Operand("output", torch.float8_e4m3fn, "[regions,256]", "inout"),
        Operand("unrounded", torch.float32, "[regions,256]", "inout")), live_rows),
        scalars=(Scalar("regions"), Scalar("limit", "int64", "raw staging token extent")),
        key=(8, 256) + (("live_rows",) if live_rows else ()),
        geometry=dict(region_tokens=8, proxy_dim=256, **({"live_rows": True} if live_rows else {})))


def compile_region_scores_aot(*, groups, capacity, live_rows: bool = False):
    """Signed F32 mixture weights; visibility excludes the current partial region."""
    _validate_live_rows(live_rows)
    from b12x.attention.paged._weighted_regions import _WeightedRegionScore

    if groups <= 0 or capacity <= 0:
        raise ValueError("provider groups and summary capacity must be positive")
    inner = _WeightedRegionScore(int(groups), int(capacity))
    launch = _WeightedRegionScoreLive(inner) if live_rows else inner
    return compile_program(launch,
        name="region_scores", operands=with_live_rows((
            Operand("query", torch.bfloat16, f"[rows,{groups},4,256]"),
            Operand("weights", torch.float32, f"[rows,{groups},4] (signed)"),
            Operand("summaries", torch.float8_e4m3fn, f"[requests,{capacity},256]"),
            Operand("requests", torch.int32, "[rows]", align=4),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("scores", torch.float32, f"[rows,{groups},{capacity}]", "out")), live_rows),
        scalars=(Scalar("rows"), Scalar("limit", "int64", "summary request extent")),
        key=(int(groups), int(capacity)) + (("live_rows",) if live_rows else ()),
        geometry=dict(groups=int(groups), capacity=int(capacity), proxy_dim=256, heads_per_group=4,
                      **({"live_rows": True} if live_rows else {})))


def compile_selected_gqa_aot(*, query_heads, kv_heads, page_rows=64,
                             selection_width=4104, selection_groups=None, head_dim=192,
                             kv_format="bf16", live_rows: bool = False):
    """BF16 or per-token/head FP8 planar pages, direct output without split scratch.

    Block tables are [requests,table_width]; table_batch=1 is the shared-table
    layout. For SWA pass selection_width=512 and selection_groups=1. The owner
    maps ring pages plus speculative staging into this read-only view. CSA uses
    per-KV-head provider selections [rows,kv_heads,4104]. Unused descales and
    split partials remain explicit ABI placeholders, matching the shared kernel.
    """
    _validate_live_rows(live_rows)
    from b12x.attention.paged.forward_extend_generic import PagedForwardKernel

    if selection_groups is None:
        selection_groups = kv_heads
    if head_dim not in (192, 256) or min(query_heads, kv_heads, page_rows, selection_width) <= 0:
        raise ValueError("positive selected GQA geometry and D192/D256 required")
    from b12x.attention._shared.gqa_int_cache import GQA_INT_FORMATS
    from b12x.attention._shared.kv_int_quant import gqa_record_layout

    if kv_format not in ("bf16", "fp8", *GQA_INT_FORMATS):
        raise ValueError("KV format must be bf16, fp8, i8, i8:i4 or i4")
    integer = kv_format in GQA_INT_FORMATS
    k_layout = v_layout = None
    if integer:
        k_fmt, _, v_fmt = kv_format.partition(":")
        k_layout = gqa_record_layout(kv_heads, head_dim, 0, k_fmt)
        v_layout = gqa_record_layout(kv_heads, head_dim, 0, v_fmt or k_fmt)
    fp8 = kv_format == "fp8"
    token_stride = int(kv_heads) * int(head_dim)
    if fp8:
        from .pointwise import fp8_kv_plane_bytes
        token_stride = fp8_kv_plane_bytes(kv_heads, head_dim)
    if integer:
        token_stride = k_layout.record_bytes
        value_stride = v_layout.record_bytes
        strides = (int(page_rows) * token_stride, token_stride, 0)
        value_strides = (int(page_rows) * value_stride, value_stride, 0)
    else:
        strides = (int(page_rows) * token_stride, token_stride, int(head_dim))
        value_stride, value_strides = token_stride, strides
    scale_offset = int(kv_heads) * int(head_dim)
    inner = PagedForwardKernel.selected_positions(q_heads=int(query_heads), kv_heads=int(kv_heads),
        kv_is_fp8=fp8, direct_output=True, kv_warps=2, page_size=int(page_rows),
        key_strides=strides, value_strides=value_strides, selection_width=int(selection_width),
        head_dim=int(head_dim), selection_groups=int(selection_groups),
        inline_scale_offsets=(scale_offset, scale_offset) if fp8 else None,
        int_layout=k_layout, int_value_layout=v_layout)
    launch = _SelectedGqaLive(inner) if live_rows else inner
    cache_dtype = torch.uint8 if fp8 or integer else torch.bfloat16
    cache_shape = (f"[num_cache_pages,{page_rows},{token_stride}]" if fp8 or integer else
                   f"[num_cache_pages,{page_rows},{kv_heads},{head_dim}]")
    value_shape = f"[num_cache_pages,{page_rows},{value_stride}]" if integer else cache_shape
    operands = with_live_rows((
        Operand("query", torch.bfloat16, f"[rows,{query_heads},{head_dim}]"),
        Operand("key_cache", cache_dtype, cache_shape),
        Operand("value_cache", cache_dtype, value_shape),
        Operand("k_descale", torch.float32, "ignored: BF16 or inline token/head descales"),
        Operand("v_descale", torch.float32, "ignored: BF16 or inline token/head descales"),
        Operand("block_table", torch.int32, "[table_batch,table_width]", align=4),
        Operand("request_ids", torch.int32, "[rows]", align=4),
        Operand("selected_positions", torch.int32,
                f"[rows,{selection_groups},{selection_width}]", align=4),
        Operand("query_positions", torch.int64, "[rows]", align=8),
        Operand("partial_output", torch.float32, "ignored for direct output"),
        Operand("partial_lse", torch.float32, "ignored for direct output"),
        Operand("output", torch.bfloat16, f"[rows,{query_heads},{head_dim}]", "out")), live_rows)
    scalars = (Scalar("num_cache_pages", "int64"), Scalar("table_batch", "int64"),
               Scalar("table_width", "int64"), Scalar("softmax_scale", "float32"),
               Scalar("rows"), Scalar("splits", note="one for direct output"))
    return compile_program(launch, name="selected_paged_gqa", operands=operands, scalars=scalars,
        key=(int(query_heads), int(kv_heads), int(page_rows), int(selection_width),
             int(selection_groups), int(head_dim), kv_format) + (("live_rows",) if live_rows else ()),
        geometry=dict(query_heads=int(query_heads), kv_heads=int(kv_heads), page_rows=int(page_rows),
                      selection_width=int(selection_width), selection_groups=int(selection_groups),
                      head_dim=int(head_dim), key_strides=strides, value_strides=value_strides,
                      kv_format=kv_format, record_bytes=token_stride * (1 if fp8 or integer else 2),
                      **({"value_record_bytes": value_stride} if integer else {}),
                      **({"live_rows": True} if live_rows else {})))
