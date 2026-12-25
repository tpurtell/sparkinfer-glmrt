"""Dense Qwen hybrid attention, sharing Flash Next GDN and Q/gate/RoPE kernels.

No mHC, PLE, QSA or expert geometry is fabricated. Full attention traverses all
causal KV pages, not a selected-position list. BF16 weights remain native;
9B GDN norm weights remain FP32 and 27B norm weights remain BF16.
"""
from __future__ import annotations

from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x.attention._shared.gqa_bms_rht128 import (
    rht_bms_head_strided32,
    rotated_bms_base_format,
    rotated_bms_rotates_k,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS, GQA_BMS_FORMATS, integer_page_layout,
)
from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS
from b12x.attention._shared.rht128 import RHT_LAYOUT_VERSION

from ._common import QWEN35_9B, QwenDenseGeometry, Operand, Scalar, compile_program
from ._fp8_weights import projection
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._mimo_kernels import LOG2_E, MAX_SPLITS, MimoGqaAttention, MimoRowSplitMerge, MimoSplitMerge
from ._qwen4_attention_kernels import Qwen4AttnPost
from ._qwen4_kernels import Qwen4Add, Qwen4HcNorm, Qwen4SwiGLU
from .gqa_bms_seal import validate_launch_rows_stride, validate_staging_slot_stride
from .pointwise import _view
from .qwen4_attention import compile_qwen4_attn_o_aot, compile_qwen4_attn_projection_aot
from .qwen4_gdn import compile_qwen4_gdn_aot, compile_qwen4_gdn_commit_aot


def _align(n: int) -> int:
    return (int(n) + 1023) // 1024 * 1024


def _rows(max_rows: int) -> int:
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    return int(max_rows)


def _check_dense_kv_format(g: QwenDenseGeometry, kv_format: str) -> tuple[int, int, bool]:
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in dense Qwen"
        )
    record_bytes = g.kv_record_bytes(kv_format)
    is_bms = kv_format in GQA_BMS_FORMATS
    if is_bms and g.page_rows != KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"dense Qwen BMS kv_format {kv_format!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
            f"got {g.page_rows}"
        )
    page_stride_bytes = g.kv_page_stride_bytes(kv_format)
    return record_bytes, page_stride_bytes, is_bms


def _bms_post_scalar_validator(min_channels: int):
    def _validate(vals) -> None:
        _, slot_stride, launch_stride = vals
        validate_staging_slot_stride(slot_stride)
        validate_launch_rows_stride(launch_stride, min_channels=min_channels)

    return _validate


def compile_qwen_dense_gdn_aot(g: QwenDenseGeometry = QWEN35_9B, *, max_rows: int,
                               norm_dtype: torch.dtype, decode: bool | None = None):
    """Native BF16 projections and SiLU output, preserving the norm tensor dtype.

    Packed projection rows are [qkv, z, b, a], exactly as the shared GDN ABI.
    norm_dtype must come from the tensor header, not from hidden width.
    """
    program = compile_qwen4_gdn_aot(g, max_rows=max_rows, activation="silu", norm_dtype=norm_dtype,
                                     decode=_dense_decode(max_rows, decode))
    return replace(program, name="qwen_dense_gdn", geometry={
        **program.geometry, "output_gate": "silu", "norm_dtype": str(norm_dtype)})


def compile_qwen_dense_gdn_commit_aot(g: QwenDenseGeometry = QWEN35_9B, *, replay_rows: int = 64):
    """Exact recurrent/convolution verify replay using the shared update arithmetic."""
    program = compile_qwen4_gdn_commit_aot(g, replay_rows=replay_rows)
    return replace(program, name="qwen_dense_gdn_commit")


class _Producer:
    def __init__(self, g: QwenDenseGeometry, kv_format: str = "bf16"):
        self.g, self.kv_format = g, kv_format
        self.proj = projection(g.attn_in_width, g.hidden, False)
        self.post = Qwen4AttnPost(g, kv_format=kv_format, indexed=False)

    def key(self) -> tuple:
        return (self.g, self.kv_format, self.proj.key(), "unrestricted")

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, gate: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        proj = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.proj(x, w_in, w_in, w_in, proj, rows, stream)
        # No index items are launched, so these ABI placeholders are never read.
        self.post(proj, q_norm, k_norm, q_norm, k_norm, rope_positions, kv_slots, kv_cache,
                  query, query, gate, query, rows, stream)


class _ProducerBms:
    def __init__(self, g: QwenDenseGeometry, kv_format: str):
        self.g, self.kv_format = g, kv_format
        self.proj = projection(g.attn_in_width, g.hidden, False)
        self.post = Qwen4AttnPost(g, kv_format=kv_format, indexed=False)

    def key(self) -> tuple:
        return (self.g, self.kv_format, self.proj.key(), "unrestricted", "bms_sealkv_i4_v2_launch_rows")

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, gate: cute.Pointer, scratch: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        proj = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.proj(x, w_in, w_in, w_in, proj, rows, stream)
        self.post._launch(
            proj, q_norm, k_norm, q_norm, k_norm, rope_positions, kv_slots, kv_cache,
            query, query, gate, query, rows, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


def compile_qwen_dense_projection_aot(g: QwenDenseGeometry = QWEN35_9B, *, max_rows: int):
    """The BF16 in-projection has one row-dynamic program for both step capacities."""
    return replace(compile_qwen4_attn_projection_aot(g, max_rows=max_rows),
                   name="qwen_dense_projection")


class _AttentionPost:
    def __init__(self, g: QwenDenseGeometry, kv_format: str):
        self.post = Qwen4AttnPost(g, kv_format=kv_format, indexed=False)

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, gate: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.post(proj, q_norm, k_norm, q_norm, k_norm, rope_positions, kv_slots, kv_cache,
                  query, query, gate, query, rows, stream)


class _AttentionPostBms:
    def __init__(self, g: QwenDenseGeometry, kv_format: str):
        self.post = Qwen4AttnPost(g, kv_format=kv_format, indexed=False)

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, gate: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.post._launch(
            proj, q_norm, k_norm, q_norm, k_norm, rope_positions, kv_slots, kv_cache,
            query, query, gate, query, rows, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


def compile_qwen_dense_post_aot(g: QwenDenseGeometry = QWEN35_9B, *, max_rows: int,
                                kv_format: str = "bf16"):
    max_rows = _rows(max_rows)
    record_bytes, page_stride_bytes, is_bms = _check_dense_kv_format(g, kv_format)
    if is_bms:
        launch = _AttentionPostBms(g, kv_format)
        bms_channels = launch.post.bms_channels
        cache_shape = f"[pages,{page_stride_bytes}]"
        bms_operands = (
            Operand("staging", torch.bfloat16, f"[staging_slots,{g.page_rows},{bms_channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand(
                "launch_rows", torch.bfloat16, f"[rows,{bms_channels}]", "out",
                note="per-launch BF16 BMS rows [rows, C] for prefill sealing; ignored when launch_rows_stride == 0",
            ),
        )
        scalars = (
            Scalar("rows"),
            Scalar("staging_slot_stride", "int64", "BF16 elements between staging slots (non-negative multiple of 8)"),
            Scalar(
                "launch_rows_stride", "int64",
                f"BF16 elements between launch_rows rows (0 disables writes on decode; exactly {bms_channels} on prefill)",
            ),
        )
        key = (max_rows, g, kv_format, "unrestricted", "bms_sealkv_i4_v2_launch_rows")
        extra_geometry = {
            "page_rows": g.page_rows,
            "kv_cache": kv_format,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "header_bytes": launch.post.page_layout.header_bytes,
            "page_stride_bytes": page_stride_bytes,
            "staging_channels": bms_channels,
            "staging_row_bytes": bms_channels * 2,
        }
        validate_scalars = _bms_post_scalar_validator(bms_channels)
    else:
        launch = _AttentionPost(g, kv_format)
        cache_shape = f"[record_slots,{record_bytes}]"
        bms_operands = ()
        scalars = (Scalar("rows"),)
        key = (max_rows, g, kv_format, "unrestricted")
        extra_geometry = {}
        validate_scalars = None
    return compile_program(
        launch, name="qwen_dense_post", operands=(
            Operand("proj", torch.bfloat16, f"[rows,{g.attn_in_width}]"),
            Operand("q_norm", torch.bfloat16, f"[{g.head_dim}]"),
            Operand("k_norm", torch.bfloat16, f"[{g.head_dim}]"),
            Operand("rope_positions", torch.int32, "[rows,3]", align=4),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("kv_cache", torch.uint8, cache_shape, "inout"),
            Operand("query", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]", "out"),
            Operand("gate", torch.bfloat16, f"[rows,{g.heads * g.head_dim}]", "out"),
            *bms_operands,
        ),
        scalars=scalars, key=key,
        geometry={"hidden": g.hidden, "heads": g.heads, "kv_heads": g.kv_heads,
                  "head_dim": g.head_dim, "in_width": g.attn_in_width, "record_bytes": record_bytes,
                  "kv_format": kv_format, "max_rows": max_rows, "rope_dim": g.rope_dim,
                  "rope_theta": g.rope_theta, "indexed": False, **extra_geometry},
        **({"validate_scalars": validate_scalars} if validate_scalars is not None else {}),
    )


def compile_qwen_dense_producer_aot(g: QwenDenseGeometry = QWEN35_9B, *, max_rows: int,
                                     kv_format: str = "bf16"):
    """Q/gate packed per head, zero-centered Q/K norm and checkpoint M-RoPE.

    kv_slots is an Int64 record offset (page*page_rows+in_page); negative
    slots suppress writes. The target owns causal positions and cache pages.
    """
    max_rows = _rows(max_rows)
    record_bytes, page_stride_bytes, is_bms = _check_dense_kv_format(g, kv_format)
    if is_bms:
        launch = _ProducerBms(g, kv_format)
        bms_channels = launch.post.bms_channels
        cache_shape = f"[pages,{page_stride_bytes}]"
        bms_operands = (
            Operand("staging", torch.bfloat16, f"[staging_slots,{g.page_rows},{bms_channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand(
                "launch_rows", torch.bfloat16, f"[rows,{bms_channels}]", "out",
                note="per-launch BF16 BMS rows [rows, C] for prefill sealing; ignored when launch_rows_stride == 0",
            ),
        )
        scalars = (
            Scalar("rows"),
            Scalar("staging_slot_stride", "int64", "BF16 elements between staging slots (non-negative multiple of 8)"),
            Scalar(
                "launch_rows_stride", "int64",
                f"BF16 elements between launch_rows rows (0 disables writes on decode; exactly {bms_channels} on prefill)",
            ),
        )
        extra_geometry = {
            "page_rows": g.page_rows,
            "kv_cache": kv_format,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "header_bytes": launch.post.page_layout.header_bytes,
            "page_stride_bytes": page_stride_bytes,
            "staging_channels": bms_channels,
            "staging_row_bytes": bms_channels * 2,
        }
        validate_scalars = _bms_post_scalar_validator(bms_channels)
    else:
        launch = _Producer(g, kv_format)
        cache_shape = f"[record_slots,{record_bytes}]"
        bms_operands = ()
        scalars = (Scalar("rows"),)
        extra_geometry = {}
        validate_scalars = None
    return compile_program(launch, name="qwen_dense_producer", operands=(
        Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("w_in", torch.bfloat16, f"[{g.attn_in_width},{g.hidden}]"),
        Operand("q_norm", torch.bfloat16, f"[{g.head_dim}]"),
        Operand("k_norm", torch.bfloat16, f"[{g.head_dim}]"),
        Operand("rope_positions", torch.int32, "[rows,3]", align=4),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("kv_cache", torch.uint8, cache_shape, "inout"),
        Operand("query", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]", "out"),
        Operand("gate", torch.bfloat16, f"[rows,{g.heads * g.head_dim}]", "out"),
        Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch"),
        *bms_operands),
        scalars=scalars, key=(max_rows, launch.key()),
        geometry={"hidden": g.hidden, "heads": g.heads, "kv_heads": g.kv_heads, "head_dim": g.head_dim,
                  "in_width": g.attn_in_width, "record_bytes": record_bytes, "kv_format": kv_format, "max_rows": max_rows,
                  "rope_dim": g.rope_dim, "rope_theta": g.rope_theta, "indexed": False, **extra_geometry},
        scratch={"scratch": lambda rows: _align(max(rows, 1) * g.attn_in_width * 2)},
        validate_scalars=validate_scalars)


def full_attention_scratch_bytes(g: QwenDenseGeometry, rows: int, max_splits: int) -> int:
    return (_align(max(rows, 1) * max_splits * g.heads * g.head_dim * 4)
            + _align(max(rows, 1) * max_splits * g.heads * 4))


def _dense_decode(max_rows: int, decode: bool | None, live_rows: bool = False) -> bool:
    # Resolve once at export. Never select arithmetic from a live batch width.
    if decode is not None and not isinstance(decode, bool):
        raise ValueError("decode must be boolean")
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")
    is_decode = max_rows <= 64 if decode is None else decode
    if live_rows and not is_decode:
        raise ValueError("live_rows is supported only for decode full_gqa")
    return is_decode


class _FullAttention:
    def __init__(self, g: QwenDenseGeometry, max_splits: int, kv_format: str = "bf16", *, max_rows: int,
                 split_chunk: int = 0, decode: bool | None = None, live_rows: bool = False):
        self.g, self.max_splits, self.split_chunk = g, max_splits, int(split_chunk)
        _check_dense_kv_format(g, kv_format)
        # Large programs serve one contiguous prefill; decode keeps mixed-lane
        # queries independent. Preserve the existing BF16 reduction geometry.
        is_decode = _dense_decode(max_rows, decode, live_rows)
        tokens = 1
        if (kv_format == "fp8" or kv_format in GQA_ALL_INT_FORMATS) and not is_decode:
            tokens = 1 << (max(1, 32 // (g.heads // g.kv_heads)).bit_length() - 1)
        per_row = self.split_chunk > 0
        if per_row and tokens != 1:
            raise ValueError("row splits need the one-row-per-CTA decode program")
        self.attn = MimoGqaAttention(heads=g.heads, kv_heads=g.kv_heads, tokens=tokens,
            window=0, paged=True, sink=False, direct=False, softmax_scale=g.softmax_scale,
            page_rows=g.page_rows, head=g.head_dim, v_head=g.head_dim,
            kv8="e4m3" if kv_format == "fp8" else None,
            kv_group=64 if kv_format in GQA_ALL_INT_FORMATS else 0,
            kv_int=kv_format if kv_format in GQA_ALL_INT_FORMATS else None,
            per_row_splits=per_row, split_chunk=self.split_chunk, split_cap=max_splits if per_row else 0)
        self.merge = (MimoRowSplitMerge(heads=g.heads, v_head=g.head_dim, split_chunk=self.split_chunk,
                                        split_cap=max_splits)
                      if per_row else MimoSplitMerge(heads=g.heads, v_head=g.head_dim, empty_rows_zero=True))

    def key(self) -> tuple:
        return (self.g, self.max_splits, self.attn.key(), "empty_rows_zero") + (
            (self.merge.key(),) if self.split_chunk > 0 else ())

    @cute.jit
    def body(self, query: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer,
             page_table: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
             rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        base = Int64(scratch.toint())
        partial = cute.make_ptr(cutlass.Float32, base, cute.AddressSpace.gmem, assumed_align=16)
        size = Int64(rows) * Int64(self.max_splits * self.g.heads * self.g.head_dim * 4)
        lse = cute.make_ptr(cutlass.Float32, base + (size + Int64(1023)) // Int64(1024) * Int64(1024),
                            cute.AddressSpace.gmem, assumed_align=16)
        if cutlass.const_expr(self.split_chunk > 0):
            # ``splits`` is the grid depth; outside 1..max_splits it means the cap.
            depth = splits
            if (depth < Int32(1)) | (depth > Int32(self.max_splits)):
                depth = Int32(self.max_splits)
            self.attn._launch(query, kv_cache, kv_cache, positions, page_table, page_table, page_table, query,
                      out, partial, lse, rows, table_stride, depth, stream, live_rows_ptr=live_rows_ptr)
            self.merge._launch(partial, lse, positions, out, rows, depth, stream, live_rows_ptr=live_rows_ptr)
        else:
            self.attn._launch(query, kv_cache, kv_cache, positions, page_table, page_table, page_table, query,
                      out, partial, lse, rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr)
            self.merge._launch(partial, lse, query, out, rows, splits, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self.body(query, kv_cache, positions, page_table, out, scratch, rows, table_stride, splits, stream)


class _FullAttentionLive:
    def __init__(self, inner: _FullAttention):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self.inner.body(query, kv_cache, positions, page_table, out, scratch,
                        rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen_dense_full_gqa_aot(g: QwenDenseGeometry = QWEN35_9B, *, max_rows: int, max_splits: int = 32,
                                     kv_format: str = "bf16", split_chunk: int = 0, decode: bool | None = None,
                                     live_rows: bool = False):
    """Unrestricted causal paged GQA over BF16, per-head E4M3, or K3 integer records.

    Set decode=True for a planned M128 decode role. The default retains
    the original M64 decode and larger contiguous prefill roles.

    Compact records use the shared MiMo reader: on-chip reconstruction only,
    with no global BF16 shadow or context-sized widening allocation.

    positions is Int64 per physical query. page_table is Int32 [rows,stride],
    or a single shared row when table_stride=0. All page-scaled addresses are
    Int64. A negative position is an inactive query with zero output and no KV
    reads. Caller chooses 1 <= splits <= max_splits before capture.

    With ``split_chunk > 0`` (one-query decode program) each row uses
    ``clamp(ceil((position + 1) / split_chunk), 1, max_splits)`` splits from
    its own position alone and the compile-time ``max_splits`` cap; a
    one-split row is the single ordered scan, written directly. The runtime
    ``splits`` scalar is the split-CTA grid depth: pass at least the largest
    per-row split count in the launch (``0`` or any value outside
    ``1..max_splits`` means ``max_splits``). Grid depth never changes a row's
    bits, and a launch shallower than a row needs writes ``NaN`` for that row.
    """
    max_rows = _rows(max_rows)
    if not 1 <= int(max_splits) <= MAX_SPLITS:
        raise ValueError(f"max_splits must be in 1..{MAX_SPLITS}")
    record_bytes, page_stride_bytes, is_bms = _check_dense_kv_format(g, kv_format)
    if int(split_chunk) < 0:
        raise ValueError("split_chunk must not be negative")
    inner = _FullAttention(g, int(max_splits), kv_format, max_rows=max_rows,
                           split_chunk=int(split_chunk), decode=decode, live_rows=live_rows)
    launch = _FullAttentionLive(inner) if live_rows else inner
    cache_shape = f"[pages,{page_stride_bytes}]" if is_bms else f"[record_slots,{record_bytes}]"
    extra_geometry = (
        {
            "bms_version": KV_BMS_PAGE_VERSION,
            "header_bytes": integer_page_layout(
                g.kv_heads, g.head_dim, g.head_dim, kv_format, page_rows=g.page_rows
            ).header_bytes,
            "page_stride_bytes": page_stride_bytes,
        }
        if is_bms
        else {}
    )
    return compile_program(launch, name="qwen_dense_full_gqa", operands=with_live_rows((
        Operand("query", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]"),
        Operand("kv_cache", torch.uint8, cache_shape),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("page_table", torch.int32, "[rows|1,table_stride]", align=4),
        Operand("out", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]", "out"),
        Operand("scratch", torch.uint8, "[full_attention_scratch_bytes]", "scratch")), live_rows),
        scalars=(Scalar("rows"), Scalar("table_stride"), Scalar("splits")),
        key=(max_rows, inner.key()) + (("live_rows",) if live_rows else ()),
        geometry={"heads": g.heads, "kv_heads": g.kv_heads, "head_dim": g.head_dim,
                  "page_rows": g.page_rows, "record_bytes": record_bytes, "kv_format": kv_format, "max_rows": max_rows,
                  "max_splits": int(max_splits), "causal": True, "indexed": False,
                  "empty_rows_zero": True, "split_chunk": int(split_chunk),
                  "per_row_splits": int(split_chunk) > 0, **extra_geometry,
                  **({"live_rows": True} if live_rows else {}),
                  **({"mode": "decode" if decode else "prefill"} if decode is not None else {})},
        scratch={"scratch": lambda rows: full_attention_scratch_bytes(g, rows, int(max_splits))})


def compile_qwen_dense_attn_o_aot(g: QwenDenseGeometry = QWEN35_9B, *, max_rows: int):
    """Reuse the same BF16 sigmoid output gate and output projection as Flash Next."""
    program = compile_qwen4_attn_o_aot(g, max_rows=max_rows)
    return replace(program, name="qwen_dense_attn_o")


class _Norm:
    def __init__(self, g: QwenDenseGeometry):
        self.g = g
        # One ordinary residual stream; no hyper-connection mix/injection.
        self.norm = Qwen4HcNorm(g.hidden, 1, g.norm_eps, False)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.norm(x, x, x, weight, out, out, rows, stream)


def compile_qwen_dense_norm_aot(g: QwenDenseGeometry = QWEN35_9B):
    """Zero-centered RMSNorm, including final norm; FP32 (1+w) before BF16 cast."""
    return compile_program(_Norm(g), name="qwen_dense_norm", operands=(
        Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("weight", torch.bfloat16, f"[{g.hidden}]"),
        Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out")),
        scalars=(Scalar("rows"),), key=(g,),
        geometry={"hidden": g.hidden, "eps": g.norm_eps, "zero_centered": True})


def compile_qwen_dense_add_aot(g: QwenDenseGeometry = QWEN35_9B):
    return compile_program(Qwen4Add(g.hidden), name="qwen_dense_add", operands=(
        Operand("a", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("b", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out")),
        scalars=(Scalar("rows"),), key=(g.hidden,), geometry={"hidden": g.hidden})


class _Ffn:
    def __init__(self, g: QwenDenseGeometry):
        self.g = g
        self.up = projection(2 * g.intermediate, g.hidden, False)
        self.act = Qwen4SwiGLU(g.intermediate, 2 * g.intermediate)
        self.down = projection(g.hidden, g.intermediate, False)

    def key(self):
        return (self.g, self.up.key(), self.down.key())

    @cute.jit
    def __call__(self, x: cute.Pointer, w_gate_up: cute.Pointer, w_down: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        base = Int64(scratch.toint())
        size = Int64(rows) * Int64(4 * self.g.intermediate)
        hidden = cute.make_ptr(cutlass.BFloat16,
            base + (size + Int64(1023)) // Int64(1024) * Int64(1024),
            cute.AddressSpace.gmem, assumed_align=16)
        gate_up = cute.make_ptr(cutlass.BFloat16, base, cute.AddressSpace.gmem, assumed_align=16)
        self.up(x, w_gate_up, w_gate_up, w_gate_up, gate_up, rows, stream)
        self.act(gate_up, hidden, rows, stream)
        self.down(hidden, w_down, w_down, w_down, out, rows, stream)


def compile_qwen_dense_ffn_aot(g: QwenDenseGeometry = QWEN35_9B, *, max_rows: int):
    max_rows = _rows(max_rows)
    launch = _Ffn(g)
    return compile_program(launch, name="qwen_dense_ffn", operands=(
        Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("w_gate_up", torch.bfloat16, f"[{2 * g.intermediate},{g.hidden}]"),
        Operand("w_down", torch.bfloat16, f"[{g.hidden},{g.intermediate}]"),
        Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
        Operand("scratch", torch.uint8, "[ffn_scratch_bytes]", "scratch")),
        scalars=(Scalar("rows"),), key=(max_rows, launch.key()),
        geometry={"hidden": g.hidden, "intermediate": g.intermediate, "max_rows": max_rows},
        scratch={"scratch": lambda rows: _align(max(1, rows) * g.intermediate * 4)
                 + _align(max(1, rows) * g.intermediate * 2)})


# ---------------------------------------------------------------------------
# Explicit RHT_128 rotated BMS GQA (qwen3_5 9B & qwen3_8 27B)
# ---------------------------------------------------------------------------


class _DenseRhtPostCore(Qwen4AttnPost):
    def __init__(self, g: QwenDenseGeometry, fmt: str):
        super().__init__(g, kv_format=fmt, indexed=False)

    @cute.jit
    def _launch_rht(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                    rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                    query: cute.Pointer, gate: cute.Pointer, staging: cute.Pointer,
                    staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                    k_signs: cute.Pointer | None, v_signs: cute.Pointer,
                    rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                    stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(k_signs is not None and live_rows_ptr is not None):
                self.rht_kernel(
                    proj, q_norm, k_norm, rope_positions, kv_slots, kv_cache, query, gate,
                    staging, staging_slots, launch_rows, v_signs,
                    staging_slot_stride, launch_rows_stride,
                    k_signs=k_signs, rows=rows, live_rows_ptr=live_rows_ptr,
                ).launch(grid=(rows, self.items, 1), block=(32, 1, 1), stream=stream)
            elif cutlass.const_expr(k_signs is not None):
                self.rht_kernel(
                    proj, q_norm, k_norm, rope_positions, kv_slots, kv_cache, query, gate,
                    staging, staging_slots, launch_rows, v_signs,
                    staging_slot_stride, launch_rows_stride,
                    k_signs=k_signs,
                ).launch(grid=(rows, self.items, 1), block=(32, 1, 1), stream=stream)
            elif cutlass.const_expr(live_rows_ptr is not None):
                self.rht_kernel(
                    proj, q_norm, k_norm, rope_positions, kv_slots, kv_cache, query, gate,
                    staging, staging_slots, launch_rows, v_signs,
                    staging_slot_stride, launch_rows_stride,
                    rows=rows, live_rows_ptr=live_rows_ptr,
                ).launch(grid=(rows, self.items, 1), block=(32, 1, 1), stream=stream)
            else:
                self.rht_kernel(
                    proj, q_norm, k_norm, rope_positions, kv_slots, kv_cache, query, gate,
                    staging, staging_slots, launch_rows, v_signs,
                    staging_slot_stride, launch_rows_stride,
                ).launch(grid=(rows, self.items, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def rht_kernel(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                   rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                   query: cute.Pointer, gate: cute.Pointer, staging: cute.Pointer,
                   staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                   v_signs: cute.Pointer, staging_slot_stride: Int64, launch_rows_stride: Int64,
                   k_signs: cute.Pointer | None = None, rows: Int32 | None = None,
                   live_rows_ptr: cute.Pointer | None = None):
        # No index items are launched (indexed=False), so index operands are unused placeholders.
        self._body(
            proj, q_norm, k_norm, q_norm, k_norm, rope_positions, kv_slots, kv_cache,
            query, query, gate, query, staging=staging, staging_slots=staging_slots,
            launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
            launch_rows_stride=launch_rows_stride, rows=rows, live_rows_ptr=live_rows_ptr,
            rht_k_signs=k_signs, rht_v_signs=v_signs,
        )


class _DenseRhtPostKV:
    def __init__(self, core: _DenseRhtPostCore):
        self.core = core

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, gate: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 k_signs: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.core._launch_rht(
            proj, q_norm, k_norm, rope_positions, kv_slots, kv_cache, query, gate,
            staging, staging_slots, launch_rows, k_signs, v_signs, rows,
            staging_slot_stride, launch_rows_stride, stream,
        )


class _DenseRhtPostKVLive:
    def __init__(self, core: _DenseRhtPostCore):
        self.core = core

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, gate: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 k_signs: cute.Pointer, v_signs: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.core._launch_rht(
            proj, q_norm, k_norm, rope_positions, kv_slots, kv_cache, query, gate,
            staging, staging_slots, launch_rows, k_signs, v_signs, rows,
            staging_slot_stride, launch_rows_stride, stream, live_rows_ptr=live_rows_ptr,
        )


class _DenseRhtPostV:
    def __init__(self, core: _DenseRhtPostCore):
        self.core = core

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, gate: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 v_signs: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.core._launch_rht(
            proj, q_norm, k_norm, rope_positions, kv_slots, kv_cache, query, gate,
            staging, staging_slots, launch_rows, None, v_signs, rows,
            staging_slot_stride, launch_rows_stride, stream,
        )


class _DenseRhtPostVLive:
    def __init__(self, core: _DenseRhtPostCore):
        self.core = core

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, gate: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 v_signs: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.core._launch_rht(
            proj, q_norm, k_norm, rope_positions, kv_slots, kv_cache, query, gate,
            staging, staging_slots, launch_rows, None, v_signs, rows,
            staging_slot_stride, launch_rows_stride, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_qwen_dense_rht128_post_aot(g: QwenDenseGeometry = QWEN35_9B, *, max_rows: int,
                                       kv_format: str, live_rows: bool = False):
    """Dense Qwen (qwen3_5 / qwen3_8) RHT_128 + BMS post-norm/RoPE KV writer.

    - ``i4mr``: binds ``k_signs`` and ``v_signs`` (rotates Q, K, V).
    - ``i8:i4mr``: binds ``v_signs`` only (omits ``k_signs``; Q and INT8 K stay unrotated).
    - Default ``live_rows=False`` emits the exact-row ABI (no trailing live pointer).
    """
    if not isinstance(g, QwenDenseGeometry):
        raise ValueError("expected QwenDenseGeometry")
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")
    max_rows = _rows(max_rows)
    if max_rows > 2**31 - 1:
        raise ValueError("max_rows outside Int32 launch domain")
    fmt = rotated_bms_base_format(kv_format, g.head_dim, g.head_dim)
    rotates_k = rotated_bms_rotates_k(kv_format)
    if g.page_rows != KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"dense Qwen RHT BMS kv_format {kv_format!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
            f"got {g.page_rows}"
        )
    record_bytes = g.kv_record_bytes(fmt)
    page_stride_bytes = g.kv_page_stride_bytes(fmt)
    core = _DenseRhtPostCore(g, fmt)
    bms_channels = core.bms_channels
    if rotates_k:
        launch = _DenseRhtPostKVLive(core) if live_rows else _DenseRhtPostKV(core)
        sign_operands = (
            Operand("k_signs", torch.int32, f"[{g.head_dim // 32}]", align=4),
            Operand("v_signs", torch.int32, f"[{g.head_dim // 32}]", align=4),
        )
    else:
        launch = _DenseRhtPostVLive(core) if live_rows else _DenseRhtPostV(core)
        sign_operands = (
            Operand("v_signs", torch.int32, f"[{g.head_dim // 32}]", align=4),
        )

    def validate(vals) -> None:
        rows, slot_stride, launch_stride = vals
        if not 0 <= rows <= max_rows:
            raise ValueError("rows outside planned capacity")
        validate_staging_slot_stride(slot_stride)
        validate_launch_rows_stride(launch_stride, min_channels=bms_channels)

    operands = with_live_rows(
        (
            Operand("proj", torch.bfloat16, f"[rows,{g.attn_in_width}]"),
            Operand("q_norm", torch.bfloat16, f"[{g.head_dim}]"),
            Operand("k_norm", torch.bfloat16, f"[{g.head_dim}]"),
            Operand("rope_positions", torch.int32, "[rows,3]", align=4),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("kv_cache", torch.uint8, f"[pages,{page_stride_bytes}]", "inout"),
            Operand("query", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]", "out"),
            Operand("gate", torch.bfloat16, f"[rows,{g.heads * g.head_dim}]", "out"),
            Operand("staging", torch.bfloat16, f"[staging_slots,{g.page_rows},{bms_channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand(
                "launch_rows", torch.bfloat16, f"[rows,{bms_channels}]", "out",
                note="per-launch BF16 BMS rows [rows, C] for prefill sealing; ignored when launch_rows_stride == 0",
            ),
            *sign_operands,
        ),
        live_rows,
    )
    return compile_program(
        launch,
        name="qwen_dense_post",
        operands=operands,
        scalars=(
            Scalar("rows"),
            Scalar("staging_slot_stride", "int64", "BF16 elements between staging slots (non-negative multiple of 8)"),
            Scalar(
                "launch_rows_stride", "int64",
                f"BF16 elements between launch_rows rows (0 disables writes on decode; exactly {bms_channels} on prefill)",
            ),
        ),
        key=("rht128", max_rows, g, kv_format, RHT_LAYOUT_VERSION)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "hidden": g.hidden,
            "heads": g.heads,
            "kv_heads": g.kv_heads,
            "head_dim": g.head_dim,
            "in_width": g.attn_in_width,
            "record_bytes": record_bytes,
            "kv_format": kv_format,
            "base_layout": fmt,
            "kv_cache": kv_format,
            "max_rows": max_rows,
            "rope_dim": g.rope_dim,
            "rope_theta": g.rope_theta,
            "indexed": False,
            "page_rows": g.page_rows,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "header_bytes": core.page_layout.header_bytes,
            "page_stride_bytes": page_stride_bytes,
            "staging_channels": bms_channels,
            "staging_row_bytes": bms_channels * 2,
            "rht_layout_version": RHT_LAYOUT_VERSION,
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=validate,
    )


class _RhtSplitMerge256:
    """Ordered FP32 split merge for D256 with fused in-register inverse RHT_128 before BF16 store."""

    def __init__(self, heads: int):
        self.heads = int(heads)

    @cute.jit
    def _launch(self, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                out: cute.Pointer, v_signs: cute.Pointer, rows: Int32, splits: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial_out, partial_lse, out, v_signs, splits).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream
            )
        else:
            self.kernel(
                partial_out, partial_lse, out, v_signs, splits,
                rows=rows, live_rows_ptr=live_rows_ptr,
            ).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, partial_out: cute.Pointer, partial_lse: cute.Pointer,
               out: cute.Pointer, v_signs: cute.Pointer, splits: Int32,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row_i, head_i, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row_i) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        head, row = Int64(head_i), Int64(row_i)
        lse, po, o = _view(partial_lse), _view(partial_out), _view(out)
        top = Float32(-Float32.inf)
        for s in cutlass.range(splits, unroll=1):
            value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
            if value > top:
                top = value
        total = Float32(0.0)
        acc = cute.make_rmem_tensor((8,), Float32)
        for j in cutlass.range_constexpr(8):
            acc[j] = Float32(0.0)
        for s in cutlass.range(splits, unroll=1):
            base = (row * Int64(splits) + Int64(s)) * Int64(self.heads) + head
            value = Float32(lse[base])
            if value > -Float32.inf:
                w = cute.math.exp2((value - top) * Float32(LOG2_E), fastmath=False)
                total = total + w
                po_base = base * Int64(256)
                for j in cutlass.range_constexpr(8):
                    acc[j] = acc[j] + w * Float32(po[po_base + Int64(32 * j) + Int64(lane)])
        for j in cutlass.range_constexpr(8):
            result = Float32(0.0)
            if total > Float32(0.0):
                result = acc[j] / total
            acc[j] = result
        rht_bms_head_strided32(acc, Int64(v_signs.toint()), lane, 256, inverse=True)
        out_base = (row * Int64(self.heads) + head) * Int64(256)
        for j in cutlass.range_constexpr(8):
            o[out_base + Int64(32 * j) + Int64(lane)] = BFloat16(acc[j])


class _RhtFullAttention:
    def __init__(self, g: QwenDenseGeometry, max_splits: int, fmt: str, *, decode: bool):
        self.g, self.max_splits = g, int(max_splits)
        tokens = 1
        if not decode:
            tokens = 1 << (max(1, 32 // (g.heads // g.kv_heads)).bit_length() - 1)
        self.attn = MimoGqaAttention(
            heads=g.heads, kv_heads=g.kv_heads, tokens=tokens,
            window=0, paged=True, sink=False, direct=False, softmax_scale=g.softmax_scale,
            page_rows=g.page_rows, head=g.head_dim, v_head=g.head_dim,
            kv8=None, kv_group=64, kv_int=fmt,
            per_row_splits=False, split_chunk=0, split_cap=0,
        )
        self.merge = _RhtSplitMerge256(g.heads)

    def key(self) -> tuple:
        return ("rht128", self.g, self.max_splits, self.attn.key(), "empty_rows_zero", RHT_LAYOUT_VERSION)

    @cute.jit
    def body(self, query: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer,
             page_table: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
             v_signs: cute.Pointer, rows: Int32, table_stride: Int32, splits: Int32,
             stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if (rows > Int32(0)) & (splits > Int32(0)):
            base = Int64(scratch.toint())
            partial = cute.make_ptr(cutlass.Float32, base, cute.AddressSpace.gmem, assumed_align=16)
            size = Int64(rows) * Int64(self.max_splits * self.g.heads * self.g.head_dim * 4)
            lse = cute.make_ptr(
                cutlass.Float32,
                base + (size + Int64(1023)) // Int64(1024) * Int64(1024),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.attn._launch(
                query, kv_cache, kv_cache, positions, page_table, page_table, page_table, query,
                out, partial, lse, rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr,
            )
            self.merge._launch(
                partial, lse, out, v_signs, rows, splits, stream, live_rows_ptr=live_rows_ptr,
            )

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 v_signs: cute.Pointer, rows: Int32, table_stride: Int32, splits: Int32,
                 stream: cuda.CUstream):
        self.body(
            query, kv_cache, positions, page_table, out, scratch, v_signs,
            rows, table_stride, splits, stream,
        )


class _RhtFullAttentionLive:
    def __init__(self, inner: _RhtFullAttention):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 v_signs: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self.inner.body(
            query, kv_cache, positions, page_table, out, scratch, v_signs,
            rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_qwen_dense_rht128_full_gqa_aot(g: QwenDenseGeometry = QWEN35_9B, *, max_rows: int,
                                           max_splits: int = 1, kv_format: str,
                                           split_chunk: int = 0, live_rows: bool = False,
                                           decode: bool | None = None):
    """Dense Qwen (qwen3_5 / qwen3_8) RHT_128 + BMS causal paged GQA with fused inverse merge.

    Fuses ``rht_bms_head_strided32(..., dim=256, inverse=True)`` directly into
    ``_RhtSplitMerge256`` before BF16 output store so scratch is byte-identical
    to unrotated ``i4m`` / ``i8:i4m`` (0 B extra scratch).
    """
    if not isinstance(g, QwenDenseGeometry):
        raise ValueError("expected QwenDenseGeometry")
    max_rows = _rows(max_rows)
    if max_rows > 2**31 - 1:
        raise ValueError("max_rows outside Int32 launch domain")
    if not 1 <= int(max_splits) <= MAX_SPLITS:
        raise ValueError(f"max_splits must be in 1..{MAX_SPLITS}")
    if int(split_chunk) != 0:
        raise ValueError("rotated dense Qwen full GQA does not support per_row_splits (split_chunk > 0)")
    is_decode = _dense_decode(max_rows, decode, live_rows)
    fmt = rotated_bms_base_format(kv_format, g.head_dim, g.head_dim)
    if g.page_rows != KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"dense Qwen RHT BMS kv_format {kv_format!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
            f"got {g.page_rows}"
        )
    record_bytes = g.kv_record_bytes(fmt)
    page_stride_bytes = g.kv_page_stride_bytes(fmt)
    inner = _RhtFullAttention(g, int(max_splits), fmt, decode=is_decode)
    launch = _RhtFullAttentionLive(inner) if live_rows else inner

    def validate(vals) -> None:
        rows, table_stride, splits = vals
        if not 0 <= rows <= max_rows:
            raise ValueError("rows outside planned capacity")
        if not 0 <= table_stride <= 2**31 - 1:
            raise ValueError("table_stride must be nonnegative Int32")
        if not 1 <= splits <= int(max_splits):
            raise ValueError(f"splits must be in 1..{int(max_splits)}")

    operands = with_live_rows(
        (
            Operand("query", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]"),
            Operand("kv_cache", torch.uint8, f"[pages,{page_stride_bytes}]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("page_table", torch.int32, "[rows|1,table_stride]", align=4),
            Operand("out", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]", "out"),
            Operand("scratch", torch.uint8, "[full_attention_scratch_bytes]", "scratch"),
            Operand("v_signs", torch.int32, f"[{g.head_dim // 32}]", align=4),
        ),
        live_rows,
    )
    return compile_program(
        launch,
        name="qwen_dense_full_gqa",
        operands=operands,
        scalars=(Scalar("rows"), Scalar("table_stride"), Scalar("splits")),
        key=(max_rows, inner.key()) + (("live_rows",) if live_rows else ()),
        geometry={
            "heads": g.heads,
            "kv_heads": g.kv_heads,
            "head_dim": g.head_dim,
            "page_rows": g.page_rows,
            "record_bytes": record_bytes,
            "kv_format": kv_format,
            "base_layout": fmt,
            "max_rows": max_rows,
            "max_splits": int(max_splits),
            "causal": True,
            "indexed": False,
            "empty_rows_zero": True,
            "split_chunk": 0,
            "per_row_splits": False,
            "bms_version": KV_BMS_PAGE_VERSION,
            "header_bytes": integer_page_layout(
                g.kv_heads, g.head_dim, g.head_dim, fmt, page_rows=g.page_rows
            ).header_bytes,
            "page_stride_bytes": page_stride_bytes,
            "rht_layout_version": RHT_LAYOUT_VERSION,
            **({"mode": "decode" if decode else "prefill"} if decode is not None else {}),
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": lambda rows: full_attention_scratch_bytes(g, rows, int(max_splits))},
        validate_scalars=validate,
    )
