"""Kimi K3.1 NoPE DSA seams over the shared GLM producer and selector.

The native indexer operands remain BF16. Index queries and cache keys use
E4M3 with power-of-two scales, not GLM's unrounded amax/448 scales. Cache
pages retain the shared 8448-byte ABI (8192 key bytes, 64 FP32 scale slots).
This is the non-MX ABI in vLLM 4414f472fb1dd5722b6468c2057943a8c45f83dc:
models/kimi_k3/nvidia/dsa.py:180-182 and ops/dsa_indexer.py:24-26,68,72-79,199-205.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
import torch

from b12x.attention._shared.cute.ops import LOG2_E
from ._common import Operand, Scalar, compile_program
from ._fp8_weights import projection
from ._glm_kernels import GlmIndexPost, glm_projection
from ._live_rows import with_live_rows
from .glm_indexer import compile_glm_index_topk_aot
from .glm_attention import _IndexProducer, _align_i64, index_producer_scratch_bytes


@dataclass(frozen=True)
class KimiDsaGeometry:
    hidden: int = 7168
    q_lora_rank: int = 1536
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_norm_eps: float = 1e-5
    page_rows: int = 64
    # SM120 same-row exact oracle and warmed 2048/2752/4096-row curve.
    sparse_mla_row_chunk_size: int = 64

    def __post_init__(self):
        if (self.hidden, self.q_lora_rank, self.index_heads, self.index_head_dim,
            self.index_topk, self.page_rows) != (7168, 1536, 32, 128, 2048, 64):
            raise ValueError("unsupported Kimi K3.1 indexer geometry")
        if (type(self.sparse_mla_row_chunk_size) is not int
                or not 1 <= self.sparse_mla_row_chunk_size <= 4096):
            raise ValueError("sparse MLA row chunk size must be an integer in 1..4096")
        if not math.isfinite(self.index_norm_eps) or self.index_norm_eps <= 0:
            raise ValueError("indexer epsilon must be finite and positive")

    @property
    def index_page_bytes(self):
        return self.page_rows * (self.index_head_dim + 4)


def _post(g):
    return GlmIndexPost(heads=g.index_heads, eps=g.index_norm_eps,
        weight_scale=g.index_heads ** -0.5 * g.index_head_dim ** -0.5,
        page_rows=g.page_rows, rope=False, scale_format="ue8m0",
        query_amax_floor=1e-10, key_amax_floor=1e-4)


class _KimiIndexPostLive:
    """AOT argument-order adapter forwarding ``live_rows_ptr`` to ``GlmIndexPost._launch``."""

    def __init__(self, post: GlmIndexPost):
        self.post = post

    @cute.jit
    def __call__(self, iq: cute.Pointer, kw: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, cos_sin: cute.Pointer, k_weight: cute.Pointer,
                 k_bias: cute.Pointer, q_fp8: cute.Pointer, head_weights: cute.Pointer,
                 cache: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.post._launch(iq, kw, positions, slots, cos_sin, k_weight, k_bias, q_fp8,
                          head_weights, cache, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_kimi_index_post_aot(g=KimiDsaGeometry(), *, max_rows=64, live_rows: bool = False):
    """Projected BF16 iq/kw -> E4M3 queries, folded weights, paged keys/scales.

    kw is the contiguous concatenation [wk(x), weights_proj(x)]. Slots are
    physical cache rows; -1 suppresses a key write. NoPE ignores cos_sin.
    """
    if not 1 <= int(max_rows) <= 4096:
        raise ValueError("indexer row capacity must be in 1..4096")
    launch = _KimiIndexPostLive(_post(g)) if live_rows else _post(g)
    operands = with_live_rows((
        Operand("iq", torch.bfloat16, "[rows,32,128]"),
        Operand("kw", torch.bfloat16, "[rows,160]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("slots", torch.int64, "[rows]", align=8),
        Operand("cos_sin", torch.float32, "[P,64]", align=4),
        Operand("k_weight", torch.bfloat16, "[128]"),
        Operand("k_bias", torch.bfloat16, "[128]"),
        Operand("q_fp8", torch.float8_e4m3fn, "[rows,32,128]", "out"),
        Operand("head_weights", torch.float32, "[rows,32]", "out"),
        Operand("cache", torch.uint8, "[pages,8448]", "inout"),
    ), live_rows)
    return compile_program(launch, name="kimi_index_post", operands=operands,
        scalars=(Scalar("rows"),),
        key=(g, int(max_rows), "ue8m0", 1e-10, 1e-4) + (("live_rows",) if live_rows else ()),
        geometry={**vars(g), "max_rows": int(max_rows), "rope": False,
                  "scale_format": "ue8m0", "scale_storage": "float32",
                  "query_amax_floor": 1e-10, "key_amax_floor": 1e-4,
                  **({"live_rows": True} if live_rows else {})},
        doc=compile_kimi_index_post_aot.__doc__)


class _KimiIndexProducer(_IndexProducer):
    def __init__(self, g):
        super().__init__(g)
        self.post = _post(g)


class _KimiIndexProducerLive:
    def __init__(self, g: KimiDsaGeometry):
        self.g = g
        i = g.index_heads
        self.wq = projection(i * 128, g.q_lora_rank, False)
        self.wk = glm_projection(128 + i, g.hidden)
        self.post = _post(g)

    def key(self) -> tuple:
        return (self.wq.key(), self.wk.key(), self.g)

    @cute.jit
    def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer,
                 index_slots: cute.Pointer, cos_sin: cute.Pointer, w_iq: cute.Pointer,
                 w_ik: cute.Pointer, k_norm_w: cute.Pointer, k_norm_b: cute.Pointer,
                 index_cache: cute.Pointer, q_fp8: cute.Pointer, head_weights: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        g = self.g
        base = Int64(scratch.toint())
        iq = cute.make_ptr(cutlass.BFloat16, base, cute.AddressSpace.gmem, assumed_align=16)
        kw_off = base + _align_i64(Int64(rows) * Int64(g.index_heads * 128 * 2))
        kw = cute.make_ptr(cutlass.BFloat16, kw_off, cute.AddressSpace.gmem, assumed_align=16)
        self.wq(q_resid, w_iq, w_iq, w_iq, iq, rows, stream, live_rows_ptr=live_rows_ptr)
        self.wk(x, w_ik, kw, rows, stream, live_rows_ptr=live_rows_ptr)
        self.post._launch(iq, kw, positions, index_slots, cos_sin, k_norm_w, k_norm_b, q_fp8,
                          head_weights, index_cache, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_kimi_index_producer_aot(g=KimiDsaGeometry(), *, max_rows=64, live_rows: bool = False):
    """Native BF16 projections and NoPE QDQ over the shared index producer.

    w_ik concatenates native wk and weights_proj rows. q_resid is the MLA
    producer's normalized q-LoRA output; no extra query normalization occurs.
    """
    if not 1 <= int(max_rows) <= 4096:
        raise ValueError("indexer row capacity must be in 1..4096")
    launch = _KimiIndexProducerLive(g) if live_rows else _KimiIndexProducer(g)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, "[rows,7168]"),
        Operand("q_resid", torch.bfloat16, "[rows,1536]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("index_slots", torch.int64, "[rows]", align=8),
        Operand("cos_sin", torch.float32, "[P,64]", align=4),
        Operand("w_iq", torch.bfloat16, "[4096,1536]"),
        Operand("w_ik", torch.bfloat16, "[160,7168]"),
        Operand("k_norm_w", torch.bfloat16, "[128]"),
        Operand("k_norm_b", torch.bfloat16, "[128]"),
        Operand("index_cache", torch.uint8, "[pages,8448]", "inout"),
        Operand("q_fp8", torch.float8_e4m3fn, "[rows,32,128]", "out"),
        Operand("head_weights", torch.float32, "[rows,32]", "out"),
        Operand("scratch", torch.uint8, "[index_producer_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(launch, name="kimi_index_producer", operands=operands,
        scalars=(Scalar("rows"),),
        key=(g, int(max_rows), launch.key(), "ue8m0") + (("live_rows",) if live_rows else ()),
        geometry={**vars(g), "max_rows": int(max_rows), "rope": False,
                  "scale_format": "ue8m0", "scale_storage": "float32",
                  "query_amax_floor": 1e-10, "key_amax_floor": 1e-4,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: index_producer_scratch_bytes(g, rows)},
        doc=compile_kimi_index_producer_aot.__doc__)


def compile_kimi_index_topk_aot(g=KimiDsaGeometry(), *, max_rows, max_pages, mode="decode",
                                live_rows: bool = False):
    """Shared selector; logical ascending order mapped to physical slots, -1 padded."""
    return compile_glm_index_topk_aot(g, max_rows=max_rows, max_pages=max_pages, mode=mode,
                                      live_rows=live_rows)


def compile_kimi_context_index_topk_aot(g=KimiDsaGeometry(), *, max_rows, max_pages, mode="decode",
                                        live_rows: bool = False):
    """Score the full replicated index, returning global logical candidates.

    Use page_stride=1 and page_offset=0, never rank-local top-k. Pass these
    candidates as the first run and an empty (-inf,-1) second run to the
    shared dsa_candidate_merge. Its parity filter maps the globally selected
    logical IDs through each rank's independent compact MLA page table.
    """
    from .context_split import compile_scored_index_topk_aot

    return compile_scored_index_topk_aot(g, max_rows=max_rows, max_pages=max_pages, mode=mode,
                                         live_rows=live_rows)


_KIMI_SPARSE_BMS_DECODE_CLS = None


def _kimi_sparse_bms_decode_cls():
    """Cached ``UnifiedDecodeKernel`` subclass supporting runtime ``page_table_width`` and chunked ``live_rows``."""
    global _KIMI_SPARSE_BMS_DECODE_CLS
    if _KIMI_SPARSE_BMS_DECODE_CLS is None:
        from b12x.attention._shared.mla.kernel import UnifiedDecodeKernel

        class _KimiSparseBmsDecodeKernel(UnifiedDecodeKernel):
            @cute.jit
            def call_kimi_pertok(
                self,
                q_all: cute.Tensor,
                kv_cache_u8: cute.Tensor,
                swa_indices: cute.Tensor,
                mid_out: cute.Tensor,
                mid_lse: cute.Tensor,
                sm_scale_log2: Float32,
                latent_scale: Float32,
                topk_length: cute.Tensor,
                stride_kv_block: Int64,
                page_table_width: Int64,
                num_tokens: Int32,
                stream: cuda.CUstream,
                total_rows: Int32 | None = None,
                row_offset: Int32 | None = None,
                live_rows_ptr: cute.Pointer | None = None,
            ):
                if cutlass.const_expr(live_rows_ptr is None):
                    self.kernel_kimi_pertok(
                        q_all,
                        kv_cache_u8,
                        swa_indices,
                        mid_out,
                        mid_lse,
                        sm_scale_log2,
                        latent_scale,
                        topk_length,
                        stride_kv_block,
                        page_table_width,
                    ).launch(
                        grid=(num_tokens, self.h_blocks, self.num_splits),
                        block=[self.block_threads, 1, 1],
                        min_blocks_per_mp=self.min_blocks_per_mp,
                        stream=stream,
                    )
                else:
                    self.kernel_kimi_pertok(
                        q_all,
                        kv_cache_u8,
                        swa_indices,
                        mid_out,
                        mid_lse,
                        sm_scale_log2,
                        latent_scale,
                        topk_length,
                        stride_kv_block,
                        page_table_width,
                        total_rows,
                        row_offset,
                        live_rows_ptr,
                    ).launch(
                        grid=(num_tokens, self.h_blocks, self.num_splits),
                        block=[self.block_threads, 1, 1],
                        min_blocks_per_mp=self.min_blocks_per_mp,
                        stream=stream,
                    )

            @cute.kernel
            def kernel_kimi_pertok(
                self,
                q_all: cute.Tensor,
                kv_cache_u8: cute.Tensor,
                swa_indices: cute.Tensor,
                mid_out: cute.Tensor,
                mid_lse: cute.Tensor,
                sm_scale_log2: Float32,
                latent_scale: Float32,
                topk_length: cute.Tensor,
                stride_kv_block: Int64,
                page_table_width: Int64,
                total_rows: Int32 | None = None,
                row_offset: Int32 | None = None,
                live_rows_ptr: cute.Pointer | None = None,
            ):
                self._kernel_body(
                    q_all,
                    kv_cache_u8,
                    swa_indices,
                    mid_out,
                    mid_lse,
                    sm_scale_log2,
                    latent_scale,
                    Int32(0),
                    stride_kv_block,
                    kv_cache_u8,
                    swa_indices,
                    Int32(0),
                    Int32(0),
                    stride_kv_block,
                    topk_length,
                    swa_indices,
                    has_extra=False,
                    per_token_len=True,
                    live_rows_cap=total_rows,
                    live_rows_offset=row_offset,
                    live_rows_ptr=live_rows_ptr,
                    swa_indices_row_stride=page_table_width,
                )

        _KIMI_SPARSE_BMS_DECODE_CLS = _KimiSparseBmsDecodeKernel
    return _KIMI_SPARSE_BMS_DECODE_CLS


def _kimi_sparse_bms_traits(kv_layout):
    from dataclasses import replace

    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
        with_int_decode_record_ring,
    )

    traits = make_unified_traits(
        ModelType.GLM_NSA,
        ComputeMode.BF16,
        ScaleFormat.INT4_ASYM_G64,
        i8_rope=(kv_layout.rope_fmt == "i8"),
    )
    return with_int_decode_record_ring(replace(traits, inline_bms=True))


class _KimiSparseBmsBase:
    """Shared Kimi K3.1 selected-token BMS reader over #430 ``UnifiedDecodeKernel``.

    Reads 64-row BMS pages (``27712`` for ``i4m:bf16``, ``23616`` for ``i4m:i8``)
    indexed by physical token slots ``page_id * 64 + in_page`` in ``Int64``.
    Fixed 16 splits x 2 chunks (2048 tokens) with ``skip_empty_context_split=True``
    guarantees strict ``spec == decode`` bitwise invariance independent of live row
    counts or ``row_chunk_size``.
    """

    def __init__(self, g, max_rows: int, *, head_begin: int, output_heads: int,
                 row_chunk_size: int | None, partial_lse_base2: bool, live_rows: bool):
        from b12x.attention._shared.mla.bms import mla_bms_page_stride
        from b12x.attention._shared.mla.smem import make_smem_layout
        from b12x.attention.dense_mla._merge import DenseMlaMergeKernel
        from .kimi_mla import _ContextPartialMerge, _LiveDenseMlaMergeKernel, _align, _kv_cache_layout

        self.g = g
        self.head_begin = int(head_begin)
        self.heads = int(output_heads)
        self.splits = 16
        self.chunks_per_split = 2
        self.topk = 2048
        self.page_rows = 64
        self.partial_lse_base2 = bool(partial_lse_base2)
        self.chunked = row_chunk_size is not None
        self.row_chunk_size = int(max_rows) if row_chunk_size is None else min(int(max_rows), int(row_chunk_size))
        self.kv_layout = _kv_cache_layout(g.kv_cache)
        self.page_stride = mla_bms_page_stride(self.page_rows, self.kv_layout.record_bytes)
        traits = _kimi_sparse_bms_traits(self.kv_layout)
        hpb = int(traits.hpb)
        if self.heads % hpb != 0:
            raise ValueError(f"Kimi sparse BMS requires heads divisible by {hpb}, got {self.heads}")
        decode_cls = _kimi_sparse_bms_decode_cls()
        self.decode = decode_cls(
            traits,
            make_smem_layout(traits),
            self.page_rows,
            self.chunks_per_split,
            h_blocks=self.heads // hpb,
            num_splits=self.splits,
            num_heads=self.heads,
            q_head_dim=576,
            topk=self.topk,
            extra_topk=0,
            q_stride=(g.heads * 576, 576, 1),
            swa_indices_stride0=self.topk,
            extra_indices_stride0=self.topk,
            mid_out_stride=(self.heads * self.splits * 512, self.splits * 512, 512, 1),
            mid_lse_stride=(self.heads * self.splits, self.splits, 1),
            has_extra=False,
            pbs_extra=1,
            valid_hpb=hpb,
            head_block_offset=0,
            per_token_len=True,
            native_glm_h8=False,
            native_dsv4_h8=False,
            native_dsv4_h16=False,
            native_dsv41_fp8=False,
            vector_q=True,
            zero_masked_v=False,
            skip_empty_context_split=True,
        )
        if self.partial_lse_base2:
            self.merge = _ContextPartialMerge(self.heads, self.splits, False)
        else:
            merge_cls = _LiveDenseMlaMergeKernel if live_rows else DenseMlaMergeKernel
            self.merge = merge_cls(num_splits=self.splits, value_dim=512)
        cap = self.row_chunk_size
        part = _align(cap * self.heads * self.splits * 512 * 2)
        lse_bytes = _align(cap * self.heads * self.splits * 4)
        self.layout = {
            "num_splits": self.splits,
            "chunks_per_split": self.chunks_per_split,
            "partial_output_bytes": part,
            "partial_lse_bytes": lse_bytes,
            "scratch_bytes": part + lse_bytes,
            **({"row_chunk_size": self.row_chunk_size} if self.chunked else {}),
        }

    def scratch_bytes(self, rows: int) -> int:
        from .kimi_mla import _align

        cap = min(int(rows), self.row_chunk_size)
        n = cap * self.heads * self.splits
        return _align(n * 512 * 2) + n * 4

    @cute.jit
    def _run_chunk(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                   cache_seqlens: cute.Pointer, attn: cute.Pointer, lse: cute.Pointer,
                   scratch: cute.Pointer, count: Int32, page_table_width: Int64,
                   stream: cuda.CUstream, total_rows: Int32 | None = None,
                   row_offset: Int32 | None = None,
                   live_rows_ptr: cute.Pointer | None = None):
        h, s = self.heads, self.splits
        m = Int64(count)
        base = Int64(scratch.toint())
        po = cute.make_tensor(
            cute.recast_ptr(scratch, dtype=BFloat16),
            cute.make_layout((count, h, s, 512), stride=(h * s * 512, s * 512, 512, 1)),
        )
        pl_ptr = cute.make_ptr(
            Float32,
            base + _align_i64(m * Int64(h * s * 512 * 2)),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        pl = cute.make_tensor(pl_ptr, cute.make_layout((count, h, s), stride=(h * s, s, 1)))
        qt = cute.make_tensor(
            query + Int64(self.head_begin * 576),
            cute.make_layout((m, h, 576), stride=(self.g.heads * 576, 576, 1)),
        )
        kv = cute.make_tensor(cute.recast_ptr(kv_cache, dtype=cutlass.Uint8), cute.make_layout((1,)))
        idx = cute.make_tensor(page_table, cute.make_layout((m * page_table_width,)))
        ln = cute.make_tensor(cache_seqlens, cute.make_layout((m,)))
        scale = Float32(self.g.softmax_scale * LOG2_E)
        self.decode.call_kimi_pertok(
            qt, kv, idx, po, pl, scale, Float32(1.0), ln,
            Int64(self.page_stride), page_table_width, count, stream,
            total_rows=total_rows, row_offset=row_offset, live_rows_ptr=live_rows_ptr,
        )
        if cutlass.const_expr(self.partial_lse_base2):
            if cutlass.const_expr(live_rows_ptr is None):
                self.merge(po, pl, attn, lse, count, Int32(self.splits), stream)
            else:
                self.merge._launch(
                    po, pl, attn, lse, count, Int32(self.splits), stream,
                    total_rows=total_rows, row_offset=row_offset, live_rows_ptr=live_rows_ptr,
                )
        else:
            out_t = cute.make_tensor(attn, cute.make_layout((count, h, 512), stride=(h * 512, 512, 1)))
            lse_t = cute.make_tensor(lse, cute.make_layout((count, h), stride=(h, 1)))
            if cutlass.const_expr(live_rows_ptr is None):
                self.merge(po, pl, out_t, lse_t, Int32(self.splits), stream)
            else:
                self.merge(
                    po, pl, out_t, lse_t, Int32(self.splits),
                    total_rows, row_offset, live_rows_ptr, stream,
                )

    @cute.jit
    def _run_rows(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                  cache_seqlens: cute.Pointer, attn: cute.Pointer, lse: cute.Pointer,
                  scratch: cute.Pointer, rows: Int32, page_table_width: Int64,
                  stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.chunked):
            for first in cutlass.range(0, rows, self.row_chunk_size):
                count = min(Int32(self.row_chunk_size), rows - first)
                row = Int64(first)
                self._run_chunk(
                    query + row * Int64(self.g.heads * 576),
                    kv_cache,
                    page_table + row * page_table_width,
                    cache_seqlens + row,
                    attn + row * Int64(self.heads * 512),
                    lse + row * Int64(self.heads),
                    scratch,
                    count,
                    page_table_width,
                    stream,
                    total_rows=rows,
                    row_offset=Int32(first),
                    live_rows_ptr=live_rows_ptr,
                )
        else:
            if rows > Int32(0):
                self._run_chunk(
                    query, kv_cache, page_table, cache_seqlens, attn, lse, scratch,
                    rows, page_table_width, stream,
                    total_rows=rows, row_offset=Int32(0), live_rows_ptr=live_rows_ptr,
                )


class _KimiSparseBms(_KimiSparseBmsBase):
    def __init__(self, g, max_rows: int, row_chunk_size: int | None, *, live_rows: bool = False):
        super().__init__(
            g, max_rows, head_begin=0, output_heads=g.heads,
            row_chunk_size=row_chunk_size, partial_lse_base2=False, live_rows=live_rows,
        )

    @cute.jit
    def _launch(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self._run_rows(
            query, kv_cache, page_table, cache_seqlens, attn, lse, scratch,
            rows, page_table_width, stream, live_rows_ptr=live_rows_ptr,
        )

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                 page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream):
        self._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse,
            scratch, rows, batch, page_table_width, active_splits, stream,
        )


class _KimiSparsePartialBms(_KimiSparseBmsBase):
    def __init__(self, g, max_rows: int, head_begin: int, row_chunk_size: int | None,
                 *, live_rows: bool = False):
        super().__init__(
            g, max_rows, head_begin=head_begin, output_heads=48,
            row_chunk_size=row_chunk_size, partial_lse_base2=True, live_rows=live_rows,
        )

    @cute.jit
    def _launch(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                lse: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self._run_rows(
            query, kv_cache, page_table, cache_seqlens, attn, lse, scratch,
            rows, page_table_width, stream, live_rows_ptr=live_rows_ptr,
        )

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream):
        self._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse,
            scratch, rows, page_table_width, active_splits, stream,
        )


def compile_kimi_sparse_mla_partial_aot(g=None, *, max_rows=64, head_begin=0, row_chunk_size=None,
                                        live_rows: bool = False, bms: bool | None = None):
    """Parity-local selected-token MLA partial with base2 LSE for peer combine.

    Global index selection and shared candidate parity compaction precede this
    stage. Indices are local physical token slots; lengths may be zero. Query
    rows retain the h96 stride, while each output contains one h48 range.
    """
    from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION, mla_kv_cache_tag
    from b12x.attention._shared.mla.bms import MLA_BMS_HEADER_BYTES
    from .kimi_mla import (
        KimiMlaGeometry,
        _ContextPartial,
        _ContextPartialLive,
        _kv_cache_layout,
        _resolve_bms,
    )

    g = g or KimiMlaGeometry(name="kimi_k31_mla", norm_eps=1e-5)
    if type(g) is not KimiMlaGeometry or g.heads != 96 or head_begin not in (0, 48):
        raise ValueError("Kimi sparse Context partial requires an aligned h48 range of h96")
    use_bms = _resolve_bms(g, bms)
    if not 1 <= int(max_rows) <= 4096:
        raise ValueError("sparse MLA row capacity must be in 1..4096")
    chunk = None if row_chunk_size is None else int(row_chunk_size)
    if chunk is not None and not 1 <= chunk <= 4096:
        raise ValueError("sparse MLA row chunk size must be in 1..4096")
    if use_bms:
        launch = _KimiSparsePartialBms(g, int(max_rows), head_begin, chunk, live_rows=live_rows)
        kv_operand = Operand("kv_cache", torch.uint8, f"[pages,{launch.page_stride}]")
        kv_tag = mla_kv_cache_tag(_kv_cache_layout(g.kv_cache))
        bms_key = ("sealkv_i4_v1", kv_tag)
        bms_geometry = {
            "page_size": 64,
            "page_rows": 64,
            "page_stride_bytes": launch.page_stride,
            "header_bytes": MLA_BMS_HEADER_BYTES,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "chunks_per_split": launch.chunks_per_split,
        }
    else:
        if chunk is None:
            launch = _ContextPartial(g, int(max_rows), 2048, head_begin, 48, 16, page_size=1,
                                     live_rows=live_rows)
        else:
            from .kimi_mla import _SparsePartialChunks
            launch = _SparsePartialChunks(g, int(max_rows), chunk, head_begin, live_rows=live_rows)
        kv_operand = Operand("kv_cache", torch.uint8, f"[pool_tokens,{g.record_bytes}]")
        bms_key = ()
        bms_geometry = {"page_size": 1}
    operands = with_live_rows((
        Operand("query", torch.bfloat16, "[rows,96,576]"),
        kv_operand,
        Operand("page_table", torch.int32, "[rows,2048]", align=4),
        Operand("cache_seqlens", torch.int32, "[rows]", align=4),
        Operand("cu_seqlens_q", torch.int32, "[rows+1]", align=4),
        Operand("attn", torch.bfloat16, "[rows,48,512]", "out"),
        Operand("lse", torch.float32, "[rows,48]", "out", align=4),
        Operand("scratch", torch.uint8, "[sparse_mla_scratch_bytes]", "scratch"),
    ), live_rows)
    program_launch = _ContextPartialLive(launch) if live_rows else launch
    return compile_program(program_launch, name="kimi_sparse_mla_partial", operands=operands,
        scalars=(Scalar("rows"), Scalar("page_table_width", "int64"), Scalar("active_splits")),
        key=((g, int(max_rows), head_begin, "selected-token-gather", "base2")
             + (() if chunk is None else ("row-chunks", min(int(max_rows), chunk)))
             + (("live_rows",) if live_rows else ()) + bms_key),
        geometry={**vars(g), "max_rows": int(max_rows), "topk": 2048,
                  "head_begin": head_begin, "head_count": 48, "num_splits": 16,
                  "lse_base": 2, "record_bytes": g.record_bytes,
                  **bms_geometry,
                  **({} if chunk is None else {"row_chunk_size": min(int(max_rows), chunk)}),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": launch.scratch_bytes}, doc=compile_kimi_sparse_mla_partial_aot.__doc__)


def compile_kimi_sparse_mla_aot(g=None, *, max_rows=64, row_chunk_size=None, live_rows: bool = False,
                                bms: bool | None = None):
    """Selected-token MLA using the existing Kimi BF16 attention pipeline (or #430 BMS).

    Each query is one request. Its table contains physical token slots
    (``page_id * 64 + in_page``). Lengths count the valid leading indices
    (0..2048). They are already causal. The ordinary Kimi UV/sigmoid
    gate/output stage consumes out unchanged.
    """
    from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION, mla_kv_cache_tag
    from b12x.attention._shared.mla.bms import MLA_BMS_HEADER_BYTES
    from .kimi_mla import (
        KimiMlaGeometry,
        _Attention,
        _AttentionLive,
        _kv_cache_layout,
        _resolve_bms,
    )

    g = g or KimiMlaGeometry(name="kimi_k31_mla", norm_eps=1e-5)
    use_bms = _resolve_bms(g, bms)
    if not 1 <= int(max_rows) <= 4096:
        raise ValueError("sparse MLA row capacity must be in 1..4096")
    chunk = None if row_chunk_size is None else int(row_chunk_size)
    if chunk is not None and not 1 <= chunk <= 4096:
        raise ValueError("sparse MLA row chunk size must be in 1..4096")
    if use_bms:
        launch = _KimiSparseBms(g, int(max_rows), chunk, live_rows=live_rows)
        kv_operand = Operand("kv_cache", torch.uint8, f"[pages,{launch.page_stride}]")
        kv_tag = mla_kv_cache_tag(_kv_cache_layout(g.kv_cache))
        bms_key = ("sealkv_i4_v1", kv_tag)
        bms_geometry = {
            "page_size": 64,
            "page_rows": 64,
            "page_stride_bytes": launch.page_stride,
            "header_bytes": MLA_BMS_HEADER_BYTES,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "record_bytes": g.record_bytes,
        }
    else:
        if chunk is None:
            launch = _Attention(g, int(max_rows), 2048, "decode", page_size=1, live_rows=live_rows)
        else:
            from .kimi_mla import _SparseAttentionChunks
            launch = _SparseAttentionChunks(g, int(max_rows), chunk, live_rows=live_rows)
        kv_operand = Operand("kv_cache", torch.uint8, f"[pool_tokens,{g.record_bytes}]")
        bms_key = ()
        bms_geometry = {"page_size": 1}
    operands = with_live_rows((
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]"),
        kv_operand,
        Operand("page_table", torch.int32, "[rows,2048]", align=4),
        Operand("cache_seqlens", torch.int32, "[rows]", align=4),
        Operand("cu_seqlens_q", torch.int32, "[rows+1]", align=4),
        Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]", "out"),
        Operand("lse", torch.float32, f"[rows,{g.heads}]", "out", align=4),
        Operand("scratch", torch.uint8, "[sparse_mla_scratch_bytes]", "scratch"),
    ), live_rows)
    program_launch = _AttentionLive(launch) if live_rows else launch
    return compile_program(program_launch, name="kimi_sparse_mla", operands=operands,
        scalars=(Scalar("rows"), Scalar("batch"), Scalar("page_table_width", "int64"), Scalar("active_splits")),
        key=((g, int(max_rows), "selected-token-gather")
             + (() if chunk is None else ("row-chunks", min(int(max_rows), chunk)))
             + (("live_rows",) if live_rows else ()) + bms_key),
        geometry={**vars(g), **launch.layout, "max_rows": int(max_rows), "topk": 2048,
                  "lse_base": "e", **bms_geometry,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: launch.layout["scratch_bytes"]},
        doc=compile_kimi_sparse_mla_aot.__doc__)


def kimi_k31_bms_program_inventory(
    *,
    prefix: str = "kimik31",
    include_bms: bool = False,
    decode_rows: int = 64,
    prefill_rows: int = 4096,
) -> dict[str, tuple[int, partial]]:
    """Opt-in Kimi K3.1 (dense + sparse DSA) BMS export inventory (returns ``{}`` when ``include_bms=False``)."""
    from .kimi_mla import kimi_bms_program_inventory

    return kimi_bms_program_inventory(
        prefix=prefix,
        include_bms=include_bms,
        decode_rows=decode_rows,
        prefill_rows=prefill_rows,
        norm_eps=1e-5,
        include_sparse=True,
    )
