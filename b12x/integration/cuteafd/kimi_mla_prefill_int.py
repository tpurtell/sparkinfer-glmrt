"""Kimi K3 MLA prefill attention over compact ``i8``/``i4`` latent records (AOT wrapper).

Follows the exact ``kimi_dense_mla`` extend ABI (``scratch`` and ``active_splits``
unused since the extend route executes in a single pass with no split/merge).
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from b12x.attention._shared.kv_int_quant import parse_mla_kv_cache
from b12x.attention.dense_mla._prefill_int import DenseMlaIntPrefillKernel


class _IntPrefillAttention:
    def __init__(self, g):
        self.g = g
        self.kv_layout = parse_mla_kv_cache(g.kv_cache, latent_dim=512, rope_dim=64)
        self.record_bytes = int(self.kv_layout.record_bytes)
        self.kernel = DenseMlaIntPrefillKernel(
            num_heads=g.heads,
            kv_layout=self.kv_layout,
            page_size=int(g.page_rows),
            chunk=64,
            min_blocks=1,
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
        rows: Int32,
        batch: Int32,
        page_table_width: Int64,
        stream: cuda.CUstream,
    ):
        self.run(
            query,
            kv_cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            attn,
            lse,
            rows,
            batch,
            page_table_width,
            stream,
        )

    @cute.jit
    def run(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        rows: Int32,
        batch: Int32,
        page_table_width: Int64,
        stream: cuda.CUstream,
    ):
        g = self.g
        q = cute.make_tensor(
            cute.recast_ptr(query, dtype=cutlass.Uint8), cute.make_layout((1,))
        )
        kv = cute.make_tensor(
            cute.recast_ptr(kv_cache, dtype=cutlass.Uint8), cute.make_layout((1,))
        )
        table = cute.make_tensor(
            page_table, cute.make_layout((Int64(batch) * page_table_width,))
        )
        lengths = cute.make_tensor(cache_seqlens, cute.make_layout((batch,)))
        cu = cute.make_tensor(cu_seqlens_q, cute.make_layout((batch + Int32(1),)))
        out = cute.make_tensor(
            attn, cute.make_layout((rows, g.heads, 512), stride=(g.heads * 512, 512, 1))
        )
        lse_out = cute.make_tensor(
            lse, cute.make_layout((rows, g.heads), stride=(g.heads, 1))
        )
        self.kernel(
            q,
            kv,
            table,
            lengths,
            cu,
            out,
            lse_out,
            Float32(g.softmax_scale * math.log2(math.e)),
            Int64(g.heads * 576 * 2),
            Int64(g.page_rows * self.record_bytes),
            page_table_width,
            rows,
            batch,
            stream,
        )


class _IntPrefillAsDenseMla(_IntPrefillAttention):
    """The ``kimi_dense_mla`` extend ABI wrapper: ``scratch`` and ``active_splits`` unused."""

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
        self.run(
            query,
            kv_cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            attn,
            lse,
            rows,
            batch,
            page_table_width,
            stream,
        )


__all__ = ["_IntPrefillAsDenseMla"]
