"""Kimi K3 MLA prefill attention over K1 int latent records (AOT program).

The extend route of ``kimi_mla`` for ``kv_cache`` content ``i8`` / ``i4``: one
split, causal, no scratch, reading the record natively (exact ``code - zp``
BF16 score operands with the FP16 group-64 scale applied in FP32; values
dequantized to BF16 in registers).
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from b12x.attention._shared.kv_int_quant import mla_record_layout, parse_mla_kv_cache
from b12x.attention._shared.mla.bms import mla_bms_page_stride
from b12x.attention.dense_mla._prefill_int import (
    CHUNK,
    HEADS_PER_TILE,
    QUERY_TILE,
    DenseMlaIntPrefillKernel,
)

# (chunk, query_tile, heads_per_tile, min_blocks): part of the program key.
DEFAULT_INT_PREFILL_TILE = (CHUNK, QUERY_TILE, HEADS_PER_TILE, 1)


class _IntPrefillAsDenseMla:
    """The ``kimi_dense_mla`` extend ABI: scratch and active_splits are unused
    (the route never splits), so the engine's call site is unchanged."""

    def __init__(self, g, *, bms: bool = False):
        self.g = g
        raw_layout = parse_mla_kv_cache(g.kv_cache, latent_dim=512, rope_dim=64)
        use_bms = bool(bms) or raw_layout.content_fmt == "i4m"
        self.kv_layout = (
            mla_record_layout("i4", raw_layout.rope_fmt)
            if raw_layout.content_fmt == "i4m"
            else raw_layout
        )
        self.page_stride = (mla_bms_page_stride(g.page_rows, self.kv_layout.record_bytes) if use_bms
                            else g.page_rows * self.kv_layout.record_bytes)
        self.kernel = DenseMlaIntPrefillKernel(
            num_heads=g.heads, kv_layout=self.kv_layout, page_size=g.page_rows,
            min_blocks=DEFAULT_INT_PREFILL_TILE[3], bms=use_bms,
        )

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, page_table: cute.Pointer,
                 cache_seqlens: cute.Pointer, cu_seqlens_q: cute.Pointer, attn: cute.Pointer,
                 lse: cute.Pointer, scratch: cute.Pointer, rows: Int32, batch: Int32,
                 page_table_width: Int64, active_splits: Int32, stream: cuda.CUstream):
        g = self.g
        q = cute.make_tensor(cute.recast_ptr(query, dtype=cutlass.Uint8), cute.make_layout((1,)))
        kv = cute.make_tensor(cute.recast_ptr(kv_cache, dtype=cutlass.Uint8), cute.make_layout((1,)))
        table = cute.make_tensor(page_table, cute.make_layout((Int64(batch) * page_table_width,)))
        lengths = cute.make_tensor(cache_seqlens, cute.make_layout((batch,)))
        cu = cute.make_tensor(cu_seqlens_q, cute.make_layout((batch + Int32(1),)))
        out = cute.make_tensor(attn, cute.make_layout((rows, g.heads, 512), stride=(g.heads * 512, 512, 1)))
        lse_out = cute.make_tensor(lse, cute.make_layout((rows, g.heads), stride=(g.heads, 1)))
        self.kernel(q, kv, table, lengths, cu, out, lse_out,
                    Float32(g.softmax_scale * math.log2(math.e)),
                    Int64(g.heads * 576 * 2), Int64(self.page_stride),
                    page_table_width, rows, batch, stream)


__all__ = ["DEFAULT_INT_PREFILL_TILE", "_IntPrefillAsDenseMla"]
