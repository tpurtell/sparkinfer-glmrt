"""Kimi K3 MLA prefill attention over K1 int latent records (AOT program).

The extend route of ``kimi_mla`` for ``kv_cache`` content ``i8`` / ``i4``: one
split, causal, no scratch, reading the record natively (exact ``code - zp``
BF16 score operands with the FP16 group-64 scale applied in FP32; values
from the stored codes in registers).

Two builds of the latent math, selected at compile time (``int_extend_math``):
``"bf16"`` is BF16 tensor-core math over values dequantized to BF16;
``"f16"`` is FP16 tensor-core math that keeps every FP16 operand in range by
construction (see ``dense_mla._prefill_int``).
"""

from __future__ import annotations

import math
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from b12x.attention._shared.kv_int_quant import parse_mla_kv_cache
from b12x.attention.dense_mla._prefill_int import (
    CHUNK,
    HEADS_PER_TILE,
    QUERY_TILE,
    DenseMlaIntPrefillKernel,
)

from b12x.attention.dense_mla._prefill_int_bf16 import (
    DenseMlaIntPrefillKernel as DenseMlaIntPrefillKernelBf16,
)

# (chunk, query_tile, heads_per_tile, min_blocks): part of the program key.
DEFAULT_INT_PREFILL_TILE = (CHUNK, QUERY_TILE, HEADS_PER_TILE, 1)

INT_EXTEND_MATH_ENV = "B12X_KIMI_INT_EXTEND_MATH"
INT_EXTEND_MATHS = ("f16", "bf16")
# "bf16" is exact for every BF16 query.  "f16" never overflows, but its FP16
# query operand keeps BF16-tier precision only for latent features within
# 2^-30 of their (query, head) row maximum (smaller ones lose bits, those
# 2^-39 below vanish), so it stays opt-in until that range is accepted.
DEFAULT_INT_EXTEND_MATH = "bf16"


def resolve_int_extend_math(int_extend_math: str | None = None) -> str:
    """The latent-math build: the argument, else ``B12X_KIMI_INT_EXTEND_MATH``,
    else the default.  Static program identity (key and geometry)."""
    value = int_extend_math
    if value is None:
        value = os.environ.get(INT_EXTEND_MATH_ENV) or DEFAULT_INT_EXTEND_MATH
    if value not in INT_EXTEND_MATHS:
        raise ValueError(f"int_extend_math must be one of {INT_EXTEND_MATHS}, got {value!r}")
    return value


class _IntPrefillAsDenseMla:
    """The ``kimi_dense_mla`` extend ABI: scratch and active_splits are unused
    (the route never splits), so the engine's call site is unchanged."""

    def __init__(self, g, int_extend_math: str | None = None):
        self.g = g
        self.int_extend_math = resolve_int_extend_math(int_extend_math)
        self.kv_layout = parse_mla_kv_cache(g.kv_cache, latent_dim=512, rope_dim=64)
        kernel_cls = (
            DenseMlaIntPrefillKernel if self.int_extend_math == "f16"
            else DenseMlaIntPrefillKernelBf16
        )
        self.kernel = kernel_cls(
            num_heads=g.heads, kv_layout=self.kv_layout, page_size=g.page_rows,
            min_blocks=DEFAULT_INT_PREFILL_TILE[3],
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
                    Int64(g.heads * 576 * 2), Int64(g.page_rows * self.kv_layout.record_bytes),
                    page_table_width, rows, batch, stream)


__all__ = [
    "DEFAULT_INT_EXTEND_MATH",
    "DEFAULT_INT_PREFILL_TILE",
    "INT_EXTEND_MATH_ENV",
    "_IntPrefillAsDenseMla",
    "resolve_int_extend_math",
]
