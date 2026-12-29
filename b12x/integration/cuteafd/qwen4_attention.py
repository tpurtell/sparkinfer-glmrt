"""Native AOT Qwen 3.8 Flash Next (``qwen4_exp``) full-attention programs, family ``qwen4``.

Twelve layers (every fourth) run GQA with the QSA indexer and a sigmoid
output gate (see :class:`Qwen4Geometry`): ``H`` hidden 2560, ``N`` 24 query
heads and ``G`` 2 KV heads of 256, ``I`` 4 index heads of 128, blocks of 4
tokens, a budget of 512 blocks (every token up to 2051 visible tokens). All
weights are BF16 as the checkpoints store them. ``rows`` is the live row
count (``rows <= max_rows``); scratch regions are laid out from it (size
with ``rows = max_rows``), each 1024-byte aligned.

Caches (64-row pages; a token's record slot is ``page * 64 + position % 64``,
so a 4-token block's slots are consecutive and block-aligned):

* ``kv_cache``    u8 ``[pages, 64 * 2048]``: per token K ``[2, 256]`` BF16
  (after ``k_norm`` and RoPE) then V ``[2, 256]`` BF16;
* ``token_keys``  BF16 ``[pages * 64, 128]``: the raw (pre-norm) index key of
  every token at its record slot;
* ``index_cache`` BF16 ``[pool_pages * 64, 128]``: one key per complete block
  (``pool_slot = pool_page * 64 + (position // 4) % 64``; 64 blocks = 256
  tokens per pool page): ``rope(k_layernorm(bf16(mean(raw keys))), first
  position of the block)``.

``compile_qwen4_attn_producer_aot(g, max_rows=R)``::

    x           bf16 [rows,H]            in   attn_hyper_connection mixed input
    w_in        bf16 [13952,H]           in   cat(q_proj (per head 256 q then 256 gate rows), k_proj,
                                              v_proj, indexer.index_qk_proj (4x128 q then 128 key))
    q_norm      bf16 [256]               in   self_attn.q_norm.weight  (all norms: (1 + w), eps 1e-6)
    k_norm      bf16 [256]               in   self_attn.k_norm.weight
    iq_norm     bf16 [128]               in   indexer.q_layernorm.weight
    ik_norm     bf16 [128]               in   indexer.k_layernorm.weight
    positions   i64  [rows]              in   logical row (paging/causality, never a rotary coordinate)
    rope_positions i32 [rows,3]         in   T/H/W coordinates (theta 1e7, 64 dims, NeoX halves)
    block_rope_positions i32 [rows,3]   in   coordinates at logical row position - position % 4
    kv_slots    i64  [rows]              in   record slot (<0 skips every cache write of the row)
    pool_slots  i64  [rows]              in   index_cache slot of the block the row completes
                                              (position % 4 == 3), else -1
    kv_cache    u8   [pages,131072]      inout
    token_keys  bf16 [record_slots,128]  inout
    index_cache bf16 [pool_slots,128]    inout
    query       bf16 [rows,N,256]        out  q_norm + RoPE
    gate        bf16 [rows,N*256]        out  the output gate (pre-sigmoid)
    index_q     bf16 [rows,I,128]        out  q_layernorm + RoPE
    scratch     u8   attn_producer_scratch_bytes(rows): in-projection BF16 [rows, 13952]
    rows        int32

The block keys are built after every row's raw key is written, so a block
completed inside a step may use keys of earlier rows of the same step (its
other tokens must be in the cache already or in this step).

``compile_qwen4_index_topk_aot(g, max_rows=R, max_context=C)`` (only when some
row sees more than 2051 tokens)::

    index_q     bf16 [rows,I,128]        in   producer index_q
    positions   i64  [rows]              in   (the row sees blocks 0 .. (position + 1) // 4 - 1)
    index_cache bf16 [pool_slots,128]    in
    page_table  i32  [rows|1,stride]     in   pool pages of the row's sequence (row r's table at
                                              r * table_stride; table_stride 0: every row reads row 0's)
    output_indices i32 [rows,512]        out  selected block ids (logical, ascending), -1 padded
    scratch     u8   index_topk_scratch_bytes(rows)
    rows, table_stride int32

Score per block: ``sum_h relu(q_h . k) / sqrt(128)`` in FP32 over BF16 inputs
(b12x ``qsa`` representative scorer, tensor cores); exact radix top-512, ties
to the lower block id. ``max_context`` bounds the blocks a row may see.

``compile_qwen4_index_expand_aot(g)``::

    positions   i64  [rows]              in
    blocks      i32  [rows,512]          in   output_indices (ignored for rows that see <= 2051 tokens)
    indices     i32  [rows,2112]         out  selected logical positions, -1 padded
    lengths     i32  [rows]              out  selected count
    rows        int32

``compile_qwen4_sparse_gqa_aot(g, max_rows=R)``::

    query       bf16 [rows,N,256]        in
    kv_cache    u8   [pages,131072]      in
    positions   i64  [rows]              in
    page_table  i32  [rows|1,stride]     in   KV pages of the row's sequence (as above)
    indices     i32  [rows,2112]         in   index_expand indices
    out         bf16 [rows,N*256]        out  softmax(q.k / 16) . v over the selected tokens
    scratch     u8   sparse_gqa_scratch_bytes(rows)
    rows, table_width, table_stride, plan_rows int32
        table_width: pages in the shared table (stride 0); with table_stride > 0
        each row reads table_stride entries. plan_rows is immutable at startup.

b12x's selected-position paged GQA (``attention.paged._selected_forward``:
FP32 scores and online softmax, BF16 probabilities, FP32 PV). Explicit decode
splits every row over 64/32/16 CTAs selected by startup plan_rows (1 / <=4 / >4),
then merges FP32 partials. Explicit prefill writes BF16 directly at any live width.

``fp8_only="decode" | "prefill"`` (producer and attn_o): ``w_in`` / ``w_o`` are
taken as E4M3 only, ``w_in_fp8``/``w_in_scale`` and ``w_o_fp8``/``w_o_scale``
(FP32 128x128 block scales ``[ceil(N/128), K/128]``, one layout for decode and
prefill), no BF16 weight operand: decode programs run FP8 GEMV tiles up to the
program's decode capacity (``max_rows``; bitwise the ``fp8`` programs'
E4M3 route); prefill
programs take ``fp8_rows`` (0: W8A16, bitwise the BF16 program over
``bf16(w * s)``; nonzero: W8A8, E4M3 activations per row and 128-K block).
Their scratch appends the W8A8 rows (prefill) after the regions below.

``compile_qwen4_attn_o_aot(g, max_rows=R)``::

    attn        bf16 [rows,N*256]        in   sparse_gqa out
    gate        bf16 [rows,N*256]        in   producer gate
    w_o         bf16 [H,N*256]           in   o_proj
    out         bf16 [rows,H]            out  attention output (before the hyper-connection injection)
    scratch     u8   attn_o_scratch_bytes(rows): gated BF16 [rows, N*256]
    rows        int32
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from ._fp8_weights import Fp8Projection, check_w8_mode, decode_gemv_rows, fp8_only_operands, fp8_operands, projection, \
    w8_scalars
from ._common import QWEN38_FLASH_NEXT, AotProgram, Operand, Qwen4Geometry, Qwen4MoeGeometry, Scalar, compile_program, qwen_core_name, \
    qwen4moe_decode_tiles
from ._glm_kernels import glm_projection
from ._live_rows import with_live_rows
from ._qwen4_attention_kernels import (
    Qwen4AttnPost,
    Qwen4BlockTopK,
    Qwen4GateMul,
    Qwen4IndexExpand,
    Qwen4PoolKeys,
    Qwen4RowTables,
)
from ._qwen4_tp2 import Fp32Projection, fp32_output

__all__ = [
    "attn_o_scratch_bytes",
    "attn_producer_scratch_bytes",
    "compile_qwen4_attn_o_aot",
    "compile_qwen4_attn_producer_aot",
    "compile_qwen4_attn_projection_aot",
    "compile_qwen4_attn_post_aot",
    "compile_qwen4_index_expand_aot",
    "compile_qwen4_index_topk_aot",
    "compile_qwen4_sparse_gqa_aot",
    "index_topk_scratch_bytes",
    "sparse_gqa_scratch_bytes",
    "split_count",
]

_ALIGN = 1024
SPLIT_MAX_ROWS = 64
TOPK_CHUNK_ROWS = 256
# Prefill scorer CTAs per row. Decode keeps one CTA per tile of max_context: at 1M tokens any fixed count is slower.
TOPK_PREFILL_ROW_CTAS = 8


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


@cute.jit
def _align_i64(value: Int64) -> Int64:
    return (value + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)


def _ptr(dtype, address, align: int = 16):
    return cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


def _check_rows(max_rows: int) -> int:
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    return int(max_rows)


def split_count(rows: int) -> int:
    """Splits per row of the split (``rows <= 64``) attention route."""
    rows = int(rows)
    return 64 if rows == 1 else 32 if rows <= 4 else 16


# ---------------------------------------------------------------------------
# Producer
# ---------------------------------------------------------------------------


def attn_producer_scratch_bytes(g: Qwen4Geometry, rows: int) -> int:
    return _align(max(int(rows), 1) * g.attn_in_width * 2)


class _AttentionProjection:
    def __init__(self, g: Qwen4Geometry, max_rows: int, fp8: bool = False):
        moe = isinstance(g, Qwen4MoeGeometry)
        head_split = moe and g.kv_heads == 1
        self.proj = projection(
            g.attn_in_width, g.hidden, fp8, decode_rows=decode_gemv_rows(max_rows), fixed_bf16=moe,
            fixed_tiles=qwen4moe_decode_tiles(g.attn_in_width, g.hidden, head_split=head_split) if moe else (),
        )

    @cute.jit
    def body(self, x: cute.Pointer, w_in: cute.Pointer, w_in_fp8: cute.Pointer,
             w_in_scale: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        self.proj(x, w_in, w_in_fp8, w_in_scale,
                  _ptr(cutlass.BFloat16, Int64(scratch.toint())), rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.body(x, w_in, w_in, w_in, scratch, rows, stream)


class _AttentionProjectionLive:
    def __init__(self, inner: _AttentionProjection):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, w_in, w_in, w_in, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


class _AttentionProjectionFp8(_AttentionProjection):
    def __init__(self, g: Qwen4Geometry, max_rows: int):
        super().__init__(g, max_rows, fp8=True)

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, w_in_fp8: cute.Pointer,
                 w_in_scale: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, w_in, w_in_fp8, w_in_scale, scratch, rows, stream)


class _AttentionProjectionFp8Live:
    def __init__(self, inner: _AttentionProjectionFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, w_in_fp8: cute.Pointer,
                 w_in_scale: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, w_in, w_in_fp8, w_in_scale, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


class _AttentionProjectionW8:
    def __init__(self, g: Qwen4Geometry, max_rows: int, prefill: bool):
        self.width = g.attn_in_width
        self.proj = Fp8Projection(g.attn_in_width, g.hidden, decode_rows=decode_gemv_rows(max_rows),
                                  prefill_rows=int(max_rows) if prefill else None)

    @cute.jit
    def body(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        base = Int64(scratch.toint())
        proj = _ptr(cutlass.BFloat16, base)
        qscratch = base + _align_i64(Int64(rows) * Int64(self.width * 2))
        self.proj(x, w_in_fp8, w_in_scale, proj, rows, fp8_rows, qscratch, stream, live_rows_ptr=live_rows_ptr)


class _AttentionProjectionW8Decode(_AttentionProjectionW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, w_in_fp8, w_in_scale, scratch, rows, Int32(self.proj.max_gemv_rows), stream)


class _AttentionProjectionW8DecodeLive:
    def __init__(self, inner: _AttentionProjectionW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, w_in_fp8, w_in_scale, scratch, rows, Int32(self.inner.proj.max_gemv_rows), stream,
                        live_rows_ptr=live_rows_ptr)


class _AttentionProjectionW8Prefill(_AttentionProjectionW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(x, w_in_fp8, w_in_scale, scratch, rows, fp8_rows, stream)


def compile_qwen4_attn_projection_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, max_rows: int,
                                     fp8: bool = False, fp8_only: str | None = None,
                                     live_rows: bool = False) -> AotProgram:
    """Only the native in-projection; output is the BF16 prefix of producer scratch."""
    if isinstance(g, Qwen4MoeGeometry) and (fp8 or fp8_only is not None):
        raise ValueError("Qwen4 MoE attention requires checkpoint BF16 projections")
    max_rows = _check_rows(max_rows)
    if fp8_only is not None and fp8:
        raise ValueError("fp8 and fp8_only are exclusive")
    prefill = fp8_only is not None and check_w8_mode(fp8_only) == "prefill"
    if live_rows and prefill:
        raise ValueError("live_rows is supported only for decode attn_projection programs")
    if fp8_only is not None:
        launch = (_AttentionProjectionW8Prefill if prefill else _AttentionProjectionW8Decode)(g, max_rows, prefill)
        program_launch = _AttentionProjectionW8DecodeLive(launch) if live_rows else launch
        weights = fp8_only_operands("w_in", g.attn_in_width, g.hidden, prefill=prefill)
    else:
        launch = (_AttentionProjectionFp8 if fp8 else _AttentionProjection)(g, max_rows)
        program_launch = (_AttentionProjectionFp8Live(launch) if fp8 else _AttentionProjectionLive(launch)) \
            if live_rows else launch
        weights = (Operand("w_in", torch.bfloat16, f"[{g.attn_in_width},{g.hidden}]"),
                   *(fp8_operands("w_in", g.attn_in_width, g.hidden) if fp8 else ()))
    geometry = {"hidden": g.hidden, "in_width": g.attn_in_width, "max_rows": max_rows,
                "fp8_weights": "only" if fp8_only is not None else fp8}
    if fp8_only is not None:
        geometry["mode"] = fp8_only
    if live_rows:
        geometry["live_rows"] = True
    return compile_program(
        program_launch, name=qwen_core_name(g, "attn_projection"), operands=with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"), *weights,
            Operand("scratch", torch.uint8, "[attn_producer_scratch_bytes]", "scratch"),
        ), live_rows),
        scalars=w8_scalars(prefill) if fp8_only is not None else (Scalar("rows"),),
        key=(g.attn_in_width, g.hidden, max_rows, fp8_only, fp8, launch.proj.key())
        + (("live_rows",) if live_rows else ()),
        geometry=geometry,
        scratch={"scratch": lambda rows: attn_producer_scratch_bytes(g, rows)
                 + (launch.proj.prefill_scratch_bytes(rows) if fp8_only is not None else 0)},
    )


class _AttentionPost:
    def __init__(self, g: Qwen4Geometry, kv_format: str):
        self.post = Qwen4AttnPost(g, kv_format)
        self.pool = Qwen4PoolKeys(g)

    @cute.jit
    def body(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
             ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
             kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer,
             token_keys: cute.Pointer, index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
             index_q: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        self.post._launch(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache, token_keys,
                          query, gate, index_q, rows, stream, live_rows_ptr=live_rows_ptr)
        self.pool._launch(block_rope_positions, kv_slots, pool_slots, ik_norm, token_keys, index_cache, rows, stream,
                          live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                 ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer,
                 token_keys: cute.Pointer, index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
                 index_q: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, block_rope_positions,
                  kv_slots, pool_slots, kv_cache, token_keys, index_cache, query, gate, index_q, rows, stream)


class _AttentionPostLive:
    def __init__(self, inner: _AttentionPost):
        self.inner = inner

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                 ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer,
                 token_keys: cute.Pointer, index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
                 index_q: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, block_rope_positions,
                        kv_slots, pool_slots, kv_cache, token_keys, index_cache, query, gate, index_q,
                        rows, stream, live_rows_ptr=live_rows_ptr)


class _AttentionPostBms:
    def __init__(self, g: Qwen4Geometry, kv_format: str):
        self.post = Qwen4AttnPost(g, kv_format)
        self.pool = Qwen4PoolKeys(g)

    @cute.jit
    def body(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
             ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
             kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer,
             token_keys: cute.Pointer, index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
             index_q: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
             launch_rows: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
             launch_rows_stride: Int64, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            self.post._launch(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache, token_keys,
                              query, gate, index_q, rows, stream, live_rows_ptr=live_rows_ptr,
                              staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                              staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride)
            self.pool._launch(block_rope_positions, kv_slots, pool_slots, ik_norm, token_keys, index_cache, rows,
                              stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                 ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer,
                 token_keys: cute.Pointer, index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
                 index_q: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.body(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, block_rope_positions,
                  kv_slots, pool_slots, kv_cache, token_keys, index_cache, query, gate, index_q,
                  staging, staging_slots, launch_rows, rows, staging_slot_stride, launch_rows_stride, stream)


class _AttentionPostBmsLive:
    def __init__(self, inner: _AttentionPostBms):
        self.inner = inner

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                 ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer,
                 token_keys: cute.Pointer, index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
                 index_q: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, block_rope_positions,
                        kv_slots, pool_slots, kv_cache, token_keys, index_cache, query, gate, index_q,
                        staging, staging_slots, launch_rows, rows, staging_slot_stride, launch_rows_stride,
                        stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4_attn_post_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, max_rows: int,
                                kv_format: str = "bf16", live_rows: bool = False) -> AotProgram:
    """Format-specific writer and index pool, independent of projection weights or row capacity.

    For BMS formats (``"i4m"``, ``"i8:i4m"``), appends ``staging``, ``staging_slots``, and
    ``launch_rows`` pointers (before optional ``live_rows_ptr``) and scalars
    ``(rows, staging_slot_stride, launch_rows_stride)``:

    * **Page-crossing staging precondition (Review #1152 I1):** within a single launch, all rows
      sharing a non-negative ``staging_slots[row] == s`` must map to the same 64-token physical
      page (``kv_slots[row] // 64``). The runtime must split any decode, verify, cold-replay, or
      mid-page-resume chunk that crosses a 64-token page boundary and seal page ``N`` before
      writing rows of page ``N + 1`` into slot ``s``.
    * **Prefill ``BmsLaunchRows`` contract (Review #1152 I2 Option (a)):** persistent open-page
      ``staging`` remains ``[max_seqs, num_bms_layers, 64, C]`` (1 page per request). Complete
      interior prefill pages pass ``staging_slots[row] == -1`` (skipping ``staging``) and set
      ``launch_rows_stride = C`` so post-RoPE BF16 rows land linearly in reusable ``launch_rows``
      (``[rows, C]``) for ``compile_gqa_bms_seal_from_launch_rows_aot``. Decode sets
      ``launch_rows_stride = 0`` to skip ``launch_rows`` writes with zero dereference.
    * **Host alignment assertion (Review #1152 N3):** ``staging_slot_stride`` must be a
      non-negative multiple of 8 BF16 elements (16-byte aligned), and ``launch_rows_stride`` must
      be 0 or a multiple of 8 >= ``staging_channels``.
    """
    from b12x.attention._shared.gqa_int_cache import GQA_BMS_FORMATS
    from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION
    from .gqa_bms_seal import validate_launch_rows_stride, validate_staging_slot_stride

    max_rows = _check_rows(max_rows)
    record_bytes = g.kv_record_bytes(kv_format)
    page_stride_bytes = g.kv_page_stride_bytes(kv_format)
    is_bms = kv_format in GQA_BMS_FORMATS
    if is_bms:
        launch = _AttentionPostBms(g, kv_format)
        program_launch = _AttentionPostBmsLive(launch) if live_rows else launch
        bms_channels = launch.post.bms_channels
        bms_operands = (
            Operand("staging", torch.bfloat16, f"[staging_slots,{g.page_rows},{bms_channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand(
                "launch_rows",
                torch.bfloat16,
                f"[rows,{bms_channels}]",
                "out",
                note="per-launch BF16 BMS rows [rows, C] for prefill sealing; ignored when launch_rows_stride == 0",
            ),
        )
        scalars = (
            Scalar("rows"),
            Scalar(
                "staging_slot_stride",
                "int64",
                "BF16 elements between staging slots (non-negative multiple of 8)",
            ),
            Scalar(
                "launch_rows_stride",
                "int64",
                f"BF16 elements between launch_rows rows (0 disables writes on decode; multiple of 8 >= {bms_channels} on prefill)",
            ),
        )
        key = (
            "mrope-v1",
            max_rows,
            g,
            kv_format,
            "sealkv_i4_v2_launch_rows",
        ) + (("live_rows",) if live_rows else ())
        extra_geometry = {
            "kv_cache": kv_format,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "header_bytes": launch.post.page_layout.header_bytes,
            "page_stride_bytes": page_stride_bytes,
            "staging_channels": bms_channels,
            "staging_row_bytes": bms_channels * 2,
        }

        def _validate_bms_post_scalars(vals, *, _channels=bms_channels) -> None:
            _, slot_stride, launch_stride = vals
            validate_staging_slot_stride(slot_stride)
            validate_launch_rows_stride(launch_stride, min_channels=_channels)

        validate_scalars = _validate_bms_post_scalars
    else:
        launch = _AttentionPost(g, kv_format)
        program_launch = _AttentionPostLive(launch) if live_rows else launch
        bms_operands = ()
        scalars = (Scalar("rows"),)
        key = ("mrope-v1", max_rows, g, kv_format) + (("live_rows",) if live_rows else ())
        extra_geometry = {}
        validate_scalars = None
    return compile_program(
        program_launch, name=qwen_core_name(g, "attn_post"), operands=with_live_rows((
            Operand("proj", torch.bfloat16, f"[rows,{g.attn_in_width}]"),
            Operand("q_norm", torch.bfloat16, f"[{g.head_dim}]"),
            Operand("k_norm", torch.bfloat16, f"[{g.head_dim}]"),
            Operand("iq_norm", torch.bfloat16, f"[{g.index_head_dim}]"),
            Operand("ik_norm", torch.bfloat16, f"[{g.index_head_dim}]"),
            Operand("rope_positions", torch.int32, "[rows,3]", align=4),
            Operand("block_rope_positions", torch.int32, "[rows,3]", align=4),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("pool_slots", torch.int64, "[rows]", align=8),
            Operand("kv_cache", torch.uint8, f"[pages,{page_stride_bytes}]", "inout"),
            Operand("token_keys", torch.bfloat16, f"[record_slots,{g.index_head_dim}]", "inout"),
            Operand("index_cache", torch.bfloat16, f"[pool_slots,{g.index_head_dim}]", "inout"),
            Operand("query", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]", "out"),
            Operand("gate", torch.bfloat16, f"[rows,{g.heads * g.head_dim}]", "out"),
            Operand("index_q", torch.bfloat16, f"[rows,{g.index_heads},{g.index_head_dim}]", "out"),
            *bms_operands,
        ), live_rows),
        scalars=scalars,
        key=key,
        geometry={"hidden": g.hidden, "heads": g.heads, "kv_heads": g.kv_heads, "head_dim": g.head_dim,
                  "index_heads": g.index_heads, "rope_dim": g.rope_dim, "rope_theta": g.rope_theta,
                  "mrope_section": [11, 11, 10], "record_bytes": record_bytes,
                  "kv_format": kv_format, "page_rows": g.page_rows, "eps": g.norm_eps, "max_rows": max_rows,
                  **extra_geometry,
                  **({"live_rows": True} if live_rows else {})},
        validate_scalars=validate_scalars,
    )


class _Producer:
    def __init__(self, g: Qwen4Geometry, max_rows: int, fp8: bool = False, kv_format: str = "bf16"):
        self.g, self.fp8, self.kv_format = g, bool(fp8), kv_format
        self.proj = projection(g.attn_in_width, g.hidden, self.fp8, decode_rows=decode_gemv_rows(max_rows))
        self.post = Qwen4AttnPost(g, kv_format)
        self.pool = Qwen4PoolKeys(g)

    def key(self) -> tuple:
        return (self.proj.key(), self.g, self.fp8, self.kv_format)

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 iq_norm: cute.Pointer, ik_norm: cute.Pointer, positions: cute.Pointer,
                 rope_positions: cute.Pointer, block_rope_positions: cute.Pointer, kv_slots: cute.Pointer,
                 pool_slots: cute.Pointer, kv_cache: cute.Pointer, token_keys: cute.Pointer,
                 index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, w_in, w_in, w_in, q_norm, k_norm, iq_norm, ik_norm, positions,
                  rope_positions, block_rope_positions, kv_slots, pool_slots, kv_cache,
                  token_keys, index_cache, query, gate, index_q, scratch, rows, stream)

    @cute.jit
    def body(self, x: cute.Pointer, w_in: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
             q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer, ik_norm: cute.Pointer,
             positions: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer,
             token_keys: cute.Pointer, index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
             index_q: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        proj = _ptr(cutlass.BFloat16, Int64(scratch.toint()))
        self.proj(x, w_in, w_in_fp8, w_in_scale, proj, rows, stream, live_rows_ptr=live_rows_ptr)
        self.post._launch(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache, token_keys,
                          query, gate, index_q, rows, stream, live_rows_ptr=live_rows_ptr)
        self.pool._launch(block_rope_positions, kv_slots, pool_slots, ik_norm, token_keys, index_cache, rows, stream,
                          live_rows_ptr=live_rows_ptr)


class _ProducerLive:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer,
                 iq_norm: cute.Pointer, ik_norm: cute.Pointer, positions: cute.Pointer,
                 rope_positions: cute.Pointer, block_rope_positions: cute.Pointer, kv_slots: cute.Pointer,
                 pool_slots: cute.Pointer, kv_cache: cute.Pointer, token_keys: cute.Pointer,
                 index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, w_in, w_in, w_in, q_norm, k_norm, iq_norm, ik_norm, positions,
                        rope_positions, block_rope_positions, kv_slots, pool_slots, kv_cache,
                        token_keys, index_cache, query, gate, index_q, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _ProducerFp8(_Producer):
    def __init__(self, g: Qwen4Geometry, max_rows: int, kv_format: str = "bf16"):
        super().__init__(g, max_rows, fp8=True, kv_format=kv_format)

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
                 q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer, ik_norm: cute.Pointer,
                 positions: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer,
                 token_keys: cute.Pointer, index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
                 index_q: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, w_in, w_in_fp8, w_in_scale, q_norm, k_norm, iq_norm, ik_norm, positions,
                  rope_positions, block_rope_positions, kv_slots, pool_slots,
                  kv_cache, token_keys, index_cache, query, gate, index_q, scratch, rows, stream)


class _ProducerFp8Live:
    def __init__(self, inner: _ProducerFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer,
                 q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer, ik_norm: cute.Pointer,
                 positions: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer,
                 token_keys: cute.Pointer, index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
                 index_q: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, w_in, w_in_fp8, w_in_scale, q_norm, k_norm, iq_norm, ik_norm, positions,
                        rope_positions, block_rope_positions, kv_slots, pool_slots,
                        kv_cache, token_keys, index_cache, query, gate, index_q, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _ProducerW8:
    """The producer over an FP8-only in-projection (``Fp8Projection``, no BF16 copy)."""

    def __init__(self, g: Qwen4Geometry, max_rows: int, prefill: bool, kv_format: str = "bf16"):
        self.g, self.kv_format = g, kv_format
        self.proj = Fp8Projection(g.attn_in_width, g.hidden, decode_rows=decode_gemv_rows(max_rows),
                                  prefill_rows=int(max_rows) if prefill else None)
        self.post = Qwen4AttnPost(g, kv_format)
        self.pool = Qwen4PoolKeys(g)

    def key(self) -> tuple:
        return ("w8", self.proj.key(), self.g, self.kv_format)

    def scratch_bytes(self, rows: int) -> int:
        return attn_producer_scratch_bytes(self.g, rows) + self.proj.prefill_scratch_bytes(rows)

    @cute.jit
    def body(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, q_norm: cute.Pointer,
             k_norm: cute.Pointer, iq_norm: cute.Pointer, ik_norm: cute.Pointer, positions: cute.Pointer,
                 rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
             kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer, token_keys: cute.Pointer,
             index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        base = Int64(scratch.toint())
        proj = _ptr(cutlass.BFloat16, base)
        qscratch = base + _align_i64(Int64(rows) * Int64(self.g.attn_in_width * 2))
        self.proj(x, w_in_fp8, w_in_scale, proj, rows, fp8_rows, qscratch, stream, live_rows_ptr=live_rows_ptr)
        self.post._launch(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache, token_keys,
                          query, gate, index_q, rows, stream, live_rows_ptr=live_rows_ptr)
        self.pool._launch(block_rope_positions, kv_slots, pool_slots, ik_norm, token_keys, index_cache, rows, stream,
                          live_rows_ptr=live_rows_ptr)


class _ProducerW8Decode(_ProducerW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, q_norm: cute.Pointer,
                 k_norm: cute.Pointer, iq_norm: cute.Pointer, ik_norm: cute.Pointer, positions: cute.Pointer,
                 rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer, token_keys: cute.Pointer,
                 index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, w_in_fp8, w_in_scale, q_norm, k_norm, iq_norm, ik_norm, positions,
                  rope_positions, block_rope_positions, kv_slots, pool_slots,
                  kv_cache, token_keys, index_cache, query, gate, index_q, scratch, rows,
                  Int32(self.proj.max_gemv_rows), stream)


class _ProducerW8DecodeLive:
    def __init__(self, inner: _ProducerW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, q_norm: cute.Pointer,
                 k_norm: cute.Pointer, iq_norm: cute.Pointer, ik_norm: cute.Pointer, positions: cute.Pointer,
                 rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer, token_keys: cute.Pointer,
                 index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, w_in_fp8, w_in_scale, q_norm, k_norm, iq_norm, ik_norm, positions,
                        rope_positions, block_rope_positions, kv_slots, pool_slots,
                        kv_cache, token_keys, index_cache, query, gate, index_q, scratch, rows,
                        Int32(self.inner.proj.max_gemv_rows), stream, live_rows_ptr=live_rows_ptr)


class _ProducerW8Prefill(_ProducerW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_in_fp8: cute.Pointer, w_in_scale: cute.Pointer, q_norm: cute.Pointer,
                 k_norm: cute.Pointer, iq_norm: cute.Pointer, ik_norm: cute.Pointer, positions: cute.Pointer,
                 rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 kv_slots: cute.Pointer, pool_slots: cute.Pointer, kv_cache: cute.Pointer, token_keys: cute.Pointer,
                 index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(x, w_in_fp8, w_in_scale, q_norm, k_norm, iq_norm, ik_norm, positions,
                  rope_positions, block_rope_positions, kv_slots, pool_slots,
                  kv_cache, token_keys, index_cache, query, gate, index_q, scratch, rows, fp8_rows, stream)


def compile_qwen4_attn_producer_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, max_rows: int,
                                    fp8: bool = False, fp8_only: str | None = None,
                                    kv_format: str = "bf16", live_rows: bool = False) -> AotProgram:
    """Full-attention producer for ``rows <= max_rows``; see the module docstring.
    ``fp8`` adds ``w_in_fp8``/``w_in_scale`` (E4M3, FP32 128x128 block scales) for rows up to
    the program's decode capacity; ``fp8_only`` (``"decode"`` /
    ``"prefill"``) takes them in place of ``w_in``."""
    if isinstance(g, Qwen4MoeGeometry):
        raise ValueError("Qwen4 MoE uses the separate attention projection and record writer")
    from b12x.attention._shared.gqa_int_cache import GQA_BMS_FORMATS

    g.kv_record_bytes(kv_format)
    if kv_format in GQA_BMS_FORMATS:
        raise ValueError(
            f"BMS kv_format {kv_format!r} requires split compile_qwen4_attn_projection_aot + "
            "compile_qwen4_attn_post_aot with staging operands"
        )
    max_rows = _check_rows(max_rows)
    if fp8_only is not None and fp8:
        raise ValueError("fp8 and fp8_only are exclusive")
    prefill = fp8_only is not None and check_w8_mode(fp8_only) == "prefill"
    if live_rows and prefill:
        raise ValueError("live_rows is supported only for decode attn_producer programs")
    if fp8_only is not None:
        launch = (_ProducerW8Prefill if prefill else _ProducerW8Decode)(g, max_rows, prefill, kv_format)
        program_launch = _ProducerW8DecodeLive(launch) if live_rows else launch
    else:
        launch = (_ProducerFp8 if fp8 else _Producer)(g, max_rows, kv_format=kv_format)
        program_launch = (_ProducerFp8Live(launch) if fp8 else _ProducerLive(launch)) if live_rows else launch
    h, n, d, ih = g.hidden, g.heads, g.head_dim, g.index_heads
    weights = (fp8_only_operands("w_in", g.attn_in_width, h, prefill=prefill) if fp8_only is not None else
               (Operand("w_in", torch.bfloat16, f"[{g.attn_in_width},{h}]"),
                *(fp8_operands("w_in", g.attn_in_width, h) if fp8 else ())))
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        *weights,
        Operand("q_norm", torch.bfloat16, f"[{d}]"),
        Operand("k_norm", torch.bfloat16, f"[{d}]"),
        Operand("iq_norm", torch.bfloat16, f"[{g.index_head_dim}]"),
        Operand("ik_norm", torch.bfloat16, f"[{g.index_head_dim}]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("rope_positions", torch.int32, "[rows,3]", align=4),
        Operand("block_rope_positions", torch.int32, "[rows,3]", align=4),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("pool_slots", torch.int64, "[rows]", align=8),
        Operand("kv_cache", torch.uint8, f"[pages,{g.page_rows * g.kv_record_bytes(kv_format)}]", "inout"),
        Operand("token_keys", torch.bfloat16, f"[record_slots,{g.index_head_dim}]", "inout"),
        Operand("index_cache", torch.bfloat16, f"[pool_slots,{g.index_head_dim}]", "inout"),
        Operand("query", torch.bfloat16, f"[rows,{n},{d}]", "out"),
        Operand("gate", torch.bfloat16, f"[rows,{n * d}]", "out"),
        Operand("index_q", torch.bfloat16, f"[rows,{ih},{g.index_head_dim}]", "out"),
        Operand("scratch", torch.uint8, "[attn_producer_scratch_bytes]", "scratch"),
    ), live_rows)
    if fp8_only is not None:
        return compile_program(
            program_launch, name=qwen_core_name(g, "attn_producer"), operands=operands, scalars=w8_scalars(prefill),
            key=("mrope-v1", max_rows, fp8_only, launch.key()) + (("live_rows",) if live_rows else ()),
            geometry={"hidden": h, "heads": n, "kv_heads": g.kv_heads, "head_dim": d, "index_heads": ih,
                      "rope_dim": g.rope_dim, "rope_theta": g.rope_theta, "mrope_section": [11, 11, 10], "record_bytes": g.kv_record_bytes(kv_format), "kv_format": kv_format,
                      "page_rows": g.page_rows, "eps": g.norm_eps, "max_rows": max_rows, "fp8_weights": "only",
                      "mode": fp8_only, **({"live_rows": True} if live_rows else {})},
            scratch={"scratch": launch.scratch_bytes},
            doc=__doc__,
        )
    return compile_program(
        program_launch, name=qwen_core_name(g, "attn_producer"), operands=operands, scalars=(Scalar("rows"),),
        key=("mrope-v1", max_rows, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "heads": n, "kv_heads": g.kv_heads, "head_dim": d, "index_heads": ih,
                  "rope_dim": g.rope_dim, "rope_theta": g.rope_theta, "mrope_section": [11, 11, 10], "record_bytes": g.kv_record_bytes(kv_format), "kv_format": kv_format,
                  "page_rows": g.page_rows, "eps": g.norm_eps, "max_rows": max_rows, "fp8_weights": fp8,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: attn_producer_scratch_bytes(g, rows)},
        doc=__doc__,
    )


# ---------------------------------------------------------------------------
# QSA block top-k and expansion
# ---------------------------------------------------------------------------


def _topk_layout(g: Qwen4Geometry, max_rows: int, max_context: int) -> dict[str, int]:
    rows = max(int(max_rows), 1)
    chunk = min(rows, TOPK_CHUNK_ROWS)
    groups = int(max_context) // g.index_block
    offsets, at = {}, 0
    for name, nbytes in (("requests", rows * 4), ("lengths", rows * 4), ("counts", chunk * 4),
                         ("merges", chunk * 4), ("scores", chunk * groups * 4)):
        offsets[name] = at
        at += _align(nbytes)
    offsets["nbytes"] = at
    offsets["chunk"] = chunk
    offsets["groups"] = groups
    return offsets


def index_topk_scratch_bytes(g: Qwen4Geometry, rows: int, max_context: int) -> int:
    """requests/lengths i32 [rows], counts/merges i32 [chunk], FP32 scores [chunk, max_context / 4]
    (``chunk = min(rows, 256)``)."""
    return _topk_layout(g, rows, max_context)["nbytes"]


class _IndexTopK:
    def __init__(self, g: Qwen4Geometry, max_rows: int, max_context: int):
        from b12x.attention.qsa._score_cute import _RepresentativeScoreKernel

        self.g = g
        self.layout = _topk_layout(g, max_rows, max_context)
        groups = self.layout["groups"]
        self.score = _RepresentativeScoreKernel(g.index_heads, g.index_head_dim, g.index_block, g.page_rows,
                                                groups, g.index_blocks,
                                                row_ctas=TOPK_PREFILL_ROW_CTAS if max_rows > TOPK_CHUNK_ROWS else None)
        self.topk = Qwen4BlockTopK(k=g.index_blocks, block=g.index_block, max_groups=groups)
        self.tables = Qwen4RowTables()

    def key(self) -> tuple:
        return (tuple(sorted(self.layout.items())), self.g, self.score.row_ctas)

    @cute.jit
    def body(self, index_q: cute.Pointer, positions: cute.Pointer, index_cache: cute.Pointer,
             page_table: cute.Pointer, output_indices: cute.Pointer, scratch: cute.Pointer, rows: Int32,
             table_stride: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        L = self.layout
        g = self.g
        base = Int64(scratch.toint())
        requests = _ptr(Int32, base + Int64(L["requests"]), 4)
        lengths = _ptr(Int32, base + Int64(L["lengths"]), 4)
        counts = _ptr(Int32, base + Int64(L["counts"]), 4)
        merges = _ptr(Int32, base + Int64(L["merges"]), 4)
        scores = _ptr(Float32, base + Int64(L["scores"]), 4)
        self.tables._launch(positions, requests, lengths, rows, Int32(0), stream, live_rows_ptr=live_rows_ptr)
        q_row = g.index_heads * g.index_head_dim * 2
        # A row sees no blocks past its own page table, so decode launches no tiles there.
        groups = Int32(L["groups"])
        if table_stride > Int32(0):
            groups = cutlass.min(groups, table_stride * Int32(g.page_rows))
        start = Int32(0)
        while start < rows:
            n = cutlass.min(Int32(L["chunk"]), rows - start)
            s64 = Int64(start)
            q = _ptr(cutlass.BFloat16, Int64(index_q.toint()) + s64 * Int64(q_row))
            pos = _ptr(Int64, Int64(positions.toint()) + s64 * Int64(8), 8)
            req = _ptr(Int32, Int64(requests.toint()) + s64 * Int64(4), 4)
            out = _ptr(Int32, Int64(output_indices.toint()) + s64 * Int64(g.index_blocks * 4), 4)
            self.score._launch((q, pos, req, lengths, index_cache, page_table, scores, counts, merges),
                               (Int64(g.page_rows * g.index_head_dim), Int64(g.index_head_dim), Int64(table_stride),
                                Int64(L["groups"])),
                               n, Int32(0), groups, stream,
                               live_rows_ptr=live_rows_ptr, live_rows_cap=rows, row_offset=start)
            self.topk._launch(pos, scores, out, n, Int64(L["groups"]), stream,
                              live_rows_ptr=live_rows_ptr, live_rows_cap=rows, row_offset=start)
            start = start + n

    @cute.jit
    def __call__(self, index_q: cute.Pointer, positions: cute.Pointer, index_cache: cute.Pointer,
                 page_table: cute.Pointer, output_indices: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 table_stride: Int32, stream: cuda.CUstream):
        self.body(index_q, positions, index_cache, page_table, output_indices, scratch, rows, table_stride, stream)


class _IndexTopKLive:
    def __init__(self, inner: _IndexTopK):
        self.inner = inner

    @cute.jit
    def __call__(self, index_q: cute.Pointer, positions: cute.Pointer, index_cache: cute.Pointer,
                 page_table: cute.Pointer, output_indices: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, table_stride: Int32, stream: cuda.CUstream):
        self.inner.body(index_q, positions, index_cache, page_table, output_indices, scratch, rows, table_stride,
                        stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4_index_topk_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, max_rows: int,
                                 max_context: int = 65536, live_rows: bool = False) -> AotProgram:
    """QSA top-512 blocks per row; see the module docstring."""
    max_rows = _check_rows(max_rows)
    if int(max_context) % (g.index_block * g.page_rows):
        raise ValueError("max_context must be a multiple of 256")
    launch = _IndexTopK(g, max_rows, int(max_context))
    program_launch = _IndexTopKLive(launch) if live_rows else launch
    ih, dd = g.index_heads, g.index_head_dim
    operands = with_live_rows((
        Operand("index_q", torch.bfloat16, f"[rows,{ih},{dd}]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("index_cache", torch.bfloat16, f"[pool_slots,{dd}]"),
        Operand("page_table", torch.int32, "[rows|1,table_stride]", align=4),
        Operand("output_indices", torch.int32, f"[rows,{g.index_blocks}]", "out", align=4),
        Operand("scratch", torch.uint8, "[index_topk_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch, name=qwen_core_name(g, "index_topk"), operands=operands,
        scalars=(Scalar("rows"), Scalar("table_stride")),
        key=(max_rows, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"index_heads": ih, "index_head_dim": dd, "blocks": g.index_blocks, "block": g.index_block,
                  "max_rows": max_rows, "max_context": int(max_context), "chunk_rows": launch.layout["chunk"],
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: index_topk_scratch_bytes(g, rows, max_context)},
        doc=__doc__,
    )


class _IndexExpandLive:
    def __init__(self, inner: Qwen4IndexExpand):
        self.inner = inner

    @cute.jit
    def __call__(self, positions: cute.Pointer, blocks: cute.Pointer, indices: cute.Pointer, lengths: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(positions, blocks, indices, lengths, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4_index_expand_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, live_rows: bool = False) -> AotProgram:
    """Selected blocks (or every token up to 2051) to logical positions plus the open tail."""
    launch = Qwen4IndexExpand(pools=g.index_blocks, width=g.sparse_topk, dense_limit=g.dense_limit,
                              kpool=g.index_block)
    program_launch = _IndexExpandLive(launch) if live_rows else launch
    return compile_program(
        program_launch, name=qwen_core_name(g, "index_expand"),
        operands=with_live_rows((Operand("positions", torch.int64, "[rows]", align=8),
                  Operand("blocks", torch.int32, f"[rows,{g.index_blocks}]", align=4),
                  Operand("indices", torch.int32, f"[rows,{g.sparse_topk}]", "out", align=4),
                  Operand("lengths", torch.int32, "[rows]", "out", align=4)), live_rows),
        scalars=(Scalar("rows"),),
        key=(g.index_blocks, g.sparse_topk, g.dense_limit) + (("live_rows",) if live_rows else ()),
        geometry={"blocks": g.index_blocks, "width": g.sparse_topk, "dense_limit": g.dense_limit,
                  **({"live_rows": True} if live_rows else {})},
        doc=__doc__,
    )


# ---------------------------------------------------------------------------
# Sparse GQA
# ---------------------------------------------------------------------------


def _gqa_layout(g: Qwen4Geometry, max_rows: int, *, route="decode", plan_rows=None) -> dict[str, int]:
    rows = max(int(max_rows), 1)
    row_splits = 0 if route == "prefill" else rows * (64 if plan_rows is None else split_count(plan_rows))
    offsets, at = {}, 0
    for name, nbytes in (("requests", rows * 4), ("lengths", rows * 4),
                         ("partial", row_splits * g.heads * g.head_dim * 4), ("lse", row_splits * g.heads * 4)):
        offsets[name] = at
        at += _align(nbytes)
    offsets["nbytes"] = at
    return offsets


def sparse_gqa_scratch_bytes(g: Qwen4Geometry, rows: int, *, route="decode", plan_rows=None) -> int:
    """Row tables followed by the selected recipe's FP32 partials and LSE at full capacity."""
    return _gqa_layout(g, rows, route=route, plan_rows=plan_rows)["nbytes"]


class _SparseGqa:
    def __init__(self, g: Qwen4Geometry, max_rows: int, direct_kv_warps: int = 2, split_kv_warps: int = 2,
                 kv_format: str = "bf16", route: str = "decode", plan_capacity_rows: int = SPLIT_MAX_ROWS):
        from b12x.attention.paged._selected_forward import _ShapeAdaptiveSparseGqaMergeKernel
        from b12x.attention.paged.forward_extend_generic import PagedForwardKernel

        self.g = g
        self.max_rows = int(max_rows)
        self.route = route
        self.plan_capacity_rows = int(plan_capacity_rows)
        self.layout = _gqa_layout(g, max_rows, route=route)
        self.kv_format = kv_format
        from b12x.attention._shared.gqa_int_cache import (
            GQA_ALL_INT_FORMATS, GQA_BMS_FORMATS, integer_page_layout, integer_record_layout,
        )
        from b12x.attention._shared.kv_int_quant import KV_BMS_SEAL_ROWS

        record_bytes = g.kv_record_bytes(kv_format)
        self.is_bms = kv_format in GQA_BMS_FORMATS
        if self.is_bms and g.page_rows != KV_BMS_SEAL_ROWS:
            raise ValueError(
                f"Qwen4 BMS sparse_gqa requires page_rows == {KV_BMS_SEAL_ROWS}, got {g.page_rows}"
            )
        self.int_layout = (integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
                           if kv_format in GQA_ALL_INT_FORMATS else None)
        self.page_layout = (integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format,
                                                page_rows=g.page_rows)
                            if self.is_bms else None)
        token = record_bytes // (1 if kv_format == "fp8" or self.int_layout is not None else 2)
        page_stride = (self.page_layout.page_stride_bytes
                       if self.page_layout is not None else g.page_rows * token)
        strides = (page_stride, token, 0 if self.int_layout is not None else g.head_dim)
        common = dict(q_heads=g.heads, kv_heads=g.kv_heads, kv_is_fp8=kv_format == "fp8", page_size=g.page_rows,
                      key_strides=strides, value_strides=strides, selection_width=g.sparse_topk,
                      inline_scale_offsets=(2 * g.kv_heads * g.head_dim,
                                            g.kv_heads * g.head_dim + g.kv_heads * 4)
                      if kv_format == "fp8" else None, int_layout=self.int_layout)
        self.kv_warps = (int(split_kv_warps), int(direct_kv_warps))
        self.split = PagedForwardKernel.selected_positions(direct_output=False, kv_warps=self.kv_warps[0], **common)
        self.independent = (
            route == "prefill"
            and isinstance(g, Qwen4MoeGeometry)
            and g.heads == 8 * g.kv_heads
            and g.head_dim == 256
            and self.int_layout is None
        )
        if self.independent:
            from b12x.attention.paged._selected_direct_gqa8 import _SelectedPositionDirectGqa8Kernel

            self.direct = _SelectedPositionDirectGqa8Kernel(
                q_heads=g.heads,
                kv_heads=g.kv_heads,
                kv_is_fp8=(kv_format == "fp8"),
                page_size=g.page_rows,
                key_strides=strides,
                value_strides=strides,
                selection_width=g.sparse_topk,
                inline_scale_offsets=common["inline_scale_offsets"],
                implicit_row_tables=True,
            )
        else:
            self.direct = (
                PagedForwardKernel.selected_positions(direct_output=True, kv_warps=self.kv_warps[1], **common)
                if route == "prefill"
                else None
            )
        self.merge = _ShapeAdaptiveSparseGqaMergeKernel(q_heads=g.heads)
        self.tables = Qwen4RowTables()

    def key(self) -> tuple:
        return (tuple(sorted(self.layout.items())), self.max_rows, self.kv_warps, self.g, self.kv_format,
                self.route, self.plan_capacity_rows, self.independent)

    @cute.jit
    def body(self, query: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer,
             page_table: cute.Pointer, indices: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
             rows: Int32, table_width: Int32, table_stride: Int32, plan_rows: Int32,
             stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        g = self.g
        L = self.layout
        base = Int64(scratch.toint())
        requests = _ptr(Int32, base + Int64(L["requests"]), 4)
        lengths = _ptr(Int32, base + Int64(L["lengths"]), 4)
        partial = _ptr(Float32, base + Int64(L["partial"]), 16)
        splits = self._splits(plan_rows)
        lse_offset = Int64(L["partial"])
        if cutlass.const_expr(self.route == "decode"):
            partial_bytes = Int64(self.max_rows * g.heads * g.head_dim * 4) * Int64(splits)
            lse_offset += _align_i64(partial_bytes)
        lse = _ptr(Float32, base + lse_offset, 16)
        shared = Int32(0)
        width = table_stride
        if table_stride == Int32(0):
            shared = Int32(1)
            width = table_width
        table_batch = Int64(rows)
        if cutlass.const_expr(self.independent):
            table_batch = cutlass.select_(shared != Int32(0), Int64(1), Int64(rows))
        else:
            self.tables._launch(positions, requests, lengths, rows, shared, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(self.int_layout is not None):
            keys = _ptr(cutlass.Uint8, Int64(kv_cache.toint()))
            values = keys
        elif cutlass.const_expr(self.kv_format == "fp8"):
            keys = _ptr(cutlass.Float8E4M3FN, Int64(kv_cache.toint()))
            values = _ptr(cutlass.Float8E4M3FN, Int64(kv_cache.toint()) + Int64(g.kv_heads * g.head_dim))
        else:
            keys = _ptr(cutlass.BFloat16, Int64(kv_cache.toint()))
            values = _ptr(cutlass.BFloat16, Int64(kv_cache.toint()) + Int64(g.kv_heads * g.head_dim * 2))
        dummy = lse
        scale = Float32(g.softmax_scale)
        pages = Int64(1 << 40)
        if cutlass.const_expr(self.route == "decode"):
            self.split._launch(query, keys, values, dummy, dummy, page_table, requests, indices, positions, partial,
                               lse, out, pages, Int64(rows), Int64(width), scale, rows, splits, stream,
                               live_rows_ptr=live_rows_ptr)
            if cutlass.const_expr(live_rows_ptr is None):
                if plan_rows > splits:
                    self.merge.serial.kernel(partial, lse, out, splits).launch(
                        grid=(g.heads, rows, 1), block=(128, 1, 1), stream=stream)
                else:
                    self.merge.cooperative.kernel(partial, lse, out, splits).launch(
                        grid=(g.heads, rows, g.head_dim // 32), block=(128, 1, 1), stream=stream)
            else:
                if plan_rows > splits:
                    self.merge.serial.kernel(partial, lse, out, splits, rows, live_rows_ptr).launch(
                        grid=(g.heads, rows, 1), block=(128, 1, 1), stream=stream)
                else:
                    self.merge.cooperative.kernel(partial, lse, out, splits, rows, live_rows_ptr).launch(
                        grid=(g.heads, rows, g.head_dim // 32), block=(128, 1, 1), stream=stream)
        else:
            self.direct._launch(query, keys, values, dummy, dummy, page_table, requests, indices, positions, partial,
                                lse, out, pages, table_batch, Int64(width), scale, rows, Int32(1), stream,
                                live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, indices: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, table_width: Int32, table_stride: Int32, plan_rows: Int32,
                 stream: cuda.CUstream):
        self.body(query, kv_cache, positions, page_table, indices, out, scratch, rows, table_width, table_stride,
                  plan_rows, stream)

    @cute.jit
    def _splits(self, rows: Int32) -> Int32:
        splits = Int32(16)
        if rows <= Int32(4):
            splits = Int32(32)
        if rows == Int32(1):
            splits = Int32(64)
        return splits


class _SparseGqaLive:
    def __init__(self, inner: _SparseGqa):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, indices: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, table_width: Int32, table_stride: Int32,
                 plan_rows: Int32, stream: cuda.CUstream):
        self.inner.body(query, kv_cache, positions, page_table, indices, out, scratch, rows, table_width,
                        table_stride, plan_rows, stream, live_rows_ptr=live_rows_ptr)


def compile_qwen4_sparse_gqa_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, max_rows: int,
                                 direct_kv_warps: int = 2, split_kv_warps: int = 2,
                                 kv_format: str = "bf16", route: str = "decode",
                                 plan_capacity_rows: int = SPLIT_MAX_ROWS,
                                 live_rows: bool = False) -> AotProgram:
    """Explicit prefill/direct or decode/split GQA; live rows never choose the recipe."""
    from b12x.attention._shared.gqa_int_cache import GQA_BMS_FORMATS
    from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION

    max_rows = _check_rows(max_rows)
    if route not in ("decode", "prefill"):
        raise ValueError("route must be decode or prefill")
    if live_rows and route != "decode":
        raise ValueError("live_rows is supported only for decode sparse_gqa programs")
    if type(plan_capacity_rows) is not int or not 1 <= plan_capacity_rows <= SPLIT_MAX_ROWS:
        raise ValueError("plan_capacity_rows outside sparse GQA numerical domain")
    record_bytes = g.kv_record_bytes(kv_format)
    page_stride_bytes = g.kv_page_stride_bytes(kv_format)
    is_bms = kv_format in GQA_BMS_FORMATS
    if is_bms and route == "decode" and max_rows > SPLIT_MAX_ROWS:
        raise ValueError(
            f"BMS decode sparse_gqa requires max_rows <= {SPLIT_MAX_ROWS} (RFC #402 C5), got {max_rows}"
        )
    # The MoE target, prefill and verify use the same direct per-query reduction.
    physical_route = "prefill" if isinstance(g, Qwen4MoeGeometry) else route
    launch = _SparseGqa(g, max_rows, direct_kv_warps, split_kv_warps, kv_format, physical_route, plan_capacity_rows)
    program_launch = _SparseGqaLive(launch) if live_rows else launch
    n, d = g.heads, g.head_dim
    operands = with_live_rows((
        Operand("query", torch.bfloat16, f"[rows,{n},{d}]"),
        Operand("kv_cache", torch.uint8, f"[pages,{page_stride_bytes}]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("page_table", torch.int32, "[rows|1,table_stride]", align=4),
        Operand("indices", torch.int32, f"[rows,{g.sparse_topk}]", align=4),
        Operand("out", torch.bfloat16, f"[rows,{n * d}]", "out"),
        Operand("scratch", torch.uint8, "[sparse_gqa_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch, name=qwen_core_name(g, "sparse_gqa"), operands=operands,
        scalars=(Scalar("rows"), Scalar("table_width"), Scalar("table_stride"), Scalar("plan_rows")),
        key=(max_rows, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"heads": n, "kv_heads": g.kv_heads, "head_dim": d, "width": g.sparse_topk,
                  "softmax_scale": g.softmax_scale, "max_rows": max_rows, "split_max_rows": SPLIT_MAX_ROWS,
                  "kv_warps": list(launch.kv_warps), "kv_format": kv_format,
                  "record_bytes": record_bytes, "route": route,
                  **({"bms_version": KV_BMS_PAGE_VERSION,
                      "header_bytes": launch.page_layout.header_bytes,
                      "page_stride_bytes": page_stride_bytes,
                      "page_rows": g.page_rows}
                     if is_bms else {}),
                  **({"reduction": "direct"} if isinstance(g, Qwen4MoeGeometry) else {}),
                  **({"attention_plan_capacity_rows": plan_capacity_rows,
                      "attention_plan_scratch": [{"rows_cap": cap, "scratch": sparse_gqa_scratch_bytes(
                          g, max_rows, route=physical_route, plan_rows=cap)}
                          for cap in sorted({min(c, plan_capacity_rows) for c in (1, 4, plan_capacity_rows)})]}
                     if route == "decode" else {}),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: sparse_gqa_scratch_bytes(g, max_rows, route=physical_route)},
        doc=__doc__,
    )


# ---------------------------------------------------------------------------
# Gated output projection
# ---------------------------------------------------------------------------


def attn_o_scratch_bytes(g: Qwen4Geometry, rows: int) -> int:
    return _align(max(int(rows), 1) * g.heads * g.head_dim * 2)


class _AttnO:
    def __init__(self, g: Qwen4Geometry, max_rows: int, fp8: bool = False, fp32_out: bool = False):
        self.g, self.fp8 = g, bool(fp8)
        self.gate = Qwen4GateMul(g.heads * g.head_dim)
        moe = isinstance(g, Qwen4MoeGeometry)
        head_split = moe and g.kv_heads == 1
        self.o_proj = Fp32Projection(
            g.hidden, g.heads * g.head_dim, fixed_tma=moe,
            fixed_tiles=qwen4moe_decode_tiles(g.hidden, g.heads * g.head_dim, head_split=head_split) if moe else (),
        ) if fp32_out else projection(
            g.hidden, g.heads * g.head_dim, self.fp8, decode_rows=decode_gemv_rows(max_rows), fixed_bf16=moe,
            fixed_tiles=qwen4moe_decode_tiles(g.hidden, g.heads * g.head_dim, head_split=head_split) if moe else (),
        )

    def key(self) -> tuple:
        return (self.o_proj.key(), self.g, self.fp8)

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, w_o: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(attn, gate, w_o, w_o, w_o, out, scratch, rows, stream)

    @cute.jit
    def body(self, attn: cute.Pointer, gate: cute.Pointer, w_o: cute.Pointer, w_o_fp8: cute.Pointer,
             w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        gated = _ptr(cutlass.BFloat16, Int64(scratch.toint()))
        self.gate._launch(attn, gate, gated, rows, stream, live_rows_ptr=live_rows_ptr)
        self.o_proj(gated, w_o, w_o_fp8, w_o_scale, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _AttnOLive:
    def __init__(self, inner: _AttnO):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, w_o: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(attn, gate, w_o, w_o, w_o, out, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


class _AttnOFp8(_AttnO):
    def __init__(self, g: Qwen4Geometry, max_rows: int):
        super().__init__(g, max_rows, fp8=True)

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, w_o: cute.Pointer, w_o_fp8: cute.Pointer,
                 w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.body(attn, gate, w_o, w_o_fp8, w_o_scale, out, scratch, rows, stream)


class _AttnOFp8Live:
    def __init__(self, inner: _AttnOFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, w_o: cute.Pointer, w_o_fp8: cute.Pointer,
                 w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.body(attn, gate, w_o, w_o_fp8, w_o_scale, out, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _AttnOW8:
    """``o_proj(attn * sigmoid(gate))`` over an FP8-only ``w_o`` (``Fp8Projection``)."""

    def __init__(self, g: Qwen4Geometry, max_rows: int, prefill: bool):
        self.g = g
        self.gate = Qwen4GateMul(g.heads * g.head_dim)
        self.o_proj = Fp8Projection(g.hidden, g.heads * g.head_dim, decode_rows=decode_gemv_rows(max_rows),
                                    prefill_rows=int(max_rows) if prefill else None)

    def key(self) -> tuple:
        return ("w8", self.o_proj.key(), self.g)

    def scratch_bytes(self, rows: int) -> int:
        return attn_o_scratch_bytes(self.g, rows) + self.o_proj.prefill_scratch_bytes(rows)

    @cute.jit
    def body(self, attn: cute.Pointer, gate: cute.Pointer, w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer,
             out: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        base = Int64(scratch.toint())
        gated = _ptr(cutlass.BFloat16, base)
        qscratch = base + _align_i64(Int64(rows) * Int64(self.g.heads * self.g.head_dim * 2))
        self.gate._launch(attn, gate, gated, rows, stream, live_rows_ptr=live_rows_ptr)
        self.o_proj(gated, w_o_fp8, w_o_scale, out, rows, fp8_rows, qscratch, stream, live_rows_ptr=live_rows_ptr)


class _AttnOW8Decode(_AttnOW8):
    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(attn, gate, w_o_fp8, w_o_scale, out, scratch, rows, Int32(self.o_proj.max_gemv_rows), stream)


class _AttnOW8DecodeLive:
    def __init__(self, inner: _AttnOW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.body(attn, gate, w_o_fp8, w_o_scale, out, scratch, rows,
                        Int32(self.inner.o_proj.max_gemv_rows), stream, live_rows_ptr=live_rows_ptr)


class _AttnOW8Prefill(_AttnOW8):
    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(attn, gate, w_o_fp8, w_o_scale, out, scratch, rows, fp8_rows, stream)


def compile_qwen4_attn_o_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, max_rows: int,
                             fp8: bool = False, fp8_only: str | None = None,
                             live_rows: bool = False, output_dtype: str = "bfloat16") -> AotProgram:
    """``o_proj(attn * sigmoid(gate))``; see the module docstring. ``fp8`` adds
    ``w_o_fp8``/``w_o_scale`` for rows up to the program's decode capacity;
    ``fp8_only`` (``"decode"`` /
    ``"prefill"``) takes them in place of ``w_o``. ``output_dtype="float32"`` keeps the FP32
    accumulators: one GPU's partial of a head split (``qwen4_tp2_half``)."""
    fp32_out = fp32_output(g, output_dtype, fp8 or fp8_only is not None)
    if isinstance(g, Qwen4MoeGeometry) and (fp8 or fp8_only is not None):
        raise ValueError("Qwen4 MoE attention requires checkpoint BF16 projections")
    max_rows = _check_rows(max_rows)
    if fp8_only is not None:
        if fp8:
            raise ValueError("fp8 and fp8_only are exclusive")
        prefill = check_w8_mode(fp8_only) == "prefill"
        if live_rows and prefill:
            raise ValueError("live_rows is supported only for decode attn_o programs")
        launch = (_AttnOW8Prefill if prefill else _AttnOW8Decode)(g, max_rows, prefill)
        program_launch = _AttnOW8DecodeLive(launch) if live_rows else launch
        h, w = g.hidden, g.heads * g.head_dim
        return compile_program(
            program_launch, name=qwen_core_name(g, "attn_o"),
            operands=with_live_rows((Operand("attn", torch.bfloat16, f"[rows,{w}]"),
                      Operand("gate", torch.bfloat16, f"[rows,{w}]"),
                      *fp8_only_operands("w_o", h, w, prefill=prefill),
                      Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
                      Operand("scratch", torch.uint8, "[attn_o_scratch_bytes]", "scratch")), live_rows),
            scalars=w8_scalars(prefill),
            key=(max_rows, fp8_only, launch.key()) + (("live_rows",) if live_rows else ()),
            geometry={"hidden": h, "width": w, "max_rows": max_rows, "fp8_weights": "only", "mode": fp8_only,
                      **({"live_rows": True} if live_rows else {})},
            scratch={"scratch": launch.scratch_bytes},
            doc=__doc__,
        )
    launch = _AttnOFp8(g, max_rows) if fp8 else _AttnO(g, max_rows, fp32_out=fp32_out)
    program_launch = (_AttnOFp8Live(launch) if fp8 else _AttnOLive(launch)) if live_rows else launch
    h, w = g.hidden, g.heads * g.head_dim
    operands = with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{w}]"),
        Operand("gate", torch.bfloat16, f"[rows,{w}]"),
        Operand("w_o", torch.bfloat16, f"[{h},{w}]"),
        *(fp8_operands("w_o", h, w) if fp8 else ()),
        Operand("out", torch.float32 if fp32_out else torch.bfloat16, f"[rows,{h}]", "out"),
        Operand("scratch", torch.uint8, "[attn_o_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch, name=qwen_core_name(g, "attn_o"), operands=operands, scalars=(Scalar("rows"),),
        key=(max_rows, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "width": w, "max_rows": max_rows, "fp8_weights": fp8,
                  **({"live_rows": True} if live_rows else {}), **({"output_dtype": output_dtype} if fp32_out else {})},
        scratch={"scratch": lambda rows: attn_o_scratch_bytes(g, rows)},
        doc=__doc__,
    )
