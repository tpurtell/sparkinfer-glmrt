"""Native AOT GLM 5.x attention producers and output projection.

Weights are BF16 (the checkpoint's FP8 128x128 blocks times their FP32
scales, dequantized at load); every projection is ``RoutedBf16Projection``
(skinny GEMV up to 8 live rows when N >= 2048, else up to its default; the
TMA tensor-core GEMM above; FP32 accumulation, BF16 out).

``fp8_only="decode"`` / ``"prefill"`` (the exported programs): every FP8
checkpoint weight is passed only as ``{w}_fp8`` E4M3 plus ``{w}_scale`` (its
128x128 grid) in place of the BF16 operand, and ``w_uk`` / ``w_uv`` as
``{w}_fp8`` per-head E4M3 slices of ``kv_b_proj`` with ``{w}_scale`` one FP32
scale per weight row and 64-wide K tile (``[N,512,3]``, ``[N,256,8]``). Decode
programs run the FP8 GEMV tiles up to the program's decode capacity
(``FP8_DECODE_ROWS``) and W8A16 GEMMs above (bitwise the
BF16 programs over the dequantized weights); prefill programs take a second
scalar ``fp8_rows`` (nonzero: W8A8, E4M3 activations per row and 128-K block;
0: W8A16) and read ``q_a|kv_a`` with per-row scales K-block major
(``w_qkv_a_kscale [48, 2624]``). ``w_ik`` stays BF16 (``wk`` FP8 and
``weights_proj`` BF16 in the release). ``H`` hidden 6144, ``N`` heads 64, ``Q`` q_lora
2048, ``D`` qk_nope 192, ``V`` v_head 256, ``I`` index heads 32; ``rows``
live tokens (``rows <= max_rows``); ``P`` positions in the RoPE table.
Scratch is laid out from the live row count (size it with ``rows =
max_rows``); every region starts 1024-byte aligned.

``compile_glm_producer_aot(g, max_rows=R)`` (MLA query/key producer)::

    x             bf16 [rows,H]           in   input_layernorm output
    positions     i64  [rows]             in   RoPE position per row
    kv_slots      i64  [rows]             in   latent cache slot page*64+row (<0 skips)
    cos_sin       f32  [P,64]             in   cos(32) | sin(32), theta**(-2i/64)
    w_qkv_a       bf16 [Q+576,H]          in   cat(q_a_proj, kv_a_proj_with_mqa)
    q_a_norm      bf16 [Q]                in   q_a_layernorm.weight
    kv_a_norm     bf16 [512]              in   kv_a_layernorm.weight
    w_q_b         bf16 [N*256,Q]          in   q_b_proj
    w_uk          bf16 [N,512,D]          in   kv_b_proj k rows, per head transposed:
                                               w_uk[h,c,d] = kv_b[h*448+d, c]
    kv_cache      u8   [pages,64*656]     inout  record at kv_slots[row]
    query         bf16 [rows,N,576]       out  [q_nope @ W_UK (512) | rope(q_rot) (64)]
    q_resid       bf16 [rows,Q]           out  q_a_layernorm(q_a(x)), for the indexer
    scratch       u8   producer_scratch_bytes(rows)
    rows          int32

Record (656 bytes, 64 per page, page base ``page*41984``): 512 E4M3 of
``kv_a_layernorm(latent)`` in four 128-groups, the four FP32 group scales
(``amax/448``), then 64 BF16 of the rotated key RoPE. This is the b12x
GLM_NSA sparse-MLA record (``pack_mla_kv_cache_reference``).

``compile_glm_index_producer_aot(g, max_rows=R)`` (DSA indexer, full layers)::

    x             bf16 [rows,H]           in   input_layernorm output
    q_resid       bf16 [rows,Q]           in   producer output
    positions     i64  [rows]             in
    index_slots   i64  [rows]             in   index cache slot page*64+row (<0 skips)
    cos_sin       f32  [P,64]             in
    w_iq          bf16 [I*128,Q]          in   indexer.wq_b
    w_ik          bf16 [128+I,H]          in   cat(indexer.wk, indexer.weights_proj)
    k_norm_w      bf16 [128]              in   indexer.k_norm.weight
    k_norm_b      bf16 [128]              in   indexer.k_norm.bias
    index_cache   u8   [pages,8448]       inout  64 x 128 E4M3 keys then 64 FP32 scales
    q_fp8         fp8  [rows,I,128]       out  rotated query / q_scale
    head_weights  f32  [rows,I]           out  bf16(weights_proj) * I^-0.5 * 128^-0.5 * q_scale
    scratch       u8   index_producer_scratch_bytes(rows)
    rows          int32

``compile_glm_o_aot(g, max_rows=R)`` (value up-projection, then o_proj)::

    attn          bf16 [rows,N,512]       in   sparse MLA output (latent per head)
    w_uv          bf16 [N,V,512]          in   kv_b_proj v rows per head: kv_b[h*448+192+v, c]
    w_o           bf16 [H,N*V]            in   o_proj
    out           bf16 [rows,H]           out  attention output (before the residual add)
    scratch       u8   o_scratch_bytes(rows)
    rows          int32
"""

from __future__ import annotations

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from ._common import GLM53, GLMGeometry, Operand, Scalar, compile_program
from ._live_rows import with_live_rows
from ._fp8_weights import FP8_DECODE_ROWS, Fp8Projection, check_w8_mode, fp8_only_operands, fp8_operands, projection, \
    w8_scalars
from ._glm_kernels import (BatchedBf16Gemm, BatchedFp8Gemm, GlmIndexPost, GlmQueryRope, GlmRankNormPackKV,
                           glm_projection)
from .mla_bms import (
    mla_bms_seal_inventory,
    mla_bms_writer_geometry,
    mla_bms_writer_operands,
    mla_bms_writer_scalars,
    validate_mla_bms_writer_scalars,
)

__all__ = [
    "compile_glm_index_producer_aot",
    "compile_glm_o_aot",
    "compile_glm_producer_aot",
    "compile_glm_attention_stage_aot",
    "glm_bms_program_inventory",
    "index_producer_scratch_bytes",
    "o_scratch_bytes",
    "producer_scratch_bytes",
]

_ALIGN = 1024


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


@cute.jit
def _align_i64(value: Int64) -> Int64:
    return (value + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)


def _check_rows(max_rows: int) -> int:
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    return int(max_rows)


def producer_scratch_bytes(g: GLMGeometry, rows: int) -> int:
    """qkv_a BF16 [rows, Q+576] then q_b BF16 [rows, N*256]."""
    rows = max(int(rows), 1)
    return _align(rows * g.qkv_a_width * 2) + _align(rows * g.heads * g.qk_head_dim * 2)


def index_producer_scratch_bytes(g: GLMGeometry, rows: int) -> int:
    """Index query BF16 [rows, I*128] then [wk | weights_proj] BF16 [rows, 128+I]."""
    rows = max(int(rows), 1)
    return _align(rows * g.index_heads * 128 * 2) + _align(rows * (128 + g.index_heads) * 2)


def o_scratch_bytes(g: GLMGeometry, rows: int) -> int:
    """Per-head values BF16 [rows, N*V]."""
    return _align(max(int(rows), 1) * g.heads * g.v_head_dim * 2)


def _rank_pack(g: GLMGeometry, kv_cache: str = "fp8"):
    return GlmRankNormPackKV(q_rank=g.q_lora_rank, eps=g.norm_eps,
                             page_rows=g.page_rows, kv_cache=kv_cache)


def _query_rope(g: GLMGeometry, query_row: int):
    return GlmQueryRope(heads=g.heads, qk_nope=g.qk_nope_dim, qk_head=g.qk_head_dim,
                        latent=g.latent_dim, query_row=query_row)


def _index_post(g: GLMGeometry):
    return GlmIndexPost(heads=g.index_heads, eps=g.index_norm_eps,
                        weight_scale=float(g.index_heads) ** -0.5 * 128.0 ** -0.5,
                        page_rows=g.page_rows, hadamard=getattr(g, "index_hadamard", False))


def _hadamard_geometry(g: GLMGeometry) -> dict:
    """What the manifest says about the step, of the programs that run ``_index_post``."""
    return {"index_hadamard": True} if getattr(g, "index_hadamard", False) else {}


def _kv_projection(g: GLMGeometry, kind: str, query_row: int, *, fp8: bool = False,
                   prefill_rows: int | None = None):
    core = BatchedFp8Gemm if fp8 else BatchedBf16Gemm
    warps = _w8_batched_warps(prefill_rows) if fp8 else 4
    if kind == "absorb":
        return core(n=g.kv_lora_rank, k=g.qk_nope_dim, batch=g.heads,
                    a_row=g.heads * g.qk_head_dim, a_batch=g.qk_head_dim,
                    o_row=query_row, o_batch=g.latent_dim, compute_warps=warps)
    if kind == "values":
        return core(n=g.v_head_dim, k=g.kv_lora_rank, batch=g.heads,
                    a_row=g.heads * g.kv_lora_rank, a_batch=g.kv_lora_rank,
                    o_row=g.heads * g.v_head_dim, o_batch=g.v_head_dim, compute_warps=warps)
    raise ValueError("kv projection must be absorb or values")


class _Producer:
    def __init__(self, g: GLMGeometry, fp8: bool = False, query_row: int | None = None, kv_cache: str = "fp8"):
        self.g = g
        n, q = g.heads, g.q_lora_rank
        # Query rows: contiguous by default, or the head-split half of an assembled query.
        self.query_row = int(query_row) if query_row is not None else n * g.latent_dim
        self.qkv_a = projection(g.qkv_a_width, g.hidden, fp8)
        self.q_b = projection(n * g.qk_head_dim, q, fp8)
        self.pack = _rank_pack(g, kv_cache=kv_cache)
        # q_nope [rows, N, 192] (row stride N*256) @ W_UK^T -> query[:, :, :512].
        self.absorb = _kv_projection(g, "absorb", self.query_row)
        self.rope = _query_rope(g, self.query_row)

    def key(self) -> tuple:
        key = (self.qkv_a.key(), self.q_b.key(), self.absorb.key(), self.g)
        if self.query_row != self.g.heads * self.g.latent_dim:
            key = key + (("query_row", self.query_row),)
        if self.pack.kv_layout.content_fmt != "fp8":
            key = key + (("kv_cache", self.pack.kv_cache),)
        if self.pack.is_bms:
            key = key + ("bms_sealkv_i4_v2_launch_rows",)
        return key

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_qkv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                 kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, positions, kv_slots, cos_sin, w_qkv_a, w_qkv_a, w_qkv_a, q_a_norm, kv_a_norm,
                  w_q_b, w_q_b, w_q_b, w_uk, kv_cache, query, q_resid, scratch, rows, stream)

    @cute.jit
    def body(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
             cos_sin: cute.Pointer, w_qkv_a: cute.Pointer, w_qkv_a_fp8: cute.Pointer,
             w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer,
             w_q_b: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
             w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None,
             staging: cute.Pointer | None = None,
             staging_slots: cute.Pointer | None = None,
             launch_rows: cute.Pointer | None = None,
             staging_slot_stride: Int64 | None = None,
             launch_rows_stride: Int64 | None = None):
        g = self.g
        base = Int64(scratch.toint())
        qkv = cute.make_ptr(cutlass.BFloat16, base, cute.AddressSpace.gmem, assumed_align=16)
        q_off = base + _align_i64(Int64(rows) * Int64(g.qkv_a_width * 2))
        q = cute.make_ptr(cutlass.BFloat16, q_off, cute.AddressSpace.gmem, assumed_align=16)
        self.qkv_a(x, w_qkv_a, w_qkv_a_fp8, w_qkv_a_scale, qkv, rows, stream, live_rows_ptr=live_rows_ptr)
        self.pack(qkv, q_a_norm, kv_a_norm, positions, kv_slots, cos_sin, q_resid, kv_cache, rows, stream,
                  live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
                  launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                  launch_rows_stride=launch_rows_stride)
        self.q_b(q_resid, w_q_b, w_q_b_fp8, w_q_b_scale, q, rows, stream, live_rows_ptr=live_rows_ptr)
        self.absorb(q, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(live_rows_ptr is None):
            self.rope(q, positions, cos_sin, query, rows, stream)
        else:
            self.rope._launch(q, positions, cos_sin, query, rows, stream, live_rows_ptr=live_rows_ptr)


class _ProducerBms:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_qkv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                 kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a, w_qkv_a, w_qkv_a, q_a_norm, kv_a_norm,
                        w_q_b, w_q_b, w_q_b, w_uk, kv_cache, query, q_resid, scratch, rows, stream,
                        staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                        staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride)


class _ProducerBmsLive:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_qkv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                 kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a, w_qkv_a, w_qkv_a, q_a_norm, kv_a_norm,
                        w_q_b, w_q_b, w_q_b, w_uk, kv_cache, query, q_resid, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
                        launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                        launch_rows_stride=launch_rows_stride)


class _ProducerLive:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_qkv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b: cute.Pointer, w_uk: cute.Pointer,
                 kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a, w_qkv_a, w_qkv_a, q_a_norm, kv_a_norm,
                        w_q_b, w_q_b, w_q_b, w_uk, kv_cache, query, q_resid, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _ProducerFp8(_Producer):
    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_qkv_a: cute.Pointer, w_qkv_a_fp8: cute.Pointer,
                 w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer,
                 w_q_b: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, positions, kv_slots, cos_sin, w_qkv_a, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm,
                  kv_a_norm, w_q_b, w_q_b_fp8, w_q_b_scale, w_uk, kv_cache, query, q_resid, scratch,
                  rows, stream)


class _ProducerFp8Live:
    def __init__(self, inner: _ProducerFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_qkv_a: cute.Pointer, w_qkv_a_fp8: cute.Pointer,
                 w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer,
                 w_q_b: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm,
                        kv_a_norm, w_q_b, w_q_b_fp8, w_q_b_scale, w_uk, kv_cache, query, q_resid, scratch,
                        rows, stream, live_rows_ptr=live_rows_ptr)


class _ProducerFp8Bms:
    def __init__(self, inner: _ProducerFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_qkv_a: cute.Pointer, w_qkv_a_fp8: cute.Pointer,
                 w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer,
                 w_q_b: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm,
                        kv_a_norm, w_q_b, w_q_b_fp8, w_q_b_scale, w_uk, kv_cache, query, q_resid, scratch,
                        rows, stream, staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                        staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride)


class _ProducerFp8BmsLive:
    def __init__(self, inner: _ProducerFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_qkv_a: cute.Pointer, w_qkv_a_fp8: cute.Pointer,
                 w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer,
                 w_q_b: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                 scratch: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm,
                        kv_a_norm, w_q_b, w_q_b_fp8, w_q_b_scale, w_uk, kv_cache, query, q_resid, scratch,
                        rows, stream, live_rows_ptr=live_rows_ptr, staging=staging,
                        staging_slots=staging_slots, launch_rows=launch_rows,
                        staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride)


class _IndexProducer:
    def __init__(self, g: GLMGeometry, fp8: bool = False):
        self.g = g
        i = g.index_heads
        self.wq = projection(i * 128, g.q_lora_rank, fp8)
        self.wk = glm_projection(128 + i, g.hidden)
        self.post = _index_post(g)

    def key(self) -> tuple:
        return (self.wq.key(), self.wk.key(), self.g)

    @cute.jit
    def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer,
                 index_slots: cute.Pointer, cos_sin: cute.Pointer, w_iq: cute.Pointer,
                 w_ik: cute.Pointer, k_norm_w: cute.Pointer, k_norm_b: cute.Pointer,
                 index_cache: cute.Pointer, q_fp8: cute.Pointer, head_weights: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, q_resid, positions, index_slots, cos_sin, w_iq, w_iq, w_iq, w_ik, k_norm_w, k_norm_b,
                  index_cache, q_fp8, head_weights, scratch, rows, stream)

    @cute.jit
    def body(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer,
             index_slots: cute.Pointer, cos_sin: cute.Pointer, w_iq: cute.Pointer, w_iq_fp8: cute.Pointer,
             w_iq_scale: cute.Pointer, w_ik: cute.Pointer, k_norm_w: cute.Pointer, k_norm_b: cute.Pointer,
             index_cache: cute.Pointer, q_fp8: cute.Pointer, head_weights: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        g = self.g
        base = Int64(scratch.toint())
        iq = cute.make_ptr(cutlass.BFloat16, base, cute.AddressSpace.gmem, assumed_align=16)
        kw_off = base + _align_i64(Int64(rows) * Int64(g.index_heads * 128 * 2))
        kw = cute.make_ptr(cutlass.BFloat16, kw_off, cute.AddressSpace.gmem, assumed_align=16)
        self.wq(q_resid, w_iq, w_iq_fp8, w_iq_scale, iq, rows, stream, live_rows_ptr=live_rows_ptr)
        self.wk(x, w_ik, kw, rows, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(live_rows_ptr is None):
            self.post(iq, kw, positions, index_slots, cos_sin, k_norm_w, k_norm_b, q_fp8, head_weights,
                      index_cache, rows, stream)
        else:
            self.post._launch(iq, kw, positions, index_slots, cos_sin, k_norm_w, k_norm_b, q_fp8, head_weights,
                              index_cache, rows, stream, live_rows_ptr=live_rows_ptr)


class _IndexProducerLive:
    def __init__(self, inner: _IndexProducer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer,
                 index_slots: cute.Pointer, cos_sin: cute.Pointer, w_iq: cute.Pointer,
                 w_ik: cute.Pointer, k_norm_w: cute.Pointer, k_norm_b: cute.Pointer,
                 index_cache: cute.Pointer, q_fp8: cute.Pointer, head_weights: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner.body(x, q_resid, positions, index_slots, cos_sin, w_iq, w_iq, w_iq, w_ik, k_norm_w,
                        k_norm_b, index_cache, q_fp8, head_weights, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _IndexProducerFp8(_IndexProducer):
    @cute.jit
    def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer,
                 index_slots: cute.Pointer, cos_sin: cute.Pointer, w_iq: cute.Pointer,
                 w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, w_ik: cute.Pointer,
                 k_norm_w: cute.Pointer, k_norm_b: cute.Pointer, index_cache: cute.Pointer,
                 q_fp8: cute.Pointer, head_weights: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.body(x, q_resid, positions, index_slots, cos_sin, w_iq, w_iq_fp8, w_iq_scale, w_ik, k_norm_w,
                  k_norm_b, index_cache, q_fp8, head_weights, scratch, rows, stream)


class _IndexProducerFp8Live:
    def __init__(self, inner: _IndexProducerFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer,
                 index_slots: cute.Pointer, cos_sin: cute.Pointer, w_iq: cute.Pointer,
                 w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, w_ik: cute.Pointer,
                 k_norm_w: cute.Pointer, k_norm_b: cute.Pointer, index_cache: cute.Pointer,
                 q_fp8: cute.Pointer, head_weights: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(x, q_resid, positions, index_slots, cos_sin, w_iq, w_iq_fp8, w_iq_scale, w_ik,
                        k_norm_w, k_norm_b, index_cache, q_fp8, head_weights, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _Output:
    def __init__(self, g: GLMGeometry, fp8: bool = False):
        self.g = g
        n, v = g.heads, g.v_head_dim
        self.uv = _kv_projection(g, "values", n * g.latent_dim)
        self.o = projection(g.hidden, n * v, fp8)

    def key(self) -> tuple:
        return (self.uv.key(), self.o.key(), self.g)

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, w_o: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(attn, w_uv, w_o, w_o, w_o, out, scratch, rows, stream)

    @cute.jit
    def body(self, attn: cute.Pointer, w_uv: cute.Pointer, w_o: cute.Pointer, w_o_fp8: cute.Pointer,
             w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
             stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        values = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem,
                               assumed_align=16)
        self.uv(attn, w_uv, values, rows, stream, live_rows_ptr=live_rows_ptr)
        self.o(values, w_o, w_o_fp8, w_o_scale, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _OutputLive:
    def __init__(self, inner: _Output):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, w_o: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner.body(attn, w_uv, w_o, w_o, w_o, out, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _OutputFp8(_Output):
    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, w_o: cute.Pointer, w_o_fp8: cute.Pointer,
                 w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.body(attn, w_uv, w_o, w_o_fp8, w_o_scale, out, scratch, rows, stream)


class _OutputFp8Live:
    def __init__(self, inner: _OutputFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, w_o: cute.Pointer, w_o_fp8: cute.Pointer,
                 w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.body(attn, w_uv, w_o, w_o_fp8, w_o_scale, out, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


# ---------------------------------------------------------------------------
# FP8-only weights (``fp8_only``: no BF16 copies)
# ---------------------------------------------------------------------------


def kv_b_fp8_operands(name: str, g: GLMGeometry) -> tuple:
    """``w_uk`` / ``w_uv`` as E4M3 per-head slices of ``kv_b_proj`` with one FP32 scale per
    weight row and 64-wide K tile (the 128x128 grid's value there; heads span 3.5 blocks)."""
    n, c = g.heads, g.kv_lora_rank
    if name == "w_uk":
        shape, scale = f"[{n},{c},{g.qk_nope_dim}]", f"[{n},{c},{g.qk_nope_dim // 64}]"
    else:
        shape, scale = f"[{n},{g.v_head_dim},{c}]", f"[{n},{g.v_head_dim},{c // 64}]"
    return (Operand(f"{name}_fp8", torch.float8_e4m3fn, shape, note="kv_b_proj E4M3, per head"),
            Operand(f"{name}_scale", torch.float32, scale, align=4,
                    note="kv_b_proj block scale per weight row and 64-K tile"))


def _w8_batched_warps(prefill_rows: int | None) -> int:
    """MMA warps of the FP8 kv_b GEMMs: 128-row tiles in prefill programs (the E4M3 tile is
    widened once per 128 rows; SM120 at 325 W, 4096 rows, us: absorb 412 -> 262, values
    354 -> 269; BF16 with 4 warps 318 and 304), 64 in decode programs."""
    return 4 if prefill_rows is None else 8


def _w8_projection(n: int, k: int, prefill_rows: int | None, row_scales: bool = False) -> Fp8Projection:
    return Fp8Projection(n, k, prefill_rows=prefill_rows, row_scales=row_scales and prefill_rows is not None)


class _ProducerW8:
    """MLA producer over FP8-only weights. Prefill programs take ``q_a|kv_a`` (2624 rows: the
    block-FP8 GEMM wants whole 128-row blocks) with per-row scales, K-block major."""

    def __init__(self, g: GLMGeometry, prefill_rows: int | None, query_row: int | None = None, kv_cache: str = "fp8"):
        self.g = g
        n, q = g.heads, g.q_lora_rank
        self.query_row = int(query_row) if query_row is not None else n * g.latent_dim
        self.qkv_a = _w8_projection(g.qkv_a_width, g.hidden, prefill_rows, row_scales=True)
        self.q_b = _w8_projection(n * g.qk_head_dim, q, prefill_rows)
        self.pack = _rank_pack(g, kv_cache=kv_cache)
        self.absorb = _kv_projection(g, "absorb", self.query_row, fp8=True, prefill_rows=prefill_rows)
        self.rope = _query_rope(g, self.query_row)

    def key(self) -> tuple:
        key = ("w8", self.qkv_a.key(), self.q_b.key(), self.absorb.key(), self.g)
        if self.query_row != self.g.heads * self.g.latent_dim:
            key = key + (("query_row", self.query_row),)
        if self.pack.kv_layout.content_fmt != "fp8":
            key = key + (("kv_cache", self.pack.kv_cache),)
        if self.pack.is_bms:
            key = key + ("bms_sealkv_i4_v2_launch_rows",)
        return key

    def scratch_bytes(self, rows: int) -> int:
        return producer_scratch_bytes(self.g, rows) + self.qkv_a.prefill_scratch_bytes(rows)

    @cute.jit
    def body(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
             w_qkv_a_fp8: cute.Pointer, w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer,
             kv_a_norm: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
             w_uk_fp8: cute.Pointer, w_uk_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
             q_resid: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None,
             staging: cute.Pointer | None = None,
             staging_slots: cute.Pointer | None = None,
             launch_rows: cute.Pointer | None = None,
             staging_slot_stride: Int64 | None = None,
             launch_rows_stride: Int64 | None = None):
        g = self.g
        base = Int64(scratch.toint())
        qkv = cute.make_ptr(cutlass.BFloat16, base, cute.AddressSpace.gmem, assumed_align=16)
        q_off = base + _align_i64(Int64(rows) * Int64(g.qkv_a_width * 2))
        q = cute.make_ptr(cutlass.BFloat16, q_off, cute.AddressSpace.gmem, assumed_align=16)
        qscratch = q_off + _align_i64(Int64(rows) * Int64(g.heads * g.qk_head_dim * 2))
        self.qkv_a(x, w_qkv_a_fp8, w_qkv_a_scale, qkv, rows, fp8_rows, qscratch, stream,
                   live_rows_ptr=live_rows_ptr)
        self.pack(qkv, q_a_norm, kv_a_norm, positions, kv_slots, cos_sin, q_resid, kv_cache, rows, stream,
                  live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
                  launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                  launch_rows_stride=launch_rows_stride)
        self.q_b(q_resid, w_q_b_fp8, w_q_b_scale, q, rows, fp8_rows, qscratch, stream,
                 live_rows_ptr=live_rows_ptr)
        self.absorb(q, w_uk_fp8, w_uk_scale, query, rows, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(live_rows_ptr is None):
            self.rope(q, positions, cos_sin, query, rows, stream)
        else:
            self.rope._launch(q, positions, cos_sin, query, rows, stream, live_rows_ptr=live_rows_ptr)


class _ProducerW8Decode(_ProducerW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_a_fp8: cute.Pointer, w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk_fp8: cute.Pointer, w_uk_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, positions, kv_slots, cos_sin, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm, kv_a_norm, w_q_b_fp8,
                  w_q_b_scale, w_uk_fp8, w_uk_scale, kv_cache, query, q_resid, scratch, rows,
                  Int32(FP8_DECODE_ROWS), stream)


class _ProducerW8DecodeLive:
    def __init__(self, inner: _ProducerW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_a_fp8: cute.Pointer, w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk_fp8: cute.Pointer, w_uk_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm, kv_a_norm,
                        w_q_b_fp8, w_q_b_scale, w_uk_fp8, w_uk_scale, kv_cache, query, q_resid, scratch, rows,
                        Int32(FP8_DECODE_ROWS), stream, live_rows_ptr=live_rows_ptr)


class _ProducerW8Prefill(_ProducerW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_a_fp8: cute.Pointer, w_qkv_a_kscale: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk_fp8: cute.Pointer, w_uk_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 stream: cuda.CUstream):
        self.body(x, positions, kv_slots, cos_sin, w_qkv_a_fp8, w_qkv_a_kscale, q_a_norm, kv_a_norm, w_q_b_fp8,
                  w_q_b_scale, w_uk_fp8, w_uk_scale, kv_cache, query, q_resid, scratch, rows, fp8_rows, stream)


class _ProducerW8DecodeBms:
    def __init__(self, inner: _ProducerW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_a_fp8: cute.Pointer, w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk_fp8: cute.Pointer, w_uk_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm, kv_a_norm,
                        w_q_b_fp8, w_q_b_scale, w_uk_fp8, w_uk_scale, kv_cache, query, q_resid, scratch, rows,
                        Int32(FP8_DECODE_ROWS), stream, staging=staging, staging_slots=staging_slots,
                        launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                        launch_rows_stride=launch_rows_stride)


class _ProducerW8DecodeBmsLive:
    def __init__(self, inner: _ProducerW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_a_fp8: cute.Pointer, w_qkv_a_scale: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk_fp8: cute.Pointer, w_uk_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm, kv_a_norm,
                        w_q_b_fp8, w_q_b_scale, w_uk_fp8, w_uk_scale, kv_cache, query, q_resid, scratch, rows,
                        Int32(FP8_DECODE_ROWS), stream, live_rows_ptr=live_rows_ptr, staging=staging,
                        staging_slots=staging_slots, launch_rows=launch_rows,
                        staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride)


class _ProducerW8PrefillBms:
    def __init__(self, inner: _ProducerW8Prefill):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_a_fp8: cute.Pointer, w_qkv_a_kscale: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_q_b_fp8: cute.Pointer, w_q_b_scale: cute.Pointer,
                 w_uk_fp8: cute.Pointer, w_uk_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 q_resid: cute.Pointer, scratch: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a_fp8, w_qkv_a_kscale, q_a_norm, kv_a_norm,
                        w_q_b_fp8, w_q_b_scale, w_uk_fp8, w_uk_scale, kv_cache, query, q_resid, scratch, rows,
                        fp8_rows, stream, staging=staging, staging_slots=staging_slots,
                        launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                        launch_rows_stride=launch_rows_stride)


class _IndexProducerW8:
    def __init__(self, g: GLMGeometry, prefill_rows: int | None):
        self.g = g
        i = g.index_heads
        self.wq = _w8_projection(i * 128, g.q_lora_rank, prefill_rows)
        self.wk = glm_projection(128 + i, g.hidden)
        self.post = _index_post(g)

    def key(self) -> tuple:
        return ("w8", self.wq.key(), self.wk.key(), self.g)

    def scratch_bytes(self, rows: int) -> int:
        return index_producer_scratch_bytes(self.g, rows) + self.wq.prefill_scratch_bytes(rows)

    @cute.jit
    def body(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer, index_slots: cute.Pointer,
             cos_sin: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, w_ik: cute.Pointer,
             k_norm_w: cute.Pointer, k_norm_b: cute.Pointer, index_cache: cute.Pointer, q_fp8: cute.Pointer,
             head_weights: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32,
             stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        g = self.g
        base = Int64(scratch.toint())
        iq = cute.make_ptr(cutlass.BFloat16, base, cute.AddressSpace.gmem, assumed_align=16)
        kw_off = base + _align_i64(Int64(rows) * Int64(g.index_heads * 128 * 2))
        kw = cute.make_ptr(cutlass.BFloat16, kw_off, cute.AddressSpace.gmem, assumed_align=16)
        qscratch = kw_off + _align_i64(Int64(rows) * Int64((128 + g.index_heads) * 2))
        self.wq(q_resid, w_iq_fp8, w_iq_scale, iq, rows, fp8_rows, qscratch, stream,
                live_rows_ptr=live_rows_ptr)
        self.wk(x, w_ik, kw, rows, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(live_rows_ptr is None):
            self.post(iq, kw, positions, index_slots, cos_sin, k_norm_w, k_norm_b, q_fp8, head_weights,
                      index_cache, rows, stream)
        else:
            self.post._launch(iq, kw, positions, index_slots, cos_sin, k_norm_w, k_norm_b, q_fp8, head_weights,
                              index_cache, rows, stream, live_rows_ptr=live_rows_ptr)


class _IndexProducerW8Decode(_IndexProducerW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer, index_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, w_ik: cute.Pointer,
                 k_norm_w: cute.Pointer, k_norm_b: cute.Pointer, index_cache: cute.Pointer, q_fp8: cute.Pointer,
                 head_weights: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.body(x, q_resid, positions, index_slots, cos_sin, w_iq_fp8, w_iq_scale, w_ik, k_norm_w, k_norm_b,
                  index_cache, q_fp8, head_weights, scratch, rows, Int32(FP8_DECODE_ROWS), stream)


class _IndexProducerW8DecodeLive:
    def __init__(self, inner: _IndexProducerW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer, index_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, w_ik: cute.Pointer,
                 k_norm_w: cute.Pointer, k_norm_b: cute.Pointer, index_cache: cute.Pointer, q_fp8: cute.Pointer,
                 head_weights: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner.body(x, q_resid, positions, index_slots, cos_sin, w_iq_fp8, w_iq_scale, w_ik, k_norm_w,
                        k_norm_b, index_cache, q_fp8, head_weights, scratch, rows, Int32(FP8_DECODE_ROWS),
                        stream, live_rows_ptr=live_rows_ptr)


class _IndexProducerW8Prefill(_IndexProducerW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer, index_slots: cute.Pointer,
                 cos_sin: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, w_ik: cute.Pointer,
                 k_norm_w: cute.Pointer, k_norm_b: cute.Pointer, index_cache: cute.Pointer, q_fp8: cute.Pointer,
                 head_weights: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 stream: cuda.CUstream):
        self.body(x, q_resid, positions, index_slots, cos_sin, w_iq_fp8, w_iq_scale, w_ik, k_norm_w, k_norm_b,
                  index_cache, q_fp8, head_weights, scratch, rows, fp8_rows, stream)


class _OutputW8:
    def __init__(self, g: GLMGeometry, prefill_rows: int | None):
        self.g = g
        n, v = g.heads, g.v_head_dim
        self.uv = _kv_projection(g, "values", n * g.latent_dim, fp8=True, prefill_rows=prefill_rows)
        self.o = _w8_projection(g.hidden, n * v, prefill_rows)

    def key(self) -> tuple:
        return ("w8", self.uv.key(), self.o.key(), self.g)

    def scratch_bytes(self, rows: int) -> int:
        return o_scratch_bytes(self.g, rows) + self.o.prefill_scratch_bytes(rows)

    @cute.jit
    def body(self, attn: cute.Pointer, w_uv_fp8: cute.Pointer, w_uv_scale: cute.Pointer, w_o_fp8: cute.Pointer,
             w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32,
             stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        values = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem,
                               assumed_align=16)
        qscratch = Int64(scratch.toint()) + _align_i64(Int64(rows) * Int64(self.g.heads * self.g.v_head_dim * 2))
        self.uv(attn, w_uv_fp8, w_uv_scale, values, rows, stream, live_rows_ptr=live_rows_ptr)
        self.o(values, w_o_fp8, w_o_scale, out, rows, fp8_rows, qscratch, stream, live_rows_ptr=live_rows_ptr)


class _OutputW8Decode(_OutputW8):
    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv_fp8: cute.Pointer, w_uv_scale: cute.Pointer, w_o_fp8: cute.Pointer,
                 w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.body(attn, w_uv_fp8, w_uv_scale, w_o_fp8, w_o_scale, out, scratch, rows, Int32(FP8_DECODE_ROWS), stream)


class _OutputW8DecodeLive:
    def __init__(self, inner: _OutputW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv_fp8: cute.Pointer, w_uv_scale: cute.Pointer, w_o_fp8: cute.Pointer,
                 w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.body(attn, w_uv_fp8, w_uv_scale, w_o_fp8, w_o_scale, out, scratch, rows,
                        Int32(FP8_DECODE_ROWS), stream, live_rows_ptr=live_rows_ptr)


class _OutputW8Prefill(_OutputW8):
    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv_fp8: cute.Pointer, w_uv_scale: cute.Pointer, w_o_fp8: cute.Pointer,
                 w_o_scale: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 stream: cuda.CUstream):
        self.body(attn, w_uv_fp8, w_uv_scale, w_o_fp8, w_o_scale, out, scratch, rows, fp8_rows, stream)


def _compile_w8(kind: str, g: GLMGeometry, max_rows: int, mode: str, query_row: int | None = None,
                kv_cache: str = "fp8", live_rows: bool = False):
    prefill = check_w8_mode(mode) == "prefill"
    if live_rows and prefill:
        raise ValueError(f"live_rows is supported only for decode glm_{kind} programs")
    if query_row is not None and kind != "producer":
        raise ValueError("query_row applies to the producer only")
    rows_cap = int(max_rows) if prefill else None
    h, q, n, i = g.hidden, g.q_lora_rank, g.heads, g.index_heads
    w8 = lambda name, n_, k_, row=False: fp8_only_operands(name, n_, k_, row_scales=row and prefill,  # noqa: E731
                                                         prefill=prefill)
    validate_scalars = None
    scalars = w8_scalars(prefill)
    if kind == "producer":
        launch = (_ProducerW8Prefill if prefill else _ProducerW8Decode)(g, rows_cap, query_row, kv_cache=kv_cache)
        is_bms = launch.pack.is_bms
        if is_bms:
            if prefill:
                program_launch = _ProducerW8PrefillBms(launch)
            else:
                program_launch = _ProducerW8DecodeBmsLive(launch) if live_rows else _ProducerW8DecodeBms(launch)
            bms_operands = mla_bms_writer_operands()
            scalars = scalars + mla_bms_writer_scalars()
            validate_scalars = validate_mla_bms_writer_scalars
        else:
            program_launch = _ProducerW8DecodeLive(launch) if live_rows else launch
            bms_operands = ()
        kv_page_bytes = launch.pack.page_stride_bytes
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{h}]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("cos_sin", torch.float32, "[P,64]", align=4),
            *w8("w_qkv_a", g.qkv_a_width, h, row=True),
            Operand("q_a_norm", torch.bfloat16, f"[{q}]"),
            Operand("kv_a_norm", torch.bfloat16, "[512]"),
            *w8("w_q_b", n * g.qk_head_dim, q),
            *kv_b_fp8_operands("w_uk", g),
            Operand("kv_cache", torch.uint8, f"[pages,{kv_page_bytes}]", "inout"),
            Operand("query", torch.bfloat16, f"[rows,{n},{g.latent_dim}]" if query_row is None
                    else f"[rows,{n},{g.latent_dim}] (rows {query_row} apart)", "out"),
            Operand("q_resid", torch.bfloat16, f"[rows,{q}]", "out"),
            Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch"),
            *bms_operands,
        ), live_rows)
        name, geometry = "glm_producer", {"hidden": h, "q_lora_rank": q, "heads": n,
                                          "record_bytes": launch.pack.record_bytes,
                                          "page_rows": g.page_rows, "eps": g.norm_eps}
        if launch.pack.kv_layout.content_fmt != "fp8":
            geometry["kv_cache"] = launch.pack.kv_cache
        if is_bms:
            geometry.update(mla_bms_writer_geometry(launch.pack.kv_layout, launch.pack.page_layout))
        if query_row is not None:
            geometry["query_row"] = int(query_row)
    elif kind == "index_producer":
        launch = (_IndexProducerW8Prefill if prefill else _IndexProducerW8Decode)(g, rows_cap)
        program_launch = _IndexProducerW8DecodeLive(launch) if live_rows else launch
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{h}]"),
            Operand("q_resid", torch.bfloat16, f"[rows,{q}]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("index_slots", torch.int64, "[rows]", align=8),
            Operand("cos_sin", torch.float32, "[P,64]", align=4),
            *w8("w_iq", i * 128, q),
            Operand("w_ik", torch.bfloat16, f"[{128 + i},{h}]", note="cat(wk, weights_proj): BF16 (mixed in the release)"),
            Operand("k_norm_w", torch.bfloat16, "[128]"),
            Operand("k_norm_b", torch.bfloat16, "[128]"),
            Operand("index_cache", torch.uint8, f"[pages,{g.index_page_bytes}]", "inout"),
            Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{i},128]", "out"),
            Operand("head_weights", torch.float32, f"[rows,{i}]", "out"),
            Operand("scratch", torch.uint8, "[index_producer_scratch_bytes]", "scratch"),
        ), live_rows)
        name, geometry = "glm_index_producer", {"hidden": h, "q_lora_rank": q, "index_heads": i,
                                                "eps": g.index_norm_eps, **_hadamard_geometry(g)}
    else:
        launch = (_OutputW8Prefill if prefill else _OutputW8Decode)(g, rows_cap)
        program_launch = _OutputW8DecodeLive(launch) if live_rows else launch
        operands = with_live_rows((
            Operand("attn", torch.bfloat16, f"[rows,{n},512]"),
            *kv_b_fp8_operands("w_uv", g),
            *w8("w_o", h, n * g.v_head_dim),
            Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
            Operand("scratch", torch.uint8, "[o_scratch_bytes]", "scratch"),
        ), live_rows)
        name, geometry = "glm_o", {"hidden": h, "heads": n, "v_head_dim": g.v_head_dim}
    geometry.update(max_rows=int(max_rows), fp8_weights="only", mode=mode)
    if live_rows:
        geometry["live_rows"] = True
    return compile_program(
        program_launch, name=name, operands=operands, scalars=scalars,
        key=(int(max_rows), mode, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry=geometry, scratch={"scratch": launch.scratch_bytes}, doc=__doc__,
        validate_scalars=validate_scalars,
    )


class _StageRankPackBms:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_norm: cute.Pointer, kv_norm: cute.Pointer,
                 positions: cute.Pointer, slots: cute.Pointer, cos_sin: cute.Pointer,
                 q_resid: cute.Pointer, cache: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner(qkv, q_norm, kv_norm, positions, slots, cos_sin, q_resid, cache, rows, stream,
                   staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                   staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride)


class _StageRankPackBmsLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_norm: cute.Pointer, kv_norm: cute.Pointer,
                 positions: cute.Pointer, slots: cute.Pointer, cos_sin: cute.Pointer,
                 q_resid: cute.Pointer, cache: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner(qkv, q_norm, kv_norm, positions, slots, cos_sin, q_resid, cache, rows, stream,
                   live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
                   launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                   launch_rows_stride=launch_rows_stride)


class _StageRankPackLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_norm: cute.Pointer, kv_norm: cute.Pointer,
                 positions: cute.Pointer, slots: cute.Pointer, cos_sin: cute.Pointer,
                 q_resid: cute.Pointer, cache: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner(qkv, q_norm, kv_norm, positions, slots, cos_sin, q_resid, cache, rows, stream,
                   live_rows_ptr=live_rows_ptr)


class _StageQueryRopeLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 query: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(q, positions, cos_sin, query, rows, stream, live_rows_ptr=live_rows_ptr)


class _StageIndexPostLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, iq: cute.Pointer, kw: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, cos_sin: cute.Pointer, k_weight: cute.Pointer,
                 k_bias: cute.Pointer, q_fp8: cute.Pointer, head_weights: cute.Pointer,
                 cache: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(iq, kw, positions, slots, cos_sin, k_weight, k_bias, q_fp8, head_weights, cache,
                           rows, stream, live_rows_ptr=live_rows_ptr)


class _StageBf16Live:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, a: cute.Pointer, w: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner(a, w, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _StageFp8Live:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, a: cute.Pointer, w: cute.Pointer, scale: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner(a, w, scale, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_glm_attention_stage_aot(g: GLMGeometry = GLM53, *, stage: str, max_rows: int,
                                    fp8_only: str | None = None, query_row: int | None = None,
                                    kv_cache: str = "fp8", live_rows: bool = False):
    """Expose existing primitive boundaries without splitting official fused launches.

    Projection callers supply BF16 intermediates. No stage owns storage, changes
    scratch layout, or inserts an activation/output conversion.
    """
    max_rows = _check_rows(max_rows)
    if stage not in ("rank_pack", "query_rope", "index_post", "absorb", "values"):
        raise ValueError("unknown GLM attention stage")
    if fp8_only is not None and (stage not in ("absorb", "values")
                                  or fp8_only not in ("decode", "prefill")):
        raise ValueError("FP8 mode applies only to absorb/values: decode or prefill")
    if query_row is not None and stage not in ("query_rope", "absorb"):
        raise ValueError("query_row applies only to query_rope/absorb")
    if kv_cache != "fp8" and stage != "rank_pack":
        raise ValueError("kv_cache applies only to stage='rank_pack'")
    pitch = g.heads * g.latent_dim if query_row is None else int(query_row)
    if pitch < g.heads * g.latent_dim:
        raise ValueError("query rows must not overlap")
    q, n, i = g.q_lora_rank, g.heads, g.index_heads
    query_shape = f"[rows,{n},{g.latent_dim}]"
    if query_row is not None:
        query_shape += f" (rows {pitch} apart)"
    pos = Operand("positions", torch.int64, "[rows]", align=8)
    cs = Operand("cos_sin", torch.float32, "[P,64]", align=4)
    record_bytes = g.record_bytes
    kv_tag = None
    is_bms = False
    bms_geometry: dict[str, object] = {}
    scalars = (Scalar("rows"),)
    validate_scalars = None
    if stage == "rank_pack":
        launch = _rank_pack(g, kv_cache=kv_cache)
        record_bytes = getattr(launch, "record_bytes", g.record_bytes)
        is_bms = launch.is_bms
        kv_page_bytes = launch.page_stride_bytes
        if kv_cache != "fp8":
            kv_tag = launch.kv_cache
        if is_bms:
            bms_geometry = mla_bms_writer_geometry(launch.kv_layout, launch.page_layout)
            scalars = scalars + mla_bms_writer_scalars()
            validate_scalars = validate_mla_bms_writer_scalars
        operands = (Operand("qkv", torch.bfloat16, f"[rows,{g.qkv_a_width}]"),
                    Operand("q_a_norm", torch.bfloat16, f"[{q}]"),
                    Operand("kv_a_norm", torch.bfloat16, "[512]"), pos,
                    Operand("kv_slots", torch.int64, "[rows]", align=8), cs,
                    Operand("q_resid", torch.bfloat16, f"[rows,{q}]", "out"),
                    Operand("kv_cache", torch.uint8, f"[pages,{kv_page_bytes}]", "inout"))
    elif stage == "query_rope":
        launch = _query_rope(g, pitch)
        operands = (Operand("q", torch.bfloat16, f"[rows,{n},{g.qk_head_dim}]"), pos, cs,
                    Operand("query", torch.bfloat16, query_shape, "inout"))
    elif stage == "index_post":
        launch = _index_post(g)
        operands = (Operand("iq", torch.bfloat16, f"[rows,{i},128]"),
                    Operand("kw", torch.bfloat16, f"[rows,{128 + i}]"), pos,
                    Operand("index_slots", torch.int64, "[rows]", align=8), cs,
                    Operand("k_norm_w", torch.bfloat16, "[128]"),
                    Operand("k_norm_b", torch.bfloat16, "[128]"),
                    Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{i},128]", "out"),
                    Operand("head_weights", torch.float32, f"[rows,{i}]", "out"),
                    Operand("index_cache", torch.uint8, f"[pages,{g.index_page_bytes}]", "inout"))
    else:
        prefill_rows = max_rows if fp8_only == "prefill" else None
        launch = _kv_projection(g, stage, pitch, fp8=fp8_only is not None, prefill_rows=prefill_rows)
        absorb = stage == "absorb"
        name = "w_uk" if absorb else "w_uv"
        weight_shape = f"[{n},512,{g.qk_nope_dim}]" if absorb else f"[{n},{g.v_head_dim},512]"
        weights = kv_b_fp8_operands(name, g) if fp8_only is not None else (
            Operand(name, torch.bfloat16, weight_shape),)
        operands = (Operand("q" if absorb else "attn", torch.bfloat16,
                            f"[rows,{n},{g.qk_head_dim if absorb else g.kv_lora_rank}]"),
                    *weights,
                    Operand("query" if absorb else "values", torch.bfloat16,
                            query_shape if absorb else f"[rows,{n},{g.v_head_dim}]", "out"))
    # The exported C wrapper uses the primitive's own argument names.
    names = {
        "rank_pack": ("qkv", "q_norm", "kv_norm", "positions", "slots", "cos_sin", "q_resid", "cache"),
        "query_rope": ("q", "positions", "cos_sin", "query"),
        "index_post": ("iq", "kw", "positions", "slots", "cos_sin", "k_weight", "k_bias",
                       "q_fp8", "head_weights", "cache"),
        "absorb": ("a", "w", "scale", "out") if fp8_only is not None else ("a", "w", "out"),
        "values": ("a", "w", "scale", "out") if fp8_only is not None else ("a", "w", "out"),
    }[stage]
    from dataclasses import replace

    operands = tuple(replace(operand, name=name) for operand, name in zip(operands, names))
    if is_bms:
        operands = operands + mla_bms_writer_operands()
    if live_rows:
        if fp8_only == "prefill":
            raise ValueError("live_rows is supported only for decode attention stages")
        operands = with_live_rows(operands, True)
        if stage == "rank_pack":
            launch = _StageRankPackBmsLive(launch) if is_bms else _StageRankPackLive(launch)
        elif stage == "query_rope":
            launch = _StageQueryRopeLive(launch)
        elif stage == "index_post":
            launch = _StageIndexPostLive(launch)
        else:
            launch = _StageFp8Live(launch) if fp8_only is not None else _StageBf16Live(launch)
    elif is_bms:
        launch = _StageRankPackBms(launch)
    geometry = dict(stage=stage, max_rows=max_rows, heads=n, index_heads=i,
                    q_lora_rank=q, record_bytes=record_bytes, page_rows=g.page_rows,
                    norm_eps=g.norm_eps, index_norm_eps=g.index_norm_eps,
                    fp8_weights=fp8_only is not None, mode=fp8_only, query_row=pitch,
                    **bms_geometry, **(_hadamard_geometry(g) if stage == "index_post" else {}),
                    **({"live_rows": True} if live_rows else {}))
    key = (g, stage, max_rows, fp8_only, pitch)
    if kv_tag is not None:
        geometry["kv_cache"] = kv_tag
        key = key + (("kv_cache", kv_tag),)
    if is_bms:
        key = key + ("bms_sealkv_i4_v2_launch_rows",)
    if live_rows:
        key = key + (("live_rows",),)
    return compile_program(launch, name="glm_stage_" + stage, operands=operands,
                           scalars=scalars, key=key,
                           geometry=geometry, doc=compile_glm_attention_stage_aot.__doc__,
                           validate_scalars=validate_scalars)


def compile_glm_producer_aot(g: GLMGeometry = GLM53, *, max_rows: int, fp8: bool = False,
                             fp8_only: str | None = None, query_row: int | None = None,
                             kv_cache: str = "fp8", live_rows: bool = False):
    """MLA producer for ``rows <= max_rows``; see the module docstring. ``fp8``
    adds the decode FP8 weight operands. ``query_row`` (elements) writes ``query`` rows that far
    apart: a context-split producer writes its heads straight into its half of the two-GPU
    assembled query (``2 * heads * latent``); unset keeps contiguous rows and every key.

    When ``kv_cache`` is a BMS layout (``i4m`` / ``i4m:bf16`` / ``i4m:i8``), appends Option (a)
    ``staging``, ``staging_slots``, and ``launch_rows`` operands (before ``live_rows_ptr`` when
    ``live_rows=True``) and ``staging_slot_stride`` / ``launch_rows_stride`` scalars.

    Precondition (Review #1152 I1): within one launch, all rows sharing a non-negative
    ``staging_slots[row] == s`` must map to the same 64-token physical page
    (``kv_slots[row] // 64``). Split any page-crossing chunk at the 64-token boundary and seal
    page ``N`` before reusing slot ``s`` for page ``N + 1``.
    """
    if query_row is not None and int(query_row) < g.heads * g.latent_dim:
        raise ValueError("query rows must not overlap")
    if fp8_only is not None:
        return _compile_w8("producer", g, max_rows, fp8_only, query_row, kv_cache=kv_cache, live_rows=live_rows)
    max_rows = _check_rows(max_rows)
    launch = (_ProducerFp8 if fp8 else _Producer)(g, fp8, query_row, kv_cache=kv_cache)
    is_bms = launch.pack.is_bms
    if is_bms:
        if fp8:
            program_launch = _ProducerFp8BmsLive(launch) if live_rows else _ProducerFp8Bms(launch)
        else:
            program_launch = _ProducerBmsLive(launch) if live_rows else _ProducerBms(launch)
        bms_operands = mla_bms_writer_operands()
        scalars = (Scalar("rows"),) + mla_bms_writer_scalars()
        validate_scalars = validate_mla_bms_writer_scalars
    else:
        program_launch = (_ProducerFp8Live(launch) if fp8 else _ProducerLive(launch)) if live_rows else launch
        bms_operands = ()
        scalars = (Scalar("rows"),)
        validate_scalars = None
    h, q, n = g.hidden, g.q_lora_rank, g.heads
    kv_page_bytes = launch.pack.page_stride_bytes
    extra = lambda name, n_, k_: fp8_operands(name, n_, k_) if fp8 else ()  # noqa: E731
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("cos_sin", torch.float32, "[P,64]", align=4),
        Operand("w_qkv_a", torch.bfloat16, f"[{g.qkv_a_width},{h}]"),
        *extra("w_qkv_a", g.qkv_a_width, h),
        Operand("q_a_norm", torch.bfloat16, f"[{q}]"),
        Operand("kv_a_norm", torch.bfloat16, "[512]"),
        Operand("w_q_b", torch.bfloat16, f"[{n * g.qk_head_dim},{q}]"),
        *extra("w_q_b", n * g.qk_head_dim, q),
        Operand("w_uk", torch.bfloat16, f"[{n},512,{g.qk_nope_dim}]"),
        Operand("kv_cache", torch.uint8, f"[pages,{kv_page_bytes}]", "inout"),
        Operand("query", torch.bfloat16, f"[rows,{n},{g.latent_dim}]" if query_row is None
                else f"[rows,{n},{g.latent_dim}] (rows {query_row} apart)", "out"),
        Operand("q_resid", torch.bfloat16, f"[rows,{q}]", "out"),
        Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch"),
        *bms_operands,
    ), live_rows)
    geometry = {"hidden": h, "q_lora_rank": q, "heads": n, "max_rows": max_rows, "fp8_weights": fp8,
                "record_bytes": launch.pack.record_bytes, "page_rows": g.page_rows, "eps": g.norm_eps,
                **({"live_rows": True} if live_rows else {})}
    if launch.pack.kv_layout.content_fmt != "fp8":
        geometry["kv_cache"] = launch.pack.kv_cache
    if is_bms:
        geometry.update(mla_bms_writer_geometry(launch.pack.kv_layout, launch.pack.page_layout))
    if query_row is not None:
        geometry["query_row"] = int(query_row)
    return compile_program(
        program_launch, name="glm_producer", operands=operands, scalars=scalars,
        key=(max_rows, fp8, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry=geometry,
        scratch={"scratch": lambda rows: producer_scratch_bytes(g, rows)},
        doc=__doc__,
        validate_scalars=validate_scalars,
    )


def compile_glm_index_producer_aot(g: GLMGeometry = GLM53, *, max_rows: int, fp8: bool = False,
                                   fp8_only: str | None = None, live_rows: bool = False):
    """DSA index query/key producer for ``rows <= max_rows``; see the module
    docstring. ``fp8`` adds the decode FP8 ``w_iq`` operands."""
    if fp8_only is not None:
        return _compile_w8("index_producer", g, max_rows, fp8_only, live_rows=live_rows)
    max_rows = _check_rows(max_rows)
    launch = (_IndexProducerFp8 if fp8 else _IndexProducer)(g, fp8)
    program_launch = (_IndexProducerFp8Live(launch) if fp8 else _IndexProducerLive(launch)) if live_rows else launch
    h, q, i = g.hidden, g.q_lora_rank, g.index_heads
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("q_resid", torch.bfloat16, f"[rows,{q}]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("index_slots", torch.int64, "[rows]", align=8),
        Operand("cos_sin", torch.float32, "[P,64]", align=4),
        Operand("w_iq", torch.bfloat16, f"[{i * 128},{q}]"),
        *(fp8_operands("w_iq", i * 128, q) if fp8 else ()),
        Operand("w_ik", torch.bfloat16, f"[{128 + i},{h}]"),
        Operand("k_norm_w", torch.bfloat16, "[128]"),
        Operand("k_norm_b", torch.bfloat16, "[128]"),
        Operand("index_cache", torch.uint8, f"[pages,{g.index_page_bytes}]", "inout"),
        Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{i},128]", "out"),
        Operand("head_weights", torch.float32, f"[rows,{i}]", "out"),
        Operand("scratch", torch.uint8, "[index_producer_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch, name="glm_index_producer", operands=operands, scalars=(Scalar("rows"),),
        key=(max_rows, fp8, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "q_lora_rank": q, "index_heads": i, "max_rows": max_rows, "fp8_weights": fp8,
                  "eps": g.index_norm_eps, **_hadamard_geometry(g), **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: index_producer_scratch_bytes(g, rows)},
        doc=__doc__,
    )


def compile_glm_o_aot(g: GLMGeometry = GLM53, *, max_rows: int, fp8: bool = False,
                      fp8_only: str | None = None, live_rows: bool = False):
    """W_UV per head then o_proj for ``rows <= max_rows``; see the module
    docstring. ``fp8`` adds the decode FP8 ``w_o`` operands."""
    if fp8_only is not None:
        return _compile_w8("o", g, max_rows, fp8_only, live_rows=live_rows)
    max_rows = _check_rows(max_rows)
    launch = (_OutputFp8 if fp8 else _Output)(g, fp8)
    program_launch = (_OutputFp8Live(launch) if fp8 else _OutputLive(launch)) if live_rows else launch
    h, n, v = g.hidden, g.heads, g.v_head_dim
    operands = with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{n},512]"),
        Operand("w_uv", torch.bfloat16, f"[{n},{v},512]"),
        Operand("w_o", torch.bfloat16, f"[{h},{n * v}]"),
        *(fp8_operands("w_o", h, n * v) if fp8 else ()),
        Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
        Operand("scratch", torch.uint8, "[o_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch, name="glm_o", operands=operands, scalars=(Scalar("rows"),),
        key=(max_rows, fp8, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "heads": n, "v_head_dim": v, "max_rows": max_rows, "fp8_weights": fp8,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: o_scratch_bytes(g, rows)},
        doc=__doc__,
    )


def glm_bms_program_inventory(
    g: GLMGeometry = GLM53,
    *,
    prefix: str = "glm",
    include_bms: bool = False,
    decode_rows: int = 64,
    prefill_rows: int = 4096,
    sm_count: int | None = None,
) -> dict[str, tuple[int, partial]]:
    """Opt-in GLM 5.3 BMS export inventory (returns ``{}`` when ``include_bms=False``)."""
    if not include_bms:
        return {}
    from .context_split import compile_mla_paged_staging_gather_aot
    from .glm_sparse_mla import compile_glm_sparse_mla_aot

    items = mla_bms_seal_inventory(prefix, rope_fmts=("bf16", "i8"), mixed_nope=False, include_bms=True)
    for kv_cache, tag in (("i4m:bf16", "_kvi4m"), ("i4m:i8", "_kvi4m_i8")):
        for cap, mode in ((decode_rows, "decode"), (prefill_rows, "prefill")):
            items[f"{prefix}_producer{tag}_m{cap}"] = (
                cap,
                partial(compile_glm_producer_aot, g, max_rows=cap, fp8_only=mode, kv_cache=kv_cache),
            )
            items[f"{prefix}_producer_bf16{tag}_m{cap}"] = (
                cap,
                partial(compile_glm_producer_aot, g, max_rows=cap, kv_cache=kv_cache),
            )
            items[f"{prefix}_stage_rank_pack{tag}_m{cap}"] = (
                cap,
                partial(compile_glm_attention_stage_aot, g, stage="rank_pack", max_rows=cap, kv_cache=kv_cache),
            )
            items[f"{prefix}_sparse_mla_{mode}{tag}_m{cap}"] = (
                cap,
                partial(
                    compile_glm_sparse_mla_aot,
                    g,
                    route=mode,
                    max_rows=cap,
                    name=f"{prefix}_sparse_mla",
                    kv_cache=kv_cache,
                    **({"sm_count": sm_count} if sm_count is not None and mode == "decode" else {}),
                ),
            )
        items[f"{prefix}_producer{tag}_m{decode_rows}_live"] = (
            decode_rows,
            partial(
                compile_glm_producer_aot, g, max_rows=decode_rows, fp8_only="decode", kv_cache=kv_cache, live_rows=True
            ),
        )
        items[f"{prefix}_producer_bf16{tag}_m{decode_rows}_live"] = (
            decode_rows,
            partial(compile_glm_producer_aot, g, max_rows=decode_rows, kv_cache=kv_cache, live_rows=True),
        )
        items[f"{prefix}_stage_rank_pack{tag}_m{decode_rows}_live"] = (
            decode_rows,
            partial(
                compile_glm_attention_stage_aot,
                g,
                stage="rank_pack",
                max_rows=decode_rows,
                kv_cache=kv_cache,
                live_rows=True,
            ),
        )
        items[f"{prefix}_sparse_mla_decode{tag}_m{decode_rows}_live"] = (
            decode_rows,
            partial(
                compile_glm_sparse_mla_aot,
                g,
                route="decode",
                max_rows=decode_rows,
                name=f"{prefix}_sparse_mla",
                kv_cache=kv_cache,
                live_rows=True,
                **({"sm_count": sm_count} if sm_count is not None else {}),
            ),
        )
        items[f"{prefix}_paged_staging_gather_kv{tag}"] = (
            prefill_rows,
            partial(compile_mla_paged_staging_gather_aot, kv_cache=kv_cache, rope_dim=64, page_rows=g.page_rows),
        )
    return items
