"""Mistral Large 4 (``mistral_large4``) programs beside the GLM 5.x ones.

Mistral Large 4 is GLM 5.3's MLA + DSA layer without q-LoRA, plus scalable
softmax, NoPE every fourth layer and cross-layer latent sharing. The shared
GLM programs run it unchanged where the contracts agree:

* RoPE layers: the 656-byte latent record (``glm_stage_rank_pack`` with no q
  part), GLM 5.3 sparse MLA at ``softmax_scale = 128**-0.5``;
* NoPE layers: the 528-byte record and GLM 5.3 Flash's 512-wide sparse MLA;
* the DSA index epilogue (``GlmIndexPost``, NoPE layers with ``rope=0``) and
  the deterministic index top-k (lower key id on ties).

New here, general per-head operations:

``compile_query_scale_aot(geometry, rope=..., max_rows=R)`` (``QueryScale``):
the attention query after ``wq`` (``[rows, H, nope+rope]``), RoPE then the
per-head scalable-softmax factor ``s_h log(pos + 1) + b_h`` in place, the
scaled rotated tail also written into the absorbed query::

    q          bf16 [rows,H,D]     inout  wq(x) viewed per head; scaled in place
    positions  i64  [rows]         in
    cos_sin    f32  [P,64]         in     cos(32) | sin(32) of the LeRoPE frequencies
    s          bf16 [H]            in     ssmax_scaling.s
    b          bf16 [H]            in     ssmax_scaling.b
    query      bf16 [rows,H,576]   out    [:, :, 512:576] = scaled rope(q_rot) (RoPE layers)
    rows       int32

``compile_query_scale_aot(geometry, rope=0, heads=I, head_dim=128)`` is the
indexer query's SSMax (before ``GlmIndexPost`` applies its RoPE, the
reference's order); ``query`` is unused.

``compile_index_post_aot(geometry, rope=..., max_rows=R)``: the GLM DSA index
epilogue (``glm_stage_index_post`` ABI) with the query/key RoPE skipped on
NoPE layers; ``iq`` is the SSMax-scaled ``wq_b`` output.

``compile_rank_pack_aot(geometry, rope=..., max_rows=R)``: ``kv_a_norm`` and
the FP8 latent record of ``wkv_a(x)`` (no q-LoRA): RoPE layers write the
656-byte record (rotated key in its BF16 tail), NoPE layers the 528-byte one::

    kv         bf16 [rows,576|512]  in     wkv_a_with_mqa output
    kv_a_norm  bf16 [512]           in
    positions  i64  [rows]          in
    slots      i64  [rows]          in     page*64+row (<0 skips)
    cos_sin    f32  [P,64]          in     (RoPE layers)
    cache      u8   [pages,64*R]    inout
    rows       int32

``compile_kv_b_aot(geometry, stage="absorb"|"values", rope=..., max_rows=R)``:
the per-head BF16 ``wkv_b`` GEMMs (``wkv_b`` is BF16 in the checkpoint)::

    absorb:  a bf16 [rows,H,128] (q_nope leading)  w bf16 [H,512,nope]  out bf16 [rows,H,latent]
    values:  a bf16 [rows,H,512]                   w bf16 [H,128,512]   out bf16 [rows,H,128]

``latent`` 576 (RoPE layers; the tail is the query scale's) or 512 (NoPE).

``compile_layer_norm_aot(width=W, max_rows=R)``: LayerNorm with bias (the
indexer's ``q_input_norm``), F32 statistics, BF16 out::

    x          bf16 [rows,W]   in
    weight     bf16 [W]        in
    bias       bf16 [W]        in
    out        bf16 [rows,W]   out
    rows       int32
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from ._common import Operand, Scalar, compile_program
from ._glm_kernels import (BatchedBf16Gemm, GlmIndexPost, GlmRankNormPackKV, _block_sum, _bf16, _reduction_storage,
                           glm_projection,
                           _rsqrt)
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._query_scale import QueryScale
from .mla_bms import (
    mla_bms_seal_inventory,
    mla_bms_writer_geometry,
    mla_bms_writer_operands,
    mla_bms_writer_scalars,
    validate_mla_bms_writer_scalars,
)

__all__ = ["ML4", "ML4_TP2", "Ml4Geometry", "LayerNormBias", "compile_index_post_aot", "compile_layer_norm_aot",
           "compile_index_q_fp8_aot", "compile_kv_b_aot", "compile_query_scale_aot", "compile_rank_pack_aot",
           "compile_sparse_mla_aot", "ml4_bms_program_inventory", "nope_attention", "rope_attention", "ML4_DRAFT",
           "ML4_DRAFT_TP2", "Ml4DraftGeometry", "compile_draft_producer_aot", "compile_draft_attention_aot",
           "compile_draft_output_aot"]


@dataclass(frozen=True)
class Ml4Geometry:
    """Static Mistral Large 4 geometry baked into the ``ml4_*`` programs."""

    name: str = "mistral_large4"
    hidden: int = 6144
    heads: int = 64
    kv_lora_rank: int = 512
    qk_nope_dim: int = 64
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    dense_inter: int = 24576
    moe_inter: int = 6144
    routed_experts: int = 128
    top_k: int = 4
    norm_eps: float = 1.0e-5
    index_norm_eps: float = 1.0e-6
    page_rows: int = 64

    def __post_init__(self) -> None:
        if (self.kv_lora_rank, self.qk_rope_dim, self.index_head_dim) != (512, 64, 128):
            raise ValueError("Mistral Large 4 programs require the GLM 512 + 64 record and 128-dim index keys")

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_dim + self.qk_rope_dim

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim ** -0.5

    def nope_dim(self, rope: bool) -> int:
        """NoPE layers spend the rope width on nope (the query stays 128 wide)."""
        return self.qk_nope_dim if rope else self.qk_head_dim


ML4 = Ml4Geometry()
# One GPU's share of a two-GPU head split (``ml4_2``): 32 heads, half the dense and
# shared-expert intermediates; records, indexer and router stay the whole model's.
ML4_TP2 = dataclasses.replace(ML4, name="mistral_large4_tp2", heads=ML4.heads // 2,
                              dense_inter=ML4.dense_inter // 2, moe_inter=ML4.moe_inter // 2)


def rope_attention(g: Ml4Geometry = ML4):
    """The GLM 5.x program geometry of a RoPE layer: no q-LoRA, nope 64 + rope 64,
    v 128, the 656-byte record, ``softmax_scale = 128**-0.5``."""
    from ._common import GLMGeometry
    return GLMGeometry(name="ml4", hidden=g.hidden, heads=g.heads, q_lora_rank=0, kv_lora_rank=g.kv_lora_rank,
                       qk_nope_dim=g.qk_nope_dim, qk_rope_dim=g.qk_rope_dim, v_head_dim=g.v_head_dim,
                       index_heads=g.index_heads, index_head_dim=g.index_head_dim, index_topk=g.index_topk,
                       dense_inter=g.dense_inter, moe_inter=g.moe_inter, routed_experts=g.routed_experts,
                       norm_eps=g.norm_eps, index_norm_eps=g.index_norm_eps, page_rows=g.page_rows)


def nope_attention(g: Ml4Geometry = ML4):
    """The GLM 5.3 Flash (NoPE MLA) program geometry of a NoPE layer: nope 128,
    v 128, the 528-byte record and 512-wide absorbed query, plain top-k
    (one-token index pools), ``softmax_scale = 128**-0.5``."""
    from ._common import GLMFGeometry
    return GLMFGeometry(name="ml4_nope", hidden=g.hidden, heads=g.heads, q_lora_rank=0,
                        kv_lora_rank=g.kv_lora_rank, qk_nope_dim=g.qk_head_dim, v_head_dim=g.v_head_dim,
                        index_heads=g.index_heads, index_head_dim=g.index_head_dim, index_topk=g.index_topk,
                        index_kpool=1, dense_inter=g.dense_inter, moe_inter=g.moe_inter,
                        routed_experts=g.routed_experts, top_k=g.top_k, swiglu_limit=0.0,
                        norm_eps=g.norm_eps, index_norm_eps=g.index_norm_eps, page_rows=g.page_rows)


def compile_sparse_mla_aot(g: Ml4Geometry = ML4, *, rope: bool, route: str, max_rows: int, **kwargs):
    """GLM 5.x sparse MLA at a Mistral Large 4 layer's record contract. The
    program name carries the family so its compile key never aliases a GLM
    program of another softmax scale."""
    from .glm_sparse_mla import compile_glm_sparse_mla_aot
    attention = rope_attention(g) if rope else nope_attention(g)
    assert abs(attention.softmax_scale - g.softmax_scale) < 1e-15
    return compile_glm_sparse_mla_aot(attention, route=route, max_rows=max_rows,
                                      name="ml4_sparse_mla" + ("" if rope else "_nope"), **kwargs)


class _QueryScaleLive(QueryScale):
    """Runtime ``*d_live_rows`` variant of ``QueryScale`` (CTA-uniform early exit)."""

    @cute.jit
    def run(self, q: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
            s: cute.Pointer, b: cute.Pointer, query: cute.Pointer, rows: Int32,
            stream: cuda.CUstream, live_rows_ptr: cute.Pointer):
        m = Int64(rows)
        h, d = self.heads, self.head
        token = h * max(self.out_row, 1) if cutlass.const_expr(self.token_row is None) else self.token_row
        out_layout = cute.make_layout((m, h, max(self.out_row, 1)), stride=(token, max(self.out_row, 1), 1))
        self.live_kernel(
            cute.make_tensor(q, cute.make_layout((m, h, d), stride=(h * d, d, 1))),
            cute.make_tensor(positions, cute.make_layout((m,))),
            cos_sin,
            cute.make_tensor(s, cute.make_layout((h,))),
            cute.make_tensor(b, cute.make_layout((h,))),
            cute.make_tensor(query, out_layout),
            rows,
            live_rows_ptr,
        ).launch(grid=(rows, 1, 1), block=(self.warps * self.lanes, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, q: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 s: cute.Pointer, b: cute.Pointer, query: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.run(q, positions, cos_sin, s, b, query, rows, stream, live_rows_ptr)

    @cute.kernel
    def live_kernel(self, q: cute.Tensor, positions: cute.Tensor, cos_sin: cute.Pointer,
                    s: cute.Tensor, b: cute.Tensor, out: cute.Tensor,
                    rows: Int32, live_rows_ptr: cute.Pointer):
        token = Int64(cute.arch.block_idx()[0])
        if token >= Int64(load_live_rows(rows, live_rows_ptr)):
            exit_thread()
        tidx = Int32(cute.arch.thread_idx()[0])
        lane = tidx % Int32(self.lanes)
        warp = tidx // Int32(self.lanes)
        position = Int64(positions[token])
        log_pos = _bf16(cute.math.log(Float32(position + Int64(1)), fastmath=False))
        cos_v = Float32(0.0)
        sin_v = Float32(0.0)
        if cutlass.const_expr(self.rope > 0):
            cs = cute.make_ptr(Float32, Int64(cos_sin.toint()) + position * Int64(self.rope * 4),
                               cute.AddressSpace.gmem, assumed_align=4)
            cos_v = _bf16(Float32(cs[lane]))
            sin_v = _bf16(Float32(cs[Int32(self.lanes) + lane]))
        for pass_ in cutlass.range_constexpr((self.heads + self.warps - 1) // self.warps):
            head = Int64(warp) + Int64(pass_ * self.warps)
            if head < Int64(self.heads):
                scale = _bf16(_bf16(_bf16(Float32(s[head])) * log_pos) + _bf16(Float32(b[head])))
                for j in cutlass.range_constexpr(self.nope // self.lanes):
                    dim = Int64(j * self.lanes) + Int64(lane)
                    q[token, head, dim] = (_bf16(Float32(q[token, head, dim]) * scale)).to(BFloat16)
                if cutlass.const_expr(self.rope > 0):
                    base = Int64(self.nope) + Int64(2) * Int64(lane)
                    x0 = Float32(q[token, head, base])
                    x1 = Float32(q[token, head, base + Int64(1)])
                    even = _bf16(_bf16(x0 * cos_v) - _bf16(x1 * sin_v))
                    odd = _bf16(_bf16(x1 * cos_v) + _bf16(x0 * sin_v))
                    even = _bf16(even * scale)
                    odd = _bf16(odd * scale)
                    cute.arch.sync_warp()
                    q[token, head, Int64(self.nope) + Int64(lane)] = even.to(BFloat16)
                    q[token, head, Int64(self.nope + self.lanes) + Int64(lane)] = odd.to(BFloat16)
                    if cutlass.const_expr(self.out_row > 0):
                        out[token, head, Int64(self.out_offset) + Int64(lane)] = even.to(BFloat16)
                        out[token, head, Int64(self.out_offset + self.lanes) + Int64(lane)] = odd.to(BFloat16)


def compile_query_scale_aot(g: Ml4Geometry = ML4, *, rope: bool, max_rows: int,
                            heads: int | None = None, head_dim: int | None = None,
                            query_row: int | None = None, live_rows: bool = False):
    """Per-head SSMax with optional interleaved RoPE (see the module docstring).
    ``query_row``: elements between consecutive output tokens of ``query`` (default
    heads x latent). A head-split context share writes its heads into the combined
    two-GPU query (2 x heads x latent per token), as GLM's ``_context`` stages do."""
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    heads = g.heads if heads is None else int(heads)
    head_dim = g.qk_head_dim if head_dim is None else int(head_dim)
    rope_dims = g.qk_rope_dim if rope else 0
    latent = g.kv_lora_rank + g.qk_rope_dim
    if query_row is not None and (not rope or int(query_row) < heads * latent or int(query_row) % latent):
        raise ValueError("a query row stride needs RoPE and whole latent rows of at least heads x latent")
    cls = _QueryScaleLive if live_rows else QueryScale
    launch = cls(heads=heads, head_dim=head_dim, rope=rope_dims,
                 out_row=latent if rope else 0, out_offset=g.kv_lora_rank if rope else 0,
                 token_row=None if query_row is None else int(query_row))
    operands = with_live_rows((
        Operand("q", torch.bfloat16, f"[rows,{heads},{head_dim}]", "inout"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("cos_sin", torch.float32, "[P,64]", align=4),
        Operand("s", torch.bfloat16, f"[{heads}]"),
        Operand("b", torch.bfloat16, f"[{heads}]"),
        Operand("query", torch.bfloat16, ("unused" if not rope else f"[rows,{heads},{latent}]" if query_row is None
                                          else f"[rows,{int(query_row) // latent},{latent}] (first {heads} heads)"), "out"),
    ), live_rows)
    return compile_program(
        launch, name="ml4_query_scale" + ("_rope" if rope else "") + ("" if query_row is None else "_context"),
        operands=operands,
        scalars=(Scalar("rows"),), key=(launch.key(), int(max_rows)) + (("live_rows",) if live_rows else ()),
        geometry=dict(heads=heads, head_dim=head_dim, rope=rope_dims, max_rows=int(max_rows),
                      out_offset=launch.out_offset, **({"live_rows": True} if live_rows else {})), doc=__doc__)


class LayerNormBias:
    """``torch.nn.functional.layer_norm`` with weight and bias over BF16 rows:
    F32 mean and biased variance, ``bf16((x - mean) * rstd * w + b)``."""

    threads = 256

    def __init__(self, *, width: int, eps: float):
        self.width, self.eps = int(width), float(eps)
        if self.width % self.threads:
            raise ValueError("LayerNorm width must divide by the CTA width")
        self.per = self.width // self.threads
        self.warps = self.threads // 32

    def key(self) -> tuple:
        return ("layer_norm_bias", self.width, self.eps)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        m = Int64(rows)
        w = self.width
        x_t = cute.make_tensor(x, cute.make_layout((m, w), stride=(w, 1)))
        w_t = cute.make_tensor(weight, cute.make_layout((w,)))
        b_t = cute.make_tensor(bias, cute.make_layout((w,)))
        o_t = cute.make_tensor(out, cute.make_layout((m, w), stride=(w, 1)))
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x_t, w_t, b_t, o_t).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(x_t, w_t, b_t, o_t, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, bias, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Tensor, weight: cute.Tensor, bias: cute.Tensor, out: cute.Tensor,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        token = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if token >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int32(cute.arch.thread_idx()[0])
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_reduction_storage(2, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((2, self.warps), stride=(self.warps, 1)))
        values = cute.make_rmem_tensor(cute.make_layout((self.per,), stride=(1,)), Float32)
        total = Float32(0.0)
        for j in cutlass.range_constexpr(self.per):
            values[j] = Float32(x[token, Int64(j * self.threads) + Int64(tidx)])
            total = total + values[j]
        mean = _block_sum(total, sums, Int32(0), self.warps) / Float32(self.width)
        square = Float32(0.0)
        for j in cutlass.range_constexpr(self.per):
            diff = values[j] - mean
            square = square + diff * diff
        rstd = _rsqrt(_block_sum(square, sums, Int32(1), self.warps) / Float32(self.width) + Float32(self.eps))
        for j in cutlass.range_constexpr(self.per):
            d = Int64(j * self.threads) + Int64(tidx)
            out[token, d] = _bf16((values[j] - mean) * rstd * Float32(weight[d]) + Float32(bias[d])).to(BFloat16)


class _LayerNormBiasLive:
    def __init__(self, inner: LayerNormBias):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, weight, bias, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_layer_norm_aot(*, width: int, max_rows: int, eps: float = 1.0e-6, live_rows: bool = False):
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    launch = LayerNormBias(width=width, eps=eps)
    program_launch = _LayerNormBiasLive(launch) if live_rows else launch
    return compile_program(
        program_launch, name="ml4_layer_norm", scalars=(Scalar("rows"),),
        key=(launch.key(), int(max_rows)) + (("live_rows",) if live_rows else ()),
        operands=with_live_rows((Operand("x", torch.bfloat16, f"[rows,{width}]"),
                  Operand("weight", torch.bfloat16, f"[{width}]"),
                  Operand("bias", torch.bfloat16, f"[{width}]"),
                  Operand("out", torch.bfloat16, f"[rows,{width}]", "out")), live_rows),
        geometry=dict(width=int(width), eps=float(eps), max_rows=int(max_rows),
                      **({"live_rows": True} if live_rows else {})), doc=__doc__)


class _Ml4IndexPostLive:
    def __init__(self, inner: GlmIndexPost):
        self.inner = inner

    @cute.jit
    def __call__(self, iq: cute.Pointer, kw: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, cos_sin: cute.Pointer, k_weight: cute.Pointer,
                 k_bias: cute.Pointer, q_fp8: cute.Pointer, head_weights: cute.Pointer,
                 cache: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(iq, kw, positions, slots, cos_sin, k_weight, k_bias, q_fp8, head_weights, cache,
                           rows, stream, live_rows_ptr=live_rows_ptr)


def compile_index_post_aot(g: Ml4Geometry = ML4, *, rope: bool, max_rows: int, live_rows: bool = False):
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    i = g.index_heads
    launch = GlmIndexPost(heads=i, eps=g.index_norm_eps, weight_scale=float(i) ** -0.5 * 128.0 ** -0.5,
                          page_rows=g.page_rows, rope=rope)
    program_launch = _Ml4IndexPostLive(launch) if live_rows else launch
    operands = with_live_rows((Operand("iq", torch.bfloat16, f"[rows,{i},128]"),
                Operand("kw", torch.bfloat16, f"[rows,{128 + i}]"),
                Operand("positions", torch.int64, "[rows]", align=8),
                Operand("slots", torch.int64, "[rows]", align=8),
                Operand("cos_sin", torch.float32, "[P,64]", align=4),
                Operand("k_weight", torch.bfloat16, "[128]"),
                Operand("k_bias", torch.bfloat16, "[128]"),
                Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{i},128]", "out"),
                Operand("head_weights", torch.float32, f"[rows,{i}]", "out"),
                Operand("cache", torch.uint8, f"[pages,{g.page_rows * (128 + 4)}]", "inout")), live_rows)
    return compile_program(
        program_launch, name="ml4_index_post" + ("" if rope else "_nope"), operands=operands,
        scalars=(Scalar("rows"),),
        key=(g, bool(rope), int(max_rows)) + (("live_rows",) if live_rows else ()),
        geometry=dict(index_heads=i, rope=bool(rope), page_rows=g.page_rows, index_norm_eps=g.index_norm_eps,
                      max_rows=int(max_rows), **({"live_rows": True} if live_rows else {})), doc=__doc__)


class _RankPack:
    """``GlmRankNormPackKV`` without the q part (no q-LoRA, no q_resid)."""

    def __init__(self, rope: bool, eps: float, page_rows: int, kv_cache: str = "fp8"):
        self.pack = GlmRankNormPackKV(q_rank=0, eps=eps, page_rows=page_rows,
                                      rope=64 if rope else 0, kv_cache=kv_cache)

    def key(self) -> tuple:
        key = ("rank_pack", self.pack.rope, self.pack.eps, self.pack.page_rows)
        if self.pack.kv_layout.content_fmt != "fp8":
            key = key + (("kv_cache", self.pack.kv_cache),)
        if self.pack.is_bms:
            key = key + ("bms_sealkv_i4_v2_launch_rows",)
        return key

    @cute.jit
    def _launch(self, kv: cute.Pointer, kv_a_norm: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
                cos_sin: cute.Pointer, cache: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None,
                staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None,
                staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None):
        # q_norm / q_resid are never read or written at q_rank 0: bind live pointers.
        self.pack(kv, kv_a_norm, kv_a_norm, positions, slots, cos_sin, kv, cache, rows, stream,
                  live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
                  launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                  launch_rows_stride=launch_rows_stride)

    @cute.jit
    def __call__(self, kv: cute.Pointer, kv_a_norm: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
                 cos_sin: cute.Pointer, cache: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(kv, kv_a_norm, positions, slots, cos_sin, cache, rows, stream)


class _RankPackLive:
    def __init__(self, inner: _RankPack):
        self.inner = inner

    @cute.jit
    def __call__(self, kv: cute.Pointer, kv_a_norm: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
                 cos_sin: cute.Pointer, cache: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(kv, kv_a_norm, positions, slots, cos_sin, cache, rows, stream, live_rows_ptr=live_rows_ptr)


class _RankPackBms:
    def __init__(self, inner: _RankPack):
        self.inner = inner

    @cute.jit
    def __call__(self, kv: cute.Pointer, kv_a_norm: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
                 cos_sin: cute.Pointer, cache: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner._launch(kv, kv_a_norm, positions, slots, cos_sin, cache, rows, stream,
                           staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                           staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride)


class _RankPackBmsLive:
    def __init__(self, inner: _RankPack):
        self.inner = inner

    @cute.jit
    def __call__(self, kv: cute.Pointer, kv_a_norm: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
                 cos_sin: cute.Pointer, cache: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(kv, kv_a_norm, positions, slots, cos_sin, cache, rows, stream,
                           live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
                           launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                           launch_rows_stride=launch_rows_stride)


def compile_rank_pack_aot(g: Ml4Geometry = ML4, *, rope: bool, max_rows: int, kv_cache: str = "fp8",
                          live_rows: bool = False):
    """ML4 latent norm + RoPE (when ``rope=True``) + KV record pack.

    When ``kv_cache`` is a BMS layout (``i4m`` / ``i4m:bf16`` / ``i4m:i8`` for RoPE layers,
    ``i4m`` for NoPE layers), appends Option (a) ``staging``, ``staging_slots``, and
    ``launch_rows`` operands (before ``live_rows_ptr`` when ``live_rows=True``) and
    ``staging_slot_stride`` / ``launch_rows_stride`` scalars.

    Precondition (Review #1152 I1): within one launch, all rows sharing a non-negative
    ``staging_slots[row] == s`` must map to the same 64-token physical page
    (``slots[row] // 64``). Split any page-crossing chunk at the 64-token boundary and seal
    page ``N`` before reusing slot ``s`` for page ``N + 1``.
    """
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    launch = _RankPack(rope, g.norm_eps, g.page_rows, kv_cache=kv_cache)
    is_bms = launch.pack.is_bms
    if is_bms:
        program_launch = _RankPackBmsLive(launch) if live_rows else _RankPackBms(launch)
        bms_operands = mla_bms_writer_operands()
        scalars = (Scalar("rows"),) + mla_bms_writer_scalars()
        validate_scalars = validate_mla_bms_writer_scalars
    else:
        program_launch = _RankPackLive(launch) if live_rows else launch
        bms_operands = ()
        scalars = (Scalar("rows"),)
        validate_scalars = None
    width = g.kv_lora_rank + (g.qk_rope_dim if rope else 0)
    record = launch.pack.record_bytes
    page_bytes = launch.pack.page_stride_bytes
    operands = with_live_rows((Operand("kv", torch.bfloat16, f"[rows,{width}]"),
                Operand("kv_a_norm", torch.bfloat16, f"[{g.kv_lora_rank}]"),
                Operand("positions", torch.int64, "[rows]", align=8),
                Operand("slots", torch.int64, "[rows]", align=8),
                Operand("cos_sin", torch.float32, "[P,64]" if rope else "unused", align=4),
                Operand("cache", torch.uint8, f"[pages,{page_bytes}]", "inout"),
                *bms_operands), live_rows)
    geometry = dict(rope=bool(rope), record_bytes=record, page_rows=g.page_rows, norm_eps=g.norm_eps,
                    max_rows=int(max_rows), **({"live_rows": True} if live_rows else {}))
    if launch.pack.kv_layout.content_fmt != "fp8":
        geometry["kv_cache"] = launch.pack.kv_cache
    if is_bms:
        geometry.update(mla_bms_writer_geometry(launch.pack.kv_layout, launch.pack.page_layout))
    return compile_program(
        program_launch, name="ml4_rank_pack" + ("" if rope else "_nope"), operands=operands,
        scalars=scalars,
        key=(launch.key(), int(max_rows)) + (("live_rows",) if live_rows else ()),
        geometry=geometry, doc=__doc__,
        validate_scalars=validate_scalars)


class _KvBLive:
    def __init__(self, inner: BatchedBf16Gemm):
        self.inner = inner

    @cute.jit
    def __call__(self, a: cute.Pointer, w: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner(a, w, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_kv_b_aot(g: Ml4Geometry = ML4, *, stage: str, rope: bool, max_rows: int,
                     query_row: int | None = None, live_rows: bool = False):
    """``query_row`` (absorb only): elements between consecutive output tokens (default
    heads x latent); a head-split context share writes into the combined two-GPU query."""
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    n, c, head, nope = g.heads, g.kv_lora_rank, g.qk_head_dim, g.nope_dim(rope)
    latent = c + (g.qk_rope_dim if rope else 0)
    if query_row is not None and (stage != "absorb" or int(query_row) < n * latent or int(query_row) % latent):
        raise ValueError("a query row stride applies to absorb with whole latent rows of at least heads x latent")
    o_row = n * latent if query_row is None else int(query_row)
    if stage == "absorb":
        launch = BatchedBf16Gemm(n=c, k=nope, batch=n, a_row=n * head, a_batch=head, o_row=o_row, o_batch=latent)
        operands = (Operand("a", torch.bfloat16, f"[rows,{n},{head}]"),
                    Operand("w", torch.bfloat16, f"[{n},{c},{nope}]", note="kv_b k rows per head, transposed"),
                    Operand("out", torch.bfloat16, f"[rows,{n},{latent}]" if query_row is None
                            else f"[rows,{o_row // latent},{latent}] (first {n} heads)", "out"))
    elif stage == "values":
        v = g.v_head_dim
        launch = BatchedBf16Gemm(n=v, k=c, batch=n, a_row=n * c, a_batch=c, o_row=n * v, o_batch=v)
        operands = (Operand("a", torch.bfloat16, f"[rows,{n},{c}]"),
                    Operand("w", torch.bfloat16, f"[{n},{v},{c}]", note="kv_b v rows per head"),
                    Operand("out", torch.bfloat16, f"[rows,{n},{v}]", "out"))
    else:
        raise ValueError("kv_b stage must be absorb or values")
    program_launch = _KvBLive(launch) if live_rows else launch
    operands = with_live_rows(operands, live_rows)
    return compile_program(
        program_launch, name=f"ml4_{stage}" + ("" if rope or stage == "values" else "_nope")
        + ("" if query_row is None else "_context"), operands=operands,
        scalars=(Scalar("rows"),), key=(launch.key(), int(max_rows)) + (("live_rows",) if live_rows else ()),
        geometry=dict(stage=stage, rope=bool(rope), heads=n, nope=nope, latent=latent, max_rows=int(max_rows),
                      **({"live_rows": True} if live_rows else {})),
        doc=__doc__)


class _IndexQueryFp8:
    """``out = LayerNorm(h) @ dequant(wq_b)^T`` over the checkpoint's own FP8 block-128
    ``wq_b`` (E4M3 ``[I*128, hidden]`` and its 128x128 FP32 scale grid): GLM's FP8-only
    projection (``Fp8Projection``) at the direct indexer query's K = hidden. Decode runs
    W8A16 at the decode GEMV capacity; prefill takes the W8A8/W8A16 switch scalar."""

    def __init__(self, g: Ml4Geometry, prefill_rows: int | None):
        from ._fp8_weights import Fp8Projection
        self.g, self.prefill = g, prefill_rows is not None
        self.proj = Fp8Projection(g.index_heads * g.index_head_dim, g.hidden, prefill_rows=prefill_rows)

    def key(self) -> tuple:
        return ("ml4_index_q_fp8", self.proj.key())

    def scratch_bytes(self, rows: int) -> int:
        return self.proj.prefill_scratch_bytes(rows)

    @cute.jit
    def body(self, x: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, out: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        self.proj(x, w_iq_fp8, w_iq_scale, out, rows, fp8_rows, Int64(scratch.toint()), stream,
                  live_rows_ptr=live_rows_ptr)


class _IndexQueryFp8Decode(_IndexQueryFp8):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        from ._fp8_weights import FP8_DECODE_ROWS
        self.body(x, w_iq_fp8, w_iq_scale, out, scratch, rows, Int32(FP8_DECODE_ROWS), stream)


class _IndexQueryFp8DecodeLive:
    def __init__(self, inner: _IndexQueryFp8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        from ._fp8_weights import FP8_DECODE_ROWS
        self.inner.body(x, w_iq_fp8, w_iq_scale, out, scratch, rows, Int32(FP8_DECODE_ROWS), stream,
                        live_rows_ptr=live_rows_ptr)


class _IndexQueryFp8Prefill(_IndexQueryFp8):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(x, w_iq_fp8, w_iq_scale, out, scratch, rows, fp8_rows, stream)


def compile_index_q_fp8_aot(g: Ml4Geometry = ML4, *, mode: str, max_rows: int, live_rows: bool = False):
    """The indexer query projection over a checkpoint that keeps ``indexer.wq_b`` in its
    shipped FP8 block-128 form (``ml4_index_q``): ``x`` is the indexer's LayerNorm output,
    ``out`` BF16 ``[rows, I*128]`` (then the index query scale). ``mode`` ``decode`` or
    ``prefill`` as GLM's FP8-only programs."""
    from ._fp8_weights import check_w8_mode, fp8_only_operands, w8_scalars
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    prefill = check_w8_mode(mode) == "prefill"
    if live_rows and prefill:
        raise ValueError("live_rows is supported only for mode='decode'")
    launch = (_IndexQueryFp8Prefill if prefill else _IndexQueryFp8Decode)(g, int(max_rows) if prefill else None)
    program_launch = _IndexQueryFp8DecodeLive(launch) if live_rows else launch
    n, k = g.index_heads * g.index_head_dim, g.hidden
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        *fp8_only_operands("w_iq", n, k, prefill=prefill),
        Operand("out", torch.bfloat16, f"[rows,{n}]", "out"),
        Operand("scratch", torch.uint8, "[index_q_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch, name="ml4_index_q", operands=operands, scalars=w8_scalars(prefill),
        key=(int(max_rows), mode, launch.key()) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": launch.scratch_bytes},
        geometry=dict(outputs=n, width=k, max_rows=int(max_rows), fp8_weights="only", mode=mode,
                      **({"live_rows": True} if live_rows else {})), doc=__doc__)


# --- mtp_dspark drafter on the shared MLA block-draft path ------------------------

def _draft_base():
    from .kimi_mla import MlaDraftGeometry
    return MlaDraftGeometry


class Ml4DraftGeometry(_draft_base()):
    """The bundled mtp_dspark draft layers on the shared MLA block-draft path
    (``kimi_mla``'s paged non-causal attention and UV/o output): dense MLA with
    the target's attention geometry and no q-LoRA (q 64 or 32 x (64 nope + 64
    rope), latent 512, v 128), 656-byte FP8 records, and every block row seeing
    the 2048 records before its block (``block_window``, the trained mask)."""

    def __init__(self, *, heads: int = 64, kv_cache: str = "fp8", name: str | None = None):
        from b12x.attention._shared.kv_int_quant import canonical_mla_kv_cache

        if heads not in (32, 64):
            raise ValueError("ML4 draft heads must be 32 or 64")
        if isinstance(kv_cache, str) and "i4m" in kv_cache:
            raise ValueError(
                f"ML4 windowed drafter rings do not support BMS KV format {kv_cache!r} (RFC #402 C2)"
            )
        kv_cache = canonical_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
        label = name if name is not None else ("ml4_draft" if heads == 64 else "ml4_draft2")
        # The base's dataclass __init__/__post_init__ admit only the Kimi-K3-sized
        # draft; this geometry sets its own fields (frozen: through object.__setattr__).
        for field, value in dict(name=label, hidden=6144, heads=heads, q_lora_rank=0, kv_lora_rank=512,
                                 qk_nope_dim=64, qk_rope_dim=64, v_head_dim=128, norm_eps=1e-5, page_rows=64,
                                 kv_cache=kv_cache, window_size=2048).items():
            object.__setattr__(self, field, value)

    @property
    def softmax_scale(self):
        return 128 ** -0.5

    def __hash__(self):
        return hash(tuple(sorted(vars(self).items())))

    def __eq__(self, other):
        return type(other) is type(self) and vars(other) == vars(self)


ML4_DRAFT = Ml4DraftGeometry()
ML4_DRAFT_TP2 = Ml4DraftGeometry(heads=ML4_DRAFT.heads // 2)


@cute.jit
def _align_bytes(n: Int64) -> Int64:
    return (n + Int64(1023)) // Int64(1024) * Int64(1024)


class _Ml4DraftProducer:
    """The draft layer's query and its own records, as the ml4 target producer:
    ``q = wq(x)``; RoPE on q's rope dims (QueryScale with s = 0, b = 1: exactly
    the reference's plain interleaved RoPE) into the query tail; ``q_nope`` x
    W_UK into the 512 latent dims; ``kv = wkv_a(x)`` -> RMSNorm(latent),
    RoPE(rope) -> the 656-byte record at each row's slot (-1 skips)."""

    def __init__(self, g):
        self.g = g
        self.q = glm_projection(g.heads * 128, g.hidden)
        self.scale = QueryScale(heads=g.heads, head_dim=128, rope=64, out_row=576, out_offset=512)
        self.uk = BatchedBf16Gemm(n=512, k=64, batch=g.heads, a_row=g.heads * 128, a_batch=128,
                                  o_row=g.heads * 576, o_batch=576)
        self.kv_a = glm_projection(576, g.hidden)
        self.pack = _RankPack(rope=True, eps=g.norm_eps, page_rows=g.page_rows, kv_cache=g.kv_cache)

    def key(self) -> tuple:
        return (f"{self.g.name}_producer", self.g.kv_cache)

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 unit_s: cute.Pointer, unit_b: cute.Pointer, w_q: cute.Pointer, w_kv_a: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        q = cute.recast_ptr(scratch, dtype=BFloat16)
        kv = cute.make_ptr(BFloat16, Int64(scratch.toint()) + _align_bytes(Int64(rows) * Int64(self.g.heads * 128 * 2)),
                           cute.AddressSpace.gmem, assumed_align=16)
        self.q(x, w_q, q, rows, stream)
        self.scale(q, positions, cos_sin, unit_s, unit_b, query, rows, stream)
        self.uk(q, w_uk, query, rows, stream)
        self.kv_a(x, w_kv_a, kv, rows, stream)
        self.pack(kv, kv_a_norm, positions, kv_slots, cos_sin, kv_cache, rows, stream)


class _Ml4DraftProducerLive:
    def __init__(self, g):
        self.g = g
        self.q = glm_projection(g.heads * 128, g.hidden)
        self.scale = _QueryScaleLive(heads=g.heads, head_dim=128, rope=64, out_row=576, out_offset=512)
        self.uk = BatchedBf16Gemm(n=512, k=64, batch=g.heads, a_row=g.heads * 128, a_batch=128,
                                  o_row=g.heads * 576, o_batch=576)
        self.kv_a = glm_projection(576, g.hidden)
        self.pack = _RankPack(rope=True, eps=g.norm_eps, page_rows=g.page_rows, kv_cache=g.kv_cache)

    @cute.jit
    def __call__(self, x: cute.Pointer, kv_slots: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 unit_s: cute.Pointer, unit_b: cute.Pointer, w_q: cute.Pointer, w_kv_a: cute.Pointer,
                 kv_a_norm: cute.Pointer, w_uk: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        q = cute.recast_ptr(scratch, dtype=BFloat16)
        kv = cute.make_ptr(BFloat16, Int64(scratch.toint()) + _align_bytes(Int64(rows) * Int64(self.g.heads * 128 * 2)),
                           cute.AddressSpace.gmem, assumed_align=16)
        self.q(x, w_q, q, rows, stream, live_rows_ptr=live_rows_ptr)
        self.scale.run(q, positions, cos_sin, unit_s, unit_b, query, rows, stream, live_rows_ptr)
        self.uk(q, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
        self.kv_a(x, w_kv_a, kv, rows, stream, live_rows_ptr=live_rows_ptr)
        self.pack._launch(kv, kv_a_norm, positions, kv_slots, cos_sin, kv_cache, rows, stream,
                          live_rows_ptr=live_rows_ptr)


def _draft_producer_scratch(g, rows):
    align = lambda n: (int(n) + 1023) // 1024 * 1024  # noqa: E731
    return align(rows * g.heads * 128 * 2) + align(rows * 576 * 2)


def compile_draft_producer_aot(g: Ml4DraftGeometry = ML4_DRAFT, *, max_rows: int = 64,
                               live_rows: bool = False):
    """``ml4_draft_producer`` / ``ml4_draft2_producer``: one draft layer's absorbed query and records."""
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    kv_dtype = torch.bfloat16 if g.kv_cache == "bf16" else torch.uint8
    record = "[pages,64,576]" if g.kv_cache == "bf16" else f"[pages,64,{g.record_bytes}]"
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("cos_sin", torch.float32, "[P,64] (YaRN, no LeRoPE)", align=4),
        Operand("unit_s", torch.bfloat16, f"[{g.heads}] zeros"),
        Operand("unit_b", torch.bfloat16, f"[{g.heads}] ones"),
        Operand("w_q", torch.bfloat16, f"[{g.heads * 128},{g.hidden}]"),
        Operand("w_kv_a", torch.bfloat16, f"[576,{g.hidden}]"),
        Operand("kv_a_norm", torch.bfloat16, "[512]"),
        Operand("w_uk", torch.bfloat16, f"[{g.heads},512,64]"),
        Operand("kv_cache", kv_dtype, record, "inout"),
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]", "out"),
        Operand("scratch", torch.uint8, "[draft_producer_scratch_bytes]", "scratch")), live_rows)
    key = (g.kv_cache, int(max_rows)) if g.heads == 64 else (g.heads, g.kv_cache, int(max_rows))
    if live_rows:
        key = key + ("live_rows",)
    launch = _Ml4DraftProducerLive(g) if live_rows else _Ml4DraftProducer(g)
    return compile_program(launch, name=f"{g.name}_producer", operands=operands,
        scalars=(Scalar("rows"),), key=key,
        scratch={"scratch": lambda rows: _draft_producer_scratch(g, rows)},
        geometry={**vars(g), **({"record_bytes": g.record_bytes} if g.kv_cache != "fp8" else {}),
                  "max_rows": int(max_rows), **({"live_rows": True} if live_rows else {})})


def compile_draft_attention_aot(g: Ml4DraftGeometry = ML4_DRAFT, *, max_rows: int = 64,
                                max_context: int = 1048576):
    """``ml4_draft_attention`` / ``ml4_draft2_attention``: the shared MLA block-draft
    attention with every block row windowed to the records before its block."""
    from b12x.attention._shared.kv_int_quant import parse_mla_kv_cache
    from b12x.attention.dense_mla._forward import DenseMlaForwardKernel
    from . import kimi_mla

    kv_lay = parse_mla_kv_cache(g.kv_cache, latent_dim=512, rope_dim=64)

    class _Attention(kimi_mla._DraftAttention):
        def __init__(self, g, rows, max_context, mode):
            super().__init__(g, rows, max_context, mode)
            self.forward = DenseMlaForwardKernel(layout=self.smem,
                page_size=64, num_heads=g.heads, num_splits=self.splits,
                chunks_per_split=self.layout["chunks_per_split"],
                query_tile=self.smem.query_tile, fp8=False, qk_dim=576, value_dim=512,
                window_size=g.window_size, noncausal_block=True,
                ds_mla_record=(kv_lay.content_fmt == "fp8"),
                kv_record_layout=(kv_lay if kv_lay.content_fmt in ("i8", "i4") else None),
                block_window=True)

    layout = kimi_mla.attention_layout(g, max_rows, max_context=max_context, mode="verify")
    kv_dtype = torch.bfloat16 if g.kv_cache == "bf16" else torch.uint8
    kv_shape = "[pages,64,576]" if g.kv_cache == "bf16" else f"[pages,64,{g.record_bytes}]"
    operands = (
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]"),
        Operand("kv_cache", kv_dtype, kv_shape),
        Operand("page_table", torch.int32, "[batch,page_table_width]", align=4),
        Operand("cache_seqlens", torch.int32, "[batch]", align=4),
        Operand("cu_seqlens_q", torch.int32, "[batch+1]", align=4),
        Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]", "out"),
        Operand("lse", torch.float32, f"[rows,{g.heads}]", "out"),
        Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"))
    return compile_program(_Attention(g, max_rows, max_context, "verify"), name=f"{g.name}_attention",
        operands=operands,
        scalars=(Scalar("rows"), Scalar("batch"), Scalar("page_table_width", "int64"), Scalar("active_splits"),
                 Scalar("attention_scale", "float32")),
        key=(g, max_rows, max_context, "block_window"),
        scratch={"scratch": lambda rows: kimi_mla.attention_layout(
            g, rows, max_context=max_context, mode="verify")["scratch_bytes"]},
        geometry={**vars(g), **layout, **({"record_bytes": g.record_bytes} if g.kv_cache != "fp8" else {}),
                  "noncausal_block": True, "block_window": True, "max_context": max_context})


class _Ml4DraftOutputLive:
    def __init__(self, g):
        self.uv = BatchedBf16Gemm(n=128, k=512, batch=g.heads, a_row=g.heads * 512,
                                  a_batch=512, o_row=g.heads * 128, o_batch=128)
        self.o = glm_projection(g.hidden, g.heads * 128)

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_uv: cute.Pointer, w_o: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        values = cute.recast_ptr(scratch, dtype=BFloat16)
        self.uv(attn, w_uv, values, rows, stream, live_rows_ptr=live_rows_ptr)
        self.o(values, w_o, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_draft_output_aot(g: Ml4DraftGeometry = ML4_DRAFT, *, max_rows: int = 64,
                             live_rows: bool = False):
    """``ml4_draft_output`` / ``ml4_draft2_output``: the shared MLA draft output (UV then o, no gate)."""
    from . import kimi_mla
    operands = with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
        Operand("w_uv", torch.bfloat16, f"[{g.heads},128,512]"),
        Operand("w_o", torch.bfloat16, f"[{g.hidden},{g.heads * 128}]"),
        Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
        Operand("scratch", torch.uint8, "[output_scratch_bytes]", "scratch")), live_rows)
    launch = _Ml4DraftOutputLive(g) if live_rows else kimi_mla._DraftOutput(g)
    return compile_program(launch, name=f"{g.name}_output", operands=operands,
        scalars=(Scalar("rows"),), key=(g, max_rows) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: (rows * g.heads * 128 * 2 + 1023) // 1024 * 1024},
        geometry={**vars(g), "output_gate": False, **({"live_rows": True} if live_rows else {})})


def ml4_bms_program_inventory(
    g: Ml4Geometry = ML4,
    *,
    prefix: str = "ml4",
    include_bms: bool = False,
    decode_rows: int = 64,
    prefill_rows: int = 4096,
    sm_count: int | None = None,
) -> dict[str, tuple[int, partial]]:
    """Opt-in Mistral Large 4 (RoPE + NoPE) BMS export inventory (returns ``{}`` when ``include_bms=False``)."""
    if not include_bms:
        return {}
    from .context_split import compile_mla_paged_staging_gather_aot

    items = mla_bms_seal_inventory(prefix, rope_fmts=("bf16", "i8", None), mixed_nope=True, include_bms=True)
    for rope, kv_pairs in (
        (True, (("i4m:bf16", "_kvi4m"), ("i4m:i8", "_kvi4m_i8"))),
        (False, (("i4m", "_kvi4m"),)),
    ):
        nope = "" if rope else "_nope"
        for kv_cache, tag in kv_pairs:
            for cap, mode in ((decode_rows, "decode"), (prefill_rows, "prefill")):
                items[f"{prefix}_rank_pack{nope}{tag}_m{cap}"] = (
                    cap,
                    partial(compile_rank_pack_aot, g, rope=rope, max_rows=cap, kv_cache=kv_cache),
                )
                items[f"{prefix}_sparse_mla{nope}_{mode}{tag}_m{cap}"] = (
                    cap,
                    partial(
                        compile_sparse_mla_aot,
                        g,
                        rope=rope,
                        route=mode,
                        max_rows=cap,
                        kv_cache=kv_cache,
                        **({"sm_count": sm_count} if sm_count is not None and mode == "decode" else {}),
                    ),
                )
            items[f"{prefix}_rank_pack{nope}{tag}_m{decode_rows}_live"] = (
                decode_rows,
                partial(
                    compile_rank_pack_aot, g, rope=rope, max_rows=decode_rows, kv_cache=kv_cache, live_rows=True
                ),
            )
            items[f"{prefix}_sparse_mla{nope}_decode{tag}_m{decode_rows}_live"] = (
                decode_rows,
                partial(
                    compile_sparse_mla_aot,
                    g,
                    rope=rope,
                    route="decode",
                    max_rows=decode_rows,
                    kv_cache=kv_cache,
                    live_rows=True,
                    **({"sm_count": sm_count} if sm_count is not None else {}),
                ),
            )
            items[f"{prefix}_paged_staging_gather_kv{nope}{tag}"] = (
                prefill_rows,
                partial(
                    compile_mla_paged_staging_gather_aot,
                    kv_cache=kv_cache,
                    rope_dim=64 if rope else 0,
                    page_rows=g.page_rows,
                ),
            )
    return items
