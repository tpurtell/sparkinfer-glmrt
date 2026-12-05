"""Kimi K3.1 NoPE DSA seams over the shared GLM producer and selector.

The native indexer operands remain BF16. Index queries and cache keys use
E4M3 with power-of-two scales, not GLM's unrounded amax/448 scales. Cache
pages retain the shared 8448-byte ABI (8192 key bytes, 64 FP32 scale slots).
This is the non-MX ABI in vLLM 4414f472fb1dd5722b6468c2057943a8c45f83dc:
models/kimi_k3/nvidia/dsa.py:180-182 and ops/dsa_indexer.py:24-26,68,72-79,199-205.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
import torch

from b12x._lib.intrinsics import (
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    pow2_ceil_ue8m0,
)
from ._common import Operand, Scalar, compile_program
from ._fp8_weights import projection
from ._glm_kernels import (
    FP8_MAX,
    GlmIndexPost,
    _bf16,
    _fp8_scale,
    _rsqrt,
    _source_index,
    _warp_max,
    _warp_sum,
    glm_projection,
)
from ._live_rows import exit_thread, load_live_rows, with_live_rows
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


class _KimiIndexPostLive(GlmIndexPost):
    """Live-row-bounded specialization of ``GlmIndexPost`` for Kimi K3.1."""

    def __init__(self, g: KimiDsaGeometry):
        super().__init__(
            heads=g.index_heads, eps=g.index_norm_eps,
            weight_scale=g.index_heads ** -0.5 * g.index_head_dim ** -0.5,
            page_rows=g.page_rows, rope=False, scale_format="ue8m0",
            query_amax_floor=1e-10, key_amax_floor=1e-4,
        )

    @cute.jit
    def _launch(self, iq: cute.Pointer, kw: cute.Pointer, positions: cute.Pointer,
                slots: cute.Pointer, cos_sin: cute.Pointer, k_weight: cute.Pointer,
                k_bias: cute.Pointer, q_fp8: cute.Pointer, head_weights: cute.Pointer,
                cache: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer):
        m = Int64(rows)
        h = self.heads
        self.live_kernel(
            cute.make_tensor(iq, cute.make_layout((m, h, 128), stride=(h * 128, 128, 1))),
            cute.make_tensor(kw, cute.make_layout((m, 128 + h), stride=(128 + h, 1))),
            cute.make_tensor(positions, cute.make_layout((m,))),
            cute.make_tensor(slots, cute.make_layout((m,))),
            cos_sin,
            cute.make_tensor(k_weight, cute.make_layout((128,))),
            cute.make_tensor(k_bias, cute.make_layout((128,))),
            q_fp8,
            cute.make_tensor(head_weights, cute.make_layout((m, h), stride=(h, 1))),
            cache,
            rows,
            live_rows_ptr,
        ).launch(grid=(rows, h + 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, iq: cute.Pointer, kw: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, cos_sin: cute.Pointer, k_weight: cute.Pointer,
                 k_bias: cute.Pointer, q_fp8: cute.Pointer, head_weights: cute.Pointer,
                 cache: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self._launch(iq, kw, positions, slots, cos_sin, k_weight, k_bias, q_fp8,
                     head_weights, cache, rows, stream, live_rows_ptr)

    @cute.kernel
    def live_kernel(self, iq: cute.Tensor, kw: cute.Tensor, positions: cute.Tensor,
                    slots: cute.Tensor, cos_sin: cute.Pointer, k_weight: cute.Tensor,
                    k_bias: cute.Tensor, q_fp8: cute.Pointer, head_weights: cute.Tensor,
                    cache: cute.Pointer, rows: Int32, live_rows_ptr: cute.Pointer):
        token_i32 = Int32(cute.arch.block_idx()[0])
        if token_i32 >= load_live_rows(rows, live_rows_ptr):
            exit_thread()
        token = Int64(token_i32)
        head = Int32(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])
        position = Int64(positions[token])
        cs = cute.make_ptr(Float32, Int64(cos_sin.toint()) + position * Int64(64 * 4),
                           cute.AddressSpace.gmem, assumed_align=4)
        out = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        if head < Int32(self.heads):
            h64 = Int64(head)
            src = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
            for e in cutlass.range_constexpr(8):
                src[e] = Float32(iq[token, h64, Int64(_source_index(lane, e, self.rope))])
            self._rotate(lane, src, cs, out)
            local = fmax_f32(fmax_f32(fabs_f32(out[0]), fabs_f32(out[1])),
                             fmax_f32(fabs_f32(out[2]), fabs_f32(out[3])))
            if cutlass.const_expr(self.scale_format == "ue8m0"):
                amax = fmax_f32(_warp_max(local), Float32(self.query_amax_floor))
                scale, _ = pow2_ceil_ue8m0(div_rn_f32(amax, Float32(FP8_MAX)))
            else:
                scale = _fp8_scale(_warp_max(local))
            packed = cvt_f32x4_to_e4m3x4(div_rn_f32(out[0], scale), div_rn_f32(out[1], scale),
                                         div_rn_f32(out[2], scale), div_rn_f32(out[3], scale))
            words = cute.make_ptr(
                Uint32, Int64(q_fp8.toint()) + (token * Int64(self.heads) + h64) * Int64(128)
                + Int64(4) * Int64(lane), cute.AddressSpace.gmem, assumed_align=4)
            words[0] = packed
            if lane == Int32(0):
                raw = Float32(kw[token, Int64(128) + h64])
                head_weights[token, h64] = raw * Float32(self.weight_scale) * scale
        else:
            raw = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
            total = Float32(0.0)
            for e in cutlass.range_constexpr(4):
                raw[e] = Float32(kw[token, Int64(4) * Int64(lane) + Int64(e)])
                total = total + raw[e]
            mean = _warp_sum(total) / Float32(128.0)
            var = Float32(0.0)
            for e in cutlass.range_constexpr(4):
                diff = raw[e] - mean
                var = var + diff * diff
            rstd = _rsqrt(_warp_sum(var) / Float32(128.0) + Float32(self.eps))

            src = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
            for e in cutlass.range_constexpr(8):
                dk = _source_index(lane, e, self.rope)
                xk = Float32(kw[token, Int64(dk)])
                src[e] = _bf16((xk - mean) * rstd * Float32(k_weight[dk]) + Float32(k_bias[dk]))
            self._rotate(lane, src, cs, out)
            local = fmax_f32(fmax_f32(fabs_f32(out[0]), fabs_f32(out[1])),
                             fmax_f32(fabs_f32(out[2]), fabs_f32(out[3])))
            if cutlass.const_expr(self.scale_format == "ue8m0"):
                amax = fmax_f32(_warp_max(local), Float32(self.key_amax_floor))
                scale, _ = pow2_ceil_ue8m0(div_rn_f32(amax, Float32(FP8_MAX)))
            else:
                scale = _fp8_scale(_warp_max(local))
            slot = Int64(slots[token])
            if slot >= Int64(0):
                page = slot // Int64(self.page_rows)
                row = slot - page * Int64(self.page_rows)
                page_base = Int64(cache.toint()) + page * Int64(self.page_bytes)
                packed = cvt_f32x4_to_e4m3x4(div_rn_f32(out[0], scale), div_rn_f32(out[1], scale),
                                             div_rn_f32(out[2], scale), div_rn_f32(out[3], scale))
                words = cute.make_ptr(Uint32, page_base + row * Int64(128) + Int64(4) * Int64(lane),
                                      cute.AddressSpace.gmem, assumed_align=4)
                words[0] = packed
                if lane == Int32(0):
                    scale_ptr = cute.make_ptr(Float32, page_base + Int64(self.page_rows * 128) + row * Int64(4),
                                              cute.AddressSpace.gmem, assumed_align=4)
                    scale_ptr[0] = scale


def compile_kimi_index_post_aot(g=KimiDsaGeometry(), *, max_rows=64, live_rows: bool = False):
    """Projected BF16 iq/kw -> E4M3 queries, folded weights, paged keys/scales.

    kw is the contiguous concatenation [wk(x), weights_proj(x)]. Slots are
    physical cache rows; -1 suppresses a key write. NoPE ignores cos_sin.
    """
    if not 1 <= int(max_rows) <= 4096:
        raise ValueError("indexer row capacity must be in 1..4096")
    launch = _KimiIndexPostLive(g) if live_rows else _post(g)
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
        self.post = _KimiIndexPostLive(g)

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
                          head_weights, index_cache, rows, stream, live_rows_ptr)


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


def compile_kimi_sparse_mla_partial_aot(g=None, *, max_rows=64, head_begin=0, row_chunk_size=None,
                                        live_rows: bool = False):
    """Parity-local selected-token MLA partial with base2 LSE for peer combine.

    Global index selection and shared candidate parity compaction precede this
    stage. Indices are local physical token slots; lengths may be zero. Query
    rows retain the h96 stride, while each output contains one h48 range.
    """
    from .kimi_mla import KimiMlaGeometry, _ContextPartial, _ContextPartialLive

    g = g or KimiMlaGeometry(name="kimi_k31_mla", norm_eps=1e-5)
    if type(g) is not KimiMlaGeometry or g.heads != 96 or head_begin not in (0, 48):
        raise ValueError("Kimi sparse Context partial requires an aligned h48 range of h96")
    if not 1 <= int(max_rows) <= 4096:
        raise ValueError("sparse MLA row capacity must be in 1..4096")
    chunk = None if row_chunk_size is None else int(row_chunk_size)
    if chunk is not None and not 1 <= chunk <= 4096:
        raise ValueError("sparse MLA row chunk size must be in 1..4096")
    if chunk is None:
        launch = _ContextPartial(g, int(max_rows), 2048, head_begin, 48, 16, page_size=1,
                                 live_rows=live_rows)
    else:
        from .kimi_mla import _SparsePartialChunks
        launch = _SparsePartialChunks(g, int(max_rows), chunk, head_begin, live_rows=live_rows)
    operands = with_live_rows((
        Operand("query", torch.bfloat16, "[rows,96,576]"),
        Operand("kv_cache", torch.uint8, f"[pool_tokens,{g.record_bytes}]"),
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
             + (("live_rows",) if live_rows else ())),
        geometry={**vars(g), "max_rows": int(max_rows), "topk": 2048,
                  "head_begin": head_begin, "head_count": 48, "num_splits": 16,
                  "page_size": 1, "lse_base": 2, "record_bytes": g.record_bytes,
                  **({} if chunk is None else {"row_chunk_size": min(int(max_rows), chunk)}),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": launch.scratch_bytes}, doc=compile_kimi_sparse_mla_partial_aot.__doc__)


def compile_kimi_sparse_mla_aot(g=None, *, max_rows=64, row_chunk_size=None, live_rows: bool = False):
    """Selected-token MLA using the existing Kimi BF16 attention pipeline.

    Each query is one request. Its table contains physical token slots, so
    page_size=1 changes only gather addressing; no global gather/repack occurs.
    lengths count the valid leading indices (1..2048). They are already causal.
    The ordinary Kimi UV/sigmoid gate/output stage consumes out unchanged.
    """
    from .kimi_mla import KimiMlaGeometry, _Attention, _AttentionLive

    g = g or KimiMlaGeometry(name="kimi_k31_mla", norm_eps=1e-5)
    if not 1 <= int(max_rows) <= 4096:
        raise ValueError("sparse MLA row capacity must be in 1..4096")
    chunk = None if row_chunk_size is None else int(row_chunk_size)
    if chunk is not None and not 1 <= chunk <= 4096:
        raise ValueError("sparse MLA row chunk size must be in 1..4096")
    if chunk is None:
        launch = _Attention(g, int(max_rows), 2048, "decode", page_size=1, live_rows=live_rows)
    else:
        from .kimi_mla import _SparseAttentionChunks
        launch = _SparseAttentionChunks(g, int(max_rows), chunk, live_rows=live_rows)
    operands = with_live_rows((
        Operand("query", torch.bfloat16, f"[rows,{g.heads},576]"),
        Operand("kv_cache", torch.uint8, f"[pool_tokens,{g.record_bytes}]"),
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
             + (("live_rows",) if live_rows else ())),
        geometry={**vars(g), **launch.layout, "max_rows": int(max_rows), "topk": 2048,
                  "page_size": 1, "lse_base": "e",
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: launch.layout["scratch_bytes"]},
        doc=compile_kimi_sparse_mla_aot.__doc__)
