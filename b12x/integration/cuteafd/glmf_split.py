"""GLM Flash projection seams over the existing fused operators.

Only packing is new: recurrence, rank norm/cache, UK/UV and clamped SwiGLU
are the very same primitives as glmf.py. Projected rows stay BF16.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from ._common import GLM53_FLASH, GLMFGeometry, Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .glmf import (_MlaProducer, _GlmfOutput, _GlmfFfn, _check_rows, _align, _ptr,
                   TAIL_BYTES, REPLAY_ROWS, GlmfIndexPostRows, GlmfPoolKeysTail,
                   GlmfIndexPost, GlmfPoolKeys)
from .kimi_split import compile_kda_core_aot, compile_projected_kda_core_aot
from .glm_attention import compile_glm_attention_stage_aot
from .mla_bms import (
    mla_bms_writer_geometry,
    mla_bms_writer_operands,
    mla_bms_writer_scalars,
    validate_mla_bms_writer_scalars,
)


class _Join:
    def __init__(self, left, right):
        self.left, self.right = left, right

    @cute.jit
    def __call__(self, left: cute.Pointer, right: cute.Pointer, output: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(left, right, output).launch(
                grid=((self.left + self.right + 255) // 256, rows, 1),
                block=(256, 1, 1), stream=stream)
        else:
            self.kernel(left, right, output, rows, live_rows_ptr).launch(
                grid=((self.left + self.right + 255) // 256, rows, 1),
                block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, left: cute.Pointer, right: cute.Pointer, output: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        col = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        row_i32 = Int32(cute.arch.block_idx()[1])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row_i32 >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(row_i32)
        if col < Int64(self.left + self.right):
            value = BFloat16(0)
            if col < Int64(self.left):
                value = left[row * Int64(self.left) + col]
            else:
                value = right[row * Int64(self.right) + col - Int64(self.left)]
            output[row * Int64(self.left + self.right) + col] = value


class _RankNorm:
    def __init__(self, g, max_rows, kv_cache: str = "fp8"):
        self.pack = _Join(g.q_lora_rank, g.kv_lora_rank)
        self.norm = _MlaProducer(g, max_rows=max_rows, kv_cache=kv_cache).pack

    @cute.jit
    def _launch(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                kv_cache: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None,
                staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None,
                staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None):
        packed = cute.recast_ptr(scratch, dtype=BFloat16)
        self.pack(q_a, kv_a, packed, rows, stream, live_rows_ptr=live_rows_ptr)
        self.norm(packed, q_a_norm, kv_a_norm, kv_slots, kv_slots,
                  _ptr(Float32, Int64(kv_slots.toint()), 4), q_resid, kv_cache, rows, stream,
                  live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
                  launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                  launch_rows_stride=launch_rows_stride)

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                 kv_cache: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        self._launch(q_a, kv_a, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, scratch,
                     rows, stream, live_rows_ptr=live_rows_ptr)


class _RankNormLive:
    def __init__(self, inner: _RankNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                 kv_cache: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner(q_a, kv_a, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, scratch,
                   rows, stream, live_rows_ptr=live_rows_ptr)


class _RankNormBms:
    def __init__(self, inner: _RankNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                 kv_cache: cute.Pointer, scratch: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner._launch(q_a, kv_a, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, scratch,
                           rows, stream, staging=staging, staging_slots=staging_slots,
                           launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                           launch_rows_stride=launch_rows_stride)


class _RankNormBmsLive:
    def __init__(self, inner: _RankNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_a_norm: cute.Pointer,
                 kv_a_norm: cute.Pointer, kv_slots: cute.Pointer, q_resid: cute.Pointer,
                 kv_cache: cute.Pointer, scratch: cute.Pointer, staging: cute.Pointer,
                 staging_slots: cute.Pointer, launch_rows: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(q_a, kv_a, q_a_norm, kv_a_norm, kv_slots, q_resid, kv_cache, scratch,
                           rows, stream, live_rows_ptr=live_rows_ptr, staging=staging,
                           staging_slots=staging_slots, launch_rows=launch_rows,
                           staging_slot_stride=staging_slot_stride,
                           launch_rows_stride=launch_rows_stride)


class _StageBatchedLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, a: cute.Pointer, w: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner(a, w, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _SwiGLU:
    def __init__(self, g, inter, max_rows):
        self.join = _Join(inter, inter)
        self.activation = _GlmfFfn(g, inter, False, max_rows).swiglu

    @cute.jit
    def __call__(self, gate: cute.Pointer, up: cute.Pointer, hidden: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        packed = cute.recast_ptr(scratch, dtype=BFloat16)
        self.join(gate, up, packed, rows, stream, live_rows_ptr=live_rows_ptr)
        self.activation(packed, hidden, rows, stream, live_rows_ptr=live_rows_ptr)


class _SwiGLULive:
    def __init__(self, inner: _SwiGLU):
        self.inner = inner

    @cute.jit
    def __call__(self, gate: cute.Pointer, up: cute.Pointer, hidden: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner(gate, up, hidden, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_glmf_stage_aot(g=GLM53_FLASH, *, stage, max_rows=64, inter=2048, kv_cache: str = "fp8",
                           live_rows: bool = False):
    """Projection-free stages, keeping the fused Flash geometry and numerics.

    For ``stage="rank_norm"`` with ``kv_cache="i4m"`` (NoPE BMS), appends Option (a)
    ``staging``, ``staging_slots``, and ``launch_rows`` operands (before ``live_rows_ptr``
    when ``live_rows=True``) and ``staging_slot_stride`` / ``launch_rows_stride`` scalars.

    Precondition (Review #1152 I1): within one launch, all rows sharing a non-negative
    ``staging_slots[row] == s`` must map to the same 64-token physical page
    (``kv_slots[row] // 64``). Split any page-crossing chunk at the 64-token boundary and seal
    page ``N`` before reusing slot ``s`` for page ``N + 1``.
    """
    if not isinstance(g, GLMFGeometry):
        raise ValueError("GLM Flash stages require GLMFGeometry")
    max_rows = _check_rows(max_rows)
    if kv_cache != "fp8" and stage != "rank_norm":
        raise ValueError("kv_cache applies only to stage='rank_norm'")
    scratch = {}
    kv_extra = {}
    scalars = (Scalar("rows"),)
    validate_scalars = None
    key = (g, stage, max_rows, inter)
    if stage == "rank_norm":
        launch = _RankNorm(g, max_rows, kv_cache=kv_cache)
        is_bms = launch.norm.is_bms
        kv_page_bytes = (
            g.kv_page_bytes
            if kv_cache == "fp8"
            else launch.norm.page_stride_bytes
        )
        if kv_cache != "fp8":
            kv_extra = {"kv_cache": launch.norm.kv_cache, "record_bytes": launch.norm.record_bytes}
            key = key + (("kv_cache", launch.norm.kv_cache),)
        if is_bms:
            kv_extra.update(mla_bms_writer_geometry(launch.norm.kv_layout, launch.norm.page_layout))
            key = key + ("bms_sealkv_i4_v2_launch_rows",)
            scalars = scalars + mla_bms_writer_scalars()
            validate_scalars = validate_mla_bms_writer_scalars
        operands = (
            Operand("q_a", torch.bfloat16, f"[rows,{g.q_lora_rank}]"),
            Operand("kv_a", torch.bfloat16, f"[rows,{g.kv_lora_rank}]"),
            Operand("q_a_norm", torch.bfloat16, f"[{g.q_lora_rank}]"),
            Operand("kv_a_norm", torch.bfloat16, f"[{g.kv_lora_rank}]"),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("q_resid", torch.bfloat16, f"[rows,{g.q_lora_rank}]", "out"),
            Operand("kv_cache", torch.uint8, f"[pages,{kv_page_bytes}]", "inout"),
            Operand("scratch", torch.uint8, "[rank_norm_scratch]", "scratch"),
            *(mla_bms_writer_operands() if is_bms else ()))
        if live_rows:
            operands = with_live_rows(operands, True)
            launch = _RankNormBmsLive(launch) if is_bms else _RankNormLive(launch)
        elif is_bms:
            launch = _RankNormBms(launch)
        scratch = {"scratch": lambda rows: _align(rows * g.qkv_a_width * 2)}
    elif stage in ("absorb", "values"):
        absorb = stage == "absorb"
        launch = (_MlaProducer(g, max_rows=max_rows).absorb if absorb else
                  _GlmfOutput(g, False, max_rows).uv)
        operands = (
            Operand("a", torch.bfloat16, f"[rows,{g.heads},{g.qk_head_dim if absorb else g.kv_lora_rank}]"),
            Operand("w", torch.bfloat16, f"[{g.heads},{g.kv_lora_rank},{g.qk_nope_dim}]" if absorb
                    else f"[{g.heads},{g.v_head_dim},{g.kv_lora_rank}]"),
            Operand("out", torch.bfloat16, f"[rows,{g.heads},{g.latent_dim if absorb else g.v_head_dim}]", "out"))
        if live_rows:
            operands = with_live_rows(operands, True)
            launch = _StageBatchedLive(launch)
    elif stage == "swiglu":
        if type(inter) is not int or inter <= 0:
            raise ValueError("positive intermediate width required")
        launch = _SwiGLU(g, inter, max_rows)
        operands = (
            Operand("gate", torch.bfloat16, f"[rows,{inter}]"),
            Operand("up", torch.bfloat16, f"[rows,{inter}]"),
            Operand("hidden", torch.bfloat16, f"[rows,{inter}]", "out"),
            Operand("scratch", torch.uint8, "[swiglu_scratch]", "scratch"))
        if live_rows:
            operands = with_live_rows(operands, True)
            launch = _SwiGLULive(launch)
        scratch = {"scratch": lambda rows: _align(rows * inter * 4)}
    else:
        raise ValueError("unknown GLM Flash stage")
    if live_rows:
        key = key + (("live_rows",),)
    return compile_program(launch, name="glmf_stage_" + stage, operands=operands,
        scalars=scalars, key=key, scratch=scratch,
        geometry={**vars(g), "stage": stage, "max_rows": max_rows, "inter": inter, **kv_extra,
                  **({"live_rows": True} if live_rows else {})},
        validate_scalars=validate_scalars)


class _ProjectedIndexKeys:
    def __init__(self, g):
        self.post = GlmfIndexPost(heads=g.index_heads, eps=g.index_norm_eps,
            weight_scale=float(g.index_heads) ** -0.5 * 128.0 ** -0.5)
        self.pool = GlmfPoolKeys(kpool=g.index_kpool, page_rows=g.page_rows)

    @cute.jit
    def __call__(self, iq: cute.Pointer, kw: cute.Pointer, slots: cute.Pointer,
                 pool_slots: cute.Pointer, k_norm_w: cute.Pointer, k_norm_b: cute.Pointer,
                 ape: cute.Pointer, token_keys: cute.Pointer, index_cache: cute.Pointer,
                 q_fp8: cute.Pointer, head_weights: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.post(iq, kw, slots, k_norm_w, k_norm_b, q_fp8, head_weights, token_keys, rows, stream)
        self.pool(slots, pool_slots, ape, token_keys, index_cache, rows, stream)


class _ProjectedIndexKeysLive:
    def __init__(self, inner: _ProjectedIndexKeys):
        self.inner = inner

    @cute.jit
    def __call__(self, iq: cute.Pointer, kw: cute.Pointer, slots: cute.Pointer,
                 pool_slots: cute.Pointer, k_norm_w: cute.Pointer, k_norm_b: cute.Pointer,
                 ape: cute.Pointer, token_keys: cute.Pointer, index_cache: cute.Pointer,
                 q_fp8: cute.Pointer, head_weights: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.post(iq, kw, slots, k_norm_w, k_norm_b, q_fp8, head_weights, token_keys,
                        rows, stream, live_rows_ptr=live_rows_ptr)
        self.inner.pool(slots, pool_slots, ape, token_keys, index_cache,
                        rows, stream, live_rows_ptr=live_rows_ptr)


def compile_glmf_projected_index_keys_aot(g=GLM53_FLASH, *, max_rows=64, live_rows: bool = False):
    """Original token-key scatter and pooling over native-projected BF16 rows.

    Slots address token-key rows; nonnegative pool slots complete four contiguous
    token-key records ending at slots[row]. Negative token/pool slots skip writes.
    Native projection and BF16 narrowing precede this allocation-free post-stage.
    """
    if not isinstance(g, GLMFGeometry):
        raise ValueError("GLM Flash projected index requires GLMFGeometry")
    max_rows = _check_rows(max_rows)
    operands = (
        Operand("iq", torch.bfloat16, f"[rows,{g.index_heads},128]"),
        Operand("kw", torch.bfloat16, f"[rows,{256 + g.index_heads}]"),
        Operand("slots", torch.int64, "[rows]", align=8),
        Operand("pool_slots", torch.int64, "[rows]", align=8),
        Operand("k_norm_w", torch.bfloat16, "[128]"),
        Operand("k_norm_b", torch.bfloat16, "[128]"),
        Operand("ape", torch.bfloat16, f"[{g.index_kpool},128]"),
        Operand("token_keys", torch.bfloat16, "[record_slots,256]", "inout"),
        Operand("index_cache", torch.uint8, "[pool_pages,8448]", "inout"),
        Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{g.index_heads},128]", "out"),
        Operand("head_weights", torch.float32, f"[rows,{g.index_heads}]", "out"))
    inner = _ProjectedIndexKeys(g)
    if live_rows:
        operands = with_live_rows(operands, True)
    launch = _ProjectedIndexKeysLive(inner) if live_rows else inner
    return compile_program(launch, name="glmf_projected_index_keys",
        operands=operands, scalars=(Scalar("rows"),),
        key=(g, max_rows) + (("live_rows",) if live_rows else ()),
        geometry={**vars(g), "max_rows": max_rows, "projected_inputs": True,
                  "token_key_row_bytes": 512, **({"live_rows": True} if live_rows else {})})


class _ProjectedIndexCompact:
    def __init__(self, g, max_rows):
        self.post = GlmfIndexPostRows(heads=g.index_heads, eps=g.index_norm_eps,
            weight_scale=float(g.index_heads) ** -0.5 * 128.0 ** -0.5)
        self.pool = GlmfPoolKeysTail(kpool=g.index_kpool, page_rows=g.page_rows, max_rows=max_rows)

    @cute.jit
    def __call__(self, iq: cute.Pointer, kw: cute.Pointer, pool_slots: cute.Pointer,
                 positions: cute.Pointer, kda_slots: cute.Pointer, seq_first: cute.Pointer,
                 k_norm_w: cute.Pointer, k_norm_b: cute.Pointer, ape: cute.Pointer,
                 tails: cute.Pointer, replay: cute.Pointer, index_cache: cute.Pointer,
                 q_fp8: cute.Pointer, head_weights: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        keys = cute.recast_ptr(scratch, dtype=BFloat16)
        self.post(iq, kw, k_norm_w, k_norm_b, q_fp8, head_weights, keys, replay, spec, rows, stream,
                  live_rows_ptr=live_rows_ptr)
        self.pool(pool_slots, positions, kda_slots, seq_first, ape, keys, replay, tails,
                  index_cache, spec, rows, stream, live_rows_ptr=live_rows_ptr)


class _ProjectedIndexCompactLive:
    def __init__(self, inner: _ProjectedIndexCompact):
        self.inner = inner

    @cute.jit
    def __call__(self, iq: cute.Pointer, kw: cute.Pointer, pool_slots: cute.Pointer,
                 positions: cute.Pointer, kda_slots: cute.Pointer, seq_first: cute.Pointer,
                 k_norm_w: cute.Pointer, k_norm_b: cute.Pointer, ape: cute.Pointer,
                 tails: cute.Pointer, replay: cute.Pointer, index_cache: cute.Pointer,
                 q_fp8: cute.Pointer, head_weights: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, spec: Int32, stream: cuda.CUstream):
        self.inner(iq, kw, pool_slots, positions, kda_slots, seq_first, k_norm_w, k_norm_b, ape,
                   tails, replay, index_cache, q_fp8, head_weights, scratch, rows, spec, stream,
                   live_rows_ptr=live_rows_ptr)


def compile_glmf_projected_index_c_aot(g=GLM53_FLASH, *, max_rows=64, verify_rows=None,
                                       live_rows: bool = False):
    """Compact index post-stage over projected BF16 iq and key | head-weight | gate rows.

    Native projections and their final BF16 narrowing precede this stage. Query quantization,
    normalization, pool tails and speculative replay are the original compact producer's.
    """
    if not isinstance(g, GLMFGeometry):
        raise ValueError("GLM Flash projected index requires GLMFGeometry")
    max_rows = _check_rows(max_rows)
    replay_rows = REPLAY_ROWS if verify_rows is None else verify_rows
    if type(replay_rows) is not int or replay_rows <= 0:
        raise ValueError("positive integer verify_rows required")
    operands = (
        Operand("iq", torch.bfloat16, f"[rows,{g.index_heads},128]"),
        Operand("kw", torch.bfloat16, f"[rows,{256 + g.index_heads}]"),
        Operand("pool_slots", torch.int64, "[rows]", align=8),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("kda_slots", torch.int32, "[rows]", align=4),
        Operand("seq_first", torch.int32, "[rows]", align=4),
        Operand("k_norm_w", torch.bfloat16, "[128]"),
        Operand("k_norm_b", torch.bfloat16, "[128]"),
        Operand("ape", torch.bfloat16, f"[{g.index_kpool},128]"),
        Operand("tails", torch.uint8, f"[slots,{TAIL_BYTES}]", "inout"),
        Operand("replay", torch.bfloat16, f"[{replay_rows},256]", "out"),
        Operand("index_cache", torch.uint8, "[pool_pages,8448]", "inout"),
        Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{g.index_heads},128]", "out"),
        Operand("head_weights", torch.float32, f"[rows,{g.index_heads}]", "out"),
        Operand("scratch", torch.uint8, "[index_keys_scratch]", "scratch"))
    inner = _ProjectedIndexCompact(g, max_rows)
    if live_rows:
        operands = with_live_rows(operands, True)
    launch = _ProjectedIndexCompactLive(inner) if live_rows else inner
    return compile_program(launch, name="glmf_projected_index_c",
        operands=operands, scalars=(Scalar("rows"), Scalar("spec")),
        key=(g, max_rows, replay_rows) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: _align(max(int(rows), 1) * 512)},
        geometry={**vars(g), "max_rows": max_rows, "replay_rows": replay_rows,
                  "tail_bytes": TAIL_BYTES, "projected_inputs": True,
                  **({"live_rows": True} if live_rows else {})})


def compile_glmf_kda_core_aot(g=GLM53_FLASH, *, max_rows=64, decode=True,
                               state_dtype="float32", state_rounding="window",
                               live_rows: bool = False):
    """q/k/v are projected; f_a/g_a/b and f_b/g_b remain the original low-rank gates.

    The shared core's gate input is unused for this low-rank geometry; callers
    bind any live BF16 buffer there. Do not substitute KDAGeometry: Flash's
    recurrent beta is rounded through BF16 before the recurrence.
    """
    if not isinstance(g, GLMFGeometry):
        raise ValueError("GLM Flash KDA requires its low-rank GLMFGeometry")
    return compile_kda_core_aot(g, max_rows=max_rows, decode=decode,
        state_dtype=state_dtype, state_rounding=state_rounding,
        **({"live_rows": True} if live_rows else {}))


def compile_glmf_kda_core_projected_aot(g=GLM53_FLASH, *, max_rows=64, decode=True,
                                        state_dtype="float32", state_rounding="window",
                                        live_rows: bool = False):
    """``compile_glmf_kda_core_aot`` over in-projection rows the caller writes into ``scratch``
    (``[rows, kda_in_width]`` at its base: q, k, v and the original f_a/g_a/b rows), so an engine
    whose projections are not BF16 GEMMs (KX7 exact packs) runs only the KDA body."""
    if not isinstance(g, GLMFGeometry):
        raise ValueError("GLM Flash KDA requires its low-rank GLMFGeometry")
    return compile_kda_core_aot(g, max_rows=max_rows, decode=decode,
        state_dtype=state_dtype, state_rounding=state_rounding, projected=True,
        **({"live_rows": True} if live_rows else {}))


def compile_glmf_projected_kda_aot(g=GLM53_FLASH, *, max_rows=64, decode=True,
                                   state_dtype="float32", state_rounding="window",
                                   live_rows: bool = False):
    """Native-weight caller supplies q/k/v, f_b, g_b and raw beta BF16 rows."""
    if not isinstance(g, GLMFGeometry):
        raise ValueError("GLM Flash KDA requires its low-rank GLMFGeometry")
    return compile_projected_kda_core_aot(g, max_rows=max_rows, decode=decode,
        state_dtype=state_dtype, state_rounding=state_rounding,
        **({"live_rows": True} if live_rows else {}))


def compile_glmf_fp8_stage_aot(g=GLM53_FLASH, *, stage, max_rows=64, mode="decode",
                               query_row=None, live_rows: bool = False):
    """Reuse GLM's native FP8 UK/UV primitive with Flash's own NoPE geometry."""
    if not isinstance(g, GLMFGeometry):
        raise ValueError("GLM Flash FP8 stages require GLMFGeometry")
    if stage not in ("absorb", "values"):
        raise ValueError("GLM Flash FP8 stage must be absorb or values")
    if mode not in ("decode", "prefill"):
        raise ValueError("GLM Flash FP8 mode must be decode or prefill")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for decode FP8 stages")
    return compile_glm_attention_stage_aot(g, stage=stage, max_rows=max_rows,
        fp8_only=mode, query_row=query_row,
        **({"live_rows": True} if live_rows else {}))


class _Fp8Linear:
    """The fused Flash projection itself, without its surrounding stages."""
    def __init__(self, n, k, max_rows, decode):
        from .glmf import _w8
        self.projection = _w8(n, k, None if decode else max_rows)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, scales: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 fp8_rows: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        self.projection(x, weight, scales, out, rows, fp8_rows,
                        Int64(scratch.toint()), stream, live_rows_ptr=live_rows_ptr)


class _Fp8LinearLive:
    def __init__(self, inner: _Fp8Linear):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, scales: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.inner(x, weight, scales, out, scratch, rows, fp8_rows, stream,
                   live_rows_ptr=live_rows_ptr)


def compile_glmf_fp8_linear_aot(*, input_features, output_features, max_rows=64, decode=True,
                                live_rows: bool = False):
    """Existing Fp8Projection over native row-major E4M3 and F32 128x128 scales.

    fp8_rows has the fused operator's exact semantics: decode GEMV crossover,
    or the prefill W8A8 flag. No new arithmetic or weight transformation.
    """
    if live_rows and not decode:
        raise ValueError("live_rows is supported only for decode glmf_fp8_linear programs")
    max_rows = _check_rows(max_rows)
    k, n = input_features, output_features
    if any(type(v) is not int or v <= 0 or v % 128 for v in (k, n)):
        raise ValueError("Flash block-FP8 projection requires positive H128 geometry")
    launch = _Fp8Linear(n, k, max_rows, decode)
    operands = (
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("weight", torch.uint8, f"[{n},{k}]"),
        Operand("scales", torch.float32, f"[{n//128},{k//128}]"),
        Operand("out", torch.bfloat16, f"[rows,{n}]", "out"),
        Operand("scratch", torch.uint8, "[projection_scratch]", "scratch"))
    if live_rows:
        operands = with_live_rows(operands, True)
    program_launch = _Fp8LinearLive(launch) if live_rows else launch
    return compile_program(program_launch, name="glmf_fp8_linear", operands=operands,
        scalars=(Scalar("rows"), Scalar("fp8_rows")),
        key=(k, n, max_rows, decode, launch.projection.key()) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: max(256, launch.projection.prefill_scratch_bytes(rows))},
        geometry=dict(input_features=k, output_features=n, max_rows=max_rows, decode=decode,
                      scale_block=128, storage="row_major_e4m3",
                      **({"live_rows": True} if live_rows else {})))
