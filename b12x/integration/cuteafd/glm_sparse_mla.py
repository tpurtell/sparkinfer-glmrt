"""Native AOT GLM 5.x sparse MLA over FP8 656-byte latent records.

``compile_glm_sparse_mla_aot(g, route=..., max_rows=R)`` is the b12x
``attention.sparse_mla`` GLM_NSA path (``ModelType.GLM_NSA``, FP8 records
with inline FP32 group scales, 64 records per page): the absorbed 576-wide
query attends the selected latent records,
``out = softmax(q . k * 256^-0.5) . v`` with ``k`` the dequantized 576-wide
record and ``v`` its 512 latent dims; no sink. BF16 output, the 512-wide
latent per head (``glm_o`` applies W_UV).

Routes (both take the live row count as a launch scalar):

``route="decode"``  split-KV decode kernel (normalized BF16 partials + LSE)
    then the split merge. Numerical recipes use the wave-balanced planner
    at hints 1, 8 and ``plan_capacity_rows`` (default ``max_rows``). The
    program branches on immutable startup ``plan_rows``, never live ``rows``.
    ``full_launch_splits`` (opt-in) plans the buckets whose unsplit launch
    already exceeds the planner's waves; see ``decode_buckets``. A set
    ``B12X_MLA_SM120_NUM_SPLITS`` pins every bucket's split count and so
    overrides it.
``route="prefill"`` the single-pass multi-head-group (MG) kernel; scratch
    holds the base-2 LSE. ``precision="fp8"`` (default): FP8 QK and PV, one
    CTA per (row, 32-head group). ``precision="bf16"``: BF16 Q, exact K with
    its inline FP32 group scale applied to the FP32 partial, BF16 V and P,
    FP32 accumulate, one CTA per (row, 16-head group); same records and ABI.

Masked slots (``-1``, or past a row's length) stage record slot 0, page 0's
first record, and are weighted by zero. By default, ``zero_masked_v`` zeroes
their staged V and inline FP32 scales first, as the UE8M0 kernels always do,
so whatever slot 0 holds (a NaN as E4M3 or FP32) cannot reach an output;
disabling it requires slot 0 to hold finite bytes.

ABI (``N`` = 64 heads, ``K`` = 2048 selected slots per row)::

    q         bf16 [rows,N,576]     in   glm_producer query
    kv_cache  u8   [pages,41984]    in   latent records (64 x 656 bytes per page)
    indices   i32  [rows,K]         in   physical slots page*64+row; -1 = masked
    lengths   i32  [rows]           in   valid leading entries of each indices row
    out       bf16 [rows,N,512]     out
    scratch   u8   sparse_mla_scratch_bytes(...)
    rows      int32
    plan_rows int32                 decode only, fixed before admission/capture

Scratch (size with ``rows = max_rows``):
    prefill: lse f32 [rows,N]
    decode:  normalized BF16 (or FP32) partials [rows,N,S,512] then
             (1024-aligned) lse f32 [rows,N,S]. Selected-recipe metadata charges
             its ``S`` at full execution capacity; the default ABI envelope
             holds every recipe at that capacity.
"""

from __future__ import annotations

import logging

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from b12x.attention._shared.cute.ops import LOG2_E

from ._common import GLM53, GLMFGeometry, GLMGeometry, Operand, Scalar, compile_program
from ._live_rows import with_live_rows

__all__ = ["compile_glm_sparse_mla_aot", "decode_buckets"]

_LOG = logging.getLogger(__name__)

_DV = 512
_CAND = 64
_ALIGN = 1024


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


def _qk(g) -> int:
    """Absorbed query / record width: 576 (GLM 5.x, RoPE) or 512 (GLM 5.3 Flash, no RoPE)."""
    return int(g.latent_dim)


def _topk(g) -> int:
    """Selected slots per row (GLM 5.3 Flash pads index_topk + its open tail pool to 2112)."""
    return int(getattr(g, "sparse_topk", g.index_topk))


def _kv_layout(g, kv_cache: str = "fp8"):
    from b12x.attention._shared.kv_int_quant import KV_BMS_SEAL_ROWS, parse_mla_kv_cache

    if isinstance(kv_cache, str) and "i4mr" in kv_cache:
        raise ValueError(
            f"rotated BMS KV format {kv_cache!r} (+RHT_128) is not supported for MLA"
        )
    rope_dim = 0 if _qk(g) == 512 else 64
    layout = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    if layout.content_fmt == "i4m" and int(g.page_rows) != KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"MLA BMS kv_cache {kv_cache!r} requires page_rows == {KV_BMS_SEAL_ROWS}, got {g.page_rows}"
        )
    return layout


def _traits(g=GLM53, kv_cache: str = "fp8"):
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
        resolve_unplanned_traits,
    )

    from dataclasses import replace

    lay = _kv_layout(g, kv_cache)
    if lay.content_fmt == "fp8":
        if _qk(g) == 512:
            return resolve_unplanned_traits(512, torch.uint8, g.record_bytes, model_type=ModelType.GLM_NEXT)
        return resolve_unplanned_traits(_QK, torch.uint8, 656)
    model_type = ModelType.GLM_NEXT if _qk(g) == 512 else ModelType.GLM_NSA
    scale_format = {
        "bf16": ScaleFormat.KV_BF16,
        "i8": ScaleFormat.INT8_ASYM_G64,
        "i4": ScaleFormat.INT4_ASYM_G64,
        "i4m": ScaleFormat.INT4_ASYM_G64,
    }[lay.content_fmt]
    traits = make_unified_traits(
        model_type,
        ComputeMode.BF16,
        scale_format,
        i8_rope=(lay.rope_fmt == "i8"),
    )
    return replace(traits, inline_bms=True) if lay.content_fmt == "i4m" else traits


_QK = 576


def decode_buckets(g: GLMGeometry, max_rows: int, *, full_launch_splits: int | None = None,
                   sm_count: int | None = None) -> tuple[tuple[int, int, int], ...]:
    """``(rows_cap, num_splits, chunks_per_split)`` per live-row bucket.

    The wave-balanced planner keeps a launch of ``rows_cap`` rows x 16-head
    blocks x splits within three waves of the GPU's SMs. When the unsplit
    launch alone exceeds them (128 rows x 4 blocks = 512 CTAs on 170 SMs), no
    split count qualifies and the planner splits maximally: one 64-slot chunk
    per CTA, every row and head writing and re-reading 33 partials. A bucket in
    that case takes ``full_launch_splits`` splits instead; ``None`` keeps the
    planner's choice for every bucket, so the programs that do not pass it
    keep their plans, keys and objects. ``sm_count`` defaults to the current
    device's.

    A set ``B12X_MLA_SM120_NUM_SPLITS`` (the planner's per-call override,
    ahead of any preferred count) pins every bucket's split count,
    ``full_launch_splits`` included: at 170 SMs ``B12X_MLA_SM120_NUM_SPLITS=33``
    keeps the 128-row bucket at 33 splits and its 554,729,472-byte scratch. A
    plan where it overrides ``full_launch_splits`` logs a warning."""
    from b12x.attention._shared.mla.kernel import (
        _CEIL_WAVES_MAX,
        _MLA_SM120_NUM_SPLITS_ENV,
        _env_num_splits_override,
        plan_unified_decode_splits,
    )

    if sm_count is None:
        from b12x._lib.aot_target import active_target
        target = active_target()
        sm_count = (target.multi_processor_count if target is not None else
                    torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    sms = int(sm_count)
    h_blocks = g.heads // 16
    max_chunks = -(-_topk(g) // _CAND)
    caps = sorted({c for c in (1, 8, int(max_rows)) if c <= int(max_rows)})
    out = []
    for cap in caps:
        full = full_launch_splits is not None and cap * h_blocks > _CEIL_WAVES_MAX * sms
        _, splits, per_split = plan_unified_decode_splits(
            topk=_topk(g), max_chunks=max_chunks, num_tokens=cap, h_blocks=h_blocks, sm_count=sms,
            preferred_num_splits=int(full_launch_splits) if full else None)
        override = _env_num_splits_override()
        if full and override > 0 and override != int(full_launch_splits):
            _LOG.warning("%s=%d overrides full_launch_splits=%d: the %d-row bucket takes %d splits, "
                         "and the scratch follows that plan", _MLA_SM120_NUM_SPLITS_ENV, override,
                         int(full_launch_splits), cap, int(splits))
        out.append((cap, int(splits), int(per_split)))
    return tuple(out)


def sparse_mla_scratch_bytes(g: GLMGeometry, *, route: str, rows: int, buckets=(), fp32_partials=False,
                             plan_rows: int | None = None) -> int:
    rows = max(int(rows), 1)
    if route == "prefill":
        return rows * g.heads * 4
    if plan_rows is None:
        splits = max(s for _, s, _ in buckets)
    else:
        if not 1 <= int(plan_rows) <= buckets[-1][0]:
            raise ValueError("plan_rows outside numerical plan domain")
        splits = next(s for cap, s, _ in buckets if cap >= int(plan_rows))
    units = rows * splits
    return _align(units * g.heads * _DV * (4 if fp32_partials else 2)) + units * g.heads * 4


class _Prefill:
    def __init__(self, g: GLMGeometry, zero_masked_v=False, precision="fp8", kv_cache: str = "fp8"):
        from dataclasses import replace

        from b12x.attention._shared.kv_int_quant import mla_bms_page_layout, mla_kv_cache_tag
        from b12x.attention._shared.mla.prefill import _mg_head_partitions
        from b12x.attention._shared.mla.prefill_mg import UnifiedPrefillMGKernel
        from b12x.attention._shared.mla.smem_mg import make_smem_layout_mg, max_mg_head_groups
        from b12x.attention._shared.mla.traits import ComputeMode, with_bf16_attention

        self.g = g
        self.heads, self.topk, self.qk = g.heads, _topk(g), _qk(g)
        self.kv_layout = _kv_layout(g, kv_cache)
        self.kv_tag = mla_kv_cache_tag(self.kv_layout)
        self.kv_page_bytes = mla_bms_page_layout(self.kv_layout, page_rows=g.page_rows).page_stride_bytes
        if self.kv_layout.content_fmt == "fp8":
            traits = replace(_traits(g, kv_cache), compute_mode=ComputeMode.FP8)
            if precision == "bf16":
                # BF16 P.V zeroes a masked candidate's V itself.
                traits, zero_masked_v = with_bf16_attention(traits), False
        else:
            traits, zero_masked_v = _traits(g, kv_cache), False
        partitions = _mg_head_partitions(self.heads, int(traits.hpb), max_mg_head_groups(traits))
        tiles = -(-self.topk // _CAND)
        self.kernels = []
        for mg_n_hg, active, offset in partitions:
            layout = make_smem_layout_mg(traits, int(mg_n_hg))
            per_cta = int(layout.heads_per_cta)
            if active % per_cta == 0:
                valid_hpb, replicate = int(traits.hpb), active // per_cta
            else:
                valid_hpb, replicate = active, 1
            self.kernels.append(UnifiedPrefillMGKernel(
                traits, layout, g.page_rows, tiles, replicate_h=replicate, num_heads=self.heads,
                q_stride=(self.heads * self.qk, self.qk, 1), indices_stride0=self.topk,
                output_stride=(self.heads * _DV, _DV, 1), out_lse_stride=(self.heads, 1),
                has_sink=False, topk=self.topk, has_extra=False, pbs_extra=1, num_main_tiles=0,
                extra_topk=0, extra_indices_stride0=self.topk, row_xor=False, head_offset=offset,
                valid_hpb=valid_hpb, pack_hilo_rows=False, zero_masked_v=zero_masked_v,
            ))
        self.key = ("prefill", tiles, tuple(partitions))
        if zero_masked_v:
            self.key += ("zero_masked_v",)
        if precision == "bf16":
            self.key += ("bf16",)
        if self.kv_layout.content_fmt != "fp8":
            self.key += ("kv_cache", self.kv_tag)
        self.zero_masked_v = zero_masked_v

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, indices: cute.Pointer,
                 lengths: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        m = Int64(rows)
        n = self.heads
        qt = cute.make_tensor(q, cute.make_layout((m, n, self.qk), stride=(n * self.qk, self.qk, 1)))
        kv = cute.make_tensor(kv_cache, cute.make_layout((1,)))
        idx = cute.make_tensor(indices, cute.make_layout((m, self.topk), stride=(self.topk, 1)))
        lens = cute.make_tensor(lengths, cute.make_layout((m,)))
        # has_sink=False elides every read of the sink operand.
        sink = cute.make_tensor(cute.make_ptr(Float32, Int64(lengths.toint()), cute.AddressSpace.gmem,
                                              assumed_align=4), cute.make_layout((1,)))
        ot = cute.make_tensor(out, cute.make_layout((m, n, _DV), stride=(n * _DV, _DV, 1)))
        lse = cute.make_tensor(
            cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((m, n), stride=(n, 1)))
        scale = Float32(float(self.g.softmax_scale) * LOG2_E)
        for k in cutlass.range_constexpr(len(self.kernels)):
            self.kernels[k](qt, kv, idx, lens, sink, ot, lse, scale, Float32(1.0),
                            Int64(self.kv_page_bytes), rows, stream)


class _Decode:
    def __init__(self, g: GLMGeometry, max_rows: int, fp32_partials=False, full_launch_splits=None,
                 sm_count: int | None = None, plan_capacity_rows: int | None = None,
                 zero_masked_v=False, elide_single_split=True, precision="fp8", kv_cache: str = "fp8"):
        from b12x.attention._shared.kv_int_quant import mla_bms_page_layout, mla_kv_cache_tag
        from b12x.attention._shared.mla.kernel import UnifiedDecodeKernel
        from b12x.attention._shared.mla.merge import SparseMLASplitDecodeMergeKernel
        from b12x.attention._shared.mla.smem import make_smem_layout

        self.g = g
        self.elide_single_split = bool(elide_single_split)
        self.partial_type = Float32 if fp32_partials else cutlass.BFloat16
        self.partial_bytes = 4 if fp32_partials else 2
        self.heads, self.topk, self.qk = g.heads, _topk(g), _qk(g)
        self.kv_layout = _kv_layout(g, kv_cache)
        self.kv_tag = mla_kv_cache_tag(self.kv_layout)
        self.kv_page_bytes = mla_bms_page_layout(self.kv_layout, page_rows=g.page_rows).page_stride_bytes
        traits = _traits(g, kv_cache)
        if self.kv_layout.content_fmt == "fp8" and precision == "bf16":
            from dataclasses import replace
            from b12x.attention._shared.mla.traits import with_bf16_attention
            traits = replace(with_bf16_attention(traits), q_nope_stride=traits.d_nope + 8)
        if self.kv_layout.content_fmt in ("i8", "i4", "i4m"):
            from b12x.attention._shared.mla.traits import with_int_decode_record_ring
            traits = with_int_decode_record_ring(traits)
        layout = make_smem_layout(traits)
        hpb = int(traits.hpb)
        if self.heads % hpb:
            raise ValueError("GLM decode needs heads divisible by 16")
        plan_rows = 1 if traits.inline_bms else (plan_capacity_rows or max_rows)
        self.buckets = decode_buckets(g, plan_rows, full_launch_splits=full_launch_splits, sm_count=sm_count)
        if traits.inline_bms:
            # One numerical plan covers the full graph capacity. Row count only bounds the grid.
            _, splits, chunks = self.buckets[0]
            self.buckets = ((max_rows, splits, chunks),)
        n = self.heads
        self.kernels, self.merges = [], []
        for _, splits, per_split in self.buckets:
            arm, arm_layout = traits, layout
            if self.kv_layout.content_fmt == "fp8" and precision == "bf16" and per_split >= (4 if traits.d_rope else 3):
                # Short splits cannot amortize an extra gather stage or a
                # register-resident Q prefix (required only with RoPE).
                # For 656-byte records keep the first 192 Q features in warp
                # registers; 528-byte Flash records fit alongside the full Q.
                arm = replace(traits, glm_record_ring=True,
                              q_nope_stride=traits.q_nope_stride - (192 if traits.d_rope else 0))
                arm_layout = make_smem_layout(arm)
            self.kernels.append(UnifiedDecodeKernel(
                arm, arm_layout, g.page_rows, per_split, h_blocks=n // hpb, num_splits=splits,
                num_heads=n, q_head_dim=self.qk, topk=self.topk, extra_topk=0,
                q_stride=(n * self.qk, self.qk, 1), swa_indices_stride0=self.topk,
                extra_indices_stride0=self.topk,
                mid_out_stride=(n * splits * _DV, splits * _DV, _DV, 1),
                mid_lse_stride=(n * splits, splits, 1), has_extra=False, pbs_extra=1,
                valid_hpb=hpb, head_block_offset=0, per_token_len=True, native_glm_h8=False,
                native_dsv4_h8=False, native_dsv4_h16=False, native_dsv41_fp8=False, vector_q=True,
                zero_masked_v=zero_masked_v,
                single_split_partial_bf16=(not fp32_partials) if self.elide_single_split and splits == 1 else None,
            ))
            self.merges.append(SparseMLASplitDecodeMergeKernel(static_num_chunks=splits))
        self.key = ("decode", self.buckets, "fp32") if fp32_partials else ("decode", self.buckets)
        if precision == "bf16":
            self.key += ("bf16",)
        if zero_masked_v:
            self.key += ("zero_masked_v",)
        if self.elide_single_split and any(s == 1 for _, s, _ in self.buckets):
            self.key += ("elide_single_split",)
        if self.kv_layout.content_fmt != "fp8":
            self.key += ("kv_cache", self.kv_tag)

    @cute.jit
    def _run(self, b: cutlass.Constexpr, q: cute.Pointer, kv_cache: cute.Pointer,
             indices: cute.Pointer, lengths: cute.Pointer, out: cute.Pointer, base: Int64,
             rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        m = Int64(rows)
        n = self.heads
        s = self.buckets[b][1]
        partials = cute.make_tensor(
            cute.make_ptr(self.partial_type, base, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((m, n, s, _DV), stride=(n * s * _DV, s * _DV, _DV, 1)))
        lse_off = (m * Int64(n * s * _DV * self.partial_bytes) + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)
        partial_lse = cute.make_tensor(
            cute.make_ptr(Float32, base + lse_off, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((m, n, s), stride=(n * s, s, 1)))
        qt = cute.make_tensor(q, cute.make_layout((m, n, self.qk), stride=(n * self.qk, self.qk, 1)))
        kv = cute.make_tensor(kv_cache, cute.make_layout((1,)))
        idx = cute.make_tensor(indices, cute.make_layout((m, self.topk), stride=(self.topk, 1)))
        lens = cute.make_tensor(lengths, cute.make_layout((m,)))
        scale = Float32(float(self.g.softmax_scale) * LOG2_E)
        if cutlass.const_expr(self.elide_single_split and s == 1):
            # Strides coincide with the one-split partial layout; only the
            # destination and rounding-preserving epilogue change.
            direct = cute.make_tensor(out, cute.make_layout((m, n, 1, _DV), stride=(n * _DV, _DV, _DV, 1)))
            self.kernels[b].call_pertok(qt, kv, idx, direct, partial_lse, scale, Float32(1.0), lens,
                                      Int64(self.kv_page_bytes), rows, stream,
                                      live_rows_ptr=live_rows_ptr)
            return
        self.kernels[b].call_pertok(qt, kv, idx, partials, partial_lse, scale, Float32(1.0), lens,
                                    Int64(self.kv_page_bytes), rows, stream,
                                    live_rows_ptr=live_rows_ptr)
        # Static split count: the merge never reads its count operand.
        self.merges[b](partials, partial_lse, lens,
                       cute.make_tensor(out, cute.make_layout((m, n, _DV), stride=(n * _DV, _DV, 1))),
                       stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, indices: cute.Pointer,
                 lengths: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 plan_rows: Int32, stream: cuda.CUstream,
                 live_rows_ptr: cute.Pointer | None = None):
        base = Int64(scratch.toint())
        if cutlass.const_expr(len(self.buckets) == 1):
            self._run(0, q, kv_cache, indices, lengths, out, base, rows, stream, live_rows_ptr)
        elif cutlass.const_expr(len(self.buckets) == 2):
            if plan_rows <= Int32(self.buckets[0][0]):
                self._run(0, q, kv_cache, indices, lengths, out, base, rows, stream, live_rows_ptr)
            else:
                self._run(1, q, kv_cache, indices, lengths, out, base, rows, stream, live_rows_ptr)
        else:
            if plan_rows <= Int32(self.buckets[0][0]):
                self._run(0, q, kv_cache, indices, lengths, out, base, rows, stream, live_rows_ptr)
            elif plan_rows <= Int32(self.buckets[1][0]):
                self._run(1, q, kv_cache, indices, lengths, out, base, rows, stream, live_rows_ptr)
            else:
                self._run(2, q, kv_cache, indices, lengths, out, base, rows, stream, live_rows_ptr)


class _DecodeLive:
    def __init__(self, inner: _Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, indices: cute.Pointer,
                 lengths: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, plan_rows: Int32,
                 stream: cuda.CUstream):
        self.inner(q, kv_cache, indices, lengths, out, scratch, rows, plan_rows, stream,
                   live_rows_ptr=live_rows_ptr)


def compile_glm_sparse_mla_aot(g: GLMGeometry = GLM53, *, route: str = "prefill", max_rows: int = 1,
                               name: str = "glm_sparse_mla", fp32_partials: bool = False,
                               full_launch_splits: int | None = None, sm_count: int | None = None,
                               plan_capacity_rows: int | None = None, zero_masked_v: bool = True,
                               elide_single_split: bool = True, precision: str = "fp8",
                               kv_cache: str = "fp8", live_rows: bool = False):
    """GLM latent sparse MLA; see the module docstring for the ABI. A GLM 5.3
    Flash geometry (``GLMFGeometry``) selects the 512-wide query, 528-byte
    records (``ModelType.GLM_NEXT``) and its 2112-slot index rows. The opt-in
    ``fp32_partials`` retains GLM Flash decode's normalized split outputs in
    FP32 until the merge; the final output and the pointer/scalar ABI stay
    BF16 and unchanged. Other families keep their existing BF16 path. The
    opt-in ``full_launch_splits`` gives the decode buckets whose unsplit
    launch already exceeds the split planner's waves that many splits
    (``decode_buckets``); the scratch follows the plan. A set
    ``B12X_MLA_SM120_NUM_SPLITS`` overrides it (``decode_buckets`` warns).
    ``zero_masked_v`` defaults on for either route: masked V and inline
    FP32 scales are zeroed before S6, regardless of record slot 0's bytes.
    Disable only to reproduce the legacy masked-slot hazard in tests."""
    if plan_capacity_rows is not None and (route != "decode" or type(plan_capacity_rows) is not int
                                           or not 1 <= plan_capacity_rows <= int(max_rows)):
        raise ValueError("plan_capacity_rows must be a positive decode domain within execution capacity")
    if sm_count is not None and (type(sm_count) is not int or sm_count <= 0):
        raise ValueError("sm_count must be a positive integer")
    if fp32_partials and (route != "decode" or not isinstance(g, GLMFGeometry)):
        raise ValueError("fp32_partials is supported only for GLM Flash decode")
    if full_launch_splits is not None and (route != "decode" or int(full_launch_splits) < 1):
        raise ValueError("full_launch_splits plans decode buckets: a split count of at least 1")
    if precision not in ("fp8", "bf16"):
        raise ValueError("precision is 'fp8' or 'bf16'")
    if live_rows and route != "decode":
        raise ValueError("live_rows is supported only for route='decode'")
    if route == "prefill":
        launch = _Prefill(g, zero_masked_v, precision, kv_cache=kv_cache)
        zero_masked_v = launch.zero_masked_v
        buckets = ()
    elif route == "decode":
        launch = _Decode(g, int(max_rows), fp32_partials, full_launch_splits, sm_count,
                         plan_capacity_rows, zero_masked_v=zero_masked_v, elide_single_split=elide_single_split,
                         precision=precision, kv_cache=kv_cache)
        buckets = launch.buckets
    else:
        raise ValueError("route must be 'prefill' or 'decode'")
    from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION
    from b12x.attention._shared.mla.bms import MLA_BMS_HEADER_BYTES

    n, k = g.heads, _topk(g)
    kv_page_bytes = getattr(launch, "kv_page_bytes", g.kv_page_bytes)
    is_bms = launch.kv_layout.content_fmt == "i4m"
    operands = with_live_rows((
        Operand("q", torch.bfloat16, f"[rows,{n},{_qk(g)}]"),
        Operand("kv_cache", torch.uint8, f"[pages,{kv_page_bytes}]"),
        Operand("indices", torch.int32, f"[rows,{k}]", align=4),
        Operand("lengths", torch.int32, "[rows]", align=4),
        Operand("out", torch.bfloat16, f"[rows,{n},{_DV}]", "out"),
        Operand("scratch", torch.uint8, "[sparse_mla_scratch_bytes]", "scratch"),
    ), live_rows)
    program_launch = _DecodeLive(launch) if live_rows else launch
    extra_key = ()
    if float(g.softmax_scale) != 256.0 ** -0.5:
        extra_key += ("softmax_scale", float(g.softmax_scale))
    if _qk(g) != (512 if isinstance(g, GLMFGeometry) else 576):
        extra_key += ("qk", _qk(g))
    return compile_program(
        program_launch, name=f"{name}_{route}", operands=operands,
        scalars=(Scalar("rows"), Scalar("plan_rows")) if route == "decode" else (Scalar("rows"),),
        key=(n, k, int(max_rows), launch.key) + extra_key + (("live_rows",) if live_rows else ()),
        geometry={"heads": n, "route": route, "max_rows": int(max_rows), "topk": k,
                  "softmax_scale": g.softmax_scale, "decode_buckets": [list(b) for b in buckets],
                  **({"attention_plan_capacity_rows": buckets[-1][0],
                      "attention_plan_scratch": [{"rows_cap": cap, "scratch": sparse_mla_scratch_bytes(
                          g, route=route, rows=max_rows, buckets=buckets, fp32_partials=fp32_partials,
                          plan_rows=cap)} for cap, _, _ in buckets]} if route == "decode" else {}),
                  **({"partial_dtype": "float32"} if fp32_partials else {}),
                  **({"elide_single_split": True} if route == "decode" and elide_single_split
                     and any(s == 1 for _, s, _ in buckets) else {}),
                  **({"zero_masked_v": True} if zero_masked_v else {}),
                  **({"attention_precision": "bf16"} if precision == "bf16" else {}),
                  **({"kv_cache": launch.kv_tag, "record_bytes": launch.kv_layout.record_bytes}
                     if kv_cache != "fp8" else {}),
                  **({"page_stride_bytes": kv_page_bytes,
                      "header_bytes": MLA_BMS_HEADER_BYTES,
                      "bms_version": KV_BMS_PAGE_VERSION,
                      "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                      "page_rows": g.page_rows}
                     if is_bms else {}),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: sparse_mla_scratch_bytes(g, route=route, rows=rows, buckets=buckets,
                                                               fp32_partials=fp32_partials)},
        doc=__doc__,
    )
