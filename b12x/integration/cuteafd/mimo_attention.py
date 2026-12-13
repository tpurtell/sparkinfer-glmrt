"""Native AOT MiMo V2 attention programs: QKV producer, GQA attention, o_proj.

Two attention kinds (``kind``): ``full`` (64 query / 4 KV heads, causal over
a paged cache, no sink, RoPE theta 5e6) and ``swa`` (64 / 8 heads, 128-token
window, learned per-head sink, theta 1e4). ``H`` hidden 4096, ``N`` 64 query
heads, ``G`` KV heads of the kind, ``R = G * 320`` BF16 elements per KV record
(keys ``[G, 192]`` then values ``[G, 128]``, see ``_mimo_kernels``). Weights
in the legacy ABI are BF16 (FP8 source blocks dequantized with their FP32
scales; ``o_proj`` is stored BF16 in the supported checkpoints). Legacy
projections are ``RoutedBf16Projection`` (skinny GEMV for few rows, TMA
tensor-core GEMM above; FP32 accumulation).
With ``fp8_only`` (the exported producers) ``w_qkv`` is ``w_qkv_fp8`` E4M3 +
FP32 per-row x 128-K scales only (``w_qkv_scale [W, K/128]`` in decode programs,
``w_qkv_kscale [K/128, W]`` in prefill programs; ``mimo_w8``: decode GEMVs to 32
rows then W8A16; prefill W8A8 or W8A16 on the ``fp8_rows`` switch).
The optional FP8-only output projection uses the same layouts and dispatch
with ``w_o_fp8`` and ``w_o_scale`` / ``w_o_kscale``, and no BF16 operand.
Quantizing a BF16 checkpoint output weight requires model quality validation
separate from validating the FP8 projection against its dequantized weights.
Scratch is laid out from the live row count (size it with ``rows =
max_rows``); regions start 1024-byte aligned.

``compile_mimo_producer_aot(g, kind=K, max_rows=M)``::

    x           bf16 [rows,H]         in     input_layernorm output
    positions   i64  [rows]           in     RoPE position per row
    kv_slots    i64  [rows]           in     record slot per row (<0 skips): full = page*64+row
                                             of the paged cache; swa = the row's index in kv_step
    cos_sin     f32  [P,64]           in     cos(32) | sin(32) of theta^(-2i/64) (theta of the kind)
    w_qkv       bf16 [W,H]            in     cat(q_proj, k_proj, v_proj), W = N*192 + G*(k_stride+128)
                                             (keys k_stride = 192 apart, or 256: V2.6 Pro zero-pads
                                             every key to whole 128-row blocks)
    kv_cache    bf16 [slots,R]        inout  record at kv_slots[row] (full: paged cache; swa: kv_step)
    query       bf16 [rows,N,192]     out    RoPE on dims 0:64 of each head
    scratch     u8   producer_scratch_bytes(kind, rows): qkv BF16 [rows, N*192+R]
    rows        int32

``compile_mimo_attention_aot(g, kind="full", route=..., max_rows=M)``::

    q           bf16 [rows,N,192]     in     producer query
    kv_cache    bf16 [pages*64,R]     in     paged records (slot page*64+row)
    positions   i64  [rows]           in
    page_table  i32  [rows|1,stride]  in     row r's pages at page_table[r*table_stride]
    out         bf16 [rows,N,128]     out
    scratch     u8   attention_scratch_bytes(...)
    rows, table_stride int32 (0: every row shares row 0's table, the prefill layout)
    splits      int32 (decode route only, 1..max_splits)

``compile_mimo_attention_aot(g, kind="swa", route=..., max_rows=M)``::

    q           bf16 [rows,N,192]     in     producer query
    kv_step     bf16 [rows,R]         in     this step's records (producer kv_slots = row index)
    ring        bf16 [rings*256,R]    inout  per-sequence rings; step rows are committed after
                                             attention (the last 256 of each sequence's step)
    positions   i64  [rows]           in
    ring_slots  i64  [rows]           in     ring*256 + position % 256
    seq_first   i32  [rows]           in     index of the first step row of the row's sequence
    sinks       bf16 [N]              in     self_attn.attention_sink_bias
    out         bf16 [rows,N,128]     out
    scratch     u8   attention_scratch_bytes(...)   (unused; kept for a uniform ABI)
    rows        int32

Rows of one sequence are consecutive with consecutive positions. Keys at or
past the sequence's first step position come from ``kv_step``, older ones
from the ring, so a step may be longer than the ring. The ``prefill`` route
packs several rows per CTA and requires one sequence per launch; the
``decode`` route takes any mix (one row per CTA). Full decode splits every
row's key range over ``splits`` CTAs (FP32 partials + LSE, then a merge);
scratch holds ``partials f32 [rows, S, N, 128]`` then (1024-aligned)
``lse f32 [rows, S, N]`` for ``S = max_splits``.

KV records (``kv``): ``"bf16"`` as above; ``"int8"`` / ``"fp8"`` 8-bit records
(signed bytes with an FP32 scale per 32 dims of each head's key and value, or
E4M3 with one per 64 dims; ``record_bytes``, layout in ``_mimo_kernels``): the
producer quantizes the record it writes, attention widens keys and values to
BF16 in shared memory, the SWA commit copies whole records. ``kv_cache``,
``kv_step`` and ``ring`` are then ``u8 [.., record_bytes]``. The 8-bit full
prefill program takes ``kv_wide bf16 [keys, R]`` and the scalar ``keys`` (last
row position + 1) after ``table_stride``: it widens the sequence's keys there
once, then runs the BF16 prefill attention over that copy.

The K1-v1 integer records are selected with ``"i8"``, ``"i8:i4"``,
or ``"i4"`` (full attention); SWA accepts ``"i8"``. They use
asymmetric unsigned per-64 codes and FP16 scales with packed zero points,
not the legacy signed ``"int8"`` layout. All integer routes read the
physical records directly into BF16 tiles, including full prefill, which
does not take a ``kv_wide`` operand. The legacy BF16/FP8/signed-int8
routes retain their previous ABI.

Softmax: ``softmax(q.k * 192^-0.5 [; sink]) . v`` (the sink is a raw extra
logit that takes probability mass but no value), FP32 scores, BF16
probabilities, FP32 PV accumulation.

``compile_mimo_o_aot(g, max_rows=M)``::

    attn        bf16 [rows,N*128]     in     attention output (heads major)
    w_o         bf16 [H,N*128]        in     o_proj (BF16 in the checkpoint)
    out         bf16 [rows,H]         out    before the residual add
    rows        int32

FP8 decode weights (``fp8=True``, producer and o): each BF16 weight ``w`` is
followed by ``w_fp8`` (E4M3 ``[N, K]``) and ``w_scale`` (FP32 ``[N, K/128]``,
one scale per output row and 128-wide K block, so the checkpoint's 128x128
grids and the per-head full-attention ``k_proj`` grid expand exactly, and a
BF16 weight such as ``o_proj`` quantizes per row), and the scalar
``fp8_rows`` follows ``rows``: steps of ``rows <= min(fp8_rows, FP8_DECODE_ROWS)``
read the E4M3 copy through ``MmaFp8Gemv`` (one 16-row tile up to 16 rows, then
multi-tile rows on the same warps/groups, so a row's K reduction never moves;
weights widened to ``bf16(w * s)``, the BF16 program's dequantized weight),
longer steps the BF16 weight; ``fp8_rows`` 0 turns FP8 off.

``compile_mimo_head_fp8_aot(g)``: FP32 logits of up to 16 decode rows over an
E4M3 LM head with per-row x 128-K scales::

    x           bf16 [rows,H]         in     final norm output
    w_fp8       e4m3 [V,H]            in
    scale       f32  [V,H/128]        in
    logits      f32  [rows,V]         out
    rows        int32
"""

from __future__ import annotations

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from b12x.attention._shared.gqa_bms_rht128 import rotated_bms_base_format
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS, GQA_BMS_FORMATS, GQA_INT_FORMATS,
    integer_bms_channels, integer_page_layout, integer_record_layout,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS, KV_INT_LAYOUT_VERSION,
)
from b12x.attention._shared.rht128 import RHT_BLOCK, RHT_LAYOUT_VERSION

from ._common import MIMO_V2_FLASH, MiMoGeometry, Operand, Scalar, compile_program
from ._glm_kernels import glm_projection
from ._live_rows import with_live_rows
from .gqa_bms_seal import (
    compile_gqa_bms_seal_aot,
    compile_gqa_bms_seal_from_launch_rows_aot,
    validate_launch_rows_stride,
    validate_staging_slot_stride,
)
from .glmf import FP8_ROWS, _Fp8Switch, _HeadFp8, _HeadFp8Live, fp8_ops
from ._mimo_kernels import (
    MAX_SPLITS, MimoGqaAttention, MimoKvWiden, MimoQkvRope, MimoRingCommit, MimoSplitMerge,
    _RhtMimoSplitMerge128, fp8_record_bytes, fp8_scale_counts,
)

# 8-bit KV records (``kv="fp8"``: E4M3, ``kv="int8"``: signed bytes): one FP32 scale per this
# many dims of each head's key and value (0: one per key, one per value). See ``_mimo_kernels``.
KV_FP8_GROUP = 64
KV_GROUPS = {"fp8": 64, "int8": 32}
_KV8 = {"bf16": None, "fp8": "e4m3", "int8": "s8"}

__all__ = [
    "KV_FP8_GROUP",
    "attention_scratch_bytes",
    "compile_mimo_attention_aot",
    "compile_mimo_bms_seal_aot",
    "compile_mimo_bms_seal_from_aot",
    "compile_mimo_head_fp8_aot",
    "compile_mimo_o_aot",
    "compile_mimo_producer_aot",
    "compile_mimo_qkv_projection_aot",
    "compile_mimo_qkv_post_aot",
    "mimo_bms_seal_programs",
    "page_stride_bytes",
    "producer_scratch_bytes",
    "prefill_tokens",
    "record_bytes",
]

_ALIGN = 1024
DEFAULT_MAX_SPLITS = 32


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


def _check(kind: str, max_rows: int) -> int:
    if kind not in ("full", "swa"):
        raise ValueError("kind is 'full' or 'swa'")
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    return int(max_rows)


def producer_scratch_bytes(g: MiMoGeometry, kind: str, rows: int) -> int:
    return _align(max(int(rows), 1) * g.qkv_width(kind) * 2)


def attention_scratch_bytes(g: MiMoGeometry, kind: str, route: str, rows: int,
                            max_splits: int = DEFAULT_MAX_SPLITS) -> int:
    rows = max(int(rows), 1)
    if kind == "full" and route == "decode":
        return _align(rows * max_splits * g.heads * g.v_head_dim * 4) + _align(rows * max_splits * g.heads * 4)
    return _ALIGN


def prefill_tokens(g: MiMoGeometry, kind: str) -> int:
    """Rows per CTA of the prefill route: a 64-row M tile of (token, head)."""
    return 64 // (g.heads // g.kv_heads(kind))


def _base_kv(kv: str) -> str:
    return "i8:i4m" if kv == "i8:i4mr" else kv


def _check_kv(kv: str, kind: str) -> str:
    if kv == "i4mr":
        raise ValueError(
            "rotated BMS KV format 'i4mr' (+RHT_128) is permanently unsupported in MiMo (k_dim=192)"
        )
    if kv == "i8:i4mr":
        if kind != "full":
            raise ValueError(
                "rotated BMS KV format 'i8:i4mr' (+RHT_128) is supported only for MiMo full attention"
            )
        return kv
    if kv not in _KV8 and kv not in GQA_ALL_INT_FORMATS:
        raise ValueError(f"kv is one of {tuple(_KV8) + GQA_ALL_INT_FORMATS + ('i8:i4mr',)}")
    if kind == "swa" and kv in ("i8:i4", "i4", *GQA_BMS_FORMATS):
        raise ValueError("integer SWA supports only i8")
    return kv


def _group(kv: str, kv_group: int | None) -> int:
    base_kv = _base_kv(kv)
    if base_kv in GQA_ALL_INT_FORMATS and kv_group not in (None, 64):
        raise ValueError("integer KV group size is fixed at 64")
    return KV_GROUPS.get(base_kv, KV_FP8_GROUP) if kv_group is None else int(kv_group)


def record_bytes(g: MiMoGeometry, kind: str, kv: str = "bf16", kv_group: int | None = None) -> int:
    """Bytes of one token's physical KV record, including K1 integer padding."""
    _check_kv(kv, kind)
    base_kv = _base_kv(kv)
    if base_kv in GQA_ALL_INT_FORMATS:
        _group(kv, kv_group)
        return integer_record_layout(g.kv_heads(kind), g.qk_head_dim, g.v_head_dim, base_kv,
                                     swa=kind == "swa").record_bytes
    if base_kv != "bf16":
        return fp8_record_bytes(g.kv_heads(kind), _group(kv, kv_group), g.qk_head_dim, g.v_head_dim)
    return g.record_elems(kind) * 2


def page_stride_bytes(g: MiMoGeometry, kind: str, kv: str = "bf16", kv_group: int | None = None) -> int:
    """Bytes of one physical KV page (includes 4 sealkv_i4 block headers for BMS formats)."""
    _check_kv(kv, kind)
    base_kv = _base_kv(kv)
    if base_kv in GQA_BMS_FORMATS:
        _group(kv, kv_group)
        if g.page_rows != KV_BMS_SEAL_ROWS:
            raise ValueError(
                f"MiMo BMS kv {kv!r} requires page_rows == {KV_BMS_SEAL_ROWS}, got {g.page_rows}"
            )
        return integer_page_layout(
            g.kv_heads(kind), g.qk_head_dim, g.v_head_dim, base_kv, page_rows=g.page_rows
        ).page_stride_bytes
    return g.page_rows * record_bytes(g, kind, kv, kv_group)


def _kv_operand(name: str, g: MiMoGeometry, kind: str, kv: str, rows: str, mode: str = "in",
                kv_group: int | None = None):
    base_kv = _base_kv(kv)
    if base_kv in GQA_BMS_FORMATS:
        return Operand(name, torch.uint8, f"[pages,{page_stride_bytes(g, kind, kv, kv_group)}]", mode)
    if base_kv != "bf16":
        return Operand(name, torch.uint8, f"[{rows},{record_bytes(g, kind, kv, kv_group)}]", mode)
    return Operand(name, torch.bfloat16, f"[{rows},{g.record_elems(kind)}]", mode)


def _bms_staging_operands(g: MiMoGeometry, kind: str, kv: str) -> tuple[Operand, ...]:
    layout = integer_record_layout(g.kv_heads(kind), g.qk_head_dim, g.v_head_dim, _base_kv(kv))
    channels = integer_bms_channels(layout)
    return (
        Operand("staging", torch.bfloat16, f"[staging_slots,{g.page_rows},{channels}]", "inout"),
        Operand("staging_slots", torch.int32, "[rows]", align=4),
        Operand(
            "launch_rows", torch.bfloat16, f"[rows,{channels}]", "out",
            note="per-launch BF16 BMS rows [rows, C] for prefill sealing; ignored when launch_rows_stride == 0",
        ),
    )


def _bms_staging_scalars(channels: int) -> tuple[Scalar, ...]:
    return (
        Scalar("staging_slot_stride", "int64", "BF16 elements between staging slots (non-negative multiple of 8)"),
        Scalar(
            "launch_rows_stride", "int64",
            f"BF16 elements between launch_rows rows (0 disables writes on decode; exactly {channels} on prefill)",
        ),
    )


def _bms_scalar_validator(channels: int):
    def _validate(vals) -> None:
        slot_stride, launch_stride = vals[-2], vals[-1]
        validate_staging_slot_stride(slot_stride)
        validate_launch_rows_stride(launch_stride, min_channels=channels)

    return _validate


def _kv_geometry(g: MiMoGeometry, kind: str, kv: str, kv_group: int | None) -> dict:
    kv_group = _group(kv, kv_group)
    base_kv = _base_kv(kv)
    is_rht = kv == "i8:i4mr"
    out = {"kv": kv, "record_bytes": record_bytes(g, kind, kv, kv_group)}
    if base_kv in GQA_ALL_INT_FORMATS:
        layout = integer_record_layout(g.kv_heads(kind), g.qk_head_dim, g.v_head_dim, base_kv, swa=kind == "swa")
        out.update({"kv_group": 64, "kv_layout_version": KV_INT_LAYOUT_VERSION, "k_format": layout.k_fmt,
                    "v_format": layout.v_fmt, "key_scales": layout.k_groups_per_head,
                    "value_scales": layout.v_groups_per_head})
        if base_kv in GQA_BMS_FORMATS:
            page_layout = integer_page_layout(
                g.kv_heads(kind), g.qk_head_dim, g.v_head_dim, base_kv, page_rows=g.page_rows
            )
            channels = integer_bms_channels(layout)
            out.update({
                "kv_cache": kv,
                "bms_version": KV_BMS_PAGE_VERSION,
                "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                "header_bytes": page_layout.header_bytes,
                "page_stride_bytes": page_layout.page_stride_bytes,
                "staging_channels": channels,
                "staging_row_bytes": channels * 2,
            })
            if is_rht:
                out.update({
                    "base_layout": base_kv,
                    "rht_layout_version": RHT_LAYOUT_VERSION,
                    "rht_block": RHT_BLOCK,
                })
    elif base_kv != "bf16":
        sk, sv = fp8_scale_counts(kv_group, g.qk_head_dim, g.v_head_dim)
        out.update({"kv_group": kv_group, "key_scales": sk, "value_scales": sv})
    return out


class _Producer:
    def __init__(self, g: MiMoGeometry, kind: str, fp8: bool = False, kv: str = "bf16", kv_group: int | None = None):
        self.g, self.kind, self.fp8 = g, kind, bool(fp8)
        self.kv = _check_kv(kv, kind)
        self.kv_group = _group(kv, kv_group)
        self.qkv = _Fp8Switch(g.qkv_width(kind), g.hidden, fp8=True, row_scales=True) if fp8 \
            else glm_projection(g.qkv_width(kind), g.hidden)
        self.post = MimoQkvRope(heads=g.heads, kv_heads=g.kv_heads(kind), v_scale=g.v_scale,
                                head=g.qk_head_dim, v_head=g.v_head_dim, k_stride=g.qkv_k_stride,
                                kv8=_KV8.get(self.kv), kv_group=self.kv_group,
                                kv_int=self.kv if self.kv in GQA_ALL_INT_FORMATS else None,
                                page_rows=g.page_rows)

    def key(self) -> tuple:
        return (self.qkv.key(), self.kind, self.g, self.fp8, self.kv, self.kv_group) + (
            ("bms_sealkv_i4_v2_launch_rows",) if self.kv in GQA_BMS_FORMATS else ()
        )

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.qkv(x, w_qkv, qkv, rows, stream)
        self.post(qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream)


class _ProducerBms:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer, scratch: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.inner.qkv(x, w_qkv, qkv, rows, stream)
        self.inner.post._launch(
            qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _ProducerBmsLive:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer, scratch: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.inner.qkv(x, w_qkv, qkv, rows, stream, live_rows_ptr=live_rows_ptr)
        self.inner.post._launch(
            qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
            live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
            launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
            launch_rows_stride=launch_rows_stride,
        )


class _ProducerLive:
    def __init__(self, inner: _Producer):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.inner.qkv(x, w_qkv, qkv, rows, stream, live_rows_ptr=live_rows_ptr)
        self.inner.post._launch(qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
                                live_rows_ptr=live_rows_ptr)


class _ProducerFp8(_Producer):
    def __init__(self, g: MiMoGeometry, kind: str, kv: str = "bf16", kv_group: int | None = None):
        super().__init__(g, kind, fp8=True, kv=kv, kv_group=kv_group)

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv: cute.Pointer, w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.qkv(x, w_qkv, w_qkv_fp8, w_qkv_scale, qkv, rows, fp8_rows, stream)
        self.post(qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream)


class _ProducerFp8Bms:
    def __init__(self, inner: _ProducerFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv: cute.Pointer, w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, scratch: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, fp8_rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.inner.qkv(x, w_qkv, w_qkv_fp8, w_qkv_scale, qkv, rows, fp8_rows, stream)
        self.inner.post._launch(
            qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _ProducerFp8BmsLive:
    def __init__(self, inner: _ProducerFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv: cute.Pointer, w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, scratch: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.inner.qkv(x, w_qkv, w_qkv_fp8, w_qkv_scale, qkv, rows, fp8_rows, stream, live_rows_ptr=live_rows_ptr)
        self.inner.post._launch(
            qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
            live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
            launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
            launch_rows_stride=launch_rows_stride,
        )


class _ProducerFp8Live:
    def __init__(self, inner: _ProducerFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv: cute.Pointer, w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer, kv_cache: cute.Pointer,
                 query: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 fp8_rows: Int32, stream: cuda.CUstream):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.inner.qkv(x, w_qkv, w_qkv_fp8, w_qkv_scale, qkv, rows, fp8_rows, stream, live_rows_ptr=live_rows_ptr)
        self.inner.post._launch(qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
                                live_rows_ptr=live_rows_ptr)


def mimo_w8(n: int, k: int, prefill_rows: int | None):
    """An ``Fp8Projection`` over a per-row x 128-K scaled E4M3 weight (MiMo's FP8 tensors: the
    checkpoint's E4M3 bytes with its 128x128 or per-head grid expanded per row; decode programs
    take the scales row major, ``{w}_scale [N, K/128]``, prefill programs K-block major,
    ``{w}_kscale [K/128, N]``): decode rows run the 16-row GEMV, a multi-tile GEMV up to the
    decode capacity (``FP8_DECODE_ROWS``) and the W8A16 TMA GEMM above; prefill rows run W8A8
    (``fp8_rows`` nonzero) or W8A16. (A K-block-major decode GEMV reads its scales one cache
    line per K block: SM120, 16 rows of 14848x4096 back to back over 40 weights, 40.5 -> 48.7
    us.)"""
    from ._fp8_weights import Fp8Projection, fp8_gemv_shipped_warps, fp8_gemv_tuning

    warps, groups = fp8_gemv_tuning(n, k, warps=fp8_gemv_shipped_warps(n, k))
    return Fp8Projection(n, k, prefill_rows=prefill_rows, row_scales=True, gemv_rows=FP8_ROWS,
                         warps=warps, groups=groups)


def mimo_w8_scratch_bytes(k: int, rows: int, prefill: bool) -> int:
    from ._glmf_fp8 import quant_scratch_bytes

    return quant_scratch_bytes(k, rows) if prefill else 0


class _QkvProjectionW8:
    """The native FP8 projection, independent of the destination KV record."""

    def __init__(self, g: MiMoGeometry, kind: str, max_rows: int, prefill: bool):
        self.width = g.qkv_width(kind)
        self.qkv = mimo_w8(self.width, g.hidden, int(max_rows) if prefill else None)

    def key(self):
        return self.qkv.key()

    @cute.jit
    def body(self, x: cute.Pointer, w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        qkv_bytes = Int64(rows) * Int64(self.width * 2)
        qscratch = Int64(scratch.toint()) + (qkv_bytes + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)
        self.qkv(x, w_qkv_fp8, w_qkv_scale, qkv, rows, fp8_rows, qscratch, stream, live_rows_ptr=live_rows_ptr)


class _QkvProjectionW8Decode(_QkvProjectionW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(x, w_qkv_fp8, w_qkv_scale, scratch, rows, fp8_rows, stream)


class _QkvProjectionW8DecodeLive:
    def __init__(self, inner: _QkvProjectionW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 stream: cuda.CUstream):
        self.inner.body(x, w_qkv_fp8, w_qkv_scale, scratch, rows, fp8_rows, stream, live_rows_ptr=live_rows_ptr)


class _QkvProjectionW8Prefill(_QkvProjectionW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, w_qkv_fp8: cute.Pointer, w_qkv_kscale: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(x, w_qkv_fp8, w_qkv_kscale, scratch, rows, fp8_rows, stream)


def compile_mimo_qkv_projection_aot(g: MiMoGeometry = MIMO_V2_FLASH, *, kind: str, max_rows: int,
                                    fp8_only: str, live_rows: bool = False):
    """Publish the projected BF16 rows at the start of the shared producer scratch."""
    from ._fp8_weights import check_w8_mode, fp8_only_operands

    max_rows = _check(kind, max_rows)
    prefill = check_w8_mode(fp8_only) == "prefill"
    if live_rows and prefill:
        raise ValueError("live_rows is supported only for decode mimo_qkv_projection programs")
    launch = (_QkvProjectionW8Prefill if prefill else _QkvProjectionW8Decode)(g, kind, max_rows, prefill)
    program_launch = _QkvProjectionW8DecodeLive(launch) if live_rows else launch
    return compile_program(
        program_launch, name=f"mimo_{kind}_qkv_projection", operands=with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
            *fp8_only_operands("w_qkv", g.qkv_width(kind), g.hidden, row_scales=True, prefill=prefill),
            Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch"),
        ), live_rows),
        scalars=(Scalar("rows"), Scalar("fp8_rows")),
        key=(max_rows, fp8_only, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"kind": kind, "hidden": g.hidden, "qkv_width": g.qkv_width(kind),
                  "max_rows": max_rows, "fp8_weights": "only", "mode": fp8_only,
                  **({"live_rows": True} if live_rows else {})},
        # Both projected rows and quantization workspace are live during the projection.
        scratch={"scratch": lambda rows: producer_scratch_bytes(g, kind, rows)
                 + mimo_w8_scratch_bytes(g.hidden, rows, prefill)},
    )


class _QkvPost:
    def __init__(self, g: MiMoGeometry, kind: str, kv: str, kv_group: int):
        self.post = MimoQkvRope(heads=g.heads, kv_heads=g.kv_heads(kind), v_scale=g.v_scale,
                                head=g.qk_head_dim, v_head=g.v_head_dim, k_stride=g.qkv_k_stride,
                                kv8=_KV8.get(kv), kv_group=kv_group,
                                kv_int=kv if kv in GQA_ALL_INT_FORMATS else None,
                                page_rows=g.page_rows)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 kv_slots: cute.Pointer, query: cute.Pointer, kv_cache: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.post(qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream)


class _QkvPostBms:
    def __init__(self, inner: _QkvPost):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 kv_slots: cute.Pointer, query: cute.Pointer, kv_cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.post._launch(
            qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _QkvPostBmsRhtV:
    def __init__(self, inner: _QkvPost):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 kv_slots: cute.Pointer, query: cute.Pointer, kv_cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 v_signs: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.post._launch(
            qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
            rht_v_signs=v_signs,
        )


class _QkvPostBmsLive:
    def __init__(self, inner: _QkvPost):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 kv_slots: cute.Pointer, query: cute.Pointer, kv_cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.post._launch(
            qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
            live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
            launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
            launch_rows_stride=launch_rows_stride,
        )


class _QkvPostLive:
    def __init__(self, inner: _QkvPost):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, positions: cute.Pointer, cos_sin: cute.Pointer,
                 kv_slots: cute.Pointer, query: cute.Pointer, kv_cache: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner.post._launch(qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
                                live_rows_ptr=live_rows_ptr)


def compile_mimo_qkv_post_aot(g: MiMoGeometry = MIMO_V2_FLASH, *, kind: str, max_rows: int,
                              kv: str = "bf16", kv_group: int | None = None, live_rows: bool = False):
    """Apply the same RoPE and KV writer to the projection's BF16 scratch prefix."""
    max_rows = _check(kind, max_rows)
    kv = _check_kv(kv, kind)
    kv_group = _group(kv, kv_group)
    is_rht = kv == "i8:i4mr"
    if is_rht:
        if live_rows:
            raise ValueError("rotated BMS KV format 'i8:i4mr' (+RHT_128) requires live_rows=False")
        base_kv = rotated_bms_base_format(kv, g.qk_head_dim, g.v_head_dim)
        if g.v_head_dim != 128:
            raise ValueError(f"MiMo RHT_128 V-only 'i8:i4mr' requires v_head_dim == 128, got {g.v_head_dim}")
    else:
        base_kv = kv
    is_bms = base_kv in GQA_BMS_FORMATS
    launch = _QkvPost(g, kind, base_kv, kv_group)
    if is_bms:
        channels = launch.post.bms_channels
        if is_rht:
            program_launch = _QkvPostBmsRhtV(launch)
            bms_operands = _bms_staging_operands(g, kind, kv) + (
                Operand("v_signs", torch.int32, "[4]", align=4),
            )
            key = (max_rows, g, kind, kv, kv_group, "bms_sealkv_i4_v2_launch_rows", RHT_LAYOUT_VERSION)
        else:
            program_launch = _QkvPostBmsLive(launch) if live_rows else _QkvPostBms(launch)
            bms_operands = _bms_staging_operands(g, kind, kv)
            key = (max_rows, g, kind, kv, kv_group, "bms_sealkv_i4_v2_launch_rows") + (
                ("live_rows",) if live_rows else ()
            )
        scalars = (Scalar("rows"), *_bms_staging_scalars(channels))
        validate_scalars = _bms_scalar_validator(channels)
    else:
        program_launch = _QkvPostLive(launch) if live_rows else launch
        bms_operands = ()
        scalars = (Scalar("rows"),)
        key = (max_rows, g, kind, kv, kv_group) + (("live_rows",) if live_rows else ())
        validate_scalars = None
    return compile_program(
        program_launch, name=f"mimo_{kind}_qkv_post", operands=with_live_rows((
            Operand("qkv", torch.bfloat16, f"[rows,{g.qkv_width(kind)}]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("cos_sin", torch.float32, "[P,64]", align=4),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("query", torch.bfloat16, f"[rows,{g.heads},{g.qk_head_dim}]", "out"),
            _kv_operand("kv_cache", g, kind, kv, "slots", "inout", kv_group),
            *bms_operands,
        ), live_rows),
        scalars=scalars, key=key,
        geometry={"kind": kind, "hidden": g.hidden, "heads": g.heads, "kv_heads": g.kv_heads(kind),
                  "record_elems": g.record_elems(kind), "max_rows": max_rows,
                  "qkv_width": g.qkv_width(kind), "k_stride": g.qkv_k_stride,
                  "v_scale": g.v_scale, "rope_theta": g.rope_theta(kind),
                  "page_rows": g.page_rows,
                  **_kv_geometry(g, kind, kv, kv_group),
                  **({"live_rows": True} if live_rows else {})},
        **({"validate_scalars": validate_scalars} if validate_scalars is not None else {}),
    )


class _ProducerW8(_Producer):
    """The QKV producer over the FP8-only ``w_qkv`` (no BF16 copy)."""

    def __init__(self, g: MiMoGeometry, kind: str, max_rows: int, prefill: bool, kv: str = "bf16",
                 kv_group: int | None = None):
        super().__init__(g, kind, fp8=False, kv=kv, kv_group=kv_group)
        self.fp8 = "only"
        self.project = _QkvProjectionW8(g, kind, max_rows, prefill)
        self.qkv = self.project.qkv

    @cute.jit
    def body(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
             w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None,
             staging: cute.Pointer | None = None, staging_slots: cute.Pointer | None = None,
             launch_rows: cute.Pointer | None = None, staging_slot_stride: Int64 | None = None,
             launch_rows_stride: Int64 | None = None):
        qkv = cute.make_ptr(cutlass.BFloat16, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.project.body(x, w_qkv_fp8, w_qkv_scale, scratch, rows, fp8_rows, stream, live_rows_ptr=live_rows_ptr)
        self.post._launch(qkv, positions, cos_sin, kv_slots, query, kv_cache, rows, stream,
                          live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
                          launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                          launch_rows_stride=launch_rows_stride)


class _ProducerW8Decode(_ProducerW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(x, positions, kv_slots, cos_sin, w_qkv_fp8, w_qkv_scale, kv_cache, query, scratch, rows, fp8_rows,
                  stream)


class _ProducerW8DecodeBms:
    def __init__(self, inner: _ProducerW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 scratch: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(
            x, positions, kv_slots, cos_sin, w_qkv_fp8, w_qkv_scale, kv_cache, query, scratch,
            rows, fp8_rows, stream, staging=staging, staging_slots=staging_slots,
            launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
            launch_rows_stride=launch_rows_stride,
        )


class _ProducerW8DecodeBmsLive:
    def __init__(self, inner: _ProducerW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 scratch: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(
            x, positions, kv_slots, cos_sin, w_qkv_fp8, w_qkv_scale, kv_cache, query, scratch,
            rows, fp8_rows, stream, live_rows_ptr=live_rows_ptr, staging=staging,
            staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _ProducerW8DecodeLive:
    def __init__(self, inner: _ProducerW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_fp8: cute.Pointer, w_qkv_scale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 stream: cuda.CUstream):
        self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_fp8, w_qkv_scale, kv_cache, query, scratch, rows,
                        fp8_rows, stream, live_rows_ptr=live_rows_ptr)


class _ProducerW8Prefill(_ProducerW8):
    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_fp8: cute.Pointer, w_qkv_kscale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(x, positions, kv_slots, cos_sin, w_qkv_fp8, w_qkv_kscale, kv_cache, query, scratch, rows, fp8_rows,
                  stream)


class _ProducerW8PrefillBms:
    def __init__(self, inner: _ProducerW8Prefill):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer, cos_sin: cute.Pointer,
                 w_qkv_fp8: cute.Pointer, w_qkv_kscale: cute.Pointer, kv_cache: cute.Pointer, query: cute.Pointer,
                 scratch: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner.body(
            x, positions, kv_slots, cos_sin, w_qkv_fp8, w_qkv_kscale, kv_cache, query, scratch,
            rows, fp8_rows, stream, staging=staging, staging_slots=staging_slots,
            launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
            launch_rows_stride=launch_rows_stride,
        )


def _compile_mimo_producer_w8(g: MiMoGeometry, kind: str, max_rows: int, mode: str, kv: str, kv_group: int,
                              live_rows: bool = False):
    from ._fp8_weights import check_w8_mode, fp8_only_operands

    prefill = check_w8_mode(mode) == "prefill"
    if live_rows and prefill:
        raise ValueError("live_rows is supported only for decode mimo_producer programs")
    is_bms = kv in GQA_BMS_FORMATS
    launch = (_ProducerW8Prefill if prefill else _ProducerW8Decode)(g, kind, max_rows, prefill, kv, kv_group)
    if is_bms:
        channels = launch.post.bms_channels
        if prefill:
            program_launch = _ProducerW8PrefillBms(launch)
        else:
            program_launch = _ProducerW8DecodeBmsLive(launch) if live_rows else _ProducerW8DecodeBms(launch)
        bms_operands = _bms_staging_operands(g, kind, kv)
        bms_scalars = _bms_staging_scalars(channels)
        validate_scalars = _bms_scalar_validator(channels)
    else:
        program_launch = _ProducerW8DecodeLive(launch) if live_rows else launch
        bms_operands = ()
        bms_scalars = ()
        validate_scalars = None
    h, n, r, w = g.hidden, g.heads, g.record_elems(kind), g.qkv_width(kind)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("cos_sin", torch.float32, "[P,64]", align=4),
        *fp8_only_operands("w_qkv", w, h, row_scales=True, prefill=prefill),
        _kv_operand("kv_cache", g, kind, kv, "slots", "inout", kv_group),
        Operand("query", torch.bfloat16, f"[rows,{n},{g.qk_head_dim}]", "out"),
        Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch"),
        *bms_operands,
    ), live_rows)
    return compile_program(
        program_launch, name=f"mimo_{kind}_producer", operands=operands,
        scalars=(
            Scalar("rows"),
            Scalar("fp8_rows", note="decode: most rows on the FP8 GEMV; prefill: nonzero "
                                    "runs W8A8, 0 W8A16"),
            *bms_scalars,
        ),
        key=(max_rows, mode, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"kind": kind, "hidden": h, "heads": n, "kv_heads": g.kv_heads(kind), "record_elems": r,
                  "max_rows": max_rows, "v_scale": g.v_scale, "rope_theta": g.rope_theta(kind), "fp8_weights": "only",
                  "mode": mode, "qkv_width": w, "k_stride": g.qkv_k_stride, "page_rows": g.page_rows,
                  **_kv_geometry(g, kind, kv, kv_group),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: producer_scratch_bytes(g, kind, rows) + mimo_w8_scratch_bytes(h, rows, prefill)},
        doc=__doc__,
        **({"validate_scalars": validate_scalars} if validate_scalars is not None else {}),
    )


def compile_mimo_producer_aot(g: MiMoGeometry = MIMO_V2_FLASH, *, kind: str, max_rows: int, fp8: bool = False,
                              fp8_only: str | None = None, kv: str = "bf16", kv_group: int | None = None,
                              live_rows: bool = False):
    """QKV projection, partial RoPE and the KV record write; see the module docstring
    (``fp8``: the E4M3 ``w_qkv`` copy for decode rows; ``fp8_only`` ``"decode"`` /
    ``"prefill"``: ``w_qkv`` as E4M3 + per-row scales only, see ``mimo_w8``; ``kv``:
    ``"int8"`` / ``"fp8"`` write 8-bit records, see ``_mimo_kernels``)."""
    max_rows = _check(kind, max_rows)
    _check_kv(kv, kind)
    if kv == "i8:i4mr":
        raise ValueError(
            "rotated BMS KV format 'i8:i4mr' (+RHT_128) is supported via split "
            "compile_mimo_qkv_post_aot, not fused compile_mimo_producer_aot"
        )
    if fp8_only is not None:
        return _compile_mimo_producer_w8(g, kind, max_rows, fp8_only, kv, kv_group, live_rows=live_rows)
    is_bms = kv in GQA_BMS_FORMATS
    launch = (_ProducerFp8(g, kind, kv, kv_group) if fp8 else _Producer(g, kind, kv=kv, kv_group=kv_group))
    if is_bms:
        channels = launch.post.bms_channels
        if fp8:
            program_launch = _ProducerFp8BmsLive(launch) if live_rows else _ProducerFp8Bms(launch)
        else:
            program_launch = _ProducerBmsLive(launch) if live_rows else _ProducerBms(launch)
        bms_operands = _bms_staging_operands(g, kind, kv)
        bms_scalars = _bms_staging_scalars(channels)
        validate_scalars = _bms_scalar_validator(channels)
    else:
        program_launch = (_ProducerFp8Live(launch) if fp8 else _ProducerLive(launch)) if live_rows else launch
        bms_operands = ()
        bms_scalars = ()
        validate_scalars = None
    h, n, r = g.hidden, g.heads, g.record_elems(kind)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("cos_sin", torch.float32, "[P,64]", align=4),
        Operand("w_qkv", torch.bfloat16, f"[{g.qkv_width(kind)},{h}]"),
        *(fp8_ops("w_qkv", g.qkv_width(kind), h, True) if fp8 else ()),
        _kv_operand("kv_cache", g, kind, kv, "slots", "inout", kv_group),
        Operand("query", torch.bfloat16, f"[rows,{n},{g.qk_head_dim}]", "out"),
        Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch"),
        *bms_operands,
    ), live_rows)
    return compile_program(
        program_launch, name=f"mimo_{kind}_producer", operands=operands,
        scalars=((Scalar("rows"), Scalar("fp8_rows")) if fp8 else (Scalar("rows"),)) + bms_scalars,
        key=(max_rows, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"kind": kind, "hidden": h, "heads": n, "kv_heads": g.kv_heads(kind), "record_elems": r,
                  "max_rows": max_rows, "v_scale": g.v_scale, "rope_theta": g.rope_theta(kind), "fp8_weights": fp8,
                  "qkv_width": g.qkv_width(kind), "k_stride": g.qkv_k_stride, "page_rows": g.page_rows,
                  **_kv_geometry(g, kind, kv, kv_group),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: producer_scratch_bytes(g, kind, rows)},
        doc=__doc__,
        **({"validate_scalars": validate_scalars} if validate_scalars is not None else {}),
    )


class _FullAttention:
    def __init__(self, g: MiMoGeometry, route: str, max_splits: int, kv: str = "bf16", kv_group: int | None = None,
                 *, decode_capacity: int = 0):
        self.g, self.route = g, route
        decode = route == "decode"
        self.attn = MimoGqaAttention(
            heads=g.heads, kv_heads=g.full_kv_heads, tokens=1 if decode else prefill_tokens(g, "full"),
            window=0, paged=True, sink=False, direct=not decode, softmax_scale=g.softmax_scale,
            page_rows=g.page_rows, ring_rows=g.ring_rows, head=g.qk_head_dim, v_head=g.v_head_dim,
            decode_capacity=decode_capacity, kv8=_KV8.get(kv), kv_group=_group(kv, kv_group),
            kv_int=kv if kv in GQA_ALL_INT_FORMATS else None)
        self.merge = MimoSplitMerge(heads=g.heads, v_head=g.v_head_dim, sink=False) if decode else None
        self.max_splits = int(max_splits)

    def key(self) -> tuple:
        return (self.attn.key(), self.route, self.max_splits)

    @cute.jit
    def run(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
            out: cute.Pointer, scratch: cute.Pointer, rows: Int32, table_stride: Int32, splits: Int32,
            stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        base = Int64(scratch.toint())
        partials = cute.make_ptr(cutlass.Float32, base, cute.AddressSpace.gmem, assumed_align=16)
        lse_off = base + (Int64(rows) * Int64(self.max_splits * self.g.heads * self.g.v_head_dim * 4)
                          + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)
        lse = cute.make_ptr(cutlass.Float32, lse_off, cute.AddressSpace.gmem, assumed_align=16)
        # Unused SWA operands take any valid address.
        self.attn._launch(q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q, out, partials, lse,
                          rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(self.merge is not None):
            self.merge._launch(partials, lse, q, out, rows, splits, stream, live_rows_ptr=live_rows_ptr)


class _FullAttentionDecode(_FullAttention):
    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, table_stride: Int32, splits: Int32,
                 stream: cuda.CUstream):
        clamped = splits
        if clamped > Int32(self.max_splits):
            clamped = Int32(self.max_splits)
        if clamped < Int32(1):
            clamped = Int32(1)
        self.run(q, kv_cache, positions, page_table, out, scratch, rows, table_stride, clamped, stream)


class _FullAttentionDecodeLive:
    def __init__(self, inner: _FullAttentionDecode):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        clamped = splits
        if clamped > Int32(self.inner.max_splits):
            clamped = Int32(self.inner.max_splits)
        if clamped < Int32(1):
            clamped = Int32(1)
        self.inner.run(q, kv_cache, positions, page_table, out, scratch, rows, table_stride, clamped, stream,
                       live_rows_ptr=live_rows_ptr)


class _FullAttentionPrefill(_FullAttention):
    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, table_stride: Int32,
                 stream: cuda.CUstream):
        self.run(q, kv_cache, positions, page_table, out, scratch, rows, table_stride, Int32(1), stream)


class _FullAttentionDecodeRhtV:
    """MiMo full-attention decode over V-only ``i8:i4mr``: reuses ``MimoGqaAttention(direct=False)``
    with fused ``_RhtMimoSplitMerge128`` inverse before single BF16 store (0 B extra scratch)."""

    def __init__(self, g: MiMoGeometry, max_splits: int, kv_group: int | None = None):
        self.g = g
        self.attn = MimoGqaAttention(
            heads=g.heads, kv_heads=g.full_kv_heads, tokens=1,
            window=0, paged=True, sink=False, direct=False, softmax_scale=g.softmax_scale,
            page_rows=g.page_rows, ring_rows=g.ring_rows, head=g.qk_head_dim, v_head=g.v_head_dim,
            kv8=None, kv_group=_group("i8:i4m", kv_group), kv_int="i8:i4m")
        self.merge = _RhtMimoSplitMerge128(heads=g.heads)
        self.max_splits = int(max_splits)

    def key(self) -> tuple:
        return (self.attn.key(), "decode", self.max_splits, "rht128_v_only", RHT_LAYOUT_VERSION)

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        clamped = splits
        if clamped > Int32(self.max_splits):
            clamped = Int32(self.max_splits)
        if clamped < Int32(1):
            clamped = Int32(1)
        if rows > Int32(0):
            base = Int64(scratch.toint())
            partials = cute.make_ptr(cutlass.Float32, base, cute.AddressSpace.gmem, assumed_align=16)
            lse_off = base + (Int64(rows) * Int64(self.max_splits * self.g.heads * self.g.v_head_dim * 4)
                              + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)
            lse = cute.make_ptr(cutlass.Float32, lse_off, cute.AddressSpace.gmem, assumed_align=16)
            self.attn._launch(q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q,
                              out, partials, lse, rows, table_stride, clamped, stream)
            self.merge._launch(partials, lse, out, v_signs, rows, clamped, stream)


class _FullAttentionPrefillRhtV:
    """MiMo full-attention prefill over V-only ``i8:i4mr``: fuses inverse RHT_128 into
    ``MimoGqaAttention(direct=True)`` epilogue via dead K/V SMEM (0 B extra scratch, 1024 B)."""

    def __init__(self, g: MiMoGeometry, kv_group: int | None = None):
        self.g = g
        self.attn = MimoGqaAttention(
            heads=g.heads, kv_heads=g.full_kv_heads, tokens=prefill_tokens(g, "full"),
            window=0, paged=True, sink=False, direct=True, softmax_scale=g.softmax_scale,
            page_rows=g.page_rows, ring_rows=g.ring_rows, head=g.qk_head_dim, v_head=g.v_head_dim,
            kv8=None, kv_group=_group("i8:i4m", kv_group), kv_int="i8:i4m")

    def key(self) -> tuple:
        return (self.attn.key(), "prefill", 1, "rht128_v_only_direct", RHT_LAYOUT_VERSION)

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, table_stride: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            f32 = cute.make_ptr(cutlass.Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
            self.attn._launch(q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q,
                              out, f32, f32, rows, table_stride, Int32(1), stream,
                              rht_v_signs=v_signs)


class _SwaAttention:
    def __init__(self, g: MiMoGeometry, route: str, kv: str = "bf16", kv_group: int | None = None,
                 *, decode_capacity: int = 0):
        self.g, self.route = g, route
        self.attn = MimoGqaAttention(
            heads=g.heads, kv_heads=g.swa_kv_heads, tokens=1 if route == "decode" else prefill_tokens(g, "swa"),
            window=g.window, paged=False, sink=True, direct=True, softmax_scale=g.softmax_scale,
            page_rows=g.page_rows, ring_rows=g.ring_rows, head=g.qk_head_dim, v_head=g.v_head_dim,
            decode_capacity=decode_capacity, kv8=_KV8.get(kv), kv_group=_group(kv, kv_group),
            kv_int=kv if kv in GQA_INT_FORMATS else None)
        self.commit = MimoRingCommit(record=g.record_elems("swa"), ring_rows=g.ring_rows,
                                     record_bytes=record_bytes(g, "swa", kv, kv_group))

    def key(self) -> tuple:
        return (self.attn.key(), self.route)

    @cute.jit
    def _run(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
             ring_slots: cute.Pointer, seq_first: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        f32 = cute.make_ptr(cutlass.Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        i32 = cute.make_ptr(cutlass.Int32, Int64(seq_first.toint()), cute.AddressSpace.gmem, assumed_align=4)
        self.attn._launch(q, ring, kv_step, positions, i32, ring_slots, seq_first, sinks, out, f32, f32, rows,
                          Int32(0), Int32(1), stream, live_rows_ptr=live_rows_ptr)
        self.commit._launch(kv_step, ring, ring_slots, seq_first, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._run(q, kv_step, ring, positions, ring_slots, seq_first, sinks, out, scratch, rows, stream)


class _SwaAttentionLive:
    def __init__(self, inner: _SwaAttention):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._run(q, kv_step, ring, positions, ring_slots, seq_first, sinks, out, scratch, rows, stream,
                        live_rows_ptr=live_rows_ptr)


class _FullAttentionPrefillWide(_FullAttention):
    """Prefill over 8-bit records: :class:`MimoKvWiden` copies the sequence's keys ``< keys`` to
    BF16 ``kv_wide`` once, then the BF16 prefill attention reads that copy (``contiguous``)."""

    def __init__(self, g: MiMoGeometry, route: str, max_splits: int, kv: str, kv_group: int | None):
        super().__init__(g, route, max_splits)
        self.kv, self.kv_group = kv, _group(kv, kv_group)
        self.attn = MimoGqaAttention(
            heads=g.heads, kv_heads=g.full_kv_heads, tokens=prefill_tokens(g, "full"), window=0, paged=True,
            sink=False, direct=True, softmax_scale=g.softmax_scale, page_rows=g.page_rows, ring_rows=g.ring_rows,
            head=g.qk_head_dim, v_head=g.v_head_dim, contiguous=True)
        self.widen = MimoKvWiden(kv_heads=g.full_kv_heads, kv8=_KV8[kv], kv_group=self.kv_group,
                                 page_rows=g.page_rows, head=g.qk_head_dim, v_head=g.v_head_dim)

    def key(self) -> tuple:
        return (self.attn.key(), self.route, self.kv, self.kv_group, "wide")

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 kv_wide: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32, table_stride: Int32,
                 keys: Int32, stream: cuda.CUstream):
        self.widen(kv_cache, page_table, kv_wide, keys, stream)
        self.run(q, kv_wide, positions, page_table, out, scratch, rows, table_stride, Int32(1), stream)


def compile_mimo_attention_aot(g: MiMoGeometry = MIMO_V2_FLASH, *, kind: str, route: str, max_rows: int,
                               max_splits: int = DEFAULT_MAX_SPLITS, kv: str = "bf16", kv_group: int | None = None,
                               live_rows: bool = False):
    """GQA attention of ``kind`` for ``rows <= max_rows``; see the module docstring (``kv``
    ``"int8"`` / ``"fp8"``: 8-bit records, see ``_mimo_kernels``)."""
    max_rows = _check(kind, max_rows)
    _check_kv(kv, kind)
    is_rht = kv == "i8:i4mr"
    if route not in ("decode", "prefill"):
        raise ValueError("route is 'decode' or 'prefill'")
    if is_rht:
        if live_rows:
            raise ValueError("rotated BMS KV format 'i8:i4mr' (+RHT_128) requires live_rows=False")
        rotated_bms_base_format(kv, g.qk_head_dim, g.v_head_dim)
        if g.v_head_dim != 128:
            raise ValueError(f"MiMo RHT_128 V-only 'i8:i4mr' requires v_head_dim == 128, got {g.v_head_dim}")
    if live_rows and route != "decode":
        raise ValueError("live_rows is supported only for decode mimo_attention programs")
    if not 1 <= int(max_splits) <= MAX_SPLITS:
        raise ValueError(f"max_splits must be in 1..{MAX_SPLITS}")
    n, r = g.heads, g.record_elems(kind)
    q = Operand("q", torch.bfloat16, f"[rows,{n},{g.qk_head_dim}]")
    out = Operand("out", torch.bfloat16, f"[rows,{n},{g.v_head_dim}]", "out")
    scratch = Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch")
    if kind == "full":
        wide = route == "prefill" and kv in ("fp8", "int8")
        if is_rht:
            launch = (_FullAttentionDecodeRhtV(g, max_splits, kv_group)
                      if route == "decode" else _FullAttentionPrefillRhtV(g, kv_group))
            program_launch = launch
        else:
            if route == "decode":
                launch = _FullAttentionDecode(g, route, max_splits, kv, kv_group, decode_capacity=max_rows)
            else:
                cls = _FullAttentionPrefillWide if wide else _FullAttentionPrefill
                launch = cls(g, route, max_splits, kv, kv_group)
            program_launch = _FullAttentionDecodeLive(launch) if live_rows else launch
        operands = (q, _kv_operand("kv_cache", g, kind, kv, f"pages*{g.page_rows}", "in", kv_group),
                    Operand("positions", torch.int64, "[rows]", align=8),
                    Operand("page_table", torch.int32, "[rows|1,table_stride]", align=4))
        if wide:
            operands += (Operand("kv_wide", torch.bfloat16, f"[keys,{r}]", "out"),)
        operands += (out, scratch)
        if is_rht:
            operands += (Operand("v_signs", torch.int32, "[4]", align=4),)
        scalars = (Scalar("rows"), Scalar("table_stride"))
        if route == "decode":
            scalars += (Scalar("splits"),)
        if wide:
            scalars += (Scalar("keys", note="the sequence's last row position + 1 (keys widened into kv_wide)"),)
    else:
        launch = _SwaAttention(g, route, kv, kv_group, decode_capacity=max_rows if route == "decode" else 0)
        program_launch = _SwaAttentionLive(launch) if live_rows else launch
        operands = (q, _kv_operand("kv_step", g, kind, kv, "rows", "in", kv_group),
                    _kv_operand("ring", g, kind, kv, f"rings*{g.ring_rows}", "inout", kv_group),
                    Operand("positions", torch.int64, "[rows]", align=8),
                    Operand("ring_slots", torch.int64, "[rows]", align=8),
                    Operand("seq_first", torch.int32, "[rows]", align=4),
                    Operand("sinks", torch.bfloat16, f"[{n}]", align=2), out, scratch)
        scalars = (Scalar("rows"),)
    operands = with_live_rows(operands, live_rows)
    return compile_program(
        program_launch, name=f"mimo_{kind}_attention", operands=operands, scalars=scalars,
        key=(max_rows, kind, route, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"kind": kind, "route": route, "heads": n, "kv_heads": g.kv_heads(kind), "record_elems": r,
                  "max_rows": max_rows, "window": g.window if kind == "swa" else 0, "ring_rows": g.ring_rows,
                  "page_rows": g.page_rows, "max_splits": int(max_splits) if kind == "full" and route == "decode"
                  else 1, "rows_per_cta": launch.attn.tokens, **_kv_geometry(g, kind, kv, kv_group),
                  **({"inverse_fused": True} if is_rht else {}),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: attention_scratch_bytes(g, kind, route, rows, max_splits)},
        doc=__doc__,
    )


class _Output:
    def __init__(self, g: MiMoGeometry, fp8: bool = False):
        self.fp8 = bool(fp8)
        self.o = _Fp8Switch(g.hidden, g.heads * g.v_head_dim, fp8=True, row_scales=True) if fp8 \
            else glm_projection(g.hidden, g.heads * g.v_head_dim)

    def key(self) -> tuple:
        return (self.o.key(), self.fp8)

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_o: cute.Pointer, out: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.o(attn, w_o, out, rows, stream)


class _OutputLive:
    def __init__(self, inner: _Output):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_o: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner.o(attn, w_o, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _OutputFp8(_Output):
    def __init__(self, g: MiMoGeometry):
        super().__init__(g, fp8=True)

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_o: cute.Pointer, w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer,
                 out: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.o(attn, w_o, w_o_fp8, w_o_scale, out, rows, fp8_rows, stream)


class _OutputFp8Live:
    def __init__(self, inner: _OutputFp8):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_o: cute.Pointer, w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 stream: cuda.CUstream):
        self.inner.o(attn, w_o, w_o_fp8, w_o_scale, out, rows, fp8_rows, stream, live_rows_ptr=live_rows_ptr)


class _OutputW8:
    def __init__(self, g: MiMoGeometry, max_rows: int, prefill: bool):
        self.o = mimo_w8(g.hidden, g.heads * g.v_head_dim, int(max_rows) if prefill else None)

    def key(self) -> tuple:
        return self.o.key()

    @cute.jit
    def body(self, attn: cute.Pointer, w_o_fp8: cute.Pointer, scale: cute.Pointer, out: cute.Pointer,
             scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream,
             live_rows_ptr: cute.Pointer | None = None):
        self.o(attn, w_o_fp8, scale, out, rows, fp8_rows, Int64(scratch.toint()), stream,
               live_rows_ptr=live_rows_ptr)


class _OutputW8Decode(_OutputW8):
    @cute.jit
    def __call__(self, attn: cute.Pointer, w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(attn, w_o_fp8, w_o_scale, out, scratch, rows, fp8_rows, stream)


class _OutputW8DecodeLive:
    def __init__(self, inner: _OutputW8Decode):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, fp8_rows: Int32,
                 stream: cuda.CUstream):
        self.inner.body(attn, w_o_fp8, w_o_scale, out, scratch, rows, fp8_rows, stream, live_rows_ptr=live_rows_ptr)


class _OutputW8Prefill(_OutputW8):
    @cute.jit
    def __call__(self, attn: cute.Pointer, w_o_fp8: cute.Pointer, w_o_kscale: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, fp8_rows: Int32, stream: cuda.CUstream):
        self.body(attn, w_o_fp8, w_o_kscale, out, scratch, rows, fp8_rows, stream)


def compile_mimo_o_aot(g: MiMoGeometry = MIMO_V2_FLASH, *, max_rows: int, fp8: bool = False,
                       fp8_only: str | None = None, live_rows: bool = False):
    """o_proj for ``rows <= max_rows``; see the module docstring (``fp8``: the
    E4M3 per-row-scaled copy for decode rows; ``fp8_only``: ``"decode"`` or
    ``"prefill"`` over one E4M3 weight, with no BF16 weight operand).

    FP8-only prefill uses W8A16 when ``fp8_rows=0``. A nonzero value enables
    activation quantization, which requires its own model quality gate.
    """
    max_rows = _check("full", max_rows)
    if fp8_only is not None:
        from ._fp8_weights import check_w8_mode, fp8_only_operands

        prefill = check_w8_mode(fp8_only) == "prefill"
        if live_rows and prefill:
            raise ValueError("live_rows is supported only for decode mimo_o programs")
        launch = (_OutputW8Prefill if prefill else _OutputW8Decode)(g, max_rows, prefill)
        program_launch = _OutputW8DecodeLive(launch) if live_rows else launch
        h, w = g.hidden, g.heads * g.v_head_dim
        return compile_program(
            program_launch, name="mimo_o",
            operands=with_live_rows((Operand("attn", torch.bfloat16, f"[rows,{w}]"),
                      *fp8_only_operands("w_o", h, w, row_scales=True, prefill=prefill),
                      Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
                      Operand("scratch", torch.uint8, "[o_scratch_bytes]", "scratch")), live_rows),
            scalars=(Scalar("rows"), Scalar("fp8_rows")),
            key=(max_rows, fp8_only, launch.key()) + (("live_rows",) if live_rows else ()),
            geometry={"hidden": h, "width": w, "max_rows": max_rows, "fp8_weights": "only", "mode": fp8_only,
                      **({"live_rows": True} if live_rows else {})},
            scratch={"scratch": lambda rows: mimo_w8_scratch_bytes(w, rows, prefill)}, doc=__doc__,
        )
    launch = _OutputFp8(g) if fp8 else _Output(g)
    program_launch = (_OutputFp8Live(launch) if fp8 else _OutputLive(launch)) if live_rows else launch
    h, w = g.hidden, g.heads * g.v_head_dim
    return compile_program(
        program_launch, name="mimo_o",
        operands=with_live_rows((Operand("attn", torch.bfloat16, f"[rows,{w}]"),
                  Operand("w_o", torch.bfloat16, f"[{h},{w}]"),
                  *(fp8_ops("w_o", h, w, True) if fp8 else ()),
                  Operand("out", torch.bfloat16, f"[rows,{h}]", "out")), live_rows),
        scalars=(Scalar("rows"), Scalar("fp8_rows")) if fp8 else (Scalar("rows"),),
        key=(max_rows, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "width": w, "max_rows": max_rows, "fp8_weights": fp8,
                  **({"live_rows": True} if live_rows else {})}, doc=__doc__,
    )


def _mimo_seal_prefix(g: MiMoGeometry, prefix: str | None) -> str:
    if prefix is not None:
        return prefix
    if g.name == "mimo_v2_pro" or g.hidden == 6144:
        if g.full_kv_heads == 8:
            return "mimop"
        if g.full_kv_heads == 4:
            return "mimop2"
        raise ValueError(
            f"no MiMo Pro BMS seal prefix for full_kv_heads={g.full_kv_heads}; pass prefix="
        )
    if g.full_kv_heads == 4:
        return "mimof"
    if g.full_kv_heads == 2:
        return "mimof2"
    raise ValueError(
        f"no MiMo Flash BMS seal prefix for full_kv_heads={g.full_kv_heads}; pass prefix="
    )


def compile_mimo_bms_seal_aot(
    g: MiMoGeometry = MIMO_V2_FLASH,
    *,
    kv: str = "i4m",
    from_launch_rows: bool = False,
    prefix: str | None = None,
    name: str | None = None,
):
    """Compile a MiMo-V2 full-attention BMS page sealer (``mimo{f,p}[2]_bms_seal[_from]_kv_*``).

    Delegates directly to :mod:`b12x.integration.cuteafd.gqa_bms_seal` (and #403's shared
    ``_GqaBmsSealKernel``) for unequal K/V head dims (``k_dim=192``, ``v_dim=128``).
    """
    if kv in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv!r} (+RHT_128) reuses unrotated sealers and is not supported in MiMo BMS sealers"
        )
    _check_kv(kv, "full")
    if kv not in GQA_BMS_FORMATS:
        raise ValueError(f"MiMo BMS sealer requires one of {GQA_BMS_FORMATS}, got {kv!r}")
    if g.page_rows != KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"MiMo BMS sealer requires page_rows == {KV_BMS_SEAL_ROWS}, got {g.page_rows}"
        )
    fam = _mimo_seal_prefix(g, prefix)
    suffix = "_kv_" + kv.replace(":", "_")
    stem = f"{fam}_bms_seal_from" if from_launch_rows else f"{fam}_bms_seal"
    resolved_name = f"{stem}{suffix}" if name is None else name
    compiler = compile_gqa_bms_seal_from_launch_rows_aot if from_launch_rows else compile_gqa_bms_seal_aot
    return compiler(
        kv_heads=g.full_kv_heads,
        k_dim=g.qk_head_dim,
        v_dim=g.v_head_dim,
        kv_format=kv,
        name=resolved_name,
    )


def compile_mimo_bms_seal_from_aot(
    g: MiMoGeometry = MIMO_V2_FLASH,
    *,
    kv: str = "i4m",
    prefix: str | None = None,
    name: str | None = None,
):
    """Compile the MiMo-V2 ``BmsLaunchRows`` prefill sealer (``mimo{f,p}[2]_bms_seal_from_kv_*``)."""
    return compile_mimo_bms_seal_aot(
        g, kv=kv, from_launch_rows=True, prefix=prefix, name=name
    )


def mimo_bms_seal_programs(g: MiMoGeometry = MIMO_V2_FLASH, *, prefix: str | None = None) -> dict:
    """Opt-in MiMo-V2 full-attention BMS seal program builders keyed by canonical export name."""
    fam = _mimo_seal_prefix(g, prefix)
    out = {}
    for kv in ("i4m", "i8:i4m"):
        suffix = "_kv_" + kv.replace(":", "_")
        out[f"{fam}_bms_seal{suffix}"] = partial(
            compile_mimo_bms_seal_aot, g, kv=kv, from_launch_rows=False, prefix=fam
        )
        out[f"{fam}_bms_seal_from{suffix}"] = partial(
            compile_mimo_bms_seal_aot, g, kv=kv, from_launch_rows=True, prefix=fam
        )
    return out


def compile_mimo_head_fp8_aot(g: MiMoGeometry = MIMO_V2_FLASH, *, live_rows: bool = False):
    """FP32 logits of up to 16 decode rows over the E4M3 LM head; see the module docstring."""
    h, v = g.hidden, g.vocab_size
    launch = _HeadFp8(v, h)
    program_launch = _HeadFp8Live(launch) if live_rows else launch
    return compile_program(
        program_launch, name="mimo_head_fp8",
        operands=with_live_rows((Operand("x", torch.bfloat16, f"[rows,{h}]"),
                  Operand("w_fp8", torch.float8_e4m3fn, f"[{v},{h}]"),
                  Operand("scale", torch.float32, f"[{v},{h // 128}]", align=4),
                  Operand("logits", torch.float32, f"[rows,{v}]", "out")), live_rows),
        scalars=(Scalar("rows"),), key=(v, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "vocab": v, "max_rows": FP8_ROWS,
                  **({"live_rows": True} if live_rows else {})}, doc=__doc__,
    )
