"""Native AOT CuTe DSL attention pipeline for Muse-Glimmer-1.5-30B (``muse_glimmer``).

Implements D128 16:1 GQA attention (``MuseGlimmerGqaAttention``, extending
``MimoGqaAttention``), weightless QK-norm + split-half D128 RoPE / NoPE + KV
record writer, SWA circular-ring commit, elementwise sigmoid attention output
gate, and BMS page sealer delegation for both TP1 (32 Q / 2 KV heads) and TP2
(16 Q / 1 KV head).

Invariants:
- All pool-scaled KV/staging/output offsets use strict ``Int64`` arithmetic.
- Every route uses one query row per CTA (``tokens=1``) with ``tile_m=16``
  matching the exact 16:1 GQA group width: decode, verify, single-sequence
  prefill, and packed multi-sequence prefill are row-independent, and per-row
  split counts depend solely on each row's own ``position`` and static compile
  constants (never on batch row count).
- Zero live request quantities enter compile/cache keys; programs allocate
  nothing and perform zero host synchronization at launch.
- Full-attention layers (``kind="full"``) support all 9 Muse-Glimmer KV formats
  (``bf16``, ``fp8``, ``i8``, ``i8:i4``, ``i4``, ``i8:i4m``, ``i4m``,
  ``i8:i4mr``, ``i4mr``) on 64-token pages; sliding-window layers
  (``kind="swa"``, ``window=2048``) support ``bf16``, ``fp8``, and ``i8`` on
  page-aligned circular rings (default ``ring_rows=2112``).
"""

from __future__ import annotations

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2,
    st_global_v4_u32,
)
from b12x.attention._shared.gqa_bms_rht128 import (
    rht_bms_head_strided32,
    rotated_bms_base_format,
    rotated_bms_rotates_k,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS,
    GQA_BMS_FORMATS,
    integer_bms_channels,
    integer_page_layout,
    integer_record_layout,
    store_bms_open_head_strided32,
    store_int_head_strided32,
    zero_record_pad,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    KV_INT_LAYOUT_VERSION,
    zero_bms_page_headers,
)
from b12x.attention._shared.rht128 import RHT_BLOCK, RHT_LAYOUT_VERSION
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._common import (
    MUSE_GLIMMER,
    MUSE_GLIMMER_TP2,
    AotProgram,
    MuseGlimmerGeometry,
    Operand,
    Scalar,
    compile_program,
)
from ._glm_kernels import _bf16, _fp8_scale, _warp_max, _warp_sum
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._mimo_kernels import (
    MAX_SPLITS,
    MimoGqaAttention,
    MimoRingCommit,
    MimoRowSplitMerge,
    _RhtRowSplitMerge128,
    fp8_record_bytes,
)
from ._qwen4_kernels import _sigmoid
from .gqa_bms_seal import (
    compile_gqa_bms_seal_aot,
    compile_gqa_bms_seal_from_launch_rows_aot,
    validate_launch_rows_stride,
    validate_staging_slot_stride,
)
from .pointwise import _add, _mul, _sqrt_rn, _view

__all__ = [
    "DEFAULT_DECODE_MAX_SPLITS",
    "DEFAULT_DECODE_SPLIT_CHUNK",
    "FULL_KV_FORMATS",
    "MUSE_GLIMMER",
    "MUSE_GLIMMER_TP2",
    "MuseGlimmerGeometry",
    "MuseGlimmerGqaAttention",
    "ROTATED_BMS_KV_FORMATS",
    "SWA_KV_FORMATS",
    "attention_scratch_bytes",
    "compile_muse_glimmer_attention_aot",
    "compile_muse_glimmer_attn_gate_aot",
    "compile_muse_glimmer_bms_seal_aot",
    "compile_muse_glimmer_bms_seal_from_aot",
    "compile_muse_glimmer_qk_norm_rope_aot",
    "compile_muse_glimmer_swa_commit_aot",
    "muse_glimmer_bms_seal_programs",
    "page_stride_bytes",
    "record_bytes",
    "rotary_tables",
]

_ALIGN = 1024
DEFAULT_DECODE_MAX_SPLITS = 32
DEFAULT_DECODE_SPLIT_CHUNK = 1024
POINTWISE_MAX_LIVE_CTAS = 2048

ROTATED_BMS_KV_FORMATS = ("i8:i4mr", "i4mr")
FULL_KV_FORMATS = ("bf16", "fp8", "i8", "i8:i4", "i4", "i8:i4m", "i4m", "i8:i4mr", "i4mr")
SWA_KV_FORMATS = ("bf16", "fp8", "i8")


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


def _validate_geometry(g: MuseGlimmerGeometry) -> MuseGlimmerGeometry:
    if not isinstance(g, MuseGlimmerGeometry):
        raise ValueError(f"expected MuseGlimmerGeometry, got {type(g).__name__}")
    return g


def _base_kv(kv_cache: str) -> str:
    if kv_cache in ROTATED_BMS_KV_FORMATS:
        return rotated_bms_base_format(kv_cache, 128, 128)
    return kv_cache


def _check_kv(kind: str, kv_cache: str) -> str:
    if kind not in ("full", "swa"):
        raise ValueError(f"Muse-Glimmer attention kind must be 'full' or 'swa', got {kind!r}")
    allowed = FULL_KV_FORMATS if kind == "full" else SWA_KV_FORMATS
    if kv_cache not in allowed:
        raise ValueError(
            f"Muse-Glimmer {kind} attention does not support kv_cache={kv_cache!r}; "
            f"supported: {allowed}"
        )
    return kv_cache


def _resolve_ring_rows(g: MuseGlimmerGeometry, ring_rows: int | None) -> int:
    resolved = g.ring_rows if ring_rows is None else int(ring_rows)
    if resolved < g.window or resolved % g.page_rows != 0:
        raise ValueError(
            f"Muse-Glimmer ring_rows must be a multiple of {g.page_rows} and >= {g.window}, "
            f"got {resolved}"
        )
    return resolved


def rotary_tables(
    positions: torch.Tensor, *, theta: float = MUSE_GLIMMER.rope_theta
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Muse-Glimmer BF16 ``(cos, sin)`` tables ``[..., 64]`` matching CPU F32 ``inv_freq``.

    Computes ``inv_freq[i] = 1.0 / (theta ** (2 * i / 128))`` in CPU FP32 to match
    ``MuseGlimmerTextRotaryEmbedding`` bit-for-bit across 1M-token contexts.
    """
    pair = torch.arange(0, 64, dtype=torch.float32, device="cpu")
    inv_freq = 1.0 / (float(theta) ** ((2.0 * pair) / 128.0))
    angles = positions.to(device="cpu", dtype=torch.float32).unsqueeze(-1) * inv_freq
    cos = angles.cos().to(dtype=torch.bfloat16, device=positions.device)
    sin = angles.sin().to(dtype=torch.bfloat16, device=positions.device)
    return cos, sin


def record_bytes(
    g: MuseGlimmerGeometry = MUSE_GLIMMER, kind: str = "full", kv_cache: str = "bf16"
) -> int:
    """Bytes of one token's physical KV record (matches ``text.cu`` ``record_stride``)."""
    _validate_geometry(g)
    _check_kv(kind, kv_cache)
    base_kv = _base_kv(kv_cache)
    if base_kv == "bf16":
        return g.record_elems * 2
    if base_kv == "fp8":
        return fp8_record_bytes(g.kv_heads, 0, g.head_dim, g.head_dim)
    return integer_record_layout(
        g.kv_heads, g.head_dim, g.head_dim, base_kv, swa=(kind == "swa")
    ).record_bytes


def page_stride_bytes(
    g: MuseGlimmerGeometry = MUSE_GLIMMER, kind: str = "full", kv_cache: str = "bf16"
) -> int:
    """Bytes of one 64-token physical KV page (includes 4 ``sealkv_i4`` headers for BMS)."""
    _validate_geometry(g)
    _check_kv(kind, kv_cache)
    base_kv = _base_kv(kv_cache)
    if base_kv in GQA_BMS_FORMATS:
        return integer_page_layout(
            g.kv_heads, g.head_dim, g.head_dim, base_kv, page_rows=g.page_rows, swa=False
        ).page_stride_bytes
    return g.page_rows * record_bytes(g, kind, kv_cache)


def attention_scratch_bytes(
    g: MuseGlimmerGeometry = MUSE_GLIMMER, rows: int = 1, max_splits: int = 1
) -> int:
    """Scratch bytes for ``rows`` rows: 1024 B when single-split, else FP32 partials + LSE."""
    _validate_geometry(g)
    if int(max_splits) <= 1:
        return _ALIGN
    r = max(int(rows), 1)
    s = int(max_splits)
    return _align(r * s * g.heads * g.head_dim * 4) + _align(r * s * g.heads * 4)


def _kv_geometry(g: MuseGlimmerGeometry, kind: str, kv_cache: str) -> dict:
    base_kv = _base_kv(kv_cache)
    out: dict = {
        "kv_cache": kv_cache,
        "record_bytes": record_bytes(g, kind, kv_cache),
    }
    if base_kv == "fp8":
        out.update({"kv_group": 0, "key_scales": 1, "value_scales": 1})
    elif base_kv in GQA_ALL_INT_FORMATS:
        layout = integer_record_layout(
            g.kv_heads, g.head_dim, g.head_dim, base_kv, swa=(kind == "swa")
        )
        out.update(
            {
                "kv_group": 64,
                "kv_layout_version": KV_INT_LAYOUT_VERSION,
                "k_format": layout.k_fmt,
                "v_format": layout.v_fmt,
                "key_scales": layout.k_groups_per_head,
                "value_scales": layout.v_groups_per_head,
            }
        )
        if base_kv in GQA_BMS_FORMATS:
            page_layout = integer_page_layout(
                g.kv_heads, g.head_dim, g.head_dim, base_kv, page_rows=g.page_rows, swa=False
            )
            channels = integer_bms_channels(layout)
            out.update(
                {
                    "bms_version": KV_BMS_PAGE_VERSION,
                    "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                    "page_rows": g.page_rows,
                    "header_bytes": page_layout.header_bytes,
                    "page_stride_bytes": page_layout.page_stride_bytes,
                    "staging_channels": channels,
                    "staging_row_bytes": channels * 2,
                }
            )
            if kv_cache in ROTATED_BMS_KV_FORMATS:
                out.update(
                    {
                        "base_layout": base_kv,
                        "rht_layout_version": RHT_LAYOUT_VERSION,
                        "rht_block": RHT_BLOCK,
                        "rotates_k": rotated_bms_rotates_k(kv_cache),
                    }
                )
    return out


# ---------------------------------------------------------------------------
# D128 16:1 GQA Attention (MimoGqaAttention specialization)
# ---------------------------------------------------------------------------


class MuseGlimmerGqaAttention(MimoGqaAttention):
    """D128 16:1 GQA specialization of :class:`MimoGqaAttention` for Muse-Glimmer.

    - Enables ``use_dec_k_row_strided`` for ``k_fmt == "i8"`` (eliminates the
      8 KiB ``s_k_raw`` buffer so ``i8`` full and SWA stay within 2 CTAs/SM).
    - Uses ``kv_warps=2`` (``tile_n=32``) on ``fp8`` records so register usage
      drops from 255 (spilling) to 132..186 with 0 stack/local spills and up to
      3 CTAs/SM occupancy.
    - Always runs one query row per CTA (``tokens=1``, ``tile_m=16 == group``),
      preserving strict per-row independence across decode, verify, and packed
      multi-sequence prefill.
    """

    use_dec_k_row_strided = True

    def __init__(
        self,
        g: MuseGlimmerGeometry,
        *,
        kind: str,
        kv_cache: str = "bf16",
        ring_rows: int | None = None,
        per_row_splits: bool = False,
        split_chunk: int = 0,
        split_cap: int = 0,
    ):
        _validate_geometry(g)
        _check_kv(kind, kv_cache)
        resolved_ring = _resolve_ring_rows(g, ring_rows)
        base_kv = _base_kv(kv_cache)
        is_fp8 = base_kv == "fp8"
        is_int = base_kv in GQA_ALL_INT_FORMATS
        super().__init__(
            heads=g.heads,
            kv_heads=g.kv_heads,
            tokens=1,
            window=g.window if kind == "swa" else 0,
            paged=(kind == "full"),
            sink=False,
            direct=not per_row_splits,
            softmax_scale=g.softmax_scale,
            page_rows=g.page_rows,
            ring_rows=resolved_ring,
            head=g.head_dim,
            v_head=g.head_dim,
            kv_warps=2 if is_fp8 else 4,
            kv8="e4m3" if is_fp8 else None,
            kv_group=0 if is_fp8 else 64,
            kv_int=base_kv if is_int else None,
            per_row_splits=per_row_splits,
            split_chunk=split_chunk if per_row_splits else 0,
            split_cap=split_cap if per_row_splits else 0,
        )

    def key(self) -> tuple:
        return super().key() + ("muse_glimmer_d128_v1",)


class _FullAttention:
    def __init__(
        self,
        g: MuseGlimmerGeometry,
        kv_cache: str,
        max_splits: int,
        split_chunk: int,
    ):
        self.g = g
        self.heads = g.heads
        self.max_splits = int(max_splits)
        self.is_rht = kv_cache in ROTATED_BMS_KV_FORMATS
        per_row = self.max_splits > 1
        self.attn = MuseGlimmerGqaAttention(
            g,
            kind="full",
            kv_cache=kv_cache,
            per_row_splits=per_row,
            split_chunk=split_chunk,
            split_cap=self.max_splits if per_row else 0,
        )
        if per_row:
            if self.is_rht:
                self.merge = _RhtRowSplitMerge128(
                    heads=g.heads, split_chunk=split_chunk, split_cap=self.max_splits
                )
            else:
                self.merge = MimoRowSplitMerge(
                    heads=g.heads,
                    v_head=g.head_dim,
                    split_chunk=split_chunk,
                    split_cap=self.max_splits,
                )
        else:
            self.merge = None

    @cute.jit
    def run(
        self,
        q: cute.Pointer,
        kv_cache: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        splits: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        v_signs: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(self.merge is not None):
                depth = splits
                if (depth < Int32(1)) | (depth > Int32(self.max_splits)):
                    depth = Int32(self.max_splits)
                base = Int64(scratch.toint())
                size = Int64(rows) * Int64(self.max_splits * self.heads * 128 * 4)
                partial = cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16)
                lse = cute.make_ptr(
                    Float32,
                    base + ((size + Int64(1023)) // Int64(1024)) * Int64(1024),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                if cutlass.const_expr(v_signs is not None):
                    self.attn._launch(
                        q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q,
                        out, partial, lse, rows, table_stride, depth, stream,
                        live_rows_ptr=live_rows_ptr, rht_v_signs=v_signs,
                    )
                    self.merge._launch(
                        partial, lse, positions, out, v_signs, rows, depth, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
                else:
                    self.attn._launch(
                        q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q,
                        out, partial, lse, rows, table_stride, depth, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
                    self.merge._launch(
                        partial, lse, positions, out, rows, depth, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
            else:
                f32 = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
                if cutlass.const_expr(v_signs is not None):
                    self.attn._launch(
                        q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q,
                        out, f32, f32, rows, table_stride, Int32(1), stream,
                        live_rows_ptr=live_rows_ptr, rht_v_signs=v_signs,
                    )
                else:
                    self.attn._launch(
                        q, kv_cache, kv_cache, positions, page_table, page_table, page_table, q,
                        out, f32, f32, rows, table_stride, Int32(1), stream,
                        live_rows_ptr=live_rows_ptr,
                    )


class _FullPrefill(_FullAttention):
    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        kv_cache: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        stream: cuda.CUstream,
    ):
        self.run(q, kv_cache, positions, page_table, out, scratch, rows, table_stride, Int32(1), stream)


class _FullPrefillRht(_FullAttention):
    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        kv_cache: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        v_signs: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        stream: cuda.CUstream,
    ):
        self.run(
            q, kv_cache, positions, page_table, out, scratch, rows, table_stride, Int32(1), stream,
            v_signs=v_signs,
        )


class _FullDecode(_FullAttention):
    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        kv_cache: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ):
        self.run(q, kv_cache, positions, page_table, out, scratch, rows, table_stride, splits, stream)


class _FullDecodeLive:
    def __init__(self, inner: _FullDecode):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        kv_cache: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ):
        self.inner.run(
            q, kv_cache, positions, page_table, out, scratch, rows, table_stride, splits, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _FullDecodeRht(_FullAttention):
    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        kv_cache: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        v_signs: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ):
        self.run(
            q, kv_cache, positions, page_table, out, scratch, rows, table_stride, splits, stream,
            v_signs=v_signs,
        )


class _FullDecodeRhtLive:
    def __init__(self, inner: _FullDecodeRht):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        kv_cache: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        v_signs: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ):
        self.inner.run(
            q, kv_cache, positions, page_table, out, scratch, rows, table_stride, splits, stream,
            live_rows_ptr=live_rows_ptr, v_signs=v_signs,
        )


class _SwaAttention:
    def __init__(
        self,
        g: MuseGlimmerGeometry,
        ring_rows: int,
        kv_cache: str,
        max_splits: int,
        split_chunk: int,
    ):
        self.g = g
        self.heads = g.heads
        self.max_splits = int(max_splits)
        per_row = self.max_splits > 1
        self.attn = MuseGlimmerGqaAttention(
            g,
            kind="swa",
            kv_cache=kv_cache,
            ring_rows=ring_rows,
            per_row_splits=per_row,
            split_chunk=split_chunk,
            split_cap=self.max_splits if per_row else 0,
        )
        self.merge = (
            MimoRowSplitMerge(
                heads=g.heads,
                v_head=g.head_dim,
                split_chunk=split_chunk,
                split_cap=self.max_splits,
                window=g.window,
            )
            if per_row
            else None
        )

    @cute.jit
    def _launch(
        self,
        q: cute.Pointer,
        kv_step: cute.Pointer,
        ring: cute.Pointer,
        positions: cute.Pointer,
        ring_slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(self.merge is not None):
                base = Int64(scratch.toint())
                size = Int64(rows) * Int64(self.max_splits * self.heads * 128 * 4)
                partial = cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16)
                lse = cute.make_ptr(
                    Float32,
                    base + ((size + Int64(1023)) // Int64(1024)) * Int64(1024),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                self.attn._launch(
                    q, ring, kv_step, positions, seq_first, ring_slots, seq_first, q,
                    out, partial, lse, rows, Int32(0), Int32(self.max_splits), stream,
                    live_rows_ptr=live_rows_ptr,
                )
                self.merge._launch(
                    partial, lse, positions, out, rows, Int32(self.max_splits), stream,
                    live_rows_ptr=live_rows_ptr,
                )
            else:
                f32 = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
                self.attn._launch(
                    q, ring, kv_step, positions, seq_first, ring_slots, seq_first, q,
                    out, f32, f32, rows, Int32(0), Int32(1), stream,
                    live_rows_ptr=live_rows_ptr,
                )

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        kv_step: cute.Pointer,
        ring: cute.Pointer,
        positions: cute.Pointer,
        ring_slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q, kv_step, ring, positions, ring_slots, seq_first, out, scratch, rows, stream)


class _SwaAttentionLive:
    def __init__(self, inner: _SwaAttention):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        kv_step: cute.Pointer,
        ring: cute.Pointer,
        positions: cute.Pointer,
        ring_slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q, kv_step, ring, positions, ring_slots, seq_first, out, scratch, rows, stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_muse_glimmer_attention_aot(
    g: MuseGlimmerGeometry = MUSE_GLIMMER,
    *,
    kind: str,
    route: str,
    max_rows: int = 4096,
    ring_rows: int | None = None,
    kv_cache: str = "bf16",
    max_splits: int = 1,
    split_chunk: int = 0,
    live_rows: bool = False,
) -> AotProgram:
    """Compile Muse-Glimmer D128 GQA attention (``kind="full"|"swa"``, ``route="prefill"|"decode"``).

    With ``max_splits > 1`` (decode route only), each row independently computes its
    split count via ``row_split_count(position, max_splits, split_chunk, window)``;
    1-split rows take the exact single-scan direct path (bit-identical to prefill),
    while longer rows reduce in split order through ``MimoRowSplitMerge`` (or
    ``_RhtRowSplitMerge128`` for ``i4mr`` / ``i8:i4mr``).
    """
    _validate_geometry(g)
    _validate_live_rows(live_rows)
    _check_kv(kind, kv_cache)
    if route not in ("prefill", "decode"):
        raise ValueError(f"route must be 'prefill' or 'decode', got {route!r}")
    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    if live_rows and route != "decode":
        raise ValueError("live_rows is supported only for decode muse_glimmer_attention programs")
    resolved_ring = _resolve_ring_rows(g, ring_rows)
    max_splits = int(max_splits)
    split_chunk = int(split_chunk)
    if not 1 <= max_splits <= MAX_SPLITS or (max_splits > 1 and (route != "decode" or split_chunk <= 0)):
        raise ValueError(
            f"Muse-Glimmer per-row splits require route='decode', max_splits in 1..{MAX_SPLITS}, "
            "and positive split_chunk"
        )
    if kind == "swa" and max_splits > 1:
        max_splits = min(max_splits, (g.window + split_chunk - 1) // split_chunk)
    if max_splits == 1:
        split_chunk = 0
    if max_splits > 1 and not live_rows and max_rows > 65535:
        raise ValueError(
            f"Non-live split Muse-Glimmer attention uses CUDA gridDim.y=rows and requires "
            f"max_rows <= 65535 (got {max_rows}); pass live_rows=True for larger capacities"
        )

    base_kv = _base_kv(kv_cache)
    is_bms = base_kv in GQA_BMS_FORMATS
    is_rht = kv_cache in ROTATED_BMS_KV_FORMATS
    rec_bytes = record_bytes(g, kind, kv_cache)
    dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
    rec_width = rec_bytes // 2 if kv_cache == "bf16" else rec_bytes
    q = Operand("q", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]")
    positions = Operand("positions", torch.int64, "[rows]", align=8)
    out = Operand("out", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]", "out")
    scratch = Operand(
        "scratch",
        torch.uint8,
        "[attention_scratch_bytes]" if max_splits > 1 else "[1024]",
        "scratch",
    )

    if kind == "full":
        if route == "decode":
            cls = _FullDecodeRht if is_rht else _FullDecode
            inner = cls(g, kv_cache, max_splits, split_chunk)
            launch = (_FullDecodeRhtLive(inner) if is_rht else _FullDecodeLive(inner)) if live_rows else inner
            scalars = (Scalar("rows"), Scalar("table_stride"), Scalar("splits"))
        else:
            cls = _FullPrefillRht if is_rht else _FullPrefill
            inner = cls(g, kv_cache, max_splits, split_chunk)
            launch = inner
            scalars = (Scalar("rows"), Scalar("table_stride"))
        kv_shape = (
            f"[pages,{page_stride_bytes(g, kind, kv_cache)}]"
            if is_bms
            else f"[pages*{g.page_rows},{rec_width}]"
        )
        ops = (
            q,
            Operand("kv_cache", dtype, kv_shape, "in"),
            positions,
            Operand("page_table", torch.int32, "[rows|1,table_stride]", align=4),
            out,
            scratch,
        )
        if is_rht:
            ops += (Operand("v_signs", torch.int32, "[4]", align=4),)

        def _validate_full(vals, *, _max_rows=max_rows) -> None:
            rows_v, table_stride_v = vals[0], vals[1]
            if not 0 <= int(rows_v) <= _max_rows:
                raise ValueError(f"rows={rows_v} outside 0..{_max_rows}")
            if int(table_stride_v) < 0:
                raise ValueError(f"table_stride must be non-negative, got {table_stride_v}")

        validate_scalars = _validate_full
    else:
        inner = _SwaAttention(g, resolved_ring, kv_cache, max_splits, split_chunk)
        launch = _SwaAttentionLive(inner) if live_rows else inner
        ops = (
            q,
            Operand("kv_step", dtype, f"[rows,{rec_width}]", "in"),
            Operand("ring", dtype, f"[rings*{resolved_ring},{rec_width}]", "in"),
            positions,
            Operand("ring_slots", torch.int64, "[rows]", align=8),
            Operand("seq_first", torch.int32, "[rows]", align=4),
            out,
            scratch,
        )
        scalars = (Scalar("rows"),)

        def _validate_swa(vals, *, _max_rows=max_rows) -> None:
            (rows_v,) = vals
            if not 0 <= int(rows_v) <= _max_rows:
                raise ValueError(f"rows={rows_v} outside 0..{_max_rows}")

        validate_scalars = _validate_swa

    operands = with_live_rows(ops, live_rows)
    merge_key = (inner.merge.key(),) if inner.merge is not None else ()
    return compile_program(
        launch,
        name=f"muse_glimmer_attention_{kind}",
        operands=operands,
        scalars=scalars,
        key=(
            g.heads,
            g.kv_heads,
            g.head_dim,
            kind,
            route,
            max_rows,
            resolved_ring,
            g.window if kind == "swa" else 0,
            kv_cache,
            max_splits,
            split_chunk,
            inner.attn.key(),
            *merge_key,
        )
        + (("live_rows",) if live_rows else ()),
        geometry={
            "heads": g.heads,
            "kv_heads": g.kv_heads,
            "head_dim": g.head_dim,
            "gqa_ratio": g.gqa_ratio,
            "kind": kind,
            "route": route,
            "max_rows": max_rows,
            "page_rows": g.page_rows,
            "ring_rows": resolved_ring,
            "window": g.window if kind == "swa" else 0,
            "softmax_scale": g.softmax_scale,
            "max_splits": max_splits,
            "split_chunk": split_chunk,
            "per_row_splits": max_splits > 1,
            "rows_per_cta": 1,
            "tile_n": inner.attn.tile_n,
            "dec_k_row_strided": bool(inner.attn.dec_k_row_strided),
            **_kv_geometry(g, kind, kv_cache),
            **({"inverse_fused": True} if is_rht else {}),
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": lambda rows: attention_scratch_bytes(g, rows, max_splits)},
        validate_scalars=validate_scalars,
        doc=__doc__,
    )


# ---------------------------------------------------------------------------
# SWA circular-ring commit
# ---------------------------------------------------------------------------


class _SwaCommit:
    def __init__(self, inner: MimoRingCommit):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        kv_step: cute.Pointer,
        ring: cute.Pointer,
        ring_slots: cute.Pointer,
        seq_first: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            self.inner._launch(kv_step, ring, ring_slots, seq_first, rows, stream)


class _SwaCommitLive:
    def __init__(self, inner: MimoRingCommit):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        kv_step: cute.Pointer,
        ring: cute.Pointer,
        ring_slots: cute.Pointer,
        seq_first: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(kv_step, ring, ring_slots, seq_first, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_muse_glimmer_swa_commit_aot(
    g: MuseGlimmerGeometry = MUSE_GLIMMER,
    *,
    max_rows: int = 4096,
    ring_rows: int | None = None,
    kv_cache: str = "bf16",
    live_rows: bool = False,
) -> AotProgram:
    """Compile Muse-Glimmer SWA ring commit (``bf16``, ``fp8``, or ``i8``)."""
    _validate_geometry(g)
    _validate_live_rows(live_rows)
    _check_kv("swa", kv_cache)
    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    resolved_ring = _resolve_ring_rows(g, ring_rows)
    rec_bytes = record_bytes(g, "swa", kv_cache)
    dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
    rec_width = rec_bytes // 2 if kv_cache == "bf16" else rec_bytes
    inner = MimoRingCommit(record=g.record_elems, ring_rows=resolved_ring, record_bytes=rec_bytes)
    launch = _SwaCommitLive(inner) if live_rows else _SwaCommit(inner)

    def _validate(vals, *, _max_rows=max_rows) -> None:
        (rows_v,) = vals
        if not 0 <= int(rows_v) <= _max_rows:
            raise ValueError(f"rows={rows_v} outside 0..{_max_rows}")

    return compile_program(
        launch,
        name="muse_glimmer_swa_commit",
        operands=with_live_rows(
            (
                Operand("kv_step", dtype, f"[rows,{rec_width}]", "in"),
                Operand("ring", dtype, f"[rings*{resolved_ring},{rec_width}]", "inout"),
                Operand("ring_slots", torch.int64, "[rows]", align=8),
                Operand("seq_first", torch.int32, "[rows]", align=4),
            ),
            live_rows,
        ),
        scalars=(Scalar("rows"),),
        key=(g.heads, g.kv_heads, resolved_ring, max_rows, kv_cache) + (("live_rows",) if live_rows else ()),
        geometry={
            "heads": g.heads,
            "kv_heads": g.kv_heads,
            "head_dim": g.head_dim,
            "ring_rows": resolved_ring,
            "max_rows": max_rows,
            **_kv_geometry(g, "swa", kv_cache),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_validate,
        doc=__doc__,
    )


# ---------------------------------------------------------------------------
# Weightless D128 QK-norm + Q scale (3.87) + split-half RoPE/NoPE + KV writer
# ---------------------------------------------------------------------------


class _QkNormRopeCore:
    """One warp (32 lanes, strided32 ``lane + 32*j``) per ``(row, head)``.

    Exact Muse-Glimmer ``text.cu`` ``prepare`` semantics:
    - Weightless per-head D128 RMSNorm (``eps=1e-5``) rounded to BF16
    - Query scaling by ``qk_scale=3.87`` rounded to BF16
    - Split-half full-128 RoPE (``partner = dim ^ 64``, in-thread ``j <-> j ^ 2``)
      on SWA layers (when ``positions[row] >= 0``); NoPE on full layers
    - Optional forward RHT-128 (``i4mr``: Q/K + V; ``i8:i4mr``: V only)
    - Physical KV record packing for all 9 full / 3 SWA formats with strict
      ``Int64`` pool-scaled addressing, deterministic tail-padding zeroing,
      BMS open-page header zeroing on ``slot % 64 == 0``, and BF16 open-page
      ``staging`` + ``launch_rows`` mirroring.
    """

    def __init__(self, g: MuseGlimmerGeometry, *, kind: str, kv_cache: str):
        self.g = g
        self.heads = g.heads
        self.kv_heads = g.kv_heads
        self.total_heads = g.heads + g.kv_heads
        self.rotary = kind == "swa"
        self.kv_cache = kv_cache
        self.base_kv = _base_kv(kv_cache)
        self.fp8 = self.base_kv == "fp8"
        self.int_layout = (
            integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, self.base_kv, swa=self.rotary)
            if self.base_kv in GQA_ALL_INT_FORMATS
            else None
        )
        self.is_bms = self.base_kv in GQA_BMS_FORMATS
        self.is_rht = kv_cache in ROTATED_BMS_KV_FORMATS
        self.rotates_k = self.is_rht and rotated_bms_rotates_k(kv_cache)
        self.record_bytes = record_bytes(g, kind, kv_cache)
        self.fp8_used_bytes = 2 * g.kv_heads * (g.head_dim + 4)
        self.qk_scale = float(g.qk_scale)
        self.eps = float(g.rms_norm_eps)
        if self.is_bms:
            self.page_layout = integer_page_layout(
                g.kv_heads, g.head_dim, g.head_dim, self.base_kv, page_rows=g.page_rows, swa=False
            )
            self.k_is_bms = self.int_layout.k_fmt == "i4m"
            self.v_is_bms = self.int_layout.v_fmt == "i4m"
            self.bms_channels = integer_bms_channels(self.int_layout)
            self.k_stage_bytes = (g.kv_heads * g.head_dim * 2) if self.k_is_bms else 0
            self.page_stride_bytes = self.page_layout.page_stride_bytes
        else:
            self.page_layout = None
            self.k_is_bms = False
            self.v_is_bms = False
            self.bms_channels = 0
            self.k_stage_bytes = 0
            self.page_stride_bytes = g.page_rows * self.record_bytes

    @cute.jit
    def _norm_rope_head(
        self,
        src: cute.Tensor,
        base: Int64,
        pos: Int64,
        cos_t: cute.Tensor,
        sin_t: cute.Tensor,
        lane: Int32,
        is_query: cutlass.Constexpr,
        out_vals: cute.Tensor,
    ):
        lane64 = Int64(lane)
        x0 = Float32(src[base + lane64])
        x1 = Float32(src[base + lane64 + Int64(32)])
        x2 = Float32(src[base + lane64 + Int64(64)])
        x3 = Float32(src[base + lane64 + Int64(96)])
        squares = _add(_add(_mul(x0, x0), _mul(x1, x1)), _add(_mul(x2, x2), _mul(x3, x3)))
        squares = _warp_sum(squares)
        inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(_mul(squares, Float32(1.0 / 128.0)), Float32(self.eps))))
        a0 = _bf16(_mul(x0, inv))
        a1 = _bf16(_mul(x1, inv))
        a2 = _bf16(_mul(x2, inv))
        a3 = _bf16(_mul(x3, inv))
        if cutlass.const_expr(is_query):
            sc = Float32(self.qk_scale)
            a0 = _bf16(_mul(a0, sc))
            a1 = _bf16(_mul(a1, sc))
            a2 = _bf16(_mul(a2, sc))
            a3 = _bf16(_mul(a3, sc))
        if cutlass.const_expr(self.rotary):
            if pos >= Int64(0):
                p0 = pos * Int64(64) + lane64
                p1 = p0 + Int64(32)
                c0, s0 = Float32(cos_t[p0]), Float32(sin_t[p0])
                c1, s1 = Float32(cos_t[p1]), Float32(sin_t[p1])
                r0 = _bf16(_add(_bf16(_mul(a0, c0)), _bf16(_mul(-a2, s0))))
                r2 = _bf16(_add(_bf16(_mul(a2, c0)), _bf16(_mul(a0, s0))))
                r1 = _bf16(_add(_bf16(_mul(a1, c1)), _bf16(_mul(-a3, s1))))
                r3 = _bf16(_add(_bf16(_mul(a3, c1)), _bf16(_mul(a1, s1))))
                a0, a1, a2, a3 = r0, r1, r2, r3
        out_vals[0] = a0
        out_vals[1] = a1
        out_vals[2] = a2
        out_vals[3] = a3

    @cute.jit
    def _store_fp8_head(self, vals: cute.Tensor, payload_addr: Int64, scale_addr: Int64, lane: Int32):
        amax = fmax_f32(
            fmax_f32(fabs_f32(vals[0]), fabs_f32(vals[1])),
            fmax_f32(fabs_f32(vals[2]), fabs_f32(vals[3])),
        )
        scale = _fp8_scale(_warp_max(amax))
        inv_s = div_rn_f32(Float32(1.0), scale)
        if lane == Int32(0):
            s_ptr = cute.make_ptr(Float32, scale_addr, cute.AddressSpace.gmem, assumed_align=4)
            s_ptr[0] = scale
        words = cute.make_tensor(
            cute.make_ptr(Uint32, payload_addr, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((32,)),
        )
        for slab in cutlass.range_constexpr(4):
            q0 = _mul(vals[slab], inv_s)
            q1 = cute.arch.shuffle_sync_bfly(q0, offset=1)
            q2 = cute.arch.shuffle_sync_bfly(q0, offset=2)
            q3 = cute.arch.shuffle_sync_bfly(q1, offset=2)
            if (lane & Int32(3)) == Int32(0):
                words[Int32(slab * 8) + (lane >> Int32(2))] = cvt_f32x4_to_e4m3x4(q0, q1, q2, q3)

    @cute.jit
    def _process_unit(
        self,
        q_raw_t: cute.Tensor,
        k_raw_t: cute.Tensor,
        v_t: cute.Tensor,
        pos_t: cute.Tensor,
        cos_t: cute.Tensor,
        sin_t: cute.Tensor,
        slots_t: cute.Tensor,
        q_out_t: cute.Tensor,
        kv_dst: cute.Pointer,
        row: Int64,
        head: Int64,
        lane: Int32,
        staging: cute.Pointer | None = None,
        staging_slots_t: cute.Tensor | None = None,
        launch_rows: cute.Pointer | None = None,
        staging_slot_stride: Int64 | None = None,
        launch_rows_stride: Int64 | None = None,
        rht_k_signs: cute.Pointer | None = None,
        rht_v_signs: cute.Pointer | None = None,
    ):
        lane64 = Int64(lane)
        pos = Int64(pos_t[row]) if cutlass.const_expr(self.rotary) else Int64(0)
        vals = cute.make_rmem_tensor((4,), Float32)
        if head < Int64(self.heads):
            q_base = (row * Int64(self.heads) + head) * Int64(128)
            self._norm_rope_head(q_raw_t, q_base, pos, cos_t, sin_t, lane, True, vals)
            if cutlass.const_expr(rht_k_signs is not None):
                rht_bms_head_strided32(vals, Int64(rht_k_signs.toint()), lane, 128, False)
                for j in cutlass.range_constexpr(4):
                    vals[j] = _bf16(vals[j])
            for j in cutlass.range_constexpr(4):
                q_out_t[q_base + lane64 + Int64(32 * j)] = BFloat16(vals[j])
        else:
            slot = Int64(slots_t[row])
            if slot >= Int64(0):
                kv_head = head - Int64(self.heads)
                kv_base = (row * Int64(self.kv_heads) + kv_head) * Int64(128)
                self._norm_rope_head(k_raw_t, kv_base, pos, cos_t, sin_t, lane, False, vals)
                if cutlass.const_expr(rht_k_signs is not None):
                    rht_bms_head_strided32(vals, Int64(rht_k_signs.toint()), lane, 128, False)
                    for j in cutlass.range_constexpr(4):
                        vals[j] = _bf16(vals[j])
                v_vals = cute.make_rmem_tensor((4,), Float32)
                for j in cutlass.range_constexpr(4):
                    v_vals[j] = Float32(v_t[kv_base + lane64 + Int64(32 * j)])
                if cutlass.const_expr(rht_v_signs is not None):
                    rht_bms_head_strided32(v_vals, Int64(rht_v_signs.toint()), lane, 128, False)
                    for j in cutlass.range_constexpr(4):
                        v_vals[j] = _bf16(v_vals[j])
                if cutlass.const_expr(self.is_bms):
                    page_idx = slot // Int64(KV_BMS_SEAL_ROWS)
                    row_in_page = slot % Int64(KV_BMS_SEAL_ROWS)
                    page_base = Int64(kv_dst.toint()) + page_idx * Int64(self.page_stride_bytes)
                    record = page_base + row_in_page * Int64(self.int_layout.record_bytes)
                    if (row_in_page == Int64(0)) & (kv_head == Int64(0)):
                        zero_bms_page_headers(
                            page_base,
                            self.page_layout.headers_offset,
                            self.page_layout.headers_per_page * self.page_layout.header_bytes,
                            lane,
                            32,
                        )
                    store_bms_open_head_strided32(vals, record, Int32(kv_head), lane, self.int_layout, True)
                    store_bms_open_head_strided32(v_vals, record, Int32(kv_head), lane, self.int_layout, False)
                    if kv_head == Int64(0):
                        zero_record_pad(record, lane, self.int_layout)
                    stage_slot = Int64(staging_slots_t[row])
                    stage_valid = stage_slot >= Int64(0)
                    launch_valid = launch_rows_stride > Int64(0)
                    stage_row = Int64(staging.toint()) + (
                        stage_slot * staging_slot_stride + row_in_page * Int64(self.bms_channels)
                    ) * Int64(2)
                    launch_row = Int64(launch_rows.toint()) + row * launch_rows_stride * Int64(2)
                    if cutlass.const_expr(self.k_is_bms):
                        if stage_valid:
                            dst_sk = cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    stage_row + kv_head * Int64(128 * 2),
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout((128,)),
                            )
                            for j in cutlass.range_constexpr(4):
                                dst_sk[lane + Int32(32 * j)] = BFloat16(vals[j])
                        if launch_valid:
                            dst_lk = cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    launch_row + kv_head * Int64(128 * 2),
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout((128,)),
                            )
                            for j in cutlass.range_constexpr(4):
                                dst_lk[lane + Int32(32 * j)] = BFloat16(vals[j])
                    if cutlass.const_expr(self.v_is_bms):
                        if stage_valid:
                            dst_sv = cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    stage_row + Int64(self.k_stage_bytes) + kv_head * Int64(128 * 2),
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout((128,)),
                            )
                            for j in cutlass.range_constexpr(4):
                                dst_sv[lane + Int32(32 * j)] = BFloat16(v_vals[j])
                        if launch_valid:
                            dst_lv = cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    launch_row + Int64(self.k_stage_bytes) + kv_head * Int64(128 * 2),
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout((128,)),
                            )
                            for j in cutlass.range_constexpr(4):
                                dst_lv[lane + Int32(32 * j)] = BFloat16(v_vals[j])
                elif cutlass.const_expr(self.int_layout is not None):
                    record = Int64(kv_dst.toint()) + slot * Int64(self.int_layout.record_bytes)
                    store_int_head_strided32(vals, record, Int32(kv_head), lane, self.int_layout, True)
                    store_int_head_strided32(v_vals, record, Int32(kv_head), lane, self.int_layout, False)
                    if kv_head == Int64(0):
                        zero_record_pad(record, lane, self.int_layout)
                elif cutlass.const_expr(self.fp8):
                    record = Int64(kv_dst.toint()) + slot * Int64(self.record_bytes)
                    k_pay = record + kv_head * Int64(128)
                    v_pay = record + Int64(self.kv_heads * 128) + kv_head * Int64(128)
                    k_sc = record + Int64(2 * self.kv_heads * 128) + kv_head * Int64(4)
                    v_sc = record + Int64(2 * self.kv_heads * 128 + self.kv_heads * 4) + kv_head * Int64(4)
                    self._store_fp8_head(vals, k_pay, k_sc, lane)
                    self._store_fp8_head(v_vals, v_pay, v_sc, lane)
                    if cutlass.const_expr(self.record_bytes > self.fp8_used_bytes):
                        pad_bytes: cutlass.Constexpr = self.record_bytes - self.fp8_used_bytes
                        if (kv_head == Int64(0)) & (lane < Int32(pad_bytes)):
                            pad_ptr = cute.make_ptr(
                                cutlass.Uint8,
                                record + Int64(self.fp8_used_bytes) + lane64,
                                cute.AddressSpace.gmem,
                                assumed_align=1,
                            )
                            pad_ptr[0] = cutlass.Uint8(0)
                else:
                    kv_t = _view(kv_dst)
                    dst_k = slot * Int64(2 * self.kv_heads * 128) + kv_head * Int64(128)
                    dst_v = dst_k + Int64(self.kv_heads * 128)
                    for j in cutlass.range_constexpr(4):
                        off = lane64 + Int64(32 * j)
                        kv_t[dst_k + off] = BFloat16(vals[j])
                        kv_t[dst_v + off] = BFloat16(v_vals[j])

    @cute.kernel
    def kernel(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        q_raw_t, k_raw_t, v_t, pos_t, cos_t, sin_t, slots_t, q_out_t = (
            _view(p) for p in (q_raw, k_raw, v, positions, cos, sin, kv_slots, q)
        )
        lane = Int32(cute.arch.thread_idx()[0])
        if cutlass.const_expr(live_rows_ptr is None):
            row = Int64(cute.arch.block_idx()[0])
            head = Int64(cute.arch.block_idx()[1])
            self._process_unit(q_raw_t, k_raw_t, v_t, pos_t, cos_t, sin_t, slots_t, q_out_t, kv_dst, row, head, lane)
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active = Int64(live) * Int64(self.total_heads)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            work = bid
            while work < active:
                row = work // Int64(self.total_heads)
                head = work - row * Int64(self.total_heads)
                self._process_unit(
                    q_raw_t, k_raw_t, v_t, pos_t, cos_t, sin_t, slots_t, q_out_t, kv_dst, row, head, lane
                )
                work += stride

    @cute.kernel
    def bms_kernel(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
        rht_k_signs: cute.Pointer | None = None,
        rht_v_signs: cute.Pointer | None = None,
    ):
        q_raw_t, k_raw_t, v_t, pos_t, cos_t, sin_t, slots_t, q_out_t, stg_slots_t = (
            _view(p) for p in (q_raw, k_raw, v, positions, cos, sin, kv_slots, q, staging_slots)
        )
        lane = Int32(cute.arch.thread_idx()[0])
        if cutlass.const_expr(live_rows_ptr is None):
            row = Int64(cute.arch.block_idx()[0])
            head = Int64(cute.arch.block_idx()[1])
            self._process_unit(
                q_raw_t, k_raw_t, v_t, pos_t, cos_t, sin_t, slots_t, q_out_t, kv_dst, row, head, lane,
                staging=staging, staging_slots_t=stg_slots_t, launch_rows=launch_rows,
                staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
                rht_k_signs=rht_k_signs, rht_v_signs=rht_v_signs,
            )
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active = Int64(live) * Int64(self.total_heads)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            work = bid
            while work < active:
                row = work // Int64(self.total_heads)
                head = work - row * Int64(self.total_heads)
                self._process_unit(
                    q_raw_t, k_raw_t, v_t, pos_t, cos_t, sin_t, slots_t, q_out_t, kv_dst, row, head, lane,
                    staging=staging, staging_slots_t=stg_slots_t, launch_rows=launch_rows,
                    staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
                    rht_k_signs=rht_k_signs, rht_v_signs=rht_v_signs,
                )
                work += stride


class _QkNormRope:
    def __init__(self, g: MuseGlimmerGeometry, *, kind: str, kv_cache: str):
        self.core = _QkNormRopeCore(g, kind=kind, kv_cache=kv_cache)

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.core.kernel(
                    q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst
                ).launch(grid=(rows, self.core.total_heads, 1), block=(32, 1, 1), stream=stream)
            else:
                grid_x = Int32(
                    min(Int64(rows) * Int64(self.core.total_heads), Int64(POINTWISE_MAX_LIVE_CTAS))
                )
                self.core.kernel(
                    q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst, rows, live_rows_ptr
                ).launch(grid=(grid_x, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst, rows, stream)


class _QkNormRopeLive:
    def __init__(self, inner: _QkNormRope):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst, rows, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _QkNormRopeBmsBase:
    def __init__(self, g: MuseGlimmerGeometry, *, kv_cache: str):
        self.core = _QkNormRopeCore(g, kind="full", kv_cache=kv_cache)

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        k_signs: cute.Pointer | None = None,
        v_signs: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.core.bms_kernel(
                    q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                    rht_k_signs=k_signs, rht_v_signs=v_signs,
                ).launch(grid=(rows, self.core.total_heads, 1), block=(32, 1, 1), stream=stream)
            else:
                grid_x = Int32(
                    min(Int64(rows) * Int64(self.core.total_heads), Int64(POINTWISE_MAX_LIVE_CTAS))
                )
                self.core.bms_kernel(
                    q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                    rows=rows, live_rows_ptr=live_rows_ptr, rht_k_signs=k_signs, rht_v_signs=v_signs,
                ).launch(grid=(grid_x, 1, 1), block=(32, 1, 1), stream=stream)


class _QkNormRopeBms(_QkNormRopeBmsBase):
    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
    ):
        self._launch(
            q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst,
            staging, staging_slots, launch_rows, rows, staging_slot_stride, launch_rows_stride, stream,
        )


class _QkNormRopeBmsLive(_QkNormRopeBmsBase):
    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
    ):
        self._launch(
            q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst,
            staging, staging_slots, launch_rows, rows, staging_slot_stride, launch_rows_stride, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _QkNormRopeRhtKV(_QkNormRopeBmsBase):
    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        k_signs: cute.Pointer,
        v_signs: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
    ):
        self._launch(
            q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst,
            staging, staging_slots, launch_rows, rows, staging_slot_stride, launch_rows_stride, stream,
            k_signs=k_signs, v_signs=v_signs,
        )


class _QkNormRopeRhtKVLive(_QkNormRopeBmsBase):
    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        k_signs: cute.Pointer,
        v_signs: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
    ):
        self._launch(
            q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst,
            staging, staging_slots, launch_rows, rows, staging_slot_stride, launch_rows_stride, stream,
            live_rows_ptr=live_rows_ptr, k_signs=k_signs, v_signs=v_signs,
        )


class _QkNormRopeRhtV(_QkNormRopeBmsBase):
    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        v_signs: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
    ):
        self._launch(
            q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst,
            staging, staging_slots, launch_rows, rows, staging_slot_stride, launch_rows_stride, stream,
            v_signs=v_signs,
        )


class _QkNormRopeRhtVLive(_QkNormRopeBmsBase):
    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        positions: cute.Pointer,
        cos: cute.Pointer,
        sin: cute.Pointer,
        kv_slots: cute.Pointer,
        q: cute.Pointer,
        kv_dst: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        v_signs: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        stream: cuda.CUstream,
    ):
        self._launch(
            q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst,
            staging, staging_slots, launch_rows, rows, staging_slot_stride, launch_rows_stride, stream,
            live_rows_ptr=live_rows_ptr, v_signs=v_signs,
        )


def _bms_scalar_validator(channels: int):
    min_slot_stride = KV_BMS_SEAL_ROWS * channels

    def _validate(vals) -> None:
        rows_v, slot_stride, launch_stride = vals
        if int(rows_v) < 0:
            raise ValueError(f"rows must be non-negative, got {rows_v}")
        validate_staging_slot_stride(slot_stride, min_stride=min_slot_stride)
        validate_launch_rows_stride(launch_stride, min_channels=channels)

    return _validate


def compile_muse_glimmer_qk_norm_rope_aot(
    g: MuseGlimmerGeometry = MUSE_GLIMMER,
    *,
    kind: str = "swa",
    kv_cache: str = "bf16",
    live_rows: bool = False,
) -> AotProgram:
    """Compile fused Muse-Glimmer QK-norm (+3.87 Q scale, +RoPE on SWA) + KV cache writer."""
    _validate_geometry(g)
    _validate_live_rows(live_rows)
    _check_kv(kind, kv_cache)
    base_kv = _base_kv(kv_cache)
    is_bms = base_kv in GQA_BMS_FORMATS
    is_rht = kv_cache in ROTATED_BMS_KV_FORMATS
    rotates_k = is_rht and rotated_bms_rotates_k(kv_cache)
    rec_bytes = record_bytes(g, kind, kv_cache)

    if is_bms:
        if is_rht:
            if rotates_k:
                cls = _QkNormRopeRhtKVLive if live_rows else _QkNormRopeRhtKV
            else:
                cls = _QkNormRopeRhtVLive if live_rows else _QkNormRopeRhtV
        else:
            cls = _QkNormRopeBmsLive if live_rows else _QkNormRopeBms
        launch = cls(g, kv_cache=kv_cache)
        channels = launch.core.bms_channels
        kv_dst_shape = f"[pages,{page_stride_bytes(g, kind, kv_cache)}]"
        extra_ops = (
            Operand("staging", torch.bfloat16, f"[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand(
                "launch_rows",
                torch.bfloat16,
                f"[rows,{channels}]",
                "out",
                note="per-launch BF16 BMS rows [rows, C] for prefill sealing; ignored when launch_rows_stride == 0",
            ),
        )
        if rotates_k:
            extra_ops += (Operand("k_signs", torch.int32, "[4]", align=4),)
        if is_rht:
            extra_ops += (Operand("v_signs", torch.int32, "[4]", align=4),)
        scalars = (
            Scalar("rows"),
            Scalar(
                "staging_slot_stride",
                "int64",
                f"BF16 elements between staging slots (multiple of 8, >= {KV_BMS_SEAL_ROWS * channels})",
            ),
            Scalar(
                "launch_rows_stride",
                "int64",
                f"BF16 elements between launch_rows rows (0 disables writes on decode; {channels} on prefill)",
            ),
        )
        validate_scalars = _bms_scalar_validator(channels)
        extra_key = ("bms_sealkv_i4_v2_launch_rows",) + (
            ("rht128", RHT_LAYOUT_VERSION) if is_rht else ()
        )
    else:
        inner = _QkNormRope(g, kind=kind, kv_cache=kv_cache)
        launch = _QkNormRopeLive(inner) if live_rows else inner
        rec_width = rec_bytes // 2 if kv_cache == "bf16" else rec_bytes
        kv_dst_shape = f"[records,{rec_width}]"
        extra_ops = ()
        scalars = (Scalar("rows"),)

        def _validate_rows(vals) -> None:
            (rows_v,) = vals
            if int(rows_v) < 0:
                raise ValueError(f"rows must be non-negative, got {rows_v}")

        validate_scalars = _validate_rows
        extra_key = ()

    operands = with_live_rows(
        (
            Operand("q_raw", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]"),
            Operand("k_raw", torch.bfloat16, f"[rows,{g.kv_heads},{g.head_dim}]"),
            Operand("v", torch.bfloat16, f"[rows,{g.kv_heads},{g.head_dim}]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("cos", torch.bfloat16, "[P,64]"),
            Operand("sin", torch.bfloat16, "[P,64]"),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("q", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]", "out"),
            Operand("kv_dst", torch.bfloat16 if kv_cache == "bf16" else torch.uint8, kv_dst_shape, "inout"),
            *extra_ops,
        ),
        live_rows,
    )
    return compile_program(
        launch,
        name="muse_glimmer_qk_norm_rope_swa" if kind == "swa" else "muse_glimmer_qk_norm_nope_full",
        operands=operands,
        scalars=scalars,
        key=(g.heads, g.kv_heads, g.head_dim, kind, kv_cache, g.qk_scale, g.rms_norm_eps)
        + extra_key
        + (("live_rows",) if live_rows else ()),
        geometry={
            "heads": g.heads,
            "kv_heads": g.kv_heads,
            "head_dim": g.head_dim,
            "kind": kind,
            "qk_scale": g.qk_scale,
            "rms_norm_eps": g.rms_norm_eps,
            "rope_theta": g.rope_theta if kind == "swa" else 0.0,
            **_kv_geometry(g, kind, kv_cache),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=validate_scalars,
        doc=__doc__,
    )


# ---------------------------------------------------------------------------
# Elementwise BF16 sigmoid attention output gate (no o_norm)
# ---------------------------------------------------------------------------


class _AttnGate:
    """``out[r, col] = bf16(float(attn[r, col]) * float(bf16(sigmoid(float(gate[r, col])))))``."""

    threads = 128

    def __init__(self, width: int):
        self.width = int(width)
        if self.width <= 0 or self.width % (self.threads * 8) != 0:
            raise ValueError(f"attn gate width must be a positive multiple of {self.threads * 8}, got {self.width}")
        self.tiles = self.width // (self.threads * 8)

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(attn, gate, out).launch(
                    grid=(rows, self.tiles, 1), block=(self.threads, 1, 1), stream=stream
                )
            else:
                grid_x = Int32(min(Int64(rows) * Int64(self.tiles), Int64(POINTWISE_MAX_LIVE_CTAS)))
                self.kernel(attn, gate, out, rows, live_rows_ptr).launch(
                    grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream
                )

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, gate, out, rows, stream)

    @cute.jit
    def _gate_vec8(self, attn_addr: Int64, gate_addr: Int64, out_addr: Int64):
        a0, a1, a2, a3 = ld_global_v4_u32(attn_addr)
        g0, g1, g2, g3 = ld_global_v4_u32(gate_addr)
        w0 = pack_f32x2_to_bfloat2(
            _mul(_bf16_lo(a0), _bf16(_sigmoid(_bf16_lo(g0)))),
            _mul(_bf16_hi(a0), _bf16(_sigmoid(_bf16_hi(g0)))),
        )
        w1 = pack_f32x2_to_bfloat2(
            _mul(_bf16_lo(a1), _bf16(_sigmoid(_bf16_lo(g1)))),
            _mul(_bf16_hi(a1), _bf16(_sigmoid(_bf16_hi(g1)))),
        )
        w2 = pack_f32x2_to_bfloat2(
            _mul(_bf16_lo(a2), _bf16(_sigmoid(_bf16_lo(g2)))),
            _mul(_bf16_hi(a2), _bf16(_sigmoid(_bf16_hi(g2)))),
        )
        w3 = pack_f32x2_to_bfloat2(
            _mul(_bf16_lo(a3), _bf16(_sigmoid(_bf16_lo(g3)))),
            _mul(_bf16_hi(a3), _bf16(_sigmoid(_bf16_hi(g3)))),
        )
        st_global_v4_u32(out_addr, w0, w1, w2, w3)

    @cute.kernel
    def kernel(
        self,
        attn: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx = Int64(cute.arch.thread_idx()[0])
        row_bytes = Int64(self.width * 2)
        attn_base = Int64(attn.toint())
        gate_base = Int64(gate.toint())
        out_base = Int64(out.toint())
        if cutlass.const_expr(live_rows_ptr is None):
            row = Int64(cute.arch.block_idx()[0])
            tile = Int64(cute.arch.block_idx()[1])
            off = row * row_bytes + (tile * Int64(self.threads) + tidx) * Int64(16)
            self._gate_vec8(attn_base + off, gate_base + off, out_base + off)
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active = Int64(live) * Int64(self.tiles)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            work = bid
            while work < active:
                row = work // Int64(self.tiles)
                tile = work - row * Int64(self.tiles)
                off = row * row_bytes + (tile * Int64(self.threads) + tidx) * Int64(16)
                self._gate_vec8(attn_base + off, gate_base + off, out_base + off)
                work += stride


class _AttnGateLive:
    def __init__(self, inner: _AttnGate):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(attn, gate, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_muse_glimmer_attn_gate_aot(
    g: MuseGlimmerGeometry = MUSE_GLIMMER, *, live_rows: bool = False
) -> AotProgram:
    """Compile elementwise BF16 sigmoid attention output gate (``[rows, heads*128]``)."""
    _validate_geometry(g)
    _validate_live_rows(live_rows)
    width = g.q_width
    inner = _AttnGate(width)
    launch = _AttnGateLive(inner) if live_rows else inner

    def _validate(vals) -> None:
        (rows_v,) = vals
        if int(rows_v) < 0:
            raise ValueError(f"rows must be non-negative, got {rows_v}")

    return compile_program(
        launch,
        name="muse_glimmer_attn_gate",
        operands=with_live_rows(
            (
                Operand("attn", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]"),
                Operand("gate", torch.bfloat16, f"[rows,{width}]"),
                Operand("out", torch.bfloat16, f"[rows,{width}]", "out"),
            ),
            live_rows,
        ),
        scalars=(Scalar("rows"),),
        key=(g.heads, g.head_dim) + (("live_rows",) if live_rows else ()),
        geometry={
            "heads": g.heads,
            "head_dim": g.head_dim,
            "width": width,
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_validate,
        doc=__doc__,
    )


# ---------------------------------------------------------------------------
# BMS page sealer delegation (reuses shared gqa_bms_seal)
# ---------------------------------------------------------------------------


def _seal_prefix(g: MuseGlimmerGeometry, prefix: str | None) -> str:
    if prefix is not None:
        return prefix
    if g.kv_heads == 2:
        return "glimmer"
    if g.kv_heads == 1:
        return "glimmer2"
    raise ValueError(f"no default Muse-Glimmer BMS seal prefix for kv_heads={g.kv_heads}; pass prefix=")


def compile_muse_glimmer_bms_seal_aot(
    g: MuseGlimmerGeometry = MUSE_GLIMMER,
    *,
    kv_format: str = "i4m",
    from_launch_rows: bool = False,
    prefix: str | None = None,
    name: str | None = None,
) -> AotProgram:
    """Compile Muse-Glimmer D128 BMS page sealer (reused for both unrotated and ``+RHT_128`` pages)."""
    _validate_geometry(g)
    if kv_format in ROTATED_BMS_KV_FORMATS:
        raise ValueError(
            f"rotated BMS format {kv_format!r} reuses the unrotated sealer "
            f"({rotated_bms_base_format(kv_format, 128, 128)!r}); pass the base BMS format"
        )
    if kv_format not in GQA_BMS_FORMATS:
        raise ValueError(f"Muse-Glimmer BMS sealer requires one of {GQA_BMS_FORMATS}, got {kv_format!r}")
    fam = _seal_prefix(g, prefix)
    suffix = "_kv_" + kv_format.replace(":", "_")
    stem = f"{fam}_bms_seal_from" if from_launch_rows else f"{fam}_bms_seal"
    resolved_name = f"{stem}{suffix}" if name is None else name
    compiler = compile_gqa_bms_seal_from_launch_rows_aot if from_launch_rows else compile_gqa_bms_seal_aot
    return compiler(
        kv_heads=g.kv_heads,
        head_dim=g.head_dim,
        kv_format=kv_format,
        name=resolved_name,
    )


def compile_muse_glimmer_bms_seal_from_aot(
    g: MuseGlimmerGeometry = MUSE_GLIMMER,
    *,
    kv_format: str = "i4m",
    prefix: str | None = None,
    name: str | None = None,
) -> AotProgram:
    """Compile Muse-Glimmer ``BmsLaunchRows`` prefill sealer."""
    return compile_muse_glimmer_bms_seal_aot(
        g, kv_format=kv_format, from_launch_rows=True, prefix=prefix, name=name
    )


def muse_glimmer_bms_seal_programs(
    g: MuseGlimmerGeometry = MUSE_GLIMMER, *, prefix: str | None = None
) -> dict:
    """Muse-Glimmer BMS seal program builders keyed by canonical export name."""
    _validate_geometry(g)
    fam = _seal_prefix(g, prefix)
    out = {}
    for kv_format in ("i4m", "i8:i4m"):
        suffix = "_kv_" + kv_format.replace(":", "_")
        out[f"{fam}_bms_seal{suffix}"] = partial(
            compile_muse_glimmer_bms_seal_aot, g, kv_format=kv_format, from_launch_rows=False, prefix=fam
        )
        out[f"{fam}_bms_seal_from{suffix}"] = partial(
            compile_muse_glimmer_bms_seal_aot, g, kv_format=kv_format, from_launch_rows=True, prefix=fam
        )
    return out
