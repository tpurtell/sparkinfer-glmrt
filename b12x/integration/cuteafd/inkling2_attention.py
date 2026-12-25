"""Inkling cache ABI v2: segmented biased-sink GQA with native global FP8.

Global operands are q, kv_cache, positions, page_table, table_indices,
seq_first, tile_rows, rel, sinks, out, scratch; runtime scalars are rows,
table_stride, tiles, and (split global decode or opt-in split prefill) the launcher's
runtime ``device_sm_count`` (``cudaDevAttrMultiProcessorCount``). Each row
selects the request page table at table_indices[row]*table_stride. Global
attention on either split route derives each row's split count on device from its own context length
and the device's static SM count:

    active_max_splits = device_max_splits(device_sm_count, max_splits)
    row_splits = clamp(ceil((pos + 1) / split_chunk), 1, active_max_splits)

so a row's reduction order is independent of batch composition and rows with
1 split in decode write directly without touching scratch. FP8 records contain K[1024]
and V[1024] E4M3 payloads then K-scale[8] and V-scale[8] FP32 descales in
one 2112-byte physical record. BF16 records retain their 4096-byte layout.
Integer global formats i8, i8:i4 and i4 use the frozen K1 record layout.

Local operands are q, kv_step, ring, positions, ring_slots, seq_first,
tile_rows, rel, sinks, out, scratch; scalars are rows and tiles. Local
records are BF16 or K1 i8. ring_slots are absolute record indices into a strided
request bank, not a dense array of fixed-sized rings.

tile_rows[cta] gives the absolute packed query start; seq_first[row] is
the segment's absolute first row. Ten-row prefill tiles clamp at the next
segment boundary. Decode uses one row per CTA. KV packing completes before
attention; the local commit runs afterward. The relative bias and per-row
sink follow the checkpoint's native arithmetic in _inkling2_kernels.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS,
    GQA_BMS_FORMATS,
    GQA_INT_FORMATS,
    integer_bms_channels,
    integer_page_layout,
    integer_record_layout,
)
from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS

from ._common import INKLING2_MINI, INKLING2_SMALL, AotProgram, Inkling2Geometry, Operand, Scalar, compile_program
from ._inkling2_split_prefill import (
    InklingSplitPrefill, STRIPES, WAVE_ROWS, _WORKERS, full_pitch_rows, panel_pages, stripe_rows,
)
from ._inkling2_kernels import DEEP_WORKERS, DEFAULT_SPLIT_CHUNK, InklingGqaAttention, InklingSplitMerge
from ._live_rows import with_live_rows
from ._inkling2_mini_prefill import (
    InklingM128IntPrefill,
    InklingMiniGlobalFp8Prefill,
    InklingMiniLocalBf16Prefill,
)
from ._mimo_kernels import MAX_SPLITS, MimoRingCommit
from .gqa_bms_seal import (
    compile_gqa_bms_seal_aot,
    compile_gqa_bms_seal_from_launch_rows_aot,
)

__all__ = [
    "DEFAULT_MAX_SPLITS",
    "DEFAULT_SPLIT_CHUNK",
    "attention_scratch_bytes",
    "compile_inkling2_attention_aot",
    "compile_inkling2_bms_seal_aot",
    "compile_inkling2_bms_seal_from_launch_rows_aot",
    "device_max_splits",
    "page_stride_bytes",
    "prefill_tokens",
    "record_bytes",
    "row_splits",
]

_ALIGN = 1024
DEFAULT_MAX_SPLITS = 32
KINDS = ("global", "local")


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


def _check(kind: str, route: str, max_rows: int) -> int:
    if kind not in KINDS:
        raise ValueError("kind is 'global' or 'local'")
    if route not in ("decode", "prefill"):
        raise ValueError("route is 'decode' or 'prefill'")
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive")
    return int(max_rows)


def record_bytes(g: Inkling2Geometry, kv_format: str = "bf16") -> int:
    """Bytes of one token's physical KV record."""
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in Inkling"
        )
    if kv_format in GQA_ALL_INT_FORMATS:
        return integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format).record_bytes
    if kv_format not in ("bf16", "fp8"):
        raise ValueError("unsupported Inkling KV format")
    return g.record_elems + g.kv_heads * 8 if kv_format == "fp8" else g.record_elems * 2


def page_stride_bytes(g: Inkling2Geometry, kind: str = "global", kv_format: str = "bf16") -> int:
    """Bytes of one physical KV page (includes 4 ``sealkv_i4`` block headers for BMS formats)."""
    if kind not in KINDS:
        raise ValueError("kind is 'global' or 'local'")
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in Inkling"
        )
    if kv_format in GQA_BMS_FORMATS:
        if kind != "global":
            raise ValueError(f"Inkling local/SWA attention does not support BMS format {kv_format!r}")
        if g.page_rows != KV_BMS_SEAL_ROWS:
            raise ValueError(
                f"Inkling BMS kv_format {kv_format!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
                f"got {g.page_rows}"
            )
        return integer_page_layout(
            g.kv_heads, g.head_dim, g.head_dim, kv_format, page_rows=g.page_rows
        ).page_stride_bytes
    return g.page_rows * record_bytes(g, kv_format)


def prefill_tokens(g: Inkling2Geometry) -> int:
    """Rows per CTA of the prefill route: a 64-row M tile of (token, head) pairs."""
    return 64 // (g.heads // g.kv_heads)


def device_max_splits(sm_count: int, max_splits: int = DEFAULT_MAX_SPLITS) -> int:
    """Static per-device split cap derived from ``cudaDevAttrMultiProcessorCount``.

    - ``sm_count >= 128`` (RTX PRO 6000 188 SMs, RTX 5090 170 SMs): up to 32 splits
    - ``64 <= sm_count < 128`` (mid-SM SM120 cards): up to 16 splits
    - ``0 < sm_count < 64`` (GB10 48 SMs, off the serving path): up to 8 splits
    """
    cap = max(1, int(max_splits))
    sms = int(sm_count)
    if sms <= 0:
        return cap
    if sms < 64:
        limit = 8
    elif sms < 128:
        limit = 16
    else:
        limit = 32
    return max(1, min(cap, limit))


def row_splits(context_len: int, max_splits: int = DEFAULT_MAX_SPLITS,
               split_chunk: int = DEFAULT_SPLIT_CHUNK, sm_count: int | None = None) -> int:
    """Per-row split count chosen on device for a row with ``context_len`` keys (``pos + 1``)."""
    if int(split_chunk) <= 0:
        raise ValueError("split_chunk must be positive")
    cap = max(1, int(max_splits)) if sm_count is None else device_max_splits(sm_count, max_splits)
    n = (int(context_len) + int(split_chunk) - 1) // int(split_chunk)
    return max(1, min(cap, n))


def attention_scratch_bytes(g: Inkling2Geometry, kind: str, route: str, rows: int,
                            max_splits: int = DEFAULT_MAX_SPLITS, *, split_prefill: bool = False) -> int:
    rows = max(int(rows), 1)
    if kind == "global" and (route == "decode" or split_prefill) and int(max_splits) > 1:
        jobs = 0
        if split_prefill:
            width = stripe_rows(max_splits)
            # The panel decision uses 16 bytes of the jobs alignment padding.
            jobs = _align(16 + 4 * STRIPES * (1 + width * max(1, max_splits // 4)))
            slots = width * STRIPES * (max_splits // 4) + (width // 2) * max_splits
        else:
            slots = rows * max_splits
        return jobs + _align(slots * g.heads * g.head_dim * 4) + _align(slots * g.heads * 4)
    return _ALIGN


def _is_inkling2_mini_geometry(g: Inkling2Geometry) -> bool:
    return (
        g.heads == INKLING2_MINI.heads
        and g.kv_heads == INKLING2_MINI.kv_heads
        and g.head_dim == INKLING2_MINI.head_dim
        and g.window == INKLING2_MINI.window
        and g.rel_extent == INKLING2_MINI.rel_extent
        and g.ring_rows == INKLING2_MINI.ring_rows
        and g.page_rows == INKLING2_MINI.page_rows
    )


def _is_m128_int_prefill_supported(g: Inkling2Geometry, kind: str) -> bool:
    """Return True when Inkling 2 geometry fits M=128 paired SMEM-staged integer prefill."""
    group = g.heads // g.kv_heads
    abi_tokens = 64 // group
    return (
        g.head_dim == 128
        and g.page_rows == 64
        and g.extent(kind) % 8 == 0
        and abi_tokens > 0
        and 2 * abi_tokens * group <= 128
        and (kind == "global" or g.ring_rows >= 64)
    )


class _GlobalAttention:
    def __init__(self, g: Inkling2Geometry, route: str, max_splits: int, split_chunk: int, kv_format: str,
                 split_prefill: bool = False):
        self.g, self.route = g, route
        self.max_splits = int(max_splits)
        self.split_chunk = int(split_chunk)
        decode = route == "decode"
        per_row = (decode or split_prefill) and self.max_splits > 1
        self.runtime_sm_count = per_row
        self.split_prefill = split_prefill
        self.stripe = stripe_rows(self.max_splits)
        self.full_pitch_rows = full_pitch_rows(self.max_splits) if split_prefill else 0
        self.panel_pages = panel_pages(self.max_splits, self.split_chunk, g.heads // g.kv_heads) if split_prefill else 0
        if not decode and kv_format == "fp8" and _is_inkling2_mini_geometry(g):
            self.attn = InklingMiniGlobalFp8Prefill(softmax_scale=g.softmax_scale, kv_format="fp8")
        elif not decode and kv_format in GQA_ALL_INT_FORMATS and _is_m128_int_prefill_supported(g, "global"):
            cls = InklingSplitPrefill if split_prefill else InklingM128IntPrefill
            self.attn = cls(
                heads=g.heads, kv_heads=g.kv_heads, window=0, paged=True,
                extent=g.extent("global"), softmax_scale=g.softmax_scale,
                kv_format=kv_format, page_rows=g.page_rows, ring_rows=g.ring_rows,
                **({"split_chunk": self.split_chunk} if split_prefill else {}),
            )
        else:
            self.attn = InklingGqaAttention(
                heads=g.heads, kv_heads=g.kv_heads, tokens=1 if decode else prefill_tokens(g), window=0, paged=True,
                extent=g.extent("global"), softmax_scale=g.softmax_scale, direct=not per_row, page_rows=g.page_rows,
                ring_rows=g.ring_rows, kv_format=kv_format, per_row_splits=per_row, split_chunk=self.split_chunk)
        self.merge = (
            InklingSplitMerge(heads=g.heads, v_head=g.head_dim, per_row_splits=True, split_chunk=self.split_chunk)
            if per_row else None
        )

    def key(self) -> tuple:
        return (self.attn.key(), None if self.merge is None else self.merge.key(),
                self.route, self.max_splits, self.split_chunk, self.runtime_sm_count)

    @cute.jit
    def run(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
            table_indices: cute.Pointer, seq_first: cute.Pointer, tile_rows: cute.Pointer,
            rel: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
            table_stride: Int32, tiles: Int32, device_sm_count: Int32, stream: cuda.CUstream,
            live_rows_ptr: cute.Pointer | None = None):
        base = Int64(scratch.toint())
        partials = cute.make_ptr(cutlass.Float32, base, cute.AddressSpace.gmem, assumed_align=16)
        slots = Int64(rows) * Int64(self.max_splits)
        if cutlass.const_expr(self.split_prefill):
            slots = Int64(self.stripe * STRIPES * (self.max_splits // 4) + (self.stripe // 2) * self.max_splits)
        lse_off = base + (slots * Int64(self.g.heads * self.g.head_dim * 4)
                          + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)
        lse = cute.make_ptr(cutlass.Float32, lse_off, cute.AddressSpace.gmem, assumed_align=16)
        # The ring operands (kv_step, ring_slots, seq_first) are unused on the paged route.
        if cutlass.const_expr(self.merge is not None):
            limit = Int32(self.max_splits)
            if device_sm_count > Int32(0):
                if device_sm_count < Int32(64):
                    limit = Int32(8)
                elif device_sm_count < Int32(128):
                    limit = Int32(16)
                else:
                    limit = Int32(32)
            active_splits = Int32(self.max_splits)
            if limit < active_splits:
                active_splits = limit
            if active_splits < Int32(1):
                active_splits = Int32(1)
            if cutlass.const_expr(live_rows_ptr is None):
                if cutlass.const_expr(self.split_prefill):
                    jobs_off = lse_off + (slots * Int64(self.g.heads * 4)
                                          + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)
                    state = cute.make_ptr(Int32, jobs_off, cute.AddressSpace.gmem, assumed_align=16)
                    jobs = state + Int64(4)
                    low_slots = Int64(self.stripe * STRIPES * (self.max_splits // 4))
                    panel = partials + low_slots * Int64(self.g.heads * self.g.head_dim)
                    if (tiles > Int32(0)) & (rows > Int32(0)):
                        # All decisions based on positions or table contents stay
                        # on device. Short requests retain the pooled graph.
                        checked = Int32(0)
                        if cutlass.const_expr(self.panel_pages > 0):
                            if (rows >= Int32(self.stripe * STRIPES)) & (rows <= Int32(self.panel_pages * 64)):
                                self.attn.check_panel(positions, seq_first, table_indices, state, rows,
                                                      table_stride, Int32(self.panel_pages),
                                                      (device_sm_count // Int32(STRIPES)) * Int32(STRIPES),
                                                      Int32(self.stripe * STRIPES), Int32(low_slots),
                                                      active_splits).launch(
                                    grid=(1, 1, 1), block=(256, 1, 1), stream=stream)
                                self.attn.expand_panel(kv_cache, positions, page_table, table_indices,
                                                       table_stride, rows, state, panel).launch(
                                    grid=(self.panel_pages, self.g.kv_heads, 1), block=(256, 1, 1), stream=stream)
                                checked = Int32(1)
                        # The graph covers the logical grid, independent of
                        # context. Only descriptor ownership changes on device.
                        for start in cutlass.range(Int32(0), rows, self.stripe * STRIPES, unroll=1):
                            offset = Int64(start)
                            n = Int32(cutlass.select_(rows - start < Int32(self.stripe * STRIPES),
                                                     rows - start, Int32(self.stripe * STRIPES)))
                            # Pool both stripe queues for a short tail. All splits then
                            # run independently, without a private CTA looping over
                            # the full context. Keep the same partials and merge order.
                            pooled = n <= Int32(self.full_pitch_rows)
                            width = Int32(cutlass.select_(pooled, Int32(self.full_pitch_rows), Int32(self.stripe)))
                            pitch = Int32(cutlass.select_(pooled, active_splits, Int32(self.max_splits // 4)))
                            stripes = (n + width - Int32(1)) // width
                            if rows <= Int32(self.full_pitch_rows):
                                self.attn.pooled_compute(
                                    q, kv_cache, positions, seq_first, page_table, table_indices, rel, sinks, out,
                                    table_stride, partials, lse, rows, active_splits,
                                ).launch(grid=(_WORKERS * self.g.kv_heads, 1, 1), block=(256, 1, 1), stream=stream)
                            else:
                                self.attn.plan(positions + offset, seq_first + offset, jobs, start, n, width, pitch,
                                               active_splits, checked, state).launch(
                                    grid=(stripes, 1, 1), block=(WAVE_ROWS, 1, 1), stream=stream)
                                # One resident M128 CTA per SM. Deep workers own
                                # fixed slots and drain immediately on shallow waves.
                                workers = Int32(_WORKERS * self.g.kv_heads)
                                if (stripes == Int32(STRIPES)) & (device_sm_count >= Int32(STRIPES)):
                                    workers = (Int32(DEEP_WORKERS * self.g.kv_heads)
                                               + device_sm_count // Int32(STRIPES))
                                self.attn.compute(
                                    q, kv_cache, positions, page_table, table_indices, rel, sinks, out,
                                    table_stride, partials, lse, jobs, width, pitch, active_splits, n,
                                    checked, state, panel, start,
                                ).launch(grid=(workers, 1, stripes), block=(256, 1, 1), stream=stream)
                            self.merge._prefill_merge(partials, lse, positions, sinks, out, jobs, n, width, pitch,
                                                      active_splits, checked, state, start, self.attn.max_tokens).launch(
                                grid=((self.g.heads + 7) // 8, n, 1), block=(256, 1, 1), stream=stream)
                else:
                    self.attn(q, kv_cache, kv_cache, positions, page_table, table_indices, tile_rows, seq_first, seq_first,
                              rel, sinks, out, partials, lse, rows, table_stride, tiles, active_splits, stream)
                    self.merge(partials, lse, positions, sinks, out, rows, active_splits, stream)
            else:
                self.attn._launch_inkling(q, kv_cache, kv_cache, positions, page_table, table_indices, tile_rows,
                                          seq_first, seq_first, rel, sinks, out, partials, lse, rows, table_stride,
                                          tiles, active_splits, stream, live_rows_ptr=live_rows_ptr)
                self.merge._launch_inkling(partials, lse, positions, sinks, out, rows, active_splits, stream,
                                           live_rows_ptr=live_rows_ptr)
        else:
            if cutlass.const_expr(live_rows_ptr is None):
                self.attn(q, kv_cache, kv_cache, positions, page_table, table_indices, tile_rows, seq_first, seq_first, rel,
                          sinks, out, partials, lse, rows, table_stride, tiles, Int32(1), stream)
            else:
                self.attn._launch_inkling(q, kv_cache, kv_cache, positions, page_table, table_indices, tile_rows,
                                          seq_first, seq_first, rel, sinks, out, partials, lse, rows, table_stride,
                                          tiles, Int32(1), stream, live_rows_ptr=live_rows_ptr)


class _GlobalAttentionDecode(_GlobalAttention):
    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 table_indices: cute.Pointer, seq_first: cute.Pointer, tile_rows: cute.Pointer,
                 rel: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 table_stride: Int32, tiles: Int32, device_sm_count: Int32, stream: cuda.CUstream):
        self.run(q, kv_cache, positions, page_table, table_indices, seq_first, tile_rows, rel, sinks, out, scratch,
                 rows, table_stride, tiles, device_sm_count, stream)


class _GlobalAttentionDirect(_GlobalAttention):
    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 table_indices: cute.Pointer, seq_first: cute.Pointer, tile_rows: cute.Pointer,
                 rel: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                 table_stride: Int32, tiles: Int32, stream: cuda.CUstream):
        self.run(q, kv_cache, positions, page_table, table_indices, seq_first, tile_rows, rel, sinks, out, scratch,
                 rows, table_stride, tiles, Int32(0), stream)


class _GlobalAttentionDecodeLive:
    """``_GlobalAttentionDecode`` with a trailing ``live_rows_ptr``: decode rows past it exit."""

    def __init__(self, inner: _GlobalAttentionDecode):
        self.inner = inner
        self.attn = inner.attn

    def key(self) -> tuple:
        return self.inner.key()

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 table_indices: cute.Pointer, seq_first: cute.Pointer, tile_rows: cute.Pointer,
                 rel: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, table_stride: Int32, tiles: Int32,
                 device_sm_count: Int32, stream: cuda.CUstream):
        self.inner.run(q, kv_cache, positions, page_table, table_indices, seq_first, tile_rows, rel, sinks, out,
                       scratch, rows, table_stride, tiles, device_sm_count, stream, live_rows_ptr=live_rows_ptr)


class _GlobalAttentionDirectLive:
    """``_GlobalAttentionDirect`` with a trailing ``live_rows_ptr``: decode rows past it exit."""

    def __init__(self, inner: _GlobalAttentionDirect):
        self.inner = inner
        self.attn = inner.attn

    def key(self) -> tuple:
        return self.inner.key()

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 table_indices: cute.Pointer, seq_first: cute.Pointer, tile_rows: cute.Pointer,
                 rel: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, table_stride: Int32, tiles: Int32,
                 stream: cuda.CUstream):
        self.inner.run(q, kv_cache, positions, page_table, table_indices, seq_first, tile_rows, rel, sinks, out,
                       scratch, rows, table_stride, tiles, Int32(0), stream, live_rows_ptr=live_rows_ptr)


class _LocalAttention:
    def __init__(self, g: Inkling2Geometry, route: str, kv_format: str):
        self.g, self.route = g, route
        if route == "prefill" and kv_format == "bf16" and _is_inkling2_mini_geometry(g):
            self.attn = InklingMiniLocalBf16Prefill(softmax_scale=g.softmax_scale, kv_format="bf16")
        elif route == "prefill" and kv_format == "i8" and _is_m128_int_prefill_supported(g, "local"):
            self.attn = InklingM128IntPrefill(
                heads=g.heads, kv_heads=g.kv_heads, window=g.window, paged=False,
                extent=g.extent("local"), softmax_scale=g.softmax_scale,
                kv_format=kv_format, page_rows=g.page_rows, ring_rows=g.ring_rows,
            )
        else:
            self.attn = InklingGqaAttention(
                heads=g.heads, kv_heads=g.kv_heads, tokens=1 if route == "decode" else prefill_tokens(g),
                window=g.window, paged=False, extent=g.extent("local"), softmax_scale=g.softmax_scale, direct=True,
                page_rows=g.page_rows, ring_rows=g.ring_rows, kv_format=kv_format)
        self.commit = MimoRingCommit(record=g.record_elems, ring_rows=g.ring_rows, record_bytes=record_bytes(g, kv_format))

    def key(self) -> tuple:
        return (self.attn.key(), self.route)

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, tile_rows: cute.Pointer, rel: cute.Pointer, sinks: cute.Pointer,
                 out: cute.Pointer, scratch: cute.Pointer, rows: Int32, tiles: Int32, stream: cuda.CUstream):
        f32 = cute.make_ptr(cutlass.Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        i32 = cute.make_ptr(cutlass.Int32, Int64(seq_first.toint()), cute.AddressSpace.gmem, assumed_align=4)
        self.attn(q, ring, kv_step, positions, i32, i32, tile_rows, ring_slots, seq_first, rel, sinks, out, f32, f32, rows,
                  Int32(0), tiles, Int32(1), stream)
        self.commit(kv_step, ring, ring_slots, seq_first, rows, stream)

    @cute.jit
    def run_live(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, tile_rows: cute.Pointer, rel: cute.Pointer,
                 sinks: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, tiles: Int32, stream: cuda.CUstream):
        f32 = cute.make_ptr(cutlass.Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        i32 = cute.make_ptr(cutlass.Int32, Int64(seq_first.toint()), cute.AddressSpace.gmem, assumed_align=4)
        self.attn._launch_inkling(q, ring, kv_step, positions, i32, i32, tile_rows, ring_slots, seq_first, rel, sinks,
                                  out, f32, f32, rows, Int32(0), tiles, Int32(1), stream, live_rows_ptr=live_rows_ptr)
        # The ring commit's sequence ends come from the live rows, not the bucket.
        self.commit._launch(kv_step, ring, ring_slots, seq_first, rows, stream, live_rows_ptr=live_rows_ptr)


class _LocalAttentionLive:
    """``_LocalAttention`` with a trailing ``live_rows_ptr``: decode rows past it exit."""

    def __init__(self, inner: _LocalAttention):
        self.inner = inner
        self.attn = inner.attn

    def key(self) -> tuple:
        return self.inner.key()

    @cute.jit
    def __call__(self, q: cute.Pointer, kv_step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, seq_first: cute.Pointer, tile_rows: cute.Pointer, rel: cute.Pointer,
                 sinks: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, tiles: Int32, stream: cuda.CUstream):
        self.inner.run_live(q, kv_step, ring, positions, ring_slots, seq_first, tile_rows, rel, sinks, out, scratch,
                            live_rows_ptr, rows, tiles, stream)


#: KV formats with a ``live_rows`` decode route (bitwise against the exact program).
LIVE_KV_FORMATS = ("bf16", "fp8", "i8", "i8:i4", "i4")


def compile_inkling2_attention_aot(g: Inkling2Geometry = INKLING2_SMALL, *, kind: str, route: str, max_rows: int,
                                   max_splits: int = DEFAULT_MAX_SPLITS, split_chunk: int = DEFAULT_SPLIT_CHUNK,
                                   kv_format: str = "bf16", live_rows: bool = False, split_prefill: bool = False):
    """Biased-sink GQA attention of ``kind`` for ``rows <= max_rows``; see the module docstring.

    ``live_rows`` (decode only) appends ``live_rows_ptr`` after ``scratch``: attention tiles,
    split merges and the local ring commit past the live rows exit, and the ring commit
    ends each sequence at its last live row. Its formats are an explicit list, independent of
    the kernel specialization a geometry selects: BF16, FP8 and the K1 integer records
    (``i8``, ``i8:i4``, ``i4``; the global ``i8:i8`` verify kernel included). BMS pages and any
    other format fail closed.

    Set split_prefill only for a matching i4 prefill and decode pair. It
    requires the runtime SM-count scalar and a bounded planner plus FP32
    partials for at most 4096 (row, split) slots per head. Existing unsplit contracts stay unchanged.
    """
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {live_rows!r}")
    if live_rows and route != "decode":
        raise ValueError("Inkling attention live_rows is decode only")
    if live_rows and kv_format not in LIVE_KV_FORMATS:
        raise ValueError(f"Inkling attention live_rows has no route for kv_format {kv_format!r} "
                         f"(supported: {', '.join(LIVE_KV_FORMATS)})")
    max_rows = _check(kind, route, max_rows)
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in Inkling attention"
        )
    if kind == "local" and kv_format in GQA_BMS_FORMATS:
        raise ValueError(f"Inkling local/SWA attention does not support BMS format {kv_format!r}")
    if kv_format not in (("bf16", "fp8", *GQA_ALL_INT_FORMATS) if kind == "global" else ("bf16", "fp8", "i8")):
        raise ValueError("unsupported Inkling global/local KV format")
    is_bms = kv_format in GQA_BMS_FORMATS
    if is_bms and g.page_rows != KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"Inkling BMS kv_format {kv_format!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
            f"got {g.page_rows}"
        )
    if not 1 <= int(max_splits) <= MAX_SPLITS:
        raise ValueError(f"max_splits must be in 1..{MAX_SPLITS}")
    if int(split_chunk) <= 0:
        raise ValueError("split_chunk must be positive")
    if not isinstance(split_prefill, bool):
        raise ValueError("split_prefill must be a bool")
    if split_prefill and not (
        kind == "global" and route == "prefill" and kv_format in ("i4", "i8:i4", "i4m", "i8:i4m")
        # Match decode's single-warp i4 route. This also leaves room
        # for every deep queue group in the M128 shared buffers.
        and g.heads // g.kv_heads <= 8
        and _is_m128_int_prefill_supported(g, kind) and int(max_splits) > 1
    ):
        raise ValueError("split_prefill requires M128 global i4 prefill with multiple splits and GQA group <= 8")
    n, d, r, extent = g.heads, g.head_dim, g.record_elems, g.extent(kind)
    q = Operand("q", torch.bfloat16, f"[rows,{n},{d}]")
    rel = Operand("rel", torch.bfloat16, f"[rows,{n},{extent}]", align=16,
                  note="additive bias per (row, head, distance back); zero beyond the extent")
    sinks = Operand("sinks", torch.float32, f"[rows,{n}]", align=4, note="unscaled sink logit per (row, head)")
    out = Operand("out", torch.bfloat16, f"[rows,{n},{d}]", "out")
    scratch = Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch")
    runtime_sm_count = kind == "global" and (route == "decode" or split_prefill) and int(max_splits) > 1
    if kind == "global":
        cls = _GlobalAttentionDecode if runtime_sm_count else _GlobalAttentionDirect
        launch = cls(g, route, max_splits, split_chunk, kv_format, split_prefill)
        kv_shape = (
            f"[pages,{page_stride_bytes(g, kind, kv_format)}]"
            if is_bms
            else f"[pages*{g.page_rows},{record_bytes(g, kv_format)} bytes]"
        )
        operands = (q, Operand("kv_cache", torch.uint8 if kv_format != "bf16" else torch.bfloat16, kv_shape),
                    Operand("positions", torch.int64, "[rows]", align=8),
                    Operand("page_table", torch.int32, "[tables,table_stride]", align=4),
                    Operand("table_indices", torch.int32, "[rows]", align=4),
                    Operand("seq_first", torch.int32, "[rows]", align=4),
                    Operand("tile_rows", torch.int32, "[tiles]", align=4), rel, sinks, out, scratch)
        scalars = (Scalar("rows"), Scalar("table_stride"), Scalar("tiles"))
        if runtime_sm_count:
            scalars += (Scalar("device_sm_count"),)
    else:
        launch = _LocalAttention(g, route, kv_format)
        dtype = torch.bfloat16 if kv_format == "bf16" else torch.uint8
        width = r if kv_format == "bf16" else record_bytes(g, kv_format)
        operands = (q, Operand("kv_step", dtype, f"[rows,{width}]"),
                    Operand("ring", dtype, f"[rings*{g.ring_rows},{width}]", "inout"),
                    Operand("positions", torch.int64, "[rows]", align=8),
                    Operand("ring_slots", torch.int64, "[rows]", align=8),
                    Operand("seq_first", torch.int32, "[rows]", align=4),
                    Operand("tile_rows", torch.int32, "[tiles]", align=4), rel, sinks, out, scratch)
        scalars = (Scalar("rows"), Scalar("tiles"))
    geometry = {"kind": kind, "route": route, "heads": n, "kv_heads": g.kv_heads, "head_dim": d,
                "record_elems": r, "record_bytes": record_bytes(g, kv_format),
                "cache_abi": 2, "kv_format": kv_format, "scale_offset": g.record_elems if kv_format == "fp8" else 0,
                "max_rows": max_rows, "window": g.window if kind == "local" else 0, "extent": extent,
                "ring_rows": g.ring_rows, "page_rows": g.page_rows, "sinks": "per_row_head",
                "max_splits": int(max_splits) if runtime_sm_count else 1,
                "split_chunk": int(split_chunk) if runtime_sm_count else 0,
                "runtime_sm_count": runtime_sm_count,
                "rows_per_cta": launch.attn.tokens}
    if split_prefill:
        geometry["split_prefill"] = True
        geometry["split_window_rows"] = stripe_rows(max_splits)
        geometry["split_parallel_stripes"] = STRIPES
    if is_bms:
        bms_layout = integer_record_layout(g.kv_heads, d, d, kv_format)
        bms_page = integer_page_layout(g.kv_heads, d, d, kv_format, page_rows=g.page_rows)
        bms_channels = integer_bms_channels(bms_layout)
        geometry.update({
            "kv_cache": kv_format,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "header_bytes": bms_page.header_bytes,
            "page_stride_bytes": bms_page.page_stride_bytes,
            "staging_channels": bms_channels,
            "staging_row_bytes": bms_channels * 2,
        })
    if live_rows:
        reason = launch.attn.live_rows_unsupported() if isinstance(launch.attn, InklingGqaAttention) else (
            f"{type(launch.attn).__name__} has no live_rows route")
        if reason is not None:
            raise ValueError(reason)
        if kind == "global":
            launch = (_GlobalAttentionDecodeLive if runtime_sm_count else _GlobalAttentionDirectLive)(launch)
        else:
            launch = _LocalAttentionLive(launch)
        operands = with_live_rows(operands, True)
        geometry["live_rows"] = True
    return compile_program(
        launch, name=f"inkling2_{kind}_attention", operands=operands, scalars=scalars,
        key=("cache_v2", max_rows, kind, route, kv_format, launch.key()) + (("live_rows",) if live_rows else ()),
        geometry=geometry,
        scratch={"scratch": lambda rows: attention_scratch_bytes(g, kind, route, rows, max_splits, split_prefill=split_prefill)},
        doc=__doc__,
    )


def _check_inkling_bms_seal_args(g: Inkling2Geometry, kv_format: str) -> str:
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in Inkling BMS sealers"
        )
    if kv_format not in GQA_BMS_FORMATS:
        raise ValueError(
            f"Inkling BMS sealer requires one of {GQA_BMS_FORMATS}, got {kv_format!r}"
        )
    if g.page_rows != KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"Inkling BMS sealer requires page_rows == {KV_BMS_SEAL_ROWS}, got {g.page_rows}"
        )
    if (g.kv_heads, g.head_dim) not in ((8, 128), (4, 128)):
        raise ValueError(
            f"Inkling BMS sealer supports (kv_heads, head_dim) in ((8, 128), (4, 128)), "
            f"got ({g.kv_heads}, {g.head_dim})"
        )
    return kv_format.replace(":", "_")


def compile_inkling2_bms_seal_aot(
    g: Inkling2Geometry = INKLING2_SMALL,
    *,
    kv_format: str = "i4m",
    name: str | None = None,
) -> AotProgram:
    """Compile the family-prefixed 64-token Inkling BMS page sealer reading from open-page staging.

    Delegates directly to :func:`b12x.integration.cuteafd.gqa_bms_seal.compile_gqa_bms_seal_aot`
    (with ``num_pages: int64`` bounds guard and exact ``sealkv_i4`` / ``shared/bms_kernels.rs``
    geometry alignment).
    """
    tag = _check_inkling_bms_seal_args(g, kv_format)
    resolved_name = name if name is not None else f"{g.name}_bms_seal_kv_{tag}"
    return compile_gqa_bms_seal_aot(
        kv_heads=g.kv_heads,
        head_dim=g.head_dim,
        kv_format=kv_format,
        name=resolved_name,
    )


def compile_inkling2_bms_seal_from_launch_rows_aot(
    g: Inkling2Geometry = INKLING2_SMALL,
    *,
    kv_format: str = "i4m",
    name: str | None = None,
) -> AotProgram:
    """Compile the family-prefixed 64-token Inkling BMS prefill sealer reading from ``BmsLaunchRows``.

    Delegates directly to
    :func:`b12x.integration.cuteafd.gqa_bms_seal.compile_gqa_bms_seal_from_launch_rows_aot`
    (with ``num_pages: int64`` bounds guard and exact byte-for-byte identity with
    :func:`compile_inkling2_bms_seal_aot`).
    """
    tag = _check_inkling_bms_seal_args(g, kv_format)
    resolved_name = name if name is not None else f"{g.name}_bms_seal_from_kv_{tag}"
    return compile_gqa_bms_seal_from_launch_rows_aot(
        kv_heads=g.kv_heads,
        head_dim=g.head_dim,
        kv_format=kv_format,
        name=resolved_name,
    )
