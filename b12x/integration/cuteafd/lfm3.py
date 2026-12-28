"""LFM3 BF16 gated depthwise convolution over packed sequence segments.

Projection columns are B | C | x on each rank. The state holds seven rounded
B*x rows oldest-first. All rows read the old state before segment tails commit
their replacement. Each active slot must occur in only one contiguous segment.
The first row of a new request starts with a zeroed state.
"""
from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2,
    rsqrt_approx_ftz_f32,
    st_global_v4_u32,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS,
    GQA_BMS_FORMATS,
    GQA_INT_FORMATS,
    integer_bms_channels,
    integer_page_layout,
    integer_record_layout,
    store_bms_open_head_strided32,
    store_int_head_strided32,
    zero_record_pad,
)
from b12x.attention._shared.gqa_bms_rht128 import rht_bms_head_strided32
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    is_bms_fmt,
    zero_bms_page_headers,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16, _fp8_scale, _reduction_storage, _warp_max, _warp_sum
from ._live_rows import exit_thread, issue_live_rows, load_live_rows, load_row_held, resolve_live_rows, with_live_rows
from ._mimo_kernels import LOG2_E
from ._qwen4_kernels import _sigmoid
from .gqa_bms_seal import validate_launch_rows_stride, validate_staging_slot_stride
from .pointwise import _add, _mul, _sqrt_rn, _sub, _view


def _check_live_rows(live_rows: bool) -> None:
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")


class ShortConv:
    threads = 128
    taps = 7

    def __init__(self, channels):
        self.channels = channels

    @cute.jit
    def gated_input(self, proj: cute.Pointer, row: Int64, channel: Int64):
        address = row * Int64(3 * self.channels) + channel
        return BFloat16(Float32(proj[address]) * Float32(proj[address + 2 * self.channels]))

    @cute.jit
    def _launch(self, proj: cute.Pointer, weight: cute.Pointer, history: cute.Pointer,
                first: cute.Pointer, slots: cute.Pointer, out: cute.Pointer,
                rows: Int32, history_stride: Int64, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        grid = (rows, self.channels // self.threads, 1)
        if cutlass.const_expr(live_rows_ptr is None):
            self.convolve(proj, weight, history, first, slots, out, history_stride).launch(
                grid=grid, block=(self.threads, 1, 1), stream=stream)
            self.commit(proj, history, first, slots, rows, history_stride).launch(
                grid=grid, block=(self.threads, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.convolve(proj, weight, history, first, slots, out, history_stride, rows, live_rows_ptr).launch(
                    grid=grid, block=(self.threads, 1, 1), stream=stream)
                self.commit(proj, history, first, slots, rows, history_stride, live_rows_ptr).launch(
                    grid=grid, block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, proj: cute.Pointer, weight: cute.Pointer, history: cute.Pointer,
                 first: cute.Pointer, slots: cute.Pointer, out: cute.Pointer,
                 rows: Int32, history_stride: Int64, stream: cuda.CUstream):
        self._launch(proj, weight, history, first, slots, out, rows, history_stride, stream)

    @cute.kernel
    def convolve(self, proj: cute.Pointer, weight: cute.Pointer, history: cute.Pointer,
                 first: cute.Pointer, slots: cute.Pointer, out: cute.Pointer, history_stride: Int64,
                 rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        col = Int64(cute.arch.block_idx()[1]) * self.threads + Int64(cute.arch.thread_idx()[0])
        begin = Int64(first[row])
        slot = Int64(slots[row])
        result = BFloat16(0)
        if slot >= 0:
            acc = Float32(0)
            for tap in cutlass.range_constexpr(self.taps):
                src = row - (self.taps - 1 - tap)
                x = BFloat16(0)
                if src < begin:
                    x = history[slot * history_stride + (self.taps + src - begin) * self.channels + col]
                else:
                    x = self.gated_input(proj, src, col)
                acc = _add(acc, _mul(Float32(x), Float32(weight[col * self.taps + tap])))
            c = Float32(proj[row * (3 * self.channels) + self.channels + col])
            result = BFloat16(Float32(BFloat16(acc)) * c)
        if cutlass.const_expr(live_rows_ptr is not None):
            # Checked at the only store: the header load overlaps the row's reads. A
            # row past the live count reads its bucket row (padded rows carry the -1
            # slot sentinel) and stores nothing.
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        out[row * self.channels + col] = result

    @cute.kernel
    def commit(self, proj: cute.Pointer, history: cute.Pointer, first: cute.Pointer,
               slots: cute.Pointer, rows: Int32, history_stride: Int64,
               live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        col = Int64(cute.arch.block_idx()[1]) * self.threads + Int64(cute.arch.thread_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            slot = load_row_held(slots, row)
        else:
            slot = Int64(slots[row])
        effective_rows = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            effective_rows = resolve_live_rows(raw_live, rows)
            if row >= Int64(effective_rows):
                exit_thread()
        last = row + 1 == Int64(effective_rows)
        if row + 1 < Int64(effective_rows):
            last = Int64(first[row + 1]) != Int64(first[row]) or Int64(slots[row + 1]) != slot
        if slot >= 0 and last:
            begin = Int64(first[row])
            for tap in cutlass.range_constexpr(self.taps):
                src = row - (self.taps - 1 - tap)
                x = BFloat16(0)
                if src < begin:
                    # Source is later in the same channel, so the oldest-first
                    # traversal never clobbers a value that is still needed.
                    x = history[slot * history_stride + (self.taps + src - begin) * self.channels + col]
                else:
                    x = self.gated_input(proj, src, col)
                history[slot * history_stride + tap * self.channels + col] = x


class _ShortConvLive:
    def __init__(self, inner: ShortConv):
        self.inner = inner

    @cute.jit
    def __call__(self, proj: cute.Pointer, weight: cute.Pointer, history: cute.Pointer,
                 first: cute.Pointer, slots: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, history_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(proj, weight, history, first, slots, out, rows, history_stride, stream,
                           live_rows_ptr=live_rows_ptr)


def compile_short_conv(*, channels: int, max_rows: int, live_rows: bool = False):
    _check_live_rows(live_rows)
    if channels not in (1024, 2048) or not 1 <= max_rows <= 2**31 - 1:
        raise ValueError("invalid LFM3 short-convolution channels or row capacity")
    inner = ShortConv(channels)
    launch = _ShortConvLive(inner) if live_rows else inner
    return compile_program(
        launch, name="lfm3_short_conv", operands=with_live_rows((
            Operand("proj", torch.bfloat16, f"[rows,3,{channels}]"),
            Operand("weight", torch.bfloat16, f"[{channels},7]"),
            Operand("history", torch.bfloat16, f"[slots,7,{channels}]", "inout"),
            Operand("first", torch.int32, "[rows]"), Operand("slots", torch.int32, "[rows]"),
            Operand("out", torch.bfloat16, f"[rows,{channels}]", "out"),
        ), live_rows), scalars=(Scalar("rows"), Scalar("history_stride", "int64")),
        key=(channels, max_rows) + (("live_rows",) if live_rows else ()),
        geometry={"channels": channels, "taps": 7, "max_rows": max_rows,
                  "history": "oldest_first", "cache_abi": 1,
                  **({"live_rows": True} if live_rows else {})}, doc=__doc__)


class _ShortConvSpec:
    """A speculative step: ``convolve`` as ``ShortConv`` runs it, then every row's
    gated input goes to ``replay`` and ``history`` stays as it was. ``_ShortConvCommit``
    shifts the accepted rows in."""

    def __init__(self, inner: ShortConv):
        self.inner = inner

    @cute.jit
    def _launch(self, proj: cute.Pointer, weight: cute.Pointer, history: cute.Pointer,
                first: cute.Pointer, slots: cute.Pointer, out: cute.Pointer, replay: cute.Pointer,
                rows: Int32, history_stride: Int64, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        # No local alias of `self.inner`: a Python object cannot cross the run-time `if`.
        grid = (rows, self.inner.channels // self.inner.threads, 1)
        block = (self.inner.threads, 1, 1)
        if cutlass.const_expr(live_rows_ptr is None):
            self.inner.convolve(proj, weight, history, first, slots, out, history_stride).launch(
                grid=grid, block=block, stream=stream)
            self.record(proj, slots, replay).launch(grid=grid, block=block, stream=stream)
        else:
            if rows > Int32(0):
                self.inner.convolve(proj, weight, history, first, slots, out, history_stride, rows,
                                    live_rows_ptr).launch(grid=grid, block=block, stream=stream)
                self.record(proj, slots, replay, rows, live_rows_ptr).launch(grid=grid, block=block, stream=stream)

    @cute.jit
    def __call__(self, proj: cute.Pointer, weight: cute.Pointer, history: cute.Pointer,
                 first: cute.Pointer, slots: cute.Pointer, out: cute.Pointer, replay: cute.Pointer,
                 rows: Int32, history_stride: Int64, stream: cuda.CUstream):
        self._launch(proj, weight, history, first, slots, out, replay, rows, history_stride, stream)

    @cute.kernel
    def record(self, proj: cute.Pointer, slots: cute.Pointer, replay: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        col = Int64(cute.arch.block_idx()[1]) * self.inner.threads + Int64(cute.arch.thread_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            slot = load_row_held(slots, row)
        else:
            slot = Int64(slots[row])
        value = self.inner.gated_input(proj, row, col)
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        if slot >= 0:
            replay[row * self.inner.channels + col] = value


class _ShortConvSpecLive:
    def __init__(self, inner: _ShortConvSpec):
        self.inner = inner

    @cute.jit
    def __call__(self, proj: cute.Pointer, weight: cute.Pointer, history: cute.Pointer,
                 first: cute.Pointer, slots: cute.Pointer, out: cute.Pointer, replay: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, history_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(proj, weight, history, first, slots, out, replay, rows, history_stride, stream,
                           live_rows_ptr=live_rows_ptr)


def compile_short_conv_spec(*, channels: int, max_rows: int, live_rows: bool = False):
    """``lfm3_short_conv`` for a speculative verify step: the same outputs, the rows'
    gated inputs to ``replay`` BF16 ``[rows, channels]``, and ``history`` unchanged."""
    _check_live_rows(live_rows)
    if channels not in (1024, 2048) or not 1 <= max_rows <= 2**31 - 1:
        raise ValueError("invalid LFM3 short-convolution channels or row capacity")
    inner = _ShortConvSpec(ShortConv(channels))
    launch = _ShortConvSpecLive(inner) if live_rows else inner
    return compile_program(
        launch, name="lfm3_short_conv_spec", operands=with_live_rows((
            Operand("proj", torch.bfloat16, f"[rows,3,{channels}]"),
            Operand("weight", torch.bfloat16, f"[{channels},7]"),
            Operand("history", torch.bfloat16, f"[slots,7,{channels}]"),
            Operand("first", torch.int32, "[rows]"), Operand("slots", torch.int32, "[rows]"),
            Operand("out", torch.bfloat16, f"[rows,{channels}]", "out"),
            Operand("replay", torch.bfloat16, f"[rows,{channels}]", "out"),
        ), live_rows), scalars=(Scalar("rows"), Scalar("history_stride", "int64")),
        key=(channels, max_rows) + (("live_rows",) if live_rows else ()),
        geometry={"channels": channels, "taps": 7, "max_rows": max_rows,
                  "history": "oldest_first", "cache_abi": 1,
                  **({"live_rows": True} if live_rows else {})}, doc=compile_short_conv_spec.__doc__)


class _ShortConvCommit:
    """history[slot] = the last seven of (history[slot], replay[first .. first + keep))."""

    threads = 128
    taps = 7

    def __init__(self, channels):
        self.channels = channels

    @cute.jit
    def __call__(self, history: cute.Pointer, replay: cute.Pointer, tables: cute.Pointer,
                 sequences: Int32, history_stride: Int64, stream: cuda.CUstream):
        self.kernel(history, replay, tables, sequences, history_stride).launch(
            grid=(sequences, self.channels // self.threads, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, history: cute.Pointer, replay: cute.Pointer, tables: cute.Pointer,
               sequences: Int32, history_stride: Int64):
        seq = Int64(cute.arch.block_idx()[0])
        col = Int64(cute.arch.block_idx()[1]) * self.threads + Int64(cute.arch.thread_idx()[0])
        count = Int64(sequences)
        slot = Int64(tables[seq])
        first = Int64(tables[count + seq])
        keep = Int64(tables[2 * count + seq])
        if slot >= 0 and keep > 0:
            for tap in cutlass.range_constexpr(self.taps):
                # The source is a later history row or a replay row, so the
                # oldest-first traversal reads nothing it has written.
                source = keep + tap
                x = BFloat16(0)
                if source < self.taps:
                    x = history[slot * history_stride + source * self.channels + col]
                else:
                    x = replay[(first + source - self.taps) * self.channels + col]
                history[slot * history_stride + tap * self.channels + col] = x


def compile_short_conv_commit(*, channels: int):
    """After ``lfm3_short_conv_spec``: shift each sequence's accepted rows from
    ``replay`` into its history. ``tables`` i32 ``[3, sequences]``: history slot
    (negative: skip), the sequence's first step row, and the rows kept (zero: skip)."""
    if channels not in (1024, 2048):
        raise ValueError("invalid LFM3 short-convolution channels")
    return compile_program(
        _ShortConvCommit(channels), name="lfm3_short_conv_commit", operands=(
            Operand("history", torch.bfloat16, f"[slots,7,{channels}]", "inout"),
            Operand("replay", torch.bfloat16, f"[rows,{channels}]"),
            Operand("tables", torch.int32, "[3,sequences]"),
        ), scalars=(Scalar("sequences"), Scalar("history_stride", "int64")),
        key=(channels,), geometry={"channels": channels, "taps": 7, "history": "oldest_first", "cache_abi": 1},
        doc=compile_short_conv_commit.__doc__)


class _Rotary:
    def __init__(self, heads, active_pairs):
        self.heads = heads
        self.active_pairs = active_pairs

    @cute.jit
    def _launch(self, src: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(src, cos, sin, positions, out).launch(grid=(rows, self.heads, 1), block=(64, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(src, cos, sin, positions, out, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(64, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, src: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(src, cos, sin, positions, out, rows, stream)

    @cute.kernel
    def kernel(self, src: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
               positions: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int64(row) >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        pair = Int64(cute.arch.thread_idx()[0])
        index = (Int64(row) * self.heads + Int64(head)) * 128 + pair
        re = Float32(src[index])
        im = Float32(src[index + 64])
        pos = Int64(positions[Int64(row)])
        if pair < self.active_pairs and pos >= 0:
            c = Float32(cos[pos * 64 + pair])
            s = Float32(sin[pos * 64 + pair])
            out[index] = BFloat16(_sub(_mul(re, c), _mul(im, s)))
            out[index + 64] = BFloat16(_add(_mul(re, s), _mul(im, c)))
        else:
            out[index] = BFloat16(re)
            out[index + 64] = BFloat16(im)


class _RotaryLive:
    def __init__(self, inner: _Rotary):
        self.inner = inner

    @cute.jit
    def __call__(self, src: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(src, cos, sin, positions, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_rotary(*, heads: int, active_pairs: int, live_rows: bool = False):
    """Apply the vendor's half-head-stride rotary to normalized BF16 Q or K.

    Use compile_rope_tables_aot(rotary_span=128) with this layer kind's theta.
    The inactive frequency pairs are identities independent of their table rows.
    """
    _check_live_rows(live_rows)
    if heads not in (2, 4, 8, 16) or active_pairs not in (32, 64):
        raise ValueError("invalid LFM3 rotary head or active-pair count")
    inner = _Rotary(heads, active_pairs)
    launch = _RotaryLive(inner) if live_rows else inner
    return compile_program(
        launch, name="lfm3_rotary", operands=with_live_rows((
            Operand("src", torch.bfloat16, f"[rows,{heads},128]"),
            Operand("cos", torch.bfloat16, "[positions,64]"), Operand("sin", torch.bfloat16, "[positions,64]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("out", torch.bfloat16, f"[rows,{heads},128]", "out"),
        ), live_rows), scalars=(Scalar("rows"),),
        key=(heads, active_pairs) + (("live_rows",) if live_rows else ()),
        geometry={"heads": heads, "head_dim": 128, "active_pairs": active_pairs, "pair_stride": 64,
                  **({"live_rows": True} if live_rows else {})}, doc=__doc__)


def _gqa_record(kv_heads, fmt):
    if kv_heads not in (2, 4):
        raise ValueError("LFM3 requires two or four local KV heads")
    if fmt in ("i4mr", "i8:i4mr"):
        raise ValueError(f"rotated BMS KV format {fmt!r} (+RHT_128) is not yet supported in LFM3")
    if fmt in GQA_ALL_INT_FORMATS:
        return integer_record_layout(kv_heads, 128, 128, fmt).record_bytes
    if fmt == "fp8":
        return 2 * kv_heads * (128 + 4)
    if fmt == "bf16":
        return 4 * kv_heads * 128
    raise ValueError(f"unsupported LFM3 KV record {fmt!r}")


def _gqa_bms_page(kv_heads, fmt):
    if fmt not in GQA_BMS_FORMATS:
        return None
    return integer_page_layout(kv_heads, 128, 128, fmt, page_rows=KV_BMS_SEAL_ROWS)


class _KvPackLive:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer, cache: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(k, v, slots, cache, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_kv_pack(*, kv_heads, fmt, live_rows: bool = False):
    from .inkling2_glue import _Pack, _PackFp8, _PackInt
    _check_live_rows(live_rows)
    size = _gqa_record(kv_heads, fmt)
    if fmt in GQA_BMS_FORMATS:
        raise ValueError(f"lfm3_kv_pack does not support BMS format {fmt!r}; use compile_qkv_post")
    width = kv_heads * 128
    dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    shape = f"[slots,{2*width}]" if fmt == "bf16" else f"[slots,{size}]"
    kernel = _Pack(width) if fmt == "bf16" else _PackFp8(kv_heads) if fmt == "fp8" else _PackInt(kv_heads, 128, fmt)
    launch = _KvPackLive(kernel) if live_rows else kernel
    return compile_program(launch, name="lfm3_kv_pack", operands=with_live_rows((
        Operand("k", torch.bfloat16, f"[rows,{kv_heads},128]"),
        Operand("v", torch.bfloat16, f"[rows,{kv_heads},128]"),
        Operand("slots", torch.int64, "[rows]", align=8), Operand("cache", dtype, shape, "inout")), live_rows),
        scalars=(Scalar("rows"),), key=(kv_heads, fmt) + (("live_rows",) if live_rows else ()),
        geometry={"kv_heads": kv_heads, "head_dim": 128, "kv_format": fmt, "record_bytes": size,
                  **({"live_rows": True} if live_rows else {})})


class _Embedding:
    def __init__(self, vocab):
        self.vocab = vocab

    @cute.jit
    def _launch(self, table: cute.Pointer, tokens: cute.Pointer, out: cute.Pointer,
                rows: Int32, vocab_start: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(table, tokens, out, vocab_start).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(table, tokens, out, vocab_start, rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, table: cute.Pointer, tokens: cute.Pointer, out: cute.Pointer,
                 rows: Int32, vocab_start: Int32, stream: cuda.CUstream):
        self._launch(table, tokens, out, rows, vocab_start, stream)

    @cute.kernel
    def kernel(self, table: cute.Pointer, tokens: cute.Pointer, out: cute.Pointer, vocab_start: Int32,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        token = Int64(tokens[row]) - Int64(vocab_start)
        if cutlass.const_expr(live_rows_ptr is not None):
            # Resolved after the first row loads are issued, so the header load overlaps them.
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        for tile in cutlass.range_constexpr(8):
            col = Int64(tile * 256) + Int64(cute.arch.thread_idx()[0])
            value = BFloat16(0)
            if token >= 0 and token < self.vocab:
                value = table[token * 2048 + col]
            out[row * 2048 + col] = value


class _EmbeddingLive:
    def __init__(self, inner: _Embedding):
        self.inner = inner

    @cute.jit
    def __call__(self, table: cute.Pointer, tokens: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, vocab_start: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(table, tokens, out, rows, vocab_start, stream, live_rows_ptr=live_rows_ptr)


def compile_embedding(*, vocab, live_rows: bool = False):
    """Gather local tied-vocabulary rows before the shared TP all-reduce."""
    _check_live_rows(live_rows)
    if vocab not in (64000, 128000):
        raise ValueError("invalid LFM3 local vocabulary")
    inner = _Embedding(vocab)
    launch = _EmbeddingLive(inner) if live_rows else inner
    return compile_program(launch, name="lfm3_embedding", operands=with_live_rows((
        Operand("table", torch.bfloat16, f"[{vocab},2048]"), Operand("tokens", torch.int32, "[rows]", align=4),
        Operand("out", torch.bfloat16, "[rows,2048]", "out")), live_rows),
        scalars=(Scalar("rows"), Scalar("vocab_start")),
        key=(vocab,) + (("live_rows",) if live_rows else ()),
        geometry={"vocab": vocab, "width": 2048, **({"live_rows": True} if live_rows else {})})


class _FullGqa:
    def __init__(self, attention, heads):
        from ._mimo_kernels import MimoSplitMerge
        self.attention = attention
        self.merge = MimoSplitMerge(heads=heads, v_head=128, empty_rows_zero=True)
        self.heads = heads

    @cute.jit
    def _launch(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                pages: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            addr = Int64(scratch.toint())
            uv_bytes = Int64(rows) * Int64(splits) * self.heads * 128 * 4
            uv = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=16)
            lse = cute.make_ptr(Float32, addr + ((uv_bytes + 1023) // 1024) * 1024, cute.AddressSpace.gmem, assumed_align=16)
            self.attention(q, cache, cache, positions, pages, pages, pages, q, out, uv, lse, rows, table_stride, splits, stream)
            self.merge(uv, lse, q, out, rows, splits, stream)
        else:
            if rows > Int32(0):
                addr = Int64(scratch.toint())
                uv_bytes = Int64(rows) * Int64(splits) * self.heads * 128 * 4
                uv = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=16)
                lse = cute.make_ptr(Float32, addr + ((uv_bytes + 1023) // 1024) * 1024, cute.AddressSpace.gmem, assumed_align=16)
                self.attention._launch(q, cache, cache, positions, pages, pages, pages, q, out, uv, lse,
                                       rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr)
                self.merge._launch(uv, lse, q, out, rows, splits, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                 pages: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self._launch(q, cache, positions, pages, out, scratch, rows, table_stride, splits, stream)


class _FullGqaLive:
    def __init__(self, inner: _FullGqa):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                 pages: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, table_stride: Int32, splits: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(q, cache, positions, pages, out, scratch, rows, table_stride, splits, stream,
                           live_rows_ptr=live_rows_ptr)


class _SlidingGqa:
    def __init__(self, attention, record_bytes, kv_heads, max_rows):
        from ._mimo_kernels import MimoRingCommit
        self.attention = attention
        # Each member appends at most one unit and the physical ring holds
        # window + step rows. Every active row has a different destination.
        self.commit = MimoRingCommit(record=2*kv_heads*128, record_bytes=record_bytes, ring_rows=max_rows)

    @cute.jit
    def _launch(self, q: cute.Pointer, step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                ring_slots: cute.Pointer, first: cute.Pointer, out: cute.Pointer,
                rows: Int32, ring_rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            # The direct epilogue ignores its FP32 partial and LSE pointers.
            dummy = cute.make_ptr(Float32, Int64(out.toint()), cute.AddressSpace.gmem, assumed_align=16)
            self.attention(q, ring, step, positions, first, ring_slots, first, q, out, dummy, dummy,
                           rows, ring_rows, Int32(1), stream)
            self.commit(step, ring, ring_slots, first, rows, stream)
        else:
            if rows > Int32(0):
                dummy = cute.make_ptr(Float32, Int64(out.toint()), cute.AddressSpace.gmem, assumed_align=16)
                self.attention._launch(q, ring, step, positions, first, ring_slots, first, q, out, dummy, dummy,
                                       rows, ring_rows, Int32(1), stream, live_rows_ptr=live_rows_ptr)
                self.commit._launch(step, ring, ring_slots, first, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q: cute.Pointer, step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, first: cute.Pointer, out: cute.Pointer,
                 rows: Int32, ring_rows: Int32, stream: cuda.CUstream):
        self._launch(q, step, ring, positions, ring_slots, first, out, rows, ring_rows, stream)


class _SlidingGqaLive:
    def __init__(self, inner: _SlidingGqa):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, first: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, ring_rows: Int32, stream: cuda.CUstream):
        self.inner._launch(q, step, ring, positions, ring_slots, first, out, rows, ring_rows, stream,
                           live_rows_ptr=live_rows_ptr)


def compile_gqa(*, kv_heads: int, fmt: str, max_rows: int, sliding=False, max_splits=32, live_rows: bool = False):
    """Paged GQA or window-256 attention over native BF16/FP8/K1 records.

    Each physical query independently selects its page table. Set splits by
    per-sequence context length, grouping equal-count queries for each launch.
    Window mode reads prior tokens from the ring and same-segment step rows
    from the packed records, then commits the step on the same stream.
    """
    from ._mimo_kernels import MAX_SPLITS, MimoGqaAttention
    _check_live_rows(live_rows)
    size = _gqa_record(kv_heads, fmt)
    local = sliding
    if not 1 <= max_rows <= 2**31 - 1 or not 1 <= max_splits <= MAX_SPLITS:
        raise ValueError("invalid LFM3 attention capacity")
    if local and fmt not in ("bf16", "fp8", "i8"):
        raise ValueError("unsupported LFM3 ring extent or format")
    heads = 4 * kv_heads
    fp8 = fmt == "fp8"
    integer = fmt not in ("fp8", "bf16")
    attention = MimoGqaAttention(heads=heads, kv_heads=kv_heads, tokens=1, window=256 if local else 0,
        paged=not local, sink=False, direct=local, softmax_scale=128**-0.5, page_rows=64, ring_rows=0 if local else 256,
        head=128, v_head=128, kv8="e4m3" if fp8 else None, kv_group=64 if integer else 0,
        kv_int=fmt if integer else None)
    dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    width = 256 * kv_heads if fmt == "bf16" else size
    q = Operand("q", torch.bfloat16, f"[rows,{heads},128]")
    out = Operand("out", torch.bfloat16, f"[rows,{heads},128]", "out")
    pos = Operand("positions", torch.int64, "[rows]", align=8)
    scalars = (Scalar("rows"),)
    geometry = {"heads": heads, "kv_heads": kv_heads, "head_dim": 128, "kv_format": fmt,
                "record_bytes": size, "max_rows": max_rows, "page_rows": 64, "window": 256 if local else 0}
    if local:
        inner = _SlidingGqa(attention, size, kv_heads, max_rows)
        kernel = _SlidingGqaLive(inner) if live_rows else inner
        operands = (q, Operand("step", dtype, f"[rows,{width}]"), Operand("ring", dtype, f"[slots*ring_rows,{width}]", "inout"),
                    pos, Operand("ring_slots", torch.int64, "[rows]", align=8), Operand("first", torch.int32, "[rows]", align=4), out)
        scratch = {}
        geometry["runtime_ring_stride"] = True
        scalars += (Scalar("ring_rows"),)
    else:
        bms_page = _gqa_bms_page(kv_heads, fmt)
        cache_shape = f"[pages,{bms_page.page_stride_bytes}]" if bms_page is not None else f"[page_slots,{width}]"
        inner = _FullGqa(attention, heads)
        kernel = _FullGqaLive(inner) if live_rows else inner
        operands = (q, Operand("cache", dtype, cache_shape), pos, Operand("pages", torch.int32, "[rows|1,table_stride]", align=4),
                    out, Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"))
        scalars += (Scalar("table_stride"), Scalar("splits"))
        def scratch_bytes(rows):
            align = lambda n: (n + 1023) // 1024 * 1024
            records = min(max(1, rows) * max_splits, max(max_rows, max_splits)) * heads
            return align(records * 128 * 4) + align(records * 4)
        scratch = {"scratch": scratch_bytes}
        geometry["max_splits"] = max_splits
        # A launch subdivides rows before rows*splits exceeds this scratch extent.
        geometry["split_row_capacity"] = max(max_rows, max_splits)
        if bms_page is not None:
            geometry["bms_version"] = KV_BMS_PAGE_VERSION
            geometry["header_bytes"] = bms_page.header_bytes
            geometry["page_stride_bytes"] = bms_page.page_stride_bytes
    if live_rows:
        geometry["live_rows"] = True
    return compile_program(kernel, name="lfm3_swa" if local else "lfm3_gqa",
        operands=with_live_rows(operands, live_rows), scalars=scalars,
        key=(kv_heads, fmt, max_rows, sliding, max_splits) + (("live_rows",) if live_rows else ()),
        geometry=geometry, scratch=scratch)


def _validate_norm_params(width: int, eps: float) -> tuple[int, float]:
    if type(width) is not int or width <= 0 or width % 2048:
        raise ValueError("LFM3 fused norm width must be a positive multiple of 2048")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("LFM3 norm epsilon must be finite and positive")
    return width, float(eps)


@cute.jit
def _load_bf16x8(address: Int64):
    u0, u1, u2, u3 = ld_global_v4_u32(address)
    return (
        _bf16_lo(u0), _bf16_hi(u0), _bf16_lo(u1), _bf16_hi(u1),
        _bf16_lo(u2), _bf16_hi(u2), _bf16_lo(u3), _bf16_hi(u3),
    )


@cute.jit
def _load_nc_bf16x8(address: Int64):
    u0, u1, u2, u3 = ld_global_nc_v4_u32(address)
    return (
        _bf16_lo(u0), _bf16_hi(u0), _bf16_lo(u1), _bf16_hi(u1),
        _bf16_lo(u2), _bf16_hi(u2), _bf16_lo(u3), _bf16_hi(u3),
    )


@cute.jit
def _store_bf16x8(address: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32,
                  v4: Float32, v5: Float32, v6: Float32, v7: Float32):
    st_global_v4_u32(
        address,
        pack_f32x2_to_bfloat2(v0, v1),
        pack_f32x2_to_bfloat2(v2, v3),
        pack_f32x2_to_bfloat2(v4, v5),
        pack_f32x2_to_bfloat2(v6, v7),
    )


@cute.jit
def _sum_sq8(v0: Float32, v1: Float32, v2: Float32, v3: Float32,
             v4: Float32, v5: Float32, v6: Float32, v7: Float32) -> Float32:
    s01 = _add(_mul(v0, v0), _mul(v1, v1))
    s23 = _add(_mul(v2, v2), _mul(v3, v3))
    s45 = _add(_mul(v4, v4), _mul(v5, v5))
    s67 = _add(_mul(v6, v6), _mul(v7, v7))
    return _add(_add(s01, s23), _add(s45, s67))


@cute.jit
def _block_sum_8warps(value: Float32, sums: cute.Tensor, slot: Int32) -> Float32:
    tidx = Int32(cute.arch.thread_idx()[0])
    warp = tidx >> Int32(5)
    lane = tidx & Int32(31)
    ws = _warp_sum(value)
    if lane == Int32(0):
        sums[slot, warp] = ws
    cute.arch.sync_threads()
    total = Float32(0.0)
    for src in cutlass.range_constexpr(8):
        total = _add(total, sums[slot, src])
    return total


@cute.jit
def _inv_rms_exact(total: Float32, width: Float32, eps: Float32) -> Float32:
    variance = div_rn_f32(total, width)
    return div_rn_f32(Float32(1.0), _sqrt_rn(_add(variance, eps)))


class _Lfm3RmsNorm:
    """Clean 3-pointer vectorized BF16 RMSNorm (round normalized value to BF16 before gamma).

    One 256-thread CTA per row (8 warps, 8 contiguous BF16 values per thread per
    2048-wide vector). Row-independent reduction guarantees bitwise decode/verify
    invariance across live batch sizes; ``out`` may alias ``x``.
    """

    threads = 256
    warps = 8

    def __init__(self, width: int, eps: float):
        self.width = int(width)
        self.eps = float(eps)
        self.vectors = self.width // (8 * self.threads)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(Int64(x.toint()), Int64(weight.toint()), Int64(out.toint())).launch(
                    grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
            else:
                self.kernel(Int64(x.toint()), Int64(weight.toint()), Int64(out.toint()),
                            rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, stream)

    @cute.kernel
    def kernel(self, x_addr: Int64, w_addr: Int64, out_addr: Int64,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        tidx = Int64(cute.arch.thread_idx()[0])
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_reduction_storage(1, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((1, self.warps), stride=(self.warps, 1)))

        row_base = row * Int64(self.width * 2)
        vals = cute.make_rmem_tensor(cute.make_layout((8 * self.vectors,), stride=(1,)), Float32)
        sq = Float32(0.0)
        for v in cutlass.range_constexpr(self.vectors):
            off = (Int64(v * self.threads) + tidx) * Int64(16)
            x0, x1, x2, x3, x4, x5, x6, x7 = _load_bf16x8(x_addr + row_base + off)
            vals[8 * v + 0] = x0
            vals[8 * v + 1] = x1
            vals[8 * v + 2] = x2
            vals[8 * v + 3] = x3
            vals[8 * v + 4] = x4
            vals[8 * v + 5] = x5
            vals[8 * v + 6] = x6
            vals[8 * v + 7] = x7
            sq = _add(sq, _sum_sq8(x0, x1, x2, x3, x4, x5, x6, x7))

        if cutlass.const_expr(live_rows_ptr is not None):
            # Resolved after the first row loads are issued, so the header load overlaps them.
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()

        total = _block_sum_8warps(sq, sums, Int32(0))
        inv = _inv_rms_exact(total, Float32(float(self.width)), Float32(self.eps))

        for v in cutlass.range_constexpr(self.vectors):
            off = (Int64(v * self.threads) + tidx) * Int64(16)
            w0, w1, w2, w3, w4, w5, w6, w7 = _load_nc_bf16x8(w_addr + off)
            _store_bf16x8(
                out_addr + row_base + off,
                _mul(_bf16(_mul(vals[8 * v + 0], inv)), w0),
                _mul(_bf16(_mul(vals[8 * v + 1], inv)), w1),
                _mul(_bf16(_mul(vals[8 * v + 2], inv)), w2),
                _mul(_bf16(_mul(vals[8 * v + 3], inv)), w3),
                _mul(_bf16(_mul(vals[8 * v + 4], inv)), w4),
                _mul(_bf16(_mul(vals[8 * v + 5], inv)), w5),
                _mul(_bf16(_mul(vals[8 * v + 6], inv)), w6),
                _mul(_bf16(_mul(vals[8 * v + 7], inv)), w7),
            )


class _Lfm3RmsNormLive:
    def __init__(self, inner: _Lfm3RmsNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_rms_norm(*, width: int = 2048, eps: float = 1e-5, live_rows: bool = False):
    """Standalone BF16 RMSNorm with a clean 3-pointer ABI (no unused norm slots).

    Rounds ``x * rsqrt(mean(x^2) + eps)`` to BF16 before multiplying by BF16 ``weight``.
    ``out`` may alias ``x``.
    """
    _check_live_rows(live_rows)
    width, eps = _validate_norm_params(width, eps)
    inner = _Lfm3RmsNorm(width, eps)
    launch = _Lfm3RmsNormLive(inner) if live_rows else inner
    return compile_program(
        launch, name="lfm3_rms_norm", operands=with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{width}]"),
            Operand("weight", torch.bfloat16, f"[{width}]"),
            Operand("out", torch.bfloat16, f"[rows,{width}]", "out"),
        ), live_rows), scalars=(Scalar("rows"),),
        key=(width, eps) + (("live_rows",) if live_rows else ()),
        geometry={"width": width, "eps": eps, "round_normalized_before_weight": True,
                  **({"live_rows": True} if live_rows else {})},
        doc=_Lfm3RmsNorm.__doc__ or "",
    )


class _Lfm3PostNormResidual:
    """Fused post-operator/post-FFN RMSNorm + BF16 residual add in one CTA pass.

    Computes ``normed = bf16(bf16(branch * rsqrt(mean(branch^2) + eps)) * post_weight)``
    and ``hidden_out = bf16(hidden + normed)``. ``hidden_out`` may alias ``hidden``.
    """

    threads = 256
    warps = 8

    def __init__(self, width: int, eps: float):
        self.width = int(width)
        self.eps = float(eps)
        self.vectors = self.width // (8 * self.threads)

    @cute.jit
    def _launch(self, hidden: cute.Pointer, branch: cute.Pointer, post_weight: cute.Pointer,
                hidden_out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    Int64(hidden.toint()), Int64(branch.toint()),
                    Int64(post_weight.toint()), Int64(hidden_out.toint()),
                ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
            else:
                self.kernel(
                    Int64(hidden.toint()), Int64(branch.toint()),
                    Int64(post_weight.toint()), Int64(hidden_out.toint()),
                    rows, live_rows_ptr,
                ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, hidden: cute.Pointer, branch: cute.Pointer, post_weight: cute.Pointer,
                 hidden_out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(hidden, branch, post_weight, hidden_out, rows, stream)

    @cute.kernel
    def kernel(self, hidden_addr: Int64, branch_addr: Int64, pw_addr: Int64, out_addr: Int64,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        tidx = Int64(cute.arch.thread_idx()[0])
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_reduction_storage(1, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((1, self.warps), stride=(self.warps, 1)))

        row_base = row * Int64(self.width * 2)
        bvals = cute.make_rmem_tensor(cute.make_layout((8 * self.vectors,), stride=(1,)), Float32)
        sq = Float32(0.0)
        for v in cutlass.range_constexpr(self.vectors):
            off = (Int64(v * self.threads) + tidx) * Int64(16)
            b0, b1, b2, b3, b4, b5, b6, b7 = _load_bf16x8(branch_addr + row_base + off)
            bvals[8 * v + 0] = b0
            bvals[8 * v + 1] = b1
            bvals[8 * v + 2] = b2
            bvals[8 * v + 3] = b3
            bvals[8 * v + 4] = b4
            bvals[8 * v + 5] = b5
            bvals[8 * v + 6] = b6
            bvals[8 * v + 7] = b7
            sq = _add(sq, _sum_sq8(b0, b1, b2, b3, b4, b5, b6, b7))

        if cutlass.const_expr(live_rows_ptr is not None):
            # Resolved after the first row loads are issued, so the header load overlaps them.
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()

        total = _block_sum_8warps(sq, sums, Int32(0))
        inv = _inv_rms_exact(total, Float32(float(self.width)), Float32(self.eps))

        for v in cutlass.range_constexpr(self.vectors):
            off = (Int64(v * self.threads) + tidx) * Int64(16)
            w0, w1, w2, w3, w4, w5, w6, w7 = _load_nc_bf16x8(pw_addr + off)
            h0, h1, h2, h3, h4, h5, h6, h7 = _load_bf16x8(hidden_addr + row_base + off)
            _store_bf16x8(
                out_addr + row_base + off,
                _add(h0, _bf16(_mul(_bf16(_mul(bvals[8 * v + 0], inv)), w0))),
                _add(h1, _bf16(_mul(_bf16(_mul(bvals[8 * v + 1], inv)), w1))),
                _add(h2, _bf16(_mul(_bf16(_mul(bvals[8 * v + 2], inv)), w2))),
                _add(h3, _bf16(_mul(_bf16(_mul(bvals[8 * v + 3], inv)), w3))),
                _add(h4, _bf16(_mul(_bf16(_mul(bvals[8 * v + 4], inv)), w4))),
                _add(h5, _bf16(_mul(_bf16(_mul(bvals[8 * v + 5], inv)), w5))),
                _add(h6, _bf16(_mul(_bf16(_mul(bvals[8 * v + 6], inv)), w6))),
                _add(h7, _bf16(_mul(_bf16(_mul(bvals[8 * v + 7], inv)), w7))),
            )


class _Lfm3PostNormResidualLive:
    def __init__(self, inner: _Lfm3PostNormResidual):
        self.inner = inner

    @cute.jit
    def __call__(self, hidden: cute.Pointer, branch: cute.Pointer, post_weight: cute.Pointer,
                 hidden_out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(hidden, branch, post_weight, hidden_out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_post_norm_residual(*, width: int = 2048, eps: float = 1e-5, live_rows: bool = False):
    """Fused post-norm + BF16 residual add (``hidden_out = bf16(hidden + rms(branch, post_weight))``).

    Preserves the BF16 materialization boundary between ``post_norm`` and the residual add.
    ``hidden_out`` may alias ``hidden``.
    """
    _check_live_rows(live_rows)
    width, eps = _validate_norm_params(width, eps)
    inner = _Lfm3PostNormResidual(width, eps)
    launch = _Lfm3PostNormResidualLive(inner) if live_rows else inner
    return compile_program(
        launch, name="lfm3_post_norm_residual", operands=with_live_rows((
            Operand("hidden", torch.bfloat16, f"[rows,{width}]"),
            Operand("branch", torch.bfloat16, f"[rows,{width}]"),
            Operand("post_weight", torch.bfloat16, f"[{width}]"),
            Operand("hidden_out", torch.bfloat16, f"[rows,{width}]", "out"),
        ), live_rows), scalars=(Scalar("rows"),),
        key=(width, eps) + (("live_rows",) if live_rows else ()),
        geometry={"width": width, "eps": eps, "round_normalized_before_weight": True,
                  **({"live_rows": True} if live_rows else {})},
        doc=_Lfm3PostNormResidual.__doc__ or "",
    )


class _Lfm3PostNormResidualPreNorm:
    """Fused post-norm + BF16 residual add + next pre-norm in a single CTA pass.

    Computes ``hidden_out = bf16(hidden + rms(branch, post_weight))`` and
    ``norm_out = rms(hidden_out, pre_weight)`` while keeping ``hidden_out`` in
    registers across both reductions. Preserves every intermediate BF16 rounding
    boundary; ``hidden_out`` may alias ``hidden``.
    """

    threads = 256
    warps = 8

    def __init__(self, width: int, eps: float):
        self.width = int(width)
        self.eps = float(eps)
        self.vectors = self.width // (8 * self.threads)

    @cute.jit
    def _launch(self, hidden: cute.Pointer, branch: cute.Pointer, post_weight: cute.Pointer,
                pre_weight: cute.Pointer, hidden_out: cute.Pointer, norm_out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    Int64(hidden.toint()), Int64(branch.toint()),
                    Int64(post_weight.toint()), Int64(pre_weight.toint()),
                    Int64(hidden_out.toint()), Int64(norm_out.toint()),
                ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
            else:
                self.kernel(
                    Int64(hidden.toint()), Int64(branch.toint()),
                    Int64(post_weight.toint()), Int64(pre_weight.toint()),
                    Int64(hidden_out.toint()), Int64(norm_out.toint()),
                    rows, live_rows_ptr,
                ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, hidden: cute.Pointer, branch: cute.Pointer, post_weight: cute.Pointer,
                 pre_weight: cute.Pointer, hidden_out: cute.Pointer, norm_out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(hidden, branch, post_weight, pre_weight, hidden_out, norm_out, rows, stream)

    @cute.kernel
    def kernel(self, hidden_addr: Int64, branch_addr: Int64, pw_addr: Int64,
               pre_w_addr: Int64, hidden_out_addr: Int64, norm_out_addr: Int64,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        tidx = Int64(cute.arch.thread_idx()[0])
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_reduction_storage(2, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((2, self.warps), stride=(self.warps, 1)))

        row_base = row * Int64(self.width * 2)
        vals = cute.make_rmem_tensor(cute.make_layout((8 * self.vectors,), stride=(1,)), Float32)
        sq_post = Float32(0.0)
        for v in cutlass.range_constexpr(self.vectors):
            off = (Int64(v * self.threads) + tidx) * Int64(16)
            b0, b1, b2, b3, b4, b5, b6, b7 = _load_bf16x8(branch_addr + row_base + off)
            vals[8 * v + 0] = b0
            vals[8 * v + 1] = b1
            vals[8 * v + 2] = b2
            vals[8 * v + 3] = b3
            vals[8 * v + 4] = b4
            vals[8 * v + 5] = b5
            vals[8 * v + 6] = b6
            vals[8 * v + 7] = b7
            sq_post = _add(sq_post, _sum_sq8(b0, b1, b2, b3, b4, b5, b6, b7))

        if cutlass.const_expr(live_rows_ptr is not None):
            # Resolved after the first row loads are issued, so the header load overlaps them.
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()

        total_post = _block_sum_8warps(sq_post, sums, Int32(0))
        inv_post = _inv_rms_exact(total_post, Float32(float(self.width)), Float32(self.eps))

        sq_pre = Float32(0.0)
        for v in cutlass.range_constexpr(self.vectors):
            off = (Int64(v * self.threads) + tidx) * Int64(16)
            w0, w1, w2, w3, w4, w5, w6, w7 = _load_nc_bf16x8(pw_addr + off)
            h0, h1, h2, h3, h4, h5, h6, h7 = _load_bf16x8(hidden_addr + row_base + off)
            u0 = _bf16(_add(h0, _bf16(_mul(_bf16(_mul(vals[8 * v + 0], inv_post)), w0))))
            u1 = _bf16(_add(h1, _bf16(_mul(_bf16(_mul(vals[8 * v + 1], inv_post)), w1))))
            u2 = _bf16(_add(h2, _bf16(_mul(_bf16(_mul(vals[8 * v + 2], inv_post)), w2))))
            u3 = _bf16(_add(h3, _bf16(_mul(_bf16(_mul(vals[8 * v + 3], inv_post)), w3))))
            u4 = _bf16(_add(h4, _bf16(_mul(_bf16(_mul(vals[8 * v + 4], inv_post)), w4))))
            u5 = _bf16(_add(h5, _bf16(_mul(_bf16(_mul(vals[8 * v + 5], inv_post)), w5))))
            u6 = _bf16(_add(h6, _bf16(_mul(_bf16(_mul(vals[8 * v + 6], inv_post)), w6))))
            u7 = _bf16(_add(h7, _bf16(_mul(_bf16(_mul(vals[8 * v + 7], inv_post)), w7))))
            _store_bf16x8(hidden_out_addr + row_base + off, u0, u1, u2, u3, u4, u5, u6, u7)
            vals[8 * v + 0] = u0
            vals[8 * v + 1] = u1
            vals[8 * v + 2] = u2
            vals[8 * v + 3] = u3
            vals[8 * v + 4] = u4
            vals[8 * v + 5] = u5
            vals[8 * v + 6] = u6
            vals[8 * v + 7] = u7
            sq_pre = _add(sq_pre, _sum_sq8(u0, u1, u2, u3, u4, u5, u6, u7))

        total_pre = _block_sum_8warps(sq_pre, sums, Int32(1))
        inv_pre = _inv_rms_exact(total_pre, Float32(float(self.width)), Float32(self.eps))

        for v in cutlass.range_constexpr(self.vectors):
            off = (Int64(v * self.threads) + tidx) * Int64(16)
            w0, w1, w2, w3, w4, w5, w6, w7 = _load_nc_bf16x8(pre_w_addr + off)
            _store_bf16x8(
                norm_out_addr + row_base + off,
                _mul(_bf16(_mul(vals[8 * v + 0], inv_pre)), w0),
                _mul(_bf16(_mul(vals[8 * v + 1], inv_pre)), w1),
                _mul(_bf16(_mul(vals[8 * v + 2], inv_pre)), w2),
                _mul(_bf16(_mul(vals[8 * v + 3], inv_pre)), w3),
                _mul(_bf16(_mul(vals[8 * v + 4], inv_pre)), w4),
                _mul(_bf16(_mul(vals[8 * v + 5], inv_pre)), w5),
                _mul(_bf16(_mul(vals[8 * v + 6], inv_pre)), w6),
                _mul(_bf16(_mul(vals[8 * v + 7], inv_pre)), w7),
            )


class _Lfm3PostNormResidualPreNormLive:
    def __init__(self, inner: _Lfm3PostNormResidualPreNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, hidden: cute.Pointer, branch: cute.Pointer, post_weight: cute.Pointer,
                 pre_weight: cute.Pointer, hidden_out: cute.Pointer, norm_out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(hidden, branch, post_weight, pre_weight, hidden_out, norm_out,
                           rows, stream, live_rows_ptr=live_rows_ptr)


def compile_post_norm_residual_pre_norm(*, width: int = 2048, eps: float = 1e-5, live_rows: bool = False):
    """Fused sandwich-norm transition: post-norm + BF16 residual add + next pre-norm.

    Replaces three consecutive pointwise launches at both the operator->FFN and
    FFN->next-operator boundaries while preserving every BF16 rounding step.
    ``hidden_out`` may alias ``hidden``.
    """
    _check_live_rows(live_rows)
    width, eps = _validate_norm_params(width, eps)
    inner = _Lfm3PostNormResidualPreNorm(width, eps)
    launch = _Lfm3PostNormResidualPreNormLive(inner) if live_rows else inner
    return compile_program(
        launch, name="lfm3_post_norm_residual_pre_norm", operands=with_live_rows((
            Operand("hidden", torch.bfloat16, f"[rows,{width}]"),
            Operand("branch", torch.bfloat16, f"[rows,{width}]"),
            Operand("post_weight", torch.bfloat16, f"[{width}]"),
            Operand("pre_weight", torch.bfloat16, f"[{width}]"),
            Operand("hidden_out", torch.bfloat16, f"[rows,{width}]", "out"),
            Operand("norm_out", torch.bfloat16, f"[rows,{width}]", "out"),
        ), live_rows), scalars=(Scalar("rows"),),
        key=(width, eps) + (("live_rows",) if live_rows else ()),
        geometry={"width": width, "eps": eps, "round_normalized_before_weight": True,
                  **({"live_rows": True} if live_rows else {})},
        doc=_Lfm3PostNormResidualPreNorm.__doc__ or "",
    )


class _QkvPostCore:
    """Fused GQA Q/K per-head RMSNorm + split-half partial/full RoPE + KV cache store.

    One warp per ``(row, head_item)`` where items ``0..heads-1`` own query heads
    (and optional gate-logit extraction on lane 0) and items ``heads..heads+kv_heads-1``
    own KV heads. Each lane ``l`` holds strided-32 dims ``l, l+32, l+64, l+96``,
    so split-half RoPE pairs ``(l, l+64)`` and ``(l+32, l+96)`` live in the same
    lane (zero shuffles, zero shared memory) and match the strided-32 K1 integer
    packer layout directly. All row, position, and pool slot offsets are Int64.
    """

    def __init__(self, kv_heads: int, fmt: str, active_pairs: int, with_gate: bool, eps: float):
        self.kv_heads = int(kv_heads)
        self.heads = 4 * self.kv_heads
        self.fmt = fmt
        self.active_pairs = int(active_pairs)
        self.with_gate = bool(with_gate)
        self.eps = float(eps)
        self.record_bytes = _gqa_record(self.kv_heads, fmt)
        self.is_bms = fmt in GQA_BMS_FORMATS
        self.int_layout = (
            integer_record_layout(self.kv_heads, 128, 128, fmt)
            if fmt in GQA_ALL_INT_FORMATS else None
        )
        if self.is_bms:
            if self.active_pairs != 32:
                raise ValueError(
                    f"LFM3 BMS qkv_post {fmt!r} requires full attention (active_pairs == 32), "
                    f"got active_pairs={self.active_pairs}"
                )
            self.page_layout = integer_page_layout(
                self.kv_heads, 128, 128, fmt, page_rows=KV_BMS_SEAL_ROWS
            )
            self.page_stride_bytes = self.page_layout.page_stride_bytes
            self.k_is_bms = is_bms_fmt(self.int_layout.k_fmt)
            self.v_is_bms = is_bms_fmt(self.int_layout.v_fmt)
            self.bms_channels = integer_bms_channels(self.int_layout)
            self.k_stage_bytes = (self.kv_heads * 128 * 2) if self.k_is_bms else 0
            self.v_stage_bytes = (self.kv_heads * 128 * 2) if self.v_is_bms else 0
            self.stage_row_bytes = self.k_stage_bytes + self.v_stage_bytes
        else:
            self.page_layout = None
            self.page_stride_bytes = KV_BMS_SEAL_ROWS * self.record_bytes
            self.k_is_bms = False
            self.v_is_bms = False
            self.bms_channels = 0
            self.k_stage_bytes = 0
            self.v_stage_bytes = 0
            self.stage_row_bytes = 0
        self.k_offset = self.heads * 128
        self.v_offset = (self.heads + self.kv_heads) * 128
        self.gate_offset = (self.heads + 2 * self.kv_heads) * 128
        self.in_width = self.gate_offset + (self.heads if self.with_gate else 0)

    @cute.jit
    def _norm_rope_head128(self, src_t: cute.Tensor, src_base: Int64, weight_t: cute.Tensor,
                           cos_t: cute.Tensor, sin_t: cute.Tensor, pos: Int64,
                           lane: Int32, vals: cute.Tensor):
        squares = Float32(0.0)
        for j in cutlass.range_constexpr(4):
            dim = Int64(j * 32) + Int64(lane)
            v = Float32(src_t[src_base + dim])
            vals[j] = v
            squares = _add(squares, _mul(v, v))
        squares = _warp_sum(squares)
        inv = rsqrt_approx_ftz_f32(_add(div_rn_f32(squares, Float32(128.0)), Float32(self.eps)))
        for j in cutlass.range_constexpr(4):
            dim = Int64(j * 32) + Int64(lane)
            normed = _bf16(_mul(vals[j], inv))
            vals[j] = _bf16(_mul(normed, Float32(weight_t[dim])))
        if pos >= Int64(0):
            c0 = Float32(cos_t[pos * Int64(64) + Int64(lane)])
            s0 = Float32(sin_t[pos * Int64(64) + Int64(lane)])
            re0, im0 = vals[0], vals[2]
            vals[0] = _bf16(_sub(_mul(re0, c0), _mul(im0, s0)))
            vals[2] = _bf16(_add(_mul(re0, s0), _mul(im0, c0)))
            if cutlass.const_expr(self.active_pairs == 64):
                c1 = Float32(cos_t[pos * Int64(64) + Int64(32) + Int64(lane)])
                s1 = Float32(sin_t[pos * Int64(64) + Int64(32) + Int64(lane)])
                re1, im1 = vals[1], vals[3]
                vals[1] = _bf16(_sub(_mul(re1, c1), _mul(im1, s1)))
                vals[3] = _bf16(_add(_mul(re1, s1), _mul(im1, c1)))

    @cute.jit
    def _store_fp8_strided32(self, vals: cute.Tensor, payload_addr: Int64,
                             scale_addr: Int64, lane: Int32):
        amax = Float32(0.0)
        for j in cutlass.range_constexpr(4):
            amax = fmax_f32(amax, fabs_f32(vals[j]))
        scale = _fp8_scale(_warp_max(amax))
        inverse = div_rn_f32(Float32(1.0), scale)
        if lane == Int32(0):
            scales = cute.make_ptr(Float32, scale_addr, cute.AddressSpace.gmem, assumed_align=4)
            scales[0] = scale
        words = cute.make_tensor(
            cute.make_ptr(Uint32, payload_addr, cute.AddressSpace.gmem, assumed_align=4),
            cute.make_layout((32,)),
        )
        for j in cutlass.range_constexpr(4):
            v0 = _mul(vals[j], inverse)
            v1 = cute.arch.shuffle_sync_bfly(v0, offset=1)
            v2 = cute.arch.shuffle_sync_bfly(v0, offset=2)
            v3 = cute.arch.shuffle_sync_bfly(v1, offset=2)
            if (lane & Int32(3)) == Int32(0):
                words[(lane + Int32(j * 32)) >> Int32(2)] = cvt_f32x4_to_e4m3x4(v0, v1, v2, v3)

    @cute.kernel
    def kernel(self, src: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
               cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
               slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
               gate: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        item = Int32(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])

        src_t = _view(src)
        cos_t, sin_t = _view(cos), _view(sin)
        if cutlass.const_expr(live_rows_ptr is None):
            pos = Int64(_view(positions)[row])
        if cutlass.const_expr(live_rows_ptr is not None):
            # Resolved after the row's position load is issued, so the two loads overlap.
            pos = load_row_held(positions, row)
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        row_base = row * Int64(self.in_width)

        if item < Int32(self.heads):
            h = Int64(item)
            vals = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
            self._norm_rope_head128(
                src_t, row_base + h * Int64(128), _view(q_weight),
                cos_t, sin_t, pos, lane, vals,
            )
            query_t = _view(query)
            dst_base = (row * Int64(self.heads) + h) * Int64(128)
            for j in cutlass.range_constexpr(4):
                query_t[dst_base + Int64(j * 32) + Int64(lane)] = BFloat16(vals[j])
            if cutlass.const_expr(self.with_gate):
                if lane == Int32(0):
                    _view(gate)[row * Int64(self.heads) + h] = src_t[row_base + Int64(self.gate_offset) + h]
        else:
            slot = Int64(_view(slots)[row])
            if slot >= Int64(0):
                kh = item - Int32(self.heads)
                kh64 = Int64(kh)
                k_vals = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                self._norm_rope_head128(
                    src_t, row_base + Int64(self.k_offset) + kh64 * Int64(128), _view(k_weight),
                    cos_t, sin_t, pos, lane, k_vals,
                )
                v_vals = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                v_base = row_base + Int64(self.v_offset) + kh64 * Int64(128)
                for j in cutlass.range_constexpr(4):
                    v_vals[j] = Float32(src_t[v_base + Int64(j * 32) + Int64(lane)])
                record = Int64(cache.toint()) + slot * Int64(self.record_bytes)
                if cutlass.const_expr(self.int_layout is not None):
                    store_int_head_strided32(k_vals, record, kh, lane, self.int_layout, True)
                    store_int_head_strided32(v_vals, record, kh, lane, self.int_layout, False)
                    if kh == Int32(0):
                        zero_record_pad(record, lane, self.int_layout)
                elif cutlass.const_expr(self.fmt == "fp8"):
                    scale_base = record + Int64(2 * self.kv_heads * 128)
                    self._store_fp8_strided32(
                        k_vals, record + kh64 * Int64(128), scale_base + kh64 * Int64(4), lane,
                    )
                    self._store_fp8_strided32(
                        v_vals,
                        record + Int64(self.kv_heads * 128) + kh64 * Int64(128),
                        scale_base + Int64(self.kv_heads * 4) + kh64 * Int64(4),
                        lane,
                    )
                else:
                    cache_t = _view(cache)
                    dst = slot * Int64(2 * self.kv_heads * 128) + kh64 * Int64(128)
                    v_stride = Int64(self.kv_heads * 128)
                    for j in cutlass.range_constexpr(4):
                        at = dst + Int64(j * 32) + Int64(lane)
                        cache_t[at] = BFloat16(k_vals[j])
                        cache_t[at + v_stride] = BFloat16(v_vals[j])

    @cute.kernel
    def bms_kernel(self, src: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                   cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                   slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                   gate: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                   launch_rows: cute.Pointer, staging_slot_stride: Int64, launch_rows_stride: Int64,
                   rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
                   rht_k_signs: cute.Pointer | None = None, rht_v_signs: cute.Pointer | None = None):
        if cutlass.const_expr((rht_k_signs is not None or rht_v_signs is not None) and not self.is_bms):
            raise ValueError("RHT sign tables require a BMS producer")
        if cutlass.const_expr(rht_k_signs is not None and not self.k_is_bms):
            raise ValueError("RHT K sign table requires BMS keys (i4mr)")
        if cutlass.const_expr(rht_v_signs is not None and not self.v_is_bms):
            raise ValueError("RHT V sign table requires BMS values")
        if cutlass.const_expr(self.k_is_bms and ((rht_k_signs is None) != (rht_v_signs is None))):
            raise ValueError("RHT i4mr requires both K and V sign tables")
        row = Int64(cute.arch.block_idx()[0])
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        item = Int32(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])

        src_t = _view(src)
        cos_t, sin_t = _view(cos), _view(sin)
        if cutlass.const_expr(live_rows_ptr is None):
            pos = Int64(_view(positions)[row])
        if cutlass.const_expr(live_rows_ptr is not None):
            # Resolved after the row's position load is issued, so the two loads overlap.
            pos = load_row_held(positions, row)
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        row_base = row * Int64(self.in_width)

        if item < Int32(self.heads):
            h = Int64(item)
            vals = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
            self._norm_rope_head128(
                src_t, row_base + h * Int64(128), _view(q_weight),
                cos_t, sin_t, pos, lane, vals,
            )
            if cutlass.const_expr(rht_k_signs is not None):
                rht_bms_head_strided32(vals, Int64(rht_k_signs.toint()), lane, 128)
                for j in cutlass.range_constexpr(4):
                    vals[j] = _bf16(vals[j])
            query_t = _view(query)
            dst_base = (row * Int64(self.heads) + h) * Int64(128)
            for j in cutlass.range_constexpr(4):
                query_t[dst_base + Int64(j * 32) + Int64(lane)] = BFloat16(vals[j])
            if cutlass.const_expr(self.with_gate):
                if lane == Int32(0):
                    _view(gate)[row * Int64(self.heads) + h] = src_t[row_base + Int64(self.gate_offset) + h]
        else:
            slot = Int64(_view(slots)[row])
            if slot >= Int64(0):
                kh = item - Int32(self.heads)
                kh64 = Int64(kh)
                k_vals = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                self._norm_rope_head128(
                    src_t, row_base + Int64(self.k_offset) + kh64 * Int64(128), _view(k_weight),
                    cos_t, sin_t, pos, lane, k_vals,
                )
                v_vals = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                v_base = row_base + Int64(self.v_offset) + kh64 * Int64(128)
                for j in cutlass.range_constexpr(4):
                    v_vals[j] = Float32(src_t[v_base + Int64(j * 32) + Int64(lane)])
                if cutlass.const_expr(rht_k_signs is not None):
                    rht_bms_head_strided32(k_vals, Int64(rht_k_signs.toint()), lane, 128)
                    for j in cutlass.range_constexpr(4):
                        k_vals[j] = _bf16(k_vals[j])
                if cutlass.const_expr(rht_v_signs is not None):
                    rht_bms_head_strided32(v_vals, Int64(rht_v_signs.toint()), lane, 128)
                    for j in cutlass.range_constexpr(4):
                        v_vals[j] = _bf16(v_vals[j])
                page_id = slot // Int64(KV_BMS_SEAL_ROWS)
                in_page = slot - page_id * Int64(KV_BMS_SEAL_ROWS)
                page_base = Int64(cache.toint()) + page_id * Int64(self.page_stride_bytes)
                record = page_base + in_page * Int64(self.record_bytes)
                store_bms_open_head_strided32(k_vals, record, kh, lane, self.int_layout, True)
                store_bms_open_head_strided32(v_vals, record, kh, lane, self.int_layout, False)
                stage_slot = Int64(_view(staging_slots)[row])
                stage_valid = stage_slot >= Int64(0)
                stage_row = (
                    Int64(staging.toint())
                    + stage_slot * (staging_slot_stride * Int64(2))
                    + in_page * Int64(self.stage_row_bytes)
                )
                launch_valid = launch_rows_stride > Int64(0)
                launch_row = Int64(launch_rows.toint()) + row * (launch_rows_stride * Int64(2))
                if cutlass.const_expr(self.k_is_bms):
                    if stage_valid:
                        dst_ks = cute.make_tensor(
                            cute.make_ptr(BFloat16, stage_row + kh64 * Int64(128 * 2),
                                          cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((128,)),
                        )
                        for j in cutlass.range_constexpr(4):
                            dst_ks[Int32(j * 32) + lane] = BFloat16(k_vals[j])
                    if launch_valid:
                        dst_kl = cute.make_tensor(
                            cute.make_ptr(BFloat16, launch_row + kh64 * Int64(128 * 2),
                                          cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((128,)),
                        )
                        for j in cutlass.range_constexpr(4):
                            dst_kl[Int32(j * 32) + lane] = BFloat16(k_vals[j])
                if cutlass.const_expr(self.v_is_bms):
                    if stage_valid:
                        dst_vs = cute.make_tensor(
                            cute.make_ptr(BFloat16,
                                          stage_row + Int64(self.k_stage_bytes) + kh64 * Int64(128 * 2),
                                          cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((128,)),
                        )
                        for j in cutlass.range_constexpr(4):
                            dst_vs[Int32(j * 32) + lane] = BFloat16(v_vals[j])
                    if launch_valid:
                        dst_vl = cute.make_tensor(
                            cute.make_ptr(BFloat16,
                                          launch_row + Int64(self.k_stage_bytes) + kh64 * Int64(128 * 2),
                                          cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((128,)),
                        )
                        for j in cutlass.range_constexpr(4):
                            dst_vl[Int32(j * 32) + lane] = BFloat16(v_vals[j])
                if kh == Int32(0):
                    zero_record_pad(record, lane, self.int_layout)
                    if in_page == Int64(0):
                        zero_bms_page_headers(
                            page_base,
                            self.page_layout.headers_offset,
                            self.page_layout.headers_per_page * self.page_layout.header_bytes,
                            lane,
                            32,
                        )


class _QkvgPost:
    def __init__(self, kv_heads: int, fmt: str, active_pairs: int, eps: float):
        self.core = _QkvPostCore(kv_heads, fmt, active_pairs, True, eps)

    @cute.jit
    def _launch(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                gate: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.core.kernel(
                    qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.core.kernel(
                    qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    rows, live_rows_ptr,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 gate: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate, rows, stream)


class _QkvgPostLive:
    def __init__(self, inner: _QkvgPost):
        self.inner = inner

    @cute.jit
    def __call__(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 gate: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                           rows, stream, live_rows_ptr=live_rows_ptr)


class _QkvPost:
    def __init__(self, kv_heads: int, fmt: str, active_pairs: int, eps: float):
        self.core = _QkvPostCore(kv_heads, fmt, active_pairs, False, eps)

    @cute.jit
    def _launch(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            # Gate branch is eliminated at compile time (with_gate=False); query is never used as gate.
            if cutlass.const_expr(live_rows_ptr is None):
                self.core.kernel(
                    qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache, query,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.core.kernel(
                    qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache, query,
                    rows, live_rows_ptr,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache, rows, stream)


class _QkvPostLive:
    def __init__(self, inner: _QkvPost):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache,
                           rows, stream, live_rows_ptr=live_rows_ptr)


class _QkvgPostBms:
    def __init__(self, kv_heads: int, fmt: str, active_pairs: int, eps: float):
        self.core = _QkvPostCore(kv_heads, fmt, active_pairs, True, eps)

    @cute.jit
    def _launch(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                gate: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                launch_rows: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                launch_rows_stride: Int64, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.core.bms_kernel(
                    qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.core.bms_kernel(
                    qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                    rows, live_rows_ptr,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 gate: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self._launch(qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                     staging, staging_slots, launch_rows, rows, staging_slot_stride,
                     launch_rows_stride, stream)


class _QkvgPostBmsLive:
    def __init__(self, inner: _QkvgPostBms):
        self.inner = inner

    @cute.jit
    def __call__(self, qkvg: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 gate: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(qkvg, q_weight, k_weight, cos, sin, positions, slots, query, cache, gate,
                           staging, staging_slots, launch_rows, rows, staging_slot_stride,
                           launch_rows_stride, stream, live_rows_ptr=live_rows_ptr)


class _QkvPostBms:
    def __init__(self, kv_heads: int, fmt: str, active_pairs: int, eps: float):
        self.core = _QkvPostCore(kv_heads, fmt, active_pairs, False, eps)

    @cute.jit
    def _launch(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.core.bms_kernel(
                    qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache, query,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1), block=(32, 1, 1), stream=stream)
            else:
                self.core.bms_kernel(
                    qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache, query,
                    staging, staging_slots, launch_rows, staging_slot_stride, launch_rows_stride,
                    rows, live_rows_ptr,
                ).launch(grid=(rows, self.core.heads + self.core.kv_heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self._launch(qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache,
                     staging, staging_slots, launch_rows, rows, staging_slot_stride,
                     launch_rows_stride, stream)


class _QkvPostBmsLive:
    def __init__(self, inner: _QkvPostBms):
        self.inner = inner

    @cute.jit
    def __call__(self, qkv: cute.Pointer, q_weight: cute.Pointer, k_weight: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, query: cute.Pointer, cache: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner._launch(qkv, q_weight, k_weight, cos, sin, positions, slots, query, cache,
                           staging, staging_slots, launch_rows, rows, staging_slot_stride,
                           launch_rows_stride, stream, live_rows_ptr=live_rows_ptr)


def compile_qkv_post(*, kv_heads: int, fmt: str, active_pairs: int,
                     with_gate: bool = True, eps: float = 1e-5, live_rows: bool = False):
    """Fused GQA Q/K RMSNorm + split-half partial/full RoPE + KV cache store (+ gate extract).

    Replaces ``q_norm``, ``k_norm``, ``q_rotary``, ``k_rotary``, and ``kv_pack`` in one
    warp-per-head launch. ``qkv``/``qkvg`` and ``query`` must be disjoint. Negative
    ``positions`` bypass RoPE; negative ``slots`` skip KV cache writes.
    """
    _check_live_rows(live_rows)
    size = _gqa_record(kv_heads, fmt)
    if active_pairs not in (32, 64):
        raise ValueError("LFM3 active_pairs must be 32 (full) or 64 (sliding)")
    if not isinstance(with_gate, bool):
        raise ValueError("with_gate must be boolean")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("LFM3 norm epsilon must be finite and positive")
    heads = 4 * kv_heads
    in_width = (heads + 2 * kv_heads) * 128 + (heads if with_gate else 0)
    bms_page = _gqa_bms_page(kv_heads, fmt)
    cache_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    if bms_page is not None:
        inner = (
            _QkvgPostBms(kv_heads, fmt, active_pairs, eps)
            if with_gate
            else _QkvPostBms(kv_heads, fmt, active_pairs, eps)
        )
        launch = (_QkvgPostBmsLive(inner) if with_gate else _QkvPostBmsLive(inner)) if live_rows else inner
        cache_shape = f"[pages,{bms_page.page_stride_bytes}]"
        bms_channels = inner.core.bms_channels
        bms_operands = (
            Operand("staging", torch.bfloat16, f"[staging_slots,{KV_BMS_SEAL_ROWS},{bms_channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand(
                "launch_rows", torch.bfloat16, f"[rows,{bms_channels}]", "out",
                note="per-launch BF16 BMS rows [rows, C] for prefill sealing; ignored when launch_rows_stride == 0",
            ),
        )
        scalars = (
            Scalar("rows"),
            Scalar("staging_slot_stride", "int64", "BF16 elements between staging slots (non-negative multiple of 8)"),
            Scalar(
                "launch_rows_stride", "int64",
                f"BF16 elements between launch_rows rows (0 disables writes on decode; exactly {bms_channels} on prefill)",
            ),
        )
        extra_key = ("bms_sealkv_i4_v2_launch_rows",)
        extra_geometry = {
            "page_rows": KV_BMS_SEAL_ROWS,
            "kv_cache": fmt,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "header_bytes": bms_page.header_bytes,
            "page_stride_bytes": bms_page.page_stride_bytes,
            "staging_channels": bms_channels,
            "staging_row_bytes": bms_channels * 2,
        }

        def _validate_lfm3_bms_scalars(vals, *, _channels=bms_channels) -> None:
            _, slot_stride, launch_stride = vals
            validate_staging_slot_stride(slot_stride)
            validate_launch_rows_stride(launch_stride, min_channels=_channels)

        validate_scalars = _validate_lfm3_bms_scalars
    else:
        inner = _QkvgPost(kv_heads, fmt, active_pairs, eps) if with_gate else _QkvPost(kv_heads, fmt, active_pairs, eps)
        launch = (_QkvgPostLive(inner) if with_gate else _QkvPostLive(inner)) if live_rows else inner
        cache_shape = f"[slots,{2 * kv_heads * 128}]" if fmt == "bf16" else f"[slots,{size}]"
        bms_operands = ()
        scalars = (Scalar("rows"),)
        extra_key = ()
        extra_geometry = {}
        validate_scalars = None
    operands = (
        Operand("qkvg" if with_gate else "qkv", torch.bfloat16, f"[rows,{in_width}]"),
        Operand("q_weight", torch.bfloat16, "[128]"),
        Operand("k_weight", torch.bfloat16, "[128]"),
        Operand("cos", torch.bfloat16, "[positions,64]"),
        Operand("sin", torch.bfloat16, "[positions,64]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("slots", torch.int64, "[rows]", align=8),
        Operand("query", torch.bfloat16, f"[rows,{heads},128]", "out"),
        Operand("cache", cache_dtype, cache_shape, "inout"),
    )
    if with_gate:
        operands += (Operand("gate", torch.bfloat16, f"[rows,{heads}]", "out"),)
    operands += bms_operands
    geometry = {
        "heads": heads, "kv_heads": kv_heads, "head_dim": 128, "in_width": in_width,
        "active_pairs": active_pairs, "pair_stride": 64, "eps": float(eps),
        "round_normalized_before_weight": True, "kv_format": fmt,
        "record_bytes": size, "with_gate": with_gate,
        **extra_geometry,
        **({"live_rows": True} if live_rows else {}),
    }
    return compile_program(
        launch, name="lfm3_qkvg_post" if with_gate else "lfm3_qkv_post",
        operands=with_live_rows(operands, live_rows), scalars=scalars,
        key=(kv_heads, fmt, active_pairs, with_gate, float(eps)) + extra_key + (("live_rows",) if live_rows else ()),
        geometry=geometry, doc=_QkvPostCore.__doc__ or "",
        **({"validate_scalars": validate_scalars} if validate_scalars is not None else {}),
    )


class _GatedSplitMerge:
    """Split-KV merge fused with headwise BF16 sigmoid output gating."""

    def __init__(self, *, heads: int, v_head: int = 128):
        self.heads = int(heads)
        self.v_head = int(v_head)

    @cute.jit
    def _launch(self, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                gate: cute.Pointer, out: cute.Pointer, rows: Int32,
                splits: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial_out, partial_lse, gate, out, splits).launch(
                grid=(self.heads, rows, 1), block=(self.v_head, 1, 1), stream=stream)
        else:
            self.kernel(partial_out, partial_lse, gate, out, splits, rows, live_rows_ptr).launch(
                grid=(self.heads, rows, 1), block=(self.v_head, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, partial_out: cute.Pointer, partial_lse: cute.Pointer,
                 gate: cute.Pointer, out: cute.Pointer, rows: Int32,
                 splits: Int32, stream: cuda.CUstream):
        self._launch(partial_out, partial_lse, gate, out, rows, splits, stream)

    @cute.kernel
    def kernel(self, partial_out: cute.Pointer, partial_lse: cute.Pointer,
               gate: cute.Pointer, out: cute.Pointer, splits: Int32,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        head_i, row_i, _ = cute.arch.block_idx()
        raw_live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
        dim = Int64(cute.arch.thread_idx()[0])
        head, row = Int64(head_i), Int64(row_i)
        lse = _view(partial_lse)
        po = _view(partial_out)
        g = _view(gate)
        o = _view(out)

        top = Float32(-Float32.inf)
        for s in cutlass.range(splits, unroll=1):
            value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
            if value > top:
                top = value
        if cutlass.const_expr(live_rows_ptr is not None):
            # Resolved after the row's LSE reads, so the header load overlaps them.
            if Int64(row_i) >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        total = Float32(0.0)
        acc = Float32(0.0)
        for s in cutlass.range(splits, unroll=1):
            value = Float32(lse[(row * Int64(splits) + Int64(s)) * Int64(self.heads) + head])
            if value > -Float32.inf:
                w = cute.math.exp2((value - top) * Float32(LOG2_E), fastmath=False)
                total = total + w
                acc = acc + w * Float32(po[((row * Int64(splits) + Int64(s)) * Int64(self.heads) + head)
                                           * Int64(self.v_head) + dim])
        result = Float32(0.0)
        if total > Float32(0.0):
            result = acc / total
        attn_bf16 = _bf16(result)
        gate_bf16 = _bf16(_sigmoid(Float32(g[row * Int64(self.heads) + head])))
        o[(row * Int64(self.heads) + head) * Int64(self.v_head) + dim] = _mul(attn_bf16, gate_bf16).to(BFloat16)


class _SlidingCommitAndGate:
    """Fused SWA ring commit (with runtime ring stride) and vectorized headwise sigmoid gating."""

    threads = 128

    def __init__(self, *, heads: int, record_bytes: int):
        self.heads = int(heads)
        self.record_bytes = int(record_bytes)
        if self.record_bytes % 16:
            raise ValueError("records must be whole 16-byte vectors")
        self.record_vectors = self.record_bytes // 16
        # Each 128-dim BF16 head is 16 128-bit vectors (8 BF16 elements per vector).
        self.gate_vectors = self.heads * 16

    @cute.jit
    def _launch(self, kv_step: cute.Pointer, ring: cute.Pointer, ring_slots: cute.Pointer,
                seq_first: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                rows: Int32, ring_rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(kv_step, ring, ring_slots, seq_first, gate, out, rows, ring_rows).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(kv_step, ring, ring_slots, seq_first, gate, out, rows, ring_rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, kv_step: cute.Pointer, ring: cute.Pointer, ring_slots: cute.Pointer,
                 seq_first: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                 rows: Int32, ring_rows: Int32, stream: cuda.CUstream):
        self._launch(kv_step, ring, ring_slots, seq_first, gate, out, rows, ring_rows, stream)

    @cute.kernel
    def kernel(self, kv_step: cute.Pointer, ring: cute.Pointer, ring_slots: cute.Pointer,
               seq_first: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
               rows: Int32, ring_rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        effective_rows = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            effective_rows = load_live_rows(rows, live_rows_ptr)
            if row >= Int64(effective_rows):
                exit_thread()
        tidx = Int64(cute.arch.thread_idx()[0])

        first = _view(seq_first)
        slots = _view(ring_slots)
        later = row + Int64(ring_rows)
        later_first = Int64(-1)
        if later < Int64(effective_rows):
            later_first = Int64(first[later])
        slot = Int64(slots[row])
        if (later_first != Int64(first[row])) & (slot >= Int64(0)):
            src = Int64(kv_step.toint()) + row * Int64(self.record_bytes)
            dst = Int64(ring.toint()) + slot * Int64(self.record_bytes)
            for it in cutlass.range_constexpr((self.record_vectors + self.threads - 1) // self.threads):
                v = Int64(it * self.threads) + tidx
                if v < Int64(self.record_vectors):
                    w0, w1, w2, w3 = ld_global_v4_u32(src + v * Int64(16))
                    st_global_v4_u32(dst + v * Int64(16), w0, w1, w2, w3)

        gate_t = _view(gate)
        out_row = Int64(out.toint()) + row * Int64(self.heads * 128 * 2)
        for it in cutlass.range_constexpr((self.gate_vectors + self.threads - 1) // self.threads):
            vec = Int64(it * self.threads) + tidx
            if vec < Int64(self.gate_vectors):
                head_idx = vec >> Int64(4)
                g_val = _bf16(_sigmoid(Float32(gate_t[row * Int64(self.heads) + head_idx])))
                at = out_row + vec * Int64(16)
                x0, x1, x2, x3, x4, x5, x6, x7 = _load_bf16x8(at)
                _store_bf16x8(
                    at,
                    _mul(x0, g_val), _mul(x1, g_val), _mul(x2, g_val), _mul(x3, g_val),
                    _mul(x4, g_val), _mul(x5, g_val), _mul(x6, g_val), _mul(x7, g_val),
                )


class _FullGqaGated:
    def __init__(self, attention, heads: int):
        self.attention = attention
        self.merge = _GatedSplitMerge(heads=heads, v_head=128)
        self.heads = int(heads)

    @cute.jit
    def _launch(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                pages: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                scratch: cute.Pointer, rows: Int32, table_stride: Int32,
                splits: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            addr = Int64(scratch.toint())
            uv_bytes = Int64(rows) * Int64(splits) * Int64(self.heads * 128 * 4)
            uv = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=16)
            lse = cute.make_ptr(
                Float32, addr + ((uv_bytes + Int64(1023)) // Int64(1024)) * Int64(1024),
                cute.AddressSpace.gmem, assumed_align=16,
            )
            if cutlass.const_expr(live_rows_ptr is None):
                self.attention(q, cache, cache, positions, pages, pages, pages, q, out, uv, lse,
                               rows, table_stride, splits, stream)
                self.merge(uv, lse, gate, out, rows, splits, stream)
            else:
                self.attention._launch(q, cache, cache, positions, pages, pages, pages, q, out, uv, lse,
                                       rows, table_stride, splits, stream, live_rows_ptr=live_rows_ptr)
                self.merge._launch(uv, lse, gate, out, rows, splits, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                 pages: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, table_stride: Int32,
                 splits: Int32, stream: cuda.CUstream):
        self._launch(q, cache, positions, pages, gate, out, scratch, rows, table_stride, splits, stream)


class _FullGqaGatedLive:
    def __init__(self, inner: _FullGqaGated):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                 pages: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        self.inner._launch(q, cache, positions, pages, gate, out, scratch, rows, table_stride, splits, stream,
                           live_rows_ptr=live_rows_ptr)


class _SlidingGqaGated:
    def __init__(self, attention, record_bytes: int, heads: int):
        self.attention = attention
        self.commit_and_gate = _SlidingCommitAndGate(heads=heads, record_bytes=record_bytes)

    @cute.jit
    def _launch(self, q: cute.Pointer, step: cute.Pointer, ring: cute.Pointer,
                positions: cute.Pointer, ring_slots: cute.Pointer, first: cute.Pointer,
                gate: cute.Pointer, out: cute.Pointer, rows: Int32,
                ring_rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            dummy = cute.make_ptr(Float32, Int64(out.toint()), cute.AddressSpace.gmem, assumed_align=16)
            if cutlass.const_expr(live_rows_ptr is None):
                self.attention(q, ring, step, positions, first, ring_slots, first, q, out, dummy, dummy,
                               rows, ring_rows, Int32(1), stream)
                self.commit_and_gate(step, ring, ring_slots, first, gate, out, rows, ring_rows, stream)
            else:
                self.attention._launch(q, ring, step, positions, first, ring_slots, first, q, out, dummy, dummy,
                                       rows, ring_rows, Int32(1), stream, live_rows_ptr=live_rows_ptr)
                self.commit_and_gate._launch(step, ring, ring_slots, first, gate, out, rows, ring_rows, stream,
                                             live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, q: cute.Pointer, step: cute.Pointer, ring: cute.Pointer,
                 positions: cute.Pointer, ring_slots: cute.Pointer, first: cute.Pointer,
                 gate: cute.Pointer, out: cute.Pointer, rows: Int32,
                 ring_rows: Int32, stream: cuda.CUstream):
        self._launch(q, step, ring, positions, ring_slots, first, gate, out, rows, ring_rows, stream)


class _SlidingGqaGatedLive:
    def __init__(self, inner: _SlidingGqaGated):
        self.inner = inner

    @cute.jit
    def __call__(self, q: cute.Pointer, step: cute.Pointer, ring: cute.Pointer,
                 positions: cute.Pointer, ring_slots: cute.Pointer, first: cute.Pointer,
                 gate: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, ring_rows: Int32, stream: cuda.CUstream):
        self.inner._launch(q, step, ring, positions, ring_slots, first, gate, out, rows, ring_rows, stream,
                           live_rows_ptr=live_rows_ptr)


def compile_gqa_gated(*, kv_heads: int, fmt: str, max_rows: int, sliding: bool = False,
                      max_splits: int = 32, live_rows: bool = False):
    """Paged GQA or window-256 SWA attention with fused headwise BF16 sigmoid output gating.

    Full attention folds ``bf16(out * bf16(sigmoid(gate)))`` directly into split-KV merge
    (eliminating the separate gate launch and extra global output round-trip). Sliding
    attention folds headwise gating into the ring-commit launch with runtime ``ring_rows``.
    """
    from ._mimo_kernels import MAX_SPLITS, MimoGqaAttention
    _check_live_rows(live_rows)
    size = _gqa_record(kv_heads, fmt)
    local = bool(sliding)
    if not 1 <= max_rows <= 2**31 - 1 or not 1 <= max_splits <= MAX_SPLITS:
        raise ValueError("invalid LFM3 attention capacity")
    if local and fmt not in ("bf16", "fp8", "i8"):
        raise ValueError("unsupported LFM3 ring extent or format")
    heads = 4 * kv_heads
    fp8 = fmt == "fp8"
    integer = fmt not in ("fp8", "bf16")
    attention = MimoGqaAttention(
        heads=heads, kv_heads=kv_heads, tokens=1, window=256 if local else 0,
        paged=not local, sink=False, direct=local, softmax_scale=128**-0.5,
        page_rows=64, ring_rows=0 if local else 256,
        head=128, v_head=128, kv8="e4m3" if fp8 else None,
        kv_group=64 if integer else 0, kv_int=fmt if integer else None,
    )
    dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    width = 256 * kv_heads if fmt == "bf16" else size
    q = Operand("q", torch.bfloat16, f"[rows,{heads},128]")
    gate = Operand("gate", torch.bfloat16, f"[rows,{heads}]")
    out = Operand("out", torch.bfloat16, f"[rows,{heads},128]", "out")
    pos = Operand("positions", torch.int64, "[rows]", align=8)
    scalars = (Scalar("rows"),)
    geometry = {
        "heads": heads, "kv_heads": kv_heads, "head_dim": 128, "kv_format": fmt,
        "record_bytes": size, "max_rows": max_rows, "page_rows": 64,
        "window": 256 if local else 0, "gated": True,
    }
    if local:
        inner = _SlidingGqaGated(attention, size, heads)
        kernel = _SlidingGqaGatedLive(inner) if live_rows else inner
        operands = (
            q, Operand("step", dtype, f"[rows,{width}]"),
            Operand("ring", dtype, f"[slots*ring_rows,{width}]", "inout"),
            pos, Operand("ring_slots", torch.int64, "[rows]", align=8),
            Operand("first", torch.int32, "[rows]", align=4), gate, out,
        )
        scratch = {}
        geometry["runtime_ring_stride"] = True
        scalars += (Scalar("ring_rows"),)
    else:
        bms_page = _gqa_bms_page(kv_heads, fmt)
        cache_shape = f"[pages,{bms_page.page_stride_bytes}]" if bms_page is not None else f"[page_slots,{width}]"
        inner = _FullGqaGated(attention, heads)
        kernel = _FullGqaGatedLive(inner) if live_rows else inner
        operands = (
            q, Operand("cache", dtype, cache_shape), pos,
            Operand("pages", torch.int32, "[rows|1,table_stride]", align=4),
            gate, out, Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"),
        )
        scalars += (Scalar("table_stride"), Scalar("splits"))

        def scratch_bytes(rows):
            align = lambda n: (n + 1023) // 1024 * 1024
            records = min(max(1, rows) * max_splits, max(max_rows, max_splits)) * heads
            return align(records * 128 * 4) + align(records * 4)

        scratch = {"scratch": scratch_bytes}
        geometry["max_splits"] = max_splits
        geometry["split_row_capacity"] = max(max_rows, max_splits)
        if bms_page is not None:
            geometry["bms_version"] = KV_BMS_PAGE_VERSION
            geometry["header_bytes"] = bms_page.header_bytes
            geometry["page_stride_bytes"] = bms_page.page_stride_bytes
    if live_rows:
        geometry["live_rows"] = True
    return compile_program(
        kernel, name="lfm3_swa_gated" if local else "lfm3_gqa_gated",
        operands=with_live_rows(operands, live_rows), scalars=scalars,
        key=(kv_heads, fmt, max_rows, local, max_splits, "gated") + (("live_rows",) if live_rows else ()),
        geometry=geometry, scratch=scratch,
    )
