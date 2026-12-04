"""LFM3 BF16 gated depthwise convolution over packed sequence segments.

Projection columns are B | C | x on each rank. The state holds seven rounded
B*x rows oldest-first. All rows read the old state before segment tails commit
their replacement. Each active slot must occur in only one contiguous segment.
The first row of a new request starts with a zeroed state.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from ._common import Operand, Scalar, compile_program
from .pointwise import _add, _mul, _sub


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
    def __call__(self, proj: cute.Pointer, weight: cute.Pointer, history: cute.Pointer,
                 first: cute.Pointer, slots: cute.Pointer, out: cute.Pointer,
                 rows: Int32, history_stride: Int64, stream: cuda.CUstream):
        grid = (rows, self.channels // self.threads, 1)
        self.convolve(proj, weight, history, first, slots, out, history_stride).launch(
            grid=grid, block=(self.threads, 1, 1), stream=stream)
        self.commit(proj, history, first, slots, rows, history_stride).launch(
            grid=grid, block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def convolve(self, proj: cute.Pointer, weight: cute.Pointer, history: cute.Pointer,
                 first: cute.Pointer, slots: cute.Pointer, out: cute.Pointer, history_stride: Int64):
        row = Int64(cute.arch.block_idx()[0])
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
        out[row * self.channels + col] = result

    @cute.kernel
    def commit(self, proj: cute.Pointer, history: cute.Pointer, first: cute.Pointer,
               slots: cute.Pointer, rows: Int32, history_stride: Int64):
        row = Int64(cute.arch.block_idx()[0])
        col = Int64(cute.arch.block_idx()[1]) * self.threads + Int64(cute.arch.thread_idx()[0])
        slot = Int64(slots[row])
        last = row + 1 == Int64(rows)
        if row + 1 < Int64(rows):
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


def compile_short_conv(*, channels: int, max_rows: int):
    if channels not in (1024, 2048) or not 1 <= max_rows <= 2**31 - 1:
        raise ValueError("invalid LFM3 short-convolution channels or row capacity")
    return compile_program(
        ShortConv(channels), name="lfm3_short_conv", operands=(
            Operand("proj", torch.bfloat16, f"[rows,3,{channels}]"),
            Operand("weight", torch.bfloat16, f"[{channels},7]"),
            Operand("history", torch.bfloat16, f"[slots,7,{channels}]", "inout"),
            Operand("first", torch.int32, "[rows]"), Operand("slots", torch.int32, "[rows]"),
            Operand("out", torch.bfloat16, f"[rows,{channels}]", "out"),
        ), scalars=(Scalar("rows"), Scalar("history_stride", "int64")),
        key=(channels, max_rows), geometry={"channels": channels, "taps": 7, "max_rows": max_rows,
            "history": "oldest_first", "cache_abi": 1}, doc=__doc__)


class _Rotary:
    def __init__(self, heads, active_pairs):
        self.heads = heads
        self.active_pairs = active_pairs

    @cute.jit
    def __call__(self, src: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(src, cos, sin, positions, out).launch(grid=(rows, self.heads, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, src: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
               positions: cute.Pointer, out: cute.Pointer):
        row, head, _ = cute.arch.block_idx()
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


def compile_rotary(*, heads: int, active_pairs: int):
    """Apply the vendor's half-head-stride rotary to normalized BF16 Q or K.

    Use compile_rope_tables_aot(rotary_span=128) with this layer kind's theta.
    The inactive frequency pairs are identities independent of their table rows.
    """
    if heads not in (2, 4, 8, 16) or active_pairs not in (32, 64):
        raise ValueError("invalid LFM3 rotary head or active-pair count")
    return compile_program(
        _Rotary(heads, active_pairs), name="lfm3_rotary", operands=(
            Operand("src", torch.bfloat16, f"[rows,{heads},128]"),
            Operand("cos", torch.bfloat16, "[positions,64]"), Operand("sin", torch.bfloat16, "[positions,64]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("out", torch.bfloat16, f"[rows,{heads},128]", "out"),
        ), scalars=(Scalar("rows"),), key=(heads, active_pairs),
        geometry={"heads": heads, "head_dim": 128, "active_pairs": active_pairs, "pair_stride": 64}, doc=__doc__)


def _gqa_record(kv_heads, fmt):
    from b12x.attention._shared.gqa_int_cache import GQA_INT_FORMATS, integer_record_layout
    if kv_heads not in (2, 4):
        raise ValueError("LFM3 requires two or four local KV heads")
    if fmt in GQA_INT_FORMATS:
        return integer_record_layout(kv_heads, 128, 128, fmt).record_bytes
    if fmt == "fp8":
        return 2 * kv_heads * (128 + 4)
    if fmt == "bf16":
        return 4 * kv_heads * 128
    raise ValueError(f"unsupported LFM3 KV record {fmt!r}")


def compile_kv_pack(*, kv_heads, fmt):
    from .inkling2_glue import _Pack, _PackFp8, _PackInt
    size = _gqa_record(kv_heads, fmt)
    width = kv_heads * 128
    dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    shape = f"[slots,{2*width}]" if fmt == "bf16" else f"[slots,{size}]"
    kernel = _Pack(width) if fmt == "bf16" else _PackFp8(kv_heads) if fmt == "fp8" else _PackInt(kv_heads, 128, fmt)
    return compile_program(kernel, name="lfm3_kv_pack", operands=(
        Operand("k", torch.bfloat16, f"[rows,{kv_heads},128]"),
        Operand("v", torch.bfloat16, f"[rows,{kv_heads},128]"),
        Operand("slots", torch.int64, "[rows]", align=8), Operand("cache", dtype, shape, "inout")),
        scalars=(Scalar("rows"),), key=(kv_heads, fmt),
        geometry={"kv_heads": kv_heads, "head_dim": 128, "kv_format": fmt, "record_bytes": size})


class _Embedding:
    def __init__(self, vocab):
        self.vocab = vocab

    @cute.jit
    def __call__(self, table: cute.Pointer, tokens: cute.Pointer, out: cute.Pointer,
                 rows: Int32, vocab_start: Int32, stream: cuda.CUstream):
        self.kernel(table, tokens, out, vocab_start).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, table: cute.Pointer, tokens: cute.Pointer, out: cute.Pointer, vocab_start: Int32):
        row = Int64(cute.arch.block_idx()[0])
        token = Int64(tokens[row]) - Int64(vocab_start)
        for tile in cutlass.range_constexpr(8):
            col = Int64(tile * 256) + Int64(cute.arch.thread_idx()[0])
            value = BFloat16(0)
            if token >= 0 and token < self.vocab:
                value = table[token * 2048 + col]
            out[row * 2048 + col] = value


def compile_embedding(*, vocab):
    """Gather local tied-vocabulary rows before the shared TP all-reduce."""
    if vocab not in (64000, 128000):
        raise ValueError("invalid LFM3 local vocabulary")
    return compile_program(_Embedding(vocab), name="lfm3_embedding", operands=(
        Operand("table", torch.bfloat16, f"[{vocab},2048]"), Operand("tokens", torch.int32, "[rows]", align=4),
        Operand("out", torch.bfloat16, "[rows,2048]", "out")),
        scalars=(Scalar("rows"), Scalar("vocab_start")), key=(vocab,), geometry={"vocab": vocab, "width": 2048})


class _FullGqa:
    def __init__(self, attention, heads):
        from ._mimo_kernels import MimoSplitMerge
        self.attention = attention
        self.merge = MimoSplitMerge(heads=heads, v_head=128, empty_rows_zero=True)
        self.heads = heads

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                 pages: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, table_stride: Int32, splits: Int32, stream: cuda.CUstream):
        addr = Int64(scratch.toint())
        uv_bytes = Int64(rows) * Int64(splits) * self.heads * 128 * 4
        uv = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=16)
        lse = cute.make_ptr(Float32, addr + ((uv_bytes + 1023) // 1024) * 1024, cute.AddressSpace.gmem, assumed_align=16)
        self.attention(q, cache, cache, positions, pages, pages, pages, q, out, uv, lse, rows, table_stride, splits, stream)
        self.merge(uv, lse, q, out, rows, splits, stream)


class _SlidingGqa:
    def __init__(self, attention, record_bytes, kv_heads, max_rows):
        from ._mimo_kernels import MimoRingCommit
        self.attention = attention
        # Each member appends at most one unit and the physical ring holds
        # window + step rows. Every active row has a different destination.
        self.commit = MimoRingCommit(record=2*kv_heads*128, record_bytes=record_bytes, ring_rows=max_rows)

    @cute.jit
    def __call__(self, q: cute.Pointer, step: cute.Pointer, ring: cute.Pointer, positions: cute.Pointer,
                 ring_slots: cute.Pointer, first: cute.Pointer, out: cute.Pointer,
                 rows: Int32, ring_rows: Int32, stream: cuda.CUstream):
        # The direct epilogue ignores its FP32 partial and LSE pointers.
        dummy = cute.make_ptr(Float32, Int64(out.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.attention(q, ring, step, positions, first, ring_slots, first, q, out, dummy, dummy,
                       rows, ring_rows, Int32(1), stream)
        self.commit(step, ring, ring_slots, first, rows, stream)


def compile_gqa(*, kv_heads: int, fmt: str, max_rows: int, sliding=False, max_splits=32):
    """Paged GQA or window-256 attention over native BF16/FP8/K1 records.

    Each physical query independently selects its page table. Set splits by
    per-sequence context length, grouping equal-count queries for each launch.
    Window mode reads prior tokens from the ring and same-segment step rows
    from the packed records, then commits the step on the same stream.
    """
    from ._mimo_kernels import MAX_SPLITS, MimoGqaAttention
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
        kernel = _SlidingGqa(attention, size, kv_heads, max_rows)
        operands = (q, Operand("step", dtype, f"[rows,{width}]"), Operand("ring", dtype, f"[slots*ring_rows,{width}]", "inout"),
                    pos, Operand("ring_slots", torch.int64, "[rows]", align=8), Operand("first", torch.int32, "[rows]", align=4), out)
        scratch = {}
        geometry["runtime_ring_stride"] = True
        scalars += (Scalar("ring_rows"),)
    else:
        kernel = _FullGqa(attention, heads)
        operands = (q, Operand("cache", dtype, f"[page_slots,{width}]"), pos, Operand("pages", torch.int32, "[rows|1,table_stride]", align=4),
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
    return compile_program(kernel, name="lfm3_swa" if local else "lfm3_gqa", operands=operands, scalars=scalars,
        key=(kv_heads, fmt, max_rows, sliding, max_splits), geometry=geometry, scratch=scratch)
