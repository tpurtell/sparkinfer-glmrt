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
                acc += Float32(x) * Float32(weight[col * self.taps + tap])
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
