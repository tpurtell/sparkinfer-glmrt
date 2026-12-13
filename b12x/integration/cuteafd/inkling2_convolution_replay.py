"""Optional F32 convolution producer with an exact replay sink.

History and replay pointers are already offset to the desired layer/field.
Their lag/slot/row pitches are runtime element counts, supporting padded
lag-major banks and TP widths. Sources, outputs, replay and history are disjoint.
The existing producer module and exports are deliberately unchanged.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from ._common import Operand, Scalar, compile_program
from ._live_rows import exit_thread, issue_live_rows, load_row_held, resolve_live_rows, with_live_rows
from .inkling2_convolution import _mul_rn


class _ConvolutionReplay:
    threads = 256

    def __init__(self, width, taps, heads, dynamic, max_rows=64):
        self.width, self.taps, self.heads = int(width), int(taps), int(heads)
        self.dynamic = bool(dynamic)
        self.max_rows = int(max_rows)
        self.factor = (self.taps * (2 if self.dynamic else 1) + 1) ** -0.5

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, dynamic: cute.Pointer,
                 history: cute.Pointer, first: cute.Pointer, slots: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, rows: Int32, history_slot_stride_elements: Int64, history_lag_stride_elements: Int64,
                 replay_row_stride_elements: Int64, stream: cuda.CUstream):
        self._launch(x, weight, dynamic, history, first, slots, out, replay, rows,
                     history_slot_stride_elements, history_lag_stride_elements,
                     replay_row_stride_elements, stream)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, dynamic: cute.Pointer,
                history: cute.Pointer, first: cute.Pointer, slots: cute.Pointer,
                out: cute.Pointer, replay: cute.Pointer, rows: Int32, history_slot_stride_elements: Int64,
                history_lag_stride_elements: Int64, replay_row_stride_elements: Int64,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if (rows > 0 and rows <= self.max_rows and history_lag_stride_elements >= self.width
                and history_slot_stride_elements >= (self.taps - 1) * history_lag_stride_elements
                and replay_row_stride_elements >= self.width):
            if cutlass.const_expr(live_rows_ptr is None):
                self.convolve(x, weight, dynamic, history, first, slots, out, rows,
                              history_slot_stride_elements, history_lag_stride_elements,
                              replay, replay_row_stride_elements).launch(
                    grid=(rows, (self.width + self.threads - 1) // self.threads, 1),
                    block=(self.threads, 1, 1), stream=stream)
                self.commit(x, history, first, slots, rows, history_slot_stride_elements,
                            history_lag_stride_elements).launch(
                    grid=(rows, (self.width + self.threads - 1) // self.threads, 1),
                    block=(self.threads, 1, 1), stream=stream)
            else:
                self.convolve(x, weight, dynamic, history, first, slots, out, rows,
                              history_slot_stride_elements, history_lag_stride_elements,
                              replay, replay_row_stride_elements, True, live_rows_ptr).launch(
                    grid=(rows, (self.width + self.threads - 1) // self.threads, 1),
                    block=(self.threads, 1, 1), stream=stream)
                self.commit(x, history, first, slots, rows, history_slot_stride_elements,
                            history_lag_stride_elements, live_rows_ptr).launch(
                    grid=(rows, (self.width + self.threads - 1) // self.threads, 1),
                    block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def convolve(self, x: cute.Pointer, weight: cute.Pointer, dynamic: cute.Pointer,
                 history: cute.Pointer, first: cute.Pointer, slots: cute.Pointer,
                 out: cute.Pointer, rows: Int32, history_slot_stride_elements: Int64, history_lag_stride_elements: Int64,
                 replay: cute.Pointer, replay_row_stride_elements: Int64,
                 replay_sink: cutlass.Constexpr = True, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        begin, slot = Int64(0), Int64(0)
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
            # The row's sequence tables load with the header; their values are used (and
            # history is addressed) only for a live row.
            begin, slot = load_row_held(first, row), load_row_held(slots, row)
            # Padded rows neither read history nor sink a replay row.
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                exit_thread()
        col = Int64(cute.arch.block_idx()[1]) * Int64(self.threads) + Int64(cute.arch.thread_idx()[0])
        if row < Int64(rows) and col < Int64(self.width):
            if cutlass.const_expr(replay_sink):
                # Capture the source bits before workspace reuse; absent in prefill.
                cute.recast_ptr(replay, dtype=Uint32)[row * replay_row_stride_elements + col] = (
                    cute.recast_ptr(x, dtype=Uint32)[row * Int64(self.width) + col])
            if cutlass.const_expr(live_rows_ptr is None):
                begin = Int64(first[row])
                slot = Int64(slots[row])
            acc = Float32(0)
            for lag in cutlass.range_constexpr(self.taps):
                value = Float32(0)
                if row - Int64(lag) >= begin:
                    value = Float32(x[(row - Int64(lag)) * Int64(self.width) + col])
                else:
                    prior = Int64(lag) - (row - begin) - Int64(1)
                    value = Float32(history[slot * history_slot_stride_elements + prior * history_lag_stride_elements + col])
                tap = Float32(0)
                if cutlass.const_expr(self.dynamic):
                    head = col // Int64(self.width // self.heads)
                    tap = Float32(weight[Int64(lag * self.width) + col]) + Float32(
                        dynamic[(row * Int64(self.heads) + head) * Int64(self.taps) + Int64(lag)])
                else:
                    tap = Float32(weight[col * Int64(self.taps) + Int64(self.taps - 1 - lag)])
                acc = acc + _mul_rn(value, tap)
            out[row * Int64(self.width) + col] = (acc + Float32(x[row * Int64(self.width) + col])) * Float32(self.factor)

    @cute.kernel
    def commit(self, x: cute.Pointer, history: cute.Pointer, first: cute.Pointer,
               slots: cute.Pointer, rows: Int32, history_slot_stride_elements: Int64, history_lag_stride_elements: Int64,
               live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        # Each sequence commits from its last row. A bucket's padded rows are not
        # part of any sequence, so the live count (not the bucket) ends the last one.
        extent = rows
        begin, slot, following = Int64(0), Int64(0), Int64(-1)
        if cutlass.const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)
            # The row's sequence tables load with the header; their values are used (and
            # history is addressed) only for a live row.
            begin, slot = load_row_held(first, row), load_row_held(slots, row)
            if row + Int64(1) < Int64(rows):
                following = load_row_held(first, row + Int64(1))
            extent = resolve_live_rows(raw_live, rows)
            if row >= Int64(extent):
                exit_thread()
        col = Int64(cute.arch.block_idx()[1]) * Int64(self.threads) + Int64(cute.arch.thread_idx()[0])
        if row < Int64(extent) and col < Int64(self.width):
            last = row + Int64(1) == Int64(extent)
            if row + Int64(1) < Int64(extent):
                if cutlass.const_expr(live_rows_ptr is None):
                    last = Int64(first[row + Int64(1)]) != Int64(first[row])
                else:
                    last = following != begin
            if last:
                if cutlass.const_expr(live_rows_ptr is None):
                    begin, slot = Int64(first[row]), Int64(slots[row])
                # Descending lags preserve old inputs when a chunk is shorter
                # than the history: each shifted read precedes its overwrite.
                for rev in cutlass.range_constexpr(self.taps - 1):
                    lag = self.taps - 2 - rev
                    value = Float32(0)
                    if row - Int64(lag) >= begin:
                        value = Float32(x[(row - Int64(lag)) * Int64(self.width) + col])
                    else:
                        prior = Int64(lag) - (row - begin) - Int64(1)
                        value = Float32(history[slot * history_slot_stride_elements + prior * history_lag_stride_elements + col])
                    history[slot * history_slot_stride_elements + Int64(lag) * history_lag_stride_elements + col] = value



class _ConvolutionReplayLive:
    def __init__(self, inner: _ConvolutionReplay):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, dynamic: cute.Pointer,
                 history: cute.Pointer, first: cute.Pointer, slots: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 history_slot_stride_elements: Int64, history_lag_stride_elements: Int64,
                 replay_row_stride_elements: Int64, stream: cuda.CUstream):
        self.inner._launch(x, weight, dynamic, history, first, slots, out, replay, rows,
                           history_slot_stride_elements, history_lag_stride_elements,
                           replay_row_stride_elements, stream, live_rows_ptr=live_rows_ptr)


def compile_inkling2_convolution_replay_aot(*, width: int, taps: int = 4,
                                          heads: int = 1, dynamic: bool = False,
                                          max_rows: int = 64, live_rows: bool = False):
    """F32 producer; capture source rows in the same convolve launch.

    ABI: x, weight, dynamic, history, first, slots, out, replay, rows:i32,
    history_slot_stride_elements:i64, history_lag_stride_elements:i64,
    replay_row_stride_elements:i64, stream. ``live_rows`` appends ``live_rows_ptr``
    after ``replay``: rows past it neither convolve, sink nor commit, and the last
    live row ends the last sequence.
    """
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {live_rows!r}")
    if (type(width) is not int or width <= 0 or width > 11264
            or type(taps) is not int or taps != 4
            or type(heads) is not int or heads <= 0 or width % heads
            or type(max_rows) is not int or max_rows <= 0 or max_rows > 256):
        raise ValueError("invalid FIR replay convolution geometry")
    kind = "dynamic" if dynamic else "static"
    key = (width, taps, heads, kind) if max_rows == 64 else (width, taps, heads, kind, max_rows)
    convolution = _ConvolutionReplay(width, taps, heads, dynamic, max_rows=max_rows)
    return compile_program(_ConvolutionReplayLive(convolution) if live_rows else convolution,
        name=f"inkling2_{kind}_convolution_replay", operands=with_live_rows((
            Operand("x", torch.float32, f"[rows,{width}]"),
            Operand("weight", torch.bfloat16, f"[{taps},{width}]" if dynamic else f"[{width},{taps}]"),
            Operand("dynamic", torch.float32, f"[rows,{heads},{taps}]"),
            Operand("history", torch.float32, f"[slots,{taps-1},{width}]", "inout"),
            Operand("first", torch.int32, "[rows]", align=4),
            Operand("slots", torch.int64, "[rows]", align=8),
            Operand("out", torch.float32, f"[rows,{width}]", "out"),
            Operand("replay", torch.float32, f"[{max_rows},{width}]", "out"),
        ), live_rows), scalars=(Scalar("rows"), Scalar("history_slot_stride_elements", "int64"),
                    Scalar("history_lag_stride_elements", "int64"),
                    Scalar("replay_row_stride_elements", "int64")),
        key=key + (("live_rows",) if live_rows else ()),
        geometry={"width": width, "taps": taps, "heads": heads,
                  "dynamic": bool(dynamic), "max_rows": max_rows, "history": "newest_first",
                  **({"live_rows": True} if live_rows else {})},
        doc=__doc__)
