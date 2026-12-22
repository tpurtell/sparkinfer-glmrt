"""Qwen4 MoE fixed split-K BF16 projections and their fold epilogues.

A projection runs ``Bf16PrefillKernel`` with a fixed ``split_k`` at every row
count (the decode row tiles and the ``prefill_config`` kernel past them), so
each output is ``sum_part`` of the same contiguous K groups, each group in
increasing K16 MMA order. Partials are FP32 ``[split, rows, N]`` with the
``rows`` launch scalar as the part stride (``Bf16PrefillKernel`` writes only
live rows). The fold adds the parts in increasing order in FP32 and rounds
once, so a row's bits do not depend on the batch it runs in (decode, verify
or prefill) -- only on the fixed partition. That partition is a different
FP32 summation order from the unsplit kernel, so outputs differ from it in
the last bits (fidelity-qualified, not bitwise).

Fold epilogues absorb the kernel that consumed the projection output:

* ``FoldBf16``: ``out = bf16(sum)``.
* ``FoldHcGate``: ``d = bf16(sum)`` then ``Qwen4HcGate`` (``a`` and ``inject``).
* ``FoldScores``: ``logits = f32(bf16(sum))`` (router scores ABI).
* ``FoldSwiGLU``: ``gate|up|g = bf16(sum)`` then ``Qwen4SwiGLU``; also stores
  the BF16 shared-gate logit column for ``FoldSharedGate``.
* ``FoldSharedGate``: ``o = bf16(sum)`` then ``Qwen4SharedGate``.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

from ._live_rows import exit_thread, load_live_rows
from ._qwen4_kernels import _bf16, _sigmoid, _silu

THREADS = 128


def partial_bytes(n: int, splits: int, rows: int) -> int:
    return int(splits) * max(int(rows), 1) * int(n) * 4


class SplitKBf16Projection:
    """``TmaBf16Projection`` with a fixed K partition at every row count, writing FP32 partials."""

    def __init__(self, n: int, k: int, splits: int, tiles_by_rows: tuple = (), *, use_pdl: bool = False, **tiles):
        """``tiles`` (``Bf16PrefillKernel`` tile settings) replace ``prefill_config``'s past ``tiles_by_rows``."""
        from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection

        self.n, self.k, self.splits = int(n), int(k), int(splits)
        self.use_pdl = bool(use_pdl)
        if self.splits < 2:
            raise ValueError("a split-K projection needs at least two parts")
        if "split_k" in tiles:
            raise ValueError("splits sets the K partition; tiles may not set split_k")
        cfg = {"split_k": self.splits, **tiles}
        if self.use_pdl:
            cfg["use_pdl"] = True
        self.inner = TmaBf16Projection(self.n, self.k, out_dtype=Float32, tiles_by_rows=tuple(tiles_by_rows),
                                       **cfg)

    def key(self) -> tuple:
        return ("split_k", self.splits) + self.inner.key()

    def partial_bytes(self, rows: int) -> int:
        return partial_bytes(self.n, self.splits, rows)

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, partial: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        self.inner(x, w, partial, rows, stream, live_rows_ptr=live_rows_ptr)


class _Fold:
    """One thread per output column of a row; grid ``(rows, ceil(width / 128))``."""

    def __init__(self, n: int, splits: int, width: int | None = None):
        self.n, self.splits = int(n), int(splits)
        self.width = self.n if width is None else int(width)

    @cute.jit
    def _sum(self, partial: cute.Pointer, rows: Int32, row: Int64, col: Int64) -> Float32:
        stride = Int64(rows) * Int64(self.n)
        parts = cute.make_tensor(partial, cute.make_layout((Int64(self.splits) * stride,)))
        at = row * Int64(self.n) + col
        acc = Float32(parts[at])
        for part in cutlass.range_constexpr(1, self.splits):
            acc = acc + Float32(parts[at + Int64(part) * stride])
        return acc

    def _grid(self, rows):
        return (rows, (self.width + THREADS - 1) // THREADS, 1)


class FoldBf16(_Fold):
    """``out[row, col] = bf16(sum_part partial[part, row, col])``, ``out`` BF16 ``[rows, n]``."""

    @cute.jit
    def _launch(self, partial: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial, out, rows).launch(grid=self._grid(rows), block=(THREADS, 1, 1), stream=stream)
        else:
            self.kernel(partial, out, rows, live_rows_ptr).launch(
                grid=self._grid(rows), block=(THREADS, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, partial: cute.Pointer, out: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        col = Int64(cute.arch.block_idx()[1]) * Int64(THREADS) + Int64(cute.arch.thread_idx()[0])
        if col < Int64(self.n):
            o = cute.make_tensor(out, cute.make_layout((Int64(rows) * Int64(self.n),)))
            o[row * Int64(self.n) + col] = self._sum(partial, rows, row, col).to(BFloat16)


class FoldScores(_Fold):
    """Router logits ``f32(bf16(sum))``, ``logits`` FP32 ``[rows, n]``."""

    @cute.jit
    def _launch(self, partial: cute.Pointer, logits: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial, logits, rows).launch(grid=self._grid(rows), block=(THREADS, 1, 1), stream=stream)
        else:
            self.kernel(partial, logits, rows, live_rows_ptr).launch(
                grid=self._grid(rows), block=(THREADS, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, partial: cute.Pointer, logits: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        col = Int64(cute.arch.block_idx()[1]) * Int64(THREADS) + Int64(cute.arch.thread_idx()[0])
        if col < Int64(self.n):
            o = cute.make_tensor(logits, cute.make_layout((Int64(rows) * Int64(self.n),)))
            o[row * Int64(self.n) + col] = _bf16(self._sum(partial, rows, row, col))


class FoldHcGate(_Fold):
    """``d = bf16(sum)`` over ``[rows, lowrank + streams]``; ``a = bf16(silu(bf16(d / streams)))``
    for the low-rank columns and ``inject_s = bf16(2 * bf16(sigmoid(bf16(d / streams))))``
    (``Qwen4HcGate`` on the folded ``d``). Uses one 256-thread CTA per row when ``lowrank <= 256``."""

    def __init__(self, lowrank: int, streams: int, splits: int, inject: bool = True, *, use_pdl: bool = False):
        self.lowrank, self.streams, self.inject = int(lowrank), int(streams), bool(inject)
        self.use_pdl = bool(use_pdl)
        self.single_cta = self.lowrank <= 256
        super().__init__(self.lowrank + (self.streams if self.inject else 0), splits)

    @cute.jit
    def _launch(self, partial: cute.Pointer, a: cute.Pointer, inject: cute.Pointer, rows: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if cutlass.const_expr(self.single_cta):
                grid = (rows, 1, 1)
                block = (256, 1, 1)
            else:
                grid = self._grid(rows)
                block = (THREADS, 1, 1)
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(partial, a, inject, rows).launch(
                    grid=grid, block=block, use_pdl=self.use_pdl, stream=stream)
            else:
                self.kernel(partial, a, inject, rows, live_rows_ptr).launch(
                    grid=grid, block=block, use_pdl=self.use_pdl, stream=stream)

    @cute.kernel
    def kernel(self, partial: cute.Pointer, a: cute.Pointer, inject: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        tidx = Int64(cute.arch.thread_idx()[0])
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                exit_thread()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        scale = Float32(1.0 / self.streams)
        if cutlass.const_expr(self.single_cta):
            if tidx < Int64(self.lowrank):
                d = _bf16(self._sum(partial, rows, row, tidx))
                a_t = cute.make_tensor(a, cute.make_layout((Int64(rows) * Int64(self.lowrank),)))
                a_t[row * Int64(self.lowrank) + tidx] = _silu(_bf16(d * scale)).to(BFloat16)
            if cutlass.const_expr(self.inject):
                if tidx < Int64(self.streams):
                    d_i = _bf16(self._sum(partial, rows, row, Int64(self.lowrank) + tidx))
                    e = _bf16(_sigmoid(_bf16(d_i * scale)))
                    inj = cute.make_tensor(inject, cute.make_layout((Int64(rows) * Int64(self.streams),)))
                    inj[row * Int64(self.streams) + tidx] = (Float32(2.0) * e).to(BFloat16)
        else:
            col = Int64(cute.arch.block_idx()[1]) * Int64(THREADS) + tidx
            if col < Int64(self.n):
                d = _bf16(self._sum(partial, rows, row, col))
                if col < Int64(self.lowrank):
                    a_t = cute.make_tensor(a, cute.make_layout((Int64(rows) * Int64(self.lowrank),)))
                    a_t[row * Int64(self.lowrank) + col] = _silu(_bf16(d * scale)).to(BFloat16)
                else:
                    if cutlass.const_expr(self.inject):
                        e = _bf16(_sigmoid(_bf16(d * scale)))
                        inj = cute.make_tensor(inject, cute.make_layout((Int64(rows) * Int64(self.streams),)))
                        inj[row * Int64(self.streams) + col - Int64(self.lowrank)] = (Float32(2.0) * e).to(BFloat16)


class FoldSwiGLU(_Fold):
    """``gate|up|g = bf16(sum)`` over ``[rows, 2I + 1]``; ``hidden = bf16(bf16(silu(gate)) * up)``
    (``Qwen4SwiGLU``) and the BF16 shared-gate logit ``g`` into ``gate_logit`` ``[rows]``."""

    def __init__(self, inter: int, splits: int):
        self.inter = int(inter)
        super().__init__(2 * self.inter + 1, splits, width=self.inter + 1)

    @cute.jit
    def _launch(self, partial: cute.Pointer, hidden: cute.Pointer, gate_logit: cute.Pointer, rows: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial, hidden, gate_logit, rows).launch(
                grid=self._grid(rows), block=(THREADS, 1, 1), stream=stream)
        else:
            self.kernel(partial, hidden, gate_logit, rows, live_rows_ptr).launch(
                grid=self._grid(rows), block=(THREADS, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, partial: cute.Pointer, hidden: cute.Pointer, gate_logit: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        col = Int64(cute.arch.block_idx()[1]) * Int64(THREADS) + Int64(cute.arch.thread_idx()[0])
        i = Int64(self.inter)
        if col < i:
            gate = _bf16(self._sum(partial, rows, row, col))
            up = _bf16(self._sum(partial, rows, row, i + col))
            h = cute.make_tensor(hidden, cute.make_layout((Int64(rows) * i,)))
            h[row * i + col] = (_bf16(_silu(gate)) * up).to(BFloat16)
        elif col == i:
            g = cute.make_tensor(gate_logit, cute.make_layout((Int64(rows),)))
            g[row] = self._sum(partial, rows, row, Int64(2) * i).to(BFloat16)


class FoldSharedGate(_Fold):
    """``o = bf16(sum)`` over ``[rows, H]``; ``out = bf16(bf16(sigmoid(g)) * o)`` with ``g`` the
    BF16 shared-gate logit ``[rows]`` (``Qwen4SharedGate`` on the folded ``o``)."""

    @cute.jit
    def _launch(self, partial: cute.Pointer, gate_logit: cute.Pointer, out: cute.Pointer, rows: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(partial, gate_logit, out, rows).launch(
                grid=self._grid(rows), block=(THREADS, 1, 1), stream=stream)
        else:
            self.kernel(partial, gate_logit, out, rows, live_rows_ptr).launch(
                grid=self._grid(rows), block=(THREADS, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, partial: cute.Pointer, gate_logit: cute.Pointer, out: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        col = Int64(cute.arch.block_idx()[1]) * Int64(THREADS) + Int64(cute.arch.thread_idx()[0])
        if col < Int64(self.n):
            g_t = cute.make_tensor(gate_logit, cute.make_layout((Int64(rows),)))
            g = _bf16(_sigmoid(Float32(g_t[row])))
            o = _bf16(self._sum(partial, rows, row, col))
            out_t = cute.make_tensor(out, cute.make_layout((Int64(rows) * Int64(self.n),)))
            out_t[row * Int64(self.n) + col] = (g * o).to(BFloat16)
