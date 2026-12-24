"""Native AOT programs GLM 5.4 (``glm_loop``) adds to the GLM 5.x set.

GLM 5.4 runs physical layers 26..53 twice. The attention of the second cycle takes one softmax
over two banks: the first cycle's KV at the first cycle's top-k, and its own KV over the 128
newest positions. ``compile_glm_sparse_mla_aot(GLM54_LOOP, ...)`` is that attention: both banks
lie in one record pool and one index row of 2048 + 128 slots names records of both. Positions
in both banks count twice, as in the reference.

``compile_glm54_mrope_rows_aot()``, once per step: the rows' RoPE entries under 3D positions::

    rope_positions  i32 [rows,3]    in   T, H, W
    axes            i32 [32]        in   axis of each frequency pair
    cos_sin         f32 [P,64]      in   the 1D table: cos(32) | sin(32) per position
    cos_sin_rows    f32 [rows,64]   out
    rows            int32

``out[j] = cos_sin[rope_positions[axes[j % 32]], j]``, a copy: with T == H == W a row equals the
1D table's row bit for bit. The RoPE consumers read it with positions 0, 1, 2, ...

``compile_glm54_loop_boundary_aot(g)``, before logical layers 26, 54 and 82::

    residual     bf16 [rows,H]   inout  the stream; complete afterwards (next norm: deltas = 0)
    delta0       bf16 [rows,H]   in     as in ``glm_norm``
    delta1       bf16 [rows,H]   in     as in ``glm_norm``
    cycle_input  bf16 [rows,H]   inout  the ending cycle's input, then the starting one's
    beta         bf16 [rows]     inout  the ending cycle's gate, then the starting one's
    gate_w       bf16 [H]        in     loop_region_gate_1_{cycle}.weight of the starting cycle
    gate_b       bf16 [1]        in     loop_region_gate_1_{cycle}.bias
    rows, deltas, phase  int32          phase 0: gate; 1: blend, then gate; 2: blend

    blend: h = bf16(x + bf16(beta * bf16(h - x)))                  x = cycle_input
    gate:  beta = bf16(sigmoid(bf16(sum(bf16(h * rsqrt(mean(h^2) + 2^-23)) * w) + b)))

``compile_glm54_loop_indices_aot(g)``, once per top-k list of the first cycle::

    topk          i32 [rows,K]            in   slots of the first cycle's bank
    topk_lengths  i32 [rows]              in   valid leading entries
    positions     i64 [rows]              in   absolute token index (never a RoPE position)
    window_pages  i32 [rows,table_stride] in   page of logical page L at column L % table_width;
                                               negative: not on this device
    indices       i32 [rows,K+W]          out  top-k, then the window ascending, then -1
    lengths       i32 [rows]              out  top-k length + min(position + 1, W)
    rows, table_width, table_stride  int32     table_stride 0: window_pages is [table_width], one
                                               table for every row; else at least table_width

With ``live_rows=True`` a trailing ``live_rows_ptr`` follows the pointers; rows at or past it
are neither read nor written. No program needs scratch.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import div_rn_f32

from ._common import GLM54, GLM54_LOOP, GLM54Geometry, Operand, Scalar, compile_program
from ._glm_kernels import ROPE_PAIRS, GlmAddRmsNorm, _bf16, _block_sum, _reduction_storage, _rsqrt
from ._live_rows import exit_thread, load_live_rows, with_live_rows

__all__ = ["GATE_EPS", "compile_glm54_loop_boundary_aot", "compile_glm54_loop_indices_aot",
           "compile_glm54_mrope_rows_aot"]

# torch.nn.functional.rms_norm without eps adds the FP32 epsilon, also for BF16 input.
GATE_EPS = 2.0 ** -23
_THREADS = 256


class _MropeRows:
    rows_per_cta = _THREADS // ROPE_PAIRS

    @cute.jit
    def _launch(self, rope_positions: cute.Pointer, axes: cute.Pointer, cos_sin: cute.Pointer,
                cos_sin_rows: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self.kernel(rope_positions, axes, cos_sin, cos_sin_rows, rows, live_rows_ptr).launch(
            grid=((rows + Int32(self.rows_per_cta - 1)) // Int32(self.rows_per_cta), 1, 1),
            block=(_THREADS, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, rope_positions: cute.Pointer, axes: cute.Pointer, cos_sin: cute.Pointer,
                 cos_sin_rows: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(rope_positions, axes, cos_sin, cos_sin_rows, rows, stream)

    @cute.kernel
    def kernel(self, rope_positions: cute.Pointer, axes: cute.Pointer, cos_sin: cute.Pointer,
               cos_sin_rows: cute.Pointer, rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        tid = Int32(cute.arch.thread_idx()[0])
        row = Int32(cute.arch.block_idx()[0]) * Int32(self.rows_per_cta) + tid // Int32(ROPE_PAIRS)
        if row < load_live_rows(rows, live_rows_ptr):
            pair = Int64(tid % Int32(ROPE_PAIRS))
            position = Int32(rope_positions[Int64(row) * Int64(3) + Int64(axes[pair])])
            src = Int64(position) * Int64(2 * ROPE_PAIRS) + pair
            dst = Int64(row) * Int64(2 * ROPE_PAIRS) + pair
            cos_sin_rows[dst] = cos_sin[src]
            cos_sin_rows[dst + Int64(ROPE_PAIRS)] = cos_sin[src + Int64(ROPE_PAIRS)]


class _MropeRowsLive:
    def __init__(self, inner: _MropeRows):
        self.inner = inner

    @cute.jit
    def __call__(self, rope_positions: cute.Pointer, axes: cute.Pointer, cos_sin: cute.Pointer,
                 cos_sin_rows: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(rope_positions, axes, cos_sin, cos_sin_rows, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _LoopBoundary(GlmAddRmsNorm):
    """``GlmAddRmsNorm``'s row layout and loads: one CTA per row, every load before any store."""

    def __init__(self, width: int, *, head_split: bool = False):
        super().__init__(width, GATE_EPS, head_split=head_split)

    @cute.jit
    def _launch(self, residual: cute.Pointer, delta0: cute.Pointer, delta1: cute.Pointer,
                cycle_input: cute.Pointer, beta: cute.Pointer, gate_w: cute.Pointer,
                gate_b: cute.Pointer, rows: Int32, deltas: Int32, phase: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        self.kernel(residual, delta0, delta1, cycle_input, beta, gate_w, gate_b, rows, deltas,
                    phase, live_rows_ptr).launch(
            grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, residual: cute.Pointer, delta0: cute.Pointer, delta1: cute.Pointer,
                 cycle_input: cute.Pointer, beta: cute.Pointer, gate_w: cute.Pointer,
                 gate_b: cute.Pointer, rows: Int32, deltas: Int32, phase: Int32,
                 stream: cuda.CUstream):
        self._launch(residual, delta0, delta1, cycle_input, beta, gate_w, gate_b, rows, deltas,
                     phase, stream)

    @cute.kernel
    def kernel(self, residual: cute.Pointer, delta0: cute.Pointer, delta1: cute.Pointer,
               cycle_input: cute.Pointer, beta: cute.Pointer, gate_w: cute.Pointer,
               gate_b: cute.Pointer, rows: Int32, deltas: Int32, phase: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        index = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if index >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        row = index * Int64(self.width * 2)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_reduction_storage(2, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((2, self.warps), stride=(self.warps, 1)))
        count = 8 * self.vectors
        shape = cute.make_layout((count,), stride=(1,))
        values = cute.make_rmem_tensor(shape, Float32)
        self._load(Int64(residual.toint()) + row, values, False)
        if deltas > Int32(0):
            add = cute.make_rmem_tensor(shape, Float32)
            self._load(Int64(delta0.toint()) + row, add, True)
            if deltas > Int32(1):
                other = cute.make_rmem_tensor(shape, Float32)
                self._load(Int64(delta1.toint()) + row, other, True)
                for k in cutlass.range_constexpr(count):
                    if cutlass.const_expr(self.head_split):
                        add[k] = add[k] + other[k]
                    else:
                        add[k] = _bf16(add[k] + other[k])
            for k in cutlass.range_constexpr(count):
                values[k] = _bf16(values[k] + add[k])
        if phase > Int32(0):
            start = cute.make_rmem_tensor(shape, Float32)
            self._load(Int64(cycle_input.toint()) + row, start, False)
            weight = Float32(beta[index])
            for k in cutlass.range_constexpr(count):
                step = _bf16(weight * _bf16(values[k] - start[k]))
                values[k] = _bf16(start[k] + step)
        self._store(Int64(residual.toint()) + row, values)
        if phase < Int32(2):
            self._store(Int64(cycle_input.toint()) + row, values)
            square = Float32(0.0)
            for k in cutlass.range_constexpr(count):
                square = square + values[k] * values[k]
            total = _block_sum(square, sums, Int32(0), self.warps)
            inv = _rsqrt(total / Float32(self.width) + Float32(self.eps))
            w = cute.make_rmem_tensor(shape, Float32)
            self._load(Int64(gate_w.toint()), w, True)
            dot = Float32(0.0)
            for k in cutlass.range_constexpr(count):
                dot = dot + _bf16(values[k] * inv) * w[k]
            logit = _bf16(_block_sum(dot, sums, Int32(1), self.warps) + Float32(gate_b[0]))
            # The old beta is read by every thread; block_sum's barrier lies before this store.
            if Int32(cute.arch.thread_idx()[0]) == Int32(0):
                gate = div_rn_f32(Float32(1.0), Float32(1.0) + cute.math.exp(-logit, fastmath=False))
                beta[index] = gate.to(BFloat16)


class _LoopBoundaryLive:
    def __init__(self, inner: _LoopBoundary):
        self.inner = inner

    @cute.jit
    def __call__(self, residual: cute.Pointer, delta0: cute.Pointer, delta1: cute.Pointer,
                 cycle_input: cute.Pointer, beta: cute.Pointer, gate_w: cute.Pointer,
                 gate_b: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, deltas: Int32,
                 phase: Int32, stream: cuda.CUstream):
        self.inner._launch(residual, delta0, delta1, cycle_input, beta, gate_w, gate_b, rows,
                           deltas, phase, stream, live_rows_ptr=live_rows_ptr)


class _LoopIndices:
    def __init__(self, g: GLM54Geometry):
        self.topk, self.window, self.page_rows = g.index_topk, g.loop_window, g.page_rows
        self.width = g.sparse_topk

    @cute.jit
    def _launch(self, topk: cute.Pointer, topk_lengths: cute.Pointer, positions: cute.Pointer,
                window_pages: cute.Pointer, indices: cute.Pointer, lengths: cute.Pointer,
                rows: Int32, table_width: Int32, table_stride: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self.kernel(topk, topk_lengths, positions, window_pages, indices, lengths, rows,
                    table_width, table_stride, live_rows_ptr).launch(
            grid=(rows, 1, 1), block=(_THREADS, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, topk: cute.Pointer, topk_lengths: cute.Pointer, positions: cute.Pointer,
                 window_pages: cute.Pointer, indices: cute.Pointer, lengths: cute.Pointer,
                 rows: Int32, table_width: Int32, table_stride: Int32, stream: cuda.CUstream):
        self._launch(topk, topk_lengths, positions, window_pages, indices, lengths, rows,
                     table_width, table_stride, stream)

    @cute.kernel
    def kernel(self, topk: cute.Pointer, topk_lengths: cute.Pointer, positions: cute.Pointer,
               window_pages: cute.Pointer, indices: cute.Pointer, lengths: cute.Pointer,
               rows: Int32, table_width: Int32, table_stride: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        head = Int32(topk_lengths[row])
        if head < Int32(0):
            head = Int32(0)
        if head > Int32(self.topk):
            head = Int32(self.topk)
        position = Int64(positions[row])
        recent = Int32(self.window)
        if position < Int64(self.window - 1):
            recent = Int32(position) + Int32(1)
        if recent < Int32(0):
            recent = Int32(0)
        end = head + recent
        if tid == Int32(0):
            lengths[row] = end
        first = position - Int64(recent) + Int64(1)
        table = row * Int64(table_stride)
        for i in cutlass.range(tid, self.width, _THREADS):
            slot = Int32(-1)
            if i < head:
                slot = Int32(topk[row * Int64(self.topk) + Int64(i)])
            elif i < end:
                at = first + Int64(i - head)
                logical = at // Int64(self.page_rows)
                page = Int32(window_pages[table + logical % Int64(table_width)])
                if page >= Int32(0):
                    slot = Int32(Int64(page) * Int64(self.page_rows) + at % Int64(self.page_rows))
            indices[row * Int64(self.width) + Int64(i)] = slot


class _LoopIndicesLive:
    def __init__(self, inner: _LoopIndices):
        self.inner = inner

    @cute.jit
    def __call__(self, topk: cute.Pointer, topk_lengths: cute.Pointer, positions: cute.Pointer,
                 window_pages: cute.Pointer, indices: cute.Pointer, lengths: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, table_width: Int32,
                 table_stride: Int32, stream: cuda.CUstream):
        self.inner._launch(topk, topk_lengths, positions, window_pages, indices, lengths, rows,
                           table_width, table_stride, stream, live_rows_ptr=live_rows_ptr)


def _live(live_rows: bool) -> tuple[tuple, dict]:
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")
    return (("live_rows",), {"live_rows": True}) if live_rows else ((), {})


def compile_glm54_mrope_rows_aot(*, live_rows: bool = False):
    """Gather of the rows' RoPE entries under 3D positions; see the module docstring."""
    key, extra = _live(live_rows)
    launch = _MropeRows()
    operands = with_live_rows((
        Operand("rope_positions", torch.int32, "[rows,3]", align=4, note="T, H, W"),
        Operand("axes", torch.int32, f"[{ROPE_PAIRS}]", align=4),
        Operand("cos_sin", torch.float32, f"[P,{2 * ROPE_PAIRS}]", align=4),
        Operand("cos_sin_rows", torch.float32, f"[rows,{2 * ROPE_PAIRS}]", "out", align=4),
    ), live_rows)
    return compile_program(_MropeRowsLive(launch) if live_rows else launch, name="glm54_mrope_rows",
                           operands=operands, scalars=(Scalar("rows"),), key=(ROPE_PAIRS,) + key,
                           geometry={"pairs": ROPE_PAIRS, **extra}, doc=__doc__)


def compile_glm54_loop_boundary_aot(g: GLM54Geometry = GLM54, *, head_split: bool = False,
                                    live_rows: bool = False):
    """Damp gate and blend at a cycle boundary; see the module docstring."""
    key, extra = _live(live_rows)
    launch, h = _LoopBoundary(g.hidden, head_split=head_split), g.hidden
    operands = with_live_rows((
        Operand("residual", torch.bfloat16, f"[rows,{h}]", "inout"),
        Operand("delta0", torch.bfloat16, f"[rows,{h}]"),
        Operand("delta1", torch.bfloat16, f"[rows,{h}]"),
        Operand("cycle_input", torch.bfloat16, f"[rows,{h}]", "inout"),
        Operand("beta", torch.bfloat16, "[rows]", "inout", align=2),
        Operand("gate_w", torch.bfloat16, f"[{h}]"),
        Operand("gate_b", torch.bfloat16, "[1]", align=2),
    ), live_rows)
    return compile_program(
        _LoopBoundaryLive(launch) if live_rows else launch,
        name="glm54_loop_boundary" + ("_head_split" if head_split else ""), operands=operands,
        scalars=(Scalar("rows"), Scalar("deltas"), Scalar("phase")),
        key=(h, GATE_EPS) + (("head_split",) if head_split else ()) + key,
        geometry={"hidden": h, "eps": GATE_EPS, **({"head_split": True} if head_split else {}), **extra},
        doc=__doc__)


def _check_window_table(scalars):
    _, width, stride = (int(value) for value in scalars)
    if width <= 0:
        raise ValueError(f"glm54_loop_indices: table_width must be positive, not {width}")
    if stride != 0 and stride < width:
        raise ValueError(f"glm54_loop_indices: table_stride must be 0 or at least table_width {width}, not {stride}")


def compile_glm54_loop_indices_aot(g: GLM54Geometry = GLM54_LOOP, *, live_rows: bool = False):
    """Index rows of the second cycle's attention; see the module docstring."""
    if g.loop_window <= 0:
        raise ValueError("loop indices need a geometry with a loop window (GLM54_LOOP)")
    key, extra = _live(live_rows)
    launch = _LoopIndices(g)
    operands = with_live_rows((
        Operand("topk", torch.int32, f"[rows,{g.index_topk}]", align=4),
        Operand("topk_lengths", torch.int32, "[rows]", align=4),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("window_pages", torch.int32, "[rows,table_stride], [table_width] at stride 0", align=4),
        Operand("indices", torch.int32, f"[rows,{g.sparse_topk}]", "out", align=4),
        Operand("lengths", torch.int32, "[rows]", "out", align=4),
    ), live_rows)
    return compile_program(
        _LoopIndicesLive(launch) if live_rows else launch, name="glm54_loop_indices", operands=operands,
        scalars=(Scalar("rows"), Scalar("table_width"), Scalar("table_stride")),
        key=(g.index_topk, g.loop_window, g.page_rows) + key,
        geometry={"topk": g.index_topk, "window": g.loop_window, "width": g.sparse_topk,
                  "page_rows": g.page_rows, **extra}, doc=__doc__, validate_scalars=_check_window_table)
