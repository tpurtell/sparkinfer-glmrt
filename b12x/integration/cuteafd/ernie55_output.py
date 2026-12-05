"""ERNIE 5.5 Flash head mix, inverse rotary, output gate and logit transform.

A TP rank produces z = U.T @ o, reduces z in F32, and then applies V.
The z buffer is caller-owned and can be reduced in place. Target HCA and
draft HCA bind their respective F32 phase tables. MLA consumes no phase.
"""
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import fmax_f32
from ._common import Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._qwen4_kernels import _sigmoid
from .pointwise import _add, _fma, _mul, _sub, _view


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows

BF = torch.bfloat16
FP = torch.float32


class _Phase:
    """Load-time shared forward rotary table, one [cos32, sin32] row per position."""
    def __init__(self, draft):
        # The reference casts the plain inverse from F64. YaRN rounds the
        # power to F32 *before* taking its reciprocal. A one-ULP difference
        # in these constants is visible at long absolute positions.
        pair = torch.arange(32, dtype=torch.float64, device="cpu")
        if draft:
            inverse = (1.0 / (8000000.0 ** (pair / 32))).float()
        else:
            inverse = 1.0 / (160000.0 ** (pair / 32)).float()

            def correction(rotations):
                return 64 * math.log(65536 / (rotations * 2 * math.pi)) / (2 * math.log(160000))

            low = max(0, math.floor(correction(32)))
            high = min(63, math.ceil(correction(1)))
            ramp = ((pair.float() - low) / (high - low)).clamp(0, 1)
            smooth = 1.0 - ramp
            inverse = (inverse / 16) * (1.0 - smooth) + inverse * smooth
        self.inverse = inverse.tolist()

    @cute.jit
    def __call__(self, phase: cute.Pointer, positions: Int32, stream: cuda.CUstream):
        self.kernel(phase, positions).launch(grid=((positions + 3) // 4, 1, 1),
                                             block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, phase: cute.Pointer, positions: Int32):
        tid = Int32(cute.arch.thread_idx()[0])
        pos = Int32(cute.arch.block_idx()[0]) * 4 + tid // 32
        pair = tid % 32
        if pos < positions:
            inv = Float32(0)
            for i in cutlass.range_constexpr(32):
                if pair == i:
                    inv = Float32(self.inverse[i])
            angle = _mul(Float32(pos), inv)
            table = _view(phase)
            at = Int64(pos) * 64 + Int64(pair)
            table[at] = cute.math.cos(angle, fastmath=False)
            table[at + 32] = cute.math.sin(angle, fastmath=False)


class _Partial:
    def __init__(self, heads, dim):
        self.heads, self.dim = heads, dim

    @cute.jit
    def _launch(self, o: cute.Pointer, u: cute.Pointer, z: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(o, u, z).launch(grid=(rows, 16, self.dim // 128),
                                        block=(128, 1, 1), stream=stream)
        else:
            self.kernel(o, u, z, rows, live_rows_ptr).launch(
                grid=(rows, 16, self.dim // 128), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, o: cute.Pointer, u: cute.Pointer, z: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.kernel(o, u, z).launch(grid=(rows, 16, self.dim // 128),
                                    block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, o: cute.Pointer, u: cute.Pointer, z: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, rank, tile = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        dim = Int64(tile * 128 + cute.arch.thread_idx()[0])
        o, u, z = _view(o), _view(u), _view(z)
        acc = Float32(0)
        for head in cutlass.range(self.heads):
            src = (Int64(row) * self.heads + Int64(head)) * self.dim + dim
            acc = _fma(Float32(u[head * 16 + rank]), Float32(o[src]), acc)
        z[(Int64(row) * 16 + rank) * self.dim + dim] = acc


class _PartialLive:
    def __init__(self, inner: _Partial):
        self.inner = inner

    @cute.jit
    def __call__(self, o: cute.Pointer, u: cute.Pointer, z: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(o, u, z, rows, stream, live_rows_ptr=live_rows_ptr)


class _Apply:
    def __init__(self, heads, dim):
        self.heads, self.dim = heads, dim

    @cute.jit
    def _launch(self, o, v, z, positions, phase, out, rows, stream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(o, v, z, positions, phase, out).launch(
                grid=(rows, self.heads, self.dim // 128), block=(128, 1, 1), stream=stream)
        else:
            self.kernel(o, v, z, positions, phase, out, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, self.dim // 128), block=(128, 1, 1), stream=stream)

    @cute.jit
    def kernel_launch(self, o, v, z, positions, phase, out, rows, stream):
        self.kernel(o, v, z, positions, phase, out).launch(
            grid=(rows, self.heads, self.dim // 128), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, o: cute.Pointer, v: cute.Pointer, z: cute.Pointer,
               positions: cute.Pointer, phase: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, tile = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        dim = Int32(tile * 128 + cute.arch.thread_idx()[0])
        o, v, z, out = _view(o), _view(v), _view(z), _view(out)
        dst = (Int64(row) * self.heads + head) * self.dim + dim
        val = Float32(o[dst])
        for rank in cutlass.range_constexpr(16):
            val = _fma(Float32(v[head * 16 + rank]),
                       z[(Int64(row) * 16 + rank) * self.dim + dim], val)
        if cutlass.const_expr(self.dim == 512):
            # The adjacent lane carries the adjacent interleaved value.
            partner = Float32(cute.arch.shuffle_sync_bfly(val, offset=1))
            if dim >= 448:
                base = Int64(_view(positions)[row]) * 64 + (dim - 448) // 2
                cos = Float32(_view(phase)[base])
                sin = Float32(_view(phase)[base + 32])
                if dim % 2 != 0:
                    sin = -sin
                val = _add(_mul(val, cos), _mul(partner, sin))
        out[dst] = val.to(BFloat16)


class _ApplyHCA(_Apply):
    @cute.jit
    def __call__(self, o: cute.Pointer, v: cute.Pointer, z: cute.Pointer,
                 positions: cute.Pointer, phase: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.kernel_launch(o, v, z, positions, phase, out, rows, stream)


class _ApplyHCALive:
    def __init__(self, inner: _ApplyHCA):
        self.inner = inner

    @cute.jit
    def __call__(self, o: cute.Pointer, v: cute.Pointer, z: cute.Pointer,
                 positions: cute.Pointer, phase: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(o, v, z, positions, phase, out, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _ApplyMLA(_Apply):
    @cute.jit
    def __call__(self, o: cute.Pointer, v: cute.Pointer, z: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel_launch(o, v, z, o, o, out, rows, stream)


class _ApplyMLALive:
    def __init__(self, inner: _ApplyMLA):
        self.inner = inner

    @cute.jit
    def __call__(self, o: cute.Pointer, v: cute.Pointer, z: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(o, v, z, o, o, out, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _Gate:
    def __init__(self, width):
        self.width = width

    @cute.jit
    def _launch(self, z: cute.Pointer, logits: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(z, logits, out).launch(grid=(rows, self.width // 256, 1),
                                               block=(256, 1, 1), stream=stream)
        else:
            self.kernel(z, logits, out, rows, live_rows_ptr).launch(
                grid=(rows, self.width // 256, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, z: cute.Pointer, logits: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.kernel(z, logits, out).launch(grid=(rows, self.width // 256, 1),
                                           block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, z: cute.Pointer, logits: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, tile, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        at = Int64(row) * self.width + tile * 256 + cute.arch.thread_idx()[0]
        _view(out)[at] = _mul(Float32(_view(z)[at]), _sigmoid(Float32(_view(logits)[at]))).to(BFloat16)


class _GateLive:
    def __init__(self, inner: _Gate):
        self.inner = inner

    @cute.jit
    def __call__(self, z: cute.Pointer, logits: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(z, logits, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _Multimax:
    @cute.jit
    def _launch(self, logits: cute.Pointer, ranges: cute.Pointer, ts: cute.Pointer,
                out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(logits, ranges, ts, out).launch(grid=(rows, 786, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(logits, ranges, ts, out, rows, live_rows_ptr).launch(
                grid=(rows, 786, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, logits: cute.Pointer, ranges: cute.Pointer, ts: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(logits, ranges, ts, out).launch(grid=(rows, 786, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, logits: cute.Pointer, ranges: cute.Pointer, ts: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, tile, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        at = Int64(row) * 201216 + tile * 256 + cute.arch.thread_idx()[0]
        logits, ranges, ts, out = _view(logits), _view(ranges), _view(ts), _view(out)
        x = Float32(logits[at])
        result = x
        for i in cutlass.range_constexpr(4):
            delta = _sub(Float32(ranges[i]), x)
            if cutlass.const_expr(i % 2):
                delta = -delta
            delta = fmax_f32(Float32(0), delta)
            if cutlass.const_expr(i >= 2):
                delta = _mul(delta, delta)
            result = _add(result, _mul(Float32(ts[i]), delta))
        out[at] = result


class _MultimaxLive:
    def __init__(self, inner: _Multimax):
        self.inner = inner

    @cute.jit
    def __call__(self, logits: cute.Pointer, ranges: cute.Pointer, ts: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(logits, ranges, ts, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_ernie55_phase_aot(*, mode, live_rows: bool = False):
    _validate_live_rows(live_rows)
    if live_rows:
        raise ValueError("ernie55_phase is load-time only and does not support live_rows")
    if mode not in ('target', 'draft'):
        raise ValueError('phase mode must be target or draft')
    return compile_program(_Phase(mode == 'draft'), name='ernie55_phase_' + mode,
        operands=(Operand('phase', FP, '[positions,64]', 'out'),), scalars=(Scalar('positions'),),
        key=(mode,), geometry=dict(mode=mode))


def _vha_geometry(heads, dim):
    if heads not in (32, 64) or dim not in (256, 512):
        raise ValueError('unsupported ERNIE VHA local head count or value dimension')


def compile_ernie55_vha_partial_aot(*, heads, dim, live_rows: bool = False):
    _validate_live_rows(live_rows)
    _vha_geometry(heads, dim)
    inner = _Partial(heads, dim)
    launch = _PartialLive(inner) if live_rows else inner
    operands = with_live_rows((
        Operand('o', BF, f'[rows,{heads},{dim}]'), Operand('u', BF, f'[{heads},16]'),
        Operand('z', FP, f'[rows,16,{dim}]', 'out'),
    ), live_rows)
    return compile_program(launch, name='ernie55_vha_partial',
        operands=operands, scalars=(Scalar('rows'),),
        key=(heads, dim) + (('live_rows',) if live_rows else ()),
        geometry=dict(heads=heads, dim=dim, **({'live_rows': True} if live_rows else {})))


def compile_ernie55_vha_apply_aot(*, heads, dim, live_rows: bool = False):
    _validate_live_rows(live_rows)
    _vha_geometry(heads, dim)
    hca = dim == 512
    operands = [Operand('o', BF, f'[rows,{heads},{dim}]'), Operand('v', BF, f'[{heads},16]'),
                Operand('z', FP, f'[rows,16,{dim}]')]
    if hca:
        operands.extend([Operand('positions', torch.int32, '[rows]'), Operand('phase', FP, '[max_pos,64]')])
    operands.append(Operand('out', BF, f'[rows,{heads},{dim}]', 'out'))
    inner = (_ApplyHCA if hca else _ApplyMLA)(heads, dim)
    launch = (_ApplyHCALive(inner) if hca else _ApplyMLALive(inner)) if live_rows else inner
    return compile_program(launch, name='ernie55_vha_apply',
        operands=with_live_rows(operands, live_rows) if live_rows else operands,
        scalars=(Scalar('rows'),),
        key=(heads, dim) + (('live_rows',) if live_rows else ()),
        geometry=dict(heads=heads, dim=dim, **({'live_rows': True} if live_rows else {})))


def compile_ernie55_gate_aot(*, width, live_rows: bool = False):
    _validate_live_rows(live_rows)
    if width not in (4096, 8192, 16384):
        raise ValueError('unsupported ERNIE attention gate width')
    inner = _Gate(width)
    launch = _GateLive(inner) if live_rows else inner
    operands = with_live_rows((
        Operand('z', BF, f'[rows,{width}]'), Operand('logits', BF, f'[rows,{width}]'),
        Operand('out', BF, f'[rows,{width}]', 'out'),
    ), live_rows)
    return compile_program(launch, name='ernie55_gate',
        operands=operands, scalars=(Scalar('rows'),),
        key=(width,) + (('live_rows',) if live_rows else ()),
        geometry=dict(width=width, **({'live_rows': True} if live_rows else {})))


def compile_ernie55_multimax_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _Multimax()
    launch = _MultimaxLive(inner) if live_rows else inner
    operands = with_live_rows((
        Operand('logits', FP, '[rows,201216]'), Operand('ranges', BF, '[4]'),
        Operand('ts', BF, '[4]'), Operand('out', FP, '[rows,201216]', 'out'),
    ), live_rows)
    return compile_program(launch, name='ernie55_multimax',
        operands=operands,
        scalars=(Scalar('rows'),),
        key=() + (('live_rows',) if live_rows else ()),
        geometry=dict(vocab_size=201216, **({'live_rows': True} if live_rows else {})))
