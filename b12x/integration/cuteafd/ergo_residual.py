"""Learned FP32 RMS weights and vector residual gates shared by all Ergo layers."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import Float32, Int32, Int64

from b12x._lib.intrinsics import div_rn_f32, rsqrt_approx_ftz_f32
from ._common import Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .pointwise import _add, _fma, _mul, _view
from .vision_rms import VectorizedRms


def residual_gate_coefficients(weight):
    """Compute both native FP32 coefficients once, from the learned gate vector."""
    if weight.dtype != torch.float32 or weight.shape != (8192,):
        raise ValueError("Ergo residual gates require F32 weight[8192]")
    b = weight.sigmoid()
    r = torch.sqrt(1.0 + b) * torch.exp(-0.5 * F.softplus(weight))
    return b, r


class ErgoNorm:
    def __init__(self):
        self.norm = VectorizedRms(8192)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            self.norm(x, weight, out, rows, Float32(1e-12), stream)


class _ErgoNormLive:
    def __init__(self, width: int = 8192):
        self.width = width

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            self.kernel(x, weight, out, rows, live_rows_ptr, Float32(1e-12)).launch(
                grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, gamma: cute.Pointer, out: cute.Pointer,
               rows: Int32, live_rows_ptr: cute.Pointer, epsilon: Float32):
        row = Int64(cute.arch.block_idx()[0])
        if Int32(row) >= load_live_rows(rows, live_rows_ptr):
            exit_thread()
        x, gamma, out = _view(x), _view(gamma), _view(out)
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid % Int32(32), tid // Int32(32)
        base = row * Int64(self.width)
        squares = Float32(0.0)
        for block in cutlass.range_constexpr((self.width + 511) // 512):
            for element in cutlass.range_constexpr(4):
                col = tid * Int32(4) + Int32(block * 512 + element)
                if col < Int32(self.width):
                    value = Float32(x[base + Int64(col)])
                    squares = _fma(value, value, squares)
        for step in cutlass.range_constexpr(5):
            squares = _add(squares, Float32(cute.arch.shuffle_sync_down(squares, offset=16 >> step)))
        partial = cutlass.utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((4,)))
        if lane == Int32(0):
            partial[warp] = squares
        cute.arch.sync_threads()
        if tid == Int32(0):
            combined = _add(_add(Float32(partial[0]), Float32(partial[2])),
                            _add(Float32(partial[1]), Float32(partial[3])))
            variance = div_rn_f32(combined, Float32(self.width))
            partial[0] = rsqrt_approx_ftz_f32(_add(variance, epsilon))
        cute.arch.sync_threads()
        inv = Float32(partial[0])
        for block in cutlass.range_constexpr((self.width + 511) // 512):
            for element in cutlass.range_constexpr(4):
                col = tid * Int32(4) + Int32(block * 512 + element)
                if col < Int32(self.width):
                    out[base + Int64(col)] = _mul(
                        Float32(gamma[col]), _mul(inv, Float32(x[base + Int64(col)]))
                    ).to(out.element_type)


def compile_ergo_norm_aot(*, op, live_rows: bool = False):
    """Pre-attention, pre-FFN and final-head input use the same F32 -> BF16 norm."""
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    if op not in ("pre", "post"):
        raise ValueError("Ergo norm must be pre (F32 to BF16) or post (BF16 to F32)")
    src, dst = (torch.float32, torch.bfloat16) if op == "pre" else (torch.bfloat16, torch.float32)
    launch = _ErgoNormLive(8192) if live_rows else ErgoNorm()
    return compile_program(launch, name=f"ergo_norm_{op}", operands=with_live_rows((
        Operand("x", src, "[rows,8192]"), Operand("weight", torch.float32, "[8192]"),
        Operand("out", dst, "[rows,8192]", "out")), live_rows), scalars=(Scalar("rows"),),
        key=(8192, op) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=8192, epsilon=1e-12, reduction="aten_4warp_vec4_fma_down_shared",
                      **({"live_rows": True} if live_rows else {})))


class ErgoResidualGate:
    @cute.jit
    def __call__(self, branch: cute.Pointer, residual: cute.Pointer, b: cute.Pointer, r: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            self.kernel(branch, residual, b, r, out).launch(
                grid=(rows, 32, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, branch: cute.Pointer, residual: cute.Pointer, b: cute.Pointer, r: cute.Pointer,
               out: cute.Pointer):
        row, tile, _ = cute.arch.block_idx()
        col = Int32(tile) * Int32(256) + Int32(cute.arch.thread_idx()[0])
        at = Int64(row) * Int64(8192) + Int64(col)
        _view(out)[at] = _add(_mul(_view(b)[col], _view(branch)[at]),
                              _mul(_view(r)[col], _view(residual)[at]))


class _ErgoResidualGateLive:
    @cute.jit
    def __call__(self, branch: cute.Pointer, residual: cute.Pointer, b: cute.Pointer, r: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            self.kernel(branch, residual, b, r, out, rows, live_rows_ptr).launch(
                grid=(rows, 32, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, branch: cute.Pointer, residual: cute.Pointer, b: cute.Pointer, r: cute.Pointer,
               out: cute.Pointer, rows: Int32, live_rows_ptr: cute.Pointer):
        row, tile, _ = cute.arch.block_idx()
        if Int32(row) >= load_live_rows(rows, live_rows_ptr):
            exit_thread()
        col = Int32(tile) * Int32(256) + Int32(cute.arch.thread_idx()[0])
        at = Int64(row) * Int64(8192) + Int64(col)
        _view(out)[at] = _add(_mul(_view(b)[col], _view(branch)[at]),
                              _mul(_view(r)[col], _view(residual)[at]))


def compile_ergo_residual_gate_aot(*, live_rows: bool = False):
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    launch = _ErgoResidualGateLive() if live_rows else ErgoResidualGate()
    return compile_program(launch, name="ergo_residual_gate", operands=with_live_rows((
        Operand("branch", torch.float32, "[rows,8192]"), Operand("residual", torch.float32, "[rows,8192]"),
        Operand("b", torch.float32, "[8192]"), Operand("r", torch.float32, "[8192]"),
        Operand("out", torch.float32, "[rows,8192]", "out")), live_rows), scalars=(Scalar("rows"),),
        key=(8192,) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=8192, **({"live_rows": True} if live_rows else {})))
