"""Learned FP32 RMS weights and vector residual gates shared by all Ergo layers."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import Float32, Int32, Int64

from ._common import Operand, Scalar, compile_program
from .pointwise import _add, _mul, _view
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


def compile_ergo_norm_aot(*, op):
    """Pre-attention, pre-FFN and final-head input use the same F32 -> BF16 norm."""
    if op not in ("pre", "post"):
        raise ValueError("Ergo norm must be pre (F32 to BF16) or post (BF16 to F32)")
    src, dst = (torch.float32, torch.bfloat16) if op == "pre" else (torch.bfloat16, torch.float32)
    return compile_program(ErgoNorm(), name=f"ergo_norm_{op}", operands=(
        Operand("x", src, "[rows,8192]"), Operand("weight", torch.float32, "[8192]"),
        Operand("out", dst, "[rows,8192]", "out")), scalars=(Scalar("rows"),),
        key=(8192, op), geometry=dict(width=8192, epsilon=1e-12, reduction="aten_4warp_vec4_fma_down_shared"))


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


def compile_ergo_residual_gate_aot():
    return compile_program(ErgoResidualGate(), name="ergo_residual_gate", operands=(
        Operand("branch", torch.float32, "[rows,8192]"), Operand("residual", torch.float32, "[rows,8192]"),
        Operand("b", torch.float32, "[8192]"), Operand("r", torch.float32, "[8192]"),
        Operand("out", torch.float32, "[rows,8192]", "out")), scalars=(Scalar("rows"),),
        key=(8192,), geometry=dict(width=8192))
