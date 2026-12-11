"""Learned FP32 RMS weights and vector residual gates shared by all Ergo layers."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import Float32, Int32, Int64

from b12x._lib.intrinsics import (div_rn_f32, ld_global_nc_v2_u32, ld_global_v4_f32, pack_f32x2_to_bfloat2_rn,
                                  rsqrt_approx_ftz_f32, st_global_v2_u32, st_global_v4_f32)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from ._common import Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .pointwise import _add, _fma, _mul, _view


def residual_gate_coefficients(weight):
    """Compute both native FP32 coefficients once, from the learned gate vector."""
    if weight.dtype != torch.float32 or weight.shape != (8192,):
        raise ValueError("Ergo residual gates require F32 weight[8192]")
    b = weight.sigmoid()
    r = torch.sqrt(1.0 + b) * torch.exp(-0.5 * F.softplus(weight))
    return b, r


#: CTAs a row's norm spreads over, by launch rows: ``(rows limit, ctas)`` in ascending limits, one
#: CTA past the last (prefill, where the extra CTAs' redundant reductions cost more than they
#: save). Every entry gives the same bits. Measured on SM120: benchmarks/bench_cuteafd_ergo_norm.py.
NORM_CTAS_BY_ROWS = ((16, 8), (64, 4))


class ErgoNorm:
    """Ergo's F32 -> BF16 (pre) and BF16 -> F32 (post) RMS norm of [rows, 8192].

    The reduction is ``VectorizedRms``'s (ATen's four-warp vec4 tree), bit for bit: thread
    ``t`` of 128 owns columns ``512 b + 4 t .. + 3`` of the 16 blocks ``b`` and sums their
    squares with one FMA each in that order, then SHFL.DOWN 16..1 and ``(w0 + w2) + (w1 + w3)``.
    Loads and stores are 16-byte (F32) or 8-byte (BF16) vectors of those four columns.
    ``ctas`` CTAs share a row: each recomputes the whole row's reduction (the row is 16 or
    32 KiB, an L2 hit after the first CTA) and writes ``16 / ctas`` blocks, so a decode row
    spreads its loads and stores over ``ctas`` SMs instead of one. ``ctas_by_rows`` picks
    ``ctas`` by the launch ``rows`` (the bucket rows of a live launch).
    """

    width = 8192
    threads = 128

    def __init__(self, ctas_by_rows: tuple = NORM_CTAS_BY_ROWS):
        self.ctas_by_rows = tuple((int(r), int(c)) for r, c in ctas_by_rows)
        if not self.ctas_by_rows or any(c not in (1, 2, 4, 8, 16) for _, c in self.ctas_by_rows) or \
                [r for r, _ in self.ctas_by_rows] != sorted({r for r, _ in self.ctas_by_rows}):
            raise ValueError("Ergo norm ctas_by_rows: ascending row limits, ctas dividing 16 blocks")
        self.floors = (0,) + tuple(r for r, _ in self.ctas_by_rows[:-1])
        self.blocks = self.width // (4 * self.threads)

    def key(self) -> tuple:
        return ("ctas_by_rows", self.ctas_by_rows)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, None, stream)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer, rows: Int32,
                live_rows_ptr: cute.Pointer | None, stream: cuda.CUstream):
        for i in cutlass.range_constexpr(len(self.ctas_by_rows)):
            if rows > Int32(self.floors[i]):
                if rows <= Int32(self.ctas_by_rows[i][0]):
                    ctas = self.ctas_by_rows[i][1]
                    self.kernel(x, weight, out, rows, live_rows_ptr, Float32(1e-12), ctas).launch(
                        grid=(rows, ctas, 1), block=(self.threads, 1, 1), stream=stream)
        if rows > Int32(self.ctas_by_rows[-1][0]):
            self.kernel(x, weight, out, rows, live_rows_ptr, Float32(1e-12), 1).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _load4(self, x: cute.Pointer, at: Int64):
        if cutlass.const_expr(x.dtype.width == 32):
            return ld_global_v4_f32(Int64(x.toint()) + at * Int64(4))
        w0, w1 = ld_global_nc_v2_u32(Int64(x.toint()) + at * Int64(2))
        return _bf16_lo(w0), _bf16_hi(w0), _bf16_lo(w1), _bf16_hi(w1)

    @cute.kernel
    def kernel(self, x: cute.Pointer, gamma: cute.Pointer, out: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None, epsilon: Float32, ctas: cutlass.Constexpr):
        row = Int64(cute.arch.block_idx()[0])
        part = Int32(cute.arch.block_idx()[1])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid % Int32(32), tid // Int32(32)
        base = row * Int64(self.width) + Int64(tid * Int32(4))
        values = cute.make_rmem_tensor((self.blocks * 4,), Float32)
        for block in cutlass.range_constexpr(self.blocks):
            v0, v1, v2, v3 = self._load4(x, base + Int64(block * 512))
            values[4 * block + 0] = v0
            values[4 * block + 1] = v1
            values[4 * block + 2] = v2
            values[4 * block + 3] = v3
        squares = Float32(0.0)
        for i in cutlass.range_constexpr(self.blocks * 4):
            squares = _fma(values[i], values[i], squares)
        for step in cutlass.range_constexpr(5):
            squares = _add(squares, Float32(cute.arch.shuffle_sync_down(squares, offset=16 >> step)))
        partial = cutlass.utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((4,)))
        if lane == Int32(0):
            partial[warp] = squares
        cute.arch.sync_threads()
        combined = _add(_add(Float32(partial[0]), Float32(partial[2])),
                        _add(Float32(partial[1]), Float32(partial[3])))
        inv = rsqrt_approx_ftz_f32(_add(div_rn_f32(combined, Float32(self.width)), epsilon))
        g = Int64(gamma.toint()) + Int64(tid * Int32(4)) * Int64(4)
        o = Int64(out.toint())
        own = self.blocks // ctas
        for j in cutlass.range_constexpr(own):
            block = part * Int32(own) + Int32(j)
            at = Int64(block) * Int64(512)
            if cutlass.const_expr(ctas == 1):
                v0, v1, v2, v3 = (values[4 * j + 0], values[4 * j + 1], values[4 * j + 2], values[4 * j + 3])
            else:
                # Another CTA's block of the same row: the same values, an L1/L2 hit.
                v0, v1, v2, v3 = self._load4(x, base + at)
            s0, s1, s2, s3 = ld_global_v4_f32(g + at * Int64(4))
            y0 = _mul(s0, _mul(inv, v0))
            y1 = _mul(s1, _mul(inv, v1))
            y2 = _mul(s2, _mul(inv, v2))
            y3 = _mul(s3, _mul(inv, v3))
            dst = base + at
            if cutlass.const_expr(out.dtype.width == 32):
                st_global_v4_f32(o + dst * Int64(4), y0, y1, y2, y3)
            else:
                st_global_v2_u32(o + dst * Int64(2), pack_f32x2_to_bfloat2_rn(y0, y1),
                                 pack_f32x2_to_bfloat2_rn(y2, y3))


class _ErgoNormLive(ErgoNorm):
    """``ErgoNorm`` with a trailing ``live_rows_ptr``: rows at or above ``*live_rows_ptr`` exit."""

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, live_rows_ptr, stream)


def compile_ergo_norm_aot(*, op, live_rows: bool = False):
    """Pre-attention, pre-FFN and final-head input use the same F32 -> BF16 norm."""
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    if op not in ("pre", "post"):
        raise ValueError("Ergo norm must be pre (F32 to BF16) or post (BF16 to F32)")
    src, dst = (torch.float32, torch.bfloat16) if op == "pre" else (torch.bfloat16, torch.float32)
    launch = _ErgoNormLive() if live_rows else ErgoNorm()
    return compile_program(launch, name=f"ergo_norm_{op}", operands=with_live_rows((
        Operand("x", src, "[rows,8192]"), Operand("weight", torch.float32, "[8192]"),
        Operand("out", dst, "[rows,8192]", "out")), live_rows), scalars=(Scalar("rows"),),
        key=(8192, op) + launch.key() + (("live_rows",) if live_rows else ()),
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
