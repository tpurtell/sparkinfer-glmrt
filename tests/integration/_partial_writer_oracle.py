"""Test-only GPU oracle calling legacy PartialWriter.store / store_integer directly; never exported."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32

from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _view
from b12x.moe._shared.kernels.w4a16.expert_partial import (
    INTEGER_FORMATS,
    ROW_SCALE_BYTES,
    PartialWriter,
    partial_row_bytes,
    row_scale,
)


class _PartialWriterOracle(PartialWriter):
    def __init__(self, width: int, topk: int, format: str):
        super().__init__(width, format)
        self.topk = topk

    @cute.jit
    def __call__(self, fc2: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            if cutlass.const_expr(self.format == "nvfp4r"):
                self.row_ref(fc2, out).launch(grid=(rows, self.topk, 1), block=(256, 1, 1), stream=stream)
            else:
                self.slab_ref(fc2, out).launch(
                    grid=(rows, self.topk, self.width // 128), block=(32, 1, 1), stream=stream,
                )

    @cute.kernel
    def slab_ref(self, fc2: cute.Pointer, out: cute.Pointer):
        fc2, out = _view(fc2), _view(out)
        region, route, slab = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        col = Int64(slab) * Int64(128) + Int64(lane) * Int64(4)
        pair = Int64(region) * Int64(self.topk) + Int64(route)
        values = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            values[j] = Float32(fc2[pair * Int64(self.width) + col + Int64(j)])
        if cutlass.const_expr(self.format in INTEGER_FORMATS):
            self.store_integer(values, out, pair, col, lane)
        else:
            self.store(values, out, pair, col, lane)

    @cute.kernel
    def row_ref(self, fc2: cute.Pointer, out: cute.Pointer):
        fc2, out = _view(fc2), _view(out)
        region, route, _ = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        warp, lane = thread // Int32(32), thread % Int32(32)
        slabs = self.width // 1024
        maxima = cutlass.utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((8,)))
        pair = Int64(region) * Int64(self.topk) + Int64(route)
        values = cute.make_rmem_tensor((4 * slabs,), Float32)
        amax = Float32(0.0)
        for i in cutlass.range_constexpr(slabs):
            col = (Int64(warp) + Int64(8 * i)) * Int64(128) + Int64(lane) * Int64(4)
            for j in cutlass.range_constexpr(4):
                v = Float32(fc2[pair * Int64(self.width) + col + Int64(j)])
                values[4 * i + j] = v
                amax = cutlass.max(amax, cute.math.abs(v))
        for shift in cutlass.range_constexpr(5):
            amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
        if lane == Int32(0):
            maxima[warp] = amax
        cute.arch.sync_threads()
        for w in cutlass.range_constexpr(8):
            amax = cutlass.max(amax, Float32(maxima[w]))
        bits, inverse = row_scale(amax)
        if thread < Int32(ROW_SCALE_BYTES):
            byte = Uint32(0)
            if thread < Int32(4):
                byte = (bits >> (Uint32(thread) * Uint32(8))) & Uint32(255)
            out[pair * Int64(self.stride) + Int64(self.width // 2 + self.width // 16) + Int64(thread)] = Uint8(byte)
        quad = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(slabs):
            col = (Int64(warp) + Int64(8 * i)) * Int64(128) + Int64(lane) * Int64(4)
            for j in cutlass.range_constexpr(4):
                quad[j] = values[4 * i + j] * inverse
            self.store(quad, out, pair, col, lane)


def compile_partial_writer_oracle_aot(*, width: int, topk: int, format: str):
    stride = partial_row_bytes(width, format)
    return compile_program(
        _PartialWriterOracle(width, topk, format),
        name=f"test_partial_writer_oracle_{format}",
        operands=(
            Operand("fc2", torch.float32, f"[rows,{topk},{width}]"),
            Operand(
                "out",
                torch.bfloat16 if format == "bf16" else torch.uint8,
                f"[rows,{topk},{width if format == 'bf16' else stride}]",
                "out",
            ),
        ),
        scalars=(Scalar("rows"),),
        key=(width, topk, format),
        geometry=dict(width=width, topk=topk, format=format, row_bytes=stride),
    )
