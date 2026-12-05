"""Ergo routed branch, in reference route order, after rank-local partial replies."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import div_rn_f32
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16, _warp_sum
from ._tp_partials import PartialReader
from .pointwise import _add, _mul, _sqrt_rn, _view


class ErgoTpCombine(PartialReader):
    @cute.jit
    def __call__(self, rank_regions: cute.Pointer, row_map: cute.Pointer, ids: cute.Pointer,
                 weights: cute.Pointer, scale: cute.Pointer, out: cute.Pointer,
                 ranks: Int32, region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0):
            self.kernel(*(_view(p) for p in (rank_regions, row_map, ids, weights, scale, out)),
                        ranks, rows).launch(grid=(region_rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, regions, row_map, ids, weights, scale, out, ranks: Int32, rows: Int32):
        region = Int64(cute.arch.block_idx()[0])
        row = Int64(row_map[region])
        thread = Int32(cute.arch.thread_idx()[0])
        warp, lane = thread // Int32(32), thread % Int32(32)
        values = cute.make_rmem_tensor((self.width // 256,), Float32)
        accumulator = cute.make_rmem_tensor((self.width // 256,), Float32)
        accumulator.fill(0.0)
        totals = cutlass.utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((8,)))
        if row >= Int64(0) and row < Int64(rows):
            for route in cutlass.range(self.topk, unroll=1):
                slot = row * Int64(self.topk) + Int64(route)
                expert = Int64(ids[slot])
                # Masked slots carry an out-of-range ID (including 0xFFFFFFFF / -1,
                # which sign-extends when widened to Int64). They have no scale row.
                if expert >= Int64(0) and expert < Int64(256):
                    squares = Float32(0.0)
                    for i in cutlass.range_constexpr(self.width // 256):
                        col = Int64(thread) + Int64(256 * i)
                        value = _bf16(self.rank_sum(regions, region, route, col, ranks))
                        values[i] = value
                        squares = _add(squares, _mul(value, value))
                    squares = _warp_sum(squares)
                    if lane == Int32(0):
                        totals[warp] = squares
                    cute.arch.sync_threads()
                    total = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        total = _add(total, totals[w])
                    inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(
                        div_rn_f32(total, Float32(self.width)), Float32(1e-12))))
                    weight = Float32(weights[slot])
                    for i in cutlass.range_constexpr(self.width // 256):
                        col = Int64(thread) + Int64(256 * i)
                        normalized = _mul(_mul(values[i], inv), scale[expert * Int64(self.width) + col])
                        accumulator[i] = _add(accumulator[i], _mul(_bf16(normalized), weight))
                    cute.arch.sync_threads()
            for i in cutlass.range_constexpr(self.width // 256):
                out[row * Int64(self.width) + Int64(thread) + Int64(256 * i)] = BFloat16(accumulator[i])


def compile_ergo_tp_combine_aot(*, format):
    width, topk = 8192, 8
    return compile_program(ErgoTpCombine(width, topk, format), name=f"ergo_tp_combine_{format}",
        operands=(Operand("rank_regions", torch.int64, "[ranks]", align=8),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  Operand("ids", torch.uint32, "[rows,8]", align=4),
                  Operand("weights", torch.float32, "[rows,8]", align=4),
                  Operand("scale", torch.float32, "[256,8192]"),
                  Operand("out", torch.bfloat16, "[rows,8192]", "out")),
        scalars=tuple(Scalar(n) for n in ("ranks", "region_rows", "rows")),
        key=(width, topk, format), geometry=dict(width=width, topk=topk, format=format, eps=1e-12))
