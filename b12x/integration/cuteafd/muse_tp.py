"""Muse TP rank reduction and per-route post-expert normalization."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import div_rn_f32
from b12x.moe._shared.kernels.w4a16.expert_partial import partial_row_bytes
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16, _warp_sum
from ._tp_partials import PartialReader
from .pointwise import _add, _mul, _sqrt_rn, _view


class TpCombine(PartialReader):
    """Reduce rank-local regions whose device bases are each 16-byte aligned.

    The caller owns the fixed-address int64 table and updates it on the launch
    stream before replay. Region bases may belong to separate/P2P allocations.
    """

    @cute.jit
    def __call__(self, rank_regions: cute.Pointer, row_map: cute.Pointer, weights: cute.Pointer,
                 norm: cute.Pointer, out: cute.Pointer, ranks: Int32, region_rows: Int32,
                 rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0):
            self.kernel(rank_regions, row_map, weights, norm, out, ranks, region_rows, rows).launch(
                grid=(region_rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, rank_regions: cute.Pointer, row_map: cute.Pointer, weights: cute.Pointer,
               norm: cute.Pointer, out: cute.Pointer, ranks: Int32, region_rows: Int32, rows: Int32):
        rank_regions, row_map, weights, norm, out = (
            _view(p) for p in (rank_regions, row_map, weights, norm, out))
        region = Int64(cute.arch.block_idx()[0])
        row = Int64(row_map[region])
        tid = Int32(cute.arch.thread_idx()[0])
        warp, lane = tid // Int32(32), tid % Int32(32)
        values = cute.make_rmem_tensor((self.width // 256,), Float32)
        accumulator = cute.make_rmem_tensor((self.width // 256,), Float32)
        accumulator.fill(0.0)
        totals = cutlass.utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((8,)))
        if row < Int64(rows):
            for route in cutlass.range_constexpr(self.topk):
                squares = Float32(0.0)
                for slab in cutlass.range_constexpr(self.width // 1024):
                    for j in cutlass.range_constexpr(4):
                        col = Int64(slab * 1024) + Int64(warp) * Int64(128) + Int64(lane) * Int64(4) + Int64(j)
                        summed = self.rank_sum(rank_regions, region, route, col, ranks)
                        value = _bf16(_mul(_bf16(summed), _bf16(_add(Float32(1.0), Float32(norm[col])))))
                        values[slab * 4 + j] = value
                        squares = _add(squares, _mul(value, value))
                squares = _warp_sum(squares)
                if lane == Int32(0):
                    totals[warp] = squares
                cute.arch.sync_threads()
                total = Float32(0.0)
                for w in cutlass.range_constexpr(8):
                    total = _add(total, Float32(totals[w]))
                inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(div_rn_f32(total, Float32(self.width)), Float32(1e-8))))
                weight = Float32(weights[row * Int64(self.topk) + Int64(route)])
                for item in cutlass.range_constexpr(self.width // 256):
                    weighted = _bf16(_mul(_bf16(_mul(values[item], inv)), weight))
                    accumulator[item] = _bf16(_add(accumulator[item], weighted))
                cute.arch.sync_threads()
            for slab in cutlass.range_constexpr(self.width // 1024):
                for j in cutlass.range_constexpr(4):
                    col = Int64(slab * 1024) + Int64(warp) * Int64(128) + Int64(lane) * Int64(4) + Int64(j)
                    out[row * Int64(self.width) + col] = BFloat16(accumulator[slab * 4 + j])


def compile_tp_combine_aot(*, format, width=4096, topk=8):
    partial_row_bytes(width, format)
    if width % 1024 or topk <= 0:
        raise ValueError("Muse TP combine requires H1024 width and positive topk")
    return compile_program(TpCombine(width, topk, format), name=f"muse_tp_combine_{format}",
        operands=(Operand("rank_regions", torch.int64, "[ranks]", align=8),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  Operand("weights", torch.float32, f"[rows,{topk}]"),
                  Operand("norm", torch.bfloat16, f"[{width}]"),
                  Operand("out", torch.bfloat16, f"[rows,{width}]", "out")),
        scalars=tuple(Scalar(n) for n in ("ranks", "region_rows", "rows")),
        key=(width, topk, format), geometry=dict(width=width, topk=topk, format=format, eps=1e-8))
