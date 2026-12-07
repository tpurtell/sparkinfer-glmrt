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
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._tp_partials import PartialReader
from .pointwise import _add, _mul, _sqrt_rn, _view


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


class TpCombine(PartialReader):
    """Reduce rank-local regions whose device bases are each 16-byte aligned.

    The caller owns the fixed-address int64 table and updates it on the launch
    stream before replay. Region bases may belong to separate/P2P allocations.

    When compiled with ``live_rows=True``, ``*live_rows_ptr`` bounds logical
    output rows ``0 <= row < live`` (clamped to ``0..=rows``; null falls back
    to ``rows``). Every physical region ``0..region_rows`` looks up its target
    row via ``row_map[region]`` so arbitrary permutations (e.g. ``[2, 0, 1]``
    with ``live=2``) execute faithfully. Callers launching with
    ``region_rows`` larger than the active region count must fill unused tail
    entries of ``row_map`` with an invalid-map sentinel (``0xFFFFFFFF`` or any
    value ``>= rows``, or full-capacity identity indices ``>= live`` as in
    ``OnboardedExperts::tables_for``), never ``0``.
    """

    @cute.jit
    def _launch(self, rank_regions: cute.Pointer, row_map: cute.Pointer, weights: cute.Pointer,
                norm: cute.Pointer, out: cute.Pointer, ranks: Int32, region_rows: Int32,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if region_rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(rank_regions, row_map, weights, norm, out, ranks, region_rows, rows).launch(
                    grid=(region_rows, 1, 1), block=(256, 1, 1), stream=stream)
            else:
                if rows > Int32(0):
                    self.kernel(rank_regions, row_map, weights, norm, out, ranks, region_rows, rows,
                                live_rows_ptr).launch(
                        grid=(region_rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, rank_regions: cute.Pointer, row_map: cute.Pointer, weights: cute.Pointer,
                 norm: cute.Pointer, out: cute.Pointer, ranks: Int32, region_rows: Int32,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(rank_regions, row_map, weights, norm, out, ranks, region_rows, rows, stream)

    @cute.kernel
    def kernel(self, rank_regions: cute.Pointer, row_map: cute.Pointer, weights: cute.Pointer,
               norm: cute.Pointer, out: cute.Pointer, ranks: Int32, region_rows: Int32, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
        rank_regions, row_map, weights, norm, out = (
            _view(p) for p in (rank_regions, row_map, weights, norm, out))
        region = Int64(cute.arch.block_idx()[0])
        row = Int64(row_map[region])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row < Int64(0) or row >= Int64(live):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        warp, lane = tid // Int32(32), tid % Int32(32)
        values = cute.make_rmem_tensor((self.width // 256,), Float32)
        accumulator = cute.make_rmem_tensor((self.width // 256,), Float32)
        accumulator.fill(0.0)
        totals = cutlass.utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((8,)))
        # row_map is uint32: Int64() sign-extends 0xFFFFFFFF to -1, so bound both sides.
        if row >= Int64(0) and row < Int64(live):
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


class _TpCombineLive:
    def __init__(self, inner: TpCombine):
        self.inner = inner

    @cute.jit
    def __call__(self, rank_regions: cute.Pointer, row_map: cute.Pointer, weights: cute.Pointer,
                 norm: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 ranks: Int32, region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(rank_regions, row_map, weights, norm, out, ranks, region_rows,
                           rows, stream, live_rows_ptr=live_rows_ptr)


def compile_tp_combine_aot(*, format, width=4096, topk=8, live_rows: bool = False):
    _validate_live_rows(live_rows)
    partial_row_bytes(width, format)
    if width % 1024 or topk <= 0:
        raise ValueError("Muse TP combine requires H1024 width and positive topk")
    inner = TpCombine(width, topk, format)
    launch = _TpCombineLive(inner) if live_rows else inner
    return compile_program(launch, name=f"muse_tp_combine_{format}",
        operands=with_live_rows((Operand("rank_regions", torch.int64, "[ranks]", align=8),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  Operand("weights", torch.float32, f"[rows,{topk}]"),
                  Operand("norm", torch.bfloat16, f"[{width}]"),
                  Operand("out", torch.bfloat16, f"[rows,{width}]", "out")), live_rows),
        scalars=tuple(Scalar(n) for n in ("ranks", "region_rows", "rows")),
        key=(width, topk, format) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=width, topk=topk, format=format, eps=1e-8,
                      **({"live_rows": True} if live_rows else {})))
