"""Test-only program: the referenced combine's F32 rank sums, before the BF16 pack; never exported.

It runs ``ErgoTpCombineRef.route_sum`` (the shipping kernel's rank sum) and stores the F32
columns, so a test can compare the locked add-back order bit for bit instead of through the
BF16 pack and the norm.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Int32, Int64

from b12x._lib.intrinsics import shared_ptr_to_u32, weight_stream_policy
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.ergo_tp_ref import EXPERTS, TOPK, WIDTH, ErgoTpCombineRef
from b12x.integration.cuteafd.pointwise import _view


class _RankSumOracle(ErgoTpCombineRef):
    @cute.jit
    def __call__(self, rank_regions: cute.Pointer, ids: cute.Pointer, staging: cute.Pointer,
                 sums: cute.Pointer, ranks: Int32, region_rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0):
            self.oracle(_view(rank_regions), _view(ids), staging, sums, ranks, self._storage()).launch(
                grid=(region_rows, self.topk, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def oracle(self, regions, ids, staging_ptr: cute.Pointer, sums_ptr: cute.Pointer, ranks: Int32,
               Storage: cutlass.Constexpr):
        region, route, _ = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        ptrs = storage.ptrs.get_tensor(cute.make_layout((16,)))
        if thread < ranks and thread < Int32(16):
            ptrs[thread] = Int64(regions[Int64(thread)])
        cute.arch.sync_threads()
        pair = Int64(region) * Int64(self.topk) + Int64(route)
        expert = Int64(ids[pair])
        if expert >= Int64(0) and expert < Int64(EXPERTS):
            staging_route = Int64(staging_ptr.toint()) + expert * Int64(ranks) * Int64(self.width * 2)
            self.route_sum(shared_ptr_to_u32(storage.vals.data_ptr()), ptrs, regions, ranks,
                           pair * Int64(self.stride), staging_route, thread,
                           weight_stream_policy(Int32(0)),
                           Int64(sums_ptr.toint()) + pair * Int64(self.width * 4), True)


def compile_rank_sum_oracle_aot(*, format, reference=True):
    oracle = _RankSumOracle(WIDTH, TOPK, format, reference)
    return compile_program(oracle, name=f"test_ergo_tp_rank_sum_{format}" + ("_ref" if reference else ""),
        operands=(Operand("rank_regions", torch.int64, "[ranks]", align=8),
                  Operand("ids", torch.uint32, f"[region_rows,{TOPK}]", align=4),
                  Operand("staging", torch.bfloat16, f"[{EXPERTS},ranks,{WIDTH}]"),
                  Operand("sums", torch.float32, f"[region_rows,{TOPK},{WIDTH}]", "out")),
        scalars=(Scalar("ranks"), Scalar("region_rows")),
        key=(format, reference), geometry=dict(format=format, reference=reference))
