"""Staging gather for the reply-wire reference transform (CuteAFD RFC #573 §6).

The coordinator keeps every Spark rank's canonical BF16 directions in one pinned, mapped,
rank-major host table ``host[ranks][layers][256][width]`` (``layers`` = the Spark-served
suffix, indexed ``layer - first_served``). Before a unit's replies land, this program copies
the directions of the experts that unit routes to into its staging slot
``staging[256][ranks][width]`` (direct-indexed by expert, then rank), which
``ergo_tp_combine_*_ref`` reads.

Each CTA builds the unit's 256-bit active-expert mask in shared memory from ``ids``
(``[rows, topk]``; IDs >= 256, including the 0xFFFFFFFF mask, are ignored), lists the active
experts in ascending order, and then copies (expert, rank) rows, a coalesced 16 KiB row per
task, grid-striding over ``cta_limit`` CTAs. Rows of inactive experts are left untouched.
Host reads are plain ``ld.global`` (zero-copy mapped memory).
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import ld_global_v4_u32, shared_ptr_to_u32, st_global_v4_u32
from ._common import Operand, Scalar, compile_program
from .pointwise import _view

EXPERTS = 256
MAX_RANKS = 16
MAX_CTAS = 64


@dsl_user_op
def _atom_or_shared(address, value, *, loc=None, ip=None):
    llvm.inline_asm(None, [Int32(address).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
                    "red.shared.or.b32 [$0], $1;", "r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _popc(value, *, loc=None, ip=None):
    return Int32(llvm.inline_asm(T.i32(), [Uint32(value).ir_value(loc=loc, ip=ip)], "popc.b32 $0, $1;", "=r,r",
                                 has_side_effects=False, is_align_stack=False,
                                 asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


class ReplyRefGather:
    def __init__(self, width, topk, max_rows):
        if width <= 0 or width % 2048:
            raise ValueError("the staging gather copies whole 4 KiB-aligned BF16 rows (width % 2048 == 0)")
        if topk <= 0 or max_rows <= 0:
            raise ValueError("the staging gather needs positive topk and max_rows")
        self.width, self.topk, self.max_rows = width, topk, max_rows
        self.row_bytes = width * 2

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "mask": cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 8], 16],
            "active": cute.struct.Align[cute.struct.MemRange[cutlass.Int32, EXPERTS], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, host: cute.Pointer, ids: cute.Pointer, staging: cute.Pointer,
                 rows: Int32, ranks: Int32, layer: Int32, layers: Int32, cta_limit: Int32,
                 stream: cuda.CUstream):
        if (rows > Int32(0) and rows <= Int32(self.max_rows) and ranks > Int32(0)
                and ranks <= Int32(MAX_RANKS) and layer >= Int32(0) and layer < layers
                and cta_limit > Int32(0) and cta_limit <= Int32(MAX_CTAS)):
            self.kernel(host, _view(ids), staging, rows, ranks, layer, layers, self._storage()).launch(
                grid=(cta_limit, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, host_ptr: cute.Pointer, ids, staging_ptr: cute.Pointer, rows: Int32, ranks: Int32,
               layer: Int32, layers: Int32, Storage: cutlass.Constexpr):
        thread = Int32(cute.arch.thread_idx()[0])
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        mask = storage.mask.get_tensor(cute.make_layout((8,)))
        active = storage.active.get_tensor(cute.make_layout((EXPERTS,)))
        mask_smem = shared_ptr_to_u32(storage.mask.data_ptr())
        if thread < Int32(8):
            mask[thread] = Uint32(0)
        cute.arch.sync_threads()
        slot = thread
        while slot < rows * Int32(self.topk):
            expert = Uint32(ids[Int64(slot)])
            if expert < Uint32(EXPERTS):
                _atom_or_shared(mask_smem + Int32(expert >> Uint32(5)) * Int32(4),
                                Uint32(1) << (expert & Uint32(31)))
            slot += Int32(256)
        cute.arch.sync_threads()
        # Thread e (one per expert) places itself in the ascending active list.
        word, bit = thread >> Int32(5), Uint32(thread & Int32(31))
        count, before = Int32(0), Int32(0)
        for w in cutlass.range_constexpr(8):
            bits = Uint32(mask[w])
            count = count + _popc(bits)
            if Int32(w) < word:
                before = before + _popc(bits)
        mine = Uint32(mask[word])
        if ((mine >> bit) & Uint32(1)) != Uint32(0):
            active[before + _popc(mine & ((Uint32(1) << bit) - Uint32(1)))] = thread
        cute.arch.sync_threads()
        host = Int64(host_ptr.toint())
        staging = Int64(staging_ptr.toint())
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        while task < count * ranks:
            expert = Int64(active[task // ranks])
            rank = Int64(task % ranks)
            source = host + ((rank * Int64(layers) + Int64(layer)) * Int64(EXPERTS) + expert) * Int64(self.row_bytes)
            target = staging + (expert * Int64(ranks) + rank) * Int64(self.row_bytes)
            for k in cutlass.range_constexpr(self.row_bytes // (256 * 16)):
                at = Int64(k * 256 * 16) + Int64(thread) * Int64(16)
                w0, w1, w2, w3 = ld_global_v4_u32(source + at)
                st_global_v4_u32(target + at, w0, w1, w2, w3)
            task += step


def compile_reply_ref_gather_aot(*, width=8192, topk=8, max_rows=4096):
    """``reply_ref_gather``: host[ranks][layers][256][width] -> staging[256][ranks][width] (BF16)."""
    op = ReplyRefGather(width, topk, max_rows)
    return compile_program(op, name="reply_ref_gather",
        operands=(Operand("host", torch.bfloat16, f"[ranks,layers,{EXPERTS},{width}]",
                          note="pinned mapped host table (device-accessible address)"),
                  Operand("ids", torch.uint32, f"[rows,{topk}]", align=4),
                  Operand("staging", torch.bfloat16, f"[{EXPERTS},ranks,{width}]", "out")),
        scalars=tuple(Scalar(n) for n in ("rows", "ranks", "layer", "layers", "cta_limit")),
        key=(width, topk, max_rows),
        geometry=dict(width=width, topk=topk, experts=EXPERTS, max_rows=max_rows, max_ranks=MAX_RANKS,
                      max_ctas=MAX_CTAS, host_layout="rank_major", staging_layout="expert_rank"))
