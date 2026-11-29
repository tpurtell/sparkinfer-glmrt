"""ERNIE target HCA over native compressed C128 pages and the overlapping SWA.

The logical keys are all completed chunks followed by the chronological window
(including the current token). Both include token 127 at the first boundary.
The caller maps each row to a sequence's physical two-record compressed pages
and supplies the window slots, which may point into committed rings or private
prefill/verification storage in the same 584-byte-slot arena.

One CTA owns a (row, local head). Eight warps split its actual key range and
merge in shared memory in a fixed order; no global partials or request-sized
allocation. The sink contributes once to the denominator and natural-log LSE.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64, Uint8

from b12x._lib.intrinsics import div_rn_f32, fmax_f32
from b12x.attention.dsv4_compressor._cute import (
    MAIN_HEAD, MAIN_NOPE, PAYLOAD_BYTES, SCALE_BYTES, main_page_bytes,
)
from ._common import Operand, Scalar, compile_program

_SPLITS = 8
_CHUNK = 128
_WINDOW = 128
_PAGE_BYTES = main_page_bytes(_CHUNK)
_WINDOW_SLOT = PAYLOAD_BYTES + SCALE_BYTES


class _DenseHCA:
    def __init__(self, heads):
        self.heads = heads

    @cute.jit
    def __call__(self, q: cute.Pointer, positions: cute.Pointer, sequence_ids: cute.Pointer,
                 compressed_pages: cute.Pointer, compressed_cache: cute.Pointer,
                 swa_slots: cute.Pointer, swa_cache: cute.Pointer, sink: cute.Pointer,
                 out: cute.Pointer, lse: cute.Pointer, rows: Int32, table_stride: Int32,
                 stream: cuda.CUstream):
        self.kernel(q, positions, sequence_ids, compressed_pages, compressed_cache,
                    swa_slots, swa_cache, sink, out, lse, table_stride).launch(
            grid=(rows, self.heads, 1), block=(_SPLITS * 32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, q: cute.Pointer, positions: cute.Pointer, sequence_ids: cute.Pointer,
               compressed_pages: cute.Pointer, compressed_cache: cute.Pointer,
               swa_slots: cute.Pointer, swa_cache: cute.Pointer, sink: cute.Pointer,
               out: cute.Pointer, lse: cute.Pointer, table_stride: Int32):
        row, head, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        split = tid // 32
        allocator = cutlass_utils.SmemAllocator()
        sums = allocator.allocate_tensor(
            Float32, cute.make_layout((_SPLITS, MAIN_HEAD), stride=(MAIN_HEAD, 1)), 16)
        maxima = allocator.allocate_tensor(Float32, cute.make_layout((_SPLITS,)), 16)
        masses = allocator.allocate_tensor(Float32, cute.make_layout((_SPLITS,)), 16)

        length = positions[Int64(row)] + 1
        ncomp = length // _CHUNK
        total = ncomp + cutlass.min(length, Int32(_WINDOW))
        keys_per_split = cute.ceil_div(total, _SPLITS)
        start = split * keys_per_split
        stop = cutlass.min(total, start + keys_per_split)
        page_table_offset = Int64(sequence_ids[Int64(row)]) * Int64(table_stride)
        vector_index = Int64(row) * self.heads + Int64(head)
        query = cute.make_rmem_tensor((16,), Float32)
        value = cute.make_rmem_tensor((16,), Float32)
        acc = cute.make_rmem_tensor((16,), Float32)
        for i in cutlass.range_constexpr(16):
            query[i] = Float32(q[vector_index * MAIN_HEAD + lane + 32 * i])
            acc[i] = Float32(0)
        maximum = Float32(-float("inf"))
        mass = Float32(0)
        for key in range(start, stop):
            data_addr = Int64(0)
            scale_addr = Int64(0)
            if key < ncomp:
                page = Int64(compressed_pages[page_table_offset + Int64(key // 2)])
                slot = Int64(key % 2)
                page_addr = Int64(compressed_cache.toint()) + page * _PAGE_BYTES
                data_addr = page_addr + slot * PAYLOAD_BYTES
                scale_addr = page_addr + 2 * PAYLOAD_BYTES + slot * SCALE_BYTES
            else:
                slot = Int64(swa_slots[Int64(row) * _WINDOW + Int64(key - ncomp)])
                data_addr = Int64(swa_cache.toint()) + slot * _WINDOW_SLOT
                scale_addr = data_addr + PAYLOAD_BYTES
            fp8 = cute.make_ptr(Float8E4M3FN, data_addr, cute.AddressSpace.gmem, assumed_align=8)
            scales = cute.make_ptr(Uint8, scale_addr, cute.AddressSpace.gmem, assumed_align=8)
            rope = cute.make_ptr(BFloat16, data_addr + MAIN_NOPE,
                                 cute.AddressSpace.gmem, assumed_align=8)
            for group in cutlass.range_constexpr(7):
                scale = cute.math.exp2(Float32(scales[group]) - Float32(127), fastmath=True)
                for half in cutlass.range_constexpr(2):
                    idx = 2 * group + half
                    value[idx] = Float32(fp8[lane + idx * 32]) * scale
            for half in cutlass.range_constexpr(2):
                value[14 + half] = Float32(rope[lane + half * 32])
            dot = Float32(0)
            for i in cutlass.range_constexpr(16):
                dot = dot + query[i] * value[i]
            for shift in cutlass.range_constexpr(5):
                dot = dot + Float32(cute.arch.shuffle_sync_bfly(dot, offset=1 << shift))
            score = dot * Float32(MAIN_HEAD ** -0.5)
            new_max = fmax_f32(maximum, score)
            prev = cute.math.exp(maximum - new_max, fastmath=True)
            prob = cute.math.exp(score - new_max, fastmath=True)
            mass = mass * prev + prob
            for i in cutlass.range_constexpr(16):
                acc[i] = acc[i] * prev + value[i] * prob
            maximum = new_max
        if lane == 0:
            maxima[split] = maximum
            masses[split] = mass
        for i in cutlass.range_constexpr(16):
            sums[split, lane + 32 * i] = acc[i]
        cute.arch.sync_threads()

        # The sink is a single missing-value key with a trained logit.
        maximum = Float32(sink[head])
        for part in cutlass.range_constexpr(_SPLITS):
            maximum = fmax_f32(maximum, maxima[part])
        mass = cute.math.exp(Float32(sink[head]) - maximum, fastmath=True)
        low = Float32(0)
        high = Float32(0)
        for part in cutlass.range_constexpr(_SPLITS):
            weight = cute.math.exp(maxima[part] - maximum, fastmath=True)
            mass = mass + masses[part] * weight
            low = low + sums[part, tid] * weight
            high = high + sums[part, tid + _SPLITS * 32] * weight
        out[vector_index * MAIN_HEAD + tid] = BFloat16(div_rn_f32(low, mass))
        out[vector_index * MAIN_HEAD + tid + _SPLITS * 32] = BFloat16(div_rn_f32(high, mass))
        if tid == 0:
            lse[vector_index] = maximum + cute.math.log(mass, fastmath=True)


def compile_ernie55_hca_aot(*, heads: int = 64):
    """Compile target HCA for TP1 (64 local heads) or TP2 (32 local heads)."""
    if heads not in (32, 64):
        raise ValueError("ERNIE target HCA requires 32 or 64 local heads")
    return compile_program(
        _DenseHCA(heads), name=f"ernie55_hca_h{heads}",
        operands=(
            Operand("q", torch.bfloat16, f"[rows,{heads},512]"),
            Operand("positions", torch.int32, "[rows]"),
            Operand("sequence_ids", torch.int32, "[rows]"),
            Operand("compressed_pages", torch.int32, "[sequences,table_stride]"),
            Operand("compressed_cache", torch.uint8, f"[pages,{_PAGE_BYTES}]"),
            Operand("swa_slots", torch.int32, f"[rows,{_WINDOW}]"),
            Operand("swa_cache", torch.uint8, f"[slots,{_WINDOW_SLOT}]"),
            Operand("sink", torch.float32, f"[{heads}]"),
            Operand("out", torch.bfloat16, f"[rows,{heads},512]", "out"),
            Operand("lse", torch.float32, f"[rows,{heads}]", "out"),
        ),
        scalars=(Scalar("rows"), Scalar("table_stride")),
        geometry={"heads": heads, "compress_ratio": _CHUNK, "window": _WINDOW},
        key=(heads,), doc=__doc__)
