"""Absorbed score and value contributions from a staged 16-token MLA header."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32

from b12x._lib.intrinsics import ld_shared_f32, ld_shared_u32
from b12x.attention._shared.mla.bms import mla_bms_decode_pair
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo


@cute.jit
def _mean_pair(block: Int32, stride: cutlass.Constexpr, pair: Int32, scale: Float32):
    # The producer stores 16 header bytes in the padding after each K1 row.
    addr = block + (pair // Int32(16)) * Int32(stride) + Int32(stride - 16)
    word = ld_shared_u32(addr + (pair & Int32(12)))
    byte = word >> Uint32((pair & Int32(3)) * Int32(8))
    return mla_bms_decode_pair(byte, scale)


@cute.jit
def fold_scores(scores, query: Int32, records: Int32, scales: Int32, warp: Int32,
                lane: Int32, *, stride: cutlass.Constexpr, head_tiles: cutlass.Constexpr,
                pipelined: cutlass.Constexpr):
    block = warp
    head_offset = Int32(0)
    if cutlass.const_expr(pipelined):
        block = warp & Int32(1)
        head_offset = (warp >> Int32(1)) * Int32(8)
    scale = ld_shared_f32(scales + block * Int32(4))
    if scale != Float32(0):
        group = lane >> Int32(2)
        head = head_offset + (lane & Int32(3)) * Int32(2)
        for tile in cutlass.range_constexpr(head_tiles):
            a, b = Float32(0), Float32(0)
            q = query + (head + Int32(tile * 8)) * Int32(stride)
            for segment in cutlass.range_constexpr(32):
                pair = Int32(segment * 8) + group
                lo, hi = _mean_pair(records + block * Int32(16 * stride), stride, pair, scale)
                q0 = ld_shared_u32(q + pair * Int32(4))
                q1 = ld_shared_u32(q + Int32(stride) + pair * Int32(4))
                a += _bf16_lo(q0) * lo + _bf16_hi(q0) * hi
                b += _bf16_lo(q1) * lo + _bf16_hi(q1) * hi
            for step in cutlass.range_constexpr(3):
                a += Float32(cute.arch.shuffle_sync_bfly(a, offset=4 << step))
                b += Float32(cute.arch.shuffle_sync_bfly(b, offset=4 << step))
            for half in cutlass.range_constexpr(2):
                scores[tile * 4 + half * 2] += a
                scores[tile * 4 + half * 2 + 1] += b
    return scores


@cute.jit
def fold_values(acc, weights: Int32, records: Int32, scales: Int32,
                warp: Int32, lane: Int32, *, stride: cutlass.Constexpr,
                heads: cutlass.Constexpr, candidates: cutlass.Constexpr,
                math_warps: cutlass.Constexpr):
    # pv_bf16 has staged the exact BF16 weights consumed by its residual MMA.
    head = lane >> Int32(2)
    col_pair = lane & Int32(3)
    for block in cutlass.range_constexpr(candidates // 16):
        scale = ld_shared_f32(scales + Int32(4 * block))
        if scale != Float32(0):
            block_weights = weights + Int32(block * 16 * 2)
            mass = cute.make_rmem_tensor(heads // 8, Float32)
            for tile in cutlass.range_constexpr(heads // 8):
                row = block_weights + (head + Int32(tile * 8)) * Int32((candidates + 8) * 2)
                partial = Float32(0)
                for i in cutlass.range_constexpr(2):
                    pair = ld_shared_u32(row + col_pair * Int32(4) + Int32(i * 16))
                    partial += _bf16_lo(pair) + _bf16_hi(pair)
                for step in cutlass.range_constexpr(2):
                    partial += Float32(cute.arch.shuffle_sync_bfly(partial, offset=1 << step))
                mass[tile] = partial
            for slot in cutlass.range_constexpr(512 // (8 * math_warps)):
                pair = (Int32(slot * math_warps) + warp) * Int32(4) + col_pair
                lo, hi = _mean_pair(records + Int32(block * 16 * stride), stride, pair, scale)
                for tile in cutlass.range_constexpr(heads // 8):
                    base = slot * (heads // 4) + 2 * tile
                    acc[base] += mass[tile] * lo
                    acc[base + 1] += mass[tile] * hi
    return acc
