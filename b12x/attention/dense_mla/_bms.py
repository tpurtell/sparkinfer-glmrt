"""Absorbed score and value contributions from a staged 16-token MLA header."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32

from b12x._lib.intrinsics import (
    ld_shared_f32, ld_shared_u32, mma_m16n8k16_f32_bf16,
    pack_f32x2_to_bfloat2_rn, st_shared_f32,
)
from b12x.attention._shared.mla.bms import mla_bms_decode_pair
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo


@cute.jit
def _packed_mean_byte(block: Int32, stride: cutlass.Constexpr, pair: Int32):
    # The producer stores 16 header bytes in the padding after each K1 row.
    addr = block + (pair // Int32(16)) * Int32(stride) + Int32(stride - 16)
    word = ld_shared_u32(addr + (pair & Int32(12)))
    return word >> Uint32((pair & Int32(3)) * Int32(8))


@cute.jit
def _mean_mma_operand(records: Int32, stride: cutlass.Constexpr, pair: Int32,
                      scale: Float32, low_component):
    x, y = mla_bms_decode_pair(_packed_mean_byte(records, stride, pair), scale)
    hi = pack_f32x2_to_bfloat2_rn(x, y)
    # An FP16 scale times a signed nibble has at most 14 significant bits.
    # Both the high part and the residual are therefore exactly BF16.
    lo = pack_f32x2_to_bfloat2_rn(x - _bf16_lo(hi), y - _bf16_hi(hi))
    return lo if low_component else hi


@cute.jit
def fold_scores(scores, query: Int32, records: Int32, scales: Int32,
                scratch: Int32, warp: Int32, lane: Int32, *,
                stride: cutlass.Constexpr, heads: cutlass.Constexpr,
                candidates: cutlass.Constexpr, math_warps: cutlass.Constexpr,
                barrier_id: cutlass.Constexpr, pipelined: cutlass.Constexpr):
    blocks = candidates // 16
    active = Uint32(0)
    for block in cutlass.range_constexpr(blocks):
        active |= ld_shared_u32(scales + Int32(block * 4))
    if active != Uint32(0):
        group = lane >> Int32(2)
        thread = lane & Int32(3)
        # A is query[head, channel]. Columns 2b and 2b+1 of B carry
        # the exact high and low components of block b's decoded mean.
        block = (group >> Int32(1)) % Int32(blocks)
        mean = records + block * Int32(16 * stride)
        scale = ld_shared_f32(scales + block * Int32(4))
        low = (group & Int32(1)) != Int32(0)
        first_pair = warp * Int32(256 // math_warps) + thread
        q = query + group * Int32(stride) + first_pair * Int32(4)
        d0, d1, d2, d3 = Float32(0), Float32(0), Float32(0), Float32(0)
        for k in cutlass.range_constexpr(32 // math_warps):
            pair = first_pair + Int32(k * 8)
            b0 = _mean_mma_operand(mean, stride, pair, scale, low)
            b1 = _mean_mma_operand(mean, stride, pair + Int32(4), scale, low)
            q0 = ld_shared_u32(q + Int32(k * 32))
            q2 = ld_shared_u32(q + Int32(k * 32 + 16))
            q1, q3 = q0, q2
            if cutlass.const_expr(heads == 16):
                q1 = ld_shared_u32(q + Int32(8 * stride + k * 32))
                q3 = ld_shared_u32(q + Int32(8 * stride + k * 32 + 16))
            d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
                d0, d1, d2, d3, q0, q1, q2, q3, b0, b1)
        # Weights are written later in PV, after online softmax's group
        # barriers. Reuse their scratch for the cross-warp K reduction.
        if thread < Int32(blocks):
            partial = scratch + ((group * Int32(blocks) + thread) * Int32(math_warps)
                                 + warp) * Int32(4)
            st_shared_f32(partial, d0 + d1)
            if cutlass.const_expr(heads == 16):
                st_shared_f32(partial + Int32(8 * blocks * math_warps * 4), d2 + d3)
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=32 * math_warps)
        out_block = warp
        first_head = thread * Int32(2)
        if cutlass.const_expr(pipelined):
            out_block = warp & Int32(1)
            first_head += (warp >> Int32(1)) * Int32(8)
        if ld_shared_f32(scales + out_block * Int32(4)) != Float32(0):
            for tile in cutlass.range_constexpr(1 if pipelined else heads // 8):
                for h in cutlass.range_constexpr(2):
                    offset = ((first_head + Int32(tile * 8 + h)) * Int32(blocks)
                              + out_block) * Int32(math_warps * 4)
                    total = ld_shared_f32(scratch + offset)
                    for w in cutlass.range_constexpr(1, math_warps):
                        total += ld_shared_f32(scratch + offset + Int32(w * 4))
                    scores[tile * 4 + h] += total
                    scores[tile * 4 + 2 + h] += total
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
            # Each half-warp holds all 16 signed-nibble products. Reuse them
            # across the output channels instead of converting each nibble.
            signed = ((lane & Int32(15)) ^ Int32(8)) - Int32(8)
            table = Float32(signed) * scale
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
                packed = _packed_mean_byte(records + Int32(block * 16 * stride), stride, pair)
                lo = Float32(cute.arch.shuffle_sync(table, Int32(packed & Uint32(15))))
                hi = Float32(cute.arch.shuffle_sync(table, Int32((packed >> Uint32(4)) & Uint32(15))))
                for tile in cutlass.range_constexpr(heads // 8):
                    base = slot * (heads // 4) + 2 * tile
                    acc[base] += mass[tile] * lo
                    acc[base + 1] += mass[tile] * hi
    return acc
