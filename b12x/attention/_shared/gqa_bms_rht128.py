"""Explicit RHT_128 composition primitives for BMS GQA.

For ``i4mr`` (BMS K + BMS V), both Q/K and V heads must be complete 128/256-dim
blocks and rotate with ``k_signs`` / ``v_signs``. For ``i8:i4mr`` (INT8 K +
BMS V), rotation is V-only: K stays unrotated INT8 (admitting asymmetric
``k_dim`` such as MiMo 192/128), Q is unrotated, ``k_signs`` is omitted, and
only V (128/256-dim) and attention output O rotate with ``v_signs``.

The physical record layout and sealer are unchanged: the writer must BF16-round
the rotated values once and use those same values for the open record and both
staging owners. The signs are immutable per-layer device tables, never compile
keys. An unrotated cache must never be opened as a rotated cache.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr

from .rht128 import (
    rht128_lane_multipliers, rht128_warp_forward, rht128_warp_inverse,
)

RHT_BMS_BASE_FORMAT = {"i4mr": "i4m", "i8:i4mr": "i8:i4m"}


def rotated_bms_rotates_k(fmt: str) -> bool:
    """Return True iff the rotated BMS format rotates Q and K (``i4mr`` only)."""
    if fmt not in RHT_BMS_BASE_FORMAT:
        raise ValueError(f"not an RHT_128 BMS GQA format: {fmt!r}")
    return fmt == "i4mr"


def rotated_bms_base_format(fmt: str, k_dim: int, v_dim: int) -> str:
    """Resolve a rotated format only at an explicitly RHT-aware entry point."""
    if fmt not in RHT_BMS_BASE_FORMAT:
        raise ValueError(f"not an RHT_128 BMS GQA format: {fmt!r}")
    if v_dim not in (128, 256):
        raise ValueError("RHT_128 GQA requires complete 128/256-wide V heads")
    if fmt == "i4mr" and k_dim not in (128, 256):
        raise ValueError("RHT_128 GQA i4mr requires complete 128/256-wide Q/K and V heads")
    return RHT_BMS_BASE_FORMAT[fmt]


@cute.jit
def rht_bms_head_strided32(vals: cute.Tensor, signs: Int64, lane: Int32,
                           head_dim: cutlass.Constexpr, inverse: cutlass.Constexpr = False):
    """One warp holds lane+32*j; process every complete 128-dim block."""
    if const_expr(head_dim not in (128, 256)):
        raise ValueError("RHT_128 GQA requires D128 or D256")
    for block in cutlass.range_constexpr(head_dim // 128):
        v = cute.make_rmem_tensor((4,), Float32)
        m = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            v[j] = vals[block * 4 + j]
        rht128_lane_multipliers(m, signs, Int32(block), lane, "strided32")
        if const_expr(inverse):
            rht128_warp_inverse(v, m, lane)
        else:
            rht128_warp_forward(v, m, lane)
        for j in cutlass.range_constexpr(4):
            vals[block * 4 + j] = v[j]


@cute.jit
def rht_bms_head_contig8(vals: cute.Tensor, signs: Int64, lane: Int32):
    """Transpose Qwen's 8*l+j register layout to two complete contig4 warps.

    Both halves of the original 256 head are in the same warp. Keep the
    shuffle sources full-warp-uniform in execution; the lane selects only
    after the shuffle, never masks off the partner lanes.
    """
    result = cute.make_rmem_tensor((8,), Float32)
    for block in cutlass.range_constexpr(2):
        v = cute.make_rmem_tensor((4,), Float32)
        m = cute.make_rmem_tensor((4,), Float32)
        src = lane // Int32(2) + Int32(16 * block)
        for j in cutlass.range_constexpr(4):
            lo = Float32(cute.arch.shuffle_sync(vals[j], src))
            hi = Float32(cute.arch.shuffle_sync(vals[j + 4], src))
            v[j] = lo
            if lane % Int32(2) == Int32(1):
                v[j] = hi
        rht128_lane_multipliers(m, signs, Int32(block), lane, "contig4")
        rht128_warp_forward(v, m, lane)
        for j in cutlass.range_constexpr(4):
            result[block * 4 + j] = v[j]
    for j in cutlass.range_constexpr(8):
        src = Int32(2) * (lane % Int32(16)) + Int32(j // 4)
        lo = Float32(cute.arch.shuffle_sync(result[j % 4], src))
        hi = Float32(cute.arch.shuffle_sync(result[4 + j % 4], src))
        vals[j] = lo
        if lane >= Int32(16):
            vals[j] = hi
