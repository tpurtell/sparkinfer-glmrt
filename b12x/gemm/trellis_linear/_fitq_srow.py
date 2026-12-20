"""Native dense FITQ row-scale loads from the aligned tail of the tile payload."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from b12x._lib.intrinsics import (
    f16x2_to_f32x2,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    u32_as_f32,
)


@cute.jit
def load_srow_pair(base: Int64, col: Int32, width: cutlass.Constexpr):
    if cutlass.const_expr(width == 4):
        a, b = ld_global_nc_v2_u32(base + col.to(Int64) * Int64(4))
        return u32_as_f32(a), u32_as_f32(b)
    return f16x2_to_f32x2(ld_global_nc_u32(base + col.to(Int64) * Int64(2)))


@cute.jit
def load_srow_one(base: Int64, col: Int32, width: cutlass.Constexpr):
    if cutlass.const_expr(width == 4):
        return u32_as_f32(ld_global_nc_u32(base + col.to(Int64) * Int64(4)))
    lo, hi = f16x2_to_f32x2(ld_global_nc_u32(base + (col & Int32(-2)).to(Int64) * Int64(2)))
    return cutlass.select_((col & Int32(1)) == Int32(0), lo, hi)


@cute.jit
def load_srow_quad(base: Int64, col: Int32, width: cutlass.Constexpr):
    if cutlass.const_expr(width == 4):
        a, b, c, d = ld_global_nc_v4_u32(base + col.to(Int64) * Int64(4))
        return u32_as_f32(a), u32_as_f32(b), u32_as_f32(c), u32_as_f32(d)
    ab, cd = ld_global_nc_v2_u32(base + col.to(Int64) * Int64(2))
    s0, s1 = f16x2_to_f32x2(ab)
    s2, s3 = f16x2_to_f32x2(cd)
    return s0, s1, s2, s3
