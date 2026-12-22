"""Native dense FITQ row-scale loads from the aligned tail of the tile payload."""
from __future__ import annotations

import cutlass.cute as cute
from cutlass import Int32, Int64

from b12x._lib.intrinsics import (
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    u32_as_f32,
)


@cute.jit
def load_srow_pair(base: Int64, col: Int32):
    a, b = ld_global_nc_v2_u32(base + col.to(Int64) * Int64(4))
    return u32_as_f32(a), u32_as_f32(b)


@cute.jit
def load_srow_one(base: Int64, col: Int32):
    return u32_as_f32(ld_global_nc_u32(base + col.to(Int64) * Int64(4)))


@cute.jit
def load_srow_quad(base: Int64, col: Int32):
    a, b, c, d = ld_global_nc_v4_u32(base + col.to(Int64) * Int64(4))
    return u32_as_f32(a), u32_as_f32(b), u32_as_f32(c), u32_as_f32(d)
