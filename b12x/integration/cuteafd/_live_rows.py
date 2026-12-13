"""AOT integration helpers for ``b12x._lib.live_rows``."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64, Uint32

from b12x._lib.intrinsics import u32_as_f32
from b12x._lib.live_rows import (exit_thread, issue_live_rows, ld_global_i32_held, ld_global_i64_held,
                                 ld_global_u16_held, ld_global_u32_coherent, load_live_rows, resolve_live_rows)

__all__ = [
    "exit_thread",
    "issue_live_rows",
    "ld_global_i32_held",
    "ld_global_i64_held",
    "ld_global_u32_coherent",
    "live_rows_operand",
    "load_row_held",
    "load_value_held",
    "load_live_rows",
    "resolve_live_rows",
    "with_live_rows",
]


def live_rows_operand():
    """Trailing AOT operand descriptor for ``const uint32_t* live_rows_ptr``."""
    import torch
    from ._common import Operand

    return Operand("live_rows_ptr", torch.int32, "[1]", align=4)


def with_live_rows(operands: tuple, enabled: bool) -> tuple:
    """Append ``live_rows_ptr`` to an AOT operand tuple iff ``enabled`` is True."""
    if not enabled:
        return operands
    return tuple(operands) + (live_rows_operand(),)


@cute.jit
def load_row_held(table: cute.Pointer, row: Int64) -> Int64:
    """``Int64(table[row])`` for a 32- or 64-bit integer table, through a volatile load
    (``ld_global_i32_held``) so it issues ahead of the live-row exit with the header."""
    width = table.dtype.width
    if cutlass.const_expr(width == 64):
        return ld_global_i64_held(Int64(table.toint()) + row * Int64(8))
    if cutlass.const_expr(width != 32):
        raise ValueError("load_row_held takes 32- or 64-bit integer tables")
    return Int64(ld_global_i32_held(Int64(table.toint()) + row * Int64(4)))


@cute.jit
def load_value_held(values: cute.Pointer, index: Int64) -> Float32:
    """``Float32(values[index])`` for an F32 or BF16 array, through a volatile load
    (``ld_global_i32_held``). For elementwise kernels, whose only use of the value is the
    store behind the live-row exit: a plain load would sink below that exit."""
    if cutlass.const_expr(values.dtype is cutlass.Float32):
        return u32_as_f32(Uint32(ld_global_i32_held(Int64(values.toint()) + index * Int64(4))))
    if cutlass.const_expr(values.dtype is not cutlass.BFloat16):
        raise ValueError("load_value_held takes F32 or BF16 arrays")
    return u32_as_f32(ld_global_u16_held(Int64(values.toint()) + index * Int64(2)) << Uint32(16))
