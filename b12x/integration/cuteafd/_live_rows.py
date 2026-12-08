"""AOT integration helpers for ``b12x._lib.live_rows``."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int64

from b12x._lib.live_rows import (exit_thread, issue_live_rows, ld_global_i32_held, ld_global_i64_held,
                                 ld_global_u32_coherent, load_live_rows, resolve_live_rows)

__all__ = [
    "exit_thread",
    "issue_live_rows",
    "ld_global_i32_held",
    "ld_global_i64_held",
    "ld_global_u32_coherent",
    "live_rows_operand",
    "load_row_held",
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
