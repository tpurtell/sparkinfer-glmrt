"""AOT integration helpers for ``b12x._lib.live_rows``."""

from __future__ import annotations

from b12x._lib.live_rows import exit_thread, ld_global_u32_coherent, load_live_rows

__all__ = [
    "exit_thread",
    "ld_global_u32_coherent",
    "live_rows_operand",
    "load_live_rows",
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
