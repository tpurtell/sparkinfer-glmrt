"""Runtime device-scalar live-row bounds for zero-waste bucketed CUDA graphs.

Every bucketed decode/verify step uploads a tiny 16-byte aligned header once per
step on the rank's stream before graph launch::

    struct DecodeStepHeader {
        uint32_t live_rows;     // offset 0: exact active rows in 0..=bucket_rows
        uint32_t bucket_rows;   // offset 4: captured graph bucket capacity
        uint32_t flags;         // offset 8: reserved step flags
        uint32_t reserved;      // offset 12
    };

Kernels compiled with ``live_rows_ptr`` accept a trailing pointer operand
pointing to offset 0 of ``DecodeStepHeader`` (or any aligned ``uint32_t`` /
``int32_t`` scalar; null falls back to scalar ``rows``). When
``live_rows_ptr`` is ``None`` (the default), every check folds away at compile
time with zero IR/PTX/SASS diff.

Design invariants:
- ``live_rows_ptr`` is a runtime pointer argument; live request quantities NEVER
  enter kernel compile or cache keys.
- Reads use coherent ``ld.global.u32`` (NOT ``ld.global.nc``) so both stream-
  ordered ``cudaMemcpyAsync`` host updates and future GPU-side header updates
  are strictly coherent at one uniform scalar load per CTA.
- ``live_rows`` may ONLY bound early exit, M-tile skipping, sequential loop trip
  counts, and masked stores — NEVER K-reduction order or split-K partitioning —
  preserving strict ``spec == decode`` bitwise invariance across every bucket.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op

__all__ = ["exit_thread", "ld_global_u32_coherent", "load_live_rows"]


@dsl_user_op
def exit_thread(*, loc=None, ip=None):
    """Terminate a thread immediately after a CTA-uniform ``row >= live_rows`` check."""
    llvm.inline_asm(
        None,
        [],
        "exit;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_u32_coherent(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Coherent global 32-bit scalar load (L1/L2 broadcast, never non-coherent .nc)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def load_live_rows(rows: Int32, live_rows_ptr: cute.Pointer | None) -> Int32:
    """Resolve ``min(max(*live_rows_ptr, 0), rows)`` as a warp-uniform ``Int32``.

    When ``live_rows_ptr`` is ``None`` (compile-time), folds away completely.
    When ``live_rows_ptr`` is null (0 at runtime), returns ``rows`` unchanged so
    one compiled kernel also handles exact-row or diagnostic callers cleanly.
    """
    if cutlass.const_expr(live_rows_ptr is None):
        return rows
    addr = Int64(live_rows_ptr.toint())
    live = rows
    if addr != Int64(0):
        v = Int32(ld_global_u32_coherent(addr))
        if v < Int32(0):
            live = Int32(0)
        elif v < rows:
            live = v
    return cute.arch.make_warp_uniform(live)
