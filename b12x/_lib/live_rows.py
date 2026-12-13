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
- A kernel whose first work is independent of the live count issues the header
  load with ``issue_live_rows`` at entry and resolves it with
  ``resolve_live_rows`` after its first data loads are in flight. The header
  round trip then overlaps those loads instead of preceding them
  (``load_live_rows`` = resolve(issue) at one point; #322 measured that
  serialized round trip at about 0.18 us per small decode kernel on SM120).
  Rows past the live count may then read their bucket rows, which the exact
  program at the same bucket reads too, but never store.
- ``live_rows`` may ONLY bound early exit, M-tile skipping, sequential loop trip
  counts, and masked stores — NEVER K-reduction order or split-K partitioning —
  preserving strict ``spec == decode`` bitwise invariance across every bucket.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op

__all__ = ["exit_thread", "issue_live_rows", "ld_global_i32_held", "ld_global_i64_held", "ld_global_u16_held",
           "ld_global_u32_coherent", "ld_global_u32_issued", "load_live_rows", "resolve_live_rows"]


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


@dsl_user_op
def ld_global_u32_issued(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """``ld_global_u32_coherent`` pinned at its program point (volatile asm), so the
    compiler neither sinks it to its first use nor merges it: the load issues where
    ``issue_live_rows`` sits and the scoreboard wait lands at ``resolve_live_rows``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def issue_live_rows(rows: Int32, live_rows_ptr: cute.Pointer | None) -> Int32:
    """Issue the header load and return the raw word, unconsumed; pass it to
    ``resolve_live_rows`` at the first use. ``None`` folds to ``rows``; a null
    pointer returns ``rows``."""
    if cutlass.const_expr(live_rows_ptr is None):
        return rows
    addr = Int64(live_rows_ptr.toint())
    raw = rows
    if addr != Int64(0):
        raw = Int32(ld_global_u32_issued(addr))
    return raw


@cute.jit
def resolve_live_rows(raw: Int32, rows: Int32) -> Int32:
    """``min(max(raw, 0), rows)`` as a warp-uniform ``Int32`` (``load_live_rows``'s
    clamp) for a word from ``issue_live_rows``. Launches have ``rows > 0``."""
    live = rows
    if raw < Int32(0):
        live = Int32(0)
    elif raw < rows:
        live = raw
    return cute.arch.make_warp_uniform(live)


@dsl_user_op
def ld_global_i32_held(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Volatile 32-bit global load for a row's first operand ahead of the live-row exit.
    ptxas sinks a plain load whose uses all follow the exit below that exit (and drops a
    shuffle of a CTA-uniform value), serializing it behind the header again; a volatile
    load must be performed where it is written, so it stays in flight with the header."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.volatile.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_i64_held(addr: Int64, *, loc=None, ip=None) -> Int64:
    """64-bit ``ld_global_i32_held``."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.volatile.global.s64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_u16_held(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Zero-extended 16-bit ``ld_global_i32_held``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.volatile.global.u16 $0, [$1];",
            "=r,l",
            has_side_effects=True,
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
