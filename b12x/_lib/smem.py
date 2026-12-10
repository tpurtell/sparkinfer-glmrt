"""Shared-memory helpers for the CUTLASS DSL 4.6 contract."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute


def make_smem_memrange_alias(dtype, num_elems: int, ptr):
    """Return a typed, non-owning view over an existing shared-memory range.

    CUTLASS DSL 4.6 does not expose a public constructor for this alias form.
    Keep the one required private API touchpoint here so payload carving can be
    audited and updated without duplicating version-sensitive construction in
    individual kernels. Allocation and byte offsets remain owned by the caller.
    """
    return cute.struct._MemRangeData(dtype, num_elems, ptr)


def make_tma_aligned_payload_storage(*, payload_bytes: int, num_stages: int):
    """Build the canonical two-barrier-array TMA shared-memory struct.

    Returning the real CUTLASS type keeps its alignment and tail-padding rules
    authoritative for both launch accounting and the kernel allocation.
    """
    if payload_bytes <= 0:
        raise ValueError(f"payload_bytes must be positive, got {payload_bytes}")
    if num_stages <= 0:
        raise ValueError(f"num_stages must be positive, got {num_stages}")

    class SharedStorage:
        pass

    mbar_struct = cute.struct.MemRange[cutlass.Int64, 2 * int(num_stages)]
    SharedStorage.__annotations__ = {
        "mbar_ptr_K": mbar_struct,
        "mbar_ptr_V": mbar_struct,
        "payload": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, int(payload_bytes)],
            1024,
        ],
    }
    return cute.struct(SharedStorage)


def check_mbarriers_clear_of_data(owner: str, barriers, data, *, total: int | None = None) -> None:
    """Fail when a data byte range of one shared-memory buffer overlaps its mbarriers.

    An mbarrier's memory must never be reused as plain data without ``mbarrier.inval``: when
    the context is switched out mid-kernel (another process time-slicing the GPU), the restored
    barrier state overwrites whatever was stored there (CuteAFD #492, ERNIE Quad prefill).
    Kernels that carve barriers out of a raw byte buffer at computed offsets call this at
    layout time with every range they write as data, including staging that reuses a dead
    buffer. ``barriers`` and ``data`` are iterables of ``(name, start, stop)`` byte ranges, in
    any order (no ordering is assumed). Endpoints must be ``int`` with ``0 <= start <= stop``.
    Barrier ranges must be non-empty, 8-byte aligned and must not overlap each other. Data
    ranges may be empty (``start == stop``, a no-op for conditionally staged buffers) and may
    overlap each other, since staging reuses dead buffers.
    """
    barriers = tuple(_checked_ranges(owner, "mbarriers", barriers, allow_empty=False))
    data = tuple(_checked_ranges(owner, "data", data, allow_empty=True))
    for name, start, stop in barriers:
        if start % 8 != 0 or (stop - start) % 8 != 0:
            raise AssertionError(f"{owner}: mbarriers {name} [{start}, {stop}) not 8-byte words")
        if total is not None and stop > total:
            raise AssertionError(f"{owner}: mbarriers {name} [{start}, {stop}) outside [0, {total})")
        for data_name, data_start, data_stop in data:
            if data_start < stop and start < data_stop:
                raise AssertionError(
                    f"{owner}: {data_name} [{data_start}, {data_stop}) overlaps "
                    f"mbarriers {name} [{start}, {stop})"
                )
    for index, (name, start, stop) in enumerate(barriers):
        for other_name, other_start, other_stop in barriers[index + 1:]:
            if other_start < stop and start < other_stop:
                raise AssertionError(
                    f"{owner}: mbarriers {name} [{start}, {stop}) overlap "
                    f"mbarriers {other_name} [{other_start}, {other_stop})"
                )
    for data_name, data_start, data_stop in data:
        if total is not None and data_stop > total:
            raise AssertionError(f"{owner}: {data_name} [{data_start}, {data_stop}) outside [0, {total})")


def _checked_ranges(owner: str, kind: str, ranges, *, allow_empty: bool):
    """Validate ``(name, start, stop)`` byte ranges: int endpoints, 0 <= start <= stop."""
    checked = []
    for item in ranges:
        if not isinstance(item, tuple | list) or len(item) != 3:
            raise AssertionError(f"{owner}: {kind} range {item!r} is not (name, start, stop)")
        name, start, stop = item
        if not isinstance(name, str):
            raise AssertionError(f"{owner}: {kind} range name {name!r} is not a str")
        for value in (start, stop):
            if isinstance(value, bool) or not isinstance(value, int):
                raise AssertionError(f"{owner}: {kind} {name} endpoint {value!r} is not an int")
        if start < 0:
            raise AssertionError(f"{owner}: {kind} {name} [{start}, {stop}) has a negative offset")
        if stop < start:
            raise AssertionError(f"{owner}: {kind} {name} [{start}, {stop}) has start > stop")
        if stop == start and not allow_empty:
            raise AssertionError(f"{owner}: {kind} {name} [{start}, {stop}) is empty")
        checked.append((name, start, stop))
    return checked


__all__ = [
    "check_mbarriers_clear_of_data",
    "make_smem_memrange_alias",
    "make_tma_aligned_payload_storage",
]
