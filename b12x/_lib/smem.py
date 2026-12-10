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
    buffer. ``barriers`` and ``data`` are iterables of ``(name, start, stop)`` byte ranges.
    """
    barriers, data = tuple(barriers), tuple(data)
    for name, start, stop in barriers:
        if start % 8 != 0 or stop <= start or (stop - start) % 8 != 0:
            raise AssertionError(f"{owner}: mbarriers {name} [{start}, {stop}) not 8-byte words")
        if start < 0 or (total is not None and stop > total):
            raise AssertionError(f"{owner}: mbarriers {name} [{start}, {stop}) outside [0, {total})")
        for data_name, data_start, data_stop in data:
            if data_start < stop and start < data_stop:
                raise AssertionError(
                    f"{owner}: {data_name} [{data_start}, {data_stop}) overlaps "
                    f"mbarriers {name} [{start}, {stop})"
                )
    for data_name, data_start, data_stop in data:
        if data_start < 0 or (total is not None and data_stop > total):
            raise AssertionError(f"{owner}: {data_name} [{data_start}, {data_stop}) outside [0, {total})")


__all__ = [
    "check_mbarriers_clear_of_data",
    "make_smem_memrange_alias",
    "make_tma_aligned_payload_storage",
]
