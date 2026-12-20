"""Validate a private Ergo reader launch before uploading any row metadata."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ReaderRow:
    position: int
    pages: tuple[int, ...]
    write_slot: int
    staging_slot: int


def validate_reader_plan(rows: tuple[ReaderRow, ...], *, pages: int, slots: int,
                         sealed: frozenset[int], restored: dict[int, tuple[int, int]],
                         prefill: bool) -> None:
    """Check layer-local rows against writer slots and prior physical ownership.

    restored maps a persistent staging slot to (physical page, valid prefix
    length). sealed includes pages sealed before this attention launch, even
    when their original BF16 rows also belong to the current prefill.
    """
    if type(prefill) is not bool or not rows or len(rows) > (2**31 - 1 if prefill else 64):
        raise ValueError("invalid exact-row launch")
    stride = len(rows[0].pages)
    if any(type(x) is not int or not 1 <= x < 2**31 for x in (pages, slots, stride)):
        raise ValueError("invalid pool or table geometry")

    def page_ok(page):
        return type(page) is int and 0 <= page < pages

    if not all(map(page_ok, sealed)):
        raise ValueError("invalid sealed page")
    owners = {}
    for slot, (page, valid) in restored.items():
        if (type(slot) is not int or not 0 <= slot < slots or not page_ok(page)
                or type(valid) is not int or not 0 < valid < 64 or page in owners):
            raise ValueError("invalid restored prefix")
        owners[page] = slot, valid
    active = dict(restored)
    packed = {}
    for index, row in enumerate(rows):
        if (len(row.pages) != stride or type(row.position) is not int
                or not 0 <= row.position < 64 * stride):
            raise ValueError("position outside per-row table")
        logical, offset = divmod(row.position, 64)
        used = row.pages[:logical+1]
        page = used[-1]
        if (not all(map(page_ok, used)) or len(set(used)) != len(used)
                or not sealed.issuperset(used[:-1])):
            raise ValueError("invalid or unsealed history")
        if type(row.write_slot) is not int or row.write_slot != 64 * page + offset:
            raise ValueError("writer and reader disagree on physical record")
        slot = row.staging_slot
        if type(slot) is not int or not -1 <= slot < slots:
            raise ValueError("invalid staging slot")
        if owners.get(page, (slot, 0)) != (slot, offset):
            raise ValueError("missing or overwritten open prefix")
        if slot == -1:
            if not prefill or packed.setdefault(page, index) != index - offset:
                raise ValueError("packed page requires contiguous prefill rows")
        else:
            if active.get(slot, (page, 0)) != (page, offset):
                raise ValueError("persistent slot aliases another page")
            active[slot] = page, offset + 1
        owners[page] = slot, offset + 1
    for page, (slot, count) in owners.items():
        if count < 64 and (slot == -1 or page in sealed):
            raise ValueError("partial page must retain an unsealed persistent slot")
