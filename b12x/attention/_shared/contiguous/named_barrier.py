import enum

from b12x._lib.named_barrier import sync_named_barrier


class NamedBarrierFwd(enum.IntEnum):
    Epilogue = enum.auto()
    PFull = enum.auto()
    PEmpty = enum.auto()
    KVConvert = enum.auto()


__all__ = ["NamedBarrierFwd", "sync_named_barrier"]
