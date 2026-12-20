"""Private Ergo TP1 full-history BMS qualification, outside serving discovery.

The post must write K8 directly for mixed pages. Both sealer entry points
consume only the mean-subtracted planes, packed as [K | V] or [V] per row.
"""
from functools import partial

from ._common import AotProgram
from .gqa_bms_seal import compile_gqa_bms_seal_aot, compile_gqa_bms_seal_from_launch_rows_aot

_FORMATS = ("i4m", "i8:i4m")


def _name(kv_cache: str, from_launch_rows: bool) -> str:
    if kv_cache not in _FORMATS or type(from_launch_rows) is not bool:
        raise ValueError("Ergo TP1 full sealer requires i4m or i8:i4m and a boolean source selector")
    stem = "ergo_bms_seal_from" if from_launch_rows else "ergo_bms_seal"
    return f"{stem}_kv_{kv_cache.replace(':', '_')}"


def compile_ergo_bms_seal_aot(*, kv_cache: str, from_launch_rows: bool) -> AotProgram:
    """Build one fixed D128 full-layer program. Page count and source stride stay dynamic."""
    name = _name(kv_cache, from_launch_rows)
    compiler = compile_gqa_bms_seal_from_launch_rows_aot if from_launch_rows else compile_gqa_bms_seal_aot
    return compiler(kv_heads=8, head_dim=128, kv_format=kv_cache, name=name)


def ergo_bms_seal_programs() -> dict:
    """Return only the two unrotated v1 page layouts and their two source modes."""
    return {
        _name(fmt, rows): partial(compile_ergo_bms_seal_aot, kv_cache=fmt, from_launch_rows=rows)
        for fmt in _FORMATS
        for rows in (False, True)
    }
