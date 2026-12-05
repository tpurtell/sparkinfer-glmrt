"""Deterministic rank-unit topology and offline export inventory for Qwen4-MoE W8A8."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import struct

HIDDEN = 2048
GROUP = 128
EXPERTS = 256
UNITS_PER_EXPERT_MAX = 4
LAYERS = 41  # 40 target layers plus 1 MTP layer.

CAPACITIES = (64, 128, 4096)
ALL_WORLDS = (1, 2, 3, 4, 5, 6, 7, 8)
WIDE_SPARK_WORLDS = (5, 6, 7, 8)
REPRESENTATIVE_SHAPES = ((1, 4, 1024), (8192, 1, 171))


def rank_layer_layout(world: int, rank: int, layer: int) -> tuple[list[list[int]], list[int], int, int]:
    """Compute logical unit assignments and physical first-unit i16 offsets for one rank/layer."""
    if not (1 <= world <= 8 and 0 <= rank < world and 0 <= layer < LAYERS):
        raise ValueError("invalid Qwen4-MoE rank/layer")
    if world <= UNITS_PER_EXPERT_MAX:
        base, remainder = divmod(UNITS_PER_EXPERT_MAX, world)
        canonical = (rank - layer) % world if remainder else rank
        start = canonical * base + min(canonical, remainder)
        span = list(range(start, start + base + int(canonical < remainder)))
    logical_units: list[list[int]] = []
    first_unit: list[int] = []
    offset = 0
    units_per_expert = 0
    for expert in range(EXPERTS):
        units = (
            list(span)
            if world <= UNITS_PER_EXPERT_MAX
            else [
                u
                for u in range(UNITS_PER_EXPERT_MAX)
                if (UNITS_PER_EXPERT_MAX * expert + u + layer) % world == rank
            ]
        )
        if units:
            if units_per_expert and len(units) != units_per_expert:
                raise ValueError("inconsistent local unit width")
            units_per_expert = len(units)
        logical_units.append(units)
        first_unit.append(offset if units else -1)
        offset += len(units)
    return logical_units, first_unit, units_per_expert, offset


def rank_unit_fingerprint(
    world: int, rank: int, layer: int, logical_units: Sequence[Sequence[int]]
) -> str:
    """Compute the SHA-256 unit-map fingerprint matching the native loader."""
    identity = hashlib.sha256(b"cuteafd-tp-units-v1")
    identity.update(struct.pack("<6Q", layer, rank, world, GROUP, UNITS_PER_EXPERT_MAX, EXPERTS))
    for units in logical_units:
        identity.update(struct.pack(f"<{len(units) + 1}Q", len(units), *units))
    return identity.hexdigest()


def first_unit_digest(first_unit: Sequence[int]) -> str:
    """Compute the canonical little-endian i16[256] lookup digest."""
    return hashlib.sha256(struct.pack(f"<{EXPERTS}h", *first_unit)).hexdigest()


def rank_binding(world: int, rank: int, layer: int) -> dict[str, int | str]:
    """Build one attested rank/layer binding record for Qwen4-MoE W8A8."""
    logical_units, first_unit, units_per_expert, owned_units = rank_layer_layout(world, rank, layer)
    return {
        "world": world,
        "rank": rank,
        "layer": layer,
        "units_per_expert": units_per_expert,
        "owned_units": owned_units,
        "unit_map_fingerprint": rank_unit_fingerprint(world, rank, layer, logical_units),
        "first_unit_le_i16_sha256": first_unit_digest(first_unit),
    }


def topology_bindings(
    worlds: Sequence[int] = ALL_WORLDS, *, layers: Sequence[int] = tuple(range(LAYERS))
) -> dict[tuple[int, int], list[dict[str, int | str]]]:
    """Group all attested (world, rank, layer) bindings by (units_per_expert, owned_units)."""
    grouped: dict[tuple[int, int], list[dict[str, int | str]]] = {}
    for world in sorted(set(worlds)):
        for layer in layers:
            for rank in range(world):
                binding = rank_binding(world, rank, layer)
                key = (int(binding["units_per_expert"]), int(binding["owned_units"]))
                grouped.setdefault(key, []).append(binding)
    return dict(sorted(grouped.items()))


def program_inventory(
    *,
    capacities: Sequence[int] = CAPACITIES,
    worlds: Sequence[int] = ALL_WORLDS,
    include_representative: bool = True,
) -> list[dict[str, object]]:
    """Return ordered offline export specs (max_rows, units_per_expert, owned_units, bindings)."""
    selected_worlds = tuple(sorted(set(worlds)))
    grouped = topology_bindings(selected_worlds)
    all_grouped = grouped if selected_worlds == ALL_WORLDS else topology_bindings(ALL_WORLDS)
    specs: dict[tuple[int, int, int], list[dict[str, int | str]]] = {}
    for rows in sorted(set(capacities)):
        for (units, owned), bindings in grouped.items():
            specs[(int(rows), units, owned)] = bindings
    if include_representative and selected_worlds == ALL_WORLDS:
        for rows, units, owned in REPRESENTATIVE_SHAPES:
            if (units, owned) in all_grouped:
                specs.setdefault((rows, units, owned), all_grouped[(units, owned)])
    return [
        {
            "max_rows": rows,
            "units_per_expert": units,
            "owned_units": owned,
            "bindings": bindings,
        }
        for (rows, units, owned), bindings in sorted(specs.items())
    ]
