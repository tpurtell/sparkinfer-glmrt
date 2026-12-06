"""CUDA-free native Kimi EXLR8-v4 PMUL1x-F16 K1.5 serving contract.

This module is the single frozen ABI authority shared by Track A
(``sparkinfer-glmrt`` CuTe DSL kernels and AOT exports) and Track B
(``cuteafd`` FFI validators, workspace planners, and runtime launchers).

Design invariants:
- Pure Python only (zero ``torch``, ``cuda``, or ``cutlass`` imports).
- Uniform K1.5 (``1.5 bpw``, 48 B/tile, 86,016 B/unit) with ``pmul1x-f16``
  codebook (``c = FP16(0x1eee)`` folded in FP32) and ``situ4_25`` activation
  (``beta = 4.0``, ``linear_beta = 25.0``).
- Single-pass FC1 across all 28 K128 blocks (no ``fc1_splits`` global partial
  scratch). FC1 gate/up tiles stay in registers/CTA shared memory.
- Route-major ``intermediate`` (``[route, u_local, 128]`` FP16) scratch indexed
  by original route ordinal ``route = row * 16 + slot``, and opaque
  ``a16``-private ``fc2`` internal scratch (``routes * 3584 * 4`` bytes,
  nominal ABI shape ``[route, 3584]`` FP32; callers only allocate/pass it and
  never read ``fc2`` outside ``a16``—internally ``a16`` may use ``fc2[0]`` as a
  transient ``int32`` FC1 work-claim counter before FC2 writes sliced/block-major
  exact IEEE FP32 partials consumed privately by ``a16``'s reducer). Padded
  group lanes consume ``route_slots`` only.
- Single invariant decode route for ``rows in 1..=64`` (no live-row
  ``DecodeCompact`` / ``DecodeGrouped`` switch); callers chunk ``65..=128``
  into contiguous ``<= 64`` chunks via :func:`decode_chunks` onto the same
  retained decode workspace.
- Explicit role separation: ``Role.RTX`` (``"coordinator"``, SM120) emits
  exact ``float32`` token partials (whole and TP2); ``Role.SPARK``
  (``"spark"``, SM121) emits compact ``bfloat16`` replies. Compressed Spark
  replies are unsupported and rejected fail-closed.
- Zero namespace collision with legacy GLM ``exlr8_*`` / ``exlr8_glmf_*``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

ABI_VERSION = 1
FAMILY = "kimi_k3"
CODEC = "pmul1x-f16"
WIDTH = "k1p5"
ACTIVATION = "situ4_25"
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0

HIDDEN = 3584
INTERMEDIATE = 3072
UNITS = 24
TOP_K = 16
EXPERTS = 896
EXPERT_DOMAIN = 1024
GROUP_THREADS = 256
INGRESS_WARPS = 8
K_BLOCKS = 28
FC1_PASSES = 1

INPUT_FORMAT = "fp8_k32"
INPUT_ROW_BYTES = HIDDEN + HIDDEN // 32  # 3696 (3584 E4M3 + 112 UE8M0)
TILE_BYTES = 48
TILES_PER_UNIT = (HIDDEN * 128) // 256  # 1792
UNIT_BYTES = TILES_PER_UNIT * TILE_BYTES  # 86016

PMUL_SCALE_F16_BITS = 0x1EEE
PMUL_SCALE = 0.00676727294921875  # exact binary16 0x1eee
PMUL_MUL_A = 0x13755EC1
PMUL_MUL_B = 0xF8D9B559
PMUL_TABLE_SHA256 = "1371509153e88d27e56616f2aadff81a2c3e3c5043f8fd1829606198cc9cd9a8"

DECODE_MAX_ROWS = 64
DECODE_CHUNK_MAX_ROWS = 128
CTAS_PER_SM = 4
PROGRAM_PREFIX = "kimi_pmul1x_k1p5_"

# Pointer table [E, U, 3, 3] projection and component indices.
PROJ_GATE = 0
PROJ_UP = 1
PROJ_DOWN = 2
COMP_PAYLOAD = 0
COMP_CHANNEL = 1
COMP_BLOCK = 2


class Role(str, Enum):
    RTX = "coordinator"
    SPARK = "spark"


class Schedule(str, Enum):
    DECODE = "decode"
    PREFILL = "prefill"
    SEGMENTS = "segments"


class Stage(str, Enum):
    GROUP = "group"
    A16 = "a16"


@dataclass(frozen=True)
class OperandSpec:
    """Typed device pointer specification (pure Python; matches ``_common.Operand``)."""

    name: str
    dtype: str
    shape: str
    role: str = "in"
    align: int = 16
    note: str = ""


@dataclass(frozen=True)
class ScalarSpec:
    """Typed scalar launch argument (pure Python; matches ``_common.Scalar``)."""

    name: str
    ctype: str = "int32"
    note: str = ""


# (max_rows, group_rows, max_groups).
# Exact worst-case groups for (R=max_rows*16, E=896, g=group_rows) is
#   E + (R - E) // g  (decode64: 904, prefill4096: 1906, segments8192: 2930);
# conservative bound E + R // g is (decode64: 960, prefill4096: 1920, segments8192: 2944).
# Decode allocates 1024 (>= 960 and matching R2 CONTRACT.md >= 1024).
_CAPACITIES = {
    Schedule.DECODE: (64, 16, 1024),
    Schedule.PREFILL: (4096, 64, 1920),
    Schedule.SEGMENTS: (8192, 64, 2944),
}


def worst_case_groups(max_rows: int, group_rows: int) -> int:
    """Exact maximum group count over all valid routing tables for E=896, K=16."""
    routes = max_rows * TOP_K
    active = min(EXPERTS, routes)
    return active + (routes - active) // group_rows


def conservative_groups(max_rows: int, group_rows: int) -> int:
    """Conservative upper bound E + floor((max_rows * K) / group_rows)."""
    return EXPERTS + (max_rows * TOP_K) // group_rows


def output_row_bytes(role: Role | str) -> int:
    """Byte stride of one output row for ``role``."""
    role = Role(role)
    return HIDDEN * (4 if role is Role.RTX else 2)


def decode_chunks(rows: int) -> tuple[tuple[int, int], ...]:
    """Canonical contiguous ``<= 64`` decode chunks covering ``0..=128`` live rows.

    Rows ``1..=64`` execute in one launch of the single invariant decode route.
    Rows ``65..=128`` split into contiguous chunks ``(0, 64)`` and ``(64, rows - 64)``
    on the same retained decode workspace, writing contiguous per-row output slices.
    """
    if type(rows) is not int or not 0 <= rows <= DECODE_CHUNK_MAX_ROWS:
        raise ValueError(f"decode rows must be an int in 0..{DECODE_CHUNK_MAX_ROWS}, got {rows!r}")
    if rows == 0:
        return ()
    if rows <= DECODE_MAX_ROWS:
        return ((0, rows),)
    return ((0, DECODE_MAX_ROWS), (DECODE_MAX_ROWS, rows - DECODE_MAX_ROWS))


def geometry(role: Role | str, schedule: Schedule | str) -> dict[str, object]:
    """Return the immutable checked geometry manifest for ``(role, schedule)``."""
    role, schedule = Role(role), Schedule(schedule)
    rows, lanes, groups = _CAPACITIES[schedule]
    assert HIDDEN % 128 == 0 and INTERMEDIATE == UNITS * 128
    assert INPUT_ROW_BYTES == HIDDEN + HIDDEN // 32
    assert UNIT_BYTES == (HIDDEN * 128 // 256) * TILE_BYTES
    assert groups >= conservative_groups(rows, lanes) >= worst_case_groups(rows, lanes)
    assert rows * TOP_K <= 2**31 - 1 and groups * lanes <= 2**31 - 1
    assert max(scratch_bytes(schedule, UNITS).values()) <= 2**63 - 1
    return dict(
        abi_version=ABI_VERSION,
        family=FAMILY,
        codec=CODEC,
        width=WIDTH,
        activation=ACTIVATION,
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        units=UNITS,
        top_k=TOP_K,
        experts=EXPERTS,
        k_blocks=K_BLOCKS,
        fc1_passes=FC1_PASSES,
        input_format=INPUT_FORMAT,
        input_row_bytes=INPUT_ROW_BYTES,
        role=role.value,
        partial_dtype="float32" if role is Role.RTX else "bfloat16",
        sm=120 if role is Role.RTX else 121,
        schedule=schedule.value,
        max_rows=rows,
        max_groups=groups,
        group_rows=lanes,
        row_addresses=schedule is Schedule.SEGMENTS,
        tile_bytes=TILE_BYTES,
        unit_bytes=UNIT_BYTES,
        ctas_per_sm=CTAS_PER_SM,
    )


def programs(role: Role | str, schedule: Schedule | str) -> tuple[str, str]:
    """Return ``(group_program_name, a16_program_name)`` for ``(role, schedule)``."""
    g = geometry(role, schedule)
    stem = f"{PROGRAM_PREFIX}{g['role']}_{g['schedule']}"
    return stem + "_group", stem + "_a16"


def operands(schedule: Schedule | str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Flat device pointer names in launch order. All tables are owned by the caller."""
    segments = Schedule(schedule) is Schedule.SEGMENTS
    return (
        ("ids", "input_rows" if segments else "x", "signs_in", "group_expert",
         "route_slots", "group_count", "activation"),
        ("activation", "pointers", "group_expert", "route_slots", "group_count",
         "unit_count", "unit_map", "route_weights", "intermediate", "fc2",
         "signs_out", "output_rows" if segments else "output"),
    )


def operand_specs(
    role: Role | str, schedule: Schedule | str
) -> tuple[tuple[OperandSpec, ...], tuple[OperandSpec, ...]]:
    """Full typed pointer specifications ``(group_operands, a16_operands)``."""
    role, schedule = Role(role), Schedule(schedule)
    rows, lanes, groups = _CAPACITIES[schedule]
    routes = rows * TOP_K
    segments = schedule is Schedule.SEGMENTS
    partial_dtype = "float32" if role is Role.RTX else "bfloat16"

    x_op = (
        OperandSpec(
            "input_rows", "int64", "[rows]", "in", 16,
            f"per-row 64-bit device addresses of {INPUT_ROW_BYTES}-byte FP8 K32 inputs",
        )
        if segments
        else OperandSpec(
            "x", "uint8", f"[rows,{INPUT_ROW_BYTES}]", "in", 16,
            "E4M3 bytes then UE8M0 per-32 scales per row",
        )
    )
    group_ops = (
        OperandSpec("ids", "int32", f"[rows,{TOP_K}]", "in", 16),
        x_op,
        OperandSpec("signs_in", "int8", f"[{HIDDEN}]", "in", 4),
        OperandSpec("group_expert", "int32", f"[{groups}]", "out", 16),
        OperandSpec("route_slots", "int32", f"[{groups},{lanes}]", "out", 16),
        OperandSpec("group_count", "int32", "[1]", "out", 16),
        OperandSpec("activation", "float16", f"[rows,{HIDDEN}]", "out", 16),
    )

    out_op = (
        OperandSpec(
            "output_rows", "int64", "[rows]", "out", 16,
            f"per-row 64-bit device addresses of {HIDDEN}-{partial_dtype} outputs",
        )
        if segments
        else OperandSpec("output", partial_dtype, f"[rows,{HIDDEN}]", "out", 16)
    )
    a16_ops = (
        OperandSpec("activation", "float16", f"[rows,{HIDDEN}]", "in", 16),
        OperandSpec(
            "pointers", "int64", f"[{EXPERTS},{UNITS},3,3]", "in", 16,
            "[expert,unit,proj(0=gate,1=up,2=down),comp(0=payload,1=channel,2=block)]",
        ),
        OperandSpec("group_expert", "int32", f"[{groups}]", "in", 16),
        OperandSpec("route_slots", "int32", f"[{groups},{lanes}]", "in", 16),
        OperandSpec("group_count", "int32", "[1]", "in", 16),
        OperandSpec("unit_count", "int32", f"[{EXPERTS}]", "in", 16),
        OperandSpec("unit_map", "int32", f"[{EXPERTS},{UNITS}]", "in", 16),
        OperandSpec("route_weights", "float32", f"[rows,{TOP_K}]", "in", 16),
        OperandSpec(
            "intermediate", "float16", f"[{routes},{UNITS},128]", "scratch", 16,
            "route-major [route,u_local,128]; rank allocates routes*unit_limit*128*2 bytes",
        ),
        OperandSpec(
            "fc2", "float32", f"[{routes},{HIDDEN}]", "scratch", 16,
            "opaque a16-private scratch (routes*3584*4 B; callers never read outside a16; a16 may use fc2[0] as transient int32 FC1 work-claim counter before FC2 writes sliced/block-major exact IEEE F32 partials for a16 reducer)",
        ),
        OperandSpec("signs_out", "int8", f"[{HIDDEN}]", "in", 4),
        out_op,
    )
    assert tuple(o.name for o in group_ops) == operands(schedule)[0]
    assert tuple(o.name for o in a16_ops) == operands(schedule)[1]
    return group_ops, a16_ops


def scalars(schedule: Schedule | str | None = None) -> tuple[tuple[ScalarSpec, ...], tuple[ScalarSpec, ...]]:
    """Typed scalar launch arguments ``(group_scalars, a16_scalars)``."""
    if schedule is not None:
        Schedule(schedule)
    return (
        (
            ScalarSpec("rows", "int32", "live token row count in 0..max_rows"),
            ScalarSpec("cta_limit", "int32", "runtime sm_count * ctas_per_sm"),
        ),
        (
            ScalarSpec("rows", "int32", "live token row count in 0..max_rows"),
            ScalarSpec("cta_limit", "int32", "runtime sm_count * ctas_per_sm"),
            ScalarSpec("unit_limit", "int32", "rank owned unit stride in 1..24"),
            ScalarSpec("l2_bytes", "int32", "runtime cudaDevAttrL2CacheSize in bytes"),
        ),
    )


def scratch_bytes(schedule: Schedule | str, unit_limit: int) -> dict[str, int]:
    """Exact data extents per lane, excluding caller-owned input, output and static tables.

    ``intermediate`` indexes original route ordinals; ``fc2`` is opaque
    ``a16``-private internal scratch (``routes * 3584 * 4`` bytes, never read
    outside ``a16``: internally ``a16`` may use ``fc2[0]`` as a transient
    ``int32`` FC1 work-claim counter before FC2 writes sliced/block-major exact
    IEEE FP32 partials consumed privately by ``a16``'s reducer). Padded group
    lanes consume ``route_slots`` only. FC1 gate/up tiles live in CTA shared
    memory.
    """
    if type(unit_limit) is not int or not 1 <= unit_limit <= UNITS:
        raise ValueError(f"a mounted rank needs unit_limit in 1..{UNITS}")
    rows, lanes, groups = _CAPACITIES[Schedule(schedule)]
    routes = rows * TOP_K
    return dict(
        group_expert=groups * 4,
        route_slots=groups * lanes * 4,
        group_count=4,
        activation=rows * HIDDEN * 2,
        intermediate=routes * unit_limit * 128 * 2,
        fc2=routes * HIDDEN * 4,
    )


def a16_scratch_bytes(schedule: Schedule | str, unit_limit: int = UNITS) -> dict[str, int]:
    """Exact ``role='scratch'`` operand extents for the ``*_a16`` program."""
    full = scratch_bytes(schedule, unit_limit)
    return {"intermediate": full["intermediate"], "fc2": full["fc2"]}


def program_inventory(role: Role | str = "all") -> tuple[tuple[Role, Schedule], ...]:
    """Canonical ``(Role, Schedule)`` pairs exported for ``role`` (``all``, ``coordinator``, ``spark``)."""
    if role == "all":
        roles = (Role.RTX, Role.SPARK)
    else:
        roles = (Role(role),)
    schedules = (Schedule.DECODE, Schedule.PREFILL, Schedule.SEGMENTS)
    return tuple((r, s) for r in roles for s in schedules)


def parse_program_name(name: str) -> tuple[Role, Schedule, Stage]:
    """Fail-closed parser for Kimi PMUL1x K1.5 program names.

    Rejects legacy GLM ``exlr8_*`` names and any unknown role, schedule, or stage.
    """
    if type(name) is not str or not name.startswith(PROGRAM_PREFIX):
        raise ValueError(f"not a Kimi PMUL1x K1.5 program name: {name!r}")
    rest = name.removeprefix(PROGRAM_PREFIX)
    parts = rest.split("_")
    if len(parts) != 3:
        raise ValueError(f"malformed Kimi PMUL1x K1.5 program name: {name!r}")
    role_s, schedule_s, stage_s = parts
    try:
        role = Role(role_s)
        schedule = Schedule(schedule_s)
        stage = Stage(stage_s)
    except ValueError as exc:
        raise ValueError(f"unknown role/schedule/stage in program name {name!r}") from exc
    expected = programs(role, schedule)[0 if stage is Stage.GROUP else 1]
    if name != expected:
        raise ValueError(f"non-canonical program name {name!r} != {expected!r}")
    return role, schedule, stage


_FORBIDDEN_GEOMETRY_KEYS = frozenset(
    {"sms", "sm_count", "physical_sms", "l2_bytes", "reply_format", "fc1_splits", "split_k_blocks", "serving_variant"}
)


def _same_typed_scalar(actual: object, expected: object) -> bool:
    """Compare ``actual`` and ``expected`` requiring exact Python runtime type equality."""
    return type(actual) is type(expected) and actual == expected


def _exact_mapping_match(actual: object, expected: Mapping[str, object]) -> bool:
    """Verify ``actual`` is a mapping with identical string keys, exact value types, and values."""
    if not isinstance(actual, Mapping):
        return False
    keys = list(actual.keys())
    if len(keys) != len(expected) or any(type(k) is not str for k in keys):
        return False
    if set(keys) != set(expected.keys()):
        return False
    return all(_same_typed_scalar(actual[k], v) for k, v in expected.items())


def validate_manifest_entry(entry: Mapping[str, object]) -> tuple[Role, Schedule, Stage]:
    """Fail-closed validator for one exported Kimi PMUL1x K1.5 program entry.

    Expected keys: ``name``, ``capacity_rows``, ``geometry``, ``pointers``,
    ``scalars``, ``scratch_bytes_at_capacity``. Rejects ``card_plans``,
    device-specific SM/L2 keys in geometry, legacy GLM fields, role/dtype
    mismatches, JSON type drift (e.g. ``bool``/``float``/``int`` confusion),
    and any pointer/scalar/scratch drift.
    """
    if not isinstance(entry, Mapping):
        raise ValueError(f"manifest entry must be a mapping, got {type(entry).__name__}")
    name = entry.get("name")
    role, schedule, stage = parse_program_name(name)  # type: ignore[arg-type]
    if "card_plans" in entry and entry["card_plans"] is not None:
        raise ValueError(f"{name}: PMUL1x K1.5 requires one SM-count-independent plan")
    expected_geom = geometry(role, schedule)
    actual_geom = entry.get("geometry")
    if not isinstance(actual_geom, Mapping):
        raise ValueError(f"{name}: missing geometry mapping")
    if any(type(k) is not str for k in actual_geom.keys()):
        raise ValueError(f"{name}: geometry keys must be strings")
    forbidden = _FORBIDDEN_GEOMETRY_KEYS & set(actual_geom.keys())
    if forbidden:
        raise ValueError(f"{name}: forbidden geometry keys {sorted(forbidden)}")
    if not _exact_mapping_match(actual_geom, expected_geom):
        raise ValueError(f"{name}: geometry mismatch: got {dict(actual_geom)!r}, expected {expected_geom!r}")
    cap_rows = entry.get("capacity_rows")
    if not _same_typed_scalar(cap_rows, expected_geom["max_rows"]):
        raise ValueError(f"{name}: capacity_rows {cap_rows!r} != {expected_geom['max_rows']!r}")

    group_ops, a16_ops = operand_specs(role, schedule)
    expected_ops = group_ops if stage is Stage.GROUP else a16_ops
    actual_ptrs = entry.get("pointers")
    if type(actual_ptrs) not in (list, tuple) or len(actual_ptrs) != len(expected_ops):
        raise ValueError(f"{name}: expected {len(expected_ops)} pointer descriptors")
    for idx, (actual, expected) in enumerate(zip(actual_ptrs, expected_ops)):
        if isinstance(actual, Mapping):
            if any(type(k) is not str for k in actual.keys()):
                raise ValueError(f"{name}: malformed pointer descriptor at index {idx}")
            got = (actual.get("name"), actual.get("dtype"), actual.get("shape"), actual.get("role"))
        elif type(actual) in (list, tuple) and len(actual) == 4:
            got = tuple(actual)
        else:
            raise ValueError(f"{name}: malformed pointer descriptor at index {idx}")
        want = (expected.name, expected.dtype, expected.shape, expected.role)
        if any(type(v) is not str for v in got) or got != want:
            raise ValueError(f"{name}: pointer[{idx}] mismatch: got {got!r}, expected {want!r}")

    group_scalars, a16_scalars = scalars(schedule)
    expected_scalars = group_scalars if stage is Stage.GROUP else a16_scalars
    actual_scalars = entry.get("scalars")
    if type(actual_scalars) not in (list, tuple) or len(actual_scalars) != len(expected_scalars):
        raise ValueError(f"{name}: expected {len(expected_scalars)} scalar descriptors")
    for idx, (actual, expected) in enumerate(zip(actual_scalars, expected_scalars)):
        if isinstance(actual, Mapping):
            if any(type(k) is not str for k in actual.keys()):
                raise ValueError(f"{name}: malformed scalar descriptor at index {idx}")
            if "type" in actual and "ctype" in actual and (
                not _same_typed_scalar(actual["type"], actual["ctype"])
            ):
                raise ValueError(f"{name}: scalar[{idx}] conflicting type/ctype fields")
            scalar_type = actual["type"] if "type" in actual else actual.get("ctype")
            got = (actual.get("name"), scalar_type)
        elif type(actual) in (list, tuple) and len(actual) == 2:
            got = tuple(actual)
        else:
            raise ValueError(f"{name}: malformed scalar descriptor at index {idx}")
        want = (expected.name, expected.ctype)
        if any(type(v) is not str for v in got) or got != want:
            raise ValueError(f"{name}: scalar[{idx}] mismatch: got {got!r}, expected {want!r}")

    expected_scratch = {} if stage is Stage.GROUP else a16_scratch_bytes(schedule, UNITS)
    actual_scratch = entry.get("scratch_bytes_at_capacity")
    if not _exact_mapping_match(actual_scratch, expected_scratch):
        raise ValueError(f"{name}: scratch_bytes_at_capacity {actual_scratch!r} != {expected_scratch!r}")
    return role, schedule, stage
