"""Trellis codebook registry shared by preparation, planning, and kernels.

A ``trellis_t256`` tile stores 256 tail-biting codes whose 16-bit decode
windows are interpreted by one codebook. The codebook is a model-level
setting; four are defined:

- ``mcg``: multiplicative congruential decode (multiplier ``0xCBAC1FED``)
  with a lop3 mask/or into two added fp16 halves.
- ``mul1``: multiplicative congruential decode (multiplier ``0x83DCD12D``)
  with byte-sum plus fp16 FMA reconstruction.
- ``sqg_e4m3``: XOR-Cheb-T12 bijection over the retained L16 history with a
  frozen E4M3 reconstruction staircase; defined for K2/K3/K4.
- ``sqg_fp16``: D3L descriptor decode to fp16; defined for uniform K5/K6.

``fitq`` routed tiers are identified by the checkpoint's FITQ 2.0 marker.
Their physical widths are properties of that marker, including for integer
rates. Use :func:`trellis_tile_u32` to determine native storage.

This module is torch-free. Kernel modules embed the ids as compile-time
constants, so the ids participate in kernel cache keys.
"""

from __future__ import annotations

from typing import NamedTuple

MCG = "mcg"
MUL1 = "mul1"
SQG_E4M3 = "sqg_e4m3"
SQG_FP16 = "sqg_fp16"

CODEBOOKS: tuple[str, ...] = (MCG, MUL1, SQG_E4M3, SQG_FP16)
FITQ = "fitq"
# EXL3 half-rate MUL1 uses 20 u32 words per tile.
MUL1_K2P5_BITS = 25
# Native width keys in increasing tile size. The EXL3 slot ABI uses these
# keys directly, scoped by codebook (in particular, K4 is not FITQ t4).
EXL3_WIDTHS = {
    MCG: (2, 3, 4, 5, 6),
    MUL1: (2, MUL1_K2P5_BITS, 3, 4, 5, 6),
}
# Mixed Trellis decode id of each FITQ width (the per-tier code).
FITQ_CODES: dict[int, str] = {4: "fitq_t4"}
FITQ_Q_WIDTHS = {
    2020: "fitq_fq2", 2030: "fitq_fq3",
}
# Stored bits per weight K of each Q code id (its tile holds 8 * K words).
FITQ_Q_STREAM_BITS: dict[int, int] = {2020: 2, 2030: 3}


class FitqA16Layout(NamedTuple):
    """A native coarse ring of ``256 / v`` steps (``step`` coarse bits each) followed by packed fine words."""
    code: str
    step: int
    window: int
    fine: int
    q3: bool
    scale: int
    delta: int
    centre2: int
    v: int = 4  # values per step: 4 for fq2 and up; 4, 8 or 16 for the codes below 2 bits (#1052)

    @property
    def words(self) -> int:
        return (256 // self.v) * self.step // 32 + 8 * self.fine


# Native Q markers keep their own keys through planning and addressing.
FITQ_A16_LAYOUTS = {
    10325: FitqA16Layout("fitq_q3k2p5", 10, 32, 0, True, 1, 0, 45),
    10235: FitqA16Layout("fitq_q2k3p5", 6, 24, 2, False, 1, 4, 42),
    10345: FitqA16Layout("fitq_q3k4p5", 10, 32, 2, True, 1, 4, 57),
    1035: FitqA16Layout("fitq_q3k5", 8, 32, 3, True, 4, 7, 229),
    10355: FitqA16Layout("fitq_q3k5p5", 6, 24, 4, True, 3, 4, 195),
}
# FITQ 2.0 codes below 2 bits (#1052; decoders in kernels/w4a16/fitq2_lowbit.py). Planar coarse rings, no fine
# words; ``q3`` selects nothing for them (their decode family lives in fitq2_lowbit), so it is False. Markers
# 20000 + 100K (FORMAT_2_DEV.md section 2 code ladder; the encoder #1051 and the CuteAFD loader #1061 use the same).
FITQ_LOW_LAYOUTS = {
    20050: FitqA16Layout("fitq_fq0p5", 8, 32, 0, False, 1, 0, 3, 16),
    20075: FitqA16Layout("fitq_fq0p75", 12, 32, 0, False, 1, 0, 2, 16),
    20100: FitqA16Layout("fitq_fq1", 8, 32, 0, False, 1, 0, 15, 8),
    20125: FitqA16Layout("fitq_fq1p25", 10, 32, 0, False, 1, 0, 30, 8),
    20150: FitqA16Layout("fitq_fq1p5", 12, 32, 0, False, 1, 0, 30, 8),
    20175: FitqA16Layout("fitq_fq1p75", 7, 32, 0, False, 1, 0, 30, 4),
}
FITQ_A16_LAYOUTS.update(FITQ_LOW_LAYOUTS)
FITQ_Q_WIDTHS.update({key: layout.code for key, layout in FITQ_A16_LAYOUTS.items()})
FITQ_CODES.update(FITQ_Q_WIDTHS)
# The K6 marker uses a six-bit stream with an interleaved fine plane.
FITQ_Q4K6_KEY = 1046
FITQ_CODES[FITQ_Q4K6_KEY] = "fitq_q4k6"
# Codes only the slot kernels run (fitq2_slots, class X): the flat, paired and three-tier programs refuse them by
# name.
FITQ_SLOT_ONLY_KEYS: dict[int, str] = {10355: "fq5p5"}
# Width keys that are code ids -> stored bits per weight K (such a key's tile holds 8 * K words).
FITQ_STREAM_BITS: dict[int, int] = {**FITQ_Q_STREAM_BITS, FITQ_Q4K6_KEY: 6}


def fitq_stored_width(key: int) -> int:
    """A FITQ tier key in stored-width form: code ids with a stream width (fq2, fq3, fq6) become that width; widths
    and the native A16 layout markers (fq2p5 ... and the codes below 2 bits) are already in it. Idempotent."""
    key = int(key)
    return FITQ_STREAM_BITS.get(key, key)
# u32 stream words per 16x16 tile of the width keys that are not bits per
# weight (16 * rate int16); every other key K holds 8 * K words.
_TILE_U32_BY_KEY: dict[int, int] = {
    MUL1_K2P5_BITS: 20, **{key: 8 * k for key, k in FITQ_STREAM_BITS.items()}}


_TILE_U32_BY_KEY.update({
    key: layout.words for key, layout in FITQ_A16_LAYOUTS.items()
})


def trellis_tile_u32(bits: int) -> int:
    """u32 words of one 16x16 ``trellis_t256`` tile of width key ``bits``."""
    bits = int(bits)
    return _TILE_U32_BY_KEY.get(bits, 8 * bits)


def trellis_tile_bytes(bits: int) -> int:
    """Bytes of one 16x16 ``trellis_t256`` tile of width key ``bits`` (80 for t2p5)."""
    return 4 * trellis_tile_u32(bits)

MCG_MULTIPLIER = 0xCBAC1FED
MUL1_MULTIPLIER = 0x83DCD12D
CODEBOOK_SENTINELS: dict[int, str] = {
    MCG_MULTIPLIER: MCG,
    MUL1_MULTIPLIER: MUL1,
}

def normalize_codebook(codebook: str | int) -> str:
    """Return the canonical codebook id for ``codebook``.

    Integers are checkpoint sentinels (the MCG or MUL1 multiplier); strings are
    matched case-insensitively against the canonical ids.
    """

    if isinstance(codebook, int):
        normalized = CODEBOOK_SENTINELS.get(int(codebook) & 0xFFFFFFFF)
        if normalized is None:
            raise ValueError(
                "unsupported trellis codebook sentinel "
                f"{int(codebook) & 0xFFFFFFFF:#010x}; expected MCG 0xcbac1fed "
                "or MUL1 0x83dcd12d"
            )
        return normalized
    text = str(codebook).strip().lower()
    if text in CODEBOOKS:
        return text
    raise ValueError(
        f"unsupported trellis codebook {codebook!r}; expected "
        "'mcg', 'mul1', 'sqg_e4m3', or 'sqg_fp16'"
    )


def normalize_mixed_codebook(codebook: str | int) -> str:
    """:func:`normalize_codebook`, plus the mixed-Trellis-only ``fitq``."""

    if isinstance(codebook, str) and codebook.strip().lower() == FITQ:
        return FITQ
    return normalize_codebook(codebook)


def validate_codebook_bits(codebook: str, bits: int) -> None:
    """Reject (codebook, bitrate) pairs the decoders do not define.

    The fused Trellis tile implementation has bounded K2--K6 storage. The SQG
    codebooks further narrow that range according to their construction.
    """

    if codebook == MCG and bits not in EXL3_WIDTHS[MCG]:
        raise ValueError("mcg is defined only for K2/K3/K4/K5/K6")
    if codebook == MUL1 and bits not in EXL3_WIDTHS[MUL1]:
        raise ValueError(
            "mul1 is defined only for K2/K3/K4/K5/K6 or half-rate K2.5 (key 25)"
        )
    if codebook == SQG_E4M3 and bits not in (2, 3, 4):
        raise ValueError("sqg_e4m3 is defined only for K2/K3/K4")
    if codebook == SQG_FP16 and bits not in (5, 6):
        raise ValueError("sqg_fp16 is defined only for uniform K5/K6")
    if codebook == FITQ and bits not in FITQ_CODES:
        raise ValueError(
            f"fitq routed experts require a FITQ 2.0 marker, got {bits}")


FITQ2_TILE_ORDER_INPUT_MAJOR = "input_major"
FITQ2_TILE_ORDER_N64_MAJOR = "n64_major"
FITQ2_TILE_ORDERS: tuple[str, ...] = (
    FITQ2_TILE_ORDER_INPUT_MAJOR,
    FITQ2_TILE_ORDER_N64_MAJOR,
)
FITQ2_N64_TILES_PER_GROUP = 4

FITQ2_ROUTED_LAYOUT_INPUT_MAJOR = "option_c_input_major"
FITQ2_ROUTED_LAYOUT_N64_MAJOR = "option_c_n64_major"
FITQ2_ROUTED_LAYOUTS: tuple[str, ...] = (
    FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
    FITQ2_ROUTED_LAYOUT_N64_MAJOR,
)

_FITQ2_TILE_ORDER_ALIASES: dict[str, str] = {
    FITQ2_TILE_ORDER_INPUT_MAJOR: FITQ2_TILE_ORDER_INPUT_MAJOR,
    FITQ2_ROUTED_LAYOUT_INPUT_MAJOR: FITQ2_TILE_ORDER_INPUT_MAJOR,
    FITQ2_TILE_ORDER_N64_MAJOR: FITQ2_TILE_ORDER_N64_MAJOR,
    FITQ2_ROUTED_LAYOUT_N64_MAJOR: FITQ2_TILE_ORDER_N64_MAJOR,
}


def normalize_fitq2_tile_order(
    tile_order: str | None = None,
    *,
    fitq_n64_major: bool | None = None,
) -> str:
    """Validate and canonicalize a FITQ 2.0 routed expert tile order.

    Accepts both short names (``"input_major"`` / ``"n64_major"``) and Option-C
    layout names (``"option_c_input_major"`` / ``"option_c_n64_major"``), as
    well as the boolean ``fitq_n64_major`` axis. If both ``tile_order`` and
    ``fitq_n64_major`` are provided and disagree, fails closed with ``ValueError``.
    """
    if fitq_n64_major is not None and not isinstance(fitq_n64_major, bool):
        raise ValueError(
            f"fitq_n64_major must be a bool or None, got {fitq_n64_major!r}"
        )
    if tile_order is None:
        if fitq_n64_major is True:
            return FITQ2_TILE_ORDER_N64_MAJOR
        return FITQ2_TILE_ORDER_INPUT_MAJOR
    if not isinstance(tile_order, str):
        raise ValueError(
            f"unsupported FITQ 2.0 tile_order {tile_order!r}; "
            f"expected one of {FITQ2_TILE_ORDERS + FITQ2_ROUTED_LAYOUTS}"
        )
    normalized = _FITQ2_TILE_ORDER_ALIASES.get(tile_order.strip().lower())
    if normalized is None:
        raise ValueError(
            f"unsupported FITQ 2.0 tile_order {tile_order!r}; "
            f"expected one of {FITQ2_TILE_ORDERS + FITQ2_ROUTED_LAYOUTS}"
        )
    if fitq_n64_major is not None:
        expected = (
            FITQ2_TILE_ORDER_N64_MAJOR
            if fitq_n64_major
            else FITQ2_TILE_ORDER_INPUT_MAJOR
        )
        if normalized != expected:
            raise ValueError(
                f"conflicting FITQ 2.0 tile_order={tile_order!r} and "
                f"fitq_n64_major={fitq_n64_major!r}"
            )
    return normalized


def fitq2_tile_order_is_n64_major(
    tile_order: str | None = None,
    *,
    fitq_n64_major: bool | None = None,
) -> bool:
    """Return ``True`` iff the normalized FITQ 2.0 tile order is N64-major."""
    return (
        normalize_fitq2_tile_order(tile_order, fitq_n64_major=fitq_n64_major)
        == FITQ2_TILE_ORDER_N64_MAJOR
    )


def fitq2_routed_layout_tag(
    codebook: str | int,
    tile_order: str | None = None,
    *,
    fitq_n64_major: bool | None = None,
) -> str | None:
    """Return the Option-C routed manifest layout tag for FITQ 2.0, or ``None`` for EXL3."""
    if normalize_mixed_codebook(codebook) != FITQ:
        return None
    normalized = normalize_fitq2_tile_order(tile_order, fitq_n64_major=fitq_n64_major)
    if normalized == FITQ2_TILE_ORDER_N64_MAJOR:
        return FITQ2_ROUTED_LAYOUT_N64_MAJOR
    return FITQ2_ROUTED_LAYOUT_INPUT_MAJOR
