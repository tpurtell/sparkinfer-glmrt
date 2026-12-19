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

``fitq`` (MC-FITQ, :mod:`b12x.gemm.trellis_linear._fitq`) is a routed-expert
codebook of the mixed Trellis kernels only: K4 tiles are ``fitq_t4`` and K6
tiles ``fitq_t6`` or ``fitq_q4k6`` (split trellis), K2 ``fitq_t2``, K2.5 ``fitq_t2p5`` and K3
``fitq_t3`` (SyAv). It is not a BTX or fused-MoE codebook, so it stays out of
:data:`CODEBOOKS`; :func:`normalize_mixed_codebook` admits it.

A tier's integer width key is its FITQ code id: ``K`` bits per weight for the
integer-rate codes, ``10 * rate`` for a non-integer rate (``fitq_t2p5`` is
25). Tile sizes always come from :func:`trellis_tile_u32`, never ``8 * key``.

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
# The width key (10 * rate) of 2.5 bpw trellis codes: FITQ ``fitq_t2p5`` (SyAv)
# and EXL3 half-rate ``mul1`` (KA=2, MASK=0xAAAA). Both store 40 int16 = 20 u32
# (80 bytes) per 16x16 tile; dispatch always keys on ``(codebook, bits)`` so
# ``(FITQ, 25)`` and ``(MUL1, 25)`` remain completely distinct.
FITQ_T2P5_BITS = 25
MUL1_K2P5_BITS = 25
# Mixed Trellis decode id of each FITQ width (the per-tier code).
FITQ_CODES: dict[int, str] = {
    2: "fitq_t2", FITQ_T2P5_BITS: "fitq_t2p5", 3: "fitq_t3", 4: "fitq_t4", 6: "fitq_t6"}
# The SyAv widths. t2/t3 run the cooperative and warp-specialized A16 kernels
# and the fused WS A8 kernel (no A8 retrofit or K4-decode kernel); t2p5 runs
# the cooperative A16 kernel only.
FITQ_SYAV_WIDTHS = frozenset({2, FITQ_T2P5_BITS, 3})
# Experimental Q codes (#751; format contract ``fitq-q2-k2/format/FORMAT.md``):
# the split trellis (L = 32, 8 shared bits per 4-value step) with the Q2 or Q3
# value function and ``K - 2`` uncoded fine bits per value, at K = 2 and 3. The
# width key is the ``fitq`` marker (code id ``10vk``); a kernel takes the code
# from that id, never from the tile width (which equals t2's / t3's).
FITQ_Q_WIDTHS = {
    1022: "fitq_q2k2", 1023: "fitq_q2k3", 1032: "fitq_q3k2", 1033: "fitq_q3k3",
    2020: "fitq_fq2", 2030: "fitq_fq3",
}
# Stored bits per weight K of each Q code id (its tile holds 8 * K words).
FITQ_Q_STREAM_BITS: dict[int, int] = {1022: 2, 1023: 3, 1032: 2, 1033: 3, 2020: 2, 2030: 3}


class FitqA16Layout(NamedTuple):
    """A native coarse ring of 64 steps followed by packed fine words."""
    code: str
    step: int
    window: int
    fine: int
    q3: bool
    scale: int
    delta: int
    centre2: int

    @property
    def words(self) -> int:
        return 2 * self.step + 8 * self.fine


# Native Q markers keep their own keys through planning and addressing.
FITQ_A16_LAYOUTS = {
    10325: FitqA16Layout("fitq_q3k2p5", 10, 32, 0, True, 1, 0, 45),
    10235: FitqA16Layout("fitq_q2k3p5", 6, 24, 2, False, 1, 4, 42),
    10345: FitqA16Layout("fitq_q3k4p5", 10, 32, 2, True, 1, 4, 57),
    1035: FitqA16Layout("fitq_q3k5", 8, 32, 3, True, 4, 7, 229),
}
FITQ_Q_WIDTHS.update({key: layout.code for key, layout in FITQ_A16_LAYOUTS.items()})
FITQ_CODES.update(FITQ_Q_WIDTHS)
# The second split-trellis K6 code (its ``fitq`` marker): a ``fitq_t6`` tile with another value
# function. The width key is the code id; every tile size, plan and policy uses the stored K = 6.
FITQ_Q4K6_KEY = 1046
FITQ_CODES[FITQ_Q4K6_KEY] = "fitq_q4k6"
# Width keys that are code ids -> stored bits per weight K (such a key's tile holds 8 * K words).
FITQ_STREAM_BITS: dict[int, int] = {**FITQ_Q_STREAM_BITS, FITQ_Q4K6_KEY: 6}
# u32 stream words per 16x16 tile of the width keys that are not bits per
# weight (16 * rate int16); every other key K holds 8 * K words.
_TILE_U32_BY_KEY: dict[int, int] = {
    FITQ_T2P5_BITS: 20, **{key: 8 * k for key, k in FITQ_STREAM_BITS.items()}}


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

    if codebook == MCG and bits not in (2, 3, 4, 5, 6):
        raise ValueError("mcg is defined only for K2/K3/K4/K5/K6")
    if codebook == MUL1 and bits not in (2, 3, 4, 5, 6, MUL1_K2P5_BITS):
        raise ValueError(
            "mul1 is defined only for K2/K3/K4/K5/K6 or half-rate K2.5 (key 25)"
        )
    if codebook == SQG_E4M3 and bits not in (2, 3, 4):
        raise ValueError("sqg_e4m3 is defined only for K2/K3/K4")
    if codebook == SQG_FP16 and bits not in (5, 6):
        raise ValueError("sqg_fp16 is defined only for uniform K5/K6")
    if codebook == FITQ and bits not in FITQ_CODES:
        raise ValueError(
            "fitq routed experts are defined only for K2 (t2), K2.5 (t2p5, key 25), "
            "K3 (t3), K4 (t4), K6 (t6) and registered Q markers")
