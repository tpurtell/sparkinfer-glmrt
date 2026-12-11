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
tiles ``fitq_t6`` (split trellis), K2 ``fitq_t2`` and K3 ``fitq_t3`` (SyAv). It is not a BTX or fused-MoE codebook, so it stays out of
:data:`CODEBOOKS`; :func:`normalize_mixed_codebook` admits it.

This module is torch-free. Kernel modules embed the ids as compile-time
constants, so the ids participate in kernel cache keys.
"""

from __future__ import annotations

MCG = "mcg"
MUL1 = "mul1"
SQG_E4M3 = "sqg_e4m3"
SQG_FP16 = "sqg_fp16"

CODEBOOKS: tuple[str, ...] = (MCG, MUL1, SQG_E4M3, SQG_FP16)
FITQ = "fitq"
# Mixed Trellis decode id of each FITQ width (the per-tier code).
FITQ_CODES: dict[int, str] = {2: "fitq_t2", 3: "fitq_t3", 4: "fitq_t4", 6: "fitq_t6"}
# The SyAv widths: cooperative and warp-specialized A16, fused WS A8 and, on SM121, the K4-decode kernel (no A8 retrofit).
FITQ_SYAV_WIDTHS = frozenset({2, 3})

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
    if codebook == MUL1 and bits not in (2, 3, 4, 5, 6):
        raise ValueError("mul1 is defined only for K2/K3/K4/K5/K6")
    if codebook == SQG_E4M3 and bits not in (2, 3, 4):
        raise ValueError("sqg_e4m3 is defined only for K2/K3/K4")
    if codebook == SQG_FP16 and bits not in (5, 6):
        raise ValueError("sqg_fp16 is defined only for uniform K5/K6")
    if codebook == FITQ and bits not in FITQ_CODES:
        raise ValueError(
            "fitq routed experts are defined only for K2 (t2), K3 (t3), K4 (t4) and K6 (t6)")
