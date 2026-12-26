"""Pure source contracts for Ling's native FP8 activation/physical decode brick.

No AOT registration here: the caller must select a class/width package with
an attested manifest. Legacy program keys retain their exact spellings.
"""
from __future__ import annotations

import math

SILU_FP32_ONCE = "silu_fp32_once"
SILU_POST_CLAMP = "silu_post_clamp_fp32_product"
LING_ONCE0 = "ling3-once0-v1"
LING_POST10 = "ling3-post10-v1"


def post_silu_contract_key(activation: str, limit: float) -> tuple[str, ...]:
    """Distinct logical key for the existing FP32 product primitive."""
    if activation == SILU_FP32_ONCE:
        if limit != 0.0 or math.copysign(1.0, limit) != 1.0:
            raise ValueError("FP32-once requires explicit +0.0 SwiGLU limit")
        return (SILU_FP32_ONCE,)
    return (SILU_POST_CLAMP,) if activation == SILU_POST_CLAMP else ()


def ling_fixed_fp8_geometry(name: str, hidden: int, experts: int, top_k: int,
                            intermediate: int, tp: int, width: int, weights: str,
                            activations: str, activation: str, limit: float) -> bool:
    """Validate both Ling families, selecting the fixed brick only for Ling-3."""
    fixed = name in (LING_ONCE0, LING_POST10)
    if not fixed and name not in ("ling33", "ling33_post10"):
        if activation == SILU_FP32_ONCE:
            raise ValueError("unclamped FP32-once must bind the explicit Ling native class")
        return False
    if ((hidden, experts, top_k, intermediate, weights, activations) != (4096, 512, 8, 1280, "fp8", "a16")
            or tp not in range(1, 9)
            or width not in {128 * (10 // tp), 128 * ((10 + tp - 1) // tp)}):
        raise ValueError("Ling native FP8 requires an exact whole-H128 expert slice")
    expected = SILU_FP32_ONCE if name in (LING_ONCE0, "ling33") else SILU_POST_CLAMP
    if activation != expected or (expected == SILU_POST_CLAMP and limit != 10.0):
        raise ValueError("Ling FP8 class cannot alias another activation")
    post_silu_contract_key(activation, limit)
    return fixed


def ling_fixed_fp8_decode_groups(max_rows: int) -> int:
    """Canonical m1 witness and m64 physical brick have the same group count."""
    if max_rows not in (1, 64):
        raise ValueError("Ling fixed64 FP8 decode exports require m1 or m64")
    return 4
