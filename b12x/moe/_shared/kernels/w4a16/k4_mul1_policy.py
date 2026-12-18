"""Typed per-shape kernel policy table for EXL3 K4 MUL1 routed MoE (SM120/SM121).

Every entry is keyed strictly by static compile-time properties:
  - target compute capability ((12, 0) SM120 or (12, 1) SM121)
  - static routed geometry (hidden_size, intermediate_size, top_k)
  - exact tier bitrates and codebook ("mul1")
  - activation kind ("situ" / "silu" / "silu_post_clamp") and clamp flag
  - layout flags (compact_weights, row_addresses, ws_wire, activations)
  - output dtype and statically compiled capacity (size_m)

No live request quantities (active_m, route occupancy, skew) and no model-name
checks participate in policy lookup or compile cache keys.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Iterator

from b12x.moe._shared.kernels.activations import is_gated_moe_activation
from b12x.moe._shared.trellis_codebooks import FITQ, MUL1

# Context-local policy mode for matched A/B qualification ("auto" = production
# per-shape policy table; "legacy" = fc7e7a80 ERNIE-only behavior).
_POLICY_MODE: ContextVar[str] = ContextVar("b12x_k4_mul1_policy_mode", default="auto")
_WS_POLICY_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_k4_mul1_ws_policy_override", default=None
)
_DECODE_POLICY_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_k4_mul1_decode_policy_override", default=None
)


def get_k4_mul1_policy_mode() -> str:
    return _POLICY_MODE.get()


@contextmanager
def k4_mul1_policy_mode(mode: str) -> Iterator[None]:
    """Temporarily override K4 MUL1 cross-family policy mode for matched A/B."""
    if mode not in ("auto", "legacy"):
        raise ValueError(f"unsupported k4_mul1 policy mode: {mode!r}")
    token = _POLICY_MODE.set(mode)
    try:
        yield
    finally:
        _POLICY_MODE.reset(token)


@contextmanager
def k4_mul1_policy_override(
    *,
    ws: dict[str, Any] | None = None,
    decode: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Temporarily override non-ERNIE K4 MUL1 policy fields for ablation probes."""
    tok_ws = _WS_POLICY_OVERRIDE.set(dict(ws) if ws is not None else None)
    tok_dec = _DECODE_POLICY_OVERRIDE.set(dict(decode) if decode is not None else None)
    try:
        yield
    finally:
        _WS_POLICY_OVERRIDE.reset(tok_ws)
        _DECODE_POLICY_OVERRIDE.reset(tok_dec)


@dataclass(frozen=True)
class K4Mul1WSPolicy:
    """Compile-time warp-specialized prefill recipe for one static shape."""

    profile_id: str = "default"
    # Legacy ERNIE identity flags (preserve exact ERNIE cache key & SASS).
    is_ernie_sm120: bool = False
    is_ernie_sm121: bool = False
    # Pipelined K4 MUL1 consumer + cp_async_commit_group producer A-ring.
    use_k4_pipe: bool = False
    # Force dynamic tile claims even when caller leaves dynamic_tiles=False.
    force_dynamic_tiles: bool = False
    # Bidirectional dynamic tile claiming + multi-block expert L2 caching.
    bidir_claim: bool = False
    # Evict-first streaming global stores for large capacities (size_m >= 1024).
    stream_store: bool = False
    # Fuse gate + up + activation (SiTU or clamped/unclamped SiLU) + H128 into
    # ws_fc1_act_kernel via SMEM gate staging + 4-row up slab buffer.
    fused_fc1_act: bool = False
    # Optional N-tile widening for WS (fc1_n, fc2_n): e.g., widen (128, 128) -> (128, 256)
    # when hidden_size % 256 == 0, (128, 256) -> (192, 256) when inter % 192 == 0,
    # or (128, 256) -> (256, 256) when inter % 256 == 0.
    widen_fc1_from_128_to_256: bool = False
    widen_fc1_from_128_to_192: bool = False
    widen_fc2_from_128_to_256: bool = False
    # Optional static input-stage ring depth for unfused WS when caller passes None.
    input_stages: int | None = None
    # Optional override for ws_prerotate when caller passes prerotate=None.
    override_prerotate: bool | None = None
    # A8 consumers read the tile's K from its header instead of the constant.
    a8_header_k: bool = False
    # A8 FC1 input quantization takes 127 / absmax branch-free and bit-equal to
    # the IEEE division (ws_a8.a8_inv127): in the tile producers the checked
    # division and its zero-row branch cost about a sixth of FC1's time on GB10.
    a8_fast_inv: bool = False
    # In-tile A8 FC1: the consumer warps rotate and quantize half of each K128
    # block's rows (the odd 8-row groups), the producers the other half; beside
    # narrow consumer warps the consumers take three quarters.
    a8_coop_rotate: bool = False
    # A8 FC1 consumer warps own 16 columns instead of 32 (twice the warps).
    a8_narrow_warps: bool = False
    # A8 FC1 tiles of 32 rows by 384 columns (needs a8_coop_rotate).
    a8_fc1_32x384: bool = False
    # Optional activation CTA/SM override for block <= 32.
    act_ctas_per_sm_small_block: int | None = None
    # Optional per-phase streaming global store overrides (None falls back to stream_store).
    stream_store_fc1: bool | None = None
    stream_store_fc2: bool | None = None
    # Use producer-warp ZP MMA ring for FITQ SyAv (avoids consumer ZP MMAs & spills at b64).
    syav_prod_zp: bool | None = None  # None uses the block-size default.
    # Zero-bank-conflict +64B gate/up SMEM, ping-pong 8-row up_tmp, and warp-contiguous ZP rotation.
    syav_gate_pad: bool = False
    # Unfused 32x512 wide-N FC1 (halves in-tile H128 rotations & ZP MMAs on m >= 4096).
    syav_fc1_32x512: bool = False

    def __post_init__(self) -> None:
        if self.fused_fc1_act and not self.bidir_claim:
            raise ValueError("K4Mul1WSPolicy: fused_fc1_act requires bidir_claim")


@dataclass(frozen=True)
class K4Mul1DecodePolicy:
    """Compile-time small-M / cap-80 decode recipe for one static shape."""

    profile_id: str = "default"
    is_ernie_sm120: bool = False
    is_ernie_sm121: bool = False
    # Admit this shape into W4A16MixedTrellisK4Decode / W4A16MixedTrellisSM120K4Decode.
    enable_k4_decode: bool = False
    preserve_parent_shared_words: bool = False
    # SM121 optimizations
    use_bw_aw_decode: bool = False
    use_branchless_rot: bool = False
    use_act_l2_evict: bool = False
    sync_before_poll_and_epilogue: bool = False
    static_persistent_dispatch: bool = False
    keep_l2_small_m1: bool = False
    wait_nanosleep: int = 64
    rot_splits_m1: int | None = None
    rot_splits_other: int | None = None
    # SM120 optimizations
    sm120_persistent_stages: int | None = None
    sm120_persistent_ctas_per_sm: int | None = None
    sm120_min_blocks_per_mp: bool = False
    sm120_rot_splits_m1: int | None = None
    sm120_rot_splits_other: int | None = None
    sm120_rot_nanosleep: int = 64
    sm120_fc2_wait_nanosleep: int = 256
    sm120_medm_fc1_stages: int | None = None
    sm120_medm_direct_prerot: bool = False


@dataclass(frozen=True)
class K4Mul1TopKSumPolicy:
    """Compile-time top-k sum specialization flags."""

    profile_id: str = "default"
    is_ernie_sm120: bool = False
    is_ernie_sm121: bool = False
    pdl_legacy_prefetch: bool = False
    pdl_10w: bool = False
    pdl_disable_1warp: bool = False


def _resolve_capability(capability: tuple[int, int] | None) -> tuple[int, int] | None:
    if capability is not None:
        return (int(capability[0]), int(capability[1]))
    import torch

    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    return (int(major), int(minor))


def _is_ernie55f_shape(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    compact_weights: bool,
    allow_compact: bool = False,
) -> bool:
    return (
        int(hidden_size) == 2048
        and int(intermediate_size) % 256 == 0
        and int(top_k) == 10
        and (allow_compact or not compact_weights)
        and str(activation).strip().lower() == "situ"
        and str(codebook).strip().lower() == MUL1
        and int(tier0_bits) == 4
        and int(tier1_bits) in (4, 5)
    )


def _is_glmf_mul1_shape(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    has_swiglu_limit: bool,
    compact_weights: bool,
) -> bool:
    # GLM 5.3 Flash MUL1 (glmf:exl3-k34-mul1): H=4096, I_full=2048 (shards
    # 1024/2048, or any H128-aligned non-compact shard), E=288, k=8,
    # bits=(3, 4), silu with SwiGLU clamp (clamp=10.0).
    return (
        int(hidden_size) == 4096
        and int(intermediate_size) % 128 == 0
        and int(intermediate_size) in (256, 384, 512, 640, 768, 1024, 2048)
        and int(top_k) == 8
        and not compact_weights
        and str(activation).strip().lower() == "silu"
        and bool(has_swiglu_limit)
        and str(codebook).strip().lower() == MUL1
        and (int(tier0_bits), int(tier1_bits)) == (3, 4)
    )


def _is_glmf_fitq_shape(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    has_swiglu_limit: bool,
    compact_weights: bool,
) -> bool:
    return (
        int(hidden_size) == 4096
        and int(intermediate_size) % 128 == 0
        and int(intermediate_size) in (256, 384, 512, 640, 768, 1024, 2048)
        and int(top_k) == 8
        and not compact_weights
        and str(activation).strip().lower() == "silu"
        and bool(has_swiglu_limit)
        and str(codebook).strip().lower() == FITQ
        and (int(tier0_bits), int(tier1_bits)) == (4, 6)
    )


def _is_hy4f_mul1_shape(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    has_swiglu_limit: bool,
    compact_weights: bool,
) -> bool:
    # Hy4-flash MUL1 (hy4f:exl3-k45-mul1): H=1536, I_full=1536 (TP1=1536,
    # TP2=768, TP4=384, TP6=256), E=512, k=16, bits=(4, 5), silu + clamp=10.0.
    return (
        int(hidden_size) == 1536
        and int(intermediate_size) in (256, 384, 768, 1536)
        and int(top_k) == 16
        and not compact_weights
        and str(activation).strip().lower() == "silu"
        and bool(has_swiglu_limit)
        and str(codebook).strip().lower() == MUL1
        and (int(tier0_bits), int(tier1_bits)) == (4, 5)
    )


def _is_hy4_mul1_shape(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    has_swiglu_limit: bool,
    compact_weights: bool,
) -> bool:
    # Hy4 direct MoE MUL1 (hy4:exl3-k45-mul1): H=6144, I_full=2048 (TP1=2048,
    # TP2=1024, plus H128-aligned shards), E=256, k=8, bits=(4, 5),
    # silu with SwiGLU clamp (clamp=10.0). Full GLM (H=6144, k=8) is unclamped
    # (has_swiglu_limit=False) and remains distinct.
    return (
        int(hidden_size) == 6144
        and int(intermediate_size) in (256, 384, 512, 640, 768, 1024, 2048)
        and int(top_k) == 8
        and not compact_weights
        and str(activation).strip().lower() == "silu"
        and bool(has_swiglu_limit)
        and str(codebook).strip().lower() == MUL1
        and (int(tier0_bits), int(tier1_bits)) == (4, 5)
    )


def _is_qwen4moe_mul1_shape(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    has_swiglu_limit: bool,
    compact_weights: bool,
) -> bool:
    # Qwen4-35B-A3B MoE MUL1 (qwen4moe): H=2048, I_full=512 (TP1=512, TP2=256),
    # E=256, k=8, bits=(4, 5) or (2, 3), unclamped silu.
    return (
        int(hidden_size) == 2048
        and int(intermediate_size) in (256, 512)
        and int(top_k) == 8
        and not compact_weights
        and str(activation).strip().lower() == "silu"
        and not bool(has_swiglu_limit)
        and str(codebook).strip().lower() == MUL1
        and (int(tier0_bits), int(tier1_bits)) in ((4, 5), (2, 3))
    )


def _is_ling3_mul1_shape(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    has_swiglu_limit: bool,
    compact_weights: bool,
) -> bool:
    # Ling 3 MUL1 (exl3-ling3-k45-mul1): H=4096, I_full=1280 (TP1=1280, TP2=640,
    # plus H128-aligned shards), E=512, k=8, bits=(4, 5), silu (clamped/unclamped)
    # or silu_post_clamp (clamp=10.0).
    act = str(activation).strip().lower()
    act_ok = act == "silu" or (act == "silu_post_clamp" and bool(has_swiglu_limit))
    return (
        int(hidden_size) == 4096
        and int(intermediate_size) in (128, 256, 384, 512, 640, 1280)
        and int(top_k) == 8
        and not compact_weights
        and act_ok
        and str(codebook).strip().lower() == MUL1
        and (int(tier0_bits), int(tier1_bits)) == (4, 5)
    )


def _is_v41_mul1_shape(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    has_swiglu_limit: bool,
    compact_weights: bool,
) -> bool:
    # DeepSeek V4.1 Flash MUL1 (Mia EXL3): H=5120, I_full=2304 (shards 1152,
    # 768, 384), E=384, k=6, bits=(2.5, 3), silu with SwiGLU clamp.
    return (
        int(hidden_size) == 5120
        and int(intermediate_size) in (384, 768, 1152, 2304)
        and int(top_k) == 6
        and not compact_weights
        and str(activation).strip().lower() == "silu"
        and bool(has_swiglu_limit)
        and str(codebook).strip().lower() == MUL1
        and (int(tier0_bits), int(tier1_bits)) == (25, 3)
    )


def resolve_k4_mul1_ws_policy(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    has_swiglu_limit: bool,
    compact_weights: bool,
    row_addresses: bool,
    ws_wire: bool,
    activations: str,
    capacity: int,
    block: int,
    capability: tuple[int, int] | None = None,
    fitq_q: bool = False,
) -> K4Mul1WSPolicy:
    """Resolve the static warp-specialized prefill kernel policy.

    ``fitq_q``: the tiers are FITQ Q codes (fitq_q2k2 ...), planned as their same-width SyAv pair."""
    # 0. DeepSeek V4.1 Flash MUL1 K2.5/K3 (A16 and A8 prefill).
    if _POLICY_MODE.get() != "legacy" and not (row_addresses or ws_wire) and _is_v41_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        v41_cc = _resolve_capability(capability)
        inter = int(intermediate_size)
        a8 = activations == "a8"
        # Width 384 has a three-block FC2 K loop that the compiler unrolls into
        # register spills when its bound is the constant.
        a8_header_k = a8 and inter // 128 <= 3
        # Dynamic claims keep adjacent blocks of a hot expert in flight together.
        # Each tile still owns the entire K reduction. Tile geometry follows the
        # exchanged Fable R1 medians against the cooperative A16 kernel, 384 experts,
        # 2048 and 4096 rows, cold weights (duel #898 A). A8 hoists its input
        # rotation on both architectures: in-tile A8 rotation was slower than
        # the A16 kernel it replaces. SM120 FC1 tiles: 256 wide where the gate
        # half holds whole tiles, else 128 (A16) or 192 (A8). SM121 FC1 tiles:
        # 192 wide, except hoisted A8 at width 1152, where 128 was faster.
        if v41_cc == (12, 0):
            pol = K4Mul1WSPolicy(
                profile_id="v41_mul1_sm120",
                force_dynamic_tiles=True,
                widen_fc1_from_128_to_256=(inter % 256 == 0),
                widen_fc1_from_128_to_192=(a8 and inter % 256 != 0),
                override_prerotate=True,
                a8_header_k=a8_header_k,
            )
        elif v41_cc == (12, 1):
            # A8 (duel #935, GB10): the TP widths rotate and quantize the FC1
            # input inside the FC1 tiles, the work shared between producer and
            # consumer warps, and drops the hoisted rotation launch with its
            # rows' trip through memory. Widths 384 and 1152 take 192-wide
            # tiles on twelve 16-column consumer warps (three on each SM
            # scheduler); width 768 takes 256-wide tiles on eight 32-column
            # warps (192-wide tiles would rotate four times a projection, and
            # sixteen narrow warps leave 104 registers a thread). Other
            # widths keep the hoisted INT8 rows.
            a8_intile = a8 and inter in (384, 768, 1152)
            # Programs for 4096 rows at widths 384 and 1152 take Astra's 32x384
            # FC1 tile instead (duel #935, d2fff77e): it wins at 4096 rows, the
            # narrower tiles at 2048 and 2752, and width 768 is level. The
            # engine runs a prefill unit in the smallest exported capacity that
            # covers it (2048, 2752, 4096), so the capacity decides at build time.
            a8_wide = a8 and inter in (384, 1152) and block == 64 and int(capacity) >= 4096
            pol = K4Mul1WSPolicy(
                profile_id="v41_mul1_sm121",
                force_dynamic_tiles=True,
                widen_fc1_from_128_to_256=a8 and inter == 768 and not a8_wide,
                widen_fc1_from_128_to_192=not (a8 and inter == 768) and not a8_wide,
                override_prerotate=a8 and not a8_intile,
                a8_header_k=a8_header_k,
                a8_fast_inv=a8,
                a8_coop_rotate=a8_intile,
                a8_narrow_warps=a8 and inter in (384, 1152) and not a8_wide,
                a8_fc1_32x384=a8_wide,
            )
        else:
            pol = K4Mul1WSPolicy()
        v41_override = _WS_POLICY_OVERRIDE.get()
        return replace(pol, **v41_override) if v41_override else pol

    if compact_weights or row_addresses or ws_wire or activations not in ("a16", "a8"):
        return K4Mul1WSPolicy()
    cc = _resolve_capability(capability)
    if cc not in ((12, 0), (12, 1)):
        return K4Mul1WSPolicy()

    # 0b. Cross-family SM120 MUL1 WS A8 prefill (glmf, hy4f, hy4, ernie55f,
    #     qwen4moe, ling3). Hoists token-major INT8 input rotation ahead of FC1
    #     with dynamic tile claims and N-tile widening; small FC2 K loops read K
    #     from the tile header so ptxas does not unroll them into spills.
    if activations == "a8":
        if _POLICY_MODE.get() == "legacy" or cc != (12, 0):
            return K4Mul1WSPolicy()
        ws_override = _WS_POLICY_OVERRIDE.get()
        inter = int(intermediate_size)
        a8_header_k = inter // 128 <= 3
        a8_profile: str | None = None
        if _is_glmf_mul1_shape(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            tier0_bits=tier0_bits,
            tier1_bits=tier1_bits,
            codebook=codebook,
            activation=activation,
            has_swiglu_limit=has_swiglu_limit,
            compact_weights=compact_weights,
        ):
            a8_profile = "glmf_mul1_a8_sm120"
        elif _is_hy4f_mul1_shape(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            tier0_bits=tier0_bits,
            tier1_bits=tier1_bits,
            codebook=codebook,
            activation=activation,
            has_swiglu_limit=has_swiglu_limit,
            compact_weights=compact_weights,
        ):
            a8_profile = "hy4f_mul1_a8_sm120"
        elif _is_hy4_mul1_shape(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            tier0_bits=tier0_bits,
            tier1_bits=tier1_bits,
            codebook=codebook,
            activation=activation,
            has_swiglu_limit=has_swiglu_limit,
            compact_weights=compact_weights,
        ):
            a8_profile = "hy4_mul1_a8_sm120"
        elif (
            int(intermediate_size) > 0
            and not bool(has_swiglu_limit)
            and _is_ernie55f_shape(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                top_k=top_k,
                tier0_bits=tier0_bits,
                tier1_bits=tier1_bits,
                codebook=codebook,
                activation=activation,
                compact_weights=compact_weights,
            )
        ):
            a8_profile = "ernie55f_mul1_a8_sm120"
        elif _is_qwen4moe_mul1_shape(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            tier0_bits=tier0_bits,
            tier1_bits=tier1_bits,
            codebook=codebook,
            activation=activation,
            has_swiglu_limit=has_swiglu_limit,
            compact_weights=compact_weights,
        ):
            a8_profile = "qwen4moe_mul1_a8_sm120"
        elif _is_ling3_mul1_shape(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            tier0_bits=tier0_bits,
            tier1_bits=tier1_bits,
            codebook=codebook,
            activation=activation,
            has_swiglu_limit=has_swiglu_limit,
            compact_weights=compact_weights,
        ):
            a8_profile = "ling3_mul1_a8_sm120"
        if a8_profile is None:
            return K4Mul1WSPolicy()
        pol = K4Mul1WSPolicy(
            profile_id=a8_profile,
            force_dynamic_tiles=True,
            widen_fc1_from_128_to_256=(inter % 256 == 0),
            widen_fc1_from_128_to_192=(inter % 256 != 0 and inter % 192 == 0),
            widen_fc2_from_128_to_256=True,
            override_prerotate=True,
            a8_header_k=a8_header_k,
        )
        return replace(pol, **ws_override) if ws_override else pol

    # 1. ERNIE 5.5 Flash (preserve exact fc7e7a80 SASS on both SM120 & SM121).
    if _is_ernie55f_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        compact_weights=compact_weights,
    ):
        if cc == (12, 0):
            return K4Mul1WSPolicy(
                profile_id="ernie55f_sm120",
                is_ernie_sm120=True,
                use_k4_pipe=True,
                force_dynamic_tiles=True,
                widen_fc1_from_128_to_256=True,
                act_ctas_per_sm_small_block=10,
            )
        return K4Mul1WSPolicy(
            profile_id="ernie55f_sm121",
            is_ernie_sm121=True,
            use_k4_pipe=True,
            force_dynamic_tiles=True,
            bidir_claim=True,
            stream_store=(int(capacity) >= 1024),
            fused_fc1_act=(
                int(block) == 64
                and int(intermediate_size) % 256 == 0
                and not bool(has_swiglu_limit)
            ),
        )

    if _POLICY_MODE.get() == "legacy":
        return K4Mul1WSPolicy()

    ws_override = _WS_POLICY_OVERRIDE.get()

    # 2. GLM 5.3 Flash MUL1 (H=4096, I in {256, 384, 512, 640, 768, 1024, 2048},
    #    k=8, silu clamp=10, (3, 4)) — qualified on SM121 (SM120 handled below).
    #    At cap=2752 (76.4 routes/expert -> 64+12 tail blocks), unfused WS keeps
    #    a=3/bc=5 SMEM staging and beats fused on uniform waves while still
    #    winning +7.2..7.5% on Zipf-skewed waves; cap<=2048 and cap>=4096 win
    #    with fused FC1+clamped-SwiGLU+H128.
    if cc == (12, 1) and _is_glmf_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        widen_192 = int(intermediate_size) == 384 and int(capacity) >= 2048
        pol = K4Mul1WSPolicy(
            profile_id="glmf_mul1_sm121",
            use_k4_pipe=True,
            force_dynamic_tiles=True,
            bidir_claim=True,
            stream_store=(int(capacity) >= 1024),
            fused_fc1_act=(
                int(block) == 64
                and int(intermediate_size) % 128 == 0
                and not widen_192
                and not (2048 < int(capacity) < 4096)
            ),
            widen_fc1_from_128_to_256=(int(intermediate_size) % 256 == 0),
            widen_fc1_from_128_to_192=widen_192,
            widen_fc2_from_128_to_256=True,
        )
        return replace(pol, **ws_override) if ws_override else pol

    # 3. Hy4-flash MUL1 (H=1536, I in {256, 384, 768, 1536}, k=16,
    #    silu clamp=10, (4, 5)) — qualified on SM121 (SM120 handled below).
    #    For I=384 (odd multiple of 128), cap<=1024 uses (128, 256) fused
    #    clamped-SwiGLU (+5.5..10.4%), while cap>=2048 widens FC1 to 192
    #    (6 consumer warps, unfused + K4 pipe + bidir + stream_store),
    #    winning +14.8..25.1% at 2048/2752 and eliminating the cap=4096 loss.
    if cc == (12, 1) and _is_hy4f_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        widen_192 = int(intermediate_size) == 384 and int(capacity) >= 2048
        pol = K4Mul1WSPolicy(
            profile_id="hy4f_mul1_sm121",
            use_k4_pipe=True,
            force_dynamic_tiles=True,
            bidir_claim=True,
            stream_store=(int(capacity) >= 1024),
            fused_fc1_act=(
                int(block) == 64
                and int(intermediate_size) % 128 == 0
                and not widen_192
            ),
            widen_fc1_from_128_to_256=(int(intermediate_size) % 256 == 0),
            widen_fc1_from_128_to_192=widen_192,
            widen_fc2_from_128_to_256=True,
        )
        return replace(pol, **ws_override) if ws_override else pol

    # 4. GLM 5.3 Flash MUL1 on SM120 (RTX PRO 6000 / RTX 5090, cc=(12, 0)).
    #    - TP1 (I >= 2048): 2*I=4096 FC1->global->act traffic exceeds L2, so
    #      fused clamped-SwiGLU + K4 pipe + bidir + stream_store(>=1024) wins
    #      +2.0..6.6% across cap=256..4096.
    #    - TP2 (I < 2048, e.g. 1024): cap<=2752 keeps a=3/bc=5 unfused + K4 pipe
    #      + dyn + bidir + stream_store(>=1024) (+1.3..3.3% uniform, +4.5% skew),
    #      while cap>=4096 enables fused clamped-SwiGLU to keep 4096 positive and
    #      ensure 0 racecheck hazards across all capacities.
    if cc == (12, 0) and _is_glmf_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        is_wide = int(intermediate_size) >= 2048
        widen_192 = int(intermediate_size) == 384 and int(capacity) >= 2048
        pol = K4Mul1WSPolicy(
            profile_id="glmf_mul1_sm120",
            use_k4_pipe=True,
            force_dynamic_tiles=True,
            bidir_claim=True,
            stream_store=(int(capacity) >= 1024),
            fused_fc1_act=(
                (is_wide or int(capacity) >= 4096)
                and int(block) == 64
                and int(intermediate_size) % 256 == 0
            ),
            widen_fc1_from_128_to_256=(int(intermediate_size) % 256 == 0),
            widen_fc1_from_128_to_192=widen_192,
            widen_fc2_from_128_to_256=True,
        )
        return replace(pol, **ws_override) if ws_override else pol

    # 5. Hy4-flash MUL1 on SM120 (RTX PRO 6000 / RTX 5090, cc=(12, 0)).
    #    - I == 384 (TP4, odd multiple of 128): widen FC1 128 -> 192 (6 consumer
    #      warps, unfused + K4 pipe + dyn), beating (128, 256) fused across every
    #      capacity cap=256..4096 on both uniform and Zipf-skewed routes.
    #    - I % 256 == 0 (TP2 I=768, TP1 I=1536, TP6 I=256): widen FC1 128 -> 256
    #      + K4 pipe + dyn + bidir + stream_store(>=1024) + fused clamped-SwiGLU
    #      (for block=64; block=32 at cap=256 uses act_ctas_per_sm_small_block=10).
    if cc == (12, 0) and _is_hy4f_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        is_384 = int(intermediate_size) == 384
        pol = K4Mul1WSPolicy(
            profile_id="hy4f_mul1_sm120",
            use_k4_pipe=True,
            force_dynamic_tiles=True,
            bidir_claim=(not is_384),
            stream_store=(not is_384 and int(capacity) >= 1024),
            fused_fc1_act=(
                not is_384
                and int(block) == 64
                and int(intermediate_size) % 256 == 0
            ),
            widen_fc1_from_128_to_256=(int(intermediate_size) % 256 == 0),
            widen_fc1_from_128_to_192=is_384,
            widen_fc2_from_128_to_256=True,
            act_ctas_per_sm_small_block=10,
        )
        return replace(pol, **ws_override) if ws_override else pol

    # 5b. Hy4 direct MoE MUL1 on SM120 (H=6144, I in {256..2048}, k=8,
    #     silu clamp=10, (4, 5)): mirror glmf/hy4f SM120 A16 WS tuning.
    if cc == (12, 0) and _is_hy4_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        is_wide = int(intermediate_size) >= 2048
        is_384 = int(intermediate_size) == 384
        pol = K4Mul1WSPolicy(
            profile_id="hy4_mul1_sm120",
            use_k4_pipe=True,
            force_dynamic_tiles=True,
            bidir_claim=(not is_384),
            stream_store=(not is_384 and int(capacity) >= 1024),
            fused_fc1_act=(
                not is_384
                and (is_wide or int(capacity) >= 4096)
                and int(block) == 64
                and int(intermediate_size) % 256 == 0
            ),
            widen_fc1_from_128_to_256=(int(intermediate_size) % 256 == 0),
            widen_fc1_from_128_to_192=is_384,
            widen_fc2_from_128_to_256=True,
            act_ctas_per_sm_small_block=10,
        )
        return replace(pol, **ws_override) if ws_override else pol

    # 5c. Qwen4 MoE MUL1 on SM120 (H=2048, I in {256, 512}, k=8, unclamped silu,
    #     bits=(4, 5) or (2, 3)): pipelined K4 consumer for (4, 5), dynamic bidir
    #     claims, fused FC1+SiLU+H128 at block=64, and 256-wide N tiles.
    if cc == (12, 0) and _is_qwen4moe_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        has_k4 = int(tier0_bits) == 4 or int(tier1_bits) == 4
        pol = K4Mul1WSPolicy(
            profile_id="qwen4moe_mul1_sm120",
            use_k4_pipe=has_k4,
            force_dynamic_tiles=True,
            bidir_claim=True,
            stream_store=(int(capacity) >= 1024),
            fused_fc1_act=(
                int(block) == 64
                and int(intermediate_size) % 256 == 0
            ),
            widen_fc1_from_128_to_256=(int(intermediate_size) % 256 == 0),
            widen_fc2_from_128_to_256=True,
            act_ctas_per_sm_small_block=10,
        )
        return replace(pol, **ws_override) if ws_override else pol

    # 6. GLM 5.3 Flash FITQ (H=4096, I in {256..2048}, k=8, silu clamp=10, (4, 6)).
    #    Keep use_k4_pipe=False (FITQ WS uses conflict-free LDS.64 + 1-SHFL decode)
    #    and widen N-tiles + dynamic bidirectional claims for prefill throughput.
    if _is_glmf_fitq_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        pol = K4Mul1WSPolicy(
            profile_id="glmf_fitq_sm120" if cc == (12, 0) else "glmf_fitq_sm121",
            use_k4_pipe=False,
            force_dynamic_tiles=True,
            bidir_claim=True,
            stream_store=(int(capacity) >= 1024),
            fused_fc1_act=False,
            widen_fc1_from_128_to_256=(int(intermediate_size) % 256 == 0),
            widen_fc2_from_128_to_256=True,
        )
        return replace(pol, **ws_override) if ws_override else pol

    # Per-route FP16 gate+up rotations can evict the very next FC1 tile.
    # Recompute in the producer when the pair spans L2 and there are
    # only two N tiles. Six-way reuse on GLM favors hoisting even then.
    if (
        cc == (12, 0)
        and str(codebook).strip().lower() == FITQ
        and (int(tier0_bits), int(tier1_bits)) == (4, 6)
        and (hidden_size, intermediate_size, top_k) in ((2048, 512, 8), (2048, 1536, 4))
        and int(block) == 64 and int(capacity) >= 1024
    ):
        pair_bytes = int(capacity) * int(top_k) * int(hidden_size) * 4
        pol = K4Mul1WSPolicy(
            profile_id="fitq_k46_large_sm120",
            force_dynamic_tiles=True,
            bidir_claim=True,
            override_prerotate=False if intermediate_size == 512 and pair_bytes >= (128 << 20) else None,
        )
        return replace(pol, **ws_override) if ws_override else pol

    # 7. FITQ SyAv (K2 t2 / K3 t3) on SM120 (RTX PRO 6000 / RTX 5090):
    #    Enable dynamic bidirectional tile claiming, fused FC1+Act+H128 at
    #    block in (32, 64), N-tile widening, and in-tile rotation when the
    #    prerotated FP16 buffer would exceed L2 (> 128 MiB).
    if (
        cc == (12, 0)
        and str(codebook).strip().lower() == FITQ
        and (fitq_q or (int(tier0_bits) in (2, 3) and int(tier1_bits) in (2, 3)))
        and not compact_weights
    ):
        prerot_bytes = (
            int(capacity)
            * int(top_k)
            * int(hidden_size)
            * (4 if is_gated_moe_activation(activation) else 2)
        )
        fc2_bytes = int(capacity) * int(top_k) * int(hidden_size) * 2
        in_tile_rot = prerot_bytes > 128 * 1024 * 1024
        # Q codes on the long Qwen4 shape (64-row blocks, m >= 1024: where the WS kernel gathers its
        # row scales) differ in three measured choices, see below (#752 R2, all four codes).
        q_long = (
            bool(fitq_q) and int(capacity) >= 1024 and int(block) == 64
            and (int(hidden_size), int(intermediate_size), int(top_k)) == (2048, 512, 8)
        )
        # Overlapping flat programs share one rotation launch. At 128 MiB
        # rotate inside the two Qwen FC1 tiles to avoid the round trip.
        # GLM Flash TP1 reuses each rotated row across eight tiles instead.
        if fitq_q and tier0_bits == tier1_bits and int(block) == 64:
            if q_long:
                in_tile_rot = prerot_bytes >= 128 * 1024 * 1024
            elif (hidden_size, intermediate_size, top_k) == (4096, 2048, 8):
                in_tile_rot = False
        pol = K4Mul1WSPolicy(
            profile_id="fitq_syav_sm120",
            use_k4_pipe=False,
            force_dynamic_tiles=True,
            bidir_claim=True,
            stream_store=(int(capacity) >= 1024),
            stream_store_fc1=False,
            # q_long keeps plain FC2 stores and (below) 64 x 256 FC1 tiles: 2-3% faster than streaming
            # stores + 32 x 512 tiles for three of the four codes, equal for the fourth (m4096).
            stream_store_fc2=(fc2_bytes > 64 * 1024 * 1024 and not q_long),
            override_prerotate=(False if in_tile_rot else None),
            # When prerotating (m <= 1024), fused FC1+Act avoids the extra global round-trip.
            # When rotating in-tile (m >= 4096, prerot_bytes > 128 MiB), unfused FC1 gives
            # a_stages=3, bc_stages=6..8 while L2 holds the 67 MiB fc1 buffer (-43 us!).
            # q_long (no zero-point work in the consumers) does not fuse: the unfused FC1 is 3-4%
            # faster for all four codes (m1024).
            fused_fc1_act=(
                (not in_tile_rot)
                and not q_long
                and int(block) in (32, 64)
                and int(intermediate_size) % 256 == 0
                and str(activation).strip().lower() in ("situ", "silu", "silu_post_clamp")
            ),
            widen_fc1_from_128_to_256=(int(intermediate_size) % 256 == 0),
            widen_fc2_from_128_to_256=(int(hidden_size) % 256 == 0),
            act_ctas_per_sm_small_block=10,
            syav_prod_zp=(int(block) >= 64),
            syav_gate_pad=True,
            syav_fc1_32x512=(
                in_tile_rot
                and int(block) == 64
                and int(intermediate_size) % 512 == 0
                and not q_long
            ),
        )
        return replace(pol, **ws_override) if ws_override else pol

    # 8. FITQ SyAv (t2/t3) routed experts on SM121 (GB10):
    #    Dynamic bidirectional tile claims keep multi-block expert weights hot
    #    in L2, fused FC1+act+H128 eliminates the FC1 global round-trip and
    #    separate activation kernel across block=32/64, and streaming stores
    #    preserve L2 at large capacities (size_m >= 1024).
    if (
        cc == (12, 1)
        and str(codebook).strip().lower() == FITQ
        and (fitq_q or (int(tier0_bits) in (2, 3) and int(tier1_bits) in (2, 3)))
        and not compact_weights
    ):
        can_fuse = (
            int(block) in (32, 64)
            and (int(intermediate_size) % 256 == 0 or int(intermediate_size) % 128 == 0)
            and str(activation).strip().lower() in ("situ", "silu", "silu_post_clamp")
        )
        pol = K4Mul1WSPolicy(
            profile_id="fitq_syav_sm121",
            use_k4_pipe=False,
            force_dynamic_tiles=True,
            bidir_claim=True,
            stream_store=(int(capacity) >= 1024),
            fused_fc1_act=can_fuse,
            widen_fc1_from_128_to_256=(int(intermediate_size) % 256 == 0),
            widen_fc2_from_128_to_256=(int(hidden_size) % 256 == 0),
        )
        return replace(pol, **ws_override) if ws_override else pol

    return K4Mul1WSPolicy()


def ling3_fixed64_decode_policy(*, hidden_size: int, intermediate_size: int,
                               route_num_experts: int, top_k: int, tier0_bits: int,
                               tier1_bits: int, codebook: str, activation: str,
                               swiglu_limit: float | None, compact_weights: bool,
                               capability: tuple[int, int] | None = None) -> K4Mul1DecodePolicy:
    """Explicit opt-in for Ling's noncompact H128 K4 m1/m80 exports.

    No shape inference in the legacy resolver: a caller must bind the Ling
    class and static device contract before compiling. Live rows never select
    persistent vs medium-M arithmetic in this policy.
    """
    cc = _resolve_capability(capability)
    if (cc not in ((12, 0), (12, 1)) or hidden_size != 4096
            or intermediate_size not in (128, 256, 384, 512, 640, 1280)
            or route_num_experts != 512 or top_k != 8 or (tier0_bits, tier1_bits) != (4, 5)
            or str(codebook).lower() != "mul1" or compact_weights
            or not ((activation == "silu" and swiglu_limit is None)
                    or (activation == "silu_post_clamp" and swiglu_limit == 10.0))):
        raise ValueError("Ling fixed64 decode requires exact K4 MUL1 H128 layout and off/post10 activation")
    return K4Mul1DecodePolicy(profile_id=f"ling3_fixed64_sm{cc[0]}{cc[1]}",
                             enable_k4_decode=True, static_persistent_dispatch=True,
                             sm120_medm_direct_prerot=(cc == (12, 0)))


def resolve_k4_mul1_decode_policy(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tier0_bits: int,
    tier1_bits: int,
    codebook: str,
    activation: str,
    has_swiglu_limit: bool,
    compact_weights: bool,
    full_rotation_output_dtype: str = "bf16",
    capability: tuple[int, int] | None = None,
) -> K4Mul1DecodePolicy:
    """Resolve the static small-M / cap-80 decode kernel policy."""
    cc = _resolve_capability(capability)
    if cc not in ((12, 0), (12, 1)):
        return K4Mul1DecodePolicy()

    # 1. ERNIE 5.5 Flash (preserve exact fc7e7a80 SASS on both SM120 & SM121).
    #    Original W4A16MixedTrellisSM120K4Decode did not gate ernie_sm120 on
    #    `not compact_weights` (unlike SM121 decode and WS), so compact ERNIE
    #    shards on SM120 retain ernie55f_sm120 tuning.
    if _is_ernie55f_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        compact_weights=compact_weights,
        allow_compact=(cc == (12, 0)),
    ):
        if cc == (12, 1):
            return K4Mul1DecodePolicy(
                profile_id="ernie55f_sm121",
                is_ernie_sm121=True,
                enable_k4_decode=(full_rotation_output_dtype in ("fp32", "bf16")),
                preserve_parent_shared_words=True,
                use_bw_aw_decode=True,
                use_branchless_rot=True,
                use_act_l2_evict=True,
                sync_before_poll_and_epilogue=True,
                static_persistent_dispatch=True,
                keep_l2_small_m1=True,
                wait_nanosleep=16,
                rot_splits_m1=4,
                rot_splits_other=2,
            )
        is_tp1 = int(intermediate_size) >= 2048
        return K4Mul1DecodePolicy(
            profile_id="ernie55f_sm120",
            is_ernie_sm120=True,
            enable_k4_decode=(int(tier1_bits) in (5, 6)),
            use_branchless_rot=True,
            static_persistent_dispatch=True,
            sm120_persistent_stages=3,
            sm120_persistent_ctas_per_sm=4 if is_tp1 else 3,
            sm120_min_blocks_per_mp=True,
            sm120_rot_splits_m1=8 if is_tp1 else 4,
            sm120_rot_splits_other=4,
            sm120_rot_nanosleep=16,
            sm120_fc2_wait_nanosleep=32,
            sm120_medm_fc1_stages=2,
            sm120_medm_direct_prerot=True,
        )

    if _POLICY_MODE.get() == "legacy":
        return K4Mul1DecodePolicy()

    decode_override = _DECODE_POLICY_OVERRIDE.get()

    # 2. GLM 5.3 Flash MUL1: bits=(3, 4), H=4096, I in {256..2048}, k=8, silu clamp=10.
    #    Qualified on SM121 (SM120 deferred). static_persistent_dispatch=False so
    #    cap=80 serves live M=2..16 via persistent decode (matching Exl3RowPolicy).
    if cc == (12, 1) and _is_glmf_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        pol = K4Mul1DecodePolicy(
            profile_id="glmf_mul1_sm121",
            enable_k4_decode=(full_rotation_output_dtype in ("fp32", "bf16")),
            preserve_parent_shared_words=True,
            use_bw_aw_decode=False,
            use_branchless_rot=True,
            use_act_l2_evict=True,
            sync_before_poll_and_epilogue=True,
            static_persistent_dispatch=False,
            keep_l2_small_m1=False,
            wait_nanosleep=64,
            rot_splits_m1=4,
            rot_splits_other=4,
        )
        return replace(pol, **decode_override) if decode_override else pol

    # 3. Hy4-flash MUL1: bits=(4, 5), H=1536, I in {256, 384, 768, 1536}, k=16,
    #    silu clamp=10. Qualified on SM121 (SM120 deferred).
    if cc == (12, 1) and _is_hy4f_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        pol = K4Mul1DecodePolicy(
            profile_id="hy4f_mul1_sm121",
            enable_k4_decode=(full_rotation_output_dtype in ("fp32", "bf16")),
            preserve_parent_shared_words=True,
            use_bw_aw_decode=False,
            use_branchless_rot=True,
            use_act_l2_evict=True,
            sync_before_poll_and_epilogue=True,
            static_persistent_dispatch=False,
            keep_l2_small_m1=(int(intermediate_size) <= 512),
            wait_nanosleep=64,
            rot_splits_m1=3,
            rot_splits_other=1,
        )
        return replace(pol, **decode_override) if decode_override else pol

    # 4. GLM 5.3 Flash MUL1 on SM120: admit (3, 4) MUL1 into W4A16MixedTrellisSM120K4Decode.
    #    max_bits=4 fits 4 pipeline stages at 3 CTAs/SM (beating 3 stages by +15..17%
    #    at M=1 on both TP2 I=1024 and TP1 I=2048). Keep static_persistent_dispatch=False
    #    so cap=80 serves M=2..16 via persistent decode and M=17..80 via medm prerot
    #    (preserving CuteAFD Exl3RowPolicy).
    if cc == (12, 0) and _is_glmf_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        pol = K4Mul1DecodePolicy(
            profile_id="glmf_mul1_sm120",
            enable_k4_decode=(full_rotation_output_dtype in ("fp32", "bf16")),
            use_branchless_rot=True,
            static_persistent_dispatch=False,
            sm120_persistent_stages=4,
            sm120_persistent_ctas_per_sm=3,
            sm120_min_blocks_per_mp=True,
            sm120_rot_splits_m1=8,
            sm120_rot_splits_other=4,
            sm120_rot_nanosleep=16,
            sm120_fc2_wait_nanosleep=32,
            sm120_medm_fc1_stages=3,
            sm120_medm_direct_prerot=False,
        )
        return replace(pol, **decode_override) if decode_override else pol

    # 5. Hy4-flash MUL1 on SM120: tune W4A16MixedTrellisSM120K4Decode.
    #    Keep 4 pipeline stages @ 3 CTAs/SM + rot_splits_m1=3 (4 H128 blocks/CTA
    #    = 100% warp utilization for H=1536) across all shards: preserves HBM
    #    latency hiding on wide TP1 (I=1536) while winning +4.5..7.4% at M=1
    #    via branchless rotation, min_blocks_per_mp, and shorter wait sleeps.
    if cc == (12, 0) and _is_hy4f_mul1_shape(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tier0_bits=tier0_bits,
        tier1_bits=tier1_bits,
        codebook=codebook,
        activation=activation,
        has_swiglu_limit=has_swiglu_limit,
        compact_weights=compact_weights,
    ):
        pol = K4Mul1DecodePolicy(
            profile_id="hy4f_mul1_sm120",
            enable_k4_decode=(full_rotation_output_dtype in ("fp32", "bf16")),
            use_branchless_rot=True,
            static_persistent_dispatch=False,
            sm120_persistent_stages=4,
            sm120_persistent_ctas_per_sm=3,
            sm120_min_blocks_per_mp=True,
            sm120_rot_splits_m1=3,
            sm120_rot_splits_other=3,
            sm120_rot_nanosleep=16,
            sm120_fc2_wait_nanosleep=32,
            sm120_medm_fc1_stages=2,
            sm120_medm_direct_prerot=False,
        )
        return replace(pol, **decode_override) if decode_override else pol

    # 6. FITQ (4, 6) routed experts: admit into persistent small-M / med-M decode
    #    on both SM120 and SM121 with strictly static capacity/device dispatch
    #    (never branching on live active_m -> strict spec==decode prefix invariance).
    if (
        str(codebook).strip().lower() == FITQ
        and (int(tier0_bits), int(tier1_bits)) == (4, 6)
        and not compact_weights
    ):
        if cc == (12, 0):
            pol = K4Mul1DecodePolicy(
                profile_id="fitq_k46_sm120",
                enable_k4_decode=(full_rotation_output_dtype in ("fp32", "bf16")),
                use_branchless_rot=True,
                static_persistent_dispatch=True,
                sm120_min_blocks_per_mp=True,
                sm120_rot_nanosleep=16,
                sm120_fc2_wait_nanosleep=32,
                sm120_medm_direct_prerot=True,
            )
            return replace(pol, **decode_override) if decode_override else pol
        pol = K4Mul1DecodePolicy(
            profile_id="fitq_k46_sm121",
            enable_k4_decode=(full_rotation_output_dtype in ("fp32", "bf16")),
            preserve_parent_shared_words=True,
            use_bw_aw_decode=False,
            use_branchless_rot=True,
            use_act_l2_evict=True,
            sync_before_poll_and_epilogue=True,
            static_persistent_dispatch=True,
            keep_l2_small_m1=False,
            wait_nanosleep=32,
        )
        return replace(pol, **decode_override) if decode_override else pol

    return K4Mul1DecodePolicy()


def resolve_k4_mul1_topk_sum_policy(
    *,
    m: int,
    topk: int,
    hidden_size: int,
    full_rotation: bool,
    full_rotation_output_dtype: str,
    coupled_hadamard: bool,
    reply_format: int,
    row_addresses: bool,
    capability: tuple[int, int] | None = None,
) -> K4Mul1TopKSumPolicy:
    """Resolve static TopK-sum specialization flags."""
    if not full_rotation or coupled_hadamard or int(reply_format) != 0 or row_addresses:
        return K4Mul1TopKSumPolicy()
    cc = _resolve_capability(capability)
    if cc not in ((12, 0), (12, 1)):
        return K4Mul1TopKSumPolicy()

    if (
        int(topk) == 10
        and int(hidden_size) == 2048
        and str(full_rotation_output_dtype) == "fp32"
    ):
        if cc == (12, 1):
            return K4Mul1TopKSumPolicy(
                profile_id="ernie55f_sm121",
                is_ernie_sm121=True,
                pdl_legacy_prefetch=(int(m) > 16 and int(m) <= 80),
                pdl_10w=(int(m) <= 16),
                pdl_disable_1warp=True,
            )
        return K4Mul1TopKSumPolicy(
            profile_id="ernie55f_sm120",
            is_ernie_sm120=True,
            pdl_legacy_prefetch=(int(m) > 16 and int(m) <= 80),
            pdl_10w=(int(m) <= 16),
            pdl_disable_1warp=False,
        )

    if _POLICY_MODE.get() == "legacy":
        return K4Mul1TopKSumPolicy()

    return K4Mul1TopKSumPolicy()
