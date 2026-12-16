"""Preparation of canonical ``b12x_trellis`` MoE checkpoint tensors."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    build_projection_tiered_maps,
)
from b12x.moe._shared.kernels.w4a16.prepare import (
    PreparedW4A16MoeWeights,
    _coupled_rotation_signs,
    _finalize_prepared_trellis_weights,
    prepare_trellis256_moe_weights,
    resolve_exl3_checkpoint_codebook,
)

from .config import (
    RateGranularity,
    ScaleGranularity,
    TrellisCodebook,
    TrellisConfig,
    TrellisScaleFactorsConfig,
)
from .weights import ScaleFactors, TrellisWeights


_ATOM_CHANNELS = 32
_PROJECTIONS = 3
_CANONICAL_TIERS = (3, 4, 5)


@dataclass(frozen=True)
class ProjectionTrellisTierWeights:
    """One native MCG tier with projection-tight expert membership.

    ``w13`` stores the gate members followed immediately by the up members;
    ``w2`` stores the down members.  The membership tuples preserve the global
    expert IDs represented by those compact physical slots.  This is also the
    direct preparation boundary for projection-major EXL3 checkpoints, so an
    integration can load straight into the final tier allocations.
    """

    bits: int
    w13: torch.Tensor
    w2: torch.Tensor
    gate_experts: tuple[int, ...]
    up_experts: tuple[int, ...]
    down_experts: tuple[int, ...]


@dataclass(frozen=True)
class PreparedProjectionTrellisWeights:
    """Prepared two- or three-tier MCG weights and descriptor tables."""

    tiers: tuple[PreparedW4A16MoeWeights, ...]
    global_to_combined: torch.Tensor
    descriptor_map: torch.Tensor
    rotations: MixedTrellisRotations
    gate_counts: tuple[int, ...]
    up_counts: tuple[int, ...]
    tier_bits: tuple[int, ...]
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    w13_global_scale: torch.Tensor
    w2_global_scale: torch.Tensor
    workspace: torch.Tensor
    hidden_size: int
    intermediate_size: int
    num_experts: int
    params_dtype: torch.dtype
    source_format: str = "b12x_trellis"
    w13_layout: str = "trellis_t256_proj"
    weight_layout: str = "trellis_mixed3"
    scale_format: str = "e4m3_k32"
    trellis_codebook: str = "mcg"


def _projection_tier_bits(
    native_tiers: tuple[ProjectionTrellisTierWeights, ...],
    *,
    codebook: str = "mcg",
) -> tuple[int, ...]:
    """Validate and return one ordered consecutive MCG/MUL1 rate family."""

    tier_bits = tuple(int(tier.bits) for tier in native_tiers)
    allowed = (2, 3, 4, 5, 6, 25) if codebook == "mul1" else (2, 3, 4, 5, 6)
    if len(set(tier_bits)) != len(native_tiers) or any(
        bit not in allowed for bit in tier_bits
    ):
        raise ValueError(
            "projection-mixed MCG tiers must be distinct K2..K6 values"
        )
    if 25 in tier_bits:
        # Half-rate MUL1 K=2.5 (key 25) pairs cleanly with adjacent K2/K3 tiers.
        if tier_bits not in ((2, 25), (25, 3), (2, 25, 3)):
            raise ValueError(
                "projection-mixed MUL1 K2.5 tiers must be ordered adjacent tiers "
                "(2, 25), (25, 3), or (2, 25, 3)"
            )
        return tier_bits
    if tuple(sorted(tier_bits)) != tier_bits or any(
        right != left + 1 for left, right in zip(tier_bits, tier_bits[1:])
    ):
        raise ValueError("projection-mixed MCG tiers must be consecutive and ordered")
    return tier_bits


def _coalesce_payloads(
    tensors: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Place differently shaped tier payloads in one canonical allocation."""

    if not tensors:
        raise ValueError("at least one tier payload is required")
    combined = torch.cat(tuple(tensor.reshape(-1) for tensor in tensors)).contiguous()
    views: list[torch.Tensor] = []
    cursor = 0
    for tensor in tensors:
        count = tensor.numel()
        views.append(combined.narrow(0, cursor, count).view_as(tensor))
        cursor += count
    return combined, tuple(views)


def _require_cuda_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return tensor


def _selected_scale_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
) -> torch.Tensor:
    return _require_cuda_tensor(
        tensor, name=name, dtype=torch.float16, device=device
    )


def _validate_factor_presence(
    factors: ScaleFactors,
    declaration: TrellisScaleFactorsConfig,
    *,
    name: str,
) -> None:
    if declaration.gains is ScaleGranularity.NONE:
        if factors.gains is not None:
            raise ValueError(f"{name}.gains is declared 'none' but a tensor was supplied")
    elif factors.gains is None:
        raise ValueError(f"{name}.gains requires a tensor")


def _expert_axis(granularity: ScaleGranularity) -> bool:
    return granularity is ScaleGranularity.PER_EXPERT


def _effective_input_scales(
    factors: ScaleFactors,
    declaration: TrellisScaleFactorsConfig,
    *,
    num_experts: int,
    hidden_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_factor_presence(factors, declaration, name="input_scales")
    vectors = _selected_scale_tensor(
        factors.vectors, name="input_scales.vectors", device=device
    )
    vector_experts = num_experts if _expert_axis(declaration.vectors) else 1
    if vector_experts == 1:
        if tuple(vectors.shape) == (hidden_size,):
            vectors = vectors.reshape(1, 1, hidden_size)
        elif tuple(vectors.shape) == (2, hidden_size):
            vectors = vectors.reshape(1, 2, hidden_size)
        else:
            raise ValueError(
                "selected input scale vectors must be fp16 [H] or [2,H]"
            )
    else:
        if tuple(vectors.shape) == (num_experts, hidden_size):
            vectors = vectors.reshape(num_experts, 1, hidden_size)
        elif tuple(vectors.shape) != (num_experts, 2, hidden_size):
            raise ValueError(
                "per-expert input scale vectors must be fp16 [E,H] or [E,2,H]"
            )

    gains = factors.gains
    if gains is None:
        effective = vectors
    else:
        gains = _selected_scale_tensor(
            gains, name="input_scales.gains", device=device
        )
        gain_experts = num_experts if _expert_axis(declaration.gains) else 1
        allowed = (
            {(), (1,), (2,)}
            if gain_experts == 1
            else {(num_experts,), (num_experts, 2)}
        )
        if tuple(gains.shape) not in allowed:
            raise ValueError(
                f"selected input scale gains must have one of {sorted(allowed)}"
            )
        if gains.ndim == 0:
            gains = gains.reshape(1, 1)
        elif gains.ndim == 1:
            gains = gains.reshape(gain_experts, 1)
        effective = vectors * gains.unsqueeze(-1)

    if int(effective.shape[0]) not in (1, num_experts):
        effective = effective.expand(num_experts, -1, -1)
    if int(effective.shape[1]) == 1:
        shared = effective[:, 0].contiguous()
        return shared, shared
    return effective[:, 0].contiguous(), effective[:, 1].contiguous()


def _effective_intermediate_scales(
    factors: ScaleFactors,
    declaration: TrellisScaleFactorsConfig,
    *,
    num_experts: int,
    intermediate_size: int,
    device: torch.device,
) -> torch.Tensor:
    _validate_factor_presence(
        factors, declaration, name="intermediate_scales"
    )
    vectors = _selected_scale_tensor(
        factors.vectors, name="intermediate_scales.vectors", device=device
    )
    if _expert_axis(declaration.vectors):
        expected = (num_experts, 3, intermediate_size)
        if tuple(vectors.shape) != expected:
            raise ValueError(
                f"per-expert intermediate scale vectors must be fp16 {expected}"
            )
    else:
        expected = (3, intermediate_size)
        if tuple(vectors.shape) != expected:
            raise ValueError(
                f"selected intermediate scale vectors must be fp16 {expected}"
            )
        vectors = vectors.unsqueeze(0)

    gains = factors.gains
    if gains is not None:
        gains = _selected_scale_tensor(
            gains, name="intermediate_scales.gains", device=device
        )
        if _expert_axis(declaration.gains):
            if tuple(gains.shape) == (num_experts,):
                gains = gains.reshape(num_experts, 1)
            elif tuple(gains.shape) != (num_experts, 3):
                raise ValueError(
                    "per-expert intermediate gains must be fp16 [E] or [E,3]"
                )
        else:
            if gains.ndim == 0 or tuple(gains.shape) == (1,):
                gains = gains.reshape(1, 1)
            elif tuple(gains.shape) == (3,):
                gains = gains.reshape(1, 3)
            else:
                raise ValueError(
                    "selected intermediate gains must be fp16 [1] or [3]"
                )
        vectors = vectors * gains.unsqueeze(-1)
    return vectors.expand(num_experts, -1, -1).contiguous()


def _effective_output_scales(
    factors: ScaleFactors,
    declaration: TrellisScaleFactorsConfig,
    *,
    num_experts: int,
    hidden_size: int,
    device: torch.device,
) -> torch.Tensor:
    _validate_factor_presence(factors, declaration, name="output_scales")
    vectors = _selected_scale_tensor(
        factors.vectors, name="output_scales.vectors", device=device
    )
    if _expert_axis(declaration.vectors):
        expected = (num_experts, hidden_size)
        if tuple(vectors.shape) != expected:
            raise ValueError(f"per-expert output scale vectors must be fp16 {expected}")
    else:
        expected = (hidden_size,)
        if tuple(vectors.shape) != expected:
            raise ValueError(f"selected output scale vectors must be fp16 {expected}")
        vectors = vectors.unsqueeze(0)

    gains = factors.gains
    if gains is not None:
        gains = _selected_scale_tensor(
            gains, name="output_scales.gains", device=device
        )
        if _expert_axis(declaration.gains):
            if tuple(gains.shape) != (num_experts,):
                raise ValueError("per-expert output gains must be fp16 [E]")
            gains = gains.reshape(num_experts, 1)
        else:
            if gains.numel() != 1:
                raise ValueError("selected output gains must contain one fp16 value")
            gains = gains.reshape(1, 1)
        vectors = vectors * gains
    return vectors.contiguous()


def _local_rate_matrix(
    config: TrellisConfig,
    rate: torch.Tensor,
    *,
    num_experts: int,
    device: torch.device,
) -> torch.Tensor:
    _require_cuda_tensor(rate, name="rate", dtype=torch.uint8, device=device)
    if config.rate.group_size is not None:
        raise NotImplementedError(
            "grouped trellis rates are represented by the format but are not "
            "implemented by the fused MoE runtime"
        )
    granularity = config.rate.granularity
    if granularity in (RateGranularity.UNIFORM, RateGranularity.PER_LAYER):
        if rate.numel() != 1:
            raise ValueError("selected uniform/per-layer rate must contain one byte")
        return rate.reshape(1, 1).expand(num_experts, _PROJECTIONS)
    if granularity is RateGranularity.PER_EXPERT:
        if tuple(rate.shape) != (num_experts,):
            raise ValueError(f"selected per-expert rate must be uint8[{num_experts}]")
        return rate.reshape(num_experts, 1).expand(-1, _PROJECTIONS)
    expected = (num_experts, _PROJECTIONS)
    if tuple(rate.shape) != expected:
        raise ValueError(
            f"selected per-expert-projection rate must be uint8{expected}"
        )
    return rate


def _symmetric_bits(config: TrellisConfig, rates: torch.Tensor) -> torch.Tensor:
    host = rates.detach().cpu().to(torch.int64)
    low = host & 0x0F
    high = host >> 4
    if not torch.equal(low, high):
        raise ValueError(
            "fused MoE trellis rates must encode symmetric K values (0xKK)"
        )
    if config.codebook in (TrellisCodebook.MCG, TrellisCodebook.MUL1):
        allowed = (3, 4, 5)
    elif config.codebook is TrellisCodebook.SQG_E4M3:
        allowed = (3,)
    else:
        raise NotImplementedError(
            "sqg_fp16 is represented by the v2 format but is not implemented "
            "by the config-only fused MoE planner"
        )
    if any(int(value) not in allowed for value in low.reshape(-1).tolist()):
        raise ValueError(
            f"{config.codebook.value} fused MoE rates must use K{allowed}; "
            f"observed {sorted(set(low.reshape(-1).tolist()))}"
        )
    return low


def _matrix_section_bytes(hidden_size: int, bits: int) -> int:
    return (hidden_size // 16) * 64 * int(bits)


def _bundle_offsets(bits: torch.Tensor, hidden_size: int) -> list[list[int]]:
    offsets: list[list[int]] = []
    cursor = 0
    for expert in range(int(bits.shape[0])):
        expert_offsets = []
        for projection in range(_PROJECTIONS):
            expert_offsets.append(cursor)
            cursor += _matrix_section_bytes(
                hidden_size, int(bits[expert, projection])
            )
        offsets.append(expert_offsets)
    return offsets


def _projection_native(
    atoms: torch.Tensor,
    *,
    experts: list[int],
    projection: int,
    bits: int,
    offsets: list[list[int]],
    hidden_size: int,
    fc1: bool,
) -> torch.Tensor:
    slots = int(atoms.shape[0])
    hidden_tiles = hidden_size // 16
    section = _matrix_section_bytes(hidden_size, bits)
    if not experts:
        if fc1:
            return torch.zeros(
                (1, hidden_tiles, slots, 16 * bits),
                dtype=torch.int16,
                device=atoms.device,
            )
        return torch.zeros(
            (1, 2 * slots, hidden_tiles, 16 * bits),
            dtype=torch.int16,
            device=atoms.device,
        )
    sections = torch.stack(
        tuple(
            atoms[:, offsets[expert][projection] : offsets[expert][projection] + section]
            for expert in experts
        ),
        dim=1,
    )
    words = sections.contiguous().view(torch.int16).reshape(
        slots, len(experts), 2, hidden_tiles, 16 * bits
    )
    if fc1:
        return words.permute(1, 3, 0, 2, 4).reshape(
            len(experts), hidden_tiles, 2 * slots, 16 * bits
        )
    return words.permute(1, 0, 2, 3, 4).reshape(
        len(experts), 2 * slots, hidden_tiles, 16 * bits
    )


def _coupled_rows(
    values: torch.Tensor,
    draws: torch.Tensor,
    *,
    intermediate_size: int,
    device: torch.device,
) -> torch.Tensor:
    draws_host = draws.detach().cpu()
    signs = torch.empty(
        (int(values.shape[0]), 3 * intermediate_size), dtype=torch.float16
    )
    for draw in sorted(set(int(value) for value in draws_host.tolist())):
        if not 0 <= draw < 8:
            raise ValueError("expert_transform_draws values must be in 0..7")
        rows = torch.nonzero(draws_host == draw, as_tuple=False).flatten()
        pre = _coupled_rotation_signs(2 * intermediate_size, draw=draw, axis=1)
        post = _coupled_rotation_signs(intermediate_size, draw=draw, axis=2)
        signs.index_copy_(
            0,
            rows,
            torch.cat((pre, post)).to(torch.float16).expand(rows.numel(), -1),
        )
    return torch.cat((values, signs.to(device=device)), dim=1).contiguous()


def _uniform_prepared(
    config: TrellisConfig,
    weights: TrellisWeights,
    bits: torch.Tensor,
    *,
    activation: str,
    params_dtype: torch.dtype,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    intermediate: torch.Tensor,
    down_svh: torch.Tensor,
) -> PreparedW4A16MoeWeights:
    unique = sorted(set(bits.reshape(-1).tolist()))
    if len(unique) != 1:
        raise ValueError("uniform trellis preparation requires one K value")
    bit = int(unique[0])
    offsets = _bundle_offsets(bits, hidden_size)
    experts = list(range(num_experts))
    gate = _projection_native(
        weights.atoms,
        experts=experts,
        projection=0,
        bits=bit,
        offsets=offsets,
        hidden_size=hidden_size,
        fc1=True,
    )
    up = _projection_native(
        weights.atoms,
        experts=experts,
        projection=1,
        bits=bit,
        offsets=offsets,
        hidden_size=hidden_size,
        fc1=True,
    )
    down = _projection_native(
        weights.atoms,
        experts=experts,
        projection=2,
        bits=bit,
        offsets=offsets,
        hidden_size=hidden_size,
        fc1=False,
    )
    prepared = prepare_trellis256_moe_weights(
        w13=torch.stack((gate, up)),
        w2=down,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        activation=activation,
        fc1_tile_n=256,
        fc2_tile_n=256,
        # Full-rotation Trellis keeps its rotation tables and internal
        # scratch in FP16 even when the public activation/output contract
        # is BF16, matching b12x_trellis and exl3_trellis_mcg preparation.
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=bit,
        codebook=config.codebook.value,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate.reshape(num_experts, -1),
        down_svh=down_svh,
        tile_config=(64, 256, 64, 256),
    )
    if config.transform.expert.kind == "none":
        if weights.expert_transform_draws is not None:
            raise ValueError(
                "expert_transform_draws is invalid when expert transform is 'none'"
            )
        return prepared
    draws = weights.expert_transform_draws
    if draws is None:
        raise ValueError("coupled_hadamard preparation requires expert_transform_draws")
    _require_cuda_tensor(
        draws,
        name="expert_transform_draws",
        dtype=torch.uint8,
        device=weights.atoms.device,
    )
    if tuple(draws.shape) != (num_experts,):
        raise ValueError(f"expert_transform_draws must be uint8[{num_experts}]")
    if torch.count_nonzero(draws).item():
        raise NotImplementedError(
            "rank-local coupled_hadamard preparation currently requires "
            "all-zero expert_transform_draws"
        )
    assert prepared.trellis is not None
    return replace(
        prepared,
        trellis=replace(
            prepared.trellis,
            coupled_hadamard=True,
            intermediate_rotations=_coupled_rows(
                intermediate.reshape(num_experts, -1),
                draws,
                intermediate_size=intermediate_size,
                device=weights.atoms.device,
            ),
        ),
    )


def _projection_prepared(
    config: TrellisConfig,
    weights: TrellisWeights,
    bits: torch.Tensor,
    *,
    params_dtype: torch.dtype,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    intermediate: torch.Tensor,
    down_svh: torch.Tensor,
    activation: str,
) -> PreparedProjectionTrellisWeights:
    if config.codebook not in (TrellisCodebook.MCG, TrellisCodebook.MUL1):
        raise ValueError(
            "projection-tiered trellis execution requires codebook 'mcg' or 'mul1'"
        )
    if config.transform.expert.kind != "none":
        raise ValueError("projection-tiered trellis execution has no expert transform")
    if weights.expert_transform_draws is not None:
        raise ValueError("expert_transform_draws is invalid without an expert transform")

    offsets = _bundle_offsets(bits, hidden_size)
    memberships = tuple(
        tuple(
            [
                expert
                for expert in range(num_experts)
                if int(bits[expert, projection]) == bit
            ]
            for projection in range(_PROJECTIONS)
        )
        for bit in _CANONICAL_TIERS
    )
    native_tiers: list[ProjectionTrellisTierWeights] = []
    for tier_index, bit in enumerate(_CANONICAL_TIERS):
        gate_ids, up_ids, down_ids = memberships[tier_index]
        gate = _projection_native(
            weights.atoms,
            experts=gate_ids,
            projection=0,
            bits=bit,
            offsets=offsets,
            hidden_size=hidden_size,
            fc1=True,
        )
        up = _projection_native(
            weights.atoms,
            experts=up_ids,
            projection=1,
            bits=bit,
            offsets=offsets,
            hidden_size=hidden_size,
            fc1=True,
        )
        down = _projection_native(
            weights.atoms,
            experts=down_ids,
            projection=2,
            bits=bit,
            offsets=offsets,
            hidden_size=hidden_size,
            fc1=False,
        )
        if gate_ids or up_ids:
            w13 = torch.cat(
                tuple(
                    value
                    for value, ids in ((gate, gate_ids), (up, up_ids))
                    if ids
                )
            ).contiguous()
        else:
            w13 = gate
        native_tiers.append(
            ProjectionTrellisTierWeights(
                bits=bit,
                w13=w13,
                w2=down,
                gate_experts=tuple(gate_ids),
                up_experts=tuple(up_ids),
                down_experts=tuple(down_ids),
            )
        )
    return prepare_projection_native_trellis_weights(
        tuple(native_tiers),  # type: ignore[arg-type]
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate.reshape(num_experts, -1),
        down_svh=down_svh,
        activation=activation,
        params_dtype=params_dtype,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        codebook=config.codebook.value,
    )


def prepare_projection_native_trellis_weights(
    native_tiers: tuple[ProjectionTrellisTierWeights, ...],
    *,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    intermediate_rotations: torch.Tensor,
    down_svh: torch.Tensor,
    activation: str,
    params_dtype: torch.dtype,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    codebook: str | int | None = None,
    mcg: torch.Tensor | int | None = None,
    mul1: torch.Tensor | int | None = None,
) -> PreparedProjectionTrellisWeights:
    """Wrap two or three projection-native MCG/MUL1 tiers without conversion."""

    normalized_codebook = resolve_exl3_checkpoint_codebook(
        mcg=mcg,
        mul1=mul1,
        codebook=codebook,
        default="mcg",
    )
    if normalized_codebook not in ("mcg", "mul1"):
        raise ValueError(
            "projection-mixed Trellis requires codebook 'mcg' or 'mul1', "
            f"got {normalized_codebook!r}"
        )
    if len(native_tiers) not in (2, 3):
        raise ValueError("projection-mixed Trellis requires two or three tiers")
    tier_bits = _projection_tier_bits(native_tiers, codebook=normalized_codebook)
    device = native_tiers[0].w13.device
    if any(tier.w13.device != device or tier.w2.device != device for tier in native_tiers):
        raise ValueError("projection-mixed tier payloads must share one device")

    memberships = tuple(
        (tier.gate_experts, tier.up_experts, tier.down_experts)
        for tier in native_tiers
    )
    for projection, membership_index in (("gate", 0), ("up", 1), ("down", 2)):
        flattened = [
            expert
            for tier_memberships in memberships
            for expert in tier_memberships[membership_index]
        ]
        if sorted(flattened) != list(range(num_experts)):
            raise ValueError(
                f"projection-mixed {projection} memberships must partition 0..{num_experts - 1}"
            )

    dummy_scale = torch.zeros(4, dtype=torch.uint8, device=device)
    shared_workspace: torch.Tensor | None = None
    prepared_tiers: list[PreparedW4A16MoeWeights] = []
    for native in native_tiers:
        prepared = _finalize_prepared_trellis_weights(
            context=(
                f"{normalized_codebook.upper()} K{native.bits} "
                "projection-tier preparation"
            ),
            device=device,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            params_dtype=params_dtype,
            w13=native.w13,
            w2=native.w2,
            gate_suh=gate_suh,
            up_suh=up_suh,
            intermediate_rotations=intermediate_rotations,
            down_svh=down_svh,
            rotation_columns=3 * intermediate_size,
            tile_config=(128, 128, 128, 128),
            required_fc1_tile_n=128,
            dummy_scale=dummy_scale,
            workspace=shared_workspace,
            codebook=normalized_codebook,
            trellis_bits=native.bits,
            fc1_pair_kind=None,
            fc2_pair_kind=None,
            fc1_pair_modes=None,
            fc2_pair_modes=None,
        )
        if shared_workspace is None:
            shared_workspace = prepared.workspace
        prepared_tiers.append(
            replace(
                prepared,
                w2_global_scale=torch.ones(
                    (max(len(native.down_experts), 1),),
                    dtype=torch.float32,
                    device=device,
                ),
            )
        )

    combined_w13, tier_w13 = _coalesce_payloads(
        tuple(tier.w13 for tier in prepared_tiers)
    )
    combined_w2, tier_w2 = _coalesce_payloads(
        tuple(tier.w2 for tier in prepared_tiers)
    )
    tier_tuple = tuple(
        replace(tier, w13=w13, w2=w2)
        for tier, w13, w2 in zip(
            prepared_tiers, tier_w13, tier_w2, strict=True
        )
    )
    assert len(tier_tuple) == len(native_tiers)

    tier_id_by_bit = {bit: index for index, bit in enumerate(tier_bits)}
    tiers_by_projection = []
    for membership_index in range(3):
        assigned = [-1] * num_experts
        for native in native_tiers:
            for expert in (
                native.gate_experts,
                native.up_experts,
                native.down_experts,
            )[membership_index]:
                assigned[expert] = tier_id_by_bit[native.bits]
        tiers_by_projection.append(assigned)
    route, descriptor = build_projection_tiered_maps(
        tiers_by_projection[0],
        tiers_by_projection[1],
        tiers_by_projection[2],
        tier_slots=(num_experts,) * len(native_tiers),
        device=device,
    )
    broadcast_input = int(gate_suh.shape[0]) == 1
    broadcast_output = int(down_svh.shape[0]) == 1
    rotations = MixedTrellisRotations(
        intermediate=torch.cat(
            (intermediate_rotations,) * len(native_tiers), dim=0
        ).contiguous(),
        gate_suh=(
            gate_suh
            if broadcast_input
            else torch.cat((gate_suh,) * len(native_tiers), dim=0).contiguous()
        ),
        up_suh=(
            up_suh
            if broadcast_input
            else torch.cat((up_suh,) * len(native_tiers), dim=0).contiguous()
        ),
        down_svh=(
            down_svh
            if broadcast_output
            else torch.cat((down_svh,) * len(native_tiers), dim=0).contiguous()
        ),
    )
    gate_counts = tuple(len(tier.gate_experts) for tier in native_tiers)
    up_counts = tuple(len(tier.up_experts) for tier in native_tiers)
    return PreparedProjectionTrellisWeights(
        tiers=tier_tuple,  # type: ignore[arg-type]
        global_to_combined=route,
        descriptor_map=descriptor,
        rotations=rotations,
        gate_counts=gate_counts,
        up_counts=up_counts,
        tier_bits=tier_bits,
        w13=combined_w13,
        w2=combined_w2,
        w13_scale=dummy_scale,
        w2_scale=dummy_scale,
        w13_global_scale=tier_tuple[0].w13_global_scale,
        w2_global_scale=torch.cat(
            tuple(tier.w2_global_scale for tier in tier_tuple)
        ).contiguous(),
        workspace=tier_tuple[0].workspace,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        params_dtype=params_dtype,
        trellis_codebook=normalized_codebook,
    )


def prepare_trellis_weights(
    config: TrellisConfig,
    weights: TrellisWeights,
    *,
    activation: str,
    params_dtype: torch.dtype,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> PreparedW4A16MoeWeights | PreparedProjectionTrellisWeights:
    """Prepare one rank-local canonical Trellis MoE layer."""

    atoms = weights.atoms
    if atoms.dtype != torch.uint8:
        raise TypeError(f"atoms must be torch.uint8, got {atoms.dtype}")
    if atoms.device.type != "cuda":
        raise ValueError("trellis preparation requires CUDA-resident atoms")
    if atoms.ndim != 2 or not atoms.is_contiguous():
        raise ValueError("atoms must be contiguous uint8 [I_local/32,row_stride]")
    if int(atoms.shape[0]) * _ATOM_CHANNELS != intermediate_size:
        raise ValueError(
            "atoms first dimension must equal intermediate_size/32: "
            f"got {int(atoms.shape[0])} rows for I={intermediate_size}"
        )
    if config.transform.projection.kind != "scaled_hadamard" or (
        config.transform.projection.block_size != 128
    ):
        raise NotImplementedError(
            "fused MoE trellis preparation implements scaled_hadamard(128)"
        )

    device = atoms.device
    rates = _local_rate_matrix(
        config, weights.rate, num_experts=num_experts, device=device
    )
    bits = _symmetric_bits(config, rates)
    offsets = _bundle_offsets(bits, hidden_size)
    required_row_bytes = max(
        offset
        + _matrix_section_bytes(hidden_size, int(bits[expert, projection]))
        for expert, expert_offsets in enumerate(offsets)
        for projection, offset in enumerate(expert_offsets)
    )
    if int(atoms.shape[1]) != required_row_bytes:
        raise ValueError(
            f"atoms row_stride={int(atoms.shape[1])} does not match the "
            f"canonical projection payload ({required_row_bytes} bytes)"
        )

    scale = config.scale
    gate_suh, up_suh = _effective_input_scales(
        weights.input_scales,
        scale.input_scales,
        num_experts=num_experts,
        hidden_size=hidden_size,
        device=device,
    )
    intermediate = _effective_intermediate_scales(
        weights.intermediate_scales,
        scale.intermediate_scales,
        num_experts=num_experts,
        intermediate_size=intermediate_size,
        device=device,
    )
    down_svh = _effective_output_scales(
        weights.output_scales,
        scale.output_scales,
        num_experts=num_experts,
        hidden_size=hidden_size,
        device=device,
    )

    if config.codebook not in (TrellisCodebook.MCG, TrellisCodebook.MUL1) or (
        config.rate.granularity is not RateGranularity.PER_EXPERT_PROJECTION
    ):
        return _uniform_prepared(
            config,
            weights,
            bits,
            activation=activation,
            params_dtype=params_dtype,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gate_suh=gate_suh,
            up_suh=up_suh,
            intermediate=intermediate,
            down_svh=down_svh,
        )
    return _projection_prepared(
        config,
        weights,
        bits,
        params_dtype=params_dtype,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate=intermediate,
        down_svh=down_svh,
        activation=activation,
    )


__all__ = [
    "PreparedProjectionTrellisWeights",
    "ProjectionTrellisTierWeights",
    "prepare_projection_native_trellis_weights",
    "prepare_trellis_weights",
]
