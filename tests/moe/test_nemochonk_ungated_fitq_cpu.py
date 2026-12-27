"""CPU-only contract tests for NemoChonk ungated clamped_relu2 + FITQ 2.0."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.kernels.activations import (
    CLAMPED_RELU2,
    CLAMPED_RELU2_DEFAULT_LIMIT,
    SUPPORTED_MOE_ACTIVATIONS,
    is_gated_moe_activation,
    moe_activation_w1_rows,
    normalize_moe_activation,
    normalize_swiglu_limit_for_activation,
)
from b12x.moe._shared.kernels.reference import _apply_ungated_activation
from b12x.moe._shared.kernels.w4a16.host import validate_activation as w4a16_validate_activation
from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import resolve_k4_mul1_ws_policy
from b12x.moe._shared.kernels.w4a16.kernel import (
    W4A16ActivationKernel,
    W4A16FusedMoeKernel,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import W4A16MixedTrellisWSKernel
from b12x.moe._shared.trellis_codebooks import MCG, MUL1, trellis_tile_u32


def _mock_cuda_props(monkeypatch, *, cc: tuple[int, int] = (12, 0), sms: int = 188) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0: cc)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=0: SimpleNamespace(
            major=cc[0],
            minor=cc[1],
            multi_processor_count=sms,
            shared_memory_per_block_optin=101376,
            l2_cache_size=96 * 1024 * 1024 if cc == (12, 0) else 24 * 1024 * 1024,
        ),
    )


def _base_ungated_fitq_moe_kwargs(**overrides) -> dict:
    kwargs = dict(
        size_m=16,
        hidden_size=1536,
        intermediate_size=7168,
        num_experts=512,
        top_k=10,
        activation=CLAMPED_RELU2,
        swiglu_limit=None,
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=256,
        fc1_tile_k=64,
        fc2_tile_n=256,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=128,
        element_dtype="fp16",
        fc2_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=10325,
        trellis_codebook="fitq",
        mixed_fitq_row_scales=True,
        intermediate_rotation=True,
        full_rotation=True,
        rotation_input_dtype="bf16",
        broadcast_suh=False,
        direct_topk_routes=False,
        schedule_whole_tiles=True,
        fused_input_rotation=False,
        activation_output_a8=False,
    )
    kwargs.update(overrides)
    return kwargs


def test_clamped_relu2_activation_contract() -> None:
    assert CLAMPED_RELU2 in SUPPORTED_MOE_ACTIVATIONS
    assert normalize_moe_activation("clamped_relu2") == CLAMPED_RELU2
    assert is_gated_moe_activation(CLAMPED_RELU2) is False
    assert moe_activation_w1_rows(CLAMPED_RELU2, 7168) == 7168
    assert normalize_swiglu_limit_for_activation(CLAMPED_RELU2, None) == CLAMPED_RELU2_DEFAULT_LIMIT
    assert normalize_swiglu_limit_for_activation(CLAMPED_RELU2, 8.0) == 8.0
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive and finite"):
            normalize_swiglu_limit_for_activation(CLAMPED_RELU2, bad)
    with pytest.raises(ValueError, match="gated MoE activation"):
        normalize_swiglu_limit_for_activation("relu2", 16.0)
    # Non-rotated FP4 W4A16 host validator continues to fail closed on clamped_relu2.
    with pytest.raises(ValueError, match="W4A16 MoE does not support activation"):
        w4a16_validate_activation(CLAMPED_RELU2)

    # Verify pure-PyTorch reference helper matches exact NemoChonk semantics.
    xs = torch.tensor([-100.0, -1.0, -0.0, 0.0, 0.5, 4.0, 16.0, 100.0, float("nan")], dtype=torch.float32)
    got = _apply_ungated_activation(xs, activation=CLAMPED_RELU2, swiglu_limit=16.0)
    x_bf16 = xs.to(torch.bfloat16).float()
    want = torch.square(torch.relu((16.0 * torch.tanh(x_bf16 / 16.0)).to(torch.bfloat16).float()))
    assert torch.equal(got[:-1], want[:-1])
    assert math.isnan(float(got[-1].item()))
    assert float(got[7].item()) == 256.0  # saturates at 16^2 = 256


def test_ungated_clamped_relu2_and_fitq_constructor_and_cache_keys(monkeypatch) -> None:
    _mock_cuda_props(monkeypatch, cc=(12, 0))
    moe_clamped_16 = W4A16FusedMoeKernel(**_base_ungated_fitq_moe_kwargs())
    moe_clamped_8 = W4A16FusedMoeKernel(**_base_ungated_fitq_moe_kwargs(swiglu_limit=8.0))
    moe_relu2 = W4A16FusedMoeKernel(**_base_ungated_fitq_moe_kwargs(activation="relu2"))
    moe_bcast = W4A16FusedMoeKernel(**_base_ungated_fitq_moe_kwargs(broadcast_suh=True))
    moe_a8 = W4A16FusedMoeKernel(**_base_ungated_fitq_moe_kwargs(activation_output_a8=True))
    moe_mul1 = W4A16FusedMoeKernel(
        **_base_ungated_fitq_moe_kwargs(
            trellis_codebook="mul1",
            trellis_bits=4,
            mixed_fitq_row_scales=False,
        )
    )

    assert moe_clamped_16.activation == CLAMPED_RELU2
    assert moe_clamped_16.activation_is_gated is False
    assert moe_clamped_16.activation_is_clamped_relu2 is True
    assert moe_clamped_16.swiglu_limit == 16.0
    assert moe_clamped_16.fc1_cols == 7168
    assert moe_clamped_16.fc1.fc1_is_gated is False
    assert moe_clamped_16.fc1.epilogue_relu2 is False
    assert moe_clamped_16.fc1.fitq_code == "fitq_q3k2p5"
    assert moe_clamped_16.__cache_key__ != moe_clamped_8.__cache_key__
    assert moe_clamped_16.__cache_key__ != moe_relu2.__cache_key__
    assert moe_clamped_16.__cache_key__ != moe_bcast.__cache_key__
    assert moe_clamped_16.__cache_key__ != moe_a8.__cache_key__
    assert moe_mul1.activation_is_clamped_relu2 is True

    # Fail-closed checks
    with pytest.raises(ValueError, match="W4A16 MoE does not support activation"):
        W4A16ActivationKernel(rows=16, intermediate_size=256, activation=CLAMPED_RELU2)
    with pytest.raises(ValueError, match="W4A16 MoE does not support activation"):
        W4A16FusedMoeKernel(
            **_base_ungated_fitq_moe_kwargs(
                intermediate_rotation=False,
                full_rotation=False,
                trellis_codebook="mul1",
                trellis_bits=4,
                mixed_fitq_row_scales=False,
                w13_layout="packed",
            )
        )
    with pytest.raises(ValueError, match="fc2_dtype='bf16'"):
        W4A16FusedMoeKernel(
            **_base_ungated_fitq_moe_kwargs(
                trellis_codebook="mul1",
                trellis_bits=4,
                mixed_fitq_row_scales=False,
                fc2_dtype="bf16",
            )
        )
    with pytest.raises(ValueError, match="ungated intermediate_rotation"):
        W4A16FusedMoeKernel(
            **_base_ungated_fitq_moe_kwargs(
                trellis_codebook="mul1",
                trellis_bits=4,
                mixed_fitq_row_scales=False,
                broadcast_suh=True,
            )
        )
    with pytest.raises(ValueError, match="ungated intermediate_rotation"):
        W4A16FusedMoeKernel(
            **_base_ungated_fitq_moe_kwargs(
                trellis_codebook="mul1",
                trellis_bits=4,
                mixed_fitq_row_scales=False,
                activation_output_a8=True,
            )
        )


def test_build_projection_tiered_maps_ungated() -> None:
    g2c, desc = build_projection_tiered_maps(
        None,
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        tier_slots=(2, 2),
        device=torch.device("cpu"),
    )
    assert torch.equal(g2c, torch.arange(4, dtype=torch.int32))
    rows = desc.reshape(3, 4).tolist()
    assert rows[0] == [-1, -1, -1, -1]
    assert rows[1] == [0, 512, 1, 513]
    assert rows[2] == [512, 0, 513, 1]
    assert desc._mt_projection_counts == ((0, 0), (2, 2))
    assert desc._mt_fc2_limits == (2, 2)


@pytest.mark.parametrize("cc", [(12, 0), (12, 1)], ids=["sm120", "sm121"])
@pytest.mark.parametrize(
    ("hidden", "inter"),
    [(1536, 7168), (768, 4096)],
    ids=["flash", "nano"],
)
def test_ws_a16_whole_pair_2p5_3p5_constructs_on_sm120_and_sm121(
    monkeypatch, cc: tuple[int, int], hidden: int, inter: int
) -> None:
    _mock_cuda_props(monkeypatch, cc=cc)
    common = _base_ungated_fitq_moe_kwargs(
        size_m=256,
        hidden_size=hidden,
        intermediate_size=inter,
        moe_block_size=64,
        max_m_blocks=512,
    )
    driver = W4A16FusedMoeKernel(**{**common, "num_experts": 512, "trellis_bits": 10325})
    t0 = W4A16FusedMoeKernel(**{**common, "num_experts": 256, "trellis_bits": 10325})
    t1 = W4A16FusedMoeKernel(**{**common, "num_experts": 256, "trellis_bits": 10235})
    ws = W4A16MixedTrellisWSKernel(
        driver=driver,
        tier0=t0,
        tier1=t1,
        max_shared_mem=101376,
        dynamic_tiles=True,
        activations="a16",
    )
    assert ws.ws_q is True
    assert ws.ws_native_stride is True
    assert ws.ws_fused_fc1_act is False
    assert ws.ws_bits == (10325, 10235)
    assert ws.ws_codes == ("fitq_q3k2p5", "fitq_q2k3p5")
    assert ws.shared_words * 4 <= 101376


def test_k4_mul1_policy_ungated_prerot_bytes_uses_single_projection(monkeypatch) -> None:
    _mock_cuda_props(monkeypatch, cc=(12, 0), sms=188)
    # Flash cap=4096, top_k=10, H=1536:
    # - ungated single-proj FP16 = 4096 * 10 * 1536 * 2 = 125.8 MiB <= 128 MiB -> hoisted prerotate!
    # - gated dual-proj FP16 = 251.7 MiB > 128 MiB -> in-tile rotation!
    pol_ungated = resolve_k4_mul1_ws_policy(
        hidden_size=1536,
        intermediate_size=7168,
        top_k=10,
        tier0_bits=10325,
        tier1_bits=10235,
        codebook="fitq",
        activation=CLAMPED_RELU2,
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=4096,
        block=64,
        fitq_q=True,
    )
    pol_gated = resolve_k4_mul1_ws_policy(
        hidden_size=1536,
        intermediate_size=7168,
        top_k=10,
        tier0_bits=10325,
        tier1_bits=10235,
        codebook="fitq",
        activation="silu",
        has_swiglu_limit=False,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=4096,
        block=64,
        fitq_q=True,
    )
    assert pol_ungated.override_prerotate is None
    assert pol_ungated.fused_fc1_act is False
    assert pol_gated.override_prerotate is False


def _make_cpu_bind_fixture(
    *,
    gated: bool,
    codebook: str,
    tier_keys: tuple[int, int],
    up_tiers: tuple[int, ...],
    down_tiers: tuple[int, ...],
    physical_fc2: tuple[int, int],
    hidden: int = 256,
    inter: int = 256,
):
    device = torch.device("cpu")
    gate_tiers = up_tiers if gated else None
    num_experts = len(up_tiers)
    up_counts = (sum(t == 0 for t in up_tiers), sum(t == 1 for t in up_tiers))
    gate_counts = up_counts if gated else (0, 0)
    tier_slots = (max(up_counts[0], 1), max(up_counts[1], 1))
    total_slots = sum(tier_slots)
    g2c, desc = build_projection_tiered_maps(
        gate_tiers, up_tiers, down_tiers, tier_slots=tier_slots, device=device
    )
    dummy_u8 = torch.zeros(4, dtype=torch.uint8, device=device)
    tiers = []
    for tid in (0, 1):
        tile_u32 = trellis_tile_u32(tier_keys[tid])
        proj_stride = (hidden // 16) * (inter // 16) * tile_u32
        w2_stride = (inter // 16) * (hidden // 16) * tile_u32
        fc1_planes = max(gate_counts[tid] + up_counts[tid], 1)
        w13 = torch.zeros(fc1_planes * proj_stride, dtype=torch.int32, device=device)
        w13_gs = torch.ones(tier_slots[tid], dtype=torch.float32, device=device)
        fc2_n = physical_fc2[tid]
        w2 = torch.zeros(fc2_n * w2_stride, dtype=torch.int32, device=device)
        w2_gs = torch.ones(fc2_n, dtype=torch.float32, device=device)
        tiers.append(
            SimpleNamespace(
                num_experts=tier_slots[tid],
                trellis_codebook=codebook,
                w13=w13,
                w2=w2,
                w13_scale=dummy_u8,
                w2_scale=dummy_u8,
                w13_global_scale=w13_gs,
                w2_global_scale=w2_gs,
            )
        )
    rotations = MixedTrellisRotations(
        intermediate=torch.ones(
            (total_slots, (3 if gated else 2) * inter), dtype=torch.float16, device=device
        ),
        gate_suh=(
            torch.ones((total_slots, hidden), dtype=torch.float16, device=device)
            if gated
            else None
        ),
        up_suh=torch.ones((total_slots, hidden), dtype=torch.float16, device=device),
        down_svh=torch.ones((total_slots, hidden), dtype=torch.float16, device=device),
    )
    launch = SimpleNamespace(
        activation="silu" if gated else CLAMPED_RELU2,
        tier0_num_experts=tier_slots[0],
        tier1_num_experts=tier_slots[1],
        tier0_bits=tier_keys[0],
        tier1_bits=tier_keys[1],
        trellis_codebook=codebook,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=2,
        broadcast_suh=False,
        broadcast_svh=False,
        compact_weights=False,
        paired_boundary=None,
        topk_sum=SimpleNamespace(route_num_experts=num_experts),
    )
    return tiers, g2c, desc, rotations, launch, gate_counts, up_counts


@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
@pytest.mark.parametrize(
    ("codebook", "tier_keys"),
    [
        (MUL1, (4, 5)),
        (MCG, (4, 5)),
    ],
    ids=[
        "mul1",
        "mcg",
    ],
)
def test_bind_mixed_trellis_fc2_counts_physical_experts_and_down_bounds(
    monkeypatch,
    gated: bool,
    codebook: str,
    tier_keys: tuple[int, int],
) -> None:
    """binding.fc2_counts uses physical W2 expert counts, supports uneven down tiers,
    and rejects out-of-range down locals."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    hidden = 256

    # 1. Uneven down counts (3, 1) and (1, 3) when FC1 slots are (2, 2).
    for down_tiers, physical_fc2 in (
        ((0, 0, 0, 1), (3, 1)),
        ((1, 1, 1, 0), (1, 3)),
        ((0, 0, 0, 0), (4, 1)),  # empty tier1 with 1 dummy physical W2 expert
        ((1, 1, 1, 1), (1, 4)),  # empty tier0 with 1 dummy physical W2 expert
    ):
        tiers, g2c, desc, rots, launch, g_cnt, u_cnt = _make_cpu_bind_fixture(
            gated=gated,
            codebook=codebook,
            tier_keys=tier_keys,
            up_tiers=(0, 1, 0, 1),
            down_tiers=down_tiers,
            physical_fc2=physical_fc2,
            hidden=hidden,
        )
        binding = bind_mixed_trellis(
            tiers[0], tiers[1], g2c, desc, rots, launch,
            gate_experts=g_cnt, up_experts=u_cnt,
        )
        assert binding.fc2_counts == physical_fc2

    # 2. Out-of-range down local beyond physical count fails closed (even though local=2 < 2*hidden).
    tiers, g2c, desc, rots, launch, g_cnt, u_cnt = _make_cpu_bind_fixture(
        gated=gated,
        codebook=codebook,
        tier_keys=tier_keys,
        up_tiers=(0, 1, 0, 1),
        down_tiers=(0, 0, 1, 1),
        physical_fc2=(2, 2),
        hidden=hidden,
    )
    # 2a: Built descriptor requesting (3, 1) against physical (2, 2).
    _, desc_31 = build_projection_tiered_maps(
        (0, 1, 0, 1) if gated else None,
        (0, 1, 0, 1),
        (0, 0, 0, 1),
        tier_slots=(2, 2),
        device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="down-projection descriptor locals"):
        bind_mixed_trellis(
            tiers[0], tiers[1], g2c, desc_31, rots, launch,
            gate_experts=g_cnt, up_experts=u_cnt,
        )
    # 2b: Raw descriptor with out-of-range local=2 in tier0 (count=2, max local=2 >= 2).
    bad_raw = desc.clone().view(3, -1)
    bad_raw[2, 1] = 2  # tier 0, local 2 (physical count is 2!)
    with pytest.raises(ValueError, match="down-projection descriptor locals"):
        bind_mixed_trellis(
            tiers[0], tiers[1], g2c, bad_raw.reshape(-1), rots, launch,
            gate_experts=g_cnt, up_experts=u_cnt,
        )
