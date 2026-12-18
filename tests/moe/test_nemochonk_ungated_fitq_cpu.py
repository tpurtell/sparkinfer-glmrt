"""CPU-only contract & dispatch tests for NemoChonk ungated clamped_relu2 + FITQ."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm.trellis_linear._wide_input import check_rotation
from b12x.moe._shared.kernels.activations import (
    CLAMPED_RELU2,
    CLAMPED_RELU2_DEFAULT_LIMIT,
    SUPPORTED_MOE_ACTIVATIONS,
    TRELLIS_ONLY_MOE_ACTIVATIONS,
    is_gated_moe_activation,
    moe_activation_w1_rows,
    normalize_moe_activation,
    normalize_swiglu_limit_for_activation,
    reject_trellis_only_activation,
)
from b12x.moe._shared.kernels.reference import _apply_ungated_activation
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import (
    FitqMixedTrellisWSA8Kernel,
    fitq_ws_a8_fused_eligibility,
)
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8_syav_sm120 import (
    FitqMixedTrellisSM120SyAvWSA8Kernel,
)
from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import resolve_k4_mul1_ws_policy
from b12x.moe._shared.kernels.w4a16.kernel import (
    W4A16ActivationKernel,
    W4A16FusedMoeKernel,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    _fitq_ws_a8_scratch_contract,
    build_projection_tiered_maps,
    compile_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import W4A16MixedTrellisWSKernel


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
    assert CLAMPED_RELU2 in TRELLIS_ONLY_MOE_ACTIVATIONS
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
    with pytest.raises(ValueError, match="does not implement activation"):
        reject_trellis_only_activation(CLAMPED_RELU2, "micro MoE")

    # Verify pure-PyTorch reference helper matches exact NemoChonk semantics
    xs = torch.tensor([-100.0, -1.0, -0.0, 0.0, 0.5, 4.0, 16.0, 100.0, float("nan")], dtype=torch.float32)
    got = _apply_ungated_activation(xs, activation=CLAMPED_RELU2, swiglu_limit=16.0)
    x_bf16 = xs.to(torch.bfloat16).float()
    want = torch.square(torch.relu((16.0 * torch.tanh(x_bf16 / 16.0)).to(torch.bfloat16).float()))
    assert torch.equal(got[:-1], want[:-1])
    assert math.isnan(float(got[-1].item()))
    assert float(got[7].item()) == 256.0  # saturates at 16^2 = 256


def test_wide_rotation_nemochonk_flash_and_nano() -> None:
    assert check_rotation(1536, 512) == 512
    assert check_rotation(768, 256) == 256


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
    with pytest.raises(ValueError, match="W4A16ActivationKernel"):
        W4A16ActivationKernel(rows=16, intermediate_size=256, activation=CLAMPED_RELU2)
    with pytest.raises(ValueError, match="requires rotated trellis_t256_proj"):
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


@pytest.mark.parametrize("bits", [10325, 10235], ids=["q3k2p5", "q2k3p5"])
@pytest.mark.parametrize("broadcast_suh", [False, True], ids=["per_exp_suh", "bcast_suh"])
@pytest.mark.parametrize(
    ("hidden", "inter"),
    [(1536, 7168), (768, 4096)],
    ids=["flash", "nano"],
)
def test_sm120_flat_native_ws_a8_ungated_layout_and_scratch(
    monkeypatch, bits: int, broadcast_suh: bool, hidden: int, inter: int
) -> None:
    _mock_cuda_props(monkeypatch, cc=(12, 0))
    ok, reason = fitq_ws_a8_fused_eligibility(
        trellis_codebook="fitq",
        activations="a8",
        warp_specialized=True,
        activation=CLAMPED_RELU2,
        moe_block_size=64,
        hidden_size=hidden,
        intermediate_size=inter,
        fc1_tile_k=64,
        fc2_tile_k=64,
        fc1_tile_n=256,
        fc2_tile_n=256,
        tier0_bits=bits,
        tier1_bits=bits,
        broadcast_suh=broadcast_suh,
        capability=(12, 0),
    )
    assert ok, reason

    common = _base_ungated_fitq_moe_kwargs(
        size_m=1024,
        hidden_size=hidden,
        intermediate_size=inter,
        moe_block_size=64,
        max_m_blocks=1024,
        trellis_bits=bits,
        broadcast_suh=broadcast_suh,
        activation_output_a8=True,
    )
    driver = W4A16FusedMoeKernel(**{**common, "num_experts": 512})
    t0 = W4A16FusedMoeKernel(**{**common, "num_experts": 256})
    t1 = W4A16FusedMoeKernel(**{**common, "num_experts": 256})
    a8 = FitqMixedTrellisSM120SyAvWSA8Kernel(
        driver=driver,
        tier0=t0,
        tier1=t1,
        max_shared_mem=101376,
        dynamic_tiles=True,
        route_num_experts=512,
    )
    assert a8.ws_fp16_gate is True
    assert a8.ws_store_matrix is False
    assert a8.ws_m128_fc1 is False
    assert a8.ws_m128_fc2 is False
    assert a8._layout_fc1["gate_hi_off"] == a8._layout_fc1["gate_lo_off"]
    assert a8.shared_words * 4 <= 101376

    fake_launch = SimpleNamespace(
        activation=CLAMPED_RELU2,
        top_k=10,
        hidden_size=hidden,
        intermediate_size=inter,
        broadcast_suh=broadcast_suh,
        fitq_ws_a8_shared_rotation=False,
        fitq_ws_a8_prerotate=True,
        fitq_ws_a8_abi_version=a8.WS_ABI_VERSION,
        fitq_ws_a8_accum_bits=a8.ws_accum_bits,
        fitq_ws_a8_workspace_words=a8.ws_workspace_words,
        fitq_ws_a8_tok_exp_off=a8.ws_tok_exp_off,
        blocks_per_sm=1,
    )
    contract = _fitq_ws_a8_scratch_contract(fake_launch, rows=1024, sms=188)
    expected_rows = 1024 if broadcast_suh else 1024 * 10
    assert contract.fc1_rot_bytes == expected_rows * hidden  # 1 projection, not 2
    assert contract.fc1_meta_bytes == contract.fc1_rot_bytes // 16


def test_sm121_flat_native_a8_and_ungated_unsupported_modes_fail_closed(monkeypatch) -> None:
    _mock_cuda_props(monkeypatch, cc=(12, 1), sms=48)
    base_compile = dict(
        size_m=256,
        hidden_size=1536,
        intermediate_size=7168,
        tier0_num_experts=256,
        tier1_num_experts=256,
        top_k=10,
        max_m_blocks=512,
        sms=48,
        max_shared_mem=101376,
        force_tile_config=(64, 256, 64, 256),
        tier0_bits=10325,
        tier1_bits=10325,
        trellis_codebook="fitq",
        activation=CLAMPED_RELU2,
        moe_block_size=64,
        warp_specialized=True,
        activations="a8",
    )
    # SM121 flat native A8 must fail closed (SM121 uses A16 whole-pair!)
    with pytest.raises(ValueError, match="SM120"):
        compile_mixed_trellis(**base_compile)
    # SM120 checks for unsupported ungated options
    _mock_cuda_props(monkeypatch, cc=(12, 0), sms=188)
    with pytest.raises(ValueError, match="ws_shared_fc1_rotation"):
        compile_mixed_trellis(**{**base_compile, "broadcast_suh": True, "ws_shared_fc1_rotation": True})
    with pytest.raises(ValueError, match="no retrofit"):
        compile_mixed_trellis(**{**base_compile, "a8_schedule": "retrofit"})
    with pytest.raises(ValueError, match="fc2_dtype='bf16'"):
        compile_mixed_trellis(**{**base_compile, "activations": "a16", "fc2_dtype": "bf16"})
    with pytest.raises(ValueError, match="positive and finite"):
        compile_mixed_trellis(**{**base_compile, "activations": "a16", "swiglu_limit": 0.0})

    # SM121 legacy Q A8 (1032, 1033) constructs on base FitqMixedTrellisWSA8Kernel with 0 gate SMEM
    _mock_cuda_props(monkeypatch, cc=(12, 1), sms=48)
    common = _base_ungated_fitq_moe_kwargs(
        size_m=256,
        hidden_size=768,
        intermediate_size=4096,
        moe_block_size=64,
        max_m_blocks=512,
        activation_output_a8=True,
    )
    driver = W4A16FusedMoeKernel(**{**common, "num_experts": 64, "trellis_bits": 1032})
    t0 = W4A16FusedMoeKernel(**{**common, "num_experts": 32, "trellis_bits": 1032})
    t1 = W4A16FusedMoeKernel(**{**common, "num_experts": 32, "trellis_bits": 1033})
    a8_sm121 = FitqMixedTrellisWSA8Kernel(
        driver=driver,
        tier0=t0,
        tier1=t1,
        max_shared_mem=101376,
        dynamic_tiles=True,
        route_num_experts=64,
    )
    assert a8_sm121._layout_fc1["gate_hi_off"] == a8_sm121._layout_fc1["gate_lo_off"]
    assert a8_sm121.shared_words * 4 <= 101376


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
