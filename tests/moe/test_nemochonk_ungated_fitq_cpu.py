"""CPU-only contract & dispatch tests for NemoChonk ungated clamped_relu2 + FITQ 2.0."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from b12x._lib import aot_target
from b12x.gemm.trellis_linear._wide_input import check_rotation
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
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import (
    FitqMixedTrellisWSA8Kernel,
    fitq_ws_a8_fused_eligibility,
)
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8_syav_sm120 import (
    FitqMixedTrellisSM120SyAvWSA8Kernel,
)
from b12x.moe._shared.kernels.w4a16.host import validate_activation as w4a16_validate_activation
from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import resolve_k4_mul1_ws_policy
from b12x.moe._shared.kernels.w4a16.kernel import (
    W4A16ActivationKernel,
    W4A16FusedMoeKernel,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    _fitq_ws_a8_scratch_contract,
    _row_scale_table_address,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    fitq_q_bound_row_scales,
    fitq_row_scale_table,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import W4A16MixedTrellisWSKernel
from b12x.moe._shared.trellis_codebooks import FITQ, MCG, MUL1, trellis_tile_u32
from tests.moe.test_fitq_routed_experts_cpu import _aot_dispatcher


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
        fitq_srow_bytes=2,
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


def test_wide_rotation_nemochonk_flash_and_nano() -> None:
    assert check_rotation(1536, 512) == 512
    assert check_rotation(768, 256) == 256


def test_ungated_clamped_relu2_and_fitq_constructor_and_cache_keys(monkeypatch) -> None:
    _mock_cuda_props(monkeypatch, cc=(12, 0))
    moe_clamped_16_fp16 = W4A16FusedMoeKernel(**_base_ungated_fitq_moe_kwargs(fitq_srow_bytes=2))
    moe_clamped_16_fp32 = W4A16FusedMoeKernel(**_base_ungated_fitq_moe_kwargs(fitq_srow_bytes=4))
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

    assert moe_clamped_16_fp16.activation == CLAMPED_RELU2
    assert moe_clamped_16_fp16.activation_is_gated is False
    assert moe_clamped_16_fp16.activation_is_clamped_relu2 is True
    assert moe_clamped_16_fp16.swiglu_limit == 16.0
    assert moe_clamped_16_fp16.fc1_cols == 7168
    assert moe_clamped_16_fp16.fc1.fc1_is_gated is False
    assert moe_clamped_16_fp16.fc1.epilogue_relu2 is False
    assert moe_clamped_16_fp16.fc1.fitq_code == "fitq_q3k2p5"
    assert moe_clamped_16_fp16.fitq_srow_bytes == 2
    assert moe_clamped_16_fp32.fitq_srow_bytes == 4
    assert moe_clamped_16_fp16.__cache_key__ != moe_clamped_16_fp32.__cache_key__
    assert moe_clamped_16_fp16.__cache_key__ != moe_clamped_8.__cache_key__
    assert moe_clamped_16_fp16.__cache_key__ != moe_relu2.__cache_key__
    assert moe_clamped_16_fp16.__cache_key__ != moe_bcast.__cache_key__
    assert moe_clamped_16_fp16.__cache_key__ != moe_a8.__cache_key__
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
@pytest.mark.parametrize("srow_bytes", [2, 4], ids=["fp16_srow", "fp32_srow"])
@pytest.mark.parametrize(
    ("hidden", "inter"),
    [(1536, 7168), (768, 4096)],
    ids=["flash", "nano"],
)
def test_ws_a16_whole_pair_2p5_3p5_constructs_on_sm120_and_sm121(
    monkeypatch, cc: tuple[int, int], srow_bytes: int, hidden: int, inter: int
) -> None:
    _mock_cuda_props(monkeypatch, cc=cc)
    common = _base_ungated_fitq_moe_kwargs(
        size_m=256,
        hidden_size=hidden,
        intermediate_size=inter,
        moe_block_size=64,
        max_m_blocks=512,
        fitq_srow_bytes=srow_bytes,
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
    assert ws.fitq_srow_bytes == srow_bytes
    assert ws.shared_words * 4 <= 101376


@pytest.mark.parametrize("target", ["sm120", "sm121"])
@pytest.mark.parametrize(
    ("bits", "capacity", "ws", "activations"),
    [
        ((10325, 10235), 1, False, "a16"),
        ((10325, 10235), 64, False, "a16"),
        ((10325, 10235), 256, True, "a16"),
        ((10325, 10235), 256, True, "a8"),
        ((10325, 10325), 256, True, "a8"),
        ((10235, 10235), 256, True, "a8"),
        ((2020, 2030), 16, False, "a16"),
        ((2020, 2030), 256, True, "a16"),
        ((2020, 2030), 256, True, "a8"),
        ((4, 1046), 16, False, "a16"),
        ((4, 1046), 256, True, "a16"),
        ((4, 1046), 256, True, "a8"),
    ],
)
def test_fitq2_ungated_aot_dispatch_fp16_and_fp32_srow_distinct_cache_keys(
    monkeypatch,
    target: str,
    bits: tuple[int, int],
    capacity: int,
    ws: bool,
    activations: str,
) -> None:
    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    keys = []
    for srow_bytes in (2, 4):
        kernel, _ = dispatch(
            aot_target.TARGETS[target],
            size_m=capacity,
            hidden_size=1536,
            intermediate_size=7168,
            top_k=10,
            tier0_bits=bits[0],
            tier1_bits=bits[1],
            activation=CLAMPED_RELU2,
            warp_specialized=ws,
            ws_dynamic_tiles=ws,
            moe_block_size=64 if ws else 8,
            activations=activations,
            broadcast_suh=(activations == "a8"),
            fitq_srow_bytes=srow_bytes,
        )
        (plan,) = mt._CACHE.values()
        assert plan.fitq_srow_bytes == kernel.fitq_srow_bytes == srow_bytes
        assert plan.tier_keys == bits
        assert plan.activation == CLAMPED_RELU2
        assert kernel.driver.activation_is_gated is False
        assert kernel.driver.activation_is_clamped_relu2 is True
        if activations == "a8":
            assert plan.fitq_ws_a8_fused_reduce is True
            assert kernel._layout_fc1["gate_hi_off"] == kernel._layout_fc1["gate_lo_off"]
            assert not kernel.ws_m128_fc1 and not kernel.ws_m128_fc2
            if target == "sm120" and (bits[0] == bits[1] or bits == (2020, 2030)):
                assert type(kernel) is FitqMixedTrellisSM120SyAvWSA8Kernel
            else:
                assert type(kernel) is FitqMixedTrellisWSA8Kernel
        elif ws:
            assert type(kernel) is W4A16MixedTrellisWSKernel
        else:
            assert type(kernel) is mt.W4A16MixedTrellisKernel
        keys.append(kernel.__cache_key__)
    assert keys[0] != keys[1]

    # Verify FP16 and FP32 row-scale headers preserve the 16-byte aligned half-unit at byte -4.
    for dtype in (torch.float16, torch.float32):
        raw = torch.linspace(0.25123456, 3.74876543, 256, dtype=dtype)
        table = fitq_row_scale_table([raw], device=torch.device("cpu"), dtype=dtype)
        for rows in (table, table[:0]):
            bound = fitq_q_bound_row_scales(rows, 0.125)
            assert bound.dtype == dtype and torch.equal(bound, rows)
            assert bound.storage_offset() * bound.element_size() == 16
            assert bound.as_strided((bound.storage_offset(),), (1,), 0).view(torch.float32)[3] == 0.0625


@pytest.mark.parametrize("bits", [(10325, 10235), (10325, 10325), (10235, 10235)], ids=["2p5+3p5", "2p5_flat", "3p5_flat"])
@pytest.mark.parametrize("broadcast_suh", [False, True], ids=["per_exp_suh", "bcast_suh"])
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)], ids=["sm120", "sm121"])
@pytest.mark.parametrize("srow_bytes", [2, 4], ids=["fp16_srow", "fp32_srow"])
@pytest.mark.parametrize(
    ("hidden", "inter"),
    [(1536, 7168), (768, 4096)],
    ids=["flash", "nano"],
)
def test_ungated_native_ws_a8_layout_and_scratch_sm120_and_sm121(
    monkeypatch,
    bits: tuple[int, int],
    broadcast_suh: bool,
    cc: tuple[int, int],
    srow_bytes: int,
    hidden: int,
    inter: int,
) -> None:
    sms = 188 if cc == (12, 0) else 48
    _mock_cuda_props(monkeypatch, cc=cc, sms=sms)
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
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        native_pair=True,
        broadcast_suh=broadcast_suh,
        capability=cc,
    )
    assert ok, reason

    common = _base_ungated_fitq_moe_kwargs(
        size_m=1024,
        hidden_size=hidden,
        intermediate_size=inter,
        moe_block_size=64,
        max_m_blocks=1024,
        broadcast_suh=broadcast_suh,
        activation_output_a8=True,
        fitq_srow_bytes=srow_bytes,
    )
    driver = W4A16FusedMoeKernel(**{**common, "num_experts": 512, "trellis_bits": bits[0]})
    t0 = W4A16FusedMoeKernel(**{**common, "num_experts": 256, "trellis_bits": bits[0]})
    t1 = W4A16FusedMoeKernel(**{**common, "num_experts": 256, "trellis_bits": bits[1]})
    cls = (
        FitqMixedTrellisSM120SyAvWSA8Kernel
        if (cc == (12, 0) and bits[0] == bits[1])
        else FitqMixedTrellisWSA8Kernel
    )
    a8 = cls(
        driver=driver,
        tier0=t0,
        tier1=t1,
        max_shared_mem=101376,
        dynamic_tiles=True,
        route_num_experts=512,
    )
    if cls is FitqMixedTrellisSM120SyAvWSA8Kernel:
        assert a8.ws_fp16_gate is True
        assert a8.ws_store_matrix is False
    assert a8.ws_m128_fc1 is False
    assert a8.ws_m128_fc2 is False
    assert a8.fitq_srow_bytes == srow_bytes
    assert a8._layout_fc1["gate_hi_off"] == a8._layout_fc1["gate_lo_off"]
    assert a8.shared_words * 4 <= 101376

    fake_launch = SimpleNamespace(
        activation=CLAMPED_RELU2,
        top_k=10,
        hidden_size=hidden,
        intermediate_size=inter,
        broadcast_suh=broadcast_suh,
        fitq_ws_a8_shared_rotation=False,
        fitq_ws_a8_prerotate=a8.ws_prerotate_a8,
        fitq_ws_a8_abi_version=a8.WS_ABI_VERSION,
        fitq_ws_a8_accum_bits=a8.ws_accum_bits,
        fitq_ws_a8_workspace_words=a8.ws_workspace_words,
        fitq_ws_a8_tok_exp_off=a8.ws_tok_exp_off,
        blocks_per_sm=1,
    )
    contract = _fitq_ws_a8_scratch_contract(fake_launch, rows=1024, sms=sms)
    expected_rows = 1024 if broadcast_suh else 1024 * 10
    expected_rot = (expected_rows * hidden) if a8.ws_prerotate_a8 else 0
    assert contract.fc1_rot_bytes == expected_rot  # 1 projection, not 2
    assert contract.fc1_meta_bytes == expected_rot // 16


def test_ungated_unsupported_modes_and_retired_markers_fail_closed(monkeypatch) -> None:
    _mock_cuda_props(monkeypatch, cc=(12, 0), sms=188)
    base_compile = dict(
        size_m=256,
        hidden_size=1536,
        intermediate_size=7168,
        tier0_num_experts=256,
        tier1_num_experts=256,
        top_k=10,
        max_m_blocks=512,
        sms=188,
        max_shared_mem=101376,
        force_tile_config=(64, 256, 64, 256),
        tier0_bits=10325,
        tier1_bits=10235,
        trellis_codebook="fitq",
        activation=CLAMPED_RELU2,
        moe_block_size=64,
        warp_specialized=True,
        activations="a8",
    )
    with pytest.raises(ValueError, match="ws_shared_fc1_rotation"):
        compile_mixed_trellis(**{**base_compile, "broadcast_suh": True, "ws_shared_fc1_rotation": True})
    with pytest.raises(ValueError, match="no retrofit"):
        compile_mixed_trellis(**{**base_compile, "a8_schedule": "retrofit"})
    with pytest.raises(ValueError, match="fc2_dtype='bf16'"):
        compile_mixed_trellis(**{**base_compile, "activations": "a16", "fc2_dtype": "bf16"})
    with pytest.raises(ValueError, match="positive and finite"):
        compile_mixed_trellis(**{**base_compile, "activations": "a16", "swiglu_limit": 0.0})
    with pytest.raises(ValueError, match="fitq_srow_bytes"):
        compile_mixed_trellis(**{**base_compile, "activations": "a16", "fitq_srow_bytes": 1})
    with pytest.raises(ValueError, match="fitq_srow_bytes=4 requires a FITQ"):
        compile_mixed_trellis(
            **{
                **base_compile,
                "trellis_codebook": "mul1",
                "tier0_bits": 4,
                "tier1_bits": 5,
                "activations": "a16",
                "fitq_srow_bytes": 4,
            }
        )
    # Retired legacy SyAv / pre-2.0 markers must fail closed under FITQ 2.0.
    for retired in ((2, 3), (1032, 1033), (1022, 1023), (4, 6)):
        with pytest.raises(ValueError, match="FITQ 2.0 marker"):
            compile_mixed_trellis(
                **{
                    **base_compile,
                    "activations": "a16",
                    "tier0_bits": retired[0],
                    "tier1_bits": retired[1],
                }
            )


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
    srow_bytes: int,
    up_tiers: tuple[int, ...],
    down_tiers: tuple[int, ...],
    physical_fc2: tuple[int, int],
    empty_w2_stub: bool = False,
    fitq_ws_a8: bool = False,
    hidden: int = 256,
    inter: int = 256,
):
    device = torch.device("cpu")
    is_fitq = codebook == FITQ
    srow_dtype = torch.float16 if (is_fitq and srow_bytes == 2) else torch.float32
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
    # Normalized storage bit-widths match compile_mixed_trellis launch.tier0_bits/tier1_bits.
    key_to_bits = {10325: 10325, 10235: 10235, 4: 4, 1046: 1046, 5: 5}
    q_codes = tuple(
        "fitq_q3k2p5" if k == 10325 else ("fitq_q2k3p5" if k == 10235 else None)
        for k in tier_keys
    )
    for tid in (0, 1):
        tile_u32 = trellis_tile_u32(key_to_bits[tier_keys[tid]])
        proj_stride = (hidden // 16) * (inter // 16) * tile_u32
        w2_stride = (inter // 16) * (hidden // 16) * tile_u32
        fc1_planes = max(gate_counts[tid] + up_counts[tid], 1)
        w13 = torch.zeros(fc1_planes * proj_stride, dtype=torch.int32, device=device)
        if is_fitq:
            w13_gs = torch.ones(
                (gate_counts[tid] + up_counts[tid]) * inter,
                dtype=srow_dtype,
                device=device,
            )
        else:
            w13_gs = torch.ones(tier_slots[tid], dtype=torch.float32, device=device)
        fc2_n = physical_fc2[tid]
        if fc2_n == 0:
            assert is_fitq, "non-compact zero-FC2 header-only tier applies to FITQ"
            w2 = torch.zeros(4 if empty_w2_stub else w2_stride, dtype=torch.int32, device=device)
            w2_gs = fitq_row_scale_table([], device=device, dtype=srow_dtype)
        else:
            w2 = torch.zeros(fc2_n * w2_stride, dtype=torch.int32, device=device)
            if is_fitq:
                w2_gs = torch.ones(fc2_n * hidden, dtype=srow_dtype, device=device)
            else:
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
        tier0_bits=key_to_bits[tier_keys[0]],
        tier1_bits=key_to_bits[tier_keys[1]],
        tier_keys=tier_keys,
        trellis_codebook=codebook,
        fitq_srow_bytes=srow_bytes,
        fitq_q_codes=q_codes if is_fitq else (None, None),
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=2,
        broadcast_suh=False,
        broadcast_svh=False,
        compact_weights=False,
        paired_boundary=None,
        fitq_ws_a8_fused_reduce=fitq_ws_a8,
        fitq_ws_a8_accum_bits=32,
        topk_sum=SimpleNamespace(route_num_experts=num_experts),
    )
    return tiers, g2c, desc, rotations, launch, gate_counts, up_counts


@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
@pytest.mark.parametrize(
    ("codebook", "tier_keys", "srow_bytes", "fitq_ws_a8"),
    [
        (FITQ, (10325, 10235), 2, False),
        (FITQ, (10325, 10235), 4, False),
        (FITQ, (10325, 10235), 2, True),
        (FITQ, (10325, 10235), 4, True),
        (FITQ, (4, 1046), 2, False),
        (FITQ, (4, 1046), 4, False),
        (MUL1, (4, 5), 2, False),
        (MCG, (4, 5), 2, False),
    ],
    ids=[
        "fitq_q_a16_fp16",
        "fitq_q_a16_fp32",
        "fitq_q_a8_fp16",
        "fitq_q_a8_fp32",
        "fitq_t4_q4k6_fp16",
        "fitq_t4_q4k6_fp32",
        "mul1",
        "mcg",
    ],
)
def test_bind_mixed_trellis_fc2_counts_physical_experts_and_down_bounds(
    monkeypatch,
    gated: bool,
    codebook: str,
    tier_keys: tuple[int, int],
    srow_bytes: int,
    fitq_ws_a8: bool,
) -> None:
    """binding.fc2_counts uses physical W2 expert counts (never w2_global_scale.numel()
    for FITQ), supports uneven & empty down tiers, and rejects out-of-range down locals."""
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
            srow_bytes=srow_bytes,
            up_tiers=(0, 1, 0, 1),
            down_tiers=down_tiers,
            physical_fc2=physical_fc2,
            fitq_ws_a8=fitq_ws_a8,
            hidden=hidden,
        )
        binding = bind_mixed_trellis(
            tiers[0], tiers[1], g2c, desc, rots, launch,
            gate_experts=g_cnt, up_experts=u_cnt,
        )
        assert binding.fc2_counts == physical_fc2
        if codebook == FITQ:
            assert binding.fc2_counts != (physical_fc2[0] * hidden, physical_fc2[1] * hidden)

    # 2. True empty FITQ down tiers (0 physical down experts, empty / Q-header-only w2_global_scale).
    if codebook == FITQ:
        for empty_stub in (False, True):
            for down_tiers, physical_fc2 in (
                ((0, 0, 0, 0), (4, 0)),
                ((1, 1, 1, 1), (0, 4)),
            ):
                tiers, g2c, desc, rots, launch, g_cnt, u_cnt = _make_cpu_bind_fixture(
                    gated=gated,
                    codebook=codebook,
                    tier_keys=tier_keys,
                    srow_bytes=srow_bytes,
                    up_tiers=(0, 1, 0, 1),
                    down_tiers=down_tiers,
                    physical_fc2=physical_fc2,
                    empty_w2_stub=empty_stub,
                    fitq_ws_a8=fitq_ws_a8,
                    hidden=hidden,
                )
                binding = bind_mixed_trellis(
                    tiers[0], tiers[1], g2c, desc, rots, launch,
                    gate_experts=g_cnt, up_experts=u_cnt,
                )
                assert binding.fc2_counts == physical_fc2
                empty_tid = 1 if physical_fc2[1] == 0 else 0
                if launch.fitq_q_codes[empty_tid] is not None:
                    bound_srow = binding.tiers[empty_tid].w2_global_scale
                    assert bound_srow.numel() == 0
                    assert bound_srow.storage_offset() * bound_srow.element_size() == 16
                    addr = _row_scale_table_address(bound_srow)
                    assert addr != 0 and addr % 16 == 0

                # Any down descriptor entry targeting the 0-expert tier (even local=0) fails closed.
                bad_desc = desc.clone().view(3, -1)
                bad_desc[2, 0] = (empty_tid << 9) | 0
                with pytest.raises(ValueError, match="down-projection descriptor locals"):
                    bind_mixed_trellis(
                        tiers[0], tiers[1], g2c, bad_desc.reshape(-1), rots, launch,
                        gate_experts=g_cnt, up_experts=u_cnt,
                    )

    # 3. Out-of-range down local beyond physical count fails closed (even though local=2 < 2*hidden).
    tiers, g2c, desc, rots, launch, g_cnt, u_cnt = _make_cpu_bind_fixture(
        gated=gated,
        codebook=codebook,
        tier_keys=tier_keys,
        srow_bytes=srow_bytes,
        up_tiers=(0, 1, 0, 1),
        down_tiers=(0, 0, 1, 1),
        physical_fc2=(2, 2),
        fitq_ws_a8=fitq_ws_a8,
        hidden=hidden,
    )
    # 3a: Built descriptor requesting (3, 1) against physical (2, 2).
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
    # 3b: Raw descriptor with out-of-range local=2 in tier0 (count=2, max local=2 >= 2).
    bad_raw = desc.clone().view(3, -1)
    bad_raw[2, 1] = 2  # tier 0, local 2 (physical count is 2!)
    with pytest.raises(ValueError, match="down-projection descriptor locals"):
        bind_mixed_trellis(
            tiers[0], tiers[1], g2c, bad_raw.reshape(-1), rots, launch,
            gate_experts=g_cnt, up_experts=u_cnt,
        )
    # 3c: Malformed empty w2_global_scale on a 2-expert FITQ tier still fails closed.
    if codebook == FITQ:
        bad_tier0 = SimpleNamespace(
            **{
                **vars(tiers[0]),
                "w2_global_scale": fitq_row_scale_table(
                    [], device=torch.device("cpu"),
                    dtype=torch.float16 if srow_bytes == 2 else torch.float32,
                ),
            }
        )
        with pytest.raises(ValueError, match=r"tier0\.w2_global_scale"):
            bind_mixed_trellis(
                bad_tier0, tiers[1], g2c, desc, rots, launch,
                gate_experts=g_cnt, up_experts=u_cnt,
            )
