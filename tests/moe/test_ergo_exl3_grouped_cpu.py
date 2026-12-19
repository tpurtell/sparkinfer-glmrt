"""CPU-only structural, ABI, fail-closed guard, cache-key, and meta-buffer tests
for Item #574 Phase 1a (Ergo EXL3 K4 MUL1 ungated relu2 grouped MoE + rotated
fail-closed ExpertPartial).
"""
from __future__ import annotations

from dataclasses import fields
import inspect
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass")

from b12x.integration.cuteafd.ergo_exl3_rank import (
    EXPERTS as ERGO_EXPERTS,
    HIDDEN as ERGO_HIDDEN,
    INTERMEDIATE as ERGO_INTERMEDIATE,
    TOPK as ERGO_TOPK,
    compile_ergo_exl3_rot_partial_aot,
)
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mixed_trellis_module
from b12x.moe._shared.kernels.w4a16.expert_partial import (
    ExpertPartial,
    ExpertPartialChecked,
    compile_expert_partial_aot,
    partial_row_bytes,
)
from b12x.moe._shared.kernels.w4a16.kernel import (
    W4A16FusedMoeKernel,
    W4A16GemmKernel,
    W4A16TopKSumKernel,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisBuffers,
    MixedTrellisCompileResult,
    MixedTrellisRotations,
    W4A16MixedTrellisKernel,
    bind_mixed_trellis,
    compile_mixed_trellis,
    compile_mixed_trellis3,
    make_mixed_trellis_buffers,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import W4A16MixedTrellisWSKernel


def _mock_cuda_props(monkeypatch, *, sms: int = 48, smem: int = 101376) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(
            multi_processor_count=sms,
            shared_memory_per_block_optin=smem,
        ),
    )


def _base_ungated_moe_kwargs(**overrides) -> dict:
    kwargs = dict(
        size_m=16,
        hidden_size=8192,
        intermediate_size=768,
        num_experts=16,
        top_k=8,
        activation="relu2",
        swiglu_limit=None,
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=128,
        element_dtype="fp16",
        fc2_dtype="bf16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=4,
        trellis_codebook="mul1",
        intermediate_rotation=True,
        full_rotation=True,
        workspace_sms=48,
        rotation_input_dtype="bf16",
        broadcast_suh=False,
        direct_topk_routes=False,
        schedule_whole_tiles=True,
        fused_input_rotation=False,
        activation_output_a8=False,
    )
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize("width", [640, 768])
@pytest.mark.parametrize("fc2_dtype", ["fp16", "bf16"])
def test_ungated_rotated_relu2_constructs_for_both_ergo_widths(
    monkeypatch, width: int, fc2_dtype: str
) -> None:
    """BLOCKER 3 + Catch #2: both 640 and 768 ungated rotated relu2 construct cleanly."""
    _mock_cuda_props(monkeypatch)
    moe = W4A16FusedMoeKernel(**_base_ungated_moe_kwargs(intermediate_size=width, fc2_dtype=fc2_dtype))
    assert moe.activation == "relu2"
    assert moe.activation_is_gated is False
    assert moe.intermediate_rotation is True
    assert moe.full_rotation is True
    assert moe.fc1_cols == width
    assert moe.fc1.size_n == width
    assert moe.fc1.fc1_is_gated is False
    # Catch #5: rotated FC1 must NEVER run ReLU2 inside FC1 GEMM epilogue.
    assert moe.fc1.epilogue_relu2 is False
    assert moe.fc2_dtype == fc2_dtype
    assert moe.fc2.output_dtype == ("bf16" if fc2_dtype == "bf16" else None)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"weight_layout": "packed_int4"}, "weight_layout"),
        ({"w13_layout": "trellis_t256_gate_up"}, "w13_layout"),
        ({"full_rotation": False}, "ungated intermediate_rotation"),
        ({"element_dtype": "bf16"}, "fp16 GEMM operands"),
        ({"rotation_input_dtype": "fp16"}, "ungated intermediate_rotation"),
        ({"trellis_codebook": "fitq", "mixed_fitq_row_scales": True}, "ungated intermediate_rotation"),
        ({"coupled_hadamard": True}, "ungated intermediate_rotation"),
        ({"broadcast_suh": True}, "ungated intermediate_rotation"),
        ({"activation_output_a8": True}, "ungated intermediate_rotation"),
        ({"fused_input_rotation": True}, "ungated intermediate_rotation"),
        ({"collect_activation_amax": True}, "ungated intermediate_rotation"),
        ({"tc_decode_fused_sum": True}, "tc_decode_fused_sum|ungated intermediate_rotation"),
        ({"direct_topk_routes": True}, "ungated intermediate_rotation"),
        ({"apply_router_weight_on_input": True}, "router weights|ungated intermediate_rotation"),
        ({"fc1_trellis_pair_kind": "P34", "fc2_trellis_pair_kind": "P34"}, "pair|ungated intermediate_rotation"),
        ({"swiglu_limit": 7.0}, "swiglu_limit"),
        ({"fc2_dtype": "fp32"}, "unsupported fc2_dtype"),
        ({"activation": "silu", "fc2_dtype": "bf16"}, "ungated relu2"),
        ({"activation": "swigluoai_uninterleave", "fc2_dtype": "fp16"}, "not oai"),
    ],
)
def test_ungated_rotated_relu2_fail_closed_constructor_guards(
    monkeypatch, overrides: dict, match: str
) -> None:
    """Every unsupported ungated rotated mode fails closed in W4A16FusedMoeKernel.__init__."""
    _mock_cuda_props(monkeypatch)
    kwargs = _base_ungated_moe_kwargs(**overrides)
    with pytest.raises(ValueError, match=match):
        W4A16FusedMoeKernel(**kwargs)


def test_gemm_and_moe_and_ws_default_cache_keys_zero_diff(monkeypatch) -> None:
    """Defaults omit fc1_is_gated, output_dtype, and fc2_dtype from __cache_key__ (0-diff)."""
    _mock_cuda_props(monkeypatch)

    gemm_base = dict(
        size_m=16,
        tile_n=128,
        tile_k=64,
        moe_block_size=8,
        max_m_blocks=16,
        num_experts=4,
        top_k=8,
        mul_topk_weights=False,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        trellis_bits=4,
        trellis_codebook="mul1",
        schedule_whole_tiles=True,
    )
    g_default = W4A16GemmKernel(
        **gemm_base,
        size_n=1536,
        size_k=512,
        w13_layout="trellis_t256_proj",
    )
    assert "fc1_is_gated" not in repr(g_default.__cache_key__)
    assert "output_dtype" not in repr(g_default.__cache_key__)

    g_ungated = W4A16GemmKernel(
        **gemm_base,
        size_n=640,
        size_k=512,
        w13_layout="trellis_t256_proj",
        fc1_is_gated=False,
    )
    assert ("fc1_is_gated", False) in g_ungated.__cache_key__
    assert "output_dtype" not in repr(g_ungated.__cache_key__)

    g_bf16_out = W4A16GemmKernel(
        **gemm_base,
        size_n=512,
        size_k=640,
        w13_layout="packed",
        output_dtype="bf16",
    )
    assert ("output_dtype", "bf16") in g_bf16_out.__cache_key__

    # Gated size_n=640 still rejects (640 // 2 = 320 % 128 != 0)
    with pytest.raises(ValueError, match="integral number of CTA N tiles"):
        W4A16GemmKernel(
            **gemm_base,
            size_n=640,
            size_k=512,
            w13_layout="trellis_t256_proj",
            fc1_is_gated=True,
        )

    # Gated MoE default omits fc2_dtype from __cache_key__
    moe_gated = W4A16FusedMoeKernel(
        **_base_ungated_moe_kwargs(activation="silu", fc2_dtype="fp16")
    )
    assert "fc2_dtype" not in repr(moe_gated.__cache_key__)

    moe_relu2_fp16 = W4A16FusedMoeKernel(**_base_ungated_moe_kwargs(fc2_dtype="fp16"))
    moe_relu2_bf16 = W4A16FusedMoeKernel(**_base_ungated_moe_kwargs(fc2_dtype="bf16"))
    assert "fc2_dtype" not in repr(moe_relu2_fp16.__cache_key__)
    assert ("fc2_dtype", "bf16") in moe_relu2_bf16.__cache_key__
    assert moe_relu2_fp16.__cache_key__ != moe_relu2_bf16.__cache_key__

    # WS kernel omits fc2_dtype when "fp16", includes when "bf16", rejects bf16 on gated
    def _make_ws(activation: str, fc2_dtype: str, ws_tile_n=(128, 256)):
        kw = _base_ungated_moe_kwargs(
            size_m=256,
            activation=activation,
            fc2_dtype=fc2_dtype,
            moe_block_size=16,
            max_m_blocks=256,
            fc1_tile_k=64,
            fc1_tile_n=128,
            fc2_tile_k=64,
            fc2_tile_n=128,
        )
        d = W4A16FusedMoeKernel(**kw)
        t0 = W4A16FusedMoeKernel(**{**kw, "num_experts": 15, "trellis_bits": 4})
        t1 = W4A16FusedMoeKernel(**{**kw, "num_experts": 1, "trellis_bits": 5})
        return W4A16MixedTrellisWSKernel(
            driver=d,
            tier0=t0,
            tier1=t1,
            descriptor_bits=9,
            max_shared_mem=101376,
            ws_tile_n=ws_tile_n,
            compact_weights=True,
            prerotate=False,
            fc2_dtype=fc2_dtype,
        )

    ws_gated = _make_ws("silu", "fp16")
    assert "fc2_dtype" not in repr(ws_gated.__cache_key__)

    ws_ergo_fp16 = _make_ws("relu2", "fp16")
    ws_ergo_bf16 = _make_ws("relu2", "bf16")
    ws_ergo_n192 = _make_ws("relu2", "bf16", ws_tile_n=(192, 256))
    assert "fc2_dtype" not in repr(ws_ergo_fp16.__cache_key__)
    assert ("fc2_dtype", "bf16") in ws_ergo_bf16.__cache_key__
    assert ws_ergo_fp16.__cache_key__ != ws_ergo_bf16.__cache_key__
    assert ws_ergo_n192.ws_tiles == (192, 256)

    with pytest.raises(ValueError, match="ungated"):
        kw_g = _base_ungated_moe_kwargs(size_m=256, activation="silu", fc2_dtype="fp16", moe_block_size=16)
        W4A16MixedTrellisWSKernel(
            driver=W4A16FusedMoeKernel(**kw_g),
            tier0=W4A16FusedMoeKernel(**{**kw_g, "num_experts": 15, "trellis_bits": 4}),
            tier1=W4A16FusedMoeKernel(**{**kw_g, "num_experts": 1, "trellis_bits": 5}),
            descriptor_bits=9,
            max_shared_mem=101376,
            compact_weights=True,
            prerotate=False,
            fc2_dtype="bf16",
        )


def test_compile_mixed_trellis_fail_closed_before_cuda() -> None:
    common = dict(
        size_m=16,
        hidden_size=8192,
        intermediate_size=768,
        tier0_num_experts=256,
        tier1_num_experts=1,
        top_k=8,
        max_m_blocks=128,
        sms=48,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        activation="relu2",
        fc2_dtype="bf16",
        compact_weights=True,
    )
    for bad_overrides, match in [
        ({"fc2_dtype": "fp32"}, "unsupported mixed Trellis fc2_dtype"),
        ({"activation": "silu", "fc2_dtype": "bf16"}, "fc2_dtype='bf16'"),
        ({"swiglu_limit": 7.0}, "swiglu_limit"),
        ({"paired_boundary": "first"}, "paired_boundary"),
        ({"activations": "a8", "warp_specialized": True}, "activations='a16'"),
        ({"row_addresses": True, "warp_specialized": True}, "row_addresses"),
        ({"direct_topk_routes": True}, "direct_topk_routes"),
        ({"broadcast_suh": True}, "broadcast_suh"),
        ({"fused_input_rotation": True}, "fused_input_rotation"),
        ({"_kimi_tp6_override": True}, "_kimi_tp6_override"),
        ({"_k4_decode_override": True}, "_k4_decode_override"),
        ({"trellis_codebook": "fitq", "tier1_bits": 1046, "compact_weights": False}, "MCG or MUL1"),
    ]:
        with pytest.raises(ValueError, match=match):
            compile_mixed_trellis(**{**common, **bad_overrides})

    # Three-tier mixed trellis rejects ungated activation
    with pytest.raises(ValueError, match="gated activation"):
        compile_mixed_trellis3(
            size_m=16,
            hidden_size=512,
            intermediate_size=256,
            tier0_num_experts=2,
            tier1_num_experts=2,
            tier2_num_experts=2,
            top_k=2,
            max_m_blocks=16,
            sms=48,
            max_shared_mem=101376,
            force_tile_config=(64, 128, 64, 128),
            activation="relu2",
        )


def test_meta_buffers_explicit_allocation_owners_across_all_ergo_capacities() -> None:
    """Catch #9: rotation_gate stays FP16 across m1..m4096; fc2 aliases via allocation_owners
    without relying on meta .data_ptr() (which is 0 for all meta tensors).
    """
    all_caps = [
        # (size_m, warp_specialized, moe_block_size)
        (1, False, 8),
        (16, False, 8),
        (80, False, 8),
        (128, False, 8),
        (256, True, 16),
        (1024, True, 16),
        (2048, True, 16),
        (2752, True, 16),
        (4096, True, 16),
    ]
    owner_dtypes = set()
    for size_m, ws, blk in all_caps:
        plan = SimpleNamespace(
            workspace_sms=48,
            size_m=size_m,
            top_k=ERGO_TOPK,
            hidden_size=ERGO_HIDDEN,
            intermediate_size=768,
            direct_topk_routes=False,
            moe_block_size=blk,
            max_m_blocks=size_m * ERGO_TOPK + 512,
            blocks_per_sm=1,
            row_addresses=False,
            fused_input_rotation=False,
            warp_specialized=ws,
            ws_prerotate=False,
            activation="relu2",
            fc2_dtype="bf16",
            topk_sum=SimpleNamespace(
                full_rotation_output_dtype="bf16",
                route_num_experts=ERGO_EXPERTS,
            ),
        )
        buf = make_mixed_trellis_buffers(plan, device=torch.device("meta"), sms=48)
        cap_rows = size_m * ERGO_TOPK
        # Owner dtype MUST stay FP16 uniformly across all capacities (no Exl3WorkspaceLayout conflict)
        assert buf.rotation_gate.dtype == torch.float16
        owner_dtypes.add(buf.rotation_gate.dtype)
        # No wasted duplicate rotation_up buffer for ungated cooperative OR WS
        assert buf.rotation_up is buf.rotation_gate
        # Ungated FC1 is 1 * intermediate_size (not 2x)
        assert tuple(buf.fc1.shape) == (cap_rows, 768)
        assert buf.fc1.dtype == torch.float16
        assert tuple(buf.activated.shape) == (cap_rows, 768)
        assert buf.activated.dtype == torch.float16
        # fc2 is BF16 view aliasing rotation_gate via explicit allocation_owners metadata
        assert buf.fc2.dtype == torch.bfloat16
        assert tuple(buf.fc2.shape) == (cap_rows, ERGO_HIDDEN)
        assert buf.fc2.numel() * buf.fc2.element_size() == buf.rotation_gate.numel() * buf.rotation_gate.element_size()
        assert buf.allocation_owners == {"fc2": "rotation_gate"}
        # allocation_owners is a property, not a dataclass field, so shipping exporters
        # iterating dataclasses.fields(buffers) observe the exact unchanged field set.
        assert "allocation_owners" not in {f.name for f in fields(buf)}
        # Confirm meta data_ptr() is 0 everywhere (proving why explicit allocation_owners is mandatory!)
        assert buf.fc1.untyped_storage().data_ptr() == 0
        assert buf.rotation_gate.untyped_storage().data_ptr() == 0
        assert buf.fc2.untyped_storage().data_ptr() == 0
    assert owner_dtypes == {torch.float16}

    # Gated FP16 default keeps allocation_owners is None and distinct rotation_up on cooperative
    gated_plan = SimpleNamespace(
        workspace_sms=48,
        size_m=16,
        top_k=8,
        hidden_size=4096,
        intermediate_size=768,
        direct_topk_routes=False,
        moe_block_size=8,
        max_m_blocks=512,
        blocks_per_sm=1,
        row_addresses=False,
        fused_input_rotation=False,
        warp_specialized=False,
        ws_prerotate=False,
        activation="silu",
        fc2_dtype="fp16",
        topk_sum=SimpleNamespace(full_rotation_output_dtype="bf16", route_num_experts=256),
    )
    gated_buf = make_mixed_trellis_buffers(gated_plan, device=torch.device("meta"), sms=48)
    assert gated_buf.allocation_owners is None
    assert gated_buf.fc2 is gated_buf.rotation_gate
    assert gated_buf.rotation_up is not gated_buf.rotation_gate
    assert tuple(gated_buf.fc1.shape) == (16 * 8, 2 * 768)


@pytest.mark.parametrize(
    ("rank", "expected_640", "expected_768"),
    [
        (0, 170, 86),
        (1, 170, 86),
        (2, 171, 85),
        (3, 171, 85),
        (4, 171, 85),
        (5, 171, 85),
    ],
)
def test_compact_trellis_layout_ungated_ergo_tp6_rotated_widths(
    rank: int, expected_640: int, expected_768: int
) -> None:
    """Verify 7-row compact descriptor ABI with gate_counts==(0,0) on all 6 Ergo TP6 ranks
    (171x640 + 85x768 and 170x640 + 86x768) plus 1 padded K5 dummy slot.
    """
    # Actual Ergo RankUnits::Rotated ownership pattern (world=6, layer=0, 32 H128 units).
    widths = [
        sum(1 for u in range(ERGO_INTERMEDIATE // 128) if (32 * e + u) % 6 == rank) * 128
        for e in range(ERGO_EXPERTS)
    ]
    assert widths.count(640) == expected_640
    assert widths.count(768) == expected_768
    # 256 K4 experts in tier 0, 1 padded slot (slot 256) for tier 1 (K5 dummy).
    gate_row = [-1] * (ERGO_EXPERTS + 1)
    up_row = [*range(ERGO_EXPERTS), -1]
    down_row = [*range(ERGO_EXPERTS), -1]
    width_row = [*widths, -1]

    packed, payloads, counts = mixed_trellis_module._compact_trellis_layout(
        [gate_row, up_row, down_row, width_row],
        hidden_size=ERGO_HIDDEN,
        intermediate_size=768,
        bits=(4, 5),
        descriptor_bits=9,
    )
    assert len(packed) == 7
    assert counts == ((0, ERGO_EXPERTS, ERGO_EXPERTS), (0, 0, 0))
    # Zero gate bytes; tier0 up and down bytes match sum(H * w_e * 4 / 32) int32 elements exactly.
    expected_i32 = sum(ERGO_HIDDEN * w * 4 // 32 for w in widths)
    assert payloads == ((expected_i32, expected_i32), (0, 0))
    assert all(v == -1 for v in packed[4])  # gate offsets all -1
    assert packed[5][0] == 0
    assert packed[6][0] == 0
    assert packed[5][-1] == -1 and packed[6][-1] == -1


def test_expert_partial_abi_and_ergo_rot_partial_validation() -> None:
    """Verify 6-pointer shipping ABI vs 7-pointer checked ABI and Ergo format validation."""
    base_params = list(inspect.signature(ExpertPartial.__call__).parameters.keys())
    checked_params = list(inspect.signature(ExpertPartialChecked.__call__).parameters.keys())
    assert "nonfinite_flag" not in base_params
    assert checked_params == [
        *base_params[:7],  # self, fc2, svh, ids, expert_map, row_map, out
        "nonfinite_flag",
        *base_params[7:],  # region_rows, rows, local_experts, experts, stream
    ]

    # Default ExpertPartial works with shipping defaults
    op_default = ExpertPartial(4096, 8, "bf16", rotated=True)
    assert op_default.fc2_dtype == "fp16" and op_default.check_nonfinite is False

    # [I5] ExpertPartial(check_nonfinite=True) MUST fail closed instead of silently building
    # an unchecked 6-pointer kernel; ExpertPartialChecked enforces check_nonfinite=True.
    with pytest.raises(ValueError, match="ExpertPartialChecked"):
        ExpertPartial(8192, 8, "i8", rotated=True, check_nonfinite=True)
    with pytest.raises(ValueError, match="requires check_nonfinite=True"):
        ExpertPartialChecked(8192, 8, "i8", rotated=True, check_nonfinite=False)
    op_checked = ExpertPartialChecked(8192, 8, "i8", rotated=True, fc2_dtype="bf16", check_nonfinite=True)
    assert op_checked.fc2_dtype == "bf16" and op_checked.check_nonfinite is True
    op_checked_default = ExpertPartialChecked(8192, 8, "nvfp4r", rotated=True, fc2_dtype="bf16")
    assert op_checked_default.check_nonfinite is True

    # Rejects bf16 when rotated=False and non-bool check_nonfinite
    with pytest.raises(ValueError, match="rotated=True"):
        ExpertPartial(8192, 8, "i8", rotated=False, fc2_dtype="bf16")
    with pytest.raises(ValueError, match="unsupported expert partial fc2_dtype"):
        ExpertPartial(8192, 8, "i8", rotated=True, fc2_dtype="fp32")
    with pytest.raises(ValueError, match="check_nonfinite must be a bool"):
        ExpertPartial(8192, 8, "i8", rotated=True, check_nonfinite=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="requires bf16"):
        compile_ergo_exl3_rot_partial_aot(format="i6", fc2_dtype="fp16")
    # [N4] compile_ergo_exl3_rot_partial_aot accepts canonical formats only (no 'nvfp4' alias shim)
    for bad_fmt in ("nvfp4", "i8r", "fp4", "invalid"):
        with pytest.raises(ValueError, match="unsupported rotated Ergo EXL3 partial format"):
            compile_ergo_exl3_rot_partial_aot(format=bad_fmt)

    # Verify Ergo partial row bytes for all 4 Phase 1a wire formats
    assert partial_row_bytes(ERGO_HIDDEN, "bf16") == ERGO_HIDDEN * 2
    assert partial_row_bytes(ERGO_HIDDEN, "nvfp4r") == ERGO_HIDDEN // 2 + ERGO_HIDDEN // 16 + 16
    assert partial_row_bytes(ERGO_HIDDEN, "fp8") == ERGO_HIDDEN + ERGO_HIDDEN // 32
    assert partial_row_bytes(ERGO_HIDDEN, "i8") == ERGO_HIDDEN + ERGO_HIDDEN // 32 + ERGO_HIDDEN // 64


def test_topk_sum_bf16_admission_and_guards() -> None:
    """W4A16TopKSumKernel admits element_dtype='bf16' strictly for uncoupled reply_format=0."""
    k_bf16 = W4A16TopKSumKernel(
        topk=8,
        hidden_size=8192,
        element_dtype="bf16",
        full_rotation=True,
        full_rotation_output_dtype="bf16",
        num_experts=256,
        route_num_experts=256,
        use_expert_map=True,
    )
    assert k_bf16.is_fp16 is False
    for bad_kw in (
        {"coupled_hadamard": True},
        {"reply_format": 1},
        {"row_addresses": True},
    ):
        with pytest.raises(ValueError, match="bf16 full-rotation top-k sum"):
            W4A16TopKSumKernel(
                topk=8,
                hidden_size=8192,
                element_dtype="bf16",
                full_rotation=True,
                full_rotation_output_dtype="bf16",
                num_experts=256,
                route_num_experts=256,
                use_expert_map=True,
                **bad_kw,
            )


def test_bind_mixed_trellis_ungated_requires_gate_suh_none(monkeypatch) -> None:
    """[N5] Ungated bind_mixed_trellis requires rotations.gate_suh is None and binds up_suh."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    hidden, inter, num_live = 256, 128, 2
    total_slots = num_live + 1
    packed_desc, payloads, _ = mixed_trellis_module._compact_trellis_layout(
        [[-1] * total_slots, [0, 1, -1], [0, 1, -1], [128, 128, -1]],
        hidden_size=hidden,
        intermediate_size=inter,
        bits=(4, 5),
        descriptor_bits=9,
    )
    desc = torch.tensor(packed_desc, dtype=torch.int32).flatten().contiguous()
    desc._mt_projection_counts = ((0, 0), (num_live, 0))
    g2c = torch.arange(num_live, dtype=torch.int32)
    dummy_u8 = torch.zeros(4, dtype=torch.uint8)
    inter_rot = torch.ones((total_slots, 2 * inter), dtype=torch.float16).contiguous()
    up_suh = torch.ones((total_slots, hidden), dtype=torch.float16).contiguous()
    down_svh = torch.ones((total_slots, hidden), dtype=torch.float16).contiguous()
    tier0 = SimpleNamespace(
        num_experts=num_live,
        trellis_codebook="mul1",
        intermediate_rotations=inter_rot[:num_live],
        gate_suh=None,
        up_suh=up_suh[:num_live],
        down_svh=down_svh[:num_live],
        w13=torch.zeros(payloads[0][0], dtype=torch.int32),
        w2=torch.zeros(payloads[0][1], dtype=torch.int32),
        w13_scale=dummy_u8,
        w2_scale=dummy_u8,
        w13_global_scale=torch.ones(num_live, dtype=torch.float32),
        w2_global_scale=torch.ones(num_live, dtype=torch.float32),
    )
    tier1 = SimpleNamespace(
        num_experts=1,
        trellis_codebook="mul1",
        intermediate_rotations=inter_rot[num_live:],
        gate_suh=None,
        up_suh=up_suh[num_live:],
        down_svh=down_svh[num_live:],
        w13=torch.zeros(4, dtype=torch.int32),
        w2=torch.zeros(4, dtype=torch.int32),
        w13_scale=dummy_u8,
        w2_scale=dummy_u8,
        w13_global_scale=torch.ones(1, dtype=torch.float32),
        w2_global_scale=torch.empty(0, dtype=torch.float32),
    )
    fake_launch = SimpleNamespace(
        activation="relu2",
        fc2_dtype="bf16",
        tier0_num_experts=num_live,
        tier1_num_experts=1,
        tier0_bits=4,
        tier1_bits=5,
        hidden_size=hidden,
        intermediate_size=inter,
        compact_weights=True,
        paired_boundary=None,
        warp_specialized=False,
        fc1_tile_n=128,
        trellis_codebook="mul1",
        broadcast_suh=False,
        broadcast_svh=False,
        fitq_srow_bytes=2,
        fitq_ws_a8_fused_reduce=False,
        topk_sum=SimpleNamespace(route_num_experts=num_live),
    )

    # Non-None gate_suh (even empty) MUST be rejected for ungated activations.
    for bad_gate_suh in (
        torch.ones((total_slots, hidden), dtype=torch.float16),
        torch.empty(0, dtype=torch.float16),
    ):
        rot_bad = MixedTrellisRotations(
            intermediate=inter_rot, gate_suh=bad_gate_suh, up_suh=up_suh, down_svh=down_svh
        )
        with pytest.raises(ValueError, match="gate SUH must be None for ungated"):
            bind_mixed_trellis(
                tier0, tier1, g2c, desc, rot_bad, fake_launch,
                gate_experts=(0, 0), up_experts=(num_live, 0),
            )

    # gate_suh=None succeeds and binds up_suh pointer into gate_suh_ptr slot.
    rot_ok = MixedTrellisRotations(
        intermediate=inter_rot, gate_suh=None, up_suh=up_suh, down_svh=down_svh
    )
    binding = bind_mixed_trellis(
        tier0, tier1, g2c, desc, rot_ok, fake_launch,
        gate_experts=(0, 0), up_experts=(num_live, 0),
    )
    assert binding.gate_suh_ptr._pointer == binding.up_suh_ptr._pointer == up_suh.data_ptr()


@pytest.mark.parametrize("size_m", [1, 16, 80, 128])
@pytest.mark.parametrize("tier_bits", [(4, 5), (4, 6), (4, 8), (6, 6), (8, 8)])
@pytest.mark.parametrize("intermediate_size", [768, 3584])
@pytest.mark.parametrize("fc2_dtype", ["bf16", "fp16"])
def test_sm121_ungated_k4_decode_construction_and_cache_key(
    monkeypatch,
    size_m: int,
    tier_bits: tuple[int, int],
    intermediate_size: int,
    fc2_dtype: str,
) -> None:
    """W4A16MixedTrellisUngatedK4Decode constructs cleanly across K4/K5/K6/K8
    (mixed and uniform), unified N128/K64 3-stage 2-CTA/SM geometry, cap=1..128,
    reports exact persistent SMEM bytes, and keeps zero live dims in __cache_key__."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_ergo_k4 import (
        W4A16MixedTrellisUngatedK4Decode,
        _ergo_persistent_smem_layout,
    )

    _mock_cuda_props(monkeypatch)
    t0_b, t1_b = tier_bits
    p0_b = 6 if t0_b == 8 else t0_b
    p1_b = 6 if t1_b == 8 else t1_b
    kw = _base_ungated_moe_kwargs(
        size_m=size_m,
        intermediate_size=intermediate_size,
        fc2_dtype=fc2_dtype,
        max_m_blocks=512,
    )
    d = W4A16FusedMoeKernel(**{**kw, "trellis_bits": p0_b})
    t0 = W4A16FusedMoeKernel(**{**kw, "num_experts": 15, "trellis_bits": p0_b})
    t1 = W4A16FusedMoeKernel(**{**kw, "num_experts": 1, "trellis_bits": p1_b})
    k = W4A16MixedTrellisUngatedK4Decode(
        driver=d,
        tier0=t0,
        tier1=t1,
        descriptor_bits=9,
        compact_weights=(intermediate_size == 768),
        tier0_bits=t0_b,
        tier1_bits=t1_b,
        preserve_parent_shared_words=False,
    )
    assert k.persistent_tile_n == 128
    assert k.persistent_tile_k == 64
    assert k.tier0_bits == t0_b
    assert k.tier1_bits == t1_b
    assert k.is_uniform_bits is (t0_b == t1_b)
    assert k.is_m1_bucket is (size_m == 1)
    assert k.fc2_is_bf16 is (fc2_dtype == "bf16")
    assert k.fc2_max_chunk == 1
    assert k.persistent_stages == 3
    assert k.persistent_ctas_per_sm == 2
    assert k.epilogue_passes == 1
    assert k.use_ready_list is False
    _, _, _, _, _, expected_words = _ergo_persistent_smem_layout(
        k.persistent_tile_n,
        k.persistent_tile_k,
        k.max_bits,
        k.persistent_stages,
        k.persistent_a_slab_bytes,
        k.epilogue_passes,
    )
    assert k.shared_words == expected_words
    assert "sm121_ungated_k4_decode_persistent" in repr(k.__cache_key__)
    # Identical static config produces identical cache key.
    k2 = W4A16MixedTrellisUngatedK4Decode(
        driver=d,
        tier0=t0,
        tier1=t1,
        descriptor_bits=9,
        compact_weights=(intermediate_size == 768),
        tier0_bits=t0_b,
        tier1_bits=t1_b,
        preserve_parent_shared_words=False,
    )
    assert k.__cache_key__ == k2.__cache_key__


def test_sm121_ungated_k8_distinct_cache_key_from_k6(monkeypatch) -> None:
    """(8, 8) and (6, 6) share surrogate parent K6 kernels yet keep distinct cache keys."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_ergo_k4 import (
        W4A16MixedTrellisUngatedK4Decode,
    )

    _mock_cuda_props(monkeypatch)
    kw = _base_ungated_moe_kwargs(size_m=16, intermediate_size=3584, max_m_blocks=128)
    d = W4A16FusedMoeKernel(**{**kw, "trellis_bits": 6})
    t0 = W4A16FusedMoeKernel(**{**kw, "num_experts": 15, "trellis_bits": 6})
    t1 = W4A16FusedMoeKernel(**{**kw, "num_experts": 1, "trellis_bits": 6})
    k6 = W4A16MixedTrellisUngatedK4Decode(
        driver=d, tier0=t0, tier1=t1, tier0_bits=6, tier1_bits=6
    )
    k8 = W4A16MixedTrellisUngatedK4Decode(
        driver=d, tier0=t0, tier1=t1, tier0_bits=8, tier1_bits=8
    )
    assert k6.__cache_key__ != k8.__cache_key__
    assert k6.shared_words < k8.shared_words
    assert k6.tier0_bits == 6 and k8.tier0_bits == 8


def test_sm121_ungated_k4_decode_fail_closed_guards(monkeypatch) -> None:
    """W4A16MixedTrellisUngatedK4Decode rejects gated, >128 cap, non-m8, and non-relu2."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_ergo_k4 import (
        W4A16MixedTrellisUngatedK4Decode,
    )

    _mock_cuda_props(monkeypatch)
    for bad_kw in (
        {"activation": "silu", "fc2_dtype": "fp16"},
        {"size_m": 256},
        {"moe_block_size": 16},
    ):
        kw = _base_ungated_moe_kwargs(**bad_kw)
        d = W4A16FusedMoeKernel(**kw)
        t0 = W4A16FusedMoeKernel(**{**kw, "num_experts": 15, "trellis_bits": 4})
        t1 = W4A16FusedMoeKernel(**{**kw, "num_experts": 1, "trellis_bits": 5})
        with pytest.raises(ValueError, match="W4A16MixedTrellisUngatedK4Decode"):
            W4A16MixedTrellisUngatedK4Decode(
                driver=d, tier0=t0, tier1=t1, compact_weights=True
            )


def test_expert_partial_checked_sm121_gated_and_sm120_untouched() -> None:
    """Base ExpertPartial and ExpertPartialChecked remain untouched (zero SM120 leakage);
    ExpertPartialCheckedSM121 enables PDL and wide-CTA nvfp4r only on SM121."""
    from b12x.moe._shared.kernels.w4a16.expert_partial import (
        ExpertPartialCheckedSM121,
    )

    # Base classes retain original attributes untouched for SM120 / non-Ergo paths.
    ep_base = ExpertPartial(4096, 8, "nvfp4", rotated=True)
    assert not hasattr(ep_base, "use_pdl")
    assert not hasattr(ep_base, "row_warps")

    ep_chk_base = ExpertPartialChecked(8192, 8, "nvfp4r", rotated=True, fc2_dtype="bf16")
    assert not hasattr(ep_chk_base, "use_pdl")
    assert not hasattr(ep_chk_base, "row_warps")

    # SM121 specialization enables PDL and wide-CTA nvfp4r.
    ep_sm121_nv = ExpertPartialCheckedSM121(8192, 8, "nvfp4r", rotated=True, fc2_dtype="bf16")
    assert ep_sm121_nv.use_pdl is True
    assert ep_sm121_nv.row_warps == 32
    assert ep_sm121_nv.row_threads == 1024
    assert ep_sm121_nv.row_slabs == 2

    ep_sm121_2k = ExpertPartialCheckedSM121(2048, 8, "nvfp4r", rotated=True, fc2_dtype="bf16")
    assert ep_sm121_2k.row_warps == 16
    assert ep_sm121_2k.row_threads == 512
    assert ep_sm121_2k.row_slabs == 1

    ep_sm121_1k = ExpertPartialCheckedSM121(1024, 8, "nvfp4r", rotated=True, fc2_dtype="bf16")
    assert ep_sm121_1k.row_warps == 8
    assert ep_sm121_1k.row_threads == 256
    assert ep_sm121_1k.row_slabs == 1

    ep_sm121_i8 = ExpertPartialCheckedSM121(8192, 8, "i8", rotated=True, fc2_dtype="bf16")
    assert ep_sm121_i8.use_pdl is True


@pytest.mark.parametrize("intermediate_size,eligible", [(8064, True), (8192, False)])
def test_sm121_ungated_decode_width_limit_dispatch(monkeypatch, intermediate_size: int, eligible: bool) -> None:
    """The block cache word holds the live width in 13 bits: 8064 (widest H128
    width below 8192) dispatches the SM121 decode kernel, 8192 falls back to the
    generic cooperative kernel instead of aliasing ROT_READY."""
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_ergo_k4 import (
        ERGO_DECODE_MAX_INTERMEDIATE,
        W4A16MixedTrellisUngatedK4Decode,
    )

    assert ERGO_DECODE_MAX_INTERMEDIATE == 8064
    selected: list[object] = []

    def _fake_compile(kernel, *args, **kwargs):
        selected.append(kernel)
        return object()

    target = aot_target.TARGETS["sm121"]
    monkeypatch.setattr(mt, "_CACHE", {})
    monkeypatch.setattr(mt, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mt, "compile_w4a16_topk_sum", lambda **kw: object())
    monkeypatch.setattr(mt, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mt, "_trellis256_execution_lut", lambda dev, cb: None)
    monkeypatch.setattr(aot_target, "_ACTIVE_TARGET", target)
    _mock_cuda_props(monkeypatch)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (12, 1))
    mt.compile_mixed_trellis(
        size_m=16,
        hidden_size=8192,
        intermediate_size=intermediate_size,
        tier0_num_experts=255,
        tier1_num_experts=1,
        top_k=8,
        max_m_blocks=128,
        sms=target.multi_processor_count,
        max_shared_mem=target.shared_memory_per_block_optin,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        activation="relu2",
        fc2_dtype="bf16",
        rotation_input_dtype="bf16",
    )
    assert len(selected) == 1
    assert isinstance(selected[0], W4A16MixedTrellisUngatedK4Decode) is eligible
    assert isinstance(selected[0], W4A16MixedTrellisKernel)


@pytest.mark.parametrize("intermediate_size", [8192, 8320])
def test_sm121_ungated_decode_constructor_refuses_widths_past_cache_field(
    monkeypatch, intermediate_size: int
) -> None:
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_ergo_k4 import (
        W4A16MixedTrellisUngatedK4Decode,
    )

    _mock_cuda_props(monkeypatch)
    kw = _base_ungated_moe_kwargs(intermediate_size=intermediate_size)
    d = W4A16FusedMoeKernel(**kw)
    t0 = W4A16FusedMoeKernel(**{**kw, "num_experts": 15, "trellis_bits": 4})
    t1 = W4A16FusedMoeKernel(**{**kw, "num_experts": 1, "trellis_bits": 5})
    with pytest.raises(ValueError, match="13 bits"):
        W4A16MixedTrellisUngatedK4Decode(driver=d, tier0=t0, tier1=t1, tier0_bits=4, tier1_bits=5)
    kw = _base_ungated_moe_kwargs(intermediate_size=8064)
    d = W4A16FusedMoeKernel(**kw)
    t0 = W4A16FusedMoeKernel(**{**kw, "num_experts": 15, "trellis_bits": 4})
    t1 = W4A16FusedMoeKernel(**{**kw, "num_experts": 1, "trellis_bits": 5})
    W4A16MixedTrellisUngatedK4Decode(driver=d, tier0=t0, tier1=t1, tier0_bits=4, tier1_bits=5)


def test_sm121_ungated_decode_constructor_refuses_tags_past_cache_field(monkeypatch) -> None:
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_ergo_k4 import (
        W4A16MixedTrellisUngatedK4Decode,
    )

    _mock_cuda_props(monkeypatch)
    kw = _base_ungated_moe_kwargs(max_m_blocks=2048)
    d = W4A16FusedMoeKernel(**kw)
    t0 = W4A16FusedMoeKernel(**{**kw, "num_experts": 15, "trellis_bits": 4})
    t1 = W4A16FusedMoeKernel(**{**kw, "num_experts": 1, "trellis_bits": 5})
    with pytest.raises(ValueError, match="11 bits"):
        W4A16MixedTrellisUngatedK4Decode(driver=d, tier0=t0, tier1=t1, tier0_bits=4, tier1_bits=5)
