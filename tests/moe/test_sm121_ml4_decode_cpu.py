"""Exercise real mixed-Trellis selection up to the device compiler boundary."""

import pytest

from b12x._lib.aot_target import target_for
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe._shared.kernels.w4a16.mixed_trellis_k4 import W4A16MixedTrellisK4Decode

HINT = "l2=2,pf1=0,pf2=0,pdl=1"


@pytest.fixture
def plan(monkeypatch):
    # Only compiler products and device queries are substituted. Use the
    # production driver, both tiers, packing, residency checks and cache.
    monkeypatch.setattr(mt, "_CACHE", {})
    monkeypatch.setattr(mt.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mt.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mt, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mt, "compile_w4a16_topk_sum", lambda **kw: object())
    monkeypatch.setattr(mt, "_trellis256_execution_lut", lambda *args: object())
    monkeypatch.setattr(mt, "b12x_compile", lambda kernel, *args, **kw: kernel)

    def select(capacity, arch="sm121", **extra):
        props = target_for(arch)
        monkeypatch.setattr(mt.torch.cuda, "get_device_properties", lambda device: props)
        monkeypatch.setattr(
            mt.torch.cuda, "get_device_capability", lambda device: props.compute_capability
        )
        options = dict(
            size_m=capacity,
            hidden_size=6144,
            intermediate_size=1280,
            route_num_experts=128,
            tier0_num_experts=128,
            tier1_num_experts=128,
            top_k=4,
            max_m_blocks=route_pack_capacity(capacity * 4, 8, 128, topk=4)[2],
            sms=props.multi_processor_count,
            workspace_sms=props.multi_processor_count,
            max_shared_mem=props.shared_memory_per_block_optin,
            force_tile_config=(64, 128, 64, 128),
            tier0_bits=4,
            tier1_bits=5,
            trellis_codebook="mcg",
            full_rotation_output_dtype="bf16",
            compact_weights=True,
            force_blocks_per_sm=2,
            decode_schedule=HINT,
        )
        return mt.compile_mixed_trellis(**(options | extra))

    return select


def test_ml4_compact_singleton_and_packed_selection(plan):
    for capacity in (1, 80):
        control = plan(capacity, _k4_decode_override=False)
        result = plan(capacity)
        assert type(control.compiled) is mt.W4A16MixedTrellisKernel
        assert isinstance(result.compiled, W4A16MixedTrellisK4Decode)
        assert result.compiled.static_persistent_dispatch
        assert result.compiled.sync_before_poll_and_epilogue
        assert result.compiled.decode_policy_profile == "ml4_compact_sm121"
        assert "ml4_compact_sm121" in result.compiled.__cache_key__[-1]
        assert result.compiled.is_m1_bucket == (capacity == 1)
        assert result.compiled.has_medm_arm == (capacity == 80)
        assert result.compiled.preserve_parent_shared_words
        assert result.shared_memory_bytes == control.shared_memory_bytes
        assert result.blocks_per_sm == 2 and result.decode_schedule == HINT
        assert result.compact_weights and not result.direct_topk_routes
        assert result.compiled.COMPACT_DESCRIPTOR_ROWS == 7
        assert result.compiled is not plan(capacity, decode_schedule=None).compiled
        with kernel_resolution_guard():
            assert plan(capacity).compiled is result.compiled
            assert plan(capacity, _k4_decode_override=False).compiled is control.compiled


def test_ml4_neighbors_and_overrides(plan):
    for capacity in (16, 128):
        assert type(plan(capacity).compiled) is mt.W4A16MixedTrellisKernel
    for other in (
        dict(compact_weights=False),
        dict(intermediate_size=1152),
        dict(intermediate_size=896),
        dict(tier1_bits=6),
        dict(tier0_bits=3),
        dict(activation="silu_post_clamp", swiglu_limit=10.0),
        dict(trellis_codebook="mul1"),
        dict(swiglu_limit=10.0),
        dict(full_rotation_output_dtype="fp32"),
    ):
        assert type(plan(80, **other).compiled) is mt.W4A16MixedTrellisKernel
    tp6 = plan(80, compact_weights=False, intermediate_size=1024)
    assert isinstance(tp6.compiled, W4A16MixedTrellisK4Decode)
    assert not tp6.compiled.preserve_parent_shared_words
    assert not tp6.compiled.static_persistent_dispatch
    assert not isinstance(plan(80, arch="sm120").compiled, W4A16MixedTrellisK4Decode)
    with pytest.raises(ValueError, match="evict-first only"):
        plan(80, decode_schedule="l2=2,pf1=1,pf2=0,pdl=1")
