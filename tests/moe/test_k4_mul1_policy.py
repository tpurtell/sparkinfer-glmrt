"""Unit tests for the static per-shape K4 MUL1 MoE kernel policy table."""

from __future__ import annotations

import inspect
import pytest

from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import (
    K4Mul1DecodePolicy,
    K4Mul1TopKSumPolicy,
    K4Mul1WSPolicy,
    get_k4_mul1_policy_mode,
    k4_mul1_policy_mode,
    resolve_k4_mul1_decode_policy,
    resolve_k4_mul1_topk_sum_policy,
    resolve_k4_mul1_ws_policy,
)


def test_ernie55f_ws_policy_exact_sm120_and_sm121() -> None:
    p120 = resolve_k4_mul1_ws_policy(
        hidden_size=2048,
        intermediate_size=2048,
        top_k=10,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="situ",
        has_swiglu_limit=False,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=2752,
        block=64,
        capability=(12, 0),
    )
    assert p120.profile_id == "ernie55f_sm120"
    assert p120.is_ernie_sm120 and not p120.is_ernie_sm121
    assert p120.use_k4_pipe and p120.force_dynamic_tiles
    assert p120.widen_fc1_from_128_to_256
    assert not p120.bidir_claim and not p120.fused_fc1_act and not p120.stream_store

    p121 = resolve_k4_mul1_ws_policy(
        hidden_size=2048,
        intermediate_size=1024,
        top_k=10,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="situ",
        has_swiglu_limit=False,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=2752,
        block=64,
        capability=(12, 1),
    )
    assert p121.profile_id == "ernie55f_sm121"
    assert p121.is_ernie_sm121 and not p121.is_ernie_sm120
    assert p121.use_k4_pipe and p121.force_dynamic_tiles
    assert p121.bidir_claim and p121.stream_store and p121.fused_fc1_act


@pytest.mark.parametrize("inter", (1024, 2048))
def test_glmf_mul1_sm121_ws_and_decode_policy(inter: int) -> None:
    ws_2752 = resolve_k4_mul1_ws_policy(
        hidden_size=4096,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=3,
        tier1_bits=4,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=2752,
        block=64,
        capability=(12, 1),
    )
    assert ws_2752.profile_id == "glmf_mul1_sm121"
    assert not ws_2752.is_ernie_sm121 and not ws_2752.is_ernie_sm120
    assert ws_2752.use_k4_pipe and ws_2752.force_dynamic_tiles
    assert ws_2752.bidir_claim and ws_2752.stream_store and not ws_2752.fused_fc1_act

    ws_2048 = resolve_k4_mul1_ws_policy(
        hidden_size=4096,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=3,
        tier1_bits=4,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=2048,
        block=64,
        capability=(12, 1),
    )
    assert ws_2048.profile_id == "glmf_mul1_sm121"
    assert ws_2048.bidir_claim and ws_2048.stream_store and ws_2048.fused_fc1_act

    ws_4096 = resolve_k4_mul1_ws_policy(
        hidden_size=4096,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=3,
        tier1_bits=4,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=4096,
        block=64,
        capability=(12, 1),
    )
    assert ws_4096.profile_id == "glmf_mul1_sm121"
    assert ws_4096.bidir_claim and ws_4096.stream_store and ws_4096.fused_fc1_act

    ws_256 = resolve_k4_mul1_ws_policy(
        hidden_size=4096,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=3,
        tier1_bits=4,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=256,
        block=64,
        capability=(12, 1),
    )
    assert ws_256.profile_id == "glmf_mul1_sm121"
    assert not ws_256.stream_store
    assert ws_256.fused_fc1_act

    dec = resolve_k4_mul1_decode_policy(
        hidden_size=4096,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=3,
        tier1_bits=4,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        full_rotation_output_dtype="bf16",
        capability=(12, 1),
    )
    assert dec.profile_id == "glmf_mul1_sm121"
    assert dec.enable_k4_decode and dec.preserve_parent_shared_words
    assert not dec.use_bw_aw_decode and dec.use_branchless_rot and dec.use_act_l2_evict
    assert dec.sync_before_poll_and_epilogue
    assert not dec.static_persistent_dispatch
    assert dec.rot_splits_m1 is not None and 1 <= dec.rot_splits_m1 <= 7
    assert dec.rot_splits_other is not None and 1 <= dec.rot_splits_other <= 7


@pytest.mark.parametrize("inter", (256, 384, 768, 1536))
def test_hy4f_mul1_sm121_ws_and_decode_policy(inter: int) -> None:
    ws_256 = resolve_k4_mul1_ws_policy(
        hidden_size=1536,
        intermediate_size=inter,
        top_k=16,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=256,
        block=64,
        capability=(12, 1),
    )
    assert ws_256.profile_id == "hy4f_mul1_sm121"
    assert ws_256.use_k4_pipe and ws_256.force_dynamic_tiles
    assert ws_256.bidir_claim and not ws_256.stream_store and ws_256.fused_fc1_act
    assert not ws_256.widen_fc1_from_128_to_192

    ws = resolve_k4_mul1_ws_policy(
        hidden_size=1536,
        intermediate_size=inter,
        top_k=16,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=2752,
        block=64,
        capability=(12, 1),
    )
    assert ws.profile_id == "hy4f_mul1_sm121"
    assert ws.use_k4_pipe and ws.force_dynamic_tiles
    assert ws.bidir_claim and ws.stream_store
    assert ws.widen_fc2_from_128_to_256
    assert ws.widen_fc1_from_128_to_256 == (inter % 256 == 0)
    assert ws.widen_fc1_from_128_to_192 == (inter == 384)
    assert ws.fused_fc1_act == (inter != 384)

    dec = resolve_k4_mul1_decode_policy(
        hidden_size=1536,
        intermediate_size=inter,
        top_k=16,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        full_rotation_output_dtype="bf16",
        capability=(12, 1),
    )
    assert dec.profile_id == "hy4f_mul1_sm121"
    assert dec.enable_k4_decode and not dec.use_bw_aw_decode and dec.use_branchless_rot
    assert dec.sync_before_poll_and_epilogue
    assert dec.keep_l2_small_m1 == (inter <= 512)
    assert not dec.static_persistent_dispatch
    assert dec.rot_splits_m1 is not None and 1 <= dec.rot_splits_m1 <= 7
    assert dec.rot_splits_other is not None and 1 <= dec.rot_splits_other <= 7


@pytest.mark.parametrize("inter", (1024, 2048))
def test_glmf_mul1_sm120_ws_and_decode_policy(inter: int) -> None:
    is_wide = inter >= 2048
    ws_2752 = resolve_k4_mul1_ws_policy(
        hidden_size=4096,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=3,
        tier1_bits=4,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=2752,
        block=64,
        capability=(12, 0),
    )
    assert ws_2752.profile_id == "glmf_mul1_sm120"
    assert not ws_2752.is_ernie_sm120 and not ws_2752.is_ernie_sm121
    assert ws_2752.use_k4_pipe and ws_2752.force_dynamic_tiles
    assert ws_2752.bidir_claim and ws_2752.stream_store
    assert ws_2752.fused_fc1_act == is_wide
    assert ws_2752.widen_fc1_from_128_to_256 and ws_2752.widen_fc2_from_128_to_256

    ws_4096 = resolve_k4_mul1_ws_policy(
        hidden_size=4096,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=3,
        tier1_bits=4,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=4096,
        block=64,
        capability=(12, 0),
    )
    assert ws_4096.profile_id == "glmf_mul1_sm120"
    assert ws_4096.use_k4_pipe and ws_4096.bidir_claim and ws_4096.stream_store
    assert ws_4096.fused_fc1_act

    ws_256 = resolve_k4_mul1_ws_policy(
        hidden_size=4096,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=3,
        tier1_bits=4,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=256,
        block=64,
        capability=(12, 0),
    )
    assert ws_256.profile_id == "glmf_mul1_sm120"
    assert not ws_256.stream_store
    assert ws_256.fused_fc1_act == is_wide

    dec = resolve_k4_mul1_decode_policy(
        hidden_size=4096,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=3,
        tier1_bits=4,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        full_rotation_output_dtype="fp32",
        capability=(12, 0),
    )
    assert dec.profile_id == "glmf_mul1_sm120"
    assert dec.enable_k4_decode and dec.use_branchless_rot and dec.sm120_min_blocks_per_mp
    assert not dec.static_persistent_dispatch
    assert dec.sm120_persistent_stages == 4 and dec.sm120_persistent_ctas_per_sm == 3
    assert dec.sm120_rot_splits_m1 == 8 and dec.sm120_rot_splits_other == 4
    assert dec.sm120_rot_nanosleep == 16 and dec.sm120_fc2_wait_nanosleep == 32
    assert dec.sm120_medm_fc1_stages == 3 and not dec.sm120_medm_direct_prerot


@pytest.mark.parametrize("inter", (256, 384, 768, 1536))
def test_hy4f_mul1_sm120_ws_and_decode_policy(inter: int) -> None:
    is_384 = inter == 384
    ws_256_b32 = resolve_k4_mul1_ws_policy(
        hidden_size=1536,
        intermediate_size=inter,
        top_k=16,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=256,
        block=32,
        capability=(12, 0),
    )
    assert ws_256_b32.profile_id == "hy4f_mul1_sm120"
    assert ws_256_b32.use_k4_pipe and ws_256_b32.force_dynamic_tiles
    assert not ws_256_b32.fused_fc1_act
    assert not ws_256_b32.stream_store
    assert ws_256_b32.act_ctas_per_sm_small_block == 10
    assert ws_256_b32.widen_fc1_from_128_to_192 == is_384
    assert ws_256_b32.widen_fc1_from_128_to_256 == (not is_384)

    ws_2752 = resolve_k4_mul1_ws_policy(
        hidden_size=1536,
        intermediate_size=inter,
        top_k=16,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=2752,
        block=64,
        capability=(12, 0),
    )
    assert ws_2752.profile_id == "hy4f_mul1_sm120"
    assert ws_2752.use_k4_pipe and ws_2752.force_dynamic_tiles
    assert ws_2752.bidir_claim == (not is_384)
    assert ws_2752.stream_store == (not is_384)
    assert ws_2752.fused_fc1_act == (not is_384)
    assert ws_2752.widen_fc1_from_128_to_192 == is_384
    assert ws_2752.widen_fc1_from_128_to_256 == (not is_384)
    assert ws_2752.widen_fc2_from_128_to_256

    dec = resolve_k4_mul1_decode_policy(
        hidden_size=1536,
        intermediate_size=inter,
        top_k=16,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        full_rotation_output_dtype="fp32",
        capability=(12, 0),
    )
    assert dec.profile_id == "hy4f_mul1_sm120"
    assert dec.enable_k4_decode and dec.use_branchless_rot and dec.sm120_min_blocks_per_mp
    assert not dec.static_persistent_dispatch
    assert dec.sm120_persistent_stages == 4
    assert dec.sm120_persistent_ctas_per_sm == 3
    assert dec.sm120_rot_splits_m1 == 3
    assert dec.sm120_rot_splits_other == 3
    assert dec.sm120_medm_fc1_stages == 2


def test_non_target_and_legacy_sm120_stay_default() -> None:
    # Unsupported compute capability (e.g. SM90) stays default for glmf/hy4f.
    for h, i, k, b0, b1 in (
        (4096, 1024, 8, 3, 4),
        (4096, 2048, 8, 3, 4),
        (1536, 384, 16, 4, 5),
        (1536, 1536, 16, 4, 5),
    ):
        assert resolve_k4_mul1_ws_policy(
            hidden_size=h, intermediate_size=i, top_k=k, tier0_bits=b0, tier1_bits=b1,
            codebook="mul1", activation="silu", has_swiglu_limit=True,
            compact_weights=False, row_addresses=False, ws_wire=False, activations="a16",
            capacity=2752, block=64, capability=(9, 0),
        ) == K4Mul1WSPolicy()
        assert resolve_k4_mul1_decode_policy(
            hidden_size=h, intermediate_size=i, top_k=k, tier0_bits=b0, tier1_bits=b1,
            codebook="mul1", activation="silu", has_swiglu_limit=True,
            compact_weights=False, full_rotation_output_dtype="fp32", capability=(9, 0),
        ) == K4Mul1DecodePolicy()
        with k4_mul1_policy_mode("legacy"):
            assert resolve_k4_mul1_ws_policy(
                hidden_size=h, intermediate_size=i, top_k=k, tier0_bits=b0, tier1_bits=b1,
                codebook="mul1", activation="silu", has_swiglu_limit=True,
                compact_weights=False, row_addresses=False, ws_wire=False, activations="a16",
                capacity=2752, block=64, capability=(12, 0),
            ) == K4Mul1WSPolicy()
            assert resolve_k4_mul1_decode_policy(
                hidden_size=h, intermediate_size=i, top_k=k, tier0_bits=b0, tier1_bits=b1,
                codebook="mul1", activation="silu", has_swiglu_limit=True,
                compact_weights=False, full_rotation_output_dtype="fp32", capability=(12, 0),
            ) == K4Mul1DecodePolicy()

    # MCG codebook, unclamped silu, compact weights, wire, a8, or full GLM (H=6144) stay default
    # on both SM120 and SM121.
    for cap_cc in ((12, 0), (12, 1)):
        for kw in (
            dict(codebook="mcg"),
            dict(has_swiglu_limit=False),
            dict(compact_weights=True),
            dict(ws_wire=True),
            dict(row_addresses=True),
            dict(activations="a8"),
            dict(hidden_size=6144, tier0_bits=4, tier1_bits=5),
        ):
            base = dict(
                hidden_size=4096, intermediate_size=1024, top_k=8, tier0_bits=3, tier1_bits=4,
                codebook="mul1", activation="silu", has_swiglu_limit=True,
                compact_weights=False, row_addresses=False, ws_wire=False, activations="a16",
                capacity=2752, block=64, capability=cap_cc,
            )
            base.update(kw)
            assert resolve_k4_mul1_ws_policy(**base) == K4Mul1WSPolicy()


def test_legacy_mode_context_manager_and_no_live_request_args() -> None:
    assert get_k4_mul1_policy_mode() == "auto"
    with k4_mul1_policy_mode("legacy"):
        assert get_k4_mul1_policy_mode() == "legacy"
        # ERNIE stays active under legacy mode
        assert resolve_k4_mul1_ws_policy(
            hidden_size=2048, intermediate_size=1024, top_k=10, tier0_bits=4, tier1_bits=5,
            codebook="mul1", activation="situ", has_swiglu_limit=False,
            compact_weights=False, row_addresses=False, ws_wire=False, activations="a16",
            capacity=2752, block=64, capability=(12, 1),
        ).is_ernie_sm121
        # GLM Flash MUL1 reverts to default under legacy mode
        assert resolve_k4_mul1_ws_policy(
            hidden_size=4096, intermediate_size=1024, top_k=8, tier0_bits=3, tier1_bits=4,
            codebook="mul1", activation="silu", has_swiglu_limit=True,
            compact_weights=False, row_addresses=False, ws_wire=False, activations="a16",
            capacity=2752, block=64, capability=(12, 1),
        ) == K4Mul1WSPolicy()
    assert get_k4_mul1_policy_mode() == "auto"

    # Guard against live request quantities entering policy resolver signatures.
    forbidden = {"active_m", "live_m", "live_rows", "num_tokens", "batch_size", "seq_len", "occupancy"}
    for fn in (resolve_k4_mul1_ws_policy, resolve_k4_mul1_decode_policy, resolve_k4_mul1_topk_sum_policy):
        params = set(inspect.signature(fn).parameters)
        assert params.isdisjoint(forbidden), f"{fn.__name__} has forbidden live args: {params & forbidden}"


def test_topk_sum_policy_preserves_ernie_and_leaves_others_default() -> None:
    e121 = resolve_k4_mul1_topk_sum_policy(
        m=2752, topk=10, hidden_size=2048, full_rotation=True,
        full_rotation_output_dtype="fp32", coupled_hadamard=False,
        reply_format=0, row_addresses=False, capability=(12, 1),
    )
    assert e121.is_ernie_sm121 and e121.pdl_disable_1warp
    assert resolve_k4_mul1_topk_sum_policy(
        m=2752, topk=8, hidden_size=4096, full_rotation=True,
        full_rotation_output_dtype="bf16", coupled_hadamard=False,
        reply_format=0, row_addresses=False, capability=(12, 1),
    ) == K4Mul1TopKSumPolicy()
