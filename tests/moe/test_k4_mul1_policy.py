"""Unit tests for the static per-shape K4 MUL1 MoE kernel policy table."""

from __future__ import annotations

import contextvars
from dataclasses import replace
import inspect
import threading
from types import SimpleNamespace

import pytest

from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import (
    K4Mul1DecodePolicy,
    K4Mul1TopKSumPolicy,
    K4Mul1WSPolicy,
    get_k4_mul1_policy_mode,
    k4_mul1_policy_mode,
    k4_mul1_policy_override,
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

    # MCG codebook, unclamped silu, compact weights, wire, row addresses, or full GLM (H=6144,
    # unclamped silu) stay default on both SM120 and SM121; non-V4.1 A8 stays default on SM121.
    for cap_cc in ((12, 0), (12, 1)):
        for kw in (
            dict(codebook="mcg"),
            dict(has_swiglu_limit=False),
            dict(compact_weights=True),
            dict(ws_wire=True),
            dict(row_addresses=True),
            dict(hidden_size=6144, tier0_bits=4, tier1_bits=5, has_swiglu_limit=False),
        ):
            base = dict(
                hidden_size=4096, intermediate_size=1024, top_k=8, tier0_bits=3, tier1_bits=4,
                codebook="mul1", activation="silu", has_swiglu_limit=True,
                compact_weights=False, row_addresses=False, ws_wire=False, activations="a16",
                capacity=2752, block=64, capability=cap_cc,
            )
            base.update(kw)
            assert resolve_k4_mul1_ws_policy(**base) == K4Mul1WSPolicy()
    assert resolve_k4_mul1_ws_policy(
        hidden_size=4096, intermediate_size=1024, top_k=8, tier0_bits=3, tier1_bits=4,
        codebook="mul1", activation="silu", has_swiglu_limit=True,
        compact_weights=False, row_addresses=False, ws_wire=False, activations="a8",
        capacity=2752, block=64, capability=(12, 1),
    ) == K4Mul1WSPolicy()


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


@pytest.mark.parametrize("inter", (512, 768, 1024, 2048))
def test_ernie55f_compact_sm120_decode_preserves_ernie_tuning(inter: int) -> None:
    # Compact ERNIE 5.5 Flash MUL1 (4, 5) on SM120 decode retains ernie55f_sm120
    # (matching pre-#278 fc7e7a80 W4A16MixedTrellisSM120K4Decode behavior).
    p120 = resolve_k4_mul1_decode_policy(
        hidden_size=2048,
        intermediate_size=inter,
        top_k=10,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="situ",
        has_swiglu_limit=False,
        compact_weights=True,
        full_rotation_output_dtype="fp32",
        capability=(12, 0),
    )
    assert p120.profile_id == "ernie55f_sm120"
    assert p120.is_ernie_sm120 and not p120.is_ernie_sm121
    assert p120.enable_k4_decode
    assert p120.sm120_persistent_stages == 3
    assert p120.sm120_persistent_ctas_per_sm == (4 if inter >= 2048 else 3)
    assert p120.sm120_rot_splits_m1 == (8 if inter >= 2048 else 4)
    assert p120.sm120_rot_nanosleep == 16
    assert p120.sm120_fc2_wait_nanosleep == 32
    assert p120.sm120_medm_fc1_stages == 2
    assert p120.sm120_medm_direct_prerot

    # SM121 decode and WS prefill both gated ERNIE on `not compact_weights` in fc7e7a80.
    assert resolve_k4_mul1_decode_policy(
        hidden_size=2048,
        intermediate_size=inter,
        top_k=10,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="situ",
        has_swiglu_limit=False,
        compact_weights=True,
        full_rotation_output_dtype="bf16",
        capability=(12, 1),
    ) == K4Mul1DecodePolicy()
    assert resolve_k4_mul1_ws_policy(
        hidden_size=2048,
        intermediate_size=inter,
        top_k=10,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="situ",
        has_swiglu_limit=False,
        compact_weights=True,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capacity=2752,
        block=64,
        capability=(12, 0),
    ) == K4Mul1WSPolicy()


def test_ernie55f_compact_sm120_non_256_multiple_stays_default() -> None:
    # I=384 is not a multiple of 256, matching fc7e7a80's `intermediate_size % 256 == 0`.
    assert resolve_k4_mul1_decode_policy(
        hidden_size=2048,
        intermediate_size=384,
        top_k=10,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="situ",
        has_swiglu_limit=False,
        compact_weights=True,
        full_rotation_output_dtype="fp32",
        capability=(12, 0),
    ) == K4Mul1DecodePolicy()


def test_policy_mode_and_overrides_are_context_and_thread_local() -> None:
    barrier = threading.Barrier(2)
    results: dict[str, object] = {}
    errors: list[BaseException] = []

    def glmf_ws() -> K4Mul1WSPolicy:
        return resolve_k4_mul1_ws_policy(
            hidden_size=4096,
            intermediate_size=1024,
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

    def glmf_dec() -> K4Mul1DecodePolicy:
        return resolve_k4_mul1_decode_policy(
            hidden_size=4096,
            intermediate_size=1024,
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

    def worker_legacy() -> None:
        try:
            with k4_mul1_policy_mode("legacy"):
                barrier.wait(timeout=5.0)
                results["legacy_mode"] = get_k4_mul1_policy_mode()
                results["legacy_ws"] = glmf_ws()
                barrier.wait(timeout=5.0)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def worker_override() -> None:
        try:
            with k4_mul1_policy_override(
                ws={"fused_fc1_act": False},
                decode={"wait_nanosleep": 32},
            ):
                barrier.wait(timeout=5.0)
                results["override_mode"] = get_k4_mul1_policy_mode()
                results["override_ws"] = glmf_ws()
                results["override_dec"] = glmf_dec()
                barrier.wait(timeout=5.0)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=worker_legacy)
    t2 = threading.Thread(target=worker_override)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not errors, errors
    assert results["legacy_mode"] == "legacy"
    assert results["legacy_ws"] == K4Mul1WSPolicy()
    assert results["override_mode"] == "auto"
    assert results["override_ws"].profile_id == "glmf_mul1_sm121"
    assert not results["override_ws"].fused_fc1_act
    assert results["override_dec"].wait_nanosleep == 32

    # Main thread remains completely unaffected.
    assert get_k4_mul1_policy_mode() == "auto"
    assert glmf_ws().fused_fc1_act
    assert glmf_dec().wait_nanosleep == 64

    # ContextVar isolation across separate contextvars.Context objects.
    ctx_a = contextvars.Context()
    ctx_b = contextvars.Context()
    with k4_mul1_policy_mode("legacy"), k4_mul1_policy_override(ws={"stream_store": False}):
        assert get_k4_mul1_policy_mode() == "legacy"
        assert ctx_a.run(get_k4_mul1_policy_mode) == "auto"
        assert ctx_a.run(glmf_ws).fused_fc1_act
        assert ctx_b.run(glmf_dec).wait_nanosleep == 64


def test_fused_fc1_act_requires_bidir_claim_in_policy_and_ws_kernel(monkeypatch) -> None:
    with pytest.raises(ValueError, match="fused_fc1_act requires bidir_claim"):
        K4Mul1WSPolicy(fused_fc1_act=True, bidir_claim=False)

    with k4_mul1_policy_override(ws={"fused_fc1_act": True, "bidir_claim": False}):
        with pytest.raises(ValueError, match="fused_fc1_act requires bidir_claim"):
            resolve_k4_mul1_ws_policy(
                hidden_size=4096,
                intermediate_size=1024,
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

    torch = pytest.importorskip("torch")
    pytest.importorskip("cutlass")
    from b12x.moe._shared.kernels.w4a16.kernel import W4A16FusedMoeKernel
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import W4A16MixedTrellisWSKernel

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (12, 1))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_a, **_k: SimpleNamespace(
            multi_processor_count=48, shared_memory_per_block_optin=101376
        ),
    )

    def make_ws_moe(
        *,
        num_experts: int,
        hidden: int,
        inter: int,
        top_k: int,
        bits: int,
        activation: str,
        swiglu_limit: float | None,
    ) -> W4A16FusedMoeKernel:
        return W4A16FusedMoeKernel(
            size_m=2048,
            hidden_size=hidden,
            intermediate_size=inter,
            num_experts=num_experts,
            top_k=top_k,
            activation=activation,
            swiglu_limit=swiglu_limit,
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            fc1_tile_n=128,
            fc1_tile_k=64,
            fc2_tile_n=128,
            fc2_tile_k=64,
            moe_block_size=64,
            max_m_blocks=256,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=bits,
            trellis_codebook="mul1",
            intermediate_rotation=True,
            full_rotation=True,
            rotation_input_dtype="bf16",
            workspace_sms=48,
            schedule_whole_tiles=True,
        )

    # Even if policy has bidir_claim=True + fused_fc1_act=True, forcing ws_dynamic=False
    # clears ws_bidir_claim and must be rejected rather than running an untested non-bidir path.
    with k4_mul1_policy_override(ws={"force_dynamic_tiles": False, "bidir_claim": True, "fused_fc1_act": True}):
        with pytest.raises(ValueError, match="fused_fc1_act requires ws_bidir_claim"):
            W4A16MixedTrellisWSKernel(
                driver=make_ws_moe(num_experts=4, hidden=4096, inter=1024, top_k=8, bits=3, activation="silu", swiglu_limit=10.0),
                tier0=make_ws_moe(num_experts=2, hidden=4096, inter=1024, top_k=8, bits=3, activation="silu", swiglu_limit=10.0),
                tier1=make_ws_moe(num_experts=2, hidden=4096, inter=1024, top_k=8, bits=4, activation="silu", swiglu_limit=10.0),
                max_shared_mem=101376,
                ws_tile_n=(256, 256),
                dynamic_tiles=False,
            )

    # ERNIE SM121 keeps the tile_n == 256 requirement for fusion (never fuses at tile_fc1=128).
    ernie_128 = W4A16MixedTrellisWSKernel(
        driver=make_ws_moe(num_experts=4, hidden=2048, inter=1024, top_k=10, bits=4, activation="situ", swiglu_limit=None),
        tier0=make_ws_moe(num_experts=2, hidden=2048, inter=1024, top_k=10, bits=4, activation="situ", swiglu_limit=None),
        tier1=make_ws_moe(num_experts=2, hidden=2048, inter=1024, top_k=10, bits=5, activation="situ", swiglu_limit=None),
        max_shared_mem=101376,
        ws_tile_n=(128, 256),
    )
    assert ernie_128.ernie_sm121
    assert not ernie_128.ws_fused_fc1_act

    ernie_256 = W4A16MixedTrellisWSKernel(
        driver=make_ws_moe(num_experts=4, hidden=2048, inter=1024, top_k=10, bits=4, activation="situ", swiglu_limit=None),
        tier0=make_ws_moe(num_experts=2, hidden=2048, inter=1024, top_k=10, bits=4, activation="situ", swiglu_limit=None),
        tier1=make_ws_moe(num_experts=2, hidden=2048, inter=1024, top_k=10, bits=5, activation="situ", swiglu_limit=None),
        max_shared_mem=101376,
        ws_tile_n=(256, 256),
    )
    assert ernie_256.ernie_sm121
    assert ernie_256.ws_fused_fc1_act and ernie_256.ws_bidir_claim


def test_k4_decode_explicit_tier_pair_guard_and_compact_ernie_sm120() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("cutlass")
    from b12x.moe._shared.kernels.w4a16.kernel import W4A16FusedMoeKernel
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_k4 import (
        W4A16MixedTrellisK4Decode,
        W4A16MixedTrellisSM120K4Decode,
    )

    def make_dec_moe(
        *,
        num_experts: int,
        hidden: int,
        inter: int,
        top_k: int,
        bits: int,
        activation: str,
        sms: int,
    ) -> W4A16FusedMoeKernel:
        return W4A16FusedMoeKernel(
            size_m=1,
            hidden_size=hidden,
            intermediate_size=inter,
            num_experts=num_experts,
            top_k=top_k,
            activation=activation,
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            fc1_tile_n=128,
            fc1_tile_k=64,
            fc2_tile_n=128,
            fc2_tile_k=64,
            moe_block_size=8,
            max_m_blocks=32,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=bits,
            trellis_codebook="mul1",
            intermediate_rotation=True,
            full_rotation=True,
            rotation_input_dtype="bf16",
            workspace_sms=sms,
            schedule_whole_tiles=True,
        )

    # SM121 K4 decode rejects unsupported pairs even under direct construction / override.
    for bad_b0, bad_b1 in ((6, 4), (2, 4), (5, 4), (3, 5), (3, 6), (2, 3), (5, 6)):
        with pytest.raises(ValueError, match="W4A16MixedTrellisK4Decode"):
            W4A16MixedTrellisK4Decode(
                driver=make_dec_moe(num_experts=4, hidden=512, inter=256, top_k=2, bits=bad_b0, activation="silu", sms=48),
                tier0=make_dec_moe(num_experts=2, hidden=512, inter=256, top_k=2, bits=bad_b0, activation="silu", sms=48),
                tier1=make_dec_moe(num_experts=2, hidden=512, inter=256, top_k=2, bits=bad_b1, activation="silu", sms=48),
            )

    # SM121 K4 decode accepts the exact supported pair set.
    for ok_b0, ok_b1 in ((3, 4), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6)):
        k4 = W4A16MixedTrellisK4Decode(
            driver=make_dec_moe(num_experts=4, hidden=512, inter=256, top_k=2, bits=ok_b0, activation="silu", sms=48),
            tier0=make_dec_moe(num_experts=2, hidden=512, inter=256, top_k=2, bits=ok_b0, activation="silu", sms=48),
            tier1=make_dec_moe(num_experts=2, hidden=512, inter=256, top_k=2, bits=ok_b1, activation="silu", sms=48),
        )
        assert (k4.tier0.trellis_bits, k4.tier1.trellis_bits) == (ok_b0, ok_b1)

    # Compact ERNIE SM120 decode resolves ernie_sm120=True for I=512/768 and False for I=384.
    for inter, expect_ernie in ((384, False), (512, True), (768, True)):
        k120 = W4A16MixedTrellisSM120K4Decode(
            driver=make_dec_moe(num_experts=4, hidden=2048, inter=inter, top_k=10, bits=4, activation="situ", sms=188),
            tier0=make_dec_moe(num_experts=2, hidden=2048, inter=inter, top_k=10, bits=4, activation="situ", sms=188),
            tier1=make_dec_moe(num_experts=2, hidden=2048, inter=inter, top_k=10, bits=5, activation="situ", sms=188),
            compact_weights=True,
        )
        assert k120.ernie_sm120 is expect_ernie
        assert k120.decode_policy_profile == ("ernie55f_sm120" if expect_ernie else "default")


@pytest.mark.parametrize("capability", ((12, 0), (12, 1)))
@pytest.mark.parametrize("width", (128, 256, 384, 512, 640, 1280))
@pytest.mark.parametrize("activation,limit", (("silu", None), ("silu_post_clamp", 10.0)))
def test_ling_fixed64_is_explicit_static_k4_policy(capability, width, activation, limit):
    from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import ling3_fixed64_decode_policy

    args = dict(hidden_size=4096, intermediate_size=width, route_num_experts=512,
                top_k=8, tier0_bits=4, tier1_bits=5, codebook="mul1", activation=activation,
                swiglu_limit=limit, compact_weights=False, capability=capability)
    policy = ling3_fixed64_decode_policy(**args)
    assert policy.enable_k4_decode and policy.static_persistent_dispatch
    assert policy.sm120_medm_direct_prerot == (capability == (12, 0))
    assert policy.profile_id == f"ling3_fixed64_sm{capability[0]}{capability[1]}"
    # The existing resolver is untouched, and a same-sized legacy program
    # cannot silently select the explicit Ling class.
    legacy_args = {k: v for k, v in args.items() if k not in ("swiglu_limit", "route_num_experts")}
    legacy = resolve_k4_mul1_decode_policy(**legacy_args, has_swiglu_limit=limit is not None)
    assert not legacy.profile_id.startswith("ling3_")
    for key, value in [("route_num_experts", 256), ("compact_weights", True), ("codebook", "fitq"),
                       ("tier1_bits", 6), ("intermediate_size", 192), ("swiglu_limit", 7.0)]:
        with pytest.raises(ValueError, match="Ling fixed64"):
            ling3_fixed64_decode_policy(**{**args, key: value})
    for bad_activation, bad_limit in (("silu", 10.0), ("silu_post_clamp", None),
                                      ("silu", 0.0), ("silu_post_clamp", 0.0)):
        with pytest.raises(ValueError, match="Ling fixed64"):
            ling3_fixed64_decode_policy(**{**args, "activation": bad_activation,
                                          "swiglu_limit": bad_limit})


def test_fitq_q_ws_policy_qwen4_long_prefill():
    """Long Qwen4 uses unfused FC1, plain FC2 stores and 64 x 256 FC1 tiles."""
    common = dict(
        top_k=8, tier0_bits=2, tier1_bits=3, codebook="fitq", activation="silu", has_swiglu_limit=False,
        compact_weights=False, row_addresses=False, ws_wire=False, activations="a16", capability=(12, 0),
    )
    qwen4 = dict(common, hidden_size=2048, intermediate_size=512)
    standard = K4Mul1WSPolicy(
        profile_id="fitq_q_sm120", force_dynamic_tiles=True, bidir_claim=True,
        stream_store=True, stream_store_fc1=False, stream_store_fc2=False,
        fused_fc1_act=True, widen_fc1_from_128_to_256=True, widen_fc2_from_128_to_256=True,
        act_ctas_per_sm_small_block=10, q_gate_pad=True,
    )
    cases = {
        (256, 32): replace(standard, stream_store=False),
        (512, 64): replace(standard, stream_store=False),
        (1024, 64): replace(standard, fused_fc1_act=False),
        (4096, 64): replace(standard, fused_fc1_act=False, override_prerotate=False),
    }
    for (capacity, block), expected in cases.items():
        assert resolve_k4_mul1_ws_policy(**qwen4, capacity=capacity, block=block, fitq_q=True) == expected

    # On other shapes the 128 MiB boundary still uses prerotation and fused FC1.
    in_tile = replace(standard, stream_store_fc2=True, override_prerotate=False,
                      fused_fc1_act=False, q_fc1_32x512=True)
    for hidden, inter, top_k, expected_4096 in (
        (512, 512, 8, standard),
        (2048, 1536, 4, standard),
        (4096, 1024, 8, in_tile),
    ):
        other = dict(common, hidden_size=hidden, intermediate_size=inter, top_k=top_k)
        for capacity, expected in ((1024, standard), (4096, expected_4096)):
            assert resolve_k4_mul1_ws_policy(**other, capacity=capacity, block=64, fitq_q=True) == expected

    sm121 = dict(qwen4, capability=(12, 1))
    assert resolve_k4_mul1_ws_policy(**sm121, capacity=1024, block=64, fitq_q=True) == K4Mul1WSPolicy(
        profile_id="fitq_q_sm121", force_dynamic_tiles=True, bidir_claim=True,
        stream_store=True, fused_fc1_act=True,
        widen_fc1_from_128_to_256=True, widen_fc2_from_128_to_256=True,
    )


@pytest.mark.parametrize("hidden,inter,limit,in_tile_from", [
    (2048, 512, False, 2048), (4096, 2048, True, None), (4096, 1024, True, 2047), (2048, 256, False, 2752),
])
def test_fitq_q_sm120_paired_programs_rotate_like_the_flat_ones(hidden, inter, limit, in_tile_from):
    """One measured rule for flat and paired FITQ Q A16 prefill on SM120 (#1099): Qwen4 rotates FC1's input in the
    tiles from capacity 2048, GLM Flash TP1 hoists at every capacity, other shapes follow the 128 MiB boundary."""
    for capacity in (256, 1024, 2047, 2048, 2752, 4096):
        flat, *paired = (
            resolve_k4_mul1_ws_policy(
                hidden_size=hidden, intermediate_size=inter, top_k=8, tier0_bits=lo, tier1_bits=hi, codebook="fitq",
                activation="silu", has_swiglu_limit=limit, compact_weights=False, row_addresses=False, ws_wire=False,
                activations="a16", capacity=capacity, block=64, capability=(12, 0), fitq_q=True)
            for lo, hi in ((2, 2), (2, 3), (3, 4), (4, 5)))
        assert all(p == flat for p in paired), (capacity, flat, paired)
        in_tile = in_tile_from is not None and capacity >= in_tile_from
        assert flat.override_prerotate is (False if in_tile else None), capacity


@pytest.mark.parametrize("inter", (384, 768, 1152, 2304))
@pytest.mark.parametrize("activations", ("a16", "a8"))
def test_v41_mul1_k2p5_ws_policy(inter: int, activations: str) -> None:
    def resolve(capability, **overrides):
        kwargs = dict(
            hidden_size=5120, intermediate_size=inter, top_k=6, tier0_bits=25, tier1_bits=3,
            codebook="mul1", activation="silu", has_swiglu_limit=True,
            compact_weights=False, row_addresses=False, ws_wire=False, activations=activations,
            capacity=4096, block=64, capability=capability,
        )
        kwargs.update(overrides)
        return resolve_k4_mul1_ws_policy(**kwargs)

    a8 = activations == "a8"
    p120 = resolve((12, 0))
    assert p120.profile_id == "v41_mul1_sm120"
    assert p120.override_prerotate is True
    assert p120.widen_fc1_from_128_to_256 == (inter % 256 == 0)
    assert p120.widen_fc1_from_128_to_192 == (a8 and inter % 256 != 0)

    p121 = resolve((12, 1))
    assert p121.profile_id == "v41_mul1_sm121"
    # A16 rotates in the FC1 producers on GB10. A8 rotates in the FC1 tiles at
    # the TP widths, shared between producer and consumer warps (duel #935);
    # width 2304 hoists INT8 rows.
    # Programs of 4096 rows take the 32x384 FC1 tile at widths 384 and 1152.
    intile = a8 and inter != 2304
    for capacity in (2048, 2752, 4096):
        p121 = resolve((12, 1), capacity=capacity)
        wide = a8 and inter in (384, 1152) and capacity == 4096
        assert p121.override_prerotate is (a8 and not intile)
        assert p121.a8_coop_rotate is intile
        assert p121.a8_fast_inv is a8
        assert p121.a8_fc1_32x384 is wide
        assert p121.a8_narrow_warps is (a8 and inter in (384, 1152) and not wide)
        assert p121.widen_fc1_from_128_to_192 == (not (a8 and inter == 768) and not wide)
        assert p121.widen_fc1_from_128_to_256 == (a8 and inter == 768)
    assert not resolve((12, 1), block=32).a8_fc1_32x384
    assert not (p120.a8_coop_rotate or p120.a8_fast_inv or p120.a8_narrow_warps or p120.a8_fc1_32x384)

    for pol in (p120, p121):
        # Width 384's three-block A8 FC2 K loop reads its bound from the tile header.
        assert pol.a8_header_k == (a8 and inter == 384)
        assert pol.force_dynamic_tiles
        assert not (pol.bidir_claim or pol.fused_fc1_act or pol.stream_store)

    # Other tier pairs, row addresses, other targets and legacy mode keep the default recipe.
    assert resolve((12, 0), tier0_bits=3, tier1_bits=4) == K4Mul1WSPolicy()
    assert resolve((12, 0), row_addresses=True) == K4Mul1WSPolicy()
    assert resolve((9, 0)) == K4Mul1WSPolicy()
    with k4_mul1_policy_mode("legacy"):
        assert resolve((12, 1)) == K4Mul1WSPolicy()
    with k4_mul1_policy_override(ws={"override_prerotate": False}):
        assert resolve((12, 0)).override_prerotate is False


@pytest.mark.parametrize(
    ("profile_id", "hidden", "inter", "top_k", "b0", "b1", "activation", "has_limit"),
    [
        ("glmf_mul1_a8_sm120", 4096, 2048, 8, 3, 4, "silu", True),
        ("glmf_mul1_a8_sm120", 4096, 1024, 8, 3, 4, "silu", True),
        ("glmf_mul1_a8_sm120", 4096, 384, 8, 3, 4, "silu", True),
        ("hy4f_mul1_a8_sm120", 1536, 1536, 16, 4, 5, "silu", True),
        ("hy4f_mul1_a8_sm120", 1536, 768, 16, 4, 5, "silu", True),
        ("hy4f_mul1_a8_sm120", 1536, 384, 16, 4, 5, "silu", True),
        ("hy4_mul1_a8_sm120", 6144, 2048, 8, 4, 5, "silu", True),
        ("hy4_mul1_a8_sm120", 6144, 1024, 8, 4, 5, "silu", True),
        ("ernie55f_mul1_a8_sm120", 2048, 2048, 10, 4, 5, "situ", False),
        ("ernie55f_mul1_a8_sm120", 2048, 1024, 10, 4, 5, "situ", False),
        ("qwen4moe_mul1_a8_sm120", 2048, 512, 8, 4, 5, "silu", False),
        ("qwen4moe_mul1_a8_sm120", 2048, 256, 8, 4, 5, "silu", False),
        ("qwen4moe_mul1_a8_sm120", 2048, 512, 8, 2, 3, "silu", False),
        ("qwen4moe_mul1_a8_sm120", 2048, 256, 8, 2, 3, "silu", False),
        ("ling3_mul1_a8_sm120", 4096, 1280, 8, 4, 5, "silu", True),
        ("ling3_mul1_a8_sm120", 4096, 640, 8, 4, 5, "silu", True),
        ("ling3_mul1_a8_sm120", 4096, 1280, 8, 4, 5, "silu_post_clamp", True),
        ("ling3_mul1_a8_sm120", 4096, 640, 8, 4, 5, "silu_post_clamp", True),
        ("ling3_mul1_a8_sm120", 4096, 1280, 8, 4, 5, "silu", False),
    ],
)
def test_cross_family_mul1_ws_a8_sm120_policy(
    profile_id: str,
    hidden: int,
    inter: int,
    top_k: int,
    b0: int,
    b1: int,
    activation: str,
    has_limit: bool,
) -> None:
    def resolve(capability, **overrides):
        kwargs = dict(
            hidden_size=hidden,
            intermediate_size=inter,
            top_k=top_k,
            tier0_bits=b0,
            tier1_bits=b1,
            codebook="mul1",
            activation=activation,
            has_swiglu_limit=has_limit,
            compact_weights=False,
            row_addresses=False,
            ws_wire=False,
            activations="a8",
            capacity=2048,
            block=64,
            capability=capability,
        )
        kwargs.update(overrides)
        return resolve_k4_mul1_ws_policy(**kwargs)

    p120 = resolve((12, 0))
    assert p120.profile_id == profile_id
    assert not p120.is_ernie_sm120 and not p120.is_ernie_sm121
    assert p120.force_dynamic_tiles
    assert p120.override_prerotate is True
    assert p120.widen_fc1_from_128_to_256 == (inter % 256 == 0)
    assert p120.widen_fc1_from_128_to_192 == (inter % 256 != 0 and inter % 192 == 0)
    assert p120.widen_fc2_from_128_to_256
    assert p120.a8_header_k == (inter // 128 <= 3)
    assert not (p120.use_k4_pipe or p120.bidir_claim or p120.fused_fc1_act or p120.stream_store)

    # SM121, non-SM12x, legacy mode, compact, merged-wave, wire, and MCG stay default.
    assert resolve((12, 1)) == K4Mul1WSPolicy()
    assert resolve((9, 0)) == K4Mul1WSPolicy()
    for bad in (
        dict(compact_weights=True),
        dict(row_addresses=True),
        dict(ws_wire=True),
        dict(codebook="mcg"),
    ):
        assert resolve((12, 0), **bad) == K4Mul1WSPolicy()
    with k4_mul1_policy_mode("legacy"):
        assert resolve((12, 0)) == K4Mul1WSPolicy()
    with k4_mul1_policy_override(ws={"override_prerotate": False}):
        assert resolve((12, 0)).override_prerotate is False


def test_cross_family_mul1_ws_a8_rejects_ungated_and_invalid_shapes() -> None:
    common = dict(
        codebook="mul1",
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a8",
        capacity=2048,
        block=64,
        capability=(12, 0),
    )
    # Ergo ungated relu2, full GLM unclamped H=6144, ERNIE clamped, Ling post-clamp without limit.
    for kw in (
        dict(hidden_size=8192, intermediate_size=4096, top_k=8, tier0_bits=4, tier1_bits=5,
             activation="relu2", has_swiglu_limit=False),
        dict(hidden_size=6144, intermediate_size=2048, top_k=8, tier0_bits=4, tier1_bits=5,
             activation="silu", has_swiglu_limit=False),
        dict(hidden_size=2048, intermediate_size=2048, top_k=10, tier0_bits=4, tier1_bits=5,
             activation="situ", has_swiglu_limit=True),
        dict(hidden_size=4096, intermediate_size=1280, top_k=8, tier0_bits=4, tier1_bits=5,
             activation="silu_post_clamp", has_swiglu_limit=False),
    ):
        assert resolve_k4_mul1_ws_policy(**(common | kw)) == K4Mul1WSPolicy()


@pytest.mark.parametrize("inter", (384, 1024, 2048))
def test_hy4_mul1_sm120_ws_a16_policy(inter: int) -> None:
    is_384 = inter == 384
    is_wide = inter >= 2048
    base = dict(
        hidden_size=6144,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=4,
        tier1_bits=5,
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=True,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capability=(12, 0),
    )
    p2048 = resolve_k4_mul1_ws_policy(**base, capacity=2048, block=64)
    assert p2048.profile_id == "hy4_mul1_sm120"
    assert p2048.use_k4_pipe and p2048.force_dynamic_tiles
    assert p2048.bidir_claim == (not is_384)
    assert p2048.stream_store == (not is_384)
    assert p2048.fused_fc1_act == (not is_384 and is_wide)
    assert p2048.widen_fc1_from_128_to_256 == (inter % 256 == 0)
    assert p2048.widen_fc1_from_128_to_192 == is_384
    assert p2048.widen_fc2_from_128_to_256
    assert p2048.act_ctas_per_sm_small_block == 10

    p4096 = resolve_k4_mul1_ws_policy(**base, capacity=4096, block=64)
    assert p4096.fused_fc1_act == (not is_384)

    p256 = resolve_k4_mul1_ws_policy(**base, capacity=256, block=32)
    assert not p256.stream_store and not p256.fused_fc1_act

    # Full GLM (unclamped), SM121, and legacy mode stay default.
    assert resolve_k4_mul1_ws_policy(**(base | dict(has_swiglu_limit=False)), capacity=2048, block=64) == K4Mul1WSPolicy()
    assert resolve_k4_mul1_ws_policy(**(base | dict(capability=(12, 1))), capacity=2048, block=64) == K4Mul1WSPolicy()
    with k4_mul1_policy_mode("legacy"):
        assert resolve_k4_mul1_ws_policy(**base, capacity=2048, block=64) == K4Mul1WSPolicy()


@pytest.mark.parametrize("inter", (256, 512))
@pytest.mark.parametrize("bits", ((4, 5), (2, 3)))
def test_qwen4moe_mul1_sm120_ws_a16_policy(inter: int, bits: tuple[int, int]) -> None:
    base = dict(
        hidden_size=2048,
        intermediate_size=inter,
        top_k=8,
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        codebook="mul1",
        activation="silu",
        has_swiglu_limit=False,
        compact_weights=False,
        row_addresses=False,
        ws_wire=False,
        activations="a16",
        capability=(12, 0),
    )
    p2048 = resolve_k4_mul1_ws_policy(**base, capacity=2048, block=64)
    assert p2048.profile_id == "qwen4moe_mul1_sm120"
    assert p2048.use_k4_pipe == (4 in bits)
    assert p2048.force_dynamic_tiles and p2048.bidir_claim and p2048.stream_store
    assert p2048.fused_fc1_act
    assert p2048.widen_fc1_from_128_to_256 and p2048.widen_fc2_from_128_to_256
    assert p2048.act_ctas_per_sm_small_block == 10

    p256 = resolve_k4_mul1_ws_policy(**base, capacity=256, block=32)
    assert not p256.stream_store and not p256.fused_fc1_act

    # Clamped, SM121, and legacy mode stay default.
    assert resolve_k4_mul1_ws_policy(**(base | dict(has_swiglu_limit=True)), capacity=2048, block=64) == K4Mul1WSPolicy()
    assert resolve_k4_mul1_ws_policy(**(base | dict(capability=(12, 1))), capacity=2048, block=64) == K4Mul1WSPolicy()
    with k4_mul1_policy_mode("legacy"):
        assert resolve_k4_mul1_ws_policy(**base, capacity=2048, block=64) == K4Mul1WSPolicy()


@pytest.mark.parametrize("arch,size_m", (("sm120", 1), ("sm121", 80)))
def test_ling_fixed64_routed_overrides(monkeypatch, arch, size_m):
    torch = pytest.importorskip("torch")
    pytest.importorskip("cutlass")
    from b12x._lib.aot_target import TARGETS
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis
    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
    from b12x.moe._shared.kernels.w4a16.v41_mul1_decode import sm121_mul1_routed_decode_override
    from b12x.moe._shared.kernels.w4a16.v41_mul1_n128_k64 import sm120_mul1_routed_decode_override

    target = TARGETS[arch]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: target.compute_capability)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: target)
    slots = route_pack_capacity(size_m * 8, 8, 512, topk=8)[1]
    args = dict(size_m=size_m, hidden_size=4096, intermediate_size=1280,
                tier0_num_experts=512, tier1_num_experts=512, route_num_experts=512,
                top_k=8, max_m_blocks=(slots + 7) // 8, sms=target.multi_processor_count,
                max_shared_mem=target.shared_memory_per_block_optin,
                force_tile_config=(64, 128, 64, 128), tier0_bits=4, tier1_bits=5,
                trellis_codebook="mul1", full_rotation_output_dtype="bf16", ling_fixed64=True)

    # Stop after real kernel selection, before CUDA compilation.
    class Selected(Exception):
        pass

    def check_kernel(kernel, requested, max_shared_mem):
        assert kernel.decode_policy_profile == f"ling3_fixed64_{arch}"
        raise Selected

    monkeypatch.setattr(mixed_trellis, "_apply_mixed_residency", check_kernel)
    with pytest.raises(Selected):
        mixed_trellis.compile_mixed_trellis(**args)
    for override, key in ((sm120_mul1_routed_decode_override, "_mul1_routed_decode_override"),
                          (sm121_mul1_routed_decode_override, "_sm121_mul1_routed_decode_override")):
        with override(True):
            with pytest.raises(ValueError, match="Ling fixed64 requires the canonical"):
                mixed_trellis.compile_mixed_trellis(**args)
            with pytest.raises(Selected):
                mixed_trellis.compile_mixed_trellis(**args, **{key: False})
