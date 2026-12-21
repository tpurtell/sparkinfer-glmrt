"""MC-FITQ reaches the W4A16 kernels only through the mixed Trellis driver (CPU guards).

The mixed driver binds each FITQ tier's per-column FP16 fitq_srow tables to the
global-scale slots. The direct fused APIs keep the scalar per-expert global
scale, so their compile, run and launch paths must refuse FITQ outright.
"""

from __future__ import annotations

from dataclasses import replace
import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("torch")
pytest.importorskip("cutlass")

from b12x.moe._shared.kernels.w4a16 import kernel as w4a16  # noqa: E402
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mixed_trellis_mod  # noqa: E402
from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import (  # noqa: E402
    FITQ_WS_A8_CODE_MAX_MAG,
    FITQ_WS_A8_FP32_SAFETY,
    FITQ_WS_A8_MAX_INTERMEDIATE_SIZE,
    FITQ_WS_A8_MIN_ACCUM_SHIFT,
    FitqMixedTrellisWSA8Kernel,
    compute_fitq_w2_scale_bound,
    compute_fitq_ws_a8_accum_shift,
    fitq_ws_a8_fused_eligibility,
    normalize_fitq_ws_a8_tile_n,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (  # noqa: E402
    FitqWsA8ScratchContract,
    MixedTrellisBuffers,
    _validate_fitq_ws_a8_runtime_contract,
    run_bound_mixed_trellis,
)

REFUSAL = "only through the mixed Trellis driver"

FUSED = dict(
    size_m=8, hidden_size=512, intermediate_size=256, num_experts=8, top_k=2, activation="silu",
    apply_router_weight_on_input=False, zero_fc2_output=False, fc1_tile_n=128, fc1_tile_k=64,
    fc2_tile_n=128, fc2_tile_k=64, moe_block_size=8, max_m_blocks=8, element_dtype="fp16",
    weight_layout="trellis_t256", scale_format="e4m3_k32", w13_layout="trellis_t256_proj",
    trellis_bits=4, intermediate_rotation=True, full_rotation=True, workspace_sms=48,
    schedule_whole_tiles=True)
GEMM = dict(
    size_m=8, size_n=128, size_k=128, num_experts=1, top_k=1, mul_topk_weights=False, tile_n=128,
    tile_k=64, moe_block_size=8, max_m_blocks=1, element_dtype="fp16", weight_layout="trellis_t256",
    scale_format="e4m3_k32", w13_layout="packed", trellis_bits=6)


def test_direct_kernels_refuse_fitq_while_the_mixed_flag_admits_it():
    with pytest.raises(ValueError, match=REFUSAL):
        w4a16.W4A16FusedMoeKernel(**FUSED, trellis_codebook="fitq")
    with pytest.raises(ValueError, match=REFUSAL):
        w4a16.W4A16GemmKernel(**GEMM, trellis_codebook="fitq")
    fused = w4a16.W4A16FusedMoeKernel(**FUSED, trellis_codebook="fitq", mixed_fitq_row_scales=True)
    assert fused.fc1.fitq and fused.fc2.fitq
    gemm = w4a16.W4A16GemmKernel(**{**GEMM, "trellis_bits": 1046}, trellis_codebook="fitq", mixed_fitq_row_scales=True)
    assert gemm.fitq and gemm.fitq_output_unit > 0
    # The flag never widens the MCG/MUL1 path.
    assert not w4a16.W4A16GemmKernel(**GEMM, trellis_codebook="mul1", mixed_fitq_row_scales=True).fitq


@pytest.mark.parametrize("entry", ["compile_w4a16_gemm", "compile_w4a16_fused_moe", "_compile_w4a16_gemm_launch"])
def test_direct_compile_and_launch_entry_points_refuse_fitq(entry):
    function = getattr(w4a16, entry)
    params = {name for name in function.__code__.co_varnames[:function.__code__.co_argcount
                                                               + function.__code__.co_kwonlyargcount]}
    args = {name: None for name in params if name != "trellis_codebook"}
    with pytest.raises(ValueError, match=REFUSAL):
        function(**args, trellis_codebook="fitq")


def test_run_w4a16_moe_refuses_fitq_prepared_weights():
    prepared = SimpleNamespace(weight_layout="trellis_t256", trellis_codebook="fitq", trellis_bits=4)
    with pytest.raises(ValueError, match=REFUSAL):
        w4a16.run_w4a16_moe(None, prepared, None, None, activation="silu", intermediate_cache13=None,
                            intermediate_cache2=None, output=None)


def test_fitq_ws_a8_static_eligibility_predicate():
    # Canonical eligible SM120 / SM121 geometries.
    for cc in ((12, 0), (12, 1)):
        for inter, n1, n2 in ((1024, 256, 256), (512, 256, 256), (256, 256, 256), (384, 128, 128)):
            ok, reason = fitq_ws_a8_fused_eligibility(
                trellis_codebook="fitq",
                activations="a8",
                warp_specialized=True,
                hidden_size=4096,
                intermediate_size=inter,
                fc1_tile_n=n1,
                fc2_tile_n=n2,
                capability=cc,
            )
            assert ok, f"expected eligible for cc={cc} inter={inter} n=({n1},{n2}): {reason}"

    # Explicit 192-wide tiles must NEVER be rewritten and must be ineligible (retaining retrofit under default).
    assert normalize_fitq_ws_a8_tile_n(
        hidden_size=6144, intermediate_size=384, fc1_tile_n=192, fc2_tile_n=256
    ) == (192, 256)
    ok_192, reason_192 = fitq_ws_a8_fused_eligibility(
        trellis_codebook="fitq",
        activations="a8",
        warp_specialized=True,
        hidden_size=6144,
        intermediate_size=384,
        fc1_tile_n=192,
        fc2_tile_n=256,
        capability=(12, 0),
    )
    assert not ok_192 and "192" in reason_192

    # FC2 N-tiles > 64 (H=16640 = 65 * 256).
    ok_nt, reason_nt = fitq_ws_a8_fused_eligibility(
        trellis_codebook="fitq",
        activations="a8",
        warp_specialized=True,
        hidden_size=16640,
        intermediate_size=1024,
        fc1_tile_n=256,
        fc2_tile_n=256,
        capability=(12, 0),
    )
    assert not ok_nt and "64" in reason_nt

    # Explicit ws_input_stages, unsupported CC, accum_bits, fc2_ep_rows, broadcast_suh+prerotate=False, etc.
    ineligible_cases = [
        dict(ws_input_stages=3),
        dict(capability=(9, 0)),
        dict(accum_bits=16),
        dict(fc2_ep_rows=8),
        dict(broadcast_suh=True, prerotate=False),
        dict(shared_fc1_rotation=True),
        dict(direct_topk_routes=True),
        dict(compact_weights=True),
        dict(input_format="e4m3_k32"),
        dict(trellis_codebook="mul1"),
        dict(activations="a16"),
        dict(warp_specialized=False),
        dict(moe_block_size=8),
        dict(fc1_tile_k=128),
        dict(hidden_size=640, fc2_tile_n=256),
        dict(fc1_tile_n=256, fc2_tile_n=192, hidden_size=384),
    ]
    for overrides in ineligible_cases:
        kw = dict(
            trellis_codebook="fitq",
            activations="a8",
            warp_specialized=True,
            hidden_size=4096,
            intermediate_size=1024,
            fc1_tile_n=256,
            fc2_tile_n=256,
            capability=(12, 0),
        )
        kw.update(overrides)
        ok, _reason = fitq_ws_a8_fused_eligibility(**kw)
        assert not ok, f"expected ineligible for overrides={overrides}"

    # The shared FC1 rotation (#622) needs one broadcast SUH; it is eligible on both arches.
    for cc in ((12, 0), (12, 1)):
        ok, reason = fitq_ws_a8_fused_eligibility(
            trellis_codebook="fitq", activations="a8", warp_specialized=True, hidden_size=4096,
            intermediate_size=1024, fc1_tile_n=256, fc2_tile_n=256, capability=cc,
            broadcast_suh=True, shared_fc1_rotation=True, row_addresses=True,
        )
        assert ok, reason
    ok, reason = fitq_ws_a8_fused_eligibility(
        trellis_codebook="fitq", activations="a8", warp_specialized=True, hidden_size=4096,
        intermediate_size=1024, fc1_tile_n=256, fc2_tile_n=256, capability=(12, 1),
        shared_fc1_rotation=True,
    )
    assert not ok and "broadcast_suh" in reason


def test_fitq_ws_a8_closed_form_scale_bound_and_accum_shift():
    # Closed-form bound holds strictly across geometries, top_k, and full FP16 dynamic range.
    for bits in (32, 64):
        limit = (1 << (bits - 1)) - 1
        for inter in (128, 256, 512, 1024, 2048, 4096):
            for top_k in (1, 2, 8, 16):
                for b_w2 in (1e-4, 1.0, 4.0, 1000.0, 65504.0, 65504.0 * 65504.0):
                    b_eff = FITQ_WS_A8_CODE_MAX_MAG[1046] * b_w2
                    shift = compute_fitq_ws_a8_accum_shift(
                        intermediate_size=inter,
                        top_k=top_k,
                        accum_bits=bits,
                        effective_weight_bound=b_eff,
                    )
                    assert shift >= FITQ_WS_A8_MIN_ACCUM_SHIFT
                    # Even at max finite FP32 e_max=254, q_shift >= -252 (lossless 2-factor split).
                    assert shift + 127 - 254 >= -252
                    m_worst = (
                        float(top_k)
                        * 2.0
                        * math.sqrt(128.0)
                        * float(inter)
                        * 127.0
                        * b_eff
                        * FITQ_WS_A8_FP32_SAFETY
                    )
                    assert math.ldexp(m_worst, shift) + top_k <= limit

    # Block-coupled tightening vs naive global max: block 0 has large srow & small svh, block 1 vice versa.
    hidden = 256
    srow0 = torch.ones((2, hidden), dtype=torch.float16)
    srow1 = torch.ones((2, hidden), dtype=torch.float16)
    svh = torch.ones((4, hidden), dtype=torch.float16)
    srow0[:, :128] = 100.0
    srow0[:, 128:] = 0.5
    srow1[:, :128] = 100.0
    srow1[:, 128:] = 0.5
    svh[:, :128] = 0.25
    svh[:, 128:] = 40.0
    desc = torch.tensor(
        [[0, 1, 512, 513], [0, 1, 512, 513], [0, 1, 512, 513]], dtype=torch.int32
    )
    b_w2, b_eff = compute_fitq_w2_scale_bound(
        tier0_w2_srow=srow0,
        tier1_w2_srow=srow1,
        tier0_bits=4,
        tier1_bits=1046,
        down_svh=svh,
        hidden_size=hidden,
        broadcast_svh=False,
        descriptor_map=desc,
        descriptor_bits=9,
        total_experts=4,
    )
    assert math.isclose(b_w2, 25.0, rel_tol=1e-4)  # max(100*0.25, 0.5*40) = 25, NOT 100*40 = 4000!
    assert math.isclose(b_eff, FITQ_WS_A8_CODE_MAX_MAG[1046] * 25.0, rel_tol=1e-4)

    # broadcast_svh=True uses svh row 0.
    svh_bcast = torch.full((1, hidden), 2.0, dtype=torch.float16)
    b_w2_b, _ = compute_fitq_w2_scale_bound(
        tier0_w2_srow=srow0,
        tier1_w2_srow=srow1,
        tier0_bits=4,
        tier1_bits=1046,
        down_svh=svh_bcast,
        hidden_size=hidden,
        broadcast_svh=True,
        descriptor_map=desc,
        descriptor_bits=9,
        total_experts=4,
    )
    assert math.isclose(b_w2_b, 200.0, rel_tol=1e-4)

    # All-zero weights handled cleanly.
    b_zero, b_eff_zero = compute_fitq_w2_scale_bound(
        tier0_w2_srow=torch.zeros_like(srow0),
        tier1_w2_srow=torch.zeros_like(srow1),
        tier0_bits=4,
        tier1_bits=1046,
        down_svh=svh,
        hidden_size=hidden,
        broadcast_svh=False,
        descriptor_map=desc,
        descriptor_bits=9,
        total_experts=4,
    )
    assert b_zero == 0.0 and b_eff_zero == 0.0
    assert compute_fitq_ws_a8_accum_shift(
        intermediate_size=1024, top_k=8, accum_bits=32, effective_weight_bound=0.0
    ) == 0

    # Non-finite weight scales fail closed.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_srow = srow0.clone()
        bad_srow[0, 0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            compute_fitq_w2_scale_bound(
                tier0_w2_srow=bad_srow,
                tier1_w2_srow=srow1,
                tier0_bits=4,
                tier1_bits=1046,
                down_svh=svh,
                hidden_size=hidden,
                broadcast_svh=False,
            )
        bad_svh = svh.clone()
        bad_svh[0, 0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            compute_fitq_w2_scale_bound(
                tier0_w2_srow=srow0,
                tier1_w2_srow=srow1,
                tier0_bits=4,
                tier1_bits=1046,
                down_svh=bad_svh,
                hidden_size=hidden,
                broadcast_svh=False,
            )

    # Out-of-split-range accum_shift fails closed.
    with pytest.raises(ValueError, match="split range"):
        compute_fitq_ws_a8_accum_shift(
            intermediate_size=2048, top_k=8, accum_bits=32, effective_weight_bound=1e45
        )


def test_fitq_ws_a8_runtime_scratch_contract_guard_cpu():
    dev = torch.device("cpu")
    size_m, top_k, hidden, inter = 16, 2, 256, 256
    cap_rows = size_m * top_k
    act_stride = (inter + inter // 16 + 15) & ~15
    tok_exp_off = 1536 + size_m * hidden * 4
    ws_words = (tok_exp_off + 256) // 4
    abi = FitqMixedTrellisWSA8Kernel.WS_ABI_VERSION

    launch = SimpleNamespace(
        size_m=size_m,
        top_k=top_k,
        hidden_size=hidden,
        intermediate_size=inter,
        broadcast_suh=False,
        fitq_ws_a8_fused_reduce=True,
        fitq_ws_a8_abi_version=abi,
        fitq_ws_a8_accum_bits=32,
        fitq_ws_a8_workspace_words=ws_words,
        fitq_ws_a8_tok_exp_off=tok_exp_off,
        fitq_ws_a8_prerotate=True,
        fitq_ws_a8_in_kernel_finalize=False,
    )
    binding = SimpleNamespace(
        launch=launch,
        device=dev,
        fitq_ws_a8_certified=True,
        w2_fitq_scale_bound=1.0,
        fitq_ws_a8_accum_shift=6,
    )
    x = torch.empty((size_m, hidden), dtype=torch.bfloat16, device=dev)
    wts = torch.ones((size_m, top_k), dtype=torch.float32, device=dev)
    ids = torch.zeros((size_m, top_k), dtype=torch.int32, device=dev)

    def _make_bufs(fc2_alias_mode: str = "none"):
        rot_g = torch.empty((cap_rows, hidden), dtype=torch.float16, device=dev)
        fc1 = torch.empty((cap_rows, hidden // 16), dtype=torch.float16, device=dev)
        fc2 = torch.empty((8,), dtype=torch.float16, device=dev)
        contract = FitqWsA8ScratchContract(
            abi_version=abi,
            schedule="fused",
            capacity_rows=cap_rows,
            hidden_size=hidden,
            intermediate_size=inter,
            accum_bits=32,
            workspace_words=ws_words,
            tok_exp_off=tok_exp_off,
            activated_stride_bytes=act_stride,
            fc1_rot_bytes=cap_rows * hidden * 2,
            fc1_meta_bytes=cap_rows * (hidden // 8),
            fc2_alias_mode=fc2_alias_mode,
            zero_initialized=True,
            exclusive_owner=True,
        )
        return MixedTrellisBuffers(
            rotation_gate=rot_g,
            rotation_up=rot_g,
            fc1=fc1,
            activated=torch.empty((cap_rows, act_stride // 2), dtype=torch.float16, device=dev),
            fc2=fc2,
            output=torch.empty((size_m, hidden), dtype=torch.bfloat16, device=dev),
            packed_route_indices=torch.empty((64,), dtype=torch.int32, device=dev),
            block_expert_ids=torch.empty((8,), dtype=torch.int32, device=dev),
            packed_route_count=torch.empty((1,), dtype=torch.int32, device=dev),
            expert_offsets=torch.empty((5,), dtype=torch.int32, device=dev),
            expert_counts=torch.empty((4,), dtype=torch.int32, device=dev),
            fc1_scratch=torch.empty((4,), dtype=torch.float32, device=dev),
            fc2_scratch=torch.empty((4,), dtype=torch.float32, device=dev),
            workspace=torch.zeros((ws_words,), dtype=torch.int32, device=dev),
            ws_a8_contract=contract,
        )

    bufs = _make_bufs()
    assert _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, bufs) == 6

    # Missing contract (legacy provider).
    b_legacy = _make_bufs()
    b_legacy.ws_a8_contract = None
    with pytest.raises(ValueError, match="ws_a8_contract"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_legacy)

    # Bad contract metadata.
    for field_name, bad_val in (
        ("abi_version", abi - 1),
        ("schedule", "retrofit"),
        ("zero_initialized", False),
        ("exclusive_owner", False),
        ("capacity_rows", cap_rows - 1),
        ("hidden_size", hidden * 2),
        ("intermediate_size", inter * 2),
        ("accum_bits", 64),
        ("tok_exp_off", tok_exp_off + 256),
        ("activated_stride_bytes", act_stride + 16),
        ("fc1_rot_bytes", 0),
        ("fc1_meta_bytes", 0),
        ("fc2_alias_mode", "bogus"),
    ):
        b_bad = _make_bufs()
        b_bad.ws_a8_contract = replace(b_bad.ws_a8_contract, **{field_name: bad_val})
        with pytest.raises(ValueError):
            _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_bad)

    # Short / wrong-dtype / unaligned / non-contiguous workspace.
    b_short = _make_bufs()
    b_short.workspace = torch.zeros((ws_words - 1,), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="workspace"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_short)

    b_dtype = _make_bufs()
    b_dtype.workspace = torch.zeros((ws_words,), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="workspace"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_dtype)

    b_unaligned = _make_bufs()
    b_unaligned.workspace = torch.zeros((ws_words + 4,), dtype=torch.int32, device=dev)[1 : ws_words + 1]
    with pytest.raises(ValueError, match="workspace"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_unaligned)

    # Legacy 2D activated shape (capacity_rows, intermediate_size) rejected.
    b_leg_act = _make_bufs()
    b_leg_act.activated = torch.empty((cap_rows, inter), dtype=torch.float16, device=dev)
    with pytest.raises(ValueError, match="activated"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_leg_act)

    # Forbidden aliasing of workspace with output / activated / fc1 / rotation_gate.
    b_alias = _make_bufs()
    b_alias.output = b_alias.workspace[: (size_m * hidden) // 2].view(torch.bfloat16).view(size_m, hidden)
    with pytest.raises(ValueError, match="overlap output"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_alias)

    # Hoisted rotation_gate aliasing fc2 rejected under fc2_alias_mode='none', allowed under 'hoisted_in_fc2'.
    big_fc2 = torch.empty((cap_rows * (hidden + hidden // 16 + 16),), dtype=torch.float16, device=dev)
    rot_slice = big_fc2[: cap_rows * hidden].view(cap_rows, hidden)
    meta_slice = big_fc2[cap_rows * hidden : cap_rows * hidden + cap_rows * (hidden // 16)].view(
        cap_rows, hidden // 16
    )
    b_fc2_none = _make_bufs("none")
    b_fc2_none.fc2 = big_fc2
    b_fc2_none.rotation_gate = rot_slice
    b_fc2_none.rotation_up = rot_slice
    b_fc2_none.fc1 = meta_slice
    with pytest.raises(ValueError, match="fc2_alias_mode='none'"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_fc2_none)

    b_fc2_ok = _make_bufs("hoisted_in_fc2")
    b_fc2_ok.fc2 = big_fc2
    b_fc2_ok.rotation_gate = rot_slice
    b_fc2_ok.rotation_up = rot_slice
    b_fc2_ok.fc1 = meta_slice
    assert _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_fc2_ok) == 6

    # Even under 'hoisted_in_fc2', rotation_gate must NOT overlap fc1!
    b_fc2_overlap = _make_bufs("hoisted_in_fc2")
    b_fc2_overlap.fc2 = big_fc2
    b_fc2_overlap.rotation_gate = rot_slice
    b_fc2_overlap.rotation_up = rot_slice
    b_fc2_overlap.fc1 = big_fc2[: cap_rows * (hidden // 16)].view(cap_rows, hidden // 16)
    with pytest.raises(ValueError, match="overlap fc1"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, binding, b_fc2_overlap)

    # Uncertified binding rejected.
    for bad_bind in (
        SimpleNamespace(**{**binding.__dict__, "fitq_ws_a8_certified": False}),
        SimpleNamespace(**{**binding.__dict__, "w2_fitq_scale_bound": None}),
        SimpleNamespace(**{**binding.__dict__, "w2_fitq_scale_bound": float("inf")}),
        SimpleNamespace(**{**binding.__dict__, "fitq_ws_a8_accum_shift": None}),
    ):
        with pytest.raises(ValueError):
            _validate_fitq_ws_a8_runtime_contract(x, wts, ids, bad_bind, bufs)


def test_fitq_ws_a8_k_envelope_and_max_intermediate_size():
    ok_max, reason_max = fitq_ws_a8_fused_eligibility(
        trellis_codebook="fitq",
        activations="a8",
        warp_specialized=True,
        hidden_size=4096,
        intermediate_size=FITQ_WS_A8_MAX_INTERMEDIATE_SIZE,
        fc1_tile_n=256,
        fc2_tile_n=256,
        capability=(12, 0),
    )
    assert ok_max is True, reason_max

    ok_over, reason_over = fitq_ws_a8_fused_eligibility(
        trellis_codebook="fitq",
        activations="a8",
        warp_specialized=True,
        hidden_size=4096,
        intermediate_size=FITQ_WS_A8_MAX_INTERMEDIATE_SIZE + 128,
        fc1_tile_n=256,
        fc2_tile_n=256,
        capability=(12, 0),
    )
    assert ok_over is False
    assert "K-envelope" in reason_over

    with pytest.raises(ValueError, match="K-envelope"):
        compute_fitq_ws_a8_accum_shift(
            intermediate_size=FITQ_WS_A8_MAX_INTERMEDIATE_SIZE + 128,
            top_k=8,
            accum_bits=32,
            effective_weight_bound=1.0,
        )

    # K <= 4096 stays bit-for-bit on the 1.001 floor; larger K up to 65536 scales rho(I) cleanly.
    s_4096 = compute_fitq_ws_a8_accum_shift(
        intermediate_size=4096, top_k=8, accum_bits=32, effective_weight_bound=1.0
    )
    s_65536 = compute_fitq_ws_a8_accum_shift(
        intermediate_size=FITQ_WS_A8_MAX_INTERMEDIATE_SIZE,
        top_k=8,
        accum_bits=32,
        effective_weight_bound=1.0,
    )
    assert s_65536 < s_4096
    rho_65536 = max(FITQ_WS_A8_FP32_SAFETY, 1.0 + 4.0 * float(FITQ_WS_A8_MAX_INTERMEDIATE_SIZE + 64) * (2.0 ** -24))
    assert (
        math.ldexp(8 * 2.0 * math.sqrt(128.0) * FITQ_WS_A8_MAX_INTERMEDIATE_SIZE * 127.0 * 1.0 * rho_65536, s_65536)
        + 8
        <= (1 << 31) - 1
    )


def test_run_bound_mixed_trellis_validates_ws_a8_contract_before_route_pack(monkeypatch):
    dev = torch.device("cpu")
    size_m, hidden, inter, top_k = 4, 256, 256, 2
    cap_rows = size_m * top_k
    act_stride = (inter + inter // 16 + 15) & ~15
    tok_exp_off = 1536
    ws_words = (tok_exp_off + size_m * 4) // 4 + 16
    abi = int(FitqMixedTrellisWSA8Kernel.WS_ABI_VERSION)

    launch = SimpleNamespace(
        size_m=size_m,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=top_k,
        moe_block_size=16,
        max_m_blocks=64,
        direct_topk_routes=False,
        row_addresses=False,
        rotation_input_dtype="bf16",
        route_ids_dtype=torch.int32,
        broadcast_suh=False,
        topk_sum=SimpleNamespace(full_rotation_output_dtype="bf16"),
        fitq_ws_a8_fused_reduce=True,
        fitq_ws_a8_abi_version=abi,
        fitq_ws_a8_accum_bits=32,
        fitq_ws_a8_workspace_words=ws_words,
        fitq_ws_a8_tok_exp_off=tok_exp_off,
        fitq_ws_a8_prerotate=False,
    )
    binding = SimpleNamespace(
        launch=launch,
        device=dev,
        route_num_experts=4,
        global_to_combined=None,
        fitq_ws_a8_certified=True,
        w2_fitq_scale_bound=1.0,
        fitq_ws_a8_accum_shift=6,
    )
    x = torch.zeros((size_m, hidden), dtype=torch.bfloat16, device=dev)
    wts = torch.ones((size_m, top_k), dtype=torch.float32, device=dev)
    ids = torch.zeros((size_m, top_k), dtype=torch.int32, device=dev)
    contract = FitqWsA8ScratchContract(
        abi_version=abi,
        schedule="fused",
        capacity_rows=cap_rows,
        hidden_size=hidden,
        intermediate_size=inter,
        accum_bits=32,
        workspace_words=ws_words,
        tok_exp_off=tok_exp_off,
        activated_stride_bytes=act_stride,
        fc1_rot_bytes=0,
        fc1_meta_bytes=0,
        fc2_alias_mode="none",
    )
    workspace = torch.zeros((ws_words,), dtype=torch.int32, device=dev)
    # Deliberately alias packed_route_indices inside workspace to verify route-pack never runs.
    packed_alias = workspace[:128]
    sentinel = packed_alias.clone()
    buffers = MixedTrellisBuffers(
        rotation_gate=torch.empty((16,), dtype=torch.float16, device=dev),
        rotation_up=torch.empty((16,), dtype=torch.float16, device=dev),
        fc1=torch.empty((16,), dtype=torch.float16, device=dev),
        activated=torch.empty((cap_rows, act_stride // 2), dtype=torch.float16, device=dev),
        fc2=torch.empty((16,), dtype=torch.float16, device=dev),
        output=torch.empty((size_m, hidden), dtype=torch.bfloat16, device=dev),
        packed_route_indices=packed_alias,
        block_expert_ids=torch.empty((64,), dtype=torch.int32, device=dev),
        packed_route_count=torch.empty((1,), dtype=torch.int32, device=dev),
        expert_offsets=torch.empty((5,), dtype=torch.int32, device=dev),
        expert_counts=torch.empty((4,), dtype=torch.int32, device=dev),
        fc1_scratch=torch.empty((4,), dtype=torch.float32, device=dev),
        fc2_scratch=torch.empty((4,), dtype=torch.float32, device=dev),
        workspace=workspace,
        ws_a8_contract=contract,
    )

    called = False

    def _forbid_route_pack(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("pack_topk_routes_by_expert must not run before scratch contract validation")

    monkeypatch.setattr(mixed_trellis_mod, "pack_topk_routes_by_expert", _forbid_route_pack)

    with pytest.raises(ValueError, match="overlap packed_route_indices"):
        run_bound_mixed_trellis(x, wts, ids, binding, buffers)
    assert called is False
    assert torch.equal(packed_alias, sentinel)

    # Legacy missing contract must also fail before route packing.
    buffers_legacy = replace(buffers, packed_route_indices=torch.zeros((128,), dtype=torch.int32, device=dev), ws_a8_contract=None)
    with pytest.raises(ValueError, match="ws_a8_contract"):
        run_bound_mixed_trellis(x, wts, ids, binding, buffers_legacy)
    assert called is False


def _aot_dispatcher(monkeypatch):
    """CPU-only AOT dispatch of compile_mixed_trellis: returns ``(_dispatch, mt, sm90_target)``, where
    ``_dispatch(target, **overrides)`` compiles a Qwen4-width FITQ tier pair for ``target`` (default Q
    [2, 3]) and returns the one selected kernel object and its top-k sum ``(kind, kwargs)``."""
    from dataclasses import replace

    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import (
        routed_topk_sum,
        fitq_ws_a8,
        fitq_ws_a8_sm120,
        mixed_trellis as mt,
        mixed_trellis_fitq_decode_sm120,
        mixed_trellis_ws,
    )
    from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots

    selected_kernels: list[object] = []
    selected_topk: list[tuple[str, dict[str, object]]] = []

    def _fake_compile(kernel, *args, **kwargs):
        selected_kernels.append(kernel)
        return object()

    def _fake_w4a16_topk(**kw):
        selected_topk.append(("w4a16", kw))
        return object()

    def _fake_routed_topk(**kw):
        selected_topk.append(("q_sm121", kw))
        return object()

    def _fake_a8_topk(**kw):
        selected_topk.append(("fitq_ws_a8", kw))
        return object()

    monkeypatch.setattr(mt, "_CACHE", {})
    monkeypatch.setattr(mt, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mt, "compile_w4a16_topk_sum", _fake_w4a16_topk)
    monkeypatch.setattr(routed_topk_sum, "compile_routed_topk_sum", _fake_routed_topk)
    monkeypatch.setattr(fitq_ws_a8, "compile_fitq_topk_sum_a8", _fake_a8_topk)
    monkeypatch.setattr(mt, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mt, "_trellis256_execution_lut", lambda dev, cb: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    sm90_target = replace(
        aot_target.TARGETS["sm120"],
        arch="sm90",
        dsl_arch="sm_90a",
        major=9,
        minor=0,
        name="Synthetic SM90 (offline AOT)",
    )

    def _dispatch(target, **overrides):
        selected_kernels.clear()
        selected_topk.clear()
        mt._CACHE.clear()  # the cache key has no target: every dispatch compiles
        monkeypatch.setattr(aot_target, "_ACTIVE_TARGET", target)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda *_a, **_kw: (target.major, target.minor)
        )
        assert fitq_ws_a8._resolve_target_cc() == (target.major, target.minor)
        size_m = int(overrides.get("size_m", 32))
        top_k = int(overrides.get("top_k", 8))
        moe_block = int(overrides.get("moe_block_size", 8))
        route_experts = int(overrides.get("route_num_experts", 256))
        slots = max_packed_route_slots(size_m * top_k, moe_block, route_experts)
        kw = dict(
            size_m=size_m,
            hidden_size=2048,
            intermediate_size=512,
            tier0_num_experts=128,
            tier1_num_experts=128,
            route_num_experts=route_experts,
            top_k=top_k,
            max_m_blocks=(slots + moe_block - 1) // moe_block,
            sms=target.multi_processor_count,
            max_shared_mem=target.shared_memory_per_block_optin,
            force_tile_config=(64, 256, 64, 256),
            tier0_bits=2020,
            tier1_bits=2030,
            trellis_codebook="fitq",
            moe_block_size=moe_block,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
            direct_topk_routes=False,
        )
        kw.update(overrides)
        mt.compile_mixed_trellis(**kw)
        assert len(selected_kernels) == 1 and len(selected_topk) == 1
        return selected_kernels[0], selected_topk[0]

    return _dispatch, mt, sm90_target


@pytest.mark.parametrize("codebook,width", [
    ("fitq", 2.0), ("fitq", 4.0), ("fitq", True), ("fitq", 3),
    ("mcg", 4), ("mul1", 4), ("sqg_e4m3", 4), ("sqg_fp16", 4),
])
def test_fitq_srow_width_rejected_before_cache(monkeypatch, codebook, width):
    from b12x._lib import aot_target

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    with pytest.raises(ValueError, match="fitq_srow_bytes"):
        dispatch(aot_target.TARGETS["sm120"], trellis_codebook=codebook, fitq_srow_bytes=width)
    assert not mt._CACHE


def test_fitq_q4k6_is_the_k6_tile_with_its_own_decode(monkeypatch):
    from b12x._lib import aot_target
    from b12x.gemm.trellis_linear import _fitq
    from b12x.moe._shared import trellis_codebooks as tc
    from tests._reference import fitq_trellis as ref

    assert tc.FITQ_CODES[1046] == "fitq_q4k6" == ref.q4k6_golden()["code"]
    assert tc.trellis_tile_u32(1046) == tc.trellis_tile_u32(6) == 48
    assert _fitq.fitq_tile_bytes("fitq_q4k6") == 192
    for codebook in ("mcg", "mul1"):
        with pytest.raises(ValueError):
            tc.validate_codebook_bits(codebook, 1046)
    unit = struct.unpack("<f", struct.pack("<I", ref.UNIT_BITS["fitq_q4k6"]))[0]
    new = w4a16.W4A16FusedMoeKernel(**{**FUSED, "trellis_bits": 1046}, trellis_codebook="fitq",
                                   mixed_fitq_row_scales=True)
    for b in (new.fc1, new.fc2):
        assert b.fitq_code == "fitq_q4k6" and b.fitq_output_unit == unit
        assert b.trellis_bits == 6 and not b.fitq_q
    # max |q - 120| * unit, under the row factor srow * unit.
    assert FITQ_WS_A8_CODE_MAX_MAG[1046] == 120 * unit
    _dispatch, _, _ = _aot_dispatcher(monkeypatch)
    prefill = dict(size_m=1024, moe_block_size=64, warp_specialized=True, ws_dynamic_tiles=True)
    for name in ("sm120", "sm121"):
        for option in (dict(size_m=1), dict(size_m=80), dict(prefill, activations="a16"), dict(prefill, activations="a8"),
                       dict(prefill, activations="a8", a8_schedule="retrofit")):
            kernel, _ = _dispatch(aot_target.TARGETS[name], tier0_bits=4, tier1_bits=1046, **option)
            assert [kernel.fitq_code_of(b) for b in (4, 6)] == ["fitq_t4", "fitq_q4k6"]


@pytest.mark.parametrize("key", [2, 25, 3, 6, 1022, 1023, 1032, 1033])
def test_retired_fitq_markers_are_rejected(key):
    from b12x.moe._shared.kernels.w4a16.prepare import _trellis256_bits_from_native_tensor

    with pytest.raises(ValueError, match="FITQ 2.0"):
        mixed_trellis_mod._normalize_mixed_trellis_format("fitq", (key, 4))
    with pytest.raises(ValueError, match="FITQ 2.0"):
        _trellis256_bits_from_native_tensor(torch.empty(32, dtype=torch.int16, device="meta"),
                                           name="w", fitq=True, marker=key)


Q_CODES = {2020: ("fitq_fq2", 45), 2030: ("fitq_fq3", 38)}


@pytest.mark.parametrize("code", ["fitq_t2", "fitq_t2p5", "fitq_t3", "fitq_t6",
                                  "fitq_q2k2", "fitq_q2k3", "fitq_q3k2", "fitq_q3k3"])
def test_retired_fitq_tile_sizes_are_rejected(code):
    from b12x.gemm.trellis_linear import _fitq

    assert code not in _fitq.FITQ_OUTPUT_UNIT_BITS
    with pytest.raises(ValueError, match="FITQ 2.0"):
        _fitq.fitq_tile_bytes(code)


def test_fitq2_default_units():
    from tests._reference import fitq_trellis as ref
    from b12x.moe._shared.trellis_codebooks import FITQ_Q_WIDTHS

    from tests._reference import fitq2_lowbit as lowref

    for code in FITQ_Q_WIDTHS.values():
        value = mixed_trellis_mod.fitq_q_default_unit(code)
        low = code.removeprefix("fitq_")
        want = lowref.CODES[low].unit_bits if low in lowref.CODES else ref.UNIT_BITS[code]
        assert struct.unpack("<I", struct.pack("<f", value))[0] == want


def test_fitq_q_tables_and_tile_geometry():
    """The Q codes are keyed by their FITQ 2.0 marker: K = 2 tiles are 16 words, K = 3 tiles 24, with
    their centres. The bound tier supplies the unit at runtime."""
    from b12x.gemm.trellis_linear import _fitq
    from b12x.moe._shared import trellis_codebooks as tc
    from tests._reference import fitq_trellis as ref

    assert tc.FITQ_Q_WIDTHS == {
        **{key: code for key, (code, _) in Q_CODES.items()},
        10325: "fitq_q3k2p5", 10235: "fitq_q2k3p5", 10345: "fitq_q3k4p5", 1035: "fitq_q3k5",
        # Codes below 2 bits (#1052, tests/moe/test_fitq2_lowbit_cpu.py).
        20050: "fitq_fq0p5", 20075: "fitq_fq0p75", 20100: "fitq_fq1", 20125: "fitq_fq1p25",
        20150: "fitq_fq1p5", 20175: "fitq_fq1p75",
    }
    for key, (code, qmax) in Q_CODES.items():
        k = ref.BITS[code]
        assert tc.FITQ_CODES[key] == code and _fitq.is_fitq_q(code)
        assert tc.trellis_tile_u32(key) == 8 * k and tc.trellis_tile_bytes(key) == _fitq.fitq_tile_bytes(code) == 32 * k
        assert _fitq.FITQ_Q_SPECS[code][0] == key and _fitq.FITQ_Q_SPECS[code][2] == k
        assert _fitq.FITQ_Q_SPECS[code][4] == 2 * ref.CENTRE[code] == qmax
        assert code not in _fitq.FITQ_OUTPUT_UNIT_BITS
        tc.validate_codebook_bits(tc.FITQ, key)
        gemm = w4a16.W4A16FusedMoeKernel(**{**FUSED, "trellis_bits": key}, trellis_codebook="fitq",
                                         mixed_fitq_row_scales=True).fc1
        assert gemm.fitq_q and gemm.fitq_code == code and gemm.fitq_output_unit is None
        assert gemm.trellis_tile_u32 == 8 * k
    for codebook in ("mcg", "mul1"):
        with pytest.raises(ValueError):
            tc.validate_codebook_bits(codebook, 2020)


def _q_decode_by_words(words, value, delta, planar):
    """The layout's word-level decode (docs/exl3-fitq-layout.md 3.2 / 3.5), independent of the oracle's bit stream."""
    from tests._reference import fitq_trellis as ref

    m32 = 0xFFFFFFFF
    if planar:
        coarse = words[:16]
    elif delta:
        coarse = [words[3 * (j >> 1) + 2 * (j & 1)] for j in range(16)]
    else:
        coarse = list(words)
    q = []
    for t in range(64):
        j, i = t >> 2, t & 3
        x = (((coarse[(j - 1) & 15] << 32) | coarse[j]) >> (8 * (3 - i))) & m32
        a, b = (x * ref.K0[i]) & m32, (x * ref.K1[i]) & m32
        c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + ((b & 0x0F0F0F0F) if value == 3 else 0)
        if delta:
            c += delta * ((words[16 + (t >> 3) if planar else 3 * (t >> 3) + 1] >> (t & 7)) & 0x01010101)
        q += [(c >> (8 * v)) & 255 for v in range(4)]
    return q


@pytest.mark.parametrize("key", sorted(Q_CODES))
def test_fitq_q_oracle_matches_the_word_level_decode(key):
    from tests._reference import fitq_trellis as ref

    code = Q_CODES[key][0]
    _, q3, delta = ref.FQ_CODES[code]
    value, k = 3 if q3 else 2, ref.BITS[code]
    rng = np.random.default_rng(key)
    words = rng.integers(0, 1 << 32, size=(5, 8 * k), dtype=np.uint64)
    words[0] = 0
    words[1] = 0xFFFFFFFF
    data = words.astype("<u4").tobytes()
    decoded = ref.decode_codes(data, code)
    for tile in range(5):
        assert decoded[tile].tolist() == _q_decode_by_words(
            [int(w) for w in words[tile]], value, delta, key == 2030)
    assert int(decoded.max()) <= Q_CODES[key][1]


def test_fitq_ws_a8_shared_rotation_scratch_contract_cpu():
    """#622: the shared FC1 rotation keeps one INT8 row and one meta row per token."""
    dev = torch.device("cpu")
    size_m, top_k, hidden, inter = 16, 2, 256, 256
    act_stride = (inter + inter // 16 + 15) & ~15
    tok_exp_off = 1536 + size_m * hidden * 4
    ws_words = (tok_exp_off + 256) // 4
    abi = FitqMixedTrellisWSA8Kernel.WS_ABI_VERSION
    common = dict(size_m=size_m, top_k=top_k, hidden_size=hidden, intermediate_size=inter,
                  broadcast_suh=True, fitq_ws_a8_fused_reduce=True, fitq_ws_a8_abi_version=abi,
                  fitq_ws_a8_accum_bits=32, fitq_ws_a8_workspace_words=ws_words,
                  fitq_ws_a8_tok_exp_off=tok_exp_off, fitq_ws_a8_prerotate=True,
                  fitq_ws_a8_in_kernel_finalize=False)
    x = torch.empty((size_m, hidden), dtype=torch.bfloat16, device=dev)
    wts = torch.ones((size_m, top_k), dtype=torch.float32, device=dev)
    ids = torch.zeros((size_m, top_k), dtype=torch.int32, device=dev)

    def bufs(rot_bytes, meta_bytes):
        rot = torch.empty((size_m, rot_bytes // (2 * size_m)), dtype=torch.float16, device=dev)
        contract = FitqWsA8ScratchContract(
            abi_version=abi, schedule="fused", capacity_rows=size_m * top_k, hidden_size=hidden,
            intermediate_size=inter, accum_bits=32, workspace_words=ws_words, tok_exp_off=tok_exp_off,
            activated_stride_bytes=act_stride, fc1_rot_bytes=rot_bytes, fc1_meta_bytes=meta_bytes,
            fc2_alias_mode="none", zero_initialized=True, exclusive_owner=True)
        return MixedTrellisBuffers(
            rotation_gate=rot, rotation_up=rot,
            fc1=torch.empty((size_m, meta_bytes // (2 * size_m)), dtype=torch.float16, device=dev),
            activated=torch.empty((size_m * top_k, act_stride // 2), dtype=torch.float16, device=dev),
            fc2=torch.empty((8,), dtype=torch.float16, device=dev),
            output=torch.empty((size_m, hidden), dtype=torch.bfloat16, device=dev),
            packed_route_indices=torch.empty((64,), dtype=torch.int32, device=dev),
            block_expert_ids=torch.empty((8,), dtype=torch.int32, device=dev),
            packed_route_count=torch.empty((1,), dtype=torch.int32, device=dev),
            expert_offsets=torch.empty((5,), dtype=torch.int32, device=dev),
            expert_counts=torch.empty((4,), dtype=torch.int32, device=dev),
            fc1_scratch=torch.empty((4,), dtype=torch.float32, device=dev),
            fc2_scratch=torch.empty((4,), dtype=torch.float32, device=dev),
            workspace=torch.zeros((ws_words,), dtype=torch.int32, device=dev),
            ws_a8_contract=contract)

    shared = SimpleNamespace(launch=SimpleNamespace(**common, fitq_ws_a8_shared_rotation=True), device=dev,
                             fitq_ws_a8_certified=True, w2_fitq_scale_bound=1.0, fitq_ws_a8_accum_shift=6)
    paired = SimpleNamespace(launch=SimpleNamespace(**common), device=dev, fitq_ws_a8_certified=True,
                             w2_fitq_scale_bound=1.0, fitq_ws_a8_accum_shift=6)
    one_row = (size_m * hidden, size_m * (hidden // 16))
    two_rows = (size_m * hidden * 2, size_m * (hidden // 8))
    assert _validate_fitq_ws_a8_runtime_contract(x, wts, ids, shared, bufs(*one_row)) == 6
    assert _validate_fitq_ws_a8_runtime_contract(x, wts, ids, paired, bufs(*two_rows)) == 6
    with pytest.raises(ValueError, match="contract"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, shared, bufs(*two_rows))
    with pytest.raises(ValueError, match="contract"):
        _validate_fitq_ws_a8_runtime_contract(x, wts, ids, paired, bufs(*one_row))


@pytest.mark.parametrize("prerotate,broadcast,shared", [(False, False, False), (True, False, False),
                                                        (True, True, False), (True, True, True)])
def test_fitq_segment_arena_capacity_and_ownership(prerotate, broadcast, shared):
    """Live activation bytes, fixed route/accumulator extents, no alias of external tables."""
    dev = torch.device("cpu")
    launch = SimpleNamespace(
        size_m=256, hidden_size=512, intermediate_size=256, top_k=2, moe_block_size=64,
        max_m_blocks=16, workspace_sms=48, blocks_per_sm=1, broadcast_suh=broadcast,
        row_addresses=True, warp_specialized=True, ws_prerotate=False,
        fitq_ws_a8_fused_reduce=True, fitq_ws_a8_shared_rotation=shared, fitq_ws_a8_prerotate=prerotate,
        fitq_ws_a8_workspace_words=65536, fitq_ws_a8_tok_exp_off=250880,
        fitq_ws_a8_accum_bits=32, fitq_ws_a8_abi_version=7, fitq_ws_a8_fc2_split_rows=0,
        topk_sum=SimpleNamespace(route_num_experts=4))
    # A program that splits FC2 keeps both token ranges' route tables in the fc2 region:
    # 128 rows each -> 508 packed slots and 8 blocks, as 2 x (64 + 64 + 512) int32 words.
    split = SimpleNamespace(**{**vars(launch), "fitq_ws_a8_fc2_split_rows": 192})
    assert mixed_trellis_mod.mixed_trellis_segment_scratch_regions(split, rows=200, sms=48)["fc2"] == 5120
    binding = SimpleNamespace(device=dev, launch=launch, fitq_ws_a8_certified=True,
                              w2_fitq_scale_bound=1.0, fitq_ws_a8_accum_shift=6)
    for rows in (1, 77, 256):
        regions = mixed_trellis_mod.mixed_trellis_segment_scratch_regions(launch, rows=rows, sms=48)
        assert regions["activated"] == rows * 2 * 272
        assert regions["workspace"] == 65536 * 4
        assert regions["fc2"] == 16
        assert regions["rotation_gate"] == (
            rows * (1 if broadcast else 2) * (1 if shared else 2) * 512 if prerotate else 16)
        total = sum((n + 255) & ~255 for n in regions.values())
        arena = torch.full((total + 512,), 0xAA, dtype=torch.uint8)
        start = 256 - arena.data_ptr() % 256
        scratch = arena[start:start + total]
        args = dict(launch=launch, rows=rows, device=dev, sms=48)
        with pytest.raises(ValueError, match="sufficient bytes"):
            mixed_trellis_mod.make_mixed_trellis_segment_buffers(**args, scratch=scratch[:-1])
        buffers = mixed_trellis_mod.make_mixed_trellis_segment_buffers(**args, scratch=scratch)
        assert torch.all(arena[:start] == 0xAA) and torch.all(arena[start + total:] == 0xAA)
        assert not torch.count_nonzero(buffers.workspace)
        assert buffers.output.dtype == torch.int64 and buffers.output.numel() == rows
        x = torch.empty(rows, dtype=torch.int64)
        ids = torch.empty((rows, 2), dtype=torch.int32)
        weights = torch.empty((rows, 2), dtype=torch.float32)
        assert _validate_fitq_ws_a8_runtime_contract(x, weights, ids, binding, buffers) == 6
        with pytest.raises(ValueError, match="row bounds"):
            _validate_fitq_ws_a8_runtime_contract(torch.empty(rows + 1), weights, ids, binding, buffers)


def test_fitq_ws_a8_fc2_split_tables_must_be_disjoint_from_every_launch_buffer():
    """The half-wave FC2 route tables reuse buffers.fc2: packing them must never overwrite
    an input, a route table, scratch or the output address table (#659 review 2199)."""
    from dataclasses import fields

    arena = torch.zeros(64 * 1024, dtype=torch.uint8)
    names = [f.name for f in fields(mixed_trellis_mod.MixedTrellisBuffers) if f.name != "ws_a8_contract"]
    chunk = 2048
    regions = {name: arena[i * chunk:(i + 1) * chunk] for i, name in enumerate(names)}
    buffers = mixed_trellis_mod.MixedTrellisBuffers(**regions)
    tables = buffers.fc2.view(torch.int32)[:64]
    x = arena[40 * 1024:41 * 1024]
    live = dict(x=x, topk_ids=arena[41 * 1024:41 * 1024 + 64], topk_weights=None)
    mixed_trellis_mod._check_fitq_ws_a8_fc2_split_tables(tables, buffers, live)
    # A caller fc2 that overlaps any launch buffer or live input is refused before packing.
    for name in [n for n in names if n != "fc2"]:
        aliased = replace(buffers, fc2=getattr(buffers, name))
        with pytest.raises(ValueError, match=f"must not overlap {name}"):
            mixed_trellis_mod._check_fitq_ws_a8_fc2_split_tables(
                aliased.fc2.view(torch.int32)[:64], aliased, live)
    straddle = replace(buffers, fc2=arena[40 * 1024 - 128:40 * 1024 + 128])
    with pytest.raises(ValueError, match="must not overlap x"):
        mixed_trellis_mod._check_fitq_ws_a8_fc2_split_tables(straddle.fc2.view(torch.int32), straddle, live)
    # Only the table span counts: the rest of a larger fc2 may sit beside x.
    mixed_trellis_mod._check_fitq_ws_a8_fc2_split_tables(straddle.fc2.view(torch.int32)[:32], straddle, live)


@pytest.mark.parametrize("inter,topk", [(512, 8), (1536, 4)])
def test_large_fitq_prerotation_policy_is_capacity_and_device_specific(inter, topk):
    from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import resolve_k4_mul1_ws_policy

    def resolve(capacity, cc=(12, 0)):
        return resolve_k4_mul1_ws_policy(
            hidden_size=2048, intermediate_size=inter, top_k=topk,
            tier0_bits=4, tier1_bits=6, codebook="fitq", activation="silu",
            has_swiglu_limit=False, compact_weights=False, row_addresses=False,
            ws_wire=False, activations="a16", block=64, capacity=capacity, capability=cc)

    assert resolve(256).profile_id == "default"
    assert resolve(4096, (12, 1)).profile_id == "default"
    assert resolve(1024).override_prerotate is None
    assert resolve(4096).override_prerotate is (False if inter == 512 else None)


@pytest.mark.parametrize("broadcast_suh", [False, True])
@pytest.mark.parametrize("inter,topk,experts", [(512, 8, 256), (1536, 4, 64)])
def test_large_sm120_k4_a8_claims_dynamically_with_shared_suh(monkeypatch, broadcast_suh, inter, topk, experts):
    """Dynamic K4 A8 tile claims follow the shape, not the per-expert route gather."""
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8 as ws_a8_mod
    from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots

    class Built(Exception):
        pass

    init = FitqMixedTrellisWSA8Kernel.__init__

    def stop(self, *args, **kwargs):
        init(self, *args, **kwargs)
        raise Built(self)

    monkeypatch.setattr(ws_a8_mod, "_resolve_target_cc", lambda: (12, 0))
    monkeypatch.setattr(FitqMixedTrellisWSA8Kernel, "__init__", stop)

    def kernel(capacity):
        slots = max_packed_route_slots(capacity * topk, 64, experts)
        with pytest.raises(Built) as built:
            mixed_trellis_mod.compile_mixed_trellis(
                size_m=capacity, hidden_size=2048, intermediate_size=inter,
                tier0_num_experts=experts - 1, tier1_num_experts=1, route_num_experts=experts,
                top_k=topk, max_m_blocks=(slots + 63) // 64, sms=188, max_shared_mem=101376,
                force_tile_config=(64, 256, 64, 256), tier0_bits=4, tier1_bits=1046,
                trellis_codebook="fitq", moe_block_size=64, rotation_input_dtype="bf16",
                full_rotation_output_dtype="bf16", direct_topk_routes=False,
                broadcast_suh=broadcast_suh, warp_specialized=True, activations="a8")
        return built.value.args[0]

    large = kernel(4096)
    assert isinstance(large, FitqMixedTrellisWSA8Kernel)
    assert large.ws_dynamic and large.ws_bidir_claim
    assert large.ws_gather_routes is not broadcast_suh
    small = kernel(256)
    assert not small.ws_dynamic and not small.ws_gather_routes


@pytest.mark.parametrize("bits", [(2020, 2030), (2030, 2020), (2020, 2020), (2030, 2030)])
def test_fitq_q_ws_a8_kernel_selection_and_unknown_codes(monkeypatch, bits):
    """Check Q tier dispatch by code and reject unsupported codes even at a known width."""
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8, fitq_ws_a8_sm120
    from b12x.moe._shared.trellis_codebooks import FITQ_CODES

    _dispatch, _, _ = _aot_dispatcher(monkeypatch)
    a8 = dict(size_m=1024, moe_block_size=64, warp_specialized=True, ws_dynamic_tiles=True, activations="a8")
    shared = dict(broadcast_suh=True, ws_shared_fc1_rotation=True)
    q = dict(tier0_bits=bits[0], tier1_bits=bits[1])
    sm120, sm121 = aot_target.TARGETS["sm120"], aot_target.TARGETS["sm121"]
    for target, rotation, kernel in (
            (sm121, {}, fitq_ws_a8.FitqMixedTrellisWSA8Kernel),
            (sm121, shared, fitq_ws_a8.FitqMixedTrellisWSA8Kernel),
            (sm120, shared, fitq_ws_a8.FitqMixedTrellisWSA8Kernel),
            (sm120, {}, fitq_ws_a8_sm120.FitqMixedTrellisSM120WSA8Kernel)):
        built, _ = _dispatch(target, **a8, **q, **rotation)
        assert type(built) is kernel
        assert built.ws_codes == tuple(FITQ_CODES[key] for key in bits)
        assert built.ws_shared_rot is bool(rotation) and not built.ws_needs_row_sum
    for tiers in ((2020, 2030), (4, 1046)):
        built, _ = _dispatch(sm121, **a8, **shared, tier0_bits=tiers[0], tier1_bits=tiers[1])
        assert built.ws_codes == tuple(FITQ_CODES[key] for key in tiers)

    known = dict(fitq_ws_a8._FITQ_WS_A8_CODE_BITS)
    del known[FITQ_CODES[bits[1]]]
    monkeypatch.setattr(fitq_ws_a8, "_FITQ_WS_A8_CODE_BITS", known)
    for target in (sm120, sm121):
        with pytest.raises(ValueError, match=f"no decode for code '{FITQ_CODES[bits[1]]}'"):
            _dispatch(target, **a8, **q, **shared)


def test_fitq_ws_a8_code_refuses_unknown_codes_and_widths():
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import fitq_ws_a8_code

    assert fitq_ws_a8_code("fitq_fq3", 3) == "fitq_fq3"
    for code, bits in (("fitq_q4k3", 3), ("fitq_t2p5", 25), ("fitq_t6", 6), ("fitq_t3", 3), ("fitq_fq2", 3), (None, 2)):
        with pytest.raises(ValueError, match="no decode for code"):
            fitq_ws_a8_code(code, bits)


def test_sm120_m128_a8_static_policy_and_cache_keys(monkeypatch):
    """SM120 M=128 shared weight decode policy is static-only, SM120-only, and cache-keyed."""
    from b12x._lib.aot_target import target_for
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8 as ws_a8_mod
    from b12x.moe._shared.kernels.w4a16.fitq_sm120_a8_m128 import (
        compute_sm120_m128_fc1_layout,
        sm120_m128_a8_override,
    )
    from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots

    # Zero-dedicated-up_tmp in-place epilogue yields a_stages=3 (FP16 gate) / 4 (s10 gate), bc_stages=3.
    lay_k23 = compute_sm120_m128_fc1_layout(
        block_m=64, tile_n=256, max_bits=3, use_fp16_gate=True, max_shared_mem=101376
    )
    lay_k46 = compute_sm120_m128_fc1_layout(
        block_m=64, tile_n=256, max_bits=6, use_fp16_gate=False, max_shared_mem=101376
    )
    assert lay_k23 is not None and (lay_k23["a_stages"], lay_k23["bc_stages"], lay_k23["up_bufs"]) == (3, 3, 0)
    assert lay_k46 is not None and (lay_k46["a_stages"], lay_k46["bc_stages"], lay_k46["up_bufs"]) == (4, 3, 0)

    class Planned(Exception):
        pass

    def capture(kernel):
        raise Planned(kernel)

    def plan(
        *,
        arch: int = 120,
        hidden: int = 2048,
        inter: int = 512,
        experts: int = 256,
        topk: int = 8,
        bits: tuple[int, int] = (4, 1046),
        capacity: int = 4096,
        block: int = 64,
        broadcast_suh: bool = False,
        shared_fc1_rotation: bool = False,
        row_addresses: bool = False,
        both_tiers_full: bool = False,
    ):
        tgt = target_for(arch)
        slots = max_packed_route_slots(capacity * topk, block, experts)
        with monkeypatch.context() as patch, pytest.raises(Planned) as exc:
            patch.setattr(torch.cuda, "is_available", lambda: True)
            patch.setattr(torch.cuda, "current_device", lambda: 0)
            patch.setattr(torch.cuda, "get_device_properties", lambda device=None: tgt)
            patch.setattr(torch.cuda, "get_device_capability", lambda device=None: tgt.compute_capability)
            patch.setattr(ws_a8_mod, "_resolve_target_cc", lambda: tgt.compute_capability)
            patch.setattr(mixed_trellis_mod.W4A16MixedTrellisKernel, "__cache_key__", property(capture))
            mixed_trellis_mod.compile_mixed_trellis(
                size_m=capacity, hidden_size=hidden, intermediate_size=inter,
                tier0_num_experts=experts if both_tiers_full else experts - 1,
                tier1_num_experts=experts if both_tiers_full else 1, route_num_experts=experts,
                top_k=topk, max_m_blocks=(slots + block - 1) // block,
                sms=int(tgt.multi_processor_count),
                max_shared_mem=int(tgt.shared_memory_per_block_optin),
                force_tile_config=(64, 256, 64, 256), tier0_bits=bits[0], tier1_bits=bits[1],
                trellis_codebook="fitq", moe_block_size=block,
                rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
                direct_topk_routes=False, broadcast_suh=broadcast_suh,
                ws_shared_fc1_rotation=shared_fc1_rotation, row_addresses=row_addresses,
                warp_specialized=True, activations="a8",
            )
        return exc.value.args[0]

    # SM120 Qwen4 (H=2048, I=512, E=256, K=8): avg_routes=128 at m=4096, 32 at m=1024.
    for bcast in (False, True):
        q4_k23 = plan(inter=512, experts=256, topk=8, bits=(2020, 2030), capacity=4096, broadcast_suh=bcast)
        assert (q4_k23.ws_m128_fc1, q4_k23.ws_m128_fc2) == (False, False)
        q4_k46 = plan(inter=512, experts=256, topk=8, bits=(4, 1046), capacity=4096, broadcast_suh=bcast)
        assert (q4_k46.ws_m128_fc1, q4_k46.ws_m128_fc2) == (True, True)
        for bits in ((2020, 2030), (4, 1046)):
            q4_1k = plan(inter=512, experts=256, topk=8, bits=bits, capacity=1024, broadcast_suh=bcast)
            assert (q4_1k.ws_m128_fc1, q4_1k.ws_m128_fc2) == (False, False)

        # SM120 GLM Flash (H=2048, I=1536, E=64, K=4): avg_routes=256 at m=4096, 64 at m=1024.
        for bits in ((2020, 2030), (4, 1046)):
            gm_4k = plan(inter=1536, experts=64, topk=4, bits=bits, capacity=4096, broadcast_suh=bcast)
            assert (gm_4k.ws_m128_fc1, gm_4k.ws_m128_fc2) == (True, True)
        gm_1k_23 = plan(inter=1536, experts=64, topk=4, bits=(2020, 2030), capacity=1024, broadcast_suh=bcast)
        assert (gm_1k_23.ws_m128_fc1, gm_1k_23.ws_m128_fc2) == (False, False)
        gm_1k_46 = plan(inter=1536, experts=64, topk=4, bits=(4, 1046), capacity=1024, broadcast_suh=bcast)
        assert (gm_1k_46.ws_m128_fc1, gm_1k_46.ws_m128_fc2) == (False, True)

    # shared_fc1_rotation disables FC1 M=128 (single-projection input) while keeping FC2 M=128.
    k_shrot = plan(inter=1536, experts=64, topk=4, bits=(4, 1046), capacity=4096, broadcast_suh=True, shared_fc1_rotation=True)
    assert (k_shrot.ws_m128_fc1, k_shrot.ws_m128_fc2) == (False, True)

    # Controls: m=256, H=4096, row_addresses, and SM121 all stay off.
    for kw in (
        dict(inter=512, experts=256, topk=8, bits=(4, 1046), capacity=256, block=32),
        dict(hidden=4096, inter=1024, experts=288, topk=8, bits=(4, 1046), capacity=4096),
        dict(inter=1536, experts=64, topk=4, bits=(4, 1046), capacity=4096, row_addresses=True),
        dict(arch=121, inter=512, experts=256, topk=8, bits=(4, 1046), capacity=4096),
        dict(arch=121, inter=1536, experts=64, topk=4, bits=(2020, 2030), capacity=4096),
        dict(arch=121, inter=1536, experts=64, topk=4, bits=(4, 1046), capacity=4096),
    ):
        k = plan(**kw)
        assert (k.ws_m128_fc1, k.ws_m128_fc2) == (False, False), kw

    # One SUH shared by every expert (CuteAFD #750) decodes once for two blocks above 64 real routes
    # per expert: GLM Flash whole layer and TP2 rank, 76 at m=2752 and 113 at m=4096 but 56 at 2048.
    for inter in (2048, 1024):
        for capacity, on in ((2048, False), (2752, True), (4096, True)):
            glmf = dict(hidden=4096, inter=inter, experts=288, topk=8, bits=(4, 1046), capacity=capacity)
            k = plan(**glmf, broadcast_suh=True)
            assert (k.ws_m128_fc1, k.ws_m128_fc2) == (on, on), glmf
            # Exporters size both tiers for every expert; the policy still counts the real ones.
            k = plan(**glmf, broadcast_suh=True, both_tiers_full=True)
            assert (k.ws_m128_fc1, k.ws_m128_fc2) == (on, on), glmf
    qwen4 = dict(inter=512, experts=256, topk=8, bits=(4, 1046), both_tiers_full=True)
    assert [(k.ws_m128_fc1, k.ws_m128_fc2) for k in (
        plan(**qwen4, capacity=4096, broadcast_suh=True), plan(**qwen4, capacity=4096),
        plan(**qwen4, capacity=2048, broadcast_suh=True))] == [(True, True), (False, True), (False, False)]

    # Q3+T4 uses the flat T4 program for either projection. Preserve its
    # FP16 gate, K5 row sums and side counters when sharing weight decode.
    for hidden, inter, experts in ((2048, 512, 256), (4096, 1024, 288), (4096, 2048, 288)):
        flat = dict(hidden=hidden, inter=inter, experts=experts, bits=(4, 4), both_tiers_full=True)
        for capacity in (2048, 2751, 2752, 4096):
            k = plan(**flat, capacity=capacity, broadcast_suh=True)
            on = capacity >= 2752
            assert (k.ws_m128_fc1, k.ws_m128_fc2) == (on, on)
            assert k.ws_flat_rotation and k.ws_store_fc2_row_sum
            if on:
                assert k._m128_fc1_layout["use_fp16_gate"] == k.ws_fp16_gate == 1
                assert k._m128_fc2_layout["tile_n"] == 128
        with sm120_m128_a8_override({"m128_fc1": False, "m128_fc2": False}):
            baseline = plan(**flat, capacity=4096, broadcast_suh=True)
        assert baseline.__cache_key__ != k.__cache_key__
    for kw in (
        dict(inter=256, broadcast_suh=True),
        dict(inter=512, broadcast_suh=False),
        dict(inter=512, broadcast_suh=True, experts=512),
    ):
        k = plan(bits=(4, 4), **kw)
        assert (k.ws_m128_fc1, k.ws_m128_fc2) == (False, False)

    # Override toggles M=128 cleanly and distinguishes __cache_key__ (using real __cache_key__).
    k_def = plan(inter=1536, experts=64, topk=4, bits=(4, 1046), capacity=4096)
    with sm120_m128_a8_override({"m128_fc1": False, "m128_fc2": False}):
        k_base = plan(inter=1536, experts=64, topk=4, bits=(4, 1046), capacity=4096)
    with sm120_m128_a8_override({"m128_fc1": True, "m128_fc2": False}):
        k_fc1 = plan(inter=1536, experts=64, topk=4, bits=(4, 1046), capacity=4096)
    with sm120_m128_a8_override({"m128_fc1": False, "m128_fc2": True}):
        k_fc2 = plan(inter=1536, experts=64, topk=4, bits=(4, 1046), capacity=4096)
    keys = [k.__cache_key__ for k in (k_def, k_base, k_fc1, k_fc2)]
    assert len(set(keys)) == 4
    assert plan(inter=1536, experts=64, topk=4, bits=(4, 1046), capacity=4096).__cache_key__ == k_def.__cache_key__


def test_fitq_q_unit_factor_must_survive_fp32_halving():
    """The header holds fp32(unit) / 2: a unit that is a positive finite fp32 but whose half rounds to zero
    (2^-149) would zero every output of the tier, so binding refuses it; the factor written is the
    validated one, and the A8 magnitude bound uses the same factor."""
    from types import SimpleNamespace

    from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
        _fitq_q_bind_tier,
        _fitq_q_code_max_mag,
        fitq_q_bound_row_scales,
        fitq_q_unit_factor,
    )

    rows = torch.ones(4, dtype=torch.float16)
    tiny = 2.0 ** -149
    for call in (lambda: fitq_q_unit_factor(tiny), lambda: fitq_q_bound_row_scales(rows, tiny),
                 lambda: _fitq_q_code_max_mag("fitq_fq3", tiny),
                 lambda: _fitq_q_bind_tier(SimpleNamespace(w13_global_scale=rows, w2_global_scale=rows),
                                           "fitq_fq3", tiny)):
        with pytest.raises(ValueError, match="positive finite fp32 factor"):
            call()
    for bad in (float("inf"), float("nan"), 0.0, -1.0):
        with pytest.raises(ValueError):
            fitq_q_bound_row_scales(rows, bad)
    # 2^-149 (the smallest positive FP32 subnormal) is the only positive finite FP32 whose half rounds to
    # zero; every larger one keeps a nonzero factor (3 * 2^-149 halves to a tie that rounds to 2^-148).
    for unit, factor in ((2.0 ** -148, 2.0 ** -149), (3 * 2.0 ** -149, 2.0 ** -148),
                         ((2.0 ** 23 - 1) * 2.0 ** -149, 2.0 ** -127), (0.25, 0.125)):
        table = fitq_q_bound_row_scales(rows, unit)
        header = table.untyped_storage()[12:16]
        assert struct.unpack("<f", bytes(header.tolist()))[0] == fitq_q_unit_factor(unit) == factor, unit
    assert _fitq_q_code_max_mag("fitq_fq3", 0.25) == 38 * 0.125
    tier = SimpleNamespace(w13_global_scale=rows, w2_global_scale=rows)
    bound, unit = _fitq_q_bind_tier(tier, "fitq_fq2", None)
    assert unit == mixed_trellis_mod.fitq_q_default_unit("fitq_fq2")
    assert torch.equal(bound.w13_global_scale, rows)
    with pytest.raises(ValueError, match="disagrees with marker"):
        _fitq_q_bind_tier(tier, "fitq_fq2", 0.5)


@pytest.mark.parametrize("activations", ["a16", "a8"])
def test_flat_q_launch_geometry_and_claim_workspace(monkeypatch, activations):
    """Two counter pairs fit each admitted workspace, before the A8 accumulator."""
    from b12x._lib import aot_target

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    options = dict(
        tier0_bits=2020, moe_block_size=64, warp_specialized=True, ws_dynamic_tiles=True,
        activations=activations, full_rotation_output_dtype="fp32", broadcast_suh=activations == "a8",
    )
    footprints = []
    for capacity in (1024, 4096):
        kernel, (_, topk) = dispatch(
            aot_target.TARGETS["sm120"], **options, size_m=capacity, tier1_bits=2020,
        )
        launch, = mt._CACHE.values()
        launch = replace(launch, topk_sum=SimpleNamespace(**topk))
        buffers = mt.make_mixed_trellis_buffers(launch, device=torch.device("meta"), sms=launch.sms)
        slot, offset = launch.side_claim_binding(buffers.workspace)
        assert slot == ("workspace" if activations == "a16" else "fc2_scratch")
        with pytest.raises(ValueError, match="workspace"):
            launch.side_claim_binding(buffers.workspace[:offset // 4 + 1])
        assert offset == 1344 and offset + 8 <= buffers.workspace.numel() * 4
        if activations == "a16":
            tiny = replace(launch, workspace_sms=None)
            small = mt.make_mixed_trellis_buffers(tiny, device=torch.device("meta"), sms=1)
            assert small.workspace.numel() * 4 == 1352
            assert tiny.side_claim_binding(small.workspace) == ("workspace", 1344)
        if activations == "a8":
            assert topk["launch_geometry"]
            assert offset >= kernel.WS_SLOT_READY_OFF + 64 * 4
            assert offset + 8 <= kernel.WS_ACCUM_BASE_OFF
            assert topk["size_m"] == launch.size_m == capacity
            assert topk["tok_exp_rel_off"] + kernel.WS_ACCUM_BASE_OFF == kernel.ws_tok_exp_off
            assert kernel.ws_tok_exp_off + capacity * 4 <= buffers.workspace.numel() * 4
            footprints.append(kernel.ws_tok_exp_off)
        dispatch(aot_target.TARGETS["sm120"], **options, size_m=capacity, tier1_bits=2030)
        pair, = mt._CACHE.values()
        with pytest.raises(ValueError, match="no independent"):
            pair.side_claim_binding(buffers.workspace)
    if activations == "a8":
        assert footprints[0] < footprints[1]


@pytest.mark.parametrize("target", ["sm120", "sm121"])
@pytest.mark.parametrize("capacity,hidden,width,hoist_sm120", [
    (256, 2048, 512, True), (1024, 2048, 512, True),
    (2047, 2048, 512, True), (2048, 2048, 512, False), (2048, 2048, 256, True),
    (2048, 4096, 2048, True), (2752, 4096, 2048, True), (4096, 4096, 2048, True),
    (4096, 4096, 1024, False),
])
def test_flat_a16_stages_are_width_independent(monkeypatch, target, capacity, hidden, width, hoist_sm120):
    from b12x._lib import aot_target

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    # Mirror the exporter target so WS policy sees the emulated device.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: aot_target.TARGETS[target])
    stages = set()
    for key, words in ((2020, 16), (10325, 20), (2030, 24), (10235, 28), (4, 32), (10345, 36), (1035, 40)):
        kernel, _ = dispatch(
            aot_target.TARGETS[target], size_m=capacity, hidden_size=hidden, intermediate_size=width,
            tier0_bits=key, tier1_bits=key, warp_specialized=True, ws_dynamic_tiles=True, moe_block_size=64,
        )
        launch, = mt._CACHE.values()
        assert launch.ws_side_claim == (1344 if target == "sm120" else 0)
        assert kernel.ws_max_tile_bytes == 4 * words
        assert not kernel.ws_fused_fc1_act
        assert kernel.ws_prerotate == (target == "sm120" and hoist_sm120)
        stages.add((kernel.ws_prerotate, kernel.ws_tiles, kernel.ws_q_fc1_32x512))
    assert len(stages) == 1


def test_extended_q_needs_its_marker_and_supported_pair(monkeypatch):
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16.prepare import _trellis256_bits_from_native_tensor

    for marker, count in ((10325, 40), (10235, 56), (10345, 72), (1035, 80)):
        tile = torch.empty(count, dtype=torch.int16, device="meta")
        assert _trellis256_bits_from_native_tensor(tile, name="w", fitq=True, marker=marker) == marker
        with pytest.raises(ValueError, match="tile size"):
            _trellis256_bits_from_native_tensor(tile[:-1], name="w", fitq=True, marker=marker)
    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    for key, act in ((10345, "a16"), (1035, "a8")):
        with pytest.raises(ValueError, match="at most one bit"):
            dispatch(aot_target.TARGETS["sm120"], size_m=1024, moe_block_size=64, warp_specialized=True,
                     tier0_bits=10325, tier1_bits=key, activations=act, broadcast_suh=act == "a8")
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _normalize_mixed_trellis_format

    with pytest.raises(ValueError, match="A16"):
        _normalize_mixed_trellis_format("fitq", (2020, 10325, 2030))


@pytest.mark.parametrize("target", ["sm120", "sm121"])
def test_paired_a16_widths_and_units(monkeypatch, target):
    from b12x._lib import aot_target
    from b12x.moe._shared import trellis_codebooks as tc

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    widths = (2020, 10325, 2030, 10235, 4, 10345, 1035)
    for i, low in enumerate(widths):
        for high in widths[i + 1:]:
            if tc.trellis_tile_u32(high) - tc.trellis_tile_u32(low) > 8:
                with pytest.raises(ValueError, match="at most one bit"):
                    dispatch(aot_target.TARGETS[target], tier0_bits=low, tier1_bits=high)
                continue
            for capacity in (1, 16, 256):
                ws = capacity == 256
                kernel, _ = dispatch(
                    aot_target.TARGETS[target], tier0_bits=low, tier1_bits=high, size_m=capacity,
                    warp_specialized=ws, ws_dynamic_tiles=ws, moe_block_size=64 if ws else 8,
                )
                launch, = mt._CACHE.values()
                assert launch.tier_keys == (low, high)
                assert launch.fitq_q_codes == (tc.FITQ_Q_WIDTHS.get(low), tc.FITQ_Q_WIDTHS.get(high))
                assert not launch.ws_side_claim
                if ws and (low, high) != (2020, 2030):
                    assert kernel.ws_gather_scales and not kernel.ws_fused_fc1_act
                    assert kernel.ws_native_stride == ((low, high) != (2030, 4))
                    assert kernel.ws_max_tile_bytes == tc.trellis_tile_bytes(high)
    tier = object()
    assert mt._fitq_q_bind_tier(tier, None, None) == (tier, None)
    with pytest.raises(ValueError, match="static unit"):
        mt._fitq_q_bind_tier(tier, None, 0.125)


@pytest.mark.parametrize("capacity,hidden,width", [(256, 2048, 512), (1024, 2048, 512), (4096, 4096, 1024)])
def test_flat_a8_side_claim_and_shared_stages(monkeypatch, capacity, hidden, width):
    from b12x._lib import aot_target

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    stages = set()
    for key, words in ((2020, 16), (10325, 20), (2030, 24), (10235, 28), (4, 32), (10345, 36), (1035, 40)):
        opts = dict(size_m=capacity, hidden_size=hidden, intermediate_size=width,
                    tier0_bits=key, tier1_bits=key, warp_specialized=True, ws_dynamic_tiles=True,
                    moe_block_size=64, broadcast_suh=True, activations="a8", full_rotation_output_dtype="fp32")
        kernel, (_, topk) = dispatch(aot_target.TARGETS["sm120"], **opts)
        launch, = mt._CACHE.values()
        assert kernel.ws_tile_words == (words, words)
        assert kernel.WS_SLOT_READY_OFF + 64 * 4 <= launch.ws_side_claim == 1344
        assert launch.ws_side_claim + 8 <= kernel.WS_ACCUM_BASE_OFF
        assert topk["launch_geometry"] and kernel.ws_prerotate_a8 and kernel.ws_flat_rotation
        assert kernel.ws_needs_row_sum == (key == 1035)
        # A K5 down projection may follow K4 or K4.5 gate/up.
        assert kernel.ws_store_fc2_row_sum == (key in (4, 10345, 1035))
        assert not kernel.ws_fc2_in_kernel_finalize
        stages.add((kernel.ws_tok_exp_off, kernel.ws_tiles, kernel.ws_accum_bits, kernel.ws_fp16_gate))
        if key not in (2020, 2030):
            spark, _ = dispatch(aot_target.TARGETS["sm121"], ws_shared_fc1_rotation=True, **opts)
            assert spark.ws_tile_words == (words, words)
            assert spark.ws_needs_row_sum == (key == 1035)
    assert len(stages) == 1


def test_flat_a8_common_bound_uses_both_units():
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _fitq_q_code_max_mag
    from b12x.moe._shared.trellis_codebooks import FITQ_Q_WIDTHS

    widths = (2020, 10325, 2030, 10235, 4, 10345, 1035)
    for gap in (1, 2):
        for lo, hi in zip(widths, widths[gap:]):
            opts = dict(tier0_bits=lo, tier1_bits=hi, hidden_size=128, broadcast_svh=True,
                        tier0_w2_srow=torch.full((1, 128), 2.), tier1_w2_srow=torch.full((1, 128), 3.),
                        down_svh=torch.ones(1, 128))
            for units in ((1., 0.125), (0.125, 1.)):
                mags = tuple(FITQ_WS_A8_CODE_MAX_MAG[4] if key == 4 else
                             _fitq_q_code_max_mag(FITQ_Q_WIDTHS[key], unit)
                             for key, unit in zip((lo, hi), units))
                assert compute_fitq_w2_scale_bound(**opts, code_max_mag=mags) == (3., max(2*mags[0], 3*mags[1]))
            with pytest.raises(ValueError, match="magnitude"):
                compute_fitq_w2_scale_bound(**opts)
            with pytest.raises(ValueError, match="finite"):
                compute_fitq_w2_scale_bound(**opts, code_max_mag=(1., float("nan")))


@pytest.mark.parametrize("marker", [4, 10345])
def test_flat_a8_reference_detects_missing_k5_row_sum(monkeypatch, marker):
    """CPU sensitivity check only. Device reciprocal/exp2 are needed for exact GPU comparisons."""
    from tests._reference import fitq_a8
    from tests.moe.test_fitq_routed_experts import FitqProjection

    monkeypatch.setattr(fitq_a8, "_device_op", lambda op, x: torch.reciprocal(x) if op == "rcp" else torch.exp2(x))
    device = torch.device("cpu")
    gate = FitqProjection(512, 256, marker, 923, device)
    up = FitqProjection(512, 256, marker, 924, device)
    down = FitqProjection(256, 512, 1035, 925, device)
    rotations = SimpleNamespace(
        gate_suh=gate.suh[None], intermediate=torch.cat((gate.svh, up.svh, down.suh))[None],
        down_svh=down.svh[None],
    )
    x = (torch.randn(1, 512, generator=torch.Generator().manual_seed(923)) * 0.0125).bfloat16()
    args = x, torch.tensor([[1.]]), torch.tensor([[0]]), [gate], [up], [down], rotations
    expected = fitq_a8.routed_a8(*args, shift=12)
    # K5 uses 2q - 229. Omitting the final -sum(x) is equivalent to using 2q - 228.
    down.fragments.add_(1)
    faulty = fitq_a8.routed_a8(*args, shift=12)
    assert torch.isfinite(expected).all() and torch.isfinite(faulty).all()
    assert not torch.equal(expected, faulty)


@pytest.mark.parametrize("bits", [(2030, 4), (4, 2030), (4, 4), (2030, 2030), (2020, 2030)])
def test_sm120_centered_decode_tiers(monkeypatch, bits):
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_fitq_decode_sm120 import (
        W4A16MixedTrellisSM120FitqDecode,
    )

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    for target, capacity in (("sm120", 1), ("sm120", 16), ("sm120", 80), ("sm120", 128), ("sm121", 16)):
        kernel, topk = dispatch(
            aot_target.TARGETS[target], size_m=capacity, tier0_bits=bits[0], tier1_bits=bits[1],
        )
        assert topk[0] == "w4a16"
        if target != "sm120" or capacity > 80:
            assert type(kernel) is mt.W4A16MixedTrellisKernel
            continue
        assert type(kernel) is W4A16MixedTrellisSM120FitqDecode
        assert kernel.chains == 2
        assert kernel.persistent_ctas_per_sm == 4
        narrow = 4 in bits and capacity == 1
        assert kernel.persistent_tile_n == (32 if narrow else 64)
        assert kernel.persistent_warps == 4
        for width, ring in zip(bits, (kernel.ring0, kernel.ring1), strict=True):
            depth = 3 if width == 4 and not narrow else 4
            stride = (4 if width == 4 else 3) * (512 if narrow else 1024)
            assert ring == (depth, stride)
        if 4 in bits:
            assert kernel.persistent_a_slab_bytes == 2048
            a_off, fold_off, _, _, words = kernel.persistent_layout
            assert a_off == (8192 if narrow else 12288)
            assert fold_off == a_off + (3 if bits == (4, 4) and not narrow else 4) * 2048
            assert words * 4 + 1024 <= 102400 // 4
        for marker, unit, tier in zip(
            bits, (kernel.t0_fitq_unit, kernel.t1_fitq_unit), (kernel.tier0, kernel.tier1), strict=True
        ):
            assert (unit is None) == (marker != 4)
            if marker == 4:
                assert unit == tier.fc1.fitq_output_unit == tier.fc2.fitq_output_unit


@pytest.mark.parametrize("intermediate, tile_k, tile_n", [(1024, 64, 32), (2048, 64, 64), (512, 128, 64)])
def test_sm120_q3_t4_one_token_tiles(monkeypatch, intermediate, tile_k, tile_n):
    from b12x._lib import aot_target

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    kernel, _ = dispatch(
        aot_target.TARGETS["sm120"], size_m=1, intermediate_size=intermediate,
        tier0_bits=2030, tier1_bits=4, force_tile_config=(tile_k, 128, tile_k, 128),
    )
    assert kernel.persistent_tile_n == tile_n
    assert kernel.persistent_warps == 4
    assert kernel.ring0[0] == 4
    assert kernel.ring1[0] == (4 if tile_n == 32 else 3)


@pytest.mark.parametrize("target", ["sm120", "sm121"])
@pytest.mark.parametrize("capacity", [16, 256])
def test_fitq_fp32_plan_and_header(monkeypatch, target, capacity):
    from b12x._lib import aot_target
    from tests.moe.test_fitq_routed_experts import FitqProjection

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    keys = []
    for dtype in (torch.float16, torch.float32):
        proj = FitqProjection(256, 256, 10325, 1006, torch.device("cpu"), srow_dtype=dtype)
        table = mt.fitq_row_scale_table([proj.srow], device=proj.srow.device)
        if dtype == torch.float32:
            assert not torch.equal(table, table.half().float())
        for rows in (table, table[:0]):
            bound = mt.fitq_q_bound_row_scales(rows, 0.125)
            assert bound.dtype == dtype and torch.equal(bound, rows)
            assert bound.storage_offset() * bound.element_size() == 16
            assert bound.as_strided((bound.storage_offset(),), (1,), 0).view(torch.float32)[3] == 0.0625
        kernel, _ = dispatch(
            aot_target.TARGETS[target], tier0_bits=10325, tier1_bits=10235, size_m=capacity,
            warp_specialized=capacity == 256, moe_block_size=64 if capacity == 256 else 8,
            fitq_srow_bytes=table.element_size(),
        )
        plan, = mt._CACHE.values()
        assert plan.fitq_srow_bytes == kernel.fitq_srow_bytes == table.element_size()
        assert all(gemm.fitq_srow_bytes == table.element_size()
                   for tier in (kernel.tier0, kernel.tier1) for gemm in (tier.fc1, tier.fc2))
        keys.append(kernel.__cache_key__)
    assert keys[0] != keys[1]
    with pytest.raises(ValueError, match="fitq_srow_bytes"):
        dispatch(aot_target.TARGETS[target], fitq_srow_bytes=1)

@pytest.mark.parametrize("target", ["sm120", "sm121"])
@pytest.mark.parametrize("bits,words", [((10325, 10235), (20, 28)), ((10235, 4), (28, 32)),
                                         ((4, 1035), (32, 40)), ((10345, 1035), (36, 40))])
def test_fitq2_mixed_a8_widths(monkeypatch, target, bits, words):
    from b12x._lib import aot_target

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    kernel, _ = dispatch(aot_target.TARGETS[target], size_m=256, moe_block_size=64,
                         tier0_bits=bits[0], tier1_bits=bits[1], warp_specialized=True,
                         broadcast_suh=True, ws_shared_fc1_rotation=target == "sm121",
                         activations="a8", ws_dynamic_tiles=True, fitq_srow_bytes=4)
    plan, = mt._CACHE.values()
    assert plan.fitq_ws_a8_fused_reduce and plan.tier_keys == bits
    assert kernel.ws_tile_words == words and kernel.ws_needs_row_sum == (1035 in bits)
    assert not kernel.ws_m128_fc1 and not kernel.ws_m128_fc2


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_ernie_ws_consumer_traces_k4_pipe(monkeypatch, arch):
    """Trace the real consumer through tier dispatch before the first MMA."""
    import ast
    import inspect
    import textwrap

    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis_ws as ws

    dispatch, _, _ = _aot_dispatcher(monkeypatch)
    # The K4 policy consults availability before reading the mocked capability.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: aot_target.TARGETS[arch])
    kernel, _ = dispatch(
        aot_target.TARGETS[arch], size_m=2752, moe_block_size=64, warp_specialized=True,
        hidden_size=2048, intermediate_size=1024, top_k=10, activation="situ",
        tier0_bits=4, tier1_bits=5, trellis_codebook="mul1",
    )
    assert kernel.ernie_pipe

    # CuTe rewrites even the unwrapped function's __code__ on first JIT use.
    # Trace the same Python source with local stubs, independent of test order.
    lines, first = inspect.getsourcelines(type(kernel)._ws_consumer)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    tree.body[0].decorator_list = []
    ast.increment_lineno(tree, first - 1)
    scope = dict(
        vars(ws),
        Int32=int,
        cutlass=SimpleNamespace(Float32=float, const_expr=bool, range_constexpr=range),
        cute=SimpleNamespace(make_rmem_tensor=lambda *_: [None]),
        _mbar_wait=lambda *_: None,
        ld_shared_f32=lambda *_: 1.0,
    )
    exec(compile(tree, ws.__file__, "exec"), scope)
    consume = scope["_ws_consumer"]

    class PipeReached(Exception):
        pass

    def trace(is_fc1, tier, active, *_):
        raise PipeReached(is_fc1, tier, active)

    monkeypatch.setattr(kernel, "_ws_kloop_ernie_k4_pipe", trace)
    monkeypatch.setattr(kernel, "_ws_kloop", lambda *_: pytest.fail("generic loop on K4 producer"))
    for is_fc1 in (True, False):
        for tier in (0, 1):
            header = {kernel.ws_tile_off: 16, kernel.ws_tile_off + 8: 0, kernel.ws_tile_off + 12: tier}
            scope["ld_shared_i32_relaxed"] = header.__getitem__
            with pytest.raises(PipeReached) as reached:
                consume(kernel, is_fc1, 2048, 2048, 0, 0, 0, None, None)
            assert reached.value.args == (is_fc1, tier, 1)


def test_compact_m128_rejects_unknown_split_code():
    """Fail-closed ValueError checks on fitq2_routed k8 dispatchers and SM120 M128 A8."""
    from types import SimpleNamespace

    import numpy as np

    from b12x.gemm.trellis_linear._fitq2 import (
        FITQ2_FQ4_STAGED_ORDER,
        FITQ2_FQ6_STAGED_ORDER,
        fitq2_stage_dense_words,
    )
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        fitq2_k8_lane_consts,
        fitq2_k8_lane_offsets,
        fitq2_k8_load_shared,
        fitq2_k8_to_codes,
        fitq2_k8_to_half2x4,
        fitq2_k8_to_s8x4x2,
        fitq2_kind,
        fitq2_stage_routed_words,
    )
    from b12x.moe._shared.kernels.w4a16.fitq_sm120_a8_m128 import CoopSM120M128A8Mixin

    with pytest.raises(ValueError, match="unknown FITQ 2.0 code"):
        fitq2_kind("fitq_unknown")

    for bad in ("fitq_unknown", "fq5", "fitq_q3k5", "fq2p5", "fq3p5", "fq4p5", "fq5p5"):
        with pytest.raises(ValueError):
            fitq2_k8_lane_offsets(0, bad)
        with pytest.raises(ValueError):
            fitq2_k8_lane_consts(0, bad, lean=False)
        with pytest.raises(ValueError):
            fitq2_k8_lane_consts(0, bad, lean=True)
        with pytest.raises(ValueError):
            fitq2_k8_load_shared(0, 0, 0, bad)
        with pytest.raises(ValueError):
            fitq2_k8_to_codes(0, 0, 0, 0, (0, 0), bad)
        with pytest.raises(ValueError):
            fitq2_k8_to_half2x4(0, 0, 0, 0, (0, 0), bad)
        with pytest.raises(ValueError):
            fitq2_k8_to_s8x4x2(0, 0, 0, 0, (0, 0), bad)

    # M128 explicitly rejects non-k8 tiers (e.g. fq5 / fitq_q3k5) with ValueError instead of
    # silently decoding as fq6.
    class _DummyM128(CoopSM120M128A8Mixin):
        def __init__(self, ws_bits, ws_codes):
            self.ws_bits = ws_bits
            self.ws_codes = ws_codes
            self.ws_q_kinds = ws_codes

        def fitq_code_of(self, bits):
            return self.ws_codes[self.ws_bits.index(bits)]

    dummy_ok = _DummyM128((4, 6), ("fitq_t4", "fitq_q4k6"))
    assert dummy_ok._m128_k8_kind(4) == "fitq_t4"
    assert dummy_ok._m128_k8_kind(6) == "fitq_q4k6"
    dummy_fq5 = _DummyM128((4, 1035), ("fitq_t4", "fitq_q3k5"))
    with pytest.raises(ValueError, match="k8 FITQ 2.0 tier"):
        dummy_fq5._m128_k8_kind(1035)
    dummy_frac = _DummyM128((10325, 10235), ("fitq_q3k2p5", "fitq_q2k3p5"))
    with pytest.raises(ValueError, match="k8 FITQ 2.0 tier"):
        dummy_frac._m128_k8_kind(10325)

    # Routed and dense fq4 / fq6 share the exact same staged word orders; other codes stay planar.
    for code, n_words, order in (("fitq_q4k6", 48, FITQ2_FQ6_STAGED_ORDER), ("fitq_t4", 32, FITQ2_FQ4_STAGED_ORDER)):
        words = np.arange(n_words, dtype=np.uint32).reshape(1, n_words)
        staged_routed = fitq2_stage_routed_words(words, code)
        assert np.array_equal(staged_routed, fitq2_stage_dense_words(words, code))
        assert tuple(int(v) for v in staged_routed[0]) == order
    words = np.arange(24, dtype=np.uint32).reshape(1, 24)
    assert np.array_equal(fitq2_stage_routed_words(words, "fitq_fq3"), words)


def test_fitq2_fine_rotation_table_brings_fine_bits_to_bit_two():
    """The one fine-rotation definition (hoisted consts and the routed lean PTX both use it): rotating left by
    ``fsh`` moves lane phase ``c``'s fine bits of every byte (fq4 2 bits at ``2c``, fq6 4 bits at ``4 * (c & 1)``)
    to bit 2 of the same byte."""
    from b12x.gemm.trellis_linear._fitq2 import fitq2_fine_rotation_table

    def rotl(x, n):
        return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF if n else x

    for code, width, pos in (("fitq_t4", 2, lambda c: 2 * c), ("fitq_q4k6", 4, lambda c: 4 * (c & 1))):
        table = fitq2_fine_rotation_table(code)
        field = (1 << width) - 1
        for c in range(4):
            src = sum(field << (8 * b + pos(c)) for b in range(4))
            assert rotl(src, table[c]) == sum(field << (8 * b + 2) for b in range(4)), (code, c, table)


def test_fitq2_n64_major_matches_cuteafd_1061_golden_sha256():
    """Verify 100% exact SHA-256 parity against the cross-repo golden emitted by CuteAFD's
    production Rust ``cuteafd-loader-io::formats::fitq2::restage_expert_k16_row_n64_major_into``
    across all 16 FITQ 2.0 tile widths (``fq0p5..fq6 + plain8``), explicit ``fq4`` / ``fq6``
    staged-word transforms, and both power-of-two (``N=128, K=32``) and non-power-of-two
    (``N=192, K=48`` -> 3 groups x 3 K-tiles) geometries."""
    import hashlib
    import json
    from pathlib import Path

    from b12x.gemm.trellis_linear._fitq2 import (
        FITQ2_FQ4_STAGED_ORDER,
        FITQ2_FQ6_STAGED_ORDER,
        fitq2_stage_dense_words,
    )
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        fitq2_n64_major_chunk_tile_delta_bytes,
        fitq2_n64_major_tile_offset,
        fitq2_n64_major_tile_offset_u32,
        restage_fitq2_expert_n64_major,
        unstage_fitq2_expert_n64_major,
    )

    golden_path = Path(__file__).parent / "data" / "fitq2_n64_major_golden.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    assert golden["schema"] == "fitq2.n64_major.parity_golden.v1"
    assert golden["producer"] == "cuteafd-loader-io::formats::fitq2::restage_expert_k16_row_n64_major_into"
    cases = golden["cases"]
    # 16 planar widths + 2 staged-word transforms (fq4, fq6) x 2 shapes (128x32, 192x48) = 36 cases.
    assert len(cases) == 36
    assert {c["tile_bytes"] for c in cases} == {
        16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 256
    }
    assert {(c["n"], c["k"]) for c in cases} == {(128, 32), (192, 48)}
    assert {c["word_transform"] for c in cases} == {"planar", "fq4_staged_order", "fq6_staged_order"}

    stage_code_by_transform = {
        "planar": None,
        "fq4_staged_order": "fitq_t4",
        "fq6_staged_order": "fitq_q4k6",
    }

    for case in cases:
        n = int(case["n"])
        k = int(case["k"])
        tile_bytes = int(case["tile_bytes"])
        k_tiles = k // 16
        n_tiles = n // 16
        n_groups = n // 64
        total = k_tiles * n_tiles * tile_bytes
        assert n_groups == int(case["n_groups"])
        assert k_tiles == int(case["k_tiles"])
        assert total == int(case["total_bytes"])

        # Exact deterministic input bytes: ((i * 131 + 7) & 0xff).
        raw = bytes(((i * 131 + 7) & 0xFF) for i in range(total))
        assert hashlib.sha256(raw).hexdigest() == case["input_sha256"]

        w_u32 = tile_bytes // 4
        t_1d = torch.frombuffer(bytearray(raw), dtype=torch.int32).clone()
        t_3d = t_1d.reshape(k_tiles, n_tiles, w_u32)

        stage_code = stage_code_by_transform[case["word_transform"]]
        if stage_code is not None:
            # SparkInfer prepare.py stages words then restages N64-major; verify both orders commute
            # and match CuteAFD's fused streaming restage_expert_k16_row_n64_major_into digest!
            staged_3d = fitq2_stage_dense_words(t_3d, stage_code).contiguous()
            staged_bytes = bytes(staged_3d.reshape(-1).view(torch.uint8).numpy())
            got_3d = restage_fitq2_expert_n64_major(staged_3d)
            got_commuted = fitq2_stage_dense_words(
                restage_fitq2_expert_n64_major(t_3d), stage_code
            ).contiguous()
            assert torch.equal(got_3d, got_commuted)
        else:
            staged_3d = t_3d
            staged_bytes = raw
            got_3d = restage_fitq2_expert_n64_major(t_3d)

        # 1) 3D torch.Tensor path matches CuteAFD Rust SHA-256 golden!
        assert got_3d.shape == (n_groups, k_tiles, 4, w_u32)
        assert got_3d.nbytes == t_3d.nbytes == total
        got_3d_bytes = bytes(got_3d.reshape(-1).view(torch.uint8).numpy())
        assert hashlib.sha256(got_3d_bytes).hexdigest() == case["output_sha256"], (
            f"SHA-256 mismatch vs CuteAFD Rust golden for {case}"
        )
        assert torch.equal(unstage_fitq2_expert_n64_major(got_3d), staged_3d)

        # 2) Flat bytes, 1D torch.Tensor, and 3D numpy.ndarray paths all hit the exact same digest.
        got_bytes = restage_fitq2_expert_n64_major(staged_bytes, n=n, k=k, tile_bytes=tile_bytes)
        assert len(got_bytes) == total
        assert hashlib.sha256(got_bytes).hexdigest() == case["output_sha256"]
        assert unstage_fitq2_expert_n64_major(got_bytes, n=n, k=k, tile_bytes=tile_bytes) == staged_bytes

        got_1d = restage_fitq2_expert_n64_major(
            staged_3d.reshape(-1), n=n, k=k, tile_bytes=tile_bytes
        )
        assert got_1d.nbytes == total
        assert hashlib.sha256(bytes(got_1d.view(torch.uint8).numpy())).hexdigest() == case["output_sha256"]
        assert torch.equal(
            unstage_fitq2_expert_n64_major(got_1d, n=n, k=k, tile_bytes=tile_bytes),
            staged_3d.reshape(-1),
        )

        got_np = restage_fitq2_expert_n64_major(staged_3d.numpy())
        assert got_np.shape == (n_groups, k_tiles, 4, w_u32)
        assert hashlib.sha256(got_np.tobytes()).hexdigest() == case["output_sha256"]
        assert np.array_equal(unstage_fitq2_expert_n64_major(got_np), staged_3d.numpy())

        # 3) fitq2_n64_major_tile_offset points at the exact moved tile for every (kt, nt).
        for kt in range(k_tiles):
            for nt in range(n_tiles):
                src_off = (kt * n_tiles + nt) * tile_bytes
                dst_off = fitq2_n64_major_tile_offset(kt, nt, k_tiles, n_tiles, tile_bytes)
                assert got_bytes[dst_off : dst_off + tile_bytes] == staged_bytes[src_off : src_off + tile_bytes]
                assert (
                    fitq2_n64_major_tile_offset_u32(kt, nt, k_tiles, n_tiles, w_u32) * 4 == dst_off
                )

    # 4) Projection-major 5D tensor [2, E, K/16, I/16, W] permutes per-projection & per-expert independently
    #    (non-power-of-two N=192, K=48 -> 3 groups x 3 K-tiles, fq2p5=80B tiles).
    golden_fq2p5_192 = next(
        c for c in cases if c["code"] == "fq2p5" and c["n"] == 192 and c["k"] == 48 and c["word_transform"] == "planar"
    )
    p_n, p_k, p_w, E = 192, 48, 20, 3
    one_exp = torch.frombuffer(
        bytearray(((i * 131 + 7) & 0xFF) for i in range((p_k // 16) * (p_n // 16) * p_w * 4)),
        dtype=torch.int32,
    ).clone().reshape(p_k // 16, p_n // 16, p_w)
    t_5d = one_exp.unsqueeze(0).unsqueeze(0).expand(2, E, -1, -1, -1).contiguous()
    got_5d = restage_fitq2_expert_n64_major(t_5d)
    assert got_5d.shape == (2, E, p_n // 64, p_k // 16, 4, p_w)
    assert got_5d.nbytes == t_5d.nbytes
    for proj in range(2):
        for e in range(E):
            got_e = bytes(got_5d[proj, e].contiguous().reshape(-1).view(torch.uint8).numpy())
            assert hashlib.sha256(got_e).hexdigest() == golden_fq2p5_192["output_sha256"]
    assert torch.equal(unstage_fitq2_expert_n64_major(got_5d), t_5d)

    # 5) Explicit staged word order spot check inside a moved non-power-of-two tile (kt=2, nt=9 -> ng=2, sub=1).
    for code, w_u32, order in (
        ("fitq_t4", 32, FITQ2_FQ4_STAGED_ORDER),
        ("fitq_q4k6", 48, FITQ2_FQ6_STAGED_ORDER),
    ):
        planar = torch.arange(3 * 12 * w_u32, dtype=torch.int32).reshape(3, 12, w_u32)
        staged = restage_fitq2_expert_n64_major(fitq2_stage_dense_words(planar, code).contiguous())
        assert torch.equal(staged[2, 2, 1], planar[2, 9, list(order)])

    # 6) Persistent SM120 chunk tile delta matches exact N64-major tile offsets for tile_n=32 and 64
    #    including non-power-of-two group counts (N=1152 -> 18 groups, N=5120 -> 80 groups).
    for n_tiles, k_slabs in ((16, 7), (72, 9)):
        k_tiles = k_slabs * 8
        tile_u32 = 32
        tile_bytes = 4 * tile_u32
        for tile_n in (32, 64):
            cta_n_blocks = tile_n // 16
            n_ctas = n_tiles // cta_n_blocks
            for start_nt in sorted({0, 1, min(2, n_ctas - 1), min(5, n_ctas - 1), max(0, n_ctas - 2)}):
                base_off = fitq2_n64_major_tile_offset(0, start_nt * cta_n_blocks, k_tiles, n_tiles, tile_bytes)
                for c_idx in range(min(6, n_ctas - start_nt)):
                    want_off = fitq2_n64_major_tile_offset(
                        0, (start_nt + c_idx) * cta_n_blocks, k_tiles, n_tiles, tile_bytes
                    )
                    got_delta = int(
                        fitq2_n64_major_chunk_tile_delta_bytes(tile_n, start_nt, c_idx, k_slabs, tile_u32)
                    )
                    assert base_off + got_delta == want_off, (n_tiles, tile_n, start_nt, c_idx)


def test_fitq2_routed_layout_exposed_on_compile_result():
    """Verify MixedTrellisCompileResult exposes canonical Option-C ``fitq2_routed_layout``
    for FITQ 2.0 exports and ``None`` for EXL3, and fails closed on inconsistencies."""
    from b12x.moe._shared.trellis_codebooks import (
        FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
        FITQ2_ROUTED_LAYOUT_N64_MAJOR,
        fitq2_routed_layout_tag,
    )

    assert fitq2_routed_layout_tag("fitq", "input_major") == "option_c_input_major"
    assert fitq2_routed_layout_tag("fitq", "n64_major") == "option_c_n64_major"
    assert fitq2_routed_layout_tag("fitq", None) == FITQ2_ROUTED_LAYOUT_INPUT_MAJOR
    for exl3_cb in ("mcg", "mul1", "sqg_e4m3", "sqg_fp16"):
        assert fitq2_routed_layout_tag(exl3_cb, "input_major") is None

    base_fields = dict(
        compiled=None,
        topk_sum=None,
        trellis_lut=None,
        size_m=8,
        hidden_size=512,
        intermediate_size=256,
        top_k=2,
        tier0_num_experts=4,
        tier1_num_experts=4,
        tier0_bits=4,
        tier1_bits=1046,
        fc1_tile_k=64,
        fc1_tile_n=128,
        fc2_tile_k=64,
        fc2_tile_n=128,
        moe_block_size=8,
        fc2_moe_block_size=8,
        fc2_schedule_route_block_factor=1,
        max_m_blocks=8,
        blocks_per_sm=1,
        sms=48,
        shared_memory_bytes=65536,
        rotation_input_dtype="bf16",
        route_ids_dtype=torch.int32,
        direct_topk_routes=False,
        broadcast_suh=False,
        broadcast_svh=False,
    )

    # FITQ input_major -> "option_c_input_major"; FITQ n64_major -> "option_c_n64_major".
    res_in = mixed_trellis_mod.MixedTrellisCompileResult(
        **base_fields, trellis_codebook="fitq", tile_order="input_major"
    )
    assert res_in.fitq2_routed_layout == FITQ2_ROUTED_LAYOUT_INPUT_MAJOR

    res_n64 = mixed_trellis_mod.MixedTrellisCompileResult(
        **base_fields, trellis_codebook="fitq", tile_order="n64_major"
    )
    assert res_n64.fitq2_routed_layout == FITQ2_ROUTED_LAYOUT_N64_MAJOR

    # Explicit matching tag also accepted.
    res_explicit = mixed_trellis_mod.MixedTrellisCompileResult(
        **base_fields,
        trellis_codebook="fitq",
        tile_order="n64_major",
        fitq2_routed_layout="option_c_n64_major",
    )
    assert res_explicit.fitq2_routed_layout == "option_c_n64_major"

    # EXL3 codebooks expose None.
    for exl3_cb in ("mcg", "mul1", "sqg_e4m3", "sqg_fp16"):
        res_exl3 = mixed_trellis_mod.MixedTrellisCompileResult(
            **{**base_fields, "tier0_bits": 2, "tier1_bits": 3},
            trellis_codebook=exl3_cb,
        )
        assert res_exl3.fitq2_routed_layout is None

    # Three-tier EXL3 compile result inherits None.
    res3 = mixed_trellis_mod.MixedTrellis3CompileResult(
        **{**base_fields, "tier0_bits": 2, "tier1_bits": 3},
        trellis_codebook="mul1",
        tier2_num_experts=2,
        tier2_bits=4,
    )
    assert res3.fitq2_routed_layout is None

    # Mismatched fitq2_routed_layout fails closed.
    with pytest.raises(ValueError, match="inconsistent fitq2_routed_layout"):
        mixed_trellis_mod.MixedTrellisCompileResult(
            **base_fields,
            trellis_codebook="fitq",
            tile_order="n64_major",
            fitq2_routed_layout="option_c_input_major",
        )
    with pytest.raises(ValueError, match="inconsistent fitq2_routed_layout"):
        mixed_trellis_mod.MixedTrellisCompileResult(
            **{**base_fields, "tier0_bits": 2, "tier1_bits": 3},
            trellis_codebook="mul1",
            fitq2_routed_layout="option_c_input_major",
        )


def test_fitq2_n64_major_refuses_non_multiple_of_64_and_invalid_paths(monkeypatch):
    """Fail-closed guards: never pad N % 64 != 0, refuse non-FITQ, three-tier, compact, bad tile_order,
    and mismatched tier/launch tile_order; preserve 100% identical cache keys for input_major."""
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        FITQ2_TILE_ORDER_INPUT_MAJOR,
        FITQ2_TILE_ORDER_N64_MAJOR,
        fitq2_n64_major_tile_offset,
        normalize_fitq2_tile_order,
        restage_fitq2_expert_n64_major,
        unstage_fitq2_expert_n64_major,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights

    assert normalize_fitq2_tile_order(None) == FITQ2_TILE_ORDER_INPUT_MAJOR
    assert normalize_fitq2_tile_order("input_major") == FITQ2_TILE_ORDER_INPUT_MAJOR
    assert normalize_fitq2_tile_order("n64_major") == FITQ2_TILE_ORDER_N64_MAJOR
    assert normalize_fitq2_tile_order("N64_MAJOR") == FITQ2_TILE_ORDER_N64_MAJOR
    for bad_order in ("row_major", "option_c", "n32_major", ""):
        with pytest.raises(ValueError, match="tile_order"):
            normalize_fitq2_tile_order(bad_order)

    # N % 64 != 0 must fail closed everywhere (never pads!).
    for bad_n in (0, 16, 32, 48, 80, 96, 112, 144, 190):
        with pytest.raises(ValueError):
            restage_fitq2_expert_n64_major(b"", n=bad_n, k=64, tile_bytes=64)
        with pytest.raises(ValueError):
            unstage_fitq2_expert_n64_major(b"", n=bad_n, k=64, tile_bytes=64)
        if bad_n % 16 == 0:
            t_bad = torch.zeros((4, max(bad_n // 16, 1), 16), dtype=torch.int32)
            if bad_n > 0:
                with pytest.raises(ValueError, match="64"):
                    restage_fitq2_expert_n64_major(t_bad)
            with pytest.raises(ValueError, match="multiple of 4"):
                fitq2_n64_major_tile_offset(0, 0, 4, bad_n // 16, 64)

    # prepare_trellis256_moe_weights refuses N % 64 != 0 and non-FITQ for n64_major.
    w13_bad = torch.zeros((2, 1, 4, 6, 32), dtype=torch.int32)  # I=96 (not % 64)
    w2_bad = torch.zeros((1, 6, 4, 32), dtype=torch.int32)
    with pytest.raises(ValueError, match="64"):
        prepare_trellis256_moe_weights(
            w13=w13_bad, w2=w2_bad, hidden_size=64, intermediate_size=96, num_experts=1,
            activation="silu", fc1_tile_n=96, fc2_tile_n=64, w13_layout="trellis_t256_proj",
            trellis_bits=4, codebook="fitq", tile_order="n64_major",
        )
    w13_ok = torch.zeros((2, 1, 8, 8, 32), dtype=torch.int32)  # H=128, I=128
    w2_ok = torch.zeros((1, 8, 8, 32), dtype=torch.int32)
    for bad_cb in ("mcg", "mul1", "sqg_e4m3"):
        with pytest.raises(ValueError, match="FITQ 2.0"):
            prepare_trellis256_moe_weights(
                w13=w13_ok, w2=w2_ok, hidden_size=128, intermediate_size=128, num_experts=1,
                activation="silu", fc1_tile_n=128, fc2_tile_n=128, w13_layout="trellis_t256_proj",
                trellis_bits=4, codebook=bad_cb, tile_order="n64_major",
            )
    # Build lightweight CPU tier namespaces to exercise bind_mixed_trellis tile_order validation.
    dummy_s = torch.zeros(4, dtype=torch.uint8)
    srow_13 = torch.ones((2, 128), dtype=torch.float16).reshape(-1)
    srow_2 = torch.ones((1, 128), dtype=torch.float16).reshape(-1)
    prep_in = SimpleNamespace(
        num_experts=1, trellis_codebook="fitq", trellis_bits=4, tile_order="input_major",
        w13=w13_ok.reshape(-1), w2=w2_ok.reshape(-1),
        w13_scale=dummy_s, w2_scale=dummy_s, w13_global_scale=srow_13, w2_global_scale=srow_2,
    )
    prep_n64 = SimpleNamespace(
        num_experts=1, trellis_codebook="fitq", trellis_bits=4, tile_order="n64_major",
        w13=restage_fitq2_expert_n64_major(w13_ok).reshape(-1),
        w2=restage_fitq2_expert_n64_major(w2_ok).reshape(-1),
        w13_scale=dummy_s, w2_scale=dummy_s, w13_global_scale=srow_13, w2_global_scale=srow_2,
    )
    assert prep_in.tile_order == "input_major"
    assert prep_n64.tile_order == "n64_major"
    assert prep_n64.w13.nbytes == prep_in.w13.nbytes
    assert prep_n64.w2.nbytes == prep_in.w2.nbytes

    # W4A16GemmKernel & W4A16FusedMoeKernel fail closed on non-FITQ and proj_n % 64 != 0.
    with pytest.raises(ValueError, match="FITQ"):
        w4a16.W4A16GemmKernel(**GEMM, trellis_codebook="mul1", tile_order="n64_major")
    with pytest.raises(ValueError, match="64"):
        w4a16.W4A16GemmKernel(
            **{**GEMM, "size_n": 192, "tile_n": 64, "tile_k": 128, "w13_layout": "trellis_t256_proj", "trellis_bits": 4},
            trellis_codebook="fitq", mixed_fitq_row_scales=True, fc1_is_gated=True, tile_order="n64_major",
        )

    # Cache-key invariance: explicit input_major == default omitted; n64_major is distinct.
    g_def = w4a16.W4A16GemmKernel(
        **{**GEMM, "trellis_bits": 4}, trellis_codebook="fitq", mixed_fitq_row_scales=True
    )
    g_in = w4a16.W4A16GemmKernel(
        **{**GEMM, "trellis_bits": 4},
        trellis_codebook="fitq", mixed_fitq_row_scales=True, tile_order="input_major",
    )
    g_n64 = w4a16.W4A16GemmKernel(
        **{**GEMM, "trellis_bits": 4},
        trellis_codebook="fitq", mixed_fitq_row_scales=True, tile_order="n64_major",
    )
    assert g_def.__cache_key__ == g_in.__cache_key__
    assert g_n64.__cache_key__ != g_in.__cache_key__
    assert ("fitq_tile_order", "n64_major") in g_n64.__cache_key__
    assert all(
        not (isinstance(item, tuple) and item and item[0] == "fitq_tile_order")
        for item in g_in.__cache_key__
    )

    # W4A16MixedTrellisKernel accepts n64_major, rejects compact_weights / paired_boundary / mismatched tiers,
    # and W4A16MixedTrellis3Kernel / compile_mixed_trellis3 reject n64_major.
    drv_in = w4a16.W4A16FusedMoeKernel(**FUSED, trellis_codebook="fitq", mixed_fitq_row_scales=True)
    t0_in = w4a16.W4A16FusedMoeKernel(**{**FUSED, "num_experts": 4}, trellis_codebook="fitq", mixed_fitq_row_scales=True)
    t1_in = w4a16.W4A16FusedMoeKernel(**{**FUSED, "num_experts": 4, "trellis_bits": 1046}, trellis_codebook="fitq", mixed_fitq_row_scales=True)
    drv_n64 = w4a16.W4A16FusedMoeKernel(**FUSED, trellis_codebook="fitq", mixed_fitq_row_scales=True, tile_order="n64_major")
    t0_n64 = w4a16.W4A16FusedMoeKernel(**{**FUSED, "num_experts": 4}, trellis_codebook="fitq", mixed_fitq_row_scales=True, tile_order="n64_major")
    t1_n64 = w4a16.W4A16FusedMoeKernel(**{**FUSED, "num_experts": 4, "trellis_bits": 1046}, trellis_codebook="fitq", mixed_fitq_row_scales=True, tile_order="n64_major")

    mix_in = mixed_trellis_mod.W4A16MixedTrellisKernel(driver=drv_in, tier0=t0_in, tier1=t1_in)
    mix_n64 = mixed_trellis_mod.W4A16MixedTrellisKernel(driver=drv_n64, tier0=t0_n64, tier1=t1_n64)
    assert not mix_in.fitq_n64_major and mix_n64.fitq_n64_major
    assert mix_in.__cache_key__ != mix_n64.__cache_key__

    with pytest.raises(ValueError, match="disagree on tile_order"):
        mixed_trellis_mod.W4A16MixedTrellisKernel(driver=drv_n64, tier0=t0_n64, tier1=t1_in)
    with pytest.raises(ValueError, match="compact_weights"):
        mixed_trellis_mod.W4A16MixedTrellisKernel(driver=drv_n64, tier0=t0_n64, tier1=t1_n64, compact_weights=True)
    with pytest.raises(ValueError, match="paired_boundary"):
        mixed_trellis_mod.W4A16MixedTrellisKernel(driver=drv_n64, tier0=t0_n64, tier1=t1_n64, paired_boundary="first")
    with pytest.raises(ValueError, match="three-tier"):
        mixed_trellis_mod.W4A16MixedTrellis3Kernel(driver=drv_n64, tier0=t0_n64, tier1=t1_n64, tier2=t0_n64)
    with pytest.raises(ValueError, match="three-tier"):
        mixed_trellis_mod.compile_mixed_trellis3(
            size_m=8, hidden_size=512, intermediate_size=256,
            tier0_num_experts=4, tier1_num_experts=2, tier2_num_experts=2,
            top_k=2, max_m_blocks=8, sms=48, max_shared_mem=101376,
            force_tile_config=(64, 128, 64, 128), tile_order="n64_major",
        )
    # compile_mixed_trellis fails closed on non-FITQ or H/I % 64 != 0 before touching CUDA.
    with pytest.raises(ValueError, match="trellis_codebook='fitq'"):
        mixed_trellis_mod.compile_mixed_trellis(
            size_m=8, hidden_size=512, intermediate_size=256,
            tier0_num_experts=4, tier1_num_experts=4, top_k=2, max_m_blocks=8,
            sms=48, max_shared_mem=101376, force_tile_config=(64, 128, 64, 128),
            trellis_codebook="mul1", tile_order="n64_major",
        )
    with pytest.raises(ValueError, match="divisible by 64"):
        mixed_trellis_mod.compile_mixed_trellis(
            size_m=8, hidden_size=512, intermediate_size=288,
            tier0_num_experts=4, tier1_num_experts=4, top_k=2, max_m_blocks=8,
            sms=48, max_shared_mem=101376, force_tile_config=(64, 128, 64, 128),
            trellis_codebook="fitq", tile_order="n64_major",
        )

    # bind_mixed_trellis rejects mismatched tier vs launch tile_order.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake_launch = SimpleNamespace(
        hidden_size=128, intermediate_size=128, top_k=2, size_m=8,
        tier0_num_experts=1, tier1_num_experts=1,
        activation="silu", trellis_codebook="fitq", tier0_bits=4, tier1_bits=1046,
        tile_order="n64_major", descriptor_bits=9, paired_boundary=None,
        compact_weights=False, broadcast_suh=False, broadcast_svh=False,
        fitq_srow_bytes=2, fitq_ws_a8_fused_reduce=False,
    )
    fake_map = torch.zeros(2, dtype=torch.int32)
    fake_desc = torch.zeros((3, 2), dtype=torch.int32)
    fake_rots = mixed_trellis_mod.MixedTrellisRotations(
        intermediate=torch.ones((2, 384), dtype=torch.float16),
        gate_suh=torch.ones((2, 128), dtype=torch.float16),
        up_suh=torch.ones((2, 128), dtype=torch.float16),
        down_svh=torch.ones((2, 128), dtype=torch.float16),
    )
    with pytest.raises(ValueError, match="uses tile_order 'input_major', expected.*'n64_major'"):
        mixed_trellis_mod.bind_mixed_trellis(
            prep_in, prep_n64, fake_map, fake_desc, fake_rots, fake_launch
        )
    with pytest.raises(ValueError, match="uses tile_order 'n64_major', expected.*'input_major'"):
        mixed_trellis_mod.bind_mixed_trellis(
            prep_in, prep_n64, fake_map, fake_desc, fake_rots,
            SimpleNamespace(**{**vars(fake_launch), "tile_order": "input_major"}),
        )
    with pytest.raises(ValueError, match="fitq2_routed_layout"):
        mixed_trellis_mod.bind_mixed_trellis(
            prep_n64, prep_n64, fake_map, fake_desc, fake_rots,
            SimpleNamespace(**{**vars(fake_launch), "fitq2_routed_layout": "option_c_input_major"}),
        )


def test_fitq2_tile_order_compile_axis_and_bool_agreement():
    """#1053 D9 / Ticket (n): canonical ``option_c_input_major`` / ``option_c_n64_major``
    aliases, ``fitq_n64_major`` boolean agreement (fail closed on conflict), odd-N64-group
    restaging (N=192/320/576/1152/5120), and MixedTrellisCompileResult metadata."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis4 as mt4_mod
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
        FITQ2_ROUTED_LAYOUT_N64_MAJOR,
        FITQ2_TILE_ORDER_INPUT_MAJOR,
        FITQ2_TILE_ORDER_N64_MAJOR,
        fitq2_n64_major_tile_offset,
        fitq2_routed_layout_tag,
        normalize_fitq2_tile_order,
        restage_fitq2_expert_n64_major,
        unstage_fitq2_expert_n64_major,
    )
    from b12x.moe._shared.trellis_codebooks import fitq2_tile_order_is_n64_major
    from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights

    # 1. Alias normalization + boolean axis agreement.
    assert normalize_fitq2_tile_order("option_c_input_major") == FITQ2_TILE_ORDER_INPUT_MAJOR
    assert normalize_fitq2_tile_order("OPTION_C_INPUT_MAJOR") == FITQ2_TILE_ORDER_INPUT_MAJOR
    assert normalize_fitq2_tile_order("option_c_n64_major") == FITQ2_TILE_ORDER_N64_MAJOR
    assert normalize_fitq2_tile_order("OPTION_C_N64_MAJOR") == FITQ2_TILE_ORDER_N64_MAJOR
    assert normalize_fitq2_tile_order(None, fitq_n64_major=False) == FITQ2_TILE_ORDER_INPUT_MAJOR
    assert normalize_fitq2_tile_order(None, fitq_n64_major=True) == FITQ2_TILE_ORDER_N64_MAJOR
    assert normalize_fitq2_tile_order("option_c_input_major", fitq_n64_major=False) == FITQ2_TILE_ORDER_INPUT_MAJOR
    assert normalize_fitq2_tile_order("option_c_n64_major", fitq_n64_major=True) == FITQ2_TILE_ORDER_N64_MAJOR
    assert not fitq2_tile_order_is_n64_major("option_c_input_major")
    assert fitq2_tile_order_is_n64_major("option_c_n64_major")
    assert fitq2_tile_order_is_n64_major(fitq_n64_major=True)
    assert fitq2_routed_layout_tag("fitq", "option_c_input_major") == FITQ2_ROUTED_LAYOUT_INPUT_MAJOR
    assert fitq2_routed_layout_tag("fitq", "option_c_n64_major") == FITQ2_ROUTED_LAYOUT_N64_MAJOR
    assert fitq2_routed_layout_tag("fitq", fitq_n64_major=True) == FITQ2_ROUTED_LAYOUT_N64_MAJOR
    assert fitq2_routed_layout_tag("fitq", fitq_n64_major=False) == FITQ2_ROUTED_LAYOUT_INPUT_MAJOR

    # 2. Disagreements and non-bool fitq_n64_major fail closed everywhere.
    for bad_order, bad_flag in (
        ("input_major", True),
        ("option_c_input_major", True),
        ("n64_major", False),
        ("option_c_n64_major", False),
    ):
        with pytest.raises(ValueError, match="conflicting"):
            normalize_fitq2_tile_order(bad_order, fitq_n64_major=bad_flag)
        with pytest.raises(ValueError, match="conflicting"):
            fitq2_routed_layout_tag("fitq", bad_order, fitq_n64_major=bad_flag)
    for bad_bool in (0, 1, "true", "false"):
        with pytest.raises(ValueError, match="fitq_n64_major"):
            normalize_fitq2_tile_order(None, fitq_n64_major=bad_bool)

    # 3. Propagated fail-closed checks on prepare / Gemm / FusedMoe / MixedTrellis / compile_*.
    w13_ok = torch.zeros((2, 1, 8, 8, 32), dtype=torch.int32)
    w2_ok = torch.zeros((1, 8, 8, 32), dtype=torch.int32)
    with pytest.raises(ValueError, match="conflicting"):
        prepare_trellis256_moe_weights(
            w13=w13_ok, w2=w2_ok, hidden_size=128, intermediate_size=128, num_experts=1,
            activation="silu", fc1_tile_n=128, fc2_tile_n=128, w13_layout="trellis_t256_proj",
            trellis_bits=4, codebook="fitq", tile_order="option_c_input_major", fitq_n64_major=True,
        )
    with pytest.raises(ValueError, match="conflicting"):
        w4a16.W4A16GemmKernel(
            **{**GEMM, "trellis_bits": 4}, trellis_codebook="fitq", mixed_fitq_row_scales=True,
            tile_order="option_c_n64_major", fitq_n64_major=False,
        )
    with pytest.raises(ValueError, match="conflicting"):
        w4a16.W4A16FusedMoeKernel(
            **FUSED, trellis_codebook="fitq", mixed_fitq_row_scales=True,
            tile_order="option_c_input_major", fitq_n64_major=True,
        )
    drv_n64 = w4a16.W4A16FusedMoeKernel(
        **FUSED, trellis_codebook="fitq", mixed_fitq_row_scales=True, tile_order="option_c_n64_major",
    )
    t0_n64 = w4a16.W4A16FusedMoeKernel(
        **{**FUSED, "num_experts": 4}, trellis_codebook="fitq", mixed_fitq_row_scales=True, fitq_n64_major=True,
    )
    t1_n64 = w4a16.W4A16FusedMoeKernel(
        **{**FUSED, "num_experts": 4, "trellis_bits": 1046},
        trellis_codebook="fitq", mixed_fitq_row_scales=True, tile_order="option_c_n64_major", fitq_n64_major=True,
    )
    mix_ok = mixed_trellis_mod.W4A16MixedTrellisKernel(
        driver=drv_n64, tier0=t0_n64, tier1=t1_n64, tile_order="option_c_n64_major", fitq_n64_major=True,
    )
    assert mix_ok.tile_order == FITQ2_TILE_ORDER_N64_MAJOR
    assert mix_ok.fitq_n64_major is True
    assert mix_ok.fitq2_routed_layout == FITQ2_ROUTED_LAYOUT_N64_MAJOR
    with pytest.raises(ValueError, match="disagrees with driver tile_order"):
        mixed_trellis_mod.W4A16MixedTrellisKernel(
            driver=drv_n64, tier0=t0_n64, tier1=t1_n64, tile_order="option_c_input_major",
        )
    for kw in (
        dict(tile_order="option_c_input_major", fitq_n64_major=True),
        dict(tile_order="option_c_n64_major", fitq_n64_major=False),
        dict(activations="a8", a8_decode=True, tile_order="option_c_input_major", fitq_n64_major=True),
    ):
        with pytest.raises(ValueError, match="conflicting"):
            mixed_trellis_mod.compile_mixed_trellis(
                size_m=8, hidden_size=512, intermediate_size=256,
                tier0_num_experts=4, tier1_num_experts=4, top_k=2, max_m_blocks=8,
                sms=48, max_shared_mem=101376, force_tile_config=(64, 128, 64, 128),
                tier0_bits=20050, tier1_bits=2020, trellis_codebook="fitq", **kw,
            )
    with pytest.raises(ValueError, match="three-tier"):
        mixed_trellis_mod.compile_mixed_trellis3(
            size_m=8, hidden_size=512, intermediate_size=256,
            tier0_num_experts=4, tier1_num_experts=2, tier2_num_experts=2,
            top_k=2, max_m_blocks=8, sms=48, max_shared_mem=101376,
            force_tile_config=(64, 128, 64, 128), fitq_n64_major=True,
        )
    with pytest.raises(ValueError, match="four-tier"):
        mt4_mod.compile_mixed_trellis4(
            size_m=8, hidden_size=512, intermediate_size=256,
            tier0_num_experts=2, tier1_num_experts=2, tier2_num_experts=2, tier3_num_experts=2,
            top_k=2, max_m_blocks=8, sms=48, max_shared_mem=101376,
            force_tile_config=(64, 128, 64, 128), tile_order="option_c_n64_major",
        )

    # 4. MixedTrellisCompileResult accepts option_c_* aliases cleanly.
    res_alias = mixed_trellis_mod.MixedTrellisCompileResult(
        compiled=None, topk_sum=None, trellis_lut=None,
        size_m=8, hidden_size=512, intermediate_size=256, top_k=2,
        tier0_num_experts=4, tier1_num_experts=4, tier0_bits=20050, tier1_bits=2020,
        trellis_codebook="fitq", tile_order="option_c_n64_major",
        fc1_tile_k=64, fc1_tile_n=128, fc2_tile_k=64, fc2_tile_n=128,
        moe_block_size=8, fc2_moe_block_size=8, fc2_schedule_route_block_factor=1,
        max_m_blocks=8, blocks_per_sm=1, sms=48, shared_memory_bytes=65536,
        rotation_input_dtype="bf16", route_ids_dtype=torch.int32,
        direct_topk_routes=False, broadcast_suh=False, broadcast_svh=False,
    )
    assert res_alias.tile_order == FITQ2_TILE_ORDER_N64_MAJOR
    assert res_alias.fitq2_routed_layout == FITQ2_ROUTED_LAYOUT_N64_MAJOR

    # 5. Odd-N64-group (N = 64*(2m+1): 192, 320, 576) and non-pow2 (1152, 5120) restage/unstage + offset identity.
    for n, k, tw in ((192, 64, 14), (320, 48, 20), (576, 32, 24), (1152, 32, 32), (5120, 16, 48)):
        k_tiles, n_tiles, tile_bytes = k // 16, n // 16, tw * 4
        raw = torch.arange(k_tiles * n_tiles * tw, dtype=torch.int32).reshape(k_tiles, n_tiles, tw)
        staged = restage_fitq2_expert_n64_major(raw)
        assert staged.shape == (n_tiles // 4, k_tiles, 4, tw)
        assert torch.equal(unstage_fitq2_expert_n64_major(staged), raw)
        flat = staged.reshape(-1)
        for kt in (0, k_tiles - 1):
            for nt in (0, 3, 4, n_tiles - 5, n_tiles - 1):
                if 0 <= nt < n_tiles:
                    off_u32 = fitq2_n64_major_tile_offset(kt, nt, k_tiles, n_tiles, tile_bytes) // 4
                    assert torch.equal(flat[off_u32 : off_u32 + tw], raw[kt, nt])
