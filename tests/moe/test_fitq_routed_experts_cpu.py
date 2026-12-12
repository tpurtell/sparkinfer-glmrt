"""MC-FITQ reaches the W4A16 kernels only through the mixed Trellis driver (CPU guards).

The mixed driver binds each FITQ tier's per-column FP16 fitq_srow tables to the
global-scale slots. The direct fused APIs keep the scalar per-expert global
scale, so their compile, run and launch paths must refuse FITQ outright.
"""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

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
    gemm = w4a16.W4A16GemmKernel(**GEMM, trellis_codebook="fitq", mixed_fitq_row_scales=True)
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
                    b_eff = FITQ_WS_A8_CODE_MAX_MAG[6] * b_w2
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
        tier1_bits=6,
        down_svh=svh,
        hidden_size=hidden,
        broadcast_svh=False,
        descriptor_map=desc,
        descriptor_bits=9,
        total_experts=4,
    )
    assert math.isclose(b_w2, 25.0, rel_tol=1e-4)  # max(100*0.25, 0.5*40) = 25, NOT 100*40 = 4000!
    assert math.isclose(b_eff, FITQ_WS_A8_CODE_MAX_MAG[6] * 25.0, rel_tol=1e-4)

    # broadcast_svh=True uses svh row 0.
    svh_bcast = torch.full((1, hidden), 2.0, dtype=torch.float16)
    b_w2_b, _ = compute_fitq_w2_scale_bound(
        tier0_w2_srow=srow0,
        tier1_w2_srow=srow1,
        tier0_bits=4,
        tier1_bits=6,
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
        tier1_bits=6,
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
                tier1_bits=6,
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
                tier1_bits=6,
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
@pytest.mark.parametrize("packed", [False, True])
def test_fitq_segment_arena_capacity_and_ownership(prerotate, broadcast, shared, packed):
    """Live activation bytes, fixed route/accumulator extents, no alias of external tables."""
    dev = torch.device("cpu")
    launch = SimpleNamespace(
        size_m=256, hidden_size=512, intermediate_size=256, top_k=2, moe_block_size=64,
        max_m_blocks=16, workspace_sms=48, blocks_per_sm=1, broadcast_suh=broadcast,
        row_addresses=True, warp_specialized=True, ws_prerotate=False,
        fitq_ws_a8_fused_reduce=True, fitq_ws_a8_shared_rotation=shared, fitq_ws_a8_prerotate=prerotate,
        fitq_ws_a8_packed_act=packed,
        fitq_ws_a8_workspace_words=65536, fitq_ws_a8_tok_exp_off=250880,
        fitq_ws_a8_accum_bits=32, fitq_ws_a8_abi_version=7, topk_sum=SimpleNamespace(route_num_experts=4))
    binding = SimpleNamespace(device=dev, launch=launch, fitq_ws_a8_certified=True,
                              w2_fitq_scale_bound=1.0, fitq_ws_a8_accum_shift=6)
    for rows in (1, 77, 256):
        regions = mixed_trellis_mod.mixed_trellis_segment_scratch_regions(launch, rows=rows, sms=48)
        act_rows = min(rows * 2, (rows * 2 + 4 * 63) // 64) * 64 if packed else rows * 2
        assert regions["activated"] == act_rows * 272
        assert regions["workspace"] == 65536 * 4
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
        if packed:
            short = replace(buffers, activated=buffers.activated[:-1])
            with pytest.raises(ValueError, match="buffer.activated"):
                _validate_fitq_ws_a8_runtime_contract(x, weights, ids, binding, short)
        with pytest.raises(ValueError, match="row bounds"):
            _validate_fitq_ws_a8_runtime_contract(torch.empty(rows + 1), weights, ids, binding, buffers)

@pytest.mark.parametrize("experts,top_k,a8_limit", [(64, 4, 1), (256, 8, 2), (288, 8, 2)])
def test_fitq_spark_wave_limit(experts, top_k, a8_limit):
    from b12x.moe._shared.kernels.w4a16.host import fitq_spark_prefill_wave_units

    for activations, expected in (("a8", a8_limit), ("a16", 2)):
        assert fitq_spark_prefill_wave_units(
            activations=activations, num_experts=experts, top_k=top_k
        ) == expected
