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


@pytest.mark.parametrize("bits", [2, 3])
def test_fitq_syav_tiers_flag_the_zero_point_and_their_unit(bits):
    """K2/K3 FITQ tiers are SyAv (q - 128 plus the zero point, row factor srow * unit);
    K4/K6 stay split-trellis (2q - 2c, srow * unit / 2)."""
    from b12x.gemm.trellis_linear._fitq import FITQ_OUTPUT_UNIT_BITS, FITQ_T4

    unit = {2: 0x3C99E99B, 3: 0x3CAB35F1}[bits]
    fused = w4a16.W4A16FusedMoeKernel(**{**FUSED, "trellis_bits": bits}, trellis_codebook="fitq",
                                      mixed_fitq_row_scales=True)
    assert fused.fc1.fitq_syav and fused.fc2.fitq_syav
    assert fused.fc1.fitq_output_unit == struct.unpack("<f", struct.pack("<I", unit))[0]
    split = w4a16.W4A16FusedMoeKernel(**FUSED, trellis_codebook="fitq", mixed_fitq_row_scales=True)
    assert not split.fc1.fitq_syav
    assert split.fc1.fitq_output_unit == struct.unpack("<f", struct.pack("<I", FITQ_OUTPUT_UNIT_BITS[FITQ_T4]))[0]


_SYAV_MIXED = dict(size_m=256, hidden_size=512, intermediate_size=256, tier0_num_experts=2,
                   tier1_num_experts=2, top_k=2, max_m_blocks=16, sms=48, max_shared_mem=101376,
                   force_tile_config=(64, 128, 64, 128), tier0_bits=2, tier1_bits=3,
                   trellis_codebook="fitq", moe_block_size=64)


@pytest.mark.parametrize(("option", "match"), [
    ({"activations": "a8"}, "A8 requires the warp-specialized"),
    ({"warp_specialized": True, "activations": "a8", "a8_schedule": "retrofit"}, "SyAv"),
    # A SyAv tier beside a split-trellis tier has no fused A8 schedule (and no retrofit).
    ({"warp_specialized": True, "activations": "a8", "tier1_bits": 4}, "both SyAv"),
    ({"warp_specialized": True, "activations": "a8", "ws_input_stages": 2}, "ws_input_stages"),
])
def test_fitq_syav_int8_prefill_runs_on_the_fused_ws_a8_schedule_only(option, match):
    with pytest.raises(ValueError, match=match):
        mixed_trellis_mod.compile_mixed_trellis(**{**_SYAV_MIXED, **option})


def test_fitq_syav_ws_a8_eligibility_and_code_bound():
    """SyAv tiers are fused-A8 eligible as a pair; the scale bound covers
    |q - 128| <= 128 plus the zero point 421/256 under the row factor srow * unit."""
    for cc in ((12, 0), (12, 1)):
        ok, reason = fitq_ws_a8_fused_eligibility(
            trellis_codebook="fitq", activations="a8", warp_specialized=True, hidden_size=2048,
            intermediate_size=512, tier0_bits=2, tier1_bits=3, capability=cc)
        assert ok, reason
        for bits in ((2, 4), (3, 6), (4, 3)):
            ok, reason = fitq_ws_a8_fused_eligibility(
                trellis_codebook="fitq", activations="a8", warp_specialized=True, hidden_size=2048,
                intermediate_size=512, tier0_bits=bits[0], tier1_bits=bits[1], capability=cc)
            assert not ok and "both SyAv" in reason
    for bits, unit in ((2, 0x3C99E99B), (3, 0x3CAB35F1)):
        unit_f = struct.unpack("<f", struct.pack("<I", unit))[0]
        assert FITQ_WS_A8_CODE_MAX_MAG[bits] == (128.0 + 421.0 / 256.0) * unit_f
        # An upper bound of the largest centred code |255 - 32347/256| = 32933/256.
        assert FITQ_WS_A8_CODE_MAX_MAG[bits] >= (32933.0 / 256.0) * unit_f
    srow = torch.full((2 * 512,), 2.0, dtype=torch.float16)
    svh = torch.full((4, 512), 0.5, dtype=torch.float16)
    b_w2, b_eff = compute_fitq_w2_scale_bound(
        tier0_w2_srow=srow, tier1_w2_srow=srow, tier0_bits=2, tier1_bits=3, down_svh=svh,
        hidden_size=512, broadcast_svh=False)
    assert b_w2 == 1.0 and b_eff == FITQ_WS_A8_CODE_MAX_MAG[3]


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


def _aot_dispatcher(monkeypatch):
    """CPU-only AOT dispatch of compile_mixed_trellis: returns ``(_dispatch, mt, sm90_target)``, where
    ``_dispatch(target, **overrides)`` compiles a Qwen4-width FITQ tier pair for ``target`` (default SyAv
    [2, 3]) and returns the one selected kernel object and its top-k sum ``(kind, kwargs)``."""
    from dataclasses import replace

    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import (
        fitq_syav_topk_sum,
        fitq_syav_ws_a16,
        fitq_ws_a8,
        fitq_ws_a8_syav_sm120,
        fitq_ws_a8_syav_sm121,
        mixed_trellis as mt,
        mixed_trellis_syav_decode_sm120,
        mixed_trellis_syav_decode_sm121,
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

    def _fake_syav_topk(**kw):
        selected_topk.append(("syav_sm121", kw))
        return object()

    def _fake_a8_topk(**kw):
        selected_topk.append(("fitq_ws_a8", kw))
        return object()

    monkeypatch.setattr(mt, "_CACHE", {})
    monkeypatch.setattr(mt, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mt, "compile_w4a16_topk_sum", _fake_w4a16_topk)
    monkeypatch.setattr(fitq_syav_topk_sum, "compile_fitq_syav_topk_sum", _fake_syav_topk)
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
            tier0_bits=2,
            tier1_bits=3,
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


def test_fitq_syav_cpu_aot_target_kernel_selection(monkeypatch):
    """CPU-only AOT dispatch test covering SM120, SM121, and non-SM12x SyAv selection."""
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import (
        fitq_syav_ws_a16,
        fitq_ws_a8,
        fitq_ws_a8_syav_sm120,
        fitq_ws_a8_syav_sm121,
        mixed_trellis_syav_decode_sm120,
        mixed_trellis_syav_decode_sm121,
        mixed_trellis_ws,
    )

    _dispatch, mt, sm90_target = _aot_dispatcher(monkeypatch)

    # 1. Decode (k64 & k128): SM120 vs SM121 vs SM90 fallback
    k_120_dec, ts_120_dec = _dispatch(aot_target.TARGETS["sm120"], size_m=80)
    assert type(k_120_dec) is mixed_trellis_syav_decode_sm120.W4A16MixedTrellisSM120SyAvDecode
    assert ts_120_dec[0] == "w4a16"

    k_120_k128, _ = _dispatch(
        aot_target.TARGETS["sm120"], size_m=32, force_tile_config=(128, 128, 128, 128)
    )
    assert type(k_120_k128) is mixed_trellis_syav_decode_sm120.W4A16MixedTrellisSM120SyAvDecode

    k_121_dec, ts_121_dec = _dispatch(aot_target.TARGETS["sm121"], size_m=80)
    assert type(k_121_dec) is mixed_trellis_syav_decode_sm121.W4A16MixedTrellisSyAvDecode
    assert ts_121_dec[0] == "syav_sm121" and ts_121_dec[1]["in_kernel_finalize"] is False

    k_121_k128, ts_121_k128 = _dispatch(
        aot_target.TARGETS["sm121"], size_m=32, force_tile_config=(128, 128, 128, 128)
    )
    assert type(k_121_k128) is mt.W4A16MixedTrellisKernel
    assert ts_121_k128[0] == "syav_sm121"

    k_90_dec, ts_90_dec = _dispatch(sm90_target, size_m=32)
    assert type(k_90_dec) is mt.W4A16MixedTrellisKernel
    assert ts_90_dec[0] == "w4a16"

    # 2. WS A16: SM120 W4A16MixedTrellisWSKernel vs SM121 W4A16MixedTrellisSyAvWSKernel
    k_120_wsa16, ts_120_wsa16 = _dispatch(
        aot_target.TARGETS["sm120"],
        size_m=1024,
        moe_block_size=64,
        warp_specialized=True,
        ws_dynamic_tiles=True,
        activations="a16",
    )
    assert type(k_120_wsa16) is mixed_trellis_ws.W4A16MixedTrellisWSKernel
    assert k_120_wsa16.ws_syav_prod_zp is True and k_120_wsa16.ws_syav_zsmem is False
    assert ts_120_wsa16[0] == "w4a16"

    k_121_wsa16, ts_121_wsa16 = _dispatch(
        aot_target.TARGETS["sm121"],
        size_m=1024,
        moe_block_size=64,
        warp_specialized=True,
        ws_dynamic_tiles=True,
        activations="a16",
    )
    assert type(k_121_wsa16) is fitq_syav_ws_a16.W4A16MixedTrellisSyAvWSKernel
    assert k_121_wsa16.ws_syav_zsmem is True and k_121_wsa16.ws_syav_prod_zp is False
    assert ts_121_wsa16[0] == "syav_sm121" and ts_121_wsa16[1]["in_kernel_finalize"] is True

    # SM121 SyAv WS A16 fallback outside W4A16MixedTrellisSyAvWSKernel coverage (top_k > 16)
    # must NOT enter SM120's prod_zp path.
    k_121_wsa16_fb, ts_121_wsa16_fb = _dispatch(
        aot_target.TARGETS["sm121"],
        size_m=256,
        top_k=32,
        moe_block_size=64,
        warp_specialized=True,
        ws_dynamic_tiles=True,
        activations="a16",
    )
    assert type(k_121_wsa16_fb) is mixed_trellis_ws.W4A16MixedTrellisWSKernel
    assert k_121_wsa16_fb.ws_syav_prod_zp is False and k_121_wsa16_fb.ws_syav_zsmem is False
    assert ts_121_wsa16_fb[0] == "w4a16"

    # 3. WS A8: SM120 vs SM121 vs non-SyAv (4, 6)
    k_120_a8, ts_120_a8 = _dispatch(
        aot_target.TARGETS["sm120"],
        size_m=1024,
        moe_block_size=64,
        warp_specialized=True,
        ws_dynamic_tiles=True,
        activations="a8",
    )
    assert type(k_120_a8) is fitq_ws_a8_syav_sm120.FitqMixedTrellisSM120SyAvWSA8Kernel
    assert ts_120_a8[0] == "fitq_ws_a8"

    k_121_a8, ts_121_a8 = _dispatch(
        aot_target.TARGETS["sm121"],
        size_m=1024,
        moe_block_size=64,
        warp_specialized=True,
        ws_dynamic_tiles=True,
        activations="a8",
    )
    assert type(k_121_a8) is fitq_ws_a8_syav_sm121.FitqMixedTrellisSyAvWSA8Kernel
    assert ts_121_a8[0] == "fitq_ws_a8"

    k_121_nonsyav_a8, _ = _dispatch(
        aot_target.TARGETS["sm121"],
        size_m=1024,
        moe_block_size=64,
        tier0_bits=4,
        tier1_bits=6,
        warp_specialized=True,
        ws_dynamic_tiles=True,
        activations="a8",
    )
    assert type(k_121_nonsyav_a8) is fitq_ws_a8.FitqMixedTrellisWSA8Kernel





_T2P5_DECODE = ((1, 8, (64, 256, 64, 256)), (8, 8, (64, 256, 64, 256)), (32, 8, (64, 256, 64, 256)),
                (80, 8, (64, 256, 64, 256)), (16, 8, (128, 128, 128, 128)))
_T2P5_PREFILL = ((256, 8, (64, 256, 64, 256)), (1024, 64, (64, 256, 64, 256)), (4096, 64, (64, 256, 64, 256)))


@pytest.mark.parametrize("bits", [(25, 3), (3, 25)])
def test_fitq_t2p5_dispatch_falls_back_to_the_cooperative_kernel(monkeypatch, bits):
    """A tier set with t2p5 (key 25) compiles the cooperative mixed Trellis kernel and the plain top-k sum at
    decode and prefill row counts on SM120 and SM121: the specialized SyAv decode kernels, the SM121 SyAv top-k
    sum, WS A16 and A8 are t2/t3 code. [2, 3] still selects them (the same shapes)."""
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import (
        mixed_trellis_syav_decode_sm120,
        mixed_trellis_syav_decode_sm121,
    )

    _dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    for name in ("sm120", "sm121"):
        target = aot_target.TARGETS[name]
        for size_m, block, tiles in _T2P5_DECODE + _T2P5_PREFILL:
            kernel, topk = _dispatch(target, size_m=size_m, moe_block_size=block, force_tile_config=tiles,
                                     tier0_bits=bits[0], tier1_bits=bits[1])
            assert type(kernel) is mt.W4A16MixedTrellisKernel, (name, size_m, type(kernel))
            assert topk[0] == "w4a16", (name, size_m, topk[0])
            assert {kernel.tier0.trellis_bits, kernel.tier1.trellis_bits} == {25, 3}
            assert kernel.tier0.fc1.fitq_syav and kernel.tier1.fc2.fitq_syav
        specialized = (mixed_trellis_syav_decode_sm120.W4A16MixedTrellisSM120SyAvDecode
                       if name == "sm120" else mixed_trellis_syav_decode_sm121.W4A16MixedTrellisSyAvDecode)
        kernel, _ = _dispatch(target, size_m=8, moe_block_size=8, tier0_bits=2, tier1_bits=3)
        assert type(kernel) is specialized


@pytest.mark.parametrize(("option", "match"), [
    ({"warp_specialized": True, "ws_dynamic_tiles": True}, "cooperative mixed Trellis kernel only"),
    ({"warp_specialized": True, "activations": "a8"}, "no INT8"),
    ({"activations": "a8"}, "A8 requires the warp-specialized"),
])
def test_fitq_t2p5_refuses_ws_and_a8(option, match):
    """t2p5 has no warp-specialized or INT8 kernel."""
    kw = {**_SYAV_MIXED, "size_m": 1024, "max_m_blocks": 64, "tier0_bits": 25, **option}
    with pytest.raises(ValueError, match=match):
        mixed_trellis_mod.compile_mixed_trellis(**kw)


def test_fitq_t2p5_tables_and_tile_geometry():
    """One tile width everywhere: key 25 is fitq_t2p5 with 20 words (80 bytes) per tile, kS 10 and its unit;
    the codebook tables, the oracle and the GEMM's B staging agree, and integer keys keep 8 * K words."""
    from b12x.gemm.trellis_linear import _fitq
    from b12x.moe._shared import trellis_codebooks as tc
    from tests._reference import fitq_trellis as ref

    assert _fitq.FITQ_T2P5 == "fitq_t2p5" == tc.FITQ_CODES[tc.FITQ_T2P5_BITS] and tc.FITQ_T2P5_BITS == 25
    assert tc.FITQ_SYAV_WIDTHS == {2, 25, 3}
    tc.validate_codebook_bits(tc.FITQ, 25)
    tc.validate_codebook_bits(tc.MUL1, 25)
    for codebook in ("mcg", "sqg_e4m3"):
        with pytest.raises(ValueError):
            tc.validate_codebook_bits(codebook, 25)
    for key, code in tc.FITQ_CODES.items():
        assert tc.trellis_tile_bytes(key) == _fitq.fitq_tile_bytes(code) == 4 * ref.TILE_WORDS[code]
        if code in _fitq.FITQ_Q_SPECS:
            # Q codes (#752): the unit is data of the bound tier, no kernel constant.
            assert code not in _fitq.FITQ_OUTPUT_UNIT_BITS
            continue
        # Half units go with ``2q - 2*centre`` fragments; SyAv and fitq_q4k6 (centre 120) keep the unit.
        assert _fitq.FITQ_OUTPUT_UNIT_BITS[code] == (ref.UNIT_BITS[code] if code in (*ref.SYAV_KS, "fitq_q4k6")
                                                     else ref.UNIT_BITS[code] - (1 << 23))
    assert _fitq.FITQ_SYAV_KS == ref.SYAV_KS
    assert {key: tc.trellis_tile_u32(key) for key in (2, 3, 4, 5, 6, 25)} == {
        2: 16, 3: 24, 4: 32, 5: 40, 6: 48, 25: 20}
    assert _fitq.fitq_payload_bytes(2048, 512, "fitq_t2p5") == 2048 * 512 * 5 // 16 + 2 * 512
    assert _fitq.fitq_payload_bytes(2048, 512, "fitq_t3") == 2048 * 512 * 3 // 8 + 2 * 512
    for bad_in, bad_out in ((15, 32), (32, 24), (0, 32), (32, 0), (-16, 32), (32, -16)):
        with pytest.raises(ValueError, match="positive multiples of 16"):
            _fitq.fitq_payload_bytes(bad_in, bad_out, "fitq_t2p5")
    fused = w4a16.W4A16FusedMoeKernel(**{**FUSED, "trellis_bits": 25}, trellis_codebook="fitq",
                                      mixed_fitq_row_scales=True)
    three = w4a16.W4A16FusedMoeKernel(**{**FUSED, "trellis_bits": 3}, trellis_codebook="fitq",
                                      mixed_fitq_row_scales=True)
    for gemm, ref_gemm in ((fused.fc1, three.fc1), (fused.fc2, three.fc2)):
        assert gemm.fitq_syav and gemm.trellis_tile_u32 == 20 and gemm.b_unit_bytes == 10
        assert gemm.fitq_output_unit == struct.unpack("<f", struct.pack("<I", 0x3CA84241))[0]
        assert gemm.b_sh_stage_bytes * 12 == ref_gemm.b_sh_stage_bytes * 10 and gemm.b_sh_stage_bytes % 16 == 0
        assert gemm.l2_prefetch_row_bytes == gemm.cta_n_blocks * 80
        assert gemm.blocks_per_sm == ref_gemm.blocks_per_sm and gemm.shared_words <= ref_gemm.shared_words
    assert fused.trellis_tile_u32 == 20
    with pytest.raises(ValueError, match="got 25"):
        w4a16.W4A16FusedMoeKernel(**{**FUSED, "trellis_bits": 25}, trellis_codebook="mcg")


def test_fitq_q4k6_is_the_k6_tile_with_its_own_decode(monkeypatch):
    """Key 1046 stores and plans as fitq_t6 (K = 6, 48-word tiles, the same kernel classes and schedules), but
    every tier kernel carries its code, unit and bound, and its cache keys differ from fitq_t6's."""
    from b12x._lib import aot_target
    from b12x.gemm.trellis_linear import _fitq
    from b12x.moe._shared import trellis_codebooks as tc
    from tests._reference import fitq_trellis as ref

    assert tc.FITQ_CODES[1046] == "fitq_q4k6" == ref.q4k6_golden()["code"]
    assert tc.trellis_tile_u32(1046) == tc.trellis_tile_u32(6) == 48
    assert _fitq.fitq_tile_bytes("fitq_q4k6") == _fitq.fitq_tile_bytes("fitq_t6") == 192
    for codebook in ("mcg", "mul1"):
        with pytest.raises(ValueError):
            tc.validate_codebook_bits(codebook, 1046)
    unit = struct.unpack("<f", struct.pack("<I", ref.UNIT_BITS["fitq_q4k6"]))[0]
    t6, new = (w4a16.W4A16FusedMoeKernel(**{**FUSED, "trellis_bits": key}, trellis_codebook="fitq",
                                         mixed_fitq_row_scales=True) for key in (6, 1046))
    for a, b in ((t6.fc1, new.fc1), (t6.fc2, new.fc2)):
        assert (a.fitq_code, b.fitq_code) == ("fitq_t6", "fitq_q4k6") and b.fitq_output_unit == unit
        assert a.trellis_bits == b.trellis_bits == 6 and a.b_sh_stage_bytes == b.b_sh_stage_bytes
        assert not (b.fitq_q or b.fitq_syav) and a.__cache_key__ != b.__cache_key__
    # max |q - 120| * unit, under the row factor srow * unit.
    assert FITQ_WS_A8_CODE_MAX_MAG[1046] == 120 * unit
    _dispatch, _, _ = _aot_dispatcher(monkeypatch)
    prefill = dict(size_m=1024, moe_block_size=64, warp_specialized=True, ws_dynamic_tiles=True)
    for name in ("sm120", "sm121"):
        for option in (dict(size_m=1), dict(size_m=80), dict(prefill, activations="a16"), dict(prefill, activations="a8"),
                       dict(prefill, activations="a8", a8_schedule="retrofit")):
            (old, old_topk), (kernel, topk) = (
                _dispatch(aot_target.TARGETS[name], tier0_bits=4, tier1_bits=key, **option) for key in (6, 1046))
            assert type(kernel) is type(old) and topk[0] == old_topk[0], (name, option)
            assert kernel.shared_words == old.shared_words and kernel.__cache_key__ != old.__cache_key__
            assert [kernel.fitq_code_of(b) for b in (4, 6)] == ["fitq_t4", "fitq_q4k6"]
            if option.get("activations") == "a8":
                # Only fitq_t6's INT8 fragments (q - 112) need the recentering row bias.
                flag = "ws_fitq_a8_t6" if "a8_schedule" in option else "ws_has_t6"
                assert getattr(old, flag) and not getattr(kernel, flag)
        with pytest.raises(ValueError, match="differ in bits per weight"):
            _dispatch(aot_target.TARGETS[name], tier0_bits=6, tier1_bits=1046)


Q_CODES = {2020: ("fitq_fq2", 45), 2030: ("fitq_fq3", 38),
           1022: ("fitq_q2k2", 30), 1023: ("fitq_q2k3", 36), 1032: ("fitq_q3k2", 45), 1033: ("fitq_q3k3", 53)}


def test_fitq_q_tables_and_tile_geometry():
    """The Q codes are keyed by their marker 1000 + 10v + K: K = 2 tiles are 16 words, K = 3 tiles 24, with
    their centres; the unit is data of the bound tier, never a kernel constant. The GEMM stages them at the
    t2 / t3 width."""
    from b12x.gemm.trellis_linear import _fitq
    from b12x.moe._shared import trellis_codebooks as tc
    from tests._reference import fitq_trellis as ref

    assert tc.FITQ_Q_WIDTHS == {
        **{key: code for key, (code, _) in Q_CODES.items()},
        10325: "fitq_q3k2p5", 10235: "fitq_q2k3p5", 10345: "fitq_q3k4p5", 1035: "fitq_q3k5",
    }
    for key, (code, qmax) in Q_CODES.items():
        k = ref.BITS[code]
        assert tc.FITQ_CODES[key] == code and _fitq.is_fitq_q(code) and not _fitq.is_fitq_syav(code)
        assert tc.trellis_tile_u32(key) == 8 * k and tc.trellis_tile_bytes(key) == _fitq.fitq_tile_bytes(code) == 32 * k
        assert _fitq.FITQ_Q_SPECS[code][0] == key and _fitq.FITQ_Q_SPECS[code][2] == k
        assert _fitq.FITQ_Q_SPECS[code][4] == 2 * ref.CENTRE[code] == qmax
        assert code not in _fitq.FITQ_OUTPUT_UNIT_BITS
        tc.validate_codebook_bits(tc.FITQ, key)
        gemm = w4a16.W4A16FusedMoeKernel(**{**FUSED, "trellis_bits": key}, trellis_codebook="fitq",
                                         mixed_fitq_row_scales=True).fc1
        assert gemm.fitq_q and gemm.fitq_code == code and not gemm.fitq_syav and gemm.fitq_output_unit is None
        assert gemm.trellis_tile_u32 == 8 * k
    for codebook in ("mcg", "mul1"):
        with pytest.raises(ValueError):
            tc.validate_codebook_bits(codebook, 1032)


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
    _, q3, delta = (ref.Q_CODES | ref.FQ_CODES)[code]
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


def test_fitq_t2p5_tier_storage_is_sized_by_its_tile_width():
    """Tier storage validation sizes a t2p5 tier by 20 words per tile and refuses a t3-sized payload."""
    hidden, inter, experts = 256, 128, 2
    tiles = (hidden // 16) * (inter // 16)

    def tier(words_per_tile):
        return SimpleNamespace(
            w13=torch.zeros(2 * experts * tiles * words_per_tile, dtype=torch.int32),
            w2=torch.zeros(experts * tiles * words_per_tile, dtype=torch.int32),
            w13_scale=torch.zeros(4, dtype=torch.uint8), w2_scale=torch.zeros(4, dtype=torch.uint8),
            w13_global_scale=torch.ones(2 * experts * inter, dtype=torch.float16),
            w2_global_scale=torch.ones(experts * hidden, dtype=torch.float16))

    check = dict(name="tier0", expected_experts=experts, bits=25, hidden_size=hidden, intermediate_size=inter,
                 device=torch.device("cpu"), fitq=True)
    mixed_trellis_mod._validate_mixed_trellis_tier_storage(tier=tier(20), **check)
    with pytest.raises(ValueError, match="w2 must be"):
        mixed_trellis_mod._validate_mixed_trellis_tier_storage(tier=tier(24), **{**check, "expected_experts": 1})
    with pytest.raises(ValueError, match="projection planes"):
        mixed_trellis_mod._validate_mixed_trellis_tier_storage(
            tier=SimpleNamespace(**{**vars(tier(20)), "w13": torch.zeros(2 * experts * tiles * 24,
                                                                         dtype=torch.int32)}), **check)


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
                force_tile_config=(64, 256, 64, 256), tier0_bits=4, tier1_bits=6,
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


@pytest.mark.parametrize("bits", [(1022, 1023), (1032, 1033), (1033, 1022), (1032, 1032)])
def test_fitq_q_ws_a8_kernel_selection_and_unknown_codes(monkeypatch, bits):
    """Q codes share t2/t3's tile widths: each tier's INT8 K loop is named by its code, on the general
    kernel for SM121 and for one shared input row, and a code the loops do not decode is refused
    instead of decoding as t2/t3."""
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8, fitq_ws_a8_syav_sm120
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
            (sm120, {}, fitq_ws_a8_syav_sm120.FitqMixedTrellisSM120SyAvWSA8Kernel)):
        built, _ = _dispatch(target, **a8, **q, **rotation)
        assert type(built) is kernel
        assert built.ws_codes == tuple(FITQ_CODES[key] for key in bits)
        assert built.ws_shared_rot is bool(rotation) and not built.ws_needs_row_sum
    for tiers in ((2, 3), (4, 6)):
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

    assert fitq_ws_a8_code("fitq_t3", 3) == "fitq_t3" and fitq_ws_a8_code("fitq_q3k3", 3) == "fitq_q3k3"
    for code, bits in (("fitq_q4k3", 3), ("fitq_t2p5", 25), ("fitq_q3k2", 3), (None, 2)):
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
        bits: tuple[int, int] = (4, 6),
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
        q4_k23 = plan(inter=512, experts=256, topk=8, bits=(2, 3), capacity=4096, broadcast_suh=bcast)
        assert (q4_k23.ws_m128_fc1, q4_k23.ws_m128_fc2) == (False, False)
        q4_k46 = plan(inter=512, experts=256, topk=8, bits=(4, 6), capacity=4096, broadcast_suh=bcast)
        assert (q4_k46.ws_m128_fc1, q4_k46.ws_m128_fc2) == (True, True)
        for bits in ((2, 3), (4, 6)):
            q4_1k = plan(inter=512, experts=256, topk=8, bits=bits, capacity=1024, broadcast_suh=bcast)
            assert (q4_1k.ws_m128_fc1, q4_1k.ws_m128_fc2) == (False, False)

        # SM120 GLM Flash (H=2048, I=1536, E=64, K=4): avg_routes=256 at m=4096, 64 at m=1024.
        for bits in ((2, 3), (4, 6)):
            gm_4k = plan(inter=1536, experts=64, topk=4, bits=bits, capacity=4096, broadcast_suh=bcast)
            assert (gm_4k.ws_m128_fc1, gm_4k.ws_m128_fc2) == (True, True)
        gm_1k_23 = plan(inter=1536, experts=64, topk=4, bits=(2, 3), capacity=1024, broadcast_suh=bcast)
        assert (gm_1k_23.ws_m128_fc1, gm_1k_23.ws_m128_fc2) == (False, False)
        gm_1k_46 = plan(inter=1536, experts=64, topk=4, bits=(4, 6), capacity=1024, broadcast_suh=bcast)
        assert (gm_1k_46.ws_m128_fc1, gm_1k_46.ws_m128_fc2) == (False, True)

    # shared_fc1_rotation disables FC1 M=128 (single-projection input) while keeping FC2 M=128.
    k_shrot = plan(inter=1536, experts=64, topk=4, bits=(4, 6), capacity=4096, broadcast_suh=True, shared_fc1_rotation=True)
    assert (k_shrot.ws_m128_fc1, k_shrot.ws_m128_fc2) == (False, True)

    # Controls: m=256, H=4096, row_addresses, and SM121 all stay off.
    for kw in (
        dict(inter=512, experts=256, topk=8, bits=(4, 6), capacity=256, block=32),
        dict(hidden=4096, inter=1024, experts=288, topk=8, bits=(4, 6), capacity=4096),
        dict(inter=1536, experts=64, topk=4, bits=(4, 6), capacity=4096, row_addresses=True),
        dict(arch=121, inter=512, experts=256, topk=8, bits=(4, 6), capacity=4096),
        dict(arch=121, inter=1536, experts=64, topk=4, bits=(2, 3), capacity=4096),
        dict(arch=121, inter=1536, experts=64, topk=4, bits=(4, 6), capacity=4096),
    ):
        k = plan(**kw)
        assert (k.ws_m128_fc1, k.ws_m128_fc2) == (False, False), kw

    # One SUH shared by every expert (CuteAFD #750) decodes once for two blocks above 64 real routes
    # per expert: GLM Flash whole layer and TP2 rank, 76 at m=2752 and 113 at m=4096 but 56 at 2048.
    for inter in (2048, 1024):
        for capacity, on in ((2048, False), (2752, True), (4096, True)):
            glmf = dict(hidden=4096, inter=inter, experts=288, topk=8, bits=(4, 6), capacity=capacity)
            k = plan(**glmf, broadcast_suh=True)
            assert (k.ws_m128_fc1, k.ws_m128_fc2) == (on, on), glmf
            # Exporters size both tiers for every expert; the policy still counts the real ones.
            k = plan(**glmf, broadcast_suh=True, both_tiers_full=True)
            assert (k.ws_m128_fc1, k.ws_m128_fc2) == (on, on), glmf
    qwen4 = dict(inter=512, experts=256, topk=8, bits=(4, 6), both_tiers_full=True)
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
    k_def = plan(inter=1536, experts=64, topk=4, bits=(4, 6), capacity=4096)
    with sm120_m128_a8_override({"m128_fc1": False, "m128_fc2": False}):
        k_base = plan(inter=1536, experts=64, topk=4, bits=(4, 6), capacity=4096)
    with sm120_m128_a8_override({"m128_fc1": True, "m128_fc2": False}):
        k_fc1 = plan(inter=1536, experts=64, topk=4, bits=(4, 6), capacity=4096)
    with sm120_m128_a8_override({"m128_fc1": False, "m128_fc2": True}):
        k_fc2 = plan(inter=1536, experts=64, topk=4, bits=(4, 6), capacity=4096)
    keys = [k.__cache_key__ for k in (k_def, k_base, k_fc1, k_fc2)]
    assert len(set(keys)) == 4
    assert plan(inter=1536, experts=64, topk=4, bits=(4, 6), capacity=4096).__cache_key__ == k_def.__cache_key__


@pytest.mark.parametrize("marker", [1022, 1023, 1032, 1033])
def test_q_unit_from_contract(marker):
    import numpy as np
    import os
    if not os.environ.get("B12X_FITQ_CODES_JSON"):
        pytest.skip("requires sealed Q format")
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _normalize_mixed_trellis_format, fitq_q_default_unit
    from b12x.moe._shared.trellis_codebooks import FITQ_CODES
    from tests._reference import fitq_trellis as ref

    assert _normalize_mixed_trellis_format("fitq", (marker, marker))[1] == (marker, marker)
    name = FITQ_CODES[marker]
    assert np.float32(fitq_q_default_unit(name)).view(np.uint32) == ref.UNIT_BITS[name]


def test_fitq_q_reference_units_merge_a_partial_codes_json(tmp_path, monkeypatch):
    """A codes.json may list only some Q codes (an artifact with one routed-expert code): the reference keeps
    the frozen units of the others and takes the listed ones, so fixtures built from it stay complete."""
    import importlib.util
    import json
    import numpy as np
    from pathlib import Path

    from tests._reference import fitq_trellis as frozen

    path = tmp_path / "codes.json"
    one_code = frozen.q_codes_json({"fitq_q3k3": 0.25})
    one_code["codes"].append({"name": "fitq_t4", "unit": 1.0})  # not a Q code: ignored by the Q table
    path.write_text(json.dumps(one_code))
    monkeypatch.setenv("B12X_FITQ_CODES_JSON", str(path))
    spec = importlib.util.spec_from_file_location("fitq_trellis_partial", Path(frozen.__file__))
    partial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(partial)
    assert set(partial.Q_UNIT_BITS) == set(partial.Q_CODES)
    assert partial.Q_UNIT_BITS["fitq_q3k3"] == np.float32(0.25).view(np.uint32).item()
    assert partial.UNIT_BITS["fitq_q3k3"] == partial.Q_UNIT_BITS["fitq_q3k3"]
    defaults = {"fitq_q2k2": 0x3E2D0722, "fitq_q2k3": 0x3E2073F8, "fitq_q3k2": 0x3E080380}
    assert {name: partial.Q_UNIT_BITS[name] for name in defaults} == defaults
    assert [entry["name"] for entry in partial.q_codes_json()["codes"]] == list(partial.Q_CODES)


def test_fitq_q_reference_defaults_are_the_final_units(monkeypatch):
    """Without a codes.json the reference decodes with the final units (data/fitq_q_codes.json, the sealed format's
    file byte for byte), not the earlier 2-bit ones, which share their code ids: tools that import the reference
    without naming a codes.json would otherwise decode K2 artifacts about 5% too small."""
    import hashlib
    import importlib.util
    import json
    from pathlib import Path

    from tests._reference import fitq_trellis as frozen

    monkeypatch.delenv("B12X_FITQ_CODES_JSON", raising=False)
    spec = importlib.util.spec_from_file_location("fitq_trellis_defaults", Path(frozen.__file__))
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    raw = (Path(frozen.__file__).parent / "data/fitq_q_codes.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "84d2af7d9ddda2289656077be51b4ba404bf213831f959369871ef30cab918d5"
    assert reference.q_codes_json() == json.loads(raw)
    assert {name: reference.UNIT_BITS[name] for name in reference.Q_CODES} == reference.Q_UNIT_BITS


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
                 lambda: _fitq_q_code_max_mag("fitq_q3k3", tiny),
                 lambda: _fitq_q_bind_tier(SimpleNamespace(w13_global_scale=rows, w2_global_scale=rows),
                                           "fitq_q3k3", tiny)):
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
    assert _fitq_q_code_max_mag("fitq_q3k3", 0.25) == 53 * 0.125
    bound, unit = _fitq_q_bind_tier(SimpleNamespace(w13_global_scale=rows, w2_global_scale=rows), "fitq_q2k2", 0.5)
    assert unit == 0.5 and torch.equal(bound.w13_global_scale, rows)



@pytest.mark.parametrize("activations", ["a16", "a8"])
def test_flat_q_launch_geometry_and_claim_workspace(monkeypatch, activations):
    """Two counter pairs fit each admitted workspace, before the A8 accumulator."""
    from b12x._lib import aot_target

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    options = dict(
        tier0_bits=1032, moe_block_size=64, warp_specialized=True, ws_dynamic_tiles=True,
        activations=activations, full_rotation_output_dtype="fp32", broadcast_suh=activations == "a8",
    )
    footprints = []
    for capacity in (1024, 4096):
        kernel, (_, topk) = dispatch(
            aot_target.TARGETS["sm120"], **options, size_m=capacity, tier1_bits=1032,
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
        dispatch(aot_target.TARGETS["sm120"], **options, size_m=capacity, tier1_bits=1033)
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
    for key, words in ((1032, 16), (10325, 20), (1033, 24), (10235, 28), (4, 32), (10345, 36), (1035, 40)):
        kernel, _ = dispatch(
            aot_target.TARGETS[target], size_m=capacity, hidden_size=hidden, intermediate_size=width,
            tier0_bits=key, tier1_bits=key, warp_specialized=True, ws_dynamic_tiles=True, moe_block_size=64,
        )
        launch, = mt._CACHE.values()
        assert launch.ws_side_claim == (1344 if target == "sm120" else 0)
        assert kernel.ws_max_tile_bytes == 4 * words
        assert not kernel.ws_fused_fc1_act
        assert kernel.ws_prerotate == (target == "sm120" and hoist_sm120)
        stages.add((kernel.ws_prerotate, kernel.ws_tiles, kernel.ws_syav_fc1_32x512))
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
    for key, act in ((10345, "a16"), (25, "a16"), (1035, "a8")):
        with pytest.raises(ValueError, match="at most one bit"):
            dispatch(aot_target.TARGETS["sm120"], size_m=1024, moe_block_size=64, warp_specialized=True,
                     tier0_bits=10325, tier1_bits=key, activations=act, broadcast_suh=act == "a8")
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _normalize_mixed_trellis_format

    with pytest.raises(ValueError, match="A16"):
        _normalize_mixed_trellis_format("fitq", (1032, 10325, 1033))


@pytest.mark.parametrize("target", ["sm120", "sm121"])
def test_paired_a16_widths_and_units(monkeypatch, target):
    from b12x._lib import aot_target
    from b12x.moe._shared import trellis_codebooks as tc

    dispatch, mt, _ = _aot_dispatcher(monkeypatch)
    widths = (1032, 10325, 1033, 10235, 4, 10345, 1035)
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
                if ws and (low, high) != (1032, 1033):
                    assert kernel.ws_gather_scales and not kernel.ws_fused_fc1_act
                    assert kernel.ws_native_stride == ((low, high) != (1033, 4))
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
    for key, words in ((1032, 16), (10325, 20), (1033, 24), (10235, 28), (4, 32), (10345, 36), (1035, 40)):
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
        if key not in (1032, 1033):
            spark, _ = dispatch(aot_target.TARGETS["sm121"], ws_shared_fc1_rotation=True, **opts)
            assert spark.ws_tile_words == (words, words)
            assert spark.ws_needs_row_sum == (key == 1035)
    assert len(stages) == 1


def test_flat_a8_common_bound_uses_both_units():
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _fitq_q_code_max_mag
    from b12x.moe._shared.trellis_codebooks import FITQ_Q_WIDTHS

    widths = (1032, 10325, 1033, 10235, 4, 10345, 1035)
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


@pytest.mark.parametrize("bits", [(1033, 4), (4, 1033), (4, 4), (1033, 1033), (1032, 1033)])
def test_sm120_centered_decode_tiers(monkeypatch, bits):
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_syav_decode_sm120 import (
        W4A16MixedTrellisSM120SyAvDecode,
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
        assert type(kernel) is W4A16MixedTrellisSM120SyAvDecode
        assert kernel.centered and kernel.chains == 2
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
        tier0_bits=1033, tier1_bits=4, force_tile_config=(tile_k, 128, tile_k, 128),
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
