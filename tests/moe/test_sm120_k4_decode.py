"""Correctness, bitwise spec==decode invariance, live-row graph twins, and AOT
compatibility tests for the SM120 unified persistent K4 decode/verify kernel
(``W4A16MixedTrellisSM120K4Decode``).
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as _mt_mod
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    EXL3_AOT_MAX_SMS,
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_compact_trellis_descriptor,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    max_packed_route_slots,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_k4_decode_sm120 import (
    W4A16MixedTrellisSM120K4Decode,
    sm120_k4_decode_override,
)
from b12x.moe._shared.kernels.w4a16.prepare import (
    prepare_trellis256_moe_weights,
)
from b12x.moe._shared.trellis_codebooks import FITQ, MCG, MUL1


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    if tuple(torch.cuda.get_device_capability(dev)) != (12, 0):
        pytest.skip("SM120 GPU required")
    return dev


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    a_u = actual.contiguous().view(torch.uint16 if actual.element_size() == 2 else torch.uint32)
    e_u = expected.contiguous().view(torch.uint16 if expected.element_size() == 2 else torch.uint32)
    if not torch.equal(a_u, e_u):
        diff = (actual.float() - expected.float()).abs()
        mism = int((a_u != e_u).sum().item())
        raise AssertionError(
            f"{label}: bitwise mismatch on {mism}/{a_u.numel()} elements, "
            f"max_abs={float(diff.max().item()):.6g}"
        )


def _assert_sm120_k4_selected(launch, label: str) -> None:
    for ckey, cached in _mt_mod._CACHE.items():
        if cached.compiled is launch.compiled:
            kkey = ckey[2]
            tail = kkey[-1] if isinstance(kkey, tuple) and kkey else ()
            assert isinstance(tail, tuple) and tail and tail[0] == "sm120_k4_decode_persistent_smallm", (
                f"{label}: expected W4A16MixedTrellisSM120K4Decode, got tail={tail!r}"
            )
            return
    raise AssertionError(f"{label}: compiled launch missing from mixed_trellis._CACHE")


def _rand_scales(shape: tuple[int, ...], gen: torch.Generator, device: torch.device) -> torch.Tensor:
    mag = 0.75 + 0.5 * torch.rand(shape, generator=gen)
    sgn = torch.where(torch.rand(shape, generator=gen) < 0.5, -1.0, 1.0)
    return (mag * sgn).to(device=device, dtype=torch.float16).contiguous()


def _make_bundle(
    *,
    codebook: str,
    bits: tuple[int, int],
    hidden: int,
    inter: int,
    num_experts: int,
    active_experts: int,
    top_k: int,
    activation: str,
    tile_k: int,
    device: torch.device,
    seed: int,
    compact_widths: list[int] | None = None,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n0 = active_experts // 2
    n1 = active_experts - n0
    b0, b1 = bits
    tile_n_shared = (
        128
        if (tile_k == 128 or compact_widths is not None or inter % 256 != 0 or hidden % 256 != 0)
        else 256
    )
    fc1_n = tile_n_shared
    fc2_n = tile_n_shared
    tile_cfg = (tile_k, fc1_n, tile_k, fc2_n)

    gate_suh = _rand_scales((active_experts, hidden), gen, device)
    up_suh = _rand_scales((active_experts, hidden), gen, device)
    inter_rot = _rand_scales((active_experts, 3 * inter), gen, device)
    down_svh = _rand_scales((active_experts, hidden), gen, device)

    if codebook == FITQ:
        from tests.moe.test_fitq_routed_experts import _tiered_fixture

        # Build FITQ tiers with mixed per-projection tiers across active_experts!
        gate_tiers = [0] * n0 + [1] * n1
        up_tiers = [1] * n1 + [0] * n0
        down_tiers = [e % 2 for e in range(active_experts)]
        assign = (gate_tiers, up_tiers, down_tiers)
        tiers_list, g2c_active, desc, rotations, _g, _u, _d, counts = _tiered_fixture(
            hidden,
            inter,
            tile_cfg,
            activation,
            device,
            seed=seed,
            bits=bits,
            assign=assign,
        )
        g2c_full = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
        g2c_full[:active_experts] = g2c_active
        return {
            "tier0": tiers_list[0],
            "tier1": tiers_list[1],
            "t0_n": counts[0][0],
            "t1_n": counts[1][0],
            "gate_counts": (counts[0][1], counts[1][1]),
            "up_counts": (counts[0][2], counts[1][2]),
            "g2c": g2c_full,
            "desc": desc,
            "rotations": rotations,
            "tile_cfg": tile_cfg,
            "active_experts": active_experts,
        }

    t0_raw = prepare_trellis256_moe_weights(
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=n0,
        activation=activation,
        fc1_tile_n=fc1_n,
        fc2_tile_n=fc2_n,
        device=device,
        seed=seed + 11,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=b0,
        codebook=codebook,
        gate_suh=gate_suh[:n0],
        up_suh=up_suh[:n0],
        intermediate_rotations=inter_rot[:n0],
        down_svh=down_svh[:n0],
        tile_config=tile_cfg,
    )
    t1_raw = prepare_trellis256_moe_weights(
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=n1,
        activation=activation,
        fc1_tile_n=fc1_n,
        fc2_tile_n=fc2_n,
        device=device,
        seed=seed + 29,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=b1,
        codebook=codebook,
        gate_suh=gate_suh[n0:],
        up_suh=up_suh[n0:],
        intermediate_rotations=inter_rot[n0:],
        down_svh=down_svh[n0:],
        tile_config=tile_cfg,
    )
    tiers_assign = [0] * n0 + [1] * n1
    g2c_active, desc = build_projection_tiered_maps(
        tiers_assign, tiers_assign, tiers_assign, tier_slots=(n0, n1), device=device
    )
    g2c_full = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    g2c_full[:active_experts] = g2c_active

    tier0 = t0_raw
    tier1 = t1_raw
    if compact_widths is not None:
        desc = build_compact_trellis_descriptor(
            desc,
            compact_widths,
            hidden_size=hidden,
            intermediate_size=inter,
            bits=(b0, b1),
            descriptor_bits=9 if num_experts <= 512 else 10,
        )
        new_tiers = []
        for t_idx, (tier, t_bits, t_cnt, w_slice) in enumerate(
            ((tier0, b0, n0, compact_widths[:n0]), (tier1, b1, n1, compact_widths[n0:]))
        ):
            packed = tier.w13.reshape(2, t_cnt, hidden // 16, inter // 16, 8 * t_bits)
            down = tier.w2.reshape(t_cnt, inter // 16, hidden // 16, 8 * t_bits)
            w13_c = torch.cat(
                [packed[p, e, :, : w // 16].contiguous().flatten() for p in range(2) for e, w in enumerate(w_slice)]
            )
            w2_c = torch.cat([down[e, : w // 16].contiguous().flatten() for e, w in enumerate(w_slice)])
            new_tiers.append(replace(tier, w13=w13_c, w2=w2_c))
        tier0, tier1 = new_tiers[0], new_tiers[1]

    rotations = MixedTrellisRotations(
        intermediate=inter_rot,
        gate_suh=gate_suh,
        up_suh=up_suh,
        down_svh=down_svh,
    )
    return {
        "tier0": tier0,
        "tier1": tier1,
        "t0_n": n0,
        "t1_n": n1,
        "gate_counts": (n0, n1),
        "up_counts": (n0, n1),
        "g2c": g2c_full,
        "desc": desc,
        "rotations": rotations,
        "tile_cfg": tile_cfg,
        "active_experts": active_experts,
    }


def _compile_pair(
    bundle,
    *,
    codebook: str,
    bits: tuple[int, int],
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    activation: str,
    swiglu_limit: float | None,
    output_dtype: str,
    capacity: int,
    compact_weights: bool = False,
    k4_override: bool | None = None,
    live_rows: bool = False,
):
    device = bundle["tier0"].w13.device
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    slots = max_packed_route_slots(capacity * top_k, 8, num_experts)
    launch = compile_mixed_trellis(
        size_m=capacity,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=bundle["t0_n"],
        tier1_num_experts=bundle["t1_n"],
        route_num_experts=num_experts,
        top_k=top_k,
        max_m_blocks=(slots + 7) // 8,
        sms=sms,
        workspace_sms=EXL3_AOT_MAX_SMS[(12, 0)],
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=bundle["tile_cfg"],
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        trellis_codebook=codebook,
        activation=activation,
        swiglu_limit=swiglu_limit,
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype=output_dtype,
        compact_weights=compact_weights,
        _k4_decode_override=k4_override,
        live_rows=live_rows,
    )
    binding = bind_mixed_trellis(
        bundle["tier0"],
        bundle["tier1"],
        bundle["g2c"],
        bundle["desc"],
        bundle["rotations"],
        launch,
        gate_experts=bundle["gate_counts"],
        up_experts=bundle["up_counts"],
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=EXL3_AOT_MAX_SMS[(12, 0)])
    return launch, binding, buffers


@pytest.mark.parametrize(
    "codebook,bits,hidden,inter,num_experts,top_k,activation,swiglu_limit,output_dtype,tile_k,tile_n_ovr",
    [
        (FITQ, (4, 1046), 512, 256, 32, 8, "silu", None, "bf16", 64, 32),
        (FITQ, (4, 1046), 512, 256, 32, 8, "silu", None, "bf16", 64, 64),
        (FITQ, (4, 1046), 512, 256, 32, 8, "silu", None, "bf16", 128, 64),
        (MUL1, (4, 5), 512, 256, 32, 8, "silu", None, "bf16", 64, 32),
        (MUL1, (4, 5), 512, 256, 32, 8, "silu", None, "bf16", 64, 64),
        (MUL1, (4, 5), 512, 256, 32, 8, "silu", None, "bf16", 128, 64),
        (MUL1, (3, 4), 4096, 1024, 288, 8, "silu", 10.0, "fp32", 64, 64),
        (MUL1, (4, 5), 512, 256, 32, 8, "situ", None, "fp32", 64, 64),
        (MCG, (4, 5), 512, 256, 32, 8, "silu", None, "bf16", 64, 32),
        (MCG, (4, 5), 512, 256, 32, 8, "silu", None, "bf16", 64, 64),
        (MCG, (4, 5), 512, 256, 32, 8, "silu_post_clamp", 10.0, "bf16", 128, 64),
    ],
)
def test_sm120_k4_decode_bitwise_vs_cooperative_and_spec_invariance(
    codebook, bits, hidden, inter, num_experts, top_k, activation, swiglu_limit, output_dtype, tile_k, tile_n_ovr
):
    device = _require_sm120()
    active_experts = 16
    bundle = _make_bundle(
        codebook=codebook,
        bits=bits,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        active_experts=active_experts,
        top_k=top_k,
        activation=activation,
        tile_k=tile_k,
        device=device,
        seed=71601 + tile_k + tile_n_ovr + bits[0] * 7 + bits[1] * 13,
    )

    # Stock cooperative oracle at cap=64
    _, ref_bind, ref_buf = _compile_pair(
        bundle,
        codebook=codebook,
        bits=bits,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        top_k=top_k,
        activation=activation,
        swiglu_limit=swiglu_limit,
        output_dtype=output_dtype,
        capacity=64,
        k4_override=False,
    )
    # Candidate persistent SM120 K4 at cap=1 and cap=64 (AUTO dispatch on SM120)
    with sm120_k4_decode_override({"tile_n": tile_n_ovr}):
        cand1_launch, cand1_bind, cand1_buf = _compile_pair(
            bundle,
            codebook=codebook,
            bits=bits,
            hidden=hidden,
            inter=inter,
            num_experts=num_experts,
            top_k=top_k,
            activation=activation,
            swiglu_limit=swiglu_limit,
            output_dtype=output_dtype,
            capacity=1,
            k4_override=None,
        )
        cand64_launch, cand64_bind, cand64_buf = _compile_pair(
            bundle,
            codebook=codebook,
            bits=bits,
            hidden=hidden,
            inter=inter,
            num_experts=num_experts,
            top_k=top_k,
            activation=activation,
            swiglu_limit=swiglu_limit,
            output_dtype=output_dtype,
            capacity=64,
            k4_override=None,
        )
    _assert_sm120_k4_selected(cand1_launch, f"cap1 {codebook}{bits} K{tile_k} N{tile_n_ovr}")
    _assert_sm120_k4_selected(cand64_launch, f"cap64 {codebook}{bits} K{tile_k} N{tile_n_ovr}")

    gen = torch.Generator(device="cpu").manual_seed(71699)
    # Scale large enough when clamp=10 to actively saturate the clamp!
    scale = 2.5 if swiglu_limit is not None else 0.15
    x_full = (torch.randn((64, hidden), generator=gen) * scale).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    ids_rows = [torch.randperm(active_experts, generator=gen)[:top_k] for _ in range(64)]
    ids_full = torch.stack(ids_rows).to(device=device, dtype=torch.int32).contiguous()
    w_full = torch.softmax(torch.randn((64, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    ).contiguous()

    # Run M=1 inside cap=1 as strict decode baseline for row_0.
    out_m1_cap1 = run_bound_mixed_trellis(
        x_full[:1], w_full[:1], ids_full[:1], cand1_bind, cand1_buf
    ).clone()

    # Check ALL odd/prime/verify/decode row counts under frozen kernel resolution!
    test_ms = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64]
    with kernel_resolution_guard("SM120 K4 decode cap=64 frozen reuse across M=1..64"):
        for m in test_ms:
            cand64_buf.output.fill_(float("nan"))
            actual = run_bound_mixed_trellis(
                x_full[:m], w_full[:m], ids_full[:m], cand64_bind, cand64_buf
            ).clone()
            expected = run_bound_mixed_trellis(
                x_full[:m], w_full[:m], ids_full[:m], ref_bind, ref_buf
            ).clone()
            torch.cuda.synchronize(device)
            _assert_bitwise_equal(
                actual, expected, f"{codebook}{bits} K{tile_k} N{tile_n_ovr} M={m} vs coop"
            )
            # Strict lossless speculation: row_0 at M must match M=1 (cap=1) bitwise!
            _assert_bitwise_equal(
                actual[0], out_m1_cap1[0], f"{codebook}{bits} K{tile_k} N{tile_n_ovr} spec==decode row_0 M={m}"
            )


def test_sm120_k4_decode_edge_routes_and_zero_weights():
    """Masked (-1), OOB, unmapped, duplicate expert routes, zero weights, and all-invalid rows."""
    device = _require_sm120()
    hidden, inter, num_experts, active_experts, top_k = 512, 256, 32, 12, 8
    for codebook, bits in ((FITQ, (4, 1046)), (MUL1, (4, 5)), (MCG, (4, 5))):
        bundle = _make_bundle(
            codebook=codebook,
            bits=bits,
            hidden=hidden,
            inter=inter,
            num_experts=num_experts,
            active_experts=active_experts,
            top_k=top_k,
            activation="silu",
            tile_k=64,
            device=device,
            seed=716200 + bits[1],
        )
        _, ref_bind, ref_buf = _compile_pair(
            bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
            num_experts=num_experts, top_k=top_k, activation="silu",
            swiglu_limit=None, output_dtype="bf16", capacity=16, k4_override=False,
        )
        cand_launch, cand_bind, cand_buf = _compile_pair(
            bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
            num_experts=num_experts, top_k=top_k, activation="silu",
            swiglu_limit=None, output_dtype="bf16", capacity=16, k4_override=None,
        )
        _assert_sm120_k4_selected(cand_launch, f"edge_routes {codebook}{bits}")
        gen = torch.Generator(device="cpu").manual_seed(716201)
        x = (torch.randn((8, hidden), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16)
        ids = torch.tensor(
            [
                [-1, -1, -1, -1, -1, -1, -1, -1],           # all masked
                [999, 25, -5, 31, 0, 1, 6, 7],              # OOB + unmapped + valid both tiers
                [2, 2, 2, 2, 8, 8, 8, 8],                   # heavy duplicate routes
                [0, 1, 2, 3, 6, 7, 8, 9],                   # normal
                [0, -1, 6, -1, 1, -1, 7, -1],               # half masked
                [15, 16, 17, 18, 19, 20, 21, 22],           # all unmapped (g2c == -1)
                [3, 3, 3, 3, 3, 3, 3, 3],                   # single expert 8x
                [0, 1, 2, 3, 4, 5, 6, 7],                   # zero weights row
            ],
            dtype=torch.int32,
            device=device,
        )
        w = torch.rand((8, top_k), generator=gen).to(device=device, dtype=torch.float32)
        w[7].zero_()

        actual = run_bound_mixed_trellis(x, w, ids, cand_bind, cand_buf).clone()
        expected = run_bound_mixed_trellis(x, w, ids, ref_bind, ref_buf).clone()
        torch.cuda.synchronize(device)
        _assert_bitwise_equal(actual, expected, f"edge_routes {codebook}{bits}")
        assert torch.all(actual[0] == 0)
        assert torch.all(actual[5] == 0)
        assert torch.all(actual[7] == 0)

        # Also verify cap=1 (asymmetric default fc1_tile_n=32, fc2_tile_n=64) with duplicate routes!
        cand1_launch, cand1_bind, cand1_buf = _compile_pair(
            bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
            num_experts=num_experts, top_k=top_k, activation="silu",
            swiglu_limit=None, output_dtype="bf16", capacity=1, k4_override=None,
        )
        _assert_sm120_k4_selected(cand1_launch, f"edge_routes cap1 {codebook}{bits}")
        for row_idx in (0, 1, 2, 6, 7):
            act1 = run_bound_mixed_trellis(
                x[row_idx : row_idx + 1], w[row_idx : row_idx + 1], ids[row_idx : row_idx + 1], cand1_bind, cand1_buf
            ).clone()
            torch.cuda.synchronize(device)
            _assert_bitwise_equal(act1[0], expected[row_idx], f"edge_routes cap1 row={row_idx} {codebook}{bits}")


def test_sm120_k4_decode_compact_weights_and_kimi_desc10_cap80():
    """Verify compact_weights (including uneven/zero live widths) AND 896-expert desc10 cap=80."""
    device = _require_sm120()
    # 1. Compact weights with uneven positive H128 widths: 128, 256, 384, 512.
    hidden, inter, num_experts, active_experts, top_k = 512, 512, 32, 16, 10
    widths = [128, 256, 384, 512, 128, 384, 512, 256] * 2
    bundle = _make_bundle(
        codebook=MUL1,
        bits=(4, 5),
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        active_experts=active_experts,
        top_k=top_k,
        activation="situ",
        tile_k=64,
        device=device,
        seed=716300,
        compact_widths=widths,
    )
    _, ref_bind, ref_buf = _compile_pair(
        bundle, codebook=MUL1, bits=(4, 5), hidden=hidden, inter=inter,
        num_experts=num_experts, top_k=top_k, activation="situ",
        swiglu_limit=None, output_dtype="fp32", capacity=32,
        compact_weights=True, k4_override=False,
    )
    cand_launch, cand_bind, cand_buf = _compile_pair(
        bundle, codebook=MUL1, bits=(4, 5), hidden=hidden, inter=inter,
        num_experts=num_experts, top_k=top_k, activation="situ",
        swiglu_limit=None, output_dtype="fp32", capacity=32,
        compact_weights=True, k4_override=None,
    )
    _assert_sm120_k4_selected(cand_launch, "compact_weights")
    gen = torch.Generator(device="cpu").manual_seed(716301)
    x = (torch.randn((16, hidden), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(active_experts, generator=gen)[:top_k] for _ in range(16)]).to(
        device=device, dtype=torch.int32
    )
    w = torch.softmax(torch.randn((16, top_k), generator=gen), dim=-1).to(device=device, dtype=torch.float32)
    actual = run_bound_mixed_trellis(x, w, ids, cand_bind, cand_buf).clone()
    expected = run_bound_mixed_trellis(x, w, ids, ref_bind, ref_buf).clone()
    torch.cuda.synchronize(device)
    _assert_bitwise_equal(actual, expected, "compact_weights uneven widths")

    # 2. Kimi-style E=896, topk=16, cap=80 (944 route blocks -> tests 2-blocks/word workspace packing!)
    bundle_k = _make_bundle(
        codebook=MUL1,
        bits=(4, 5),
        hidden=256,
        inter=256,
        num_experts=896,
        active_experts=32,
        top_k=16,
        activation="situ",
        tile_k=64,
        device=device,
        seed=716400,
    )
    _, ref_k_bind, ref_k_buf = _compile_pair(
        bundle_k, codebook=MUL1, bits=(4, 5), hidden=256, inter=256,
        num_experts=896, top_k=16, activation="situ",
        swiglu_limit=None, output_dtype="fp32", capacity=80, k4_override=False,
    )
    cand_k_launch, cand_k_bind, cand_k_buf = _compile_pair(
        bundle_k, codebook=MUL1, bits=(4, 5), hidden=256, inter=256,
        num_experts=896, top_k=16, activation="situ",
        swiglu_limit=None, output_dtype="fp32", capacity=80, k4_override=None,
    )
    _assert_sm120_k4_selected(cand_k_launch, "kimi desc10 cap80")
    x_k = (torch.randn((80, 256), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16)
    ids_k = torch.stack([torch.randperm(32, generator=gen)[:16] for _ in range(80)]).to(
        device=device, dtype=torch.int32
    )
    w_k = torch.softmax(torch.randn((80, 16), generator=gen), dim=-1).to(device=device, dtype=torch.float32)
    act_k = run_bound_mixed_trellis(x_k, w_k, ids_k, cand_k_bind, cand_k_buf).clone()
    exp_k = run_bound_mixed_trellis(x_k, w_k, ids_k, ref_k_bind, ref_k_buf).clone()
    torch.cuda.synchronize(device)
    _assert_bitwise_equal(act_k, exp_k, "kimi E=896 topk=16 cap=80")


@pytest.mark.parametrize("codebook,bits", [(FITQ, (4, 1046)), (MUL1, (4, 5)), (MCG, (4, 5))])
def test_sm120_k4_decode_live_rows_cuda_graph_twin(codebook, bits):
    """One captured cap=64 live_rows CUDA graph serves live M=0..64 with zero writes past live_m."""
    device = _require_sm120()
    hidden, inter, num_experts, active_experts, top_k = 512, 256, 32, 16, 8
    bundle = _make_bundle(
        codebook=codebook,
        bits=bits,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        active_experts=active_experts,
        top_k=top_k,
        activation="silu",
        tile_k=64,
        device=device,
        seed=716500 + bits[1],
    )
    exact_launch, exact_bind, exact_buf = _compile_pair(
        bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
        num_experts=num_experts, top_k=top_k, activation="silu",
        swiglu_limit=None, output_dtype="bf16", capacity=64, k4_override=None,
        live_rows=False,
    )
    live_launch, live_bind, live_buf = _compile_pair(
        bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
        num_experts=num_experts, top_k=top_k, activation="silu",
        swiglu_limit=None, output_dtype="bf16", capacity=64, k4_override=None,
        live_rows=True,
    )
    _assert_sm120_k4_selected(exact_launch, f"exact {codebook}{bits}")
    _assert_sm120_k4_selected(live_launch, f"live {codebook}{bits}")
    assert live_launch.live_rows is True

    gen = torch.Generator(device="cpu").manual_seed(716501)
    x_src = (torch.randn((64, hidden), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16)
    ids_src = torch.stack([torch.randperm(active_experts, generator=gen)[:top_k] for _ in range(64)]).to(
        device=device, dtype=torch.int32
    )
    w_src = torch.softmax(torch.randn((64, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )

    x_cap = x_src.clone()
    ids_cap = ids_src.clone()
    w_cap = w_src.clone()
    live_m_dev = torch.tensor([16], dtype=torch.int32, device=device)

    # Warmup before capture
    run_bound_mixed_trellis(x_cap, w_cap, ids_cap, live_bind, live_buf, live_rows_ptr=live_m_dev)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_bound_mixed_trellis(x_cap, w_cap, ids_cap, live_bind, live_buf, live_rows_ptr=live_m_dev)
    torch.cuda.synchronize(device)

    # Replay across live M values under frozen kernel resolution & NaN poisoning!
    with kernel_resolution_guard("SM120 K4 live_rows graph replay"):
        for live_m in (0, 1, 3, 4, 6, 8, 12, 16, 32, 64):
            x_cap.fill_(float("nan"))
            ids_cap.fill_(999)
            w_cap.fill_(float("nan"))
            if live_m > 0:
                x_cap[:live_m].copy_(x_src[:live_m])
                ids_cap[:live_m].copy_(ids_src[:live_m])
                w_cap[:live_m].copy_(w_src[:live_m])
            live_buf.output.fill_(float("nan"))
            live_m_dev.fill_(live_m)

            graph.replay()
            torch.cuda.synchronize(device)

            if live_m > 0:
                expected = run_bound_mixed_trellis(
                    x_src[:live_m], w_src[:live_m], ids_src[:live_m], exact_bind, exact_buf
                ).clone()
                torch.cuda.synchronize(device)
                _assert_bitwise_equal(
                    live_buf.output[:live_m], expected, f"live_graph {codebook}{bits} M={live_m}"
                )
            if live_m < 64:
                assert torch.all(torch.isnan(live_buf.output[live_m:])), (
                    f"live_graph {codebook}{bits} M={live_m}: wrote past live_m!"
                )


def test_sm120_k4_decode_r2_smem_4cta_wave_throttle_and_topk16_sum():
    """Verify R2 24,576 B 4-CTA/SM SMEM fit, wave throttling, 1-word ws_state, and 16-warp topk=16 sum."""
    from b12x.moe._shared.kernels.w4a16.kernel import W4A16TopKSumKernel
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_k4_decode_sm120 import (
        _k4_sm120_persistent_smem_layout,
    )

    # 1. Exact 24,576 B SMEM budget check for 4 CTAs/SM across (4, 6), (4, 5), (3, 4).
    for b0, b1, fc1_n, fc2_n, s_f1_0, s_f1_1, s_f2_0, s_f2_1, a_st in (
        (4, 6, 64, 64, 3, 3, 3, 3, 3),
        (4, 5, 64, 64, 3, 3, 3, 3, 3),
        (3, 4, 64, 64, 3, 3, 3, 3, 3),
        (4, 6, 32, 64, 4, 3, 3, 2, 4),
        (4, 5, 32, 64, 4, 3, 3, 3, 4),
    ):
        _, _, _, _, words = _k4_sm120_persistent_smem_layout(
            fc1_n, fc2_n, b0, b1, s_f1_0, s_f1_1, s_f2_0, s_f2_1, a_st, 2048, 2, True
        )
        assert words * 4 <= 24576, f"({b0},{b1}) {fc1_n}x{fc2_n} exceeded 24,576 B: {words * 4}"

    # 1b. Verify 16-warp TopKSum specialization activates strictly under vectorized_bf16_store=True.
    k16_fast = W4A16TopKSumKernel(
        topk=16, hidden_size=1536, element_dtype="fp16", full_rotation=True,
        full_rotation_output_dtype="fp32", num_experts=64, route_num_experts=64,
        use_expert_map=True, sm120_pdl=True, vectorized_bf16_store=True,
    )
    k16_stock = W4A16TopKSumKernel(
        topk=16, hidden_size=1536, element_dtype="fp16", full_rotation=True,
        full_rotation_output_dtype="fp32", num_experts=64, route_num_experts=64,
        use_expert_map=True, sm120_pdl=True, vectorized_bf16_store=False,
    )
    assert k16_fast.cta_threads == 512 and k16_fast.pdl_route_stride == 16
    assert k16_stock.cta_threads == 256 and k16_stock.pdl_route_stride == 8

    device = _require_sm120()
    # 2. Verify wave_c3_throttle (True/False) and 1-word vs 2-block ws_state on FITQ (4, 1046) + MUL1 topk=16.
    for codebook, bits, top_k, out_dtype in (
        (FITQ, (4, 1046), 8, "bf16"),
        (MUL1, (4, 5), 16, "fp32"),
    ):
        hidden, inter, num_experts, active_experts = 512, 256, 64, 24
        bundle = _make_bundle(
            codebook=codebook,
            bits=bits,
            hidden=hidden,
            inter=inter,
            num_experts=num_experts,
            active_experts=active_experts,
            top_k=top_k,
            activation="silu",
            tile_k=64,
            device=device,
            seed=716900 + top_k,
        )
        _, ref_bind, ref_buf = _compile_pair(
            bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
            num_experts=num_experts, top_k=top_k, activation="silu",
            swiglu_limit=None, output_dtype=out_dtype, capacity=64, k4_override=False,
        )
        gen = torch.Generator(device="cpu").manual_seed(716901 + top_k)
        x = (torch.randn((16, hidden), generator=gen) * 0.15).to(device=device, dtype=torch.bfloat16).contiguous()
        ids = torch.stack([torch.randperm(active_experts, generator=gen)[:top_k] for _ in range(16)]).to(
            device=device, dtype=torch.int32
        ).contiguous()
        w = torch.softmax(torch.randn((16, top_k), generator=gen), dim=-1).to(
            device=device, dtype=torch.float32
        ).contiguous()
        expected = run_bound_mixed_trellis(x, w, ids, ref_bind, ref_buf).clone()
        torch.cuda.synchronize(device)

        for ovr in (
            {"wave_c3_throttle": True, "pack_two_blocks_per_word": False},
            {"wave_c3_throttle": False, "pack_two_blocks_per_word": True},
        ):
            with sm120_k4_decode_override(ovr):
                c_launch, c_bind, c_buf = _compile_pair(
                    bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
                    num_experts=num_experts, top_k=top_k, activation="silu",
                    swiglu_limit=None, output_dtype=out_dtype, capacity=64, k4_override=None,
                )
            _assert_sm120_k4_selected(c_launch, f"r2 {codebook} ovr={ovr}")
            for m in (1, 6, 12, 16):
                c_buf.output.fill_(float("nan"))
                actual = run_bound_mixed_trellis(x[:m], w[:m], ids[:m], c_bind, c_buf).clone()
                torch.cuda.synchronize(device)
                _assert_bitwise_equal(actual, expected[:m], f"r2 {codebook} k={top_k} ovr={ovr} m={m}")


@pytest.mark.parametrize("codebook,bits", [(FITQ, (4, 1046)), (MUL1, (4, 5)), (MCG, (4, 5))])
def test_sm120_k4_decode_deadlock_free_low_residency_ctas(codebook, bits):
    """Review #2797 Blocker #1: low-residency serialized persistent CTAs complete deadlock-free and bitwise exact."""
    device = _require_sm120()
    hidden, inter, num_experts, active_experts, top_k = 512, 256, 32, 16, 8
    bundle = _make_bundle(
        codebook=codebook,
        bits=bits,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        active_experts=active_experts,
        top_k=top_k,
        activation="silu",
        tile_k=64,
        device=device,
        seed=716950 + bits[1],
    )
    _, ref_bind, ref_buf = _compile_pair(
        bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
        num_experts=num_experts, top_k=top_k, activation="silu",
        swiglu_limit=None, output_dtype="bf16", capacity=1, k4_override=False,
    )
    gen = torch.Generator(device="cpu").manual_seed(716951)
    x = (torch.randn((1, hidden), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16).contiguous()
    ids = torch.randperm(active_experts, generator=gen)[:top_k].unsqueeze(0).to(device=device, dtype=torch.int32).contiguous()
    w = torch.softmax(torch.randn((1, top_k), generator=gen), dim=-1).to(device=device, dtype=torch.float32).contiguous()
    expected = run_bound_mixed_trellis(x, w, ids, ref_bind, ref_buf).clone()
    torch.cuda.synchronize(device)

    props = torch.cuda.get_device_properties(device)
    slots = max_packed_route_slots(top_k, 8, num_experts)
    # With sms=2, pack_two_blocks_per_word=True -> needed_state_words=4, _WS_HEADER+4=8 <= ws_cap=8
    # so the persistent path runs with ONLY 2 CTAs (ctas_per_sm=1) executing all ROT+FC1+ACT+FC2 tasks!
    with sm120_k4_decode_override({"ctas_per_sm": 1, "pack_two_blocks_per_word": True, "wave0_fc2_cap": -1}):
        launch_2cta = compile_mixed_trellis(
            size_m=1,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=bundle["t0_n"],
            tier1_num_experts=bundle["t1_n"],
            route_num_experts=num_experts,
            top_k=top_k,
            max_m_blocks=(slots + 7) // 8,
            sms=2,
            workspace_sms=EXL3_AOT_MAX_SMS[(12, 0)],
            max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=bundle["tile_cfg"],
            tier0_bits=bits[0],
            tier1_bits=bits[1],
            trellis_codebook=codebook,
            activation="silu",
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
        )
    _assert_sm120_k4_selected(launch_2cta, f"low_residency_2cta {codebook}{bits}")
    bind_2cta = bind_mixed_trellis(
        bundle["tier0"], bundle["tier1"], bundle["g2c"], bundle["desc"], bundle["rotations"],
        launch_2cta, gate_experts=bundle["gate_counts"], up_experts=bundle["up_counts"],
    )
    buf_2cta = make_mixed_trellis_buffers(launch_2cta, device=device, sms=EXL3_AOT_MAX_SMS[(12, 0)])
    for _ in range(3):
        buf_2cta.output.fill_(float("nan"))
        actual = run_bound_mixed_trellis(x, w, ids, bind_2cta, buf_2cta).clone()
        torch.cuda.synchronize(device)
        _assert_bitwise_equal(actual, expected, f"low_residency_2cta {codebook}{bits}")


@pytest.mark.parametrize("codebook,bits", [(FITQ, (4, 1046)), (MUL1, (4, 5))])
def test_sm120_k4_decode_asymmetric_chunk_mode(codebook, bits):
    """Review #2797 Important #5: asymmetric FC1 N32 / FC2 N64 chunk mode is exact with no OOB writes."""
    device = _require_sm120()
    hidden, inter, num_experts, active_experts, top_k = 512, 256, 32, 16, 8
    bundle = _make_bundle(
        codebook=codebook,
        bits=bits,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        active_experts=active_experts,
        top_k=top_k,
        activation="silu",
        tile_k=64,
        device=device,
        seed=716960 + bits[1],
    )
    _, ref_bind, ref_buf = _compile_pair(
        bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
        num_experts=num_experts, top_k=top_k, activation="silu",
        swiglu_limit=None, output_dtype="bf16", capacity=64, k4_override=False,
    )
    gen = torch.Generator(device="cpu").manual_seed(716961)
    x = (torch.randn((64, hidden), generator=gen) * 0.15).to(device=device, dtype=torch.bfloat16).contiguous()
    ids = torch.stack([torch.randperm(active_experts, generator=gen)[:top_k] for _ in range(64)]).to(
        device=device, dtype=torch.int32
    ).contiguous()
    w = torch.softmax(torch.randn((64, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    ).contiguous()
    expected = run_bound_mixed_trellis(x, w, ids, ref_bind, ref_buf).clone()
    torch.cuda.synchronize(device)

    for ovr in (
        {"fc1_tile_n": 32, "fc2_tile_n": 64, "fc1_chunk_max": 2, "fc2_chunk_max": 1},
        {"fc1_tile_n": 32, "fc2_tile_n": 64, "fc1_chunk_max": 1, "fc2_chunk_max": 2},
        {"fc1_tile_n": 32, "fc2_tile_n": 64, "fc1_chunk_max": 2, "fc2_chunk_max": 2},
    ):
        with sm120_k4_decode_override(ovr):
            c_launch, c_bind, c_buf = _compile_pair(
                bundle, codebook=codebook, bits=bits, hidden=hidden, inter=inter,
                num_experts=num_experts, top_k=top_k, activation="silu",
                swiglu_limit=None, output_dtype="bf16", capacity=64, k4_override=None,
            )
        _assert_sm120_k4_selected(c_launch, f"asym_chunk {codebook} {ovr}")
        for m in (1, 6, 32, 64):
            c_buf.output.fill_(float("nan"))
            actual = run_bound_mixed_trellis(x[:m], w[:m], ids[:m], c_bind, c_buf).clone()
            torch.cuda.synchronize(device)
            _assert_bitwise_equal(actual, expected[:m], f"asym_chunk {codebook} {ovr} m={m}")


@pytest.mark.parametrize("do_fused_act_case", [False, True])
def test_sm120_k4_decode_live_rows_workspace_fallback_both_act_modes(do_fused_act_case):
    """Review #2797 Important #7: workspace fallback respects live_rows_ptr for both standalone & fused act."""
    device = _require_sm120()
    hidden, inter, num_experts, active_experts, top_k = 512, 256, 32, 16, 8
    capacity = 8 if not do_fused_act_case else 4
    bundle = _make_bundle(
        codebook=MUL1,
        bits=(4, 5),
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        active_experts=active_experts,
        top_k=top_k,
        activation="silu",
        tile_k=64,
        device=device,
        seed=716970 + int(do_fused_act_case),
    )
    _, ref_bind, ref_buf = _compile_pair(
        bundle, codebook=MUL1, bits=(4, 5), hidden=hidden, inter=inter,
        num_experts=num_experts, top_k=top_k, activation="silu",
        swiglu_limit=None, output_dtype="bf16", capacity=capacity, k4_override=False,
    )
    props = torch.cuda.get_device_properties(device)
    slots = max_packed_route_slots(capacity * top_k, 8, num_experts)
    max_m_blocks = (slots + 7) // 8
    # Force workspace fallback (_WS_HEADER + needed_state_words > 4 * runtime_sms):
    # - do_fused_act_case=False: runtime_sms=2 (ws_cap=8 < max_m_blocks) -> standalone act_kernel!
    # - do_fused_act_case=True:  ws_cap == max_m_blocks < _WS_HEADER + max_m_blocks -> fused act!
    if do_fused_act_case:
        forced_sms = (max_m_blocks + 3) // 4
        assert forced_sms * 4 >= max_m_blocks and forced_sms * 4 < 4 + max_m_blocks
        ovr = {"pack_two_blocks_per_word": False}
    else:
        forced_sms = 2
        assert forced_sms * 4 < max_m_blocks
        ovr = {"pack_two_blocks_per_word": False}

    with sm120_k4_decode_override(ovr):
        fb_launch = compile_mixed_trellis(
            size_m=capacity,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=bundle["t0_n"],
            tier1_num_experts=bundle["t1_n"],
            route_num_experts=num_experts,
            top_k=top_k,
            max_m_blocks=max_m_blocks,
            sms=forced_sms,
            workspace_sms=EXL3_AOT_MAX_SMS[(12, 0)],
            max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=bundle["tile_cfg"],
            tier0_bits=4,
            tier1_bits=5,
            trellis_codebook=MUL1,
            activation="silu",
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
            live_rows=True,
        )
    _assert_sm120_k4_selected(fb_launch, f"fallback_live fused_act={do_fused_act_case}")
    fb_bind = bind_mixed_trellis(
        bundle["tier0"], bundle["tier1"], bundle["g2c"], bundle["desc"], bundle["rotations"],
        fb_launch, gate_experts=bundle["gate_counts"], up_experts=bundle["up_counts"],
    )
    fb_buf = make_mixed_trellis_buffers(fb_launch, device=device, sms=EXL3_AOT_MAX_SMS[(12, 0)])

    gen = torch.Generator(device="cpu").manual_seed(716971)
    x_src = (torch.randn((capacity, hidden), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16).contiguous()
    ids_src = torch.stack([torch.randperm(active_experts, generator=gen)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32
    ).contiguous()
    w_src = torch.softmax(torch.randn((capacity, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    ).contiguous()
    expected = run_bound_mixed_trellis(x_src, w_src, ids_src, ref_bind, ref_buf).clone()
    torch.cuda.synchronize(device)

    live_dev = torch.tensor([1], dtype=torch.int32, device=device)
    for live_m in (0, 1, 3, capacity):
        x_cap = torch.full_like(x_src, float("nan"))
        ids_cap = torch.full_like(ids_src, 999)
        w_cap = torch.full_like(w_src, float("nan"))
        if live_m > 0:
            x_cap[:live_m].copy_(x_src[:live_m])
            ids_cap[:live_m].copy_(ids_src[:live_m])
            w_cap[:live_m].copy_(w_src[:live_m])
        fb_buf.rotation_gate.fill_(float("nan"))
        fb_buf.rotation_up.fill_(float("nan"))
        fb_buf.fc1.fill_(float("nan"))
        fb_buf.activated.fill_(float("nan"))
        fb_buf.fc2.fill_(float("nan"))
        fb_buf.output.fill_(float("nan"))
        live_dev.fill_(live_m)

        run_bound_mixed_trellis(x_cap, w_cap, ids_cap, fb_bind, fb_buf, live_rows_ptr=live_dev)
        torch.cuda.synchronize(device)

        if live_m > 0:
            _assert_bitwise_equal(
                fb_buf.output[:live_m], expected[:live_m],
                f"fallback_live fused_act={do_fused_act_case} live_m={live_m}",
            )
        if live_m < capacity:
            assert torch.all(torch.isnan(fb_buf.output[live_m:])), (
                f"fallback_live fused_act={do_fused_act_case} live_m={live_m}: output tail written!"
            )
            assert torch.all(torch.isnan(fb_buf.rotation_gate[live_m * top_k :])), (
                f"fallback_live fused_act={do_fused_act_case} live_m={live_m}: rot_kernel wrote tail!"
            )
            assert torch.all(torch.isnan(fb_buf.activated[live_m * top_k :])), (
                f"fallback_live fused_act={do_fused_act_case} live_m={live_m}: act wrote tail!"
            )


@pytest.mark.parametrize(
    "coupled_hadamard,broadcast_svh,reply_format,out_dtype",
    [
        (False, False, 0, "bf16"),
        (True, False, 0, "fp32"),
        (True, True, 0, "fp32"),
        (False, False, 1, "bf16"),
    ],
)
def test_topk_sum_compile_result_direct_call_and_live_rows_branches(
    coupled_hadamard, broadcast_svh, reply_format, out_dtype
):
    """Review #2797 Important #4 & #6: direct W4A16TopKSumCompileResult call & coupled/broadcast/reply live_rows."""
    from b12x._lib.utils import current_cuda_stream
    from b12x.moe._shared.kernels.w4a16.kernel import compile_w4a16_topk_sum

    device = _require_sm120()
    cap, top_k, hidden, num_experts = 6, 8, 512, 16
    sum_exact = compile_w4a16_topk_sum(
        m=cap,
        topk=top_k,
        hidden_size=hidden,
        element_dtype="fp16",
        full_rotation=True,
        full_rotation_output_dtype=out_dtype,
        coupled_hadamard=coupled_hadamard,
        num_experts=num_experts,
        route_num_experts=num_experts,
        use_expert_map=True,
        broadcast_svh=broadcast_svh,
        reply_format=reply_format,
        live_rows=False,
    )
    sum_live = compile_w4a16_topk_sum(
        m=cap,
        topk=top_k,
        hidden_size=hidden,
        element_dtype="fp16",
        full_rotation=True,
        full_rotation_output_dtype=out_dtype,
        coupled_hadamard=coupled_hadamard,
        num_experts=num_experts,
        route_num_experts=num_experts,
        use_expert_map=True,
        broadcast_svh=broadcast_svh,
        reply_format=reply_format,
        live_rows=True,
    )
    gen = torch.Generator(device="cpu").manual_seed(716980 + int(coupled_hadamard) * 3 + int(broadcast_svh) * 5 + reply_format)
    fc2_src = (torch.randn((cap * top_k, hidden), generator=gen) * 0.25).to(device=device, dtype=torch.float16).contiguous()
    w_src = torch.softmax(torch.randn((cap, top_k), generator=gen), dim=-1).to(device=device, dtype=torch.float32).contiguous()
    ids_src = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    ).contiguous()
    emap = torch.arange(num_experts, dtype=torch.int32, device=device)
    svh_shape = (1, hidden) if broadcast_svh else (num_experts, hidden)
    svh = _rand_scales(svh_shape, gen, device)

    if reply_format == 1:
        row_bytes = hidden + hidden // 32
        out_exact = torch.empty((cap, row_bytes), dtype=torch.uint8, device=device)
        out_live = torch.empty((cap, row_bytes), dtype=torch.uint8, device=device)
        poison_val = 0xA5
    else:
        dt = torch.bfloat16 if out_dtype == "bf16" else torch.float32
        out_exact = torch.empty((cap, hidden), dtype=dt, device=device)
        out_live = torch.empty((cap, hidden), dtype=dt, device=device)
        poison_val = float("nan")

    stream = current_cuda_stream()
    sum_exact(fc2_src, out_exact, w_src, ids_src, emap, svh, cap, stream)
    torch.cuda.synchronize(device)

    # 1. Calling compiled live result with live_rows_ptr=None forwards null sentinel -> full active_m!
    out_live.fill_(poison_val)
    sum_live(fc2_src, out_live, w_src, ids_src, emap, svh, cap, stream)
    torch.cuda.synchronize(device)
    if reply_format == 1:
        assert torch.equal(out_live, out_exact)
    else:
        _assert_bitwise_equal(out_live, out_exact, "topk_sum direct null sentinel")

    # 2. Calling compiled live result with live_m=0 and live_m=2 bounds writes strictly to [:live_m]!
    live_dev = torch.tensor([0], dtype=torch.int32, device=device)
    for live_m in (0, 2):
        fc2_p = torch.full_like(fc2_src, float("nan"))
        w_p = torch.full_like(w_src, float("nan"))
        ids_p = torch.full_like(ids_src, 999)
        if live_m > 0:
            fc2_p[: live_m * top_k].copy_(fc2_src[: live_m * top_k])
            w_p[:live_m].copy_(w_src[:live_m])
            ids_p[:live_m].copy_(ids_src[:live_m])
        out_live.fill_(poison_val)
        live_dev.fill_(live_m)
        sum_live(fc2_p, out_live, w_p, ids_p, emap, svh, cap, stream, live_rows_ptr=live_dev)
        torch.cuda.synchronize(device)
        if live_m > 0:
            if reply_format == 1:
                assert torch.equal(out_live[:live_m], out_exact[:live_m])
            else:
                _assert_bitwise_equal(out_live[:live_m], out_exact[:live_m], f"topk_sum live_m={live_m}")
        if reply_format == 1:
            assert torch.all(out_live[live_m:] == poison_val)
        else:
            assert torch.all(torch.isnan(out_live[live_m:]))


def test_compile_mixed_trellis3_and_direct_route_live_rows_validation_gpu():
    """Review #2797 Important #2 & #3 on GPU: compile_mixed_trellis3 compiles cleanly & live_rows_ptr rejects bad tensors."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis3

    device = _require_sm120()
    props = torch.cuda.get_device_properties(device)
    res3 = compile_mixed_trellis3(
        size_m=8,
        hidden_size=512,
        intermediate_size=256,
        tier0_num_experts=4,
        tier1_num_experts=4,
        tier2_num_experts=4,
        top_k=4,
        max_m_blocks=8,
        sms=int(props.multi_processor_count),
        workspace_sms=EXL3_AOT_MAX_SMS[(12, 0)],
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=3,
        tier1_bits=4,
        tier2_bits=5,
        trellis_codebook=MCG,
    )
    assert res3.compiled is not None
    assert (res3.tier0_bits, res3.tier1_bits, res3.tier2_bits) == (3, 4, 5)

    # Also verify GPU run_bound_mixed_trellis refuses CPU / wrong-dtype / empty / non-contiguous live_rows_ptr!
    hidden, inter, num_experts, active_experts, top_k = 512, 256, 32, 16, 8
    bundle = _make_bundle(
        codebook=MUL1, bits=(4, 5), hidden=hidden, inter=inter,
        num_experts=num_experts, active_experts=active_experts, top_k=top_k,
        activation="silu", tile_k=64, device=device, seed=716990,
    )
    _, live_bind, live_buf = _compile_pair(
        bundle, codebook=MUL1, bits=(4, 5), hidden=hidden, inter=inter,
        num_experts=num_experts, top_k=top_k, activation="silu",
        swiglu_limit=None, output_dtype="bf16", capacity=8, k4_override=None, live_rows=True,
    )
    x = torch.zeros((4, hidden), dtype=torch.bfloat16, device=device)
    w = torch.ones((4, top_k), dtype=torch.float32, device=device)
    ids = torch.zeros((4, top_k), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="must be on"):
        run_bound_mixed_trellis(x, w, ids, live_bind, live_buf, live_rows_ptr=torch.tensor([2], dtype=torch.int32))
    with pytest.raises(TypeError, match="torch.int32"):
        run_bound_mixed_trellis(
            x, w, ids, live_bind, live_buf, live_rows_ptr=torch.tensor([2], dtype=torch.int64, device=device)
        )
    with pytest.raises(ValueError, match="non-empty"):
        run_bound_mixed_trellis(
            x, w, ids, live_bind, live_buf, live_rows_ptr=torch.empty((0,), dtype=torch.int32, device=device)
        )
    with pytest.raises(ValueError, match="contiguous"):
        run_bound_mixed_trellis(
            x, w, ids, live_bind, live_buf, live_rows_ptr=torch.zeros((4,), dtype=torch.int32, device=device)[::2]
        )
