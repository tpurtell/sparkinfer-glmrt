"""GPU kernel-path & bitwise qualification tests for K4 MUL1 cross-family MoE.

Exercises the SM120 (12, 0) and SM121 (12, 1) K4 MUL1 kernel paths introduced for
GLM 5.3 Flash (bits=(3, 4), H=4096, k=8, silu clamp=10) and Hy4-flash (bits=(4, 5),
H=1536, k=16, silu clamp=10) using deterministic mixed-tier synthetic weights:

  - Exact policy-table dispatch verification (`kernel_class`, `ws_tiles`,
    `ws_fused_fc1_act`, `ws_bidir_claim`, `ws_stream_store`, `policy_profile`).
  - SM120 3-bit + 4-bit dequant and SM121 `tier0=3` decode (`cap=1, 80`).
  - Tile-128 and tile-256 fused clamped-SwiGLU (`limit=10.0`) WS prefill and
    widen-192 unfused WS prefill (`cap=256, 1024, 2048`).
  - Exact bitwise equality (`diff_bytes == 0`) against legacy/cooperative controls
    including extreme-clamp inputs that actively saturate `limit=10.0`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cutlass")

from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import (
    k4_mul1_policy_mode,
    k4_mul1_policy_override,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    EXL3_AOT_MAX_SMS,
    MixedTrellisRotations,
    _CACHE,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
    warmup_mixed_trellis_route_pack,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe._shared.trellis_codebooks import MUL1
from b12x.moe.fused_moe._impl import _projection_mixed_tile_config


def _sm12x_available() -> bool:
    return (
        torch.cuda.is_available()
        and tuple(torch.cuda.get_device_capability(torch.cuda.current_device()))
        in ((12, 0), (12, 1))
    )


pytestmark = pytest.mark.skipif(
    not _sm12x_available(),
    reason="requires an SM120 (12, 0) or SM121 (12, 1) GPU",
)


@dataclass(frozen=True)
class _ShapeSpec:
    key: str
    family: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    bits: tuple[int, int]
    swiglu_limit: float = 10.0
    activation: str = "silu"


_SHAPES: dict[str, _ShapeSpec] = {
    "glmf_i384": _ShapeSpec(
        key="glmf_i384",
        family="glmf",
        hidden_size=4096,
        intermediate_size=384,
        num_experts=288,
        top_k=8,
        bits=(3, 4),
    ),
    "glmf_i1024": _ShapeSpec(
        key="glmf_i1024",
        family="glmf",
        hidden_size=4096,
        intermediate_size=1024,
        num_experts=288,
        top_k=8,
        bits=(3, 4),
    ),
    "hy4f_i384": _ShapeSpec(
        key="hy4f_i384",
        family="hy4f",
        hidden_size=1536,
        intermediate_size=384,
        num_experts=512,
        top_k=16,
        bits=(4, 5),
    ),
    "hy4f_i768": _ShapeSpec(
        key="hy4f_i768",
        family="hy4f",
        hidden_size=1536,
        intermediate_size=768,
        num_experts=512,
        top_k=16,
        bits=(4, 5),
    ),
}


def _current_cc() -> tuple[int, int]:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (int(props.major), int(props.minor))


def _default_output_dtype(cc: tuple[int, int]) -> str:
    return "bf16" if cc == (12, 1) else "fp32"


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype
    return int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum().item())


def _inspect_launch(launch) -> dict[str, Any]:
    """Extract exact resolved kernel class and policy attributes from compile cache."""
    for ckey, val in _CACHE.items():
        if val.compiled is not launch.compiled:
            continue
        kkey = ckey[2]
        if isinstance(kkey, tuple) and kkey and kkey[0] == "w4a16_mixed_trellis_ws":
            ws_tiles = tuple(int(x) for x in kkey[7])
            assert ws_tiles == (int(launch.fc1_tile_n), int(launch.fc2_tile_n))
            ws_fused = False
            ws_bidir = False
            ws_stream = False
            profile = "default"
            for item in kkey:
                if isinstance(item, tuple) and item:
                    if item[0] == "k4_mul1_ws":
                        profile = str(item[1])
                        ws_bidir = bool(item[3])
                        ws_fused = bool(item[4])
                        ws_stream = bool(item[5])
                    elif item[0] == "ernie_sm121":
                        profile = "ernie55f_sm121"
                        ws_bidir = bool(item[1])
                        ws_fused = bool(item[2])
                        ws_stream = bool(item[3])
                    elif item[0] == "ernie_sm120":
                        profile = "ernie55f_sm120"
            return {
                "kernel_class": "W4A16MixedTrellisWSKernel",
                "ws_tiles": ws_tiles,
                "ws_fused_fc1_act": ws_fused,
                "ws_bidir_claim": ws_bidir,
                "ws_stream_store": ws_stream,
                "policy_profile": profile,
            }

        tail = kkey[-1] if isinstance(kkey, tuple) and kkey else ()
        if isinstance(tail, tuple) and tail:
            if tail[0] == "sm121_k4_decode_persistent_smallm":
                profile = "default"
                for i, tok in enumerate(tail):
                    if tok == "k4_mul1_sm121" and i + 1 < len(tail):
                        profile = str(tail[i + 1])
                    elif tok == "ernie_sm121":
                        profile = "ernie55f_sm121"
                return {
                    "kernel_class": "W4A16MixedTrellisK4Decode",
                    "ws_tiles": None,
                    "ws_fused_fc1_act": False,
                    "ws_bidir_claim": False,
                    "ws_stream_store": False,
                    "policy_profile": profile,
                }
            if tail[0] == "sm120_k4_decode_persistent_smallm":
                profile = "default"
                for i, tok in enumerate(tail):
                    if tok == "k4_mul1_sm120" and i + 1 < len(tail):
                        profile = str(tail[i + 1])
                    elif tok == "ernie_sm120":
                        profile = "ernie55f_sm120"
                return {
                    "kernel_class": "W4A16MixedTrellisSM120K4Decode",
                    "ws_tiles": None,
                    "ws_fused_fc1_act": False,
                    "ws_bidir_claim": False,
                    "ws_stream_store": False,
                    "policy_profile": profile,
                }

        return {
            "kernel_class": "W4A16MixedTrellisKernel",
            "ws_tiles": None,
            "ws_fused_fc1_act": False,
            "ws_bidir_claim": False,
            "ws_stream_store": False,
            "policy_profile": "default",
        }
    raise AssertionError("compiled launch missing from mixed_trellis._CACHE")


def _rand_scales(shape: tuple[int, ...], gen: torch.Generator, device: torch.device) -> torch.Tensor:
    mag = 0.75 + 0.5 * torch.rand(shape, generator=gen)
    sgn = torch.where(torch.rand(shape, generator=gen) < 0.5, -1.0, 1.0)
    return (mag * sgn).to(device=device, dtype=torch.float16).contiguous()


def _make_mixed_tier_bundle(spec: _ShapeSpec, device: torch.device, seed: int) -> dict[str, Any]:
    """Build deterministic two-tier synthetic weights with BOTH tier0 and tier1 active."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_half = spec.top_k // 2
    active_experts = 2 * n_half
    b0, b1 = spec.bits
    inter = spec.intermediate_size
    hidden = spec.hidden_size
    fc1_n = 256 if inter % 256 == 0 else 128
    fc2_n = 256 if hidden % 256 == 0 else 128

    gate_suh = _rand_scales((active_experts, hidden), gen, device)
    up_suh = _rand_scales((active_experts, hidden), gen, device)
    inter_rot = _rand_scales((active_experts, 3 * inter), gen, device)
    down_svh = _rand_scales((active_experts, hidden), gen, device)

    t0 = prepare_trellis256_moe_weights(
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=n_half,
        activation=spec.activation,
        fc1_tile_n=fc1_n,
        fc2_tile_n=fc2_n,
        device=device,
        seed=seed + 11,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=b0,
        codebook=MUL1,
        gate_suh=gate_suh[:n_half],
        up_suh=up_suh[:n_half],
        intermediate_rotations=inter_rot[:n_half],
        down_svh=down_svh[:n_half],
        tile_config=(64, fc1_n, 64, fc2_n),
    )
    t1 = prepare_trellis256_moe_weights(
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=n_half,
        activation=spec.activation,
        fc1_tile_n=fc1_n,
        fc2_tile_n=fc2_n,
        device=device,
        seed=seed + 29,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=b1,
        codebook=MUL1,
        gate_suh=gate_suh[n_half:],
        up_suh=up_suh[n_half:],
        intermediate_rotations=inter_rot[n_half:],
        down_svh=down_svh[n_half:],
        tile_config=(64, fc1_n, 64, fc2_n),
    )

    tiers = [0] * n_half + [1] * n_half
    g2c_active, desc = build_projection_tiered_maps(
        tiers, tiers, tiers, tier_slots=(n_half, n_half), device=device
    )
    g2c_full = torch.full((spec.num_experts,), -1, dtype=torch.int32, device=device)
    g2c_full[:active_experts] = g2c_active

    rotations = MixedTrellisRotations(
        intermediate=inter_rot,
        gate_suh=gate_suh,
        up_suh=up_suh,
        down_svh=down_svh,
    )
    return {
        "spec": spec,
        "tier0": t0,
        "tier1": t1,
        "tier_slots": (n_half, n_half),
        "active_experts": active_experts,
        "global_to_combined": g2c_full,
        "descriptor_map": desc,
        "rotations": rotations,
    }


def _make_inputs_and_routes(
    spec: _ShapeSpec,
    *,
    m: int,
    active_experts: int,
    device: torch.device,
    seed: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((m, spec.hidden_size), generator=gen, dtype=torch.float32) * scale).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    # Every token routes across all active experts (half tier0, half tier1),
    # guaranteeing both bit-width tiers execute on every launch.
    ids_rows = [torch.randperm(active_experts, generator=gen)[: spec.top_k] for _ in range(m)]
    ids = torch.stack(ids_rows).to(device=device, dtype=torch.int32).contiguous()
    w = torch.softmax(torch.randn((m, spec.top_k), generator=gen, dtype=torch.float32), dim=-1).to(
        device=device, dtype=torch.float32
    ).contiguous()
    return x, ids, w


def _compile_and_bind(
    bundle: dict[str, Any],
    *,
    capacity: int,
    warp_specialized: bool,
    output_dtype: str,
    tile_config: tuple[int, int, int, int] | None = None,
    route_block: int | None = None,
    ws_dynamic_tiles: bool = False,
    swiglu_limit: float | None = ...,  # type: ignore[assignment]
    _k4_decode_override: bool | None = None,
):
    spec: _ShapeSpec = bundle["spec"]
    device = bundle["tier0"].w13.device
    props = torch.cuda.get_device_properties(device)
    cc = (int(props.major), int(props.minor))
    workspace_sms = EXL3_AOT_MAX_SMS[cc]
    t0_n, t1_n = bundle["tier_slots"]
    b0, b1 = spec.bits
    block_m = route_block if route_block is not None else (64 if warp_specialized else 8)
    route_slots = route_pack_capacity(
        capacity * spec.top_k, block_m, spec.num_experts, topk=spec.top_k
    )[1]
    route_blocks = (route_slots + block_m - 1) // block_m
    resolved_tile = _projection_mixed_tile_config(
        tile_config,
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        token_count=capacity,
        direct_topk_routes=False,
        activation=spec.activation,
    )
    limit = spec.swiglu_limit if swiglu_limit is ... else swiglu_limit
    launch = compile_mixed_trellis(
        size_m=capacity,
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        tier0_num_experts=t0_n,
        tier1_num_experts=t1_n,
        top_k=spec.top_k,
        route_num_experts=spec.num_experts,
        max_m_blocks=route_blocks,
        sms=workspace_sms,
        workspace_sms=workspace_sms,
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=resolved_tile,
        tier0_bits=b0,
        tier1_bits=b1,
        trellis_codebook=MUL1,
        activation=spec.activation,
        swiglu_limit=limit,
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype=output_dtype,
        route_ids_dtype=torch.int32,
        direct_topk_routes=False,
        warp_specialized=warp_specialized,
        ws_dynamic_tiles=ws_dynamic_tiles if warp_specialized else False,
        _k4_decode_override=_k4_decode_override,
    )
    binding = bind_mixed_trellis(
        bundle["tier0"],
        bundle["tier1"],
        bundle["global_to_combined"],
        bundle["descriptor_map"],
        bundle["rotations"],
        launch,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=workspace_sms)
    warmup_mixed_trellis_route_pack(
        launch,
        buffers,
        expert_map=bundle["global_to_combined"],
    )
    return launch, binding, buffers


@pytest.fixture(scope="module")
def synthetic_bundles() -> dict[str, dict[str, Any]]:
    device = torch.device("cuda", torch.cuda.current_device())
    return {
        key: _make_mixed_tier_bundle(spec, device=device, seed=27800 + idx * 100)
        for idx, (key, spec) in enumerate(_SHAPES.items())
    }


@pytest.mark.parametrize("shape_key", ("glmf_i384", "glmf_i1024", "hy4f_i384", "hy4f_i768"))
def test_k4_mul1_decode_paths_bitwise_and_extreme_clamp(
    synthetic_bundles: dict[str, dict[str, Any]],
    shape_key: str,
) -> None:
    """Verify SM120 3-bit/4-bit and SM121 tier0=3/4 decode policy dispatch & bitwise parity."""
    bundle = synthetic_bundles[shape_key]
    spec: _ShapeSpec = bundle["spec"]
    device = bundle["tier0"].w13.device
    cc = _current_cc()
    out_dtype = _default_output_dtype(cc)
    expected_cls = (
        "W4A16MixedTrellisSM120K4Decode" if cc == (12, 0) else "W4A16MixedTrellisK4Decode"
    )
    expected_profile = f"{spec.family}_mul1_sm{cc[0]}{cc[1]}"

    # cap=1 (persistent M=1) and cap=80 (persistent M=8 + medm prerot M=32)
    cand_m1, b_cand_m1, buf_cand_m1 = _compile_and_bind(
        bundle, capacity=1, warp_specialized=False, output_dtype=out_dtype
    )
    cand_m80, b_cand_m80, buf_cand_m80 = _compile_and_bind(
        bundle, capacity=80, warp_specialized=False, output_dtype=out_dtype
    )
    with k4_mul1_policy_mode("legacy"):
        ctrl_m1, b_ctrl_m1, buf_ctrl_m1 = _compile_and_bind(
            bundle,
            capacity=1,
            warp_specialized=False,
            output_dtype=out_dtype,
            _k4_decode_override=False,
        )
        ctrl_m80, b_ctrl_m80, buf_ctrl_m80 = _compile_and_bind(
            bundle,
            capacity=80,
            warp_specialized=False,
            output_dtype=out_dtype,
            _k4_decode_override=False,
        )
        unclamped_m1, b_unclamped_m1, buf_unclamped_m1 = _compile_and_bind(
            bundle,
            capacity=1,
            warp_specialized=False,
            output_dtype=out_dtype,
            swiglu_limit=None,
            _k4_decode_override=False,
        )

    for launch in (cand_m1, cand_m80):
        info = _inspect_launch(launch)
        assert info["kernel_class"] == expected_cls, info
        assert info["policy_profile"] == expected_profile, info
    for launch in (ctrl_m1, ctrl_m80, unclamped_m1):
        assert _inspect_launch(launch)["kernel_class"] == "W4A16MixedTrellisKernel"

    # Normal-scale & extreme-clamp (well beyond +/-10.0) bitwise checks + decode invariance.
    for scale_idx, scale in enumerate((0.5, 40.0)):
        x32, ids32, w32 = _make_inputs_and_routes(
            spec,
            m=32,
            active_experts=bundle["active_experts"],
            device=device,
            seed=4100 + scale_idx * 97 + spec.intermediate_size,
            scale=scale,
        )
        if scale >= 40.0:
            assert float(x32.abs().max().item()) > 50.0

        out_cand_1 = run_bound_mixed_trellis(x32[:1], w32[:1], ids32[:1], b_cand_m1, buf_cand_m1).clone()
        out_ctrl_1 = run_bound_mixed_trellis(x32[:1], w32[:1], ids32[:1], b_ctrl_m1, buf_ctrl_m1).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_cand_1).all().item()
        assert float(out_cand_1.abs().max().item()) > 0.0
        assert _diff_bytes(out_cand_1, out_ctrl_1) == 0

        if scale >= 40.0:
            out_unclamped_1 = run_bound_mixed_trellis(
                x32[:1], w32[:1], ids32[:1], b_unclamped_m1, buf_unclamped_m1
            ).clone()
            torch.cuda.synchronize(device)
            assert _diff_bytes(out_cand_1, out_unclamped_1) > 0, (
                "extreme-clamp input did not actively trigger swiglu_limit=10.0"
            )

        for live_m in (8, 32):
            out_cand_m = run_bound_mixed_trellis(
                x32[:live_m], w32[:live_m], ids32[:live_m], b_cand_m80, buf_cand_m80
            ).clone()
            out_ctrl_m = run_bound_mixed_trellis(
                x32[:live_m], w32[:live_m], ids32[:live_m], b_ctrl_m80, buf_ctrl_m80
            ).clone()
            torch.cuda.synchronize(device)
            assert torch.isfinite(out_cand_m).all().item()
            assert float(out_cand_m.abs().max().item()) > 0.0
            assert _diff_bytes(out_cand_m, out_ctrl_m) == 0
            # Strict decode bitwise invariance: row 0 at M=8/32 matches M=1 bit-for-bit.
            assert _diff_bytes(out_cand_m[:1], out_cand_1) == 0


@pytest.mark.parametrize(
    ("shape_key", "cap", "live_m"),
    [
        ("glmf_i384", 256, 39),
        ("glmf_i384", 2048, 128),
        ("glmf_i1024", 256, 39),
        ("glmf_i1024", 2048, 128),
        ("hy4f_i384", 256, 67),
        ("hy4f_i384", 1024, 96),
        ("hy4f_i384", 2048, 128),
        ("hy4f_i768", 256, 67),
        ("hy4f_i768", 1024, 96),
        ("hy4f_i768", 2048, 128),
    ],
)
def test_k4_mul1_ws_prefill_paths_bitwise_and_extreme_clamp(
    synthetic_bundles: dict[str, dict[str, Any]],
    shape_key: str,
    cap: int,
    live_m: int,
) -> None:
    """Verify WS prefill policy resolution (tiles, fused_fc1_act, bidir, stream) & bitwise parity."""
    bundle = synthetic_bundles[shape_key]
    spec: _ShapeSpec = bundle["spec"]
    device = bundle["tier0"].w13.device
    cc = _current_cc()
    out_dtype = _default_output_dtype(cc)

    # Caller tile matches production AOT exports: on SM120 hy4f starts from
    # TILE_RTX_MIXED=(64, 128, 64, 256) so policy widens to (192, 256) / (256, 256).
    caller_tile = (64, 128, 64, 256) if (cc == (12, 0) and spec.family == "hy4f") else None

    cand_l, cand_b, cand_buf = _compile_and_bind(
        bundle,
        capacity=cap,
        warp_specialized=True,
        output_dtype=out_dtype,
        tile_config=caller_tile,
        route_block=64,
        ws_dynamic_tiles=False,
    )
    with k4_mul1_policy_mode("legacy"):
        legacy_l, legacy_b, legacy_buf = _compile_and_bind(
            bundle,
            capacity=cap,
            warp_specialized=True,
            output_dtype=out_dtype,
            tile_config=caller_tile,
            route_block=64,
            ws_dynamic_tiles=False,
        )

    info = _inspect_launch(cand_l)
    legacy_info = _inspect_launch(legacy_l)
    assert info["kernel_class"] == "W4A16MixedTrellisWSKernel", info
    assert legacy_info["kernel_class"] == "W4A16MixedTrellisWSKernel", legacy_info
    assert legacy_info["policy_profile"] == "default"
    assert not legacy_info["ws_fused_fc1_act"]
    assert info["policy_profile"] == f"{spec.family}_mul1_sm{cc[0]}{cc[1]}"

    # Expected static policy outcomes on SM120 vs SM121.
    if cc == (12, 1):
        if spec.intermediate_size == 384 and cap < 2048:
            exp_tiles, exp_fused, exp_bidir = (128, 256), True, True
        elif spec.intermediate_size == 384 and cap >= 2048:
            exp_tiles, exp_fused, exp_bidir = (192, 256), False, True
        else:
            exp_tiles, exp_fused, exp_bidir = (256, 256), True, True
        exp_stream = cap >= 1024
    else:
        if spec.family == "glmf":
            if spec.intermediate_size == 384 and cap >= 2048:
                exp_tiles, exp_fused, exp_bidir = (192, 256), False, True
            elif spec.intermediate_size == 384:
                exp_tiles, exp_fused, exp_bidir = (128, 256), False, True
            else:
                exp_tiles, exp_fused, exp_bidir = (256, 256), False, True
            exp_stream = cap >= 1024
        else:
            if spec.intermediate_size == 384:
                exp_tiles, exp_fused, exp_bidir, exp_stream = (192, 256), False, False, False
            else:
                exp_tiles, exp_fused, exp_bidir = (256, 256), True, True
                exp_stream = cap >= 1024

    assert info["ws_tiles"] == exp_tiles, f"{shape_key} cap={cap} cc={cc}: {info}"
    assert info["ws_fused_fc1_act"] is exp_fused, f"{shape_key} cap={cap} cc={cc}: {info}"
    assert info["ws_bidir_claim"] is exp_bidir, f"{shape_key} cap={cap} cc={cc}: {info}"
    assert info["ws_stream_store"] is exp_stream, f"{shape_key} cap={cap} cc={cc}: {info}"

    # Optional cooperative control on cap=256 so WS is also verified against cooperative.
    coop = None
    if cap == 256:
        with k4_mul1_policy_mode("legacy"):
            coop = _compile_and_bind(
                bundle,
                capacity=cap,
                warp_specialized=False,
                output_dtype=out_dtype,
                route_block=64,
                _k4_decode_override=False,
            )
        assert _inspect_launch(coop[0])["kernel_class"] == "W4A16MixedTrellisKernel"

    for scale_idx, scale in enumerate((0.5, 40.0)):
        x, ids, w = _make_inputs_and_routes(
            spec,
            m=live_m,
            active_experts=bundle["active_experts"],
            device=device,
            seed=6200 + cap + scale_idx * 131 + spec.intermediate_size,
            scale=scale,
        )
        if scale >= 40.0:
            assert float(x.abs().max().item()) > 50.0

        out_cand = run_bound_mixed_trellis(x, w, ids, cand_b, cand_buf).clone()
        out_legacy = run_bound_mixed_trellis(x, w, ids, legacy_b, legacy_buf).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_cand).all().item()
        assert float(out_cand.abs().max().item()) > 0.0
        assert _diff_bytes(out_cand, out_legacy) == 0

        if coop is not None:
            out_coop = run_bound_mixed_trellis(x, w, ids, coop[1], coop[2]).clone()
            torch.cuda.synchronize(device)
            assert _diff_bytes(out_cand, out_coop) == 0


@pytest.mark.parametrize("shape_key", ("glmf_i384", "glmf_i1024"))
def test_k4_mul1_ws_fused_clamped_swiglu_tile128_and_tile256(
    synthetic_bundles: dict[str, dict[str, Any]],
    shape_key: str,
) -> None:
    """Verify both tile-128 and tile-256 fused clamped-SwiGLU actively clamp at 10.0 on SM120 & SM121."""
    bundle = synthetic_bundles[shape_key]
    spec: _ShapeSpec = bundle["spec"]
    device = bundle["tier0"].w13.device
    cc = _current_cc()
    out_dtype = _default_output_dtype(cc)

    # On SM121 both glmf_i384 (cap=256, tile-128) and glmf_i1024 (cap=256, tile-256)
    # fuse under default policy. On SM120 glmf_i1024 fuses under default policy at
    # cap=4096, and glmf_i384 exercises tile-128 fused under explicit policy override.
    if cc == (12, 0) and shape_key == "glmf_i1024":
        cap = 4096
        ws_override = None
    elif cc == (12, 0) and shape_key == "glmf_i384":
        cap = 256
        ws_override = {"fused_fc1_act": True}
    else:
        cap = 256
        ws_override = None

    live_m = 39
    with k4_mul1_policy_override(ws=ws_override):
        fused_l, fused_b, fused_buf = _compile_and_bind(
            bundle,
            capacity=cap,
            warp_specialized=True,
            output_dtype=out_dtype,
            route_block=64,
        )
    with k4_mul1_policy_mode("legacy"):
        coop_l, coop_b, coop_buf = _compile_and_bind(
            bundle,
            capacity=cap,
            warp_specialized=False,
            output_dtype=out_dtype,
            route_block=64,
            _k4_decode_override=False,
        )
        unclamped_l, unclamped_b, unclamped_buf = _compile_and_bind(
            bundle,
            capacity=cap,
            warp_specialized=False,
            output_dtype=out_dtype,
            route_block=64,
            swiglu_limit=None,
            _k4_decode_override=False,
        )

    exp_tiles = (128, 256) if shape_key == "glmf_i384" else (256, 256)
    info = _inspect_launch(fused_l)
    assert info["kernel_class"] == "W4A16MixedTrellisWSKernel", info
    assert info["ws_tiles"] == exp_tiles, info
    assert info["ws_fused_fc1_act"] is True, info
    assert info["ws_bidir_claim"] is True, info
    assert _inspect_launch(coop_l)["kernel_class"] == "W4A16MixedTrellisKernel"
    assert _inspect_launch(unclamped_l)["kernel_class"] == "W4A16MixedTrellisKernel"

    x_ext, ids_ext, w_ext = _make_inputs_and_routes(
        spec,
        m=live_m,
        active_experts=bundle["active_experts"],
        device=device,
        seed=8900 + spec.intermediate_size,
        scale=40.0,
    )
    assert float(x_ext.abs().max().item()) > 50.0

    out_fused = run_bound_mixed_trellis(x_ext, w_ext, ids_ext, fused_b, fused_buf).clone()
    out_coop = run_bound_mixed_trellis(x_ext, w_ext, ids_ext, coop_b, coop_buf).clone()
    out_unclamped = run_bound_mixed_trellis(
        x_ext, w_ext, ids_ext, unclamped_b, unclamped_buf
    ).clone()
    torch.cuda.synchronize(device)

    assert torch.isfinite(out_fused).all().item()
    assert float(out_fused.abs().max().item()) > 0.0
    assert _diff_bytes(out_fused, out_coop) == 0
    assert _diff_bytes(out_fused, out_unclamped) > 0, (
        f"{shape_key}: extreme-clamp input did not actively trigger swiglu_limit=10.0"
    )
