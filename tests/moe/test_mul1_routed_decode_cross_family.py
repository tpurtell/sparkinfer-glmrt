"""CPU, offline SM120 cuobjdump, and GPU tests for cross-family SM120 MUL1 routed decode (#912 Wave 3b).

Covers:
- MUL1 bit widths K in {2, 2.5 (25), 3, 4, 5} across mixed and uniform tiers.
- Target family geometries: qwen4_moe, hy4, v41_dspark, hy4_flash, glm5_flash,
  ernie55_flash, ling3, and DeepSeek-V4.1 k2p53 (100% invariance).
- Activations: silu (unclamped), silu (clamped), silu_post_clamp, situ.
- Output dtypes: fp32 and bf16.
- Native live_rows=True (0..=128 bucketed CUDA graph decode with poisoned tails).
- Explicit opt-in dispatch preserving 74c3fe65 default policy and fail-closed validation.
- Offline SM120 cuobjdump zero-spill audit (STACK=0, LOCAL=0, LDL=0, STL=0) on pure CPU.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
    normalize_swiglu_limit_for_activation,
)
from b12x.moe._shared.kernels.w4a16 import kernel as w4a16
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as _mt_mod
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe._shared.kernels.w4a16.v41_mul1_n128_k64 import (
    SM120_MUL1_DECODE_SUPPORTED_BITS,
    W4A16MixedTrellisV41Mul1SM120Decode,
    _smem_layout_n128_k64,
    sm120_mul1_routed_decode_override,
)
from b12x.moe._shared.trellis_codebooks import (
    MUL1_K2P5_BITS,
    MUL1_MULTIPLIER,
    trellis_tile_u32,
)
from tests.moe.test_v41_mul1_decode import (
    _had128_apply_f64,
    _make_projection_bundle,
    _reconstruct_projection_f16,
)

ROOT = Path(__file__).resolve().parents[2]

# Cross-family audit matrix:
# (label, H, I, route_E, top_k, (b0, b1), activation, swiglu_limit, out_dtype, live_rows, use_override)
CROSS_FAMILY_AUDIT_SHAPES = (
    ("qwen4_moe_k45", 2048, 512, 256, 8, (4, 5), "silu", None, "bf16", False, True),
    ("qwen4_moe_k23", 2048, 512, 256, 8, (2, 3), "silu", None, "bf16", False, True),
    ("hy4_k45", 6144, 2048, 256, 8, (4, 5), "silu", None, "fp32", False, True),
    ("v41_dspark_k34", 5120, 2304, 128, 3, (3, 4), "silu", 10.0, "fp32", False, True),
    ("hy4_flash_k45_exact", 1536, 1536, 512, 16, (4, 5), "silu", None, "fp32", False, True),
    ("hy4_flash_k45_live", 1536, 1536, 512, 16, (4, 5), "silu", None, "fp32", True, True),
    ("glm5_flash_k34", 4096, 2048, 288, 8, (3, 4), "silu", None, "fp32", False, True),
    ("ernie55_flash_k45_situ", 2048, 2048, 512, 10, (4, 5), "situ", None, "fp32", False, True),
    ("ling3_k45", 4096, 1280, 512, 8, (4, 5), "silu", None, "bf16", False, True),
    ("k35_postclamp", 2048, 512, 256, 8, (3, 5), "silu_post_clamp", 10.0, "bf16", False, True),
    ("v41_k2p53_i1152", 5120, 1152, 384, 6, (25, 3), "silu", 10.0, "fp32", False, False),
    ("v41_k2p53_i2304", 5120, 2304, 384, 6, (25, 3), "silu", 10.0, "fp32", False, False),
    ("v41_k2p53_i1152_live", 5120, 1152, 384, 6, (25, 3), "silu", 10.0, "fp32", True, False),
)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("SM120 CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev) != (12, 0):
        pytest.skip("SM120 (compute 12.0) required")
    return dev


def _tile_cfg_for(hidden: int, inter: int) -> tuple[int, int, int, int]:
    tile_n = 256 if (inter % 256 == 0 and hidden % 256 == 0 and inter >= 2048) else 128
    return (64, tile_n, 64, tile_n)


def _reference_cross_family_moe_f64(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    mapping: torch.Tensor,
    gate_w_f16: list[torch.Tensor],
    up_w_f16: list[torch.Tensor],
    down_w_f16: list[torch.Tensor],
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    inter_rot: torch.Tensor,
    down_svh: torch.Tensor,
    *,
    activation: str = "silu",
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    m, hidden = x_bf16.shape
    inter = gate_w_f16[0].shape[1]
    x_f64 = x_bf16.detach().cpu().to(torch.float64)
    raw_ids = topk_ids.detach().cpu().to(torch.int64)
    map_cpu = mapping.detach().cpu().to(torch.int64)
    route_num_experts = int(map_cpu.numel())
    in_range = (raw_ids >= 0) & (raw_ids < route_num_experts)
    mapped_ids = torch.full_like(raw_ids, -1)
    mapped_ids[in_range] = map_cpu[raw_ids[in_range]]

    wts_cpu = topk_weights.detach().cpu().to(torch.float64)
    g_suh = gate_suh.detach().cpu().to(torch.float64)
    u_suh = up_suh.detach().cpu().to(torch.float64)
    irot = inter_rot.detach().cpu().to(torch.float64)
    d_svh = down_svh.detach().cpu().to(torch.float64)

    out = torch.zeros((m, hidden), dtype=torch.float64)
    act_kind = str(activation).strip().lower()
    swiglu_limit = normalize_swiglu_limit_for_activation(act_kind, swiglu_limit)
    for e in range(len(gate_w_f16)):
        mask = mapped_ids == e
        if not bool(mask.any()):
            continue
        rows_idx, slots_idx = mask.nonzero(as_tuple=True)
        xr = x_f64[rows_idx]
        xg = _had128_apply_f64(xr * g_suh[e])
        xu = _had128_apply_f64(xr * u_suh[e])
        g_pre = xg @ gate_w_f16[e].to(torch.float64)
        u_pre = xu @ up_w_f16[e].to(torch.float64)
        g_rot = _had128_apply_f64(g_pre) * irot[e, :inter]
        u_rot = _had128_apply_f64(u_pre) * irot[e, inter : 2 * inter]
        if act_kind == "situ":
            beta = float(SITU_DEFAULT_BETA)
            lin_beta = float(SITU_DEFAULT_LINEAR_BETA)
            act = (
                beta
                * torch.tanh(g_rot / beta)
                * torch.sigmoid(g_rot)
                * lin_beta
                * torch.tanh(u_rot / lin_beta)
            )
        elif act_kind == "silu_post_clamp":
            assert swiglu_limit is not None
            lim = float(swiglu_limit)
            u_rot = torch.clamp(u_rot, min=-lim, max=lim)
            act = torch.clamp(g_rot * torch.sigmoid(g_rot), max=lim) * u_rot
        else:
            if swiglu_limit is not None:
                lim = float(swiglu_limit)
                g_rot = torch.clamp(g_rot, max=lim)
                u_rot = torch.clamp(u_rot, min=-lim, max=lim)
            act = g_rot * torch.sigmoid(g_rot) * u_rot
        act_in = _had128_apply_f64(act * irot[e, 2 * inter : 3 * inter])
        d_pre = act_in @ down_w_f16[e].to(torch.float64)
        d_out = _had128_apply_f64(d_pre) * d_svh[e]
        out.index_add_(0, rows_idx, d_out * wts_cpu[rows_idx, slots_idx].unsqueeze(1))
    return out.to(torch.float32)


def _build_mul1_fixture(
    *,
    hidden: int,
    intermediate: int,
    tier_bits: tuple[int, int],
    activation: str,
    device: torch.device,
    seed: int,
    num_experts: int,
    route_num_experts: int,
    decode_dense: bool = True,
    assign: str = "mixed",
):
    tile_cfg = _tile_cfg_for(hidden, intermediate)
    if assign == "mixed":
        g_tiers = tuple(i % 2 for i in range(num_experts))
        u_tiers = tuple((i + 1) % 2 for i in range(num_experts))
        d_tiers = tuple(1 if i % 3 == 0 else 0 for i in range(num_experts))
    elif assign == "tier0_only":
        g_tiers = (0,) * num_experts
        u_tiers = (0,) * num_experts
        d_tiers = (0,) * num_experts
    elif assign == "tier1_only":
        g_tiers = (1,) * num_experts
        u_tiers = (1,) * num_experts
        d_tiers = (1,) * num_experts
    else:
        raise ValueError(f"Unknown assign mode: {assign}")

    rng = np.random.default_rng(seed)
    gate_t, up_t, down_t = [], [], []
    g_suhs, u_suhs, g_svhs, u_svhs, d_suhs, d_svhs = [], [], [], [], [], []
    g_dense, u_dense, d_dense = [], [], []

    for e in range(num_experts):
        gb = tier_bits[g_tiers[e]]
        ub = tier_bits[u_tiers[e]]
        db = tier_bits[d_tiers[e]]
        gt, gsuh, gsvh = _make_projection_bundle(hidden, intermediate, gb, rng=rng, device=device)
        ut, usuh, usvh = _make_projection_bundle(hidden, intermediate, ub, rng=rng, device=device)
        dt, dsuh, dsvh = _make_projection_bundle(intermediate, hidden, db, rng=rng, device=device)
        gate_t.append(gt)
        up_t.append(ut)
        down_t.append(dt)
        g_suhs.append(gsuh)
        u_suhs.append(usuh)
        g_svhs.append(gsvh)
        u_svhs.append(usvh)
        d_suhs.append(dsuh)
        d_svhs.append(dsvh)
        if decode_dense:
            g_dense.append(_reconstruct_projection_f16(gt, gb))
            u_dense.append(_reconstruct_projection_f16(ut, ub))
            d_dense.append(_reconstruct_projection_f16(dt, db))

    tier_objs = []
    tier_slot_counts = []
    gate_counts = []
    up_counts = []
    for tid, b in enumerate(tier_bits):
        g_idx = [e for e in range(num_experts) if g_tiers[e] == tid]
        u_idx = [e for e in range(num_experts) if u_tiers[e] == tid]
        d_idx = [e for e in range(num_experts) if d_tiers[e] == tid]
        slots = max(len(g_idx), len(u_idx), len(d_idx), 1)
        tier_slot_counts.append(slots)
        gate_counts.append(len(g_idx))
        up_counts.append(len(u_idx))
        tile_i16 = 2 * trellis_tile_u32(b)
        if g_idx or u_idx:
            planes = [gate_t[e] for e in g_idx] + [up_t[e] for e in u_idx]
            w13_flat = torch.stack(planes, dim=0).contiguous().view(torch.int32).reshape(-1)
        else:
            w13_flat = torch.zeros(
                (1, hidden // 16, intermediate // 16, tile_i16),
                dtype=torch.int16,
                device=device,
            ).view(torch.int32).reshape(-1)
        if d_idx:
            w2_i16 = torch.stack([down_t[e] for e in d_idx], dim=0).contiguous()
        else:
            w2_i16 = torch.zeros(
                (1, intermediate // 16, hidden // 16, tile_i16),
                dtype=torch.int16,
                device=device,
            )
        shell = prepare_trellis256_moe_weights(
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_experts=slots,
            activation=activation,
            fc1_tile_n=tile_cfg[1],
            fc2_tile_n=tile_cfg[3],
            device=device,
            seed=seed + tid,
            params_dtype=torch.float16,
            w13_layout="trellis_t256_proj",
            trellis_bits=b,
            mul1=MUL1_MULTIPLIER,
            tile_config=tile_cfg,
        )
        tier_objs.append(
            replace(
                shell,
                w13=w13_flat,
                w2=w2_i16.view(torch.int32).reshape(-1),
                w2_global_scale=torch.ones(
                    (max(len(d_idx), 1),), dtype=torch.float32, device=device
                ),
            )
        )

    total_slots = sum(tier_slot_counts)

    def _pad_rows(rows: list[torch.Tensor]) -> torch.Tensor:
        t = torch.stack(rows, dim=0).contiguous()
        if t.shape[0] < total_slots:
            pad = torch.ones(
                (total_slots - t.shape[0], *t.shape[1:]),
                dtype=t.dtype,
                device=t.device,
            )
            t = torch.cat((t, pad), dim=0).contiguous()
        return t

    rotations = MixedTrellisRotations(
        intermediate=torch.cat(
            (_pad_rows(g_svhs), _pad_rows(u_svhs), _pad_rows(d_suhs)), dim=1
        ).contiguous(),
        gate_suh=_pad_rows(g_suhs),
        up_suh=_pad_rows(u_suhs),
        down_svh=_pad_rows(d_svhs),
    )
    mapping, descriptor = build_projection_tiered_maps(
        g_tiers,
        u_tiers,
        d_tiers,
        tier_slots=(tier_slot_counts[0], tier_slot_counts[1]),
        device=device,
    )
    if route_num_experts > num_experts:
        full_map = torch.full((route_num_experts,), -1, dtype=torch.int32, device=device)
        full_map[:num_experts] = mapping
        mapping = full_map
    return (
        tier_objs,
        mapping,
        descriptor,
        rotations,
        tuple(tier_slot_counts),
        tuple(gate_counts),
        tuple(up_counts),
        g_dense,
        u_dense,
        d_dense,
        tile_cfg,
    )


# ---------------------------------------------------------------------------
# 1. Pure-CPU validation, SMEM budget, cache keys, and dispatch policy checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,hidden,inter,route_e,top_k,bits,act,limit,out_dt,live_rows,_ovr",
    CROSS_FAMILY_AUDIT_SHAPES,
)
def test_mul1_routed_decode_cross_family_class_invariants_cpu(
    label: str,
    hidden: int,
    inter: int,
    route_e: int,
    top_k: int,
    bits: tuple[int, int],
    act: str,
    limit: float | None,
    out_dt: str,
    live_rows: bool,
    _ovr: bool,
) -> None:
    """Verify every cross-family shape fits 4 CTAs/SM SMEM, computes valid split-K/rot_splits, and isolates cache keys."""
    del out_dt, _ovr
    tile_cfg = _tile_cfg_for(hidden, inter)
    common = dict(
        size_m=128,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=top_k,
        activation=act,
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=tile_cfg[1],
        fc1_tile_k=tile_cfg[0],
        fc2_tile_n=tile_cfg[3],
        fc2_tile_k=tile_cfg[2],
        moe_block_size=8,
        max_m_blocks=max_packed_route_slots(128 * top_k, 8, route_e) // 8,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_codebook="mul1",
        swiglu_limit=limit,
        intermediate_rotation=True,
        full_rotation=True,
        workspace_sms=188,
        rotation_input_dtype="bf16",
        schedule_whole_tiles=True,
    )
    driver = w4a16.W4A16FusedMoeKernel(num_experts=16, trellis_bits=bits[0], **common)
    tier0 = w4a16.W4A16FusedMoeKernel(num_experts=8, trellis_bits=bits[0], **common)
    tier1 = w4a16.W4A16FusedMoeKernel(num_experts=8, trellis_bits=bits[1], **common)
    kernel = W4A16MixedTrellisV41Mul1SM120Decode(
        driver=driver, tier0=tier0, tier1=tier1, live_rows=live_rows
    )

    assert (kernel.b0, kernel.b1) == bits, label
    assert kernel.live_rows is live_rows, label
    assert kernel.persistent_ctas_per_sm == 4, f"{label}: expected 4 CTAs/SM"
    assert kernel.shared_words * 4 <= 24576, f"{label}: smem {kernel.shared_words * 4}B > 24576B"
    assert (kernel.shared_words * 4 + 1024) * 4 <= 102400, label
    assert 1 <= kernel.rot_splits <= 16, label
    assert kernel.fc2_scratch_min_bytes > 0, label

    # Live-rows toggle must change __cache_key__ cleanly.
    kernel_other = W4A16MixedTrellisV41Mul1SM120Decode(
        driver=driver, tier0=tier0, tier1=tier1, live_rows=not live_rows
    )
    assert kernel.__cache_key__ != kernel_other.__cache_key__, label

    # V4.1 k2p53 invariants must match 74c3fe65 exactly.
    if label == "v41_k2p53_i1152":
        assert kernel.fc1_split_k == 2
        assert kernel.rot_splits == 10
        assert kernel.shared_words * 4 == 18048
    elif label == "v41_k2p53_i2304":
        assert kernel.fc1_split_k == 1
        assert kernel.rot_splits == 10
        assert kernel.shared_words * 4 == 18048


def test_mul1_routed_decode_smem_all_bit_pairs_and_fail_closed_cpu() -> None:
    """Verify SMEM 4-CTA/SM fit for all K in {2, 25, 3, 4, 5} pairs and fail-closed rejections."""
    for b0 in sorted(SM120_MUL1_DECODE_SUPPORTED_BITS):
        for b1 in sorted(SM120_MUL1_DECODE_SUPPORTED_BITS):
            _, _, _, _, _, words = _smem_layout_n128_k64(b0, b1, 3, 3, 4, 16, 2304)
            assert (words * 4 + 1024) * 4 <= 102400, f"({b0}, {b1}) exceeded 4 CTAs/SM SMEM"

    def _make_sub(bits=(4, 5), hidden=2048, inter=512, top_k=8, size_m=16, act="silu", cb="mul1"):
        common = dict(
            size_m=size_m,
            hidden_size=hidden,
            intermediate_size=inter,
            top_k=top_k,
            activation=act,
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            fc1_tile_n=128,
            fc1_tile_k=64,
            fc2_tile_n=128,
            fc2_tile_k=64,
            moe_block_size=8,
            max_m_blocks=max_packed_route_slots(size_m * top_k, 8, 64) // 8,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_codebook=cb,
            swiglu_limit=None,
            intermediate_rotation=True,
            full_rotation=True,
            workspace_sms=188,
            rotation_input_dtype="bf16",
            schedule_whole_tiles=True,
        )
        return (
            w4a16.W4A16FusedMoeKernel(num_experts=16, trellis_bits=bits[0], **common),
            w4a16.W4A16FusedMoeKernel(num_experts=8, trellis_bits=bits[0], **common),
            w4a16.W4A16FusedMoeKernel(num_experts=8, trellis_bits=bits[1], **common),
        )

    # Reject unsupported bits (K=6), non-MUL1 codebook (MCG), size_m > 128, and top_k > 32.
    for kwargs in (
        dict(bits=(4, 6)),
        dict(cb="mcg"),
        dict(size_m=129),
        dict(top_k=33),
    ):
        d, t0, t1 = _make_sub(**kwargs)
        with pytest.raises(ValueError, match="W4A16MixedTrellisV41Mul1SM120Decode"):
            W4A16MixedTrellisV41Mul1SM120Decode(driver=d, tier0=t0, tier1=t1)

    # Odd rot_nblk (H=384 -> rot_nblk=3) must force fc1_split_k=1 cleanly.
    d_odd, t0_odd, t1_odd = _make_sub(hidden=384, inter=256)
    k_odd = W4A16MixedTrellisV41Mul1SM120Decode(driver=d_odd, tier0=t0_odd, tier1=t1_odd)
    assert k_odd.fc1_split_k == 1
    assert k_odd.rot_splits == 1


def test_mul1_routed_decode_default_policy_preserved_and_optin_dispatch_cpu(monkeypatch) -> None:
    """Verify 74c3fe65 default dispatch is untouched while explicit opt-in selects SM120 MUL1 routed decode."""
    from b12x._lib.aot_target import TARGETS
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8 as _ws_mod

    selected: list[str] = []

    def fake_compile(kernel, *args, **kwargs):
        del args, kwargs
        selected.append(type(kernel).__name__)
        return SimpleNamespace(kernel_cls=type(kernel).__name__)

    sentinel_sum_off = SimpleNamespace(
        full_rotation_output_dtype="bf16", live_rows=False, compiled=object()
    )
    sentinel_sum_on = SimpleNamespace(
        full_rotation_output_dtype="fp32", live_rows=True, compiled=object()
    )

    monkeypatch.setattr(_mt_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_mt_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_mt_mod.torch.cuda, "get_device_capability", lambda dev=0: (12, 0))
    monkeypatch.setattr(_mt_mod.torch.cuda, "get_device_properties", lambda dev=0: TARGETS["sm120"])
    monkeypatch.setattr(_ws_mod, "_resolve_target_cc", lambda: (12, 0))
    monkeypatch.setattr(_mt_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_mt_mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(
        _mt_mod,
        "_trellis256_execution_lut",
        lambda device, cb: torch.zeros((16,), dtype=torch.uint8),
    )
    monkeypatch.setattr(
        _mt_mod,
        "compile_w4a16_topk_sum",
        lambda **kw: sentinel_sum_on if kw.get("live_rows") else sentinel_sum_off,
    )
    from b12x.moe._shared.kernels.w4a16 import routed_topk_sum as _routed_sum_mod

    monkeypatch.setattr(
        _routed_sum_mod,
        "compile_routed_topk_sum",
        lambda **kw: SimpleNamespace(
            full_rotation_output_dtype=kw.get("full_rotation_output_dtype", "bf16"),
            live_rows=bool(kw.get("live_rows", False)),
            compiled=object(),
        ),
    )
    monkeypatch.setattr(_mt_mod, "_CACHE", {})

    base_kw = dict(
        size_m=64,
        hidden_size=2048,
        intermediate_size=512,
        tier0_num_experts=8,
        tier1_num_experts=8,
        route_num_experts=256,
        top_k=8,
        max_m_blocks=max_packed_route_slots(64 * 8, 8, 256) // 8,
        sms=188,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        activation="silu",
        swiglu_limit=None,
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        warp_specialized=False,
    )

    # 1. Default policy: (4, 5) cap=64 still routes to W4A16MixedTrellisSM120K4Decode (74c3fe65 unchanged).
    res_default = compile_mixed_trellis(**base_kw)
    assert selected[-1] == "W4A16MixedTrellisSM120K4Decode"
    assert res_default.v41_mul1_inline_route_pack is False

    # 2. Explicit opt-in kwarg routes to W4A16MixedTrellisV41Mul1SM120Decode.
    res_optin = compile_mixed_trellis(**base_kw, _mul1_routed_decode_override=True, live_rows=True)
    assert selected[-1] == "W4A16MixedTrellisV41Mul1SM120Decode"
    assert res_optin.v41_mul1_inline_route_pack is True
    assert res_optin.live_rows is True
    assert res_optin.topk_sum.live_rows is True

    # 3. Context manager opt-in routes cleanly too (including tile_k=128).
    with sm120_mul1_routed_decode_override(True):
        res_ctx = compile_mixed_trellis(
            **{**base_kw, "force_tile_config": (128, 128, 128, 128)}, live_rows=False
        )
    assert selected[-1] == "W4A16MixedTrellisV41Mul1SM120Decode"
    assert res_ctx.v41_mul1_inline_route_pack is True
    assert res_ctx.live_rows is False

    # 4. Fail-closed when override=True is paired with unsupported features (compact_weights / K=6 / WS).
    with pytest.raises(ValueError, match="compact_weights"):
        compile_mixed_trellis(**base_kw, compact_weights=True, _mul1_routed_decode_override=True)
    with pytest.raises(ValueError, match="tier1_bits=6"):
        compile_mixed_trellis(
            **{**base_kw, "tier1_bits": 6}, _mul1_routed_decode_override=True
        )
    with pytest.raises(ValueError, match="warp_specialized"):
        compile_mixed_trellis(
            **{**base_kw, "warp_specialized": True}, _mul1_routed_decode_override=True
        )


def test_mul1_routed_decode_override_resolution_and_sm121_ws_fail_closed_cpu(
    monkeypatch,
) -> None:
    """Verify effective override resolution (explicit vs ContextVar) runs before validation
    and competing branches (WS, ungated, SM121 K4, SM121 Kimi TP6) without regressing defaults."""
    from b12x._lib.aot_target import TARGETS
    from b12x.moe._shared.kernels.w4a16 import routed_topk_sum as _routed_sum_mod
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8 as _ws_mod

    selected: list[str] = []
    target_cc = [(12, 0)]

    def fake_compile(kernel, *args, **kwargs):
        del args, kwargs
        selected.append(type(kernel).__name__)
        return SimpleNamespace(kernel_cls=type(kernel).__name__)

    monkeypatch.setattr(_mt_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_mt_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        _mt_mod.torch.cuda, "get_device_capability", lambda dev=0: target_cc[0]
    )
    monkeypatch.setattr(
        _mt_mod.torch.cuda,
        "get_device_properties",
        lambda dev=0: TARGETS["sm121" if target_cc[0] == (12, 1) else "sm120"],
    )
    monkeypatch.setattr(_ws_mod, "_resolve_target_cc", lambda: target_cc[0])
    monkeypatch.setattr(_mt_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_mt_mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(
        _mt_mod,
        "_trellis256_execution_lut",
        lambda device, cb: torch.zeros((16,), dtype=torch.uint8),
    )
    monkeypatch.setattr(
        _mt_mod,
        "compile_w4a16_topk_sum",
        lambda **kw: SimpleNamespace(
            full_rotation_output_dtype=kw.get("full_rotation_output_dtype", "bf16"),
            live_rows=bool(kw.get("live_rows", False)),
            compiled=object(),
        ),
    )
    monkeypatch.setattr(
        _routed_sum_mod,
        "compile_routed_topk_sum",
        lambda **kw: SimpleNamespace(
            full_rotation_output_dtype=kw.get("full_rotation_output_dtype", "bf16"),
            live_rows=bool(kw.get("live_rows", False)),
            compiled=object(),
        ),
    )
    monkeypatch.setattr(_mt_mod, "_CACHE", {})

    base_sm120 = dict(
        size_m=64,
        hidden_size=2048,
        intermediate_size=512,
        tier0_num_experts=8,
        tier1_num_experts=8,
        route_num_experts=256,
        top_k=8,
        max_m_blocks=max_packed_route_slots(64 * 8, 8, 256) // 8,
        sms=188,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        activation="silu",
        swiglu_limit=None,
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        warp_specialized=False,
    )

    # 1. WS dispatch: context override True must fail closed identically to explicit True,
    #    while default None and explicit False overriding context True still select WS.
    ws_kw = {
        **base_sm120,
        "warp_specialized": True,
        "moe_block_size": 32,
        "max_m_blocks": max_packed_route_slots(64 * 8, 32, 256) // 32,
    }
    with pytest.raises(ValueError, match="warp_specialized"):
        compile_mixed_trellis(**ws_kw, _mul1_routed_decode_override=True)
    with sm120_mul1_routed_decode_override(True):
        with pytest.raises(ValueError, match="warp_specialized"):
            compile_mixed_trellis(**ws_kw)
        compile_mixed_trellis(**ws_kw, _mul1_routed_decode_override=False)
        assert selected[-1] == "W4A16MixedTrellisWSKernel"
    compile_mixed_trellis(**ws_kw)
    assert selected[-1] == "W4A16MixedTrellisWSKernel"

    # 2. Ungated relu2: context override True must fail closed identically to explicit True.
    ungated_kw = {**base_sm120, "activation": "relu2"}
    with pytest.raises(ValueError, match="ungated"):
        compile_mixed_trellis(**ungated_kw, _mul1_routed_decode_override=True)
    with sm120_mul1_routed_decode_override(True):
        with pytest.raises(ValueError, match="ungated"):
            compile_mixed_trellis(**ungated_kw)

    # 3. SM120 unsupported coop configs: context True fails closed identically to explicit True,
    #    and explicit False overrides context True to preserve default SM120 K4 dispatch.
    with sm120_mul1_routed_decode_override(True):
        with pytest.raises(ValueError, match="compact_weights"):
            compile_mixed_trellis(**base_sm120, compact_weights=True)
        with pytest.raises(ValueError, match="tier1_bits=6"):
            compile_mixed_trellis(**{**base_sm120, "tier1_bits": 6})
        compile_mixed_trellis(**base_sm120, _mul1_routed_decode_override=False)
        assert selected[-1] == "W4A16MixedTrellisSM120K4Decode"

    # 4. SM121 K4 decode geometry (Hy4-flash TP2): default keeps W4A16MixedTrellisK4Decode;
    #    BOTH SM120 explicit True and SM120 context True fail closed on target_cc=(12, 1),
    #    while SM121 explicit True and SM121 context True fail closed on SM120 and select
    #    W4A16MixedTrellisV41Mul1SM121Decode on SM121.
    from b12x.moe._shared.kernels.w4a16.v41_mul1_decode import (
        sm121_mul1_routed_decode_override,
    )

    with pytest.raises(ValueError, match=r"target_cc=\(12, 0\) != \(12, 1\)"):
        compile_mixed_trellis(**base_sm120, _sm121_mul1_routed_decode_override=True)
    with sm121_mul1_routed_decode_override(True):
        with pytest.raises(ValueError, match=r"target_cc=\(12, 0\) != \(12, 1\)"):
            compile_mixed_trellis(**base_sm120)

    target_cc[0] = (12, 1)
    monkeypatch.setattr(_mt_mod, "_CACHE", {})
    sm121_k4_kw = dict(
        size_m=64,
        hidden_size=1536,
        intermediate_size=768,
        tier0_num_experts=8,
        tier1_num_experts=8,
        route_num_experts=512,
        top_k=16,
        max_m_blocks=max_packed_route_slots(64 * 16, 8, 512) // 8,
        sms=48,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        activation="silu",
        swiglu_limit=None,
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        warp_specialized=False,
    )
    res_default = compile_mixed_trellis(**sm121_k4_kw)
    assert selected[-1] == "W4A16MixedTrellisK4Decode"
    assert not res_default.v41_mul1_inline_route_pack
    with pytest.raises(ValueError, match=r"target_cc=\(12, 1\) != \(12, 0\)"):
        compile_mixed_trellis(**sm121_k4_kw, _mul1_routed_decode_override=True)
    res_explicit = compile_mixed_trellis(**sm121_k4_kw, _sm121_mul1_routed_decode_override=True)
    assert selected[-1] == "W4A16MixedTrellisV41Mul1SM121Decode"
    assert res_explicit.v41_mul1_inline_route_pack
    with sm121_mul1_routed_decode_override(True):
        monkeypatch.setattr(_mt_mod, "_CACHE", {})
        res_ctx = compile_mixed_trellis(**sm121_k4_kw)
        assert selected[-1] == "W4A16MixedTrellisV41Mul1SM121Decode"
        assert res_ctx.v41_mul1_inline_route_pack
        monkeypatch.setattr(_mt_mod, "_CACHE", {})
        res_off = compile_mixed_trellis(**sm121_k4_kw, _sm121_mul1_routed_decode_override=False)
        assert selected[-1] == "W4A16MixedTrellisK4Decode"
        assert not res_off.v41_mul1_inline_route_pack
    with sm120_mul1_routed_decode_override(True):
        with pytest.raises(ValueError, match=r"target_cc=\(12, 1\) != \(12, 0\)"):
            compile_mixed_trellis(**sm121_k4_kw)
        monkeypatch.setattr(_mt_mod, "_CACHE", {})
        compile_mixed_trellis(**sm121_k4_kw, _mul1_routed_decode_override=False)
        assert selected[-1] == "W4A16MixedTrellisK4Decode"

    # 5. SM121 Kimi TP6 geometry: default keeps W4A16MixedTrellisKimiTP6; BOTH SM120 explicit
    #    True and SM120 context True fail closed on target_cc instead of bypassing into Kimi TP6,
    #    while explicit SM121 opt-in selects W4A16MixedTrellisV41Mul1SM121Decode.
    sm121_kimi_kw = dict(
        size_m=80,
        hidden_size=3584,
        intermediate_size=512,
        tier0_num_experts=8,
        tier1_num_experts=8,
        route_num_experts=896,
        top_k=16,
        max_m_blocks=max_packed_route_slots(80 * 16, 8, 896) // 8,
        sms=48,
        max_shared_mem=101376,
        force_tile_config=(64, 256, 64, 256),
        tier0_bits=2,
        tier1_bits=3,
        trellis_codebook="mul1",
        activation="situ",
        swiglu_limit=None,
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        decode_schedule="l2=2",
        warp_specialized=False,
    )
    compile_mixed_trellis(**sm121_kimi_kw)
    assert selected[-1] == "W4A16MixedTrellisKimiTP6"
    with pytest.raises(ValueError, match=r"target_cc=\(12, 1\) != \(12, 0\)"):
        compile_mixed_trellis(**sm121_kimi_kw, _mul1_routed_decode_override=True)
    with sm120_mul1_routed_decode_override(True):
        with pytest.raises(ValueError, match=r"target_cc=\(12, 1\) != \(12, 0\)"):
            compile_mixed_trellis(**sm121_kimi_kw)
    compile_mixed_trellis(**sm121_kimi_kw, _sm121_mul1_routed_decode_override=True)
    assert selected[-1] == "W4A16MixedTrellisV41Mul1SM121Decode"

    # 6. Non-SM120/SM121 target fails closed for both explicit True overrides.
    target_cc[0] = (10, 0)
    monkeypatch.setattr(_mt_mod, "_CACHE", {})
    with pytest.raises(ValueError, match=r"target_cc=\(10, 0\) != \(12, 0\)"):
        compile_mixed_trellis(**base_sm120, _mul1_routed_decode_override=True)
    with pytest.raises(ValueError, match=r"target_cc=\(10, 0\) != \(12, 1\)"):
        compile_mixed_trellis(**base_sm120, _sm121_mul1_routed_decode_override=True)


# ---------------------------------------------------------------------------
# 2. Pure-CPU offline SM120 cuobjdump zero-spill audit (STACK=0, LOCAL=0, LDL/STL=0)
# ---------------------------------------------------------------------------


def test_mul1_routed_decode_offline_sm120_cuobjdump_zero_spills_cpu(tmp_path: Path) -> None:
    """Offline pure-CPU SM120 AOT compilation + cuobjdump audit across all cross-family shapes + V4.1."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not found on PATH")

    shapes_repr = repr(CROSS_FAMILY_AUDIT_SHAPES)
    code = f"""
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"

import torch
from b12x._lib.aot_target import describe_target
target = describe_target(120)

from b12x.integration.cuteafd._common import exportable_compilation
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as _mt_mod
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis

SHAPES = {shapes_repr}
cuobjdump = shutil.which("cuobjdump")
assert cuobjdump is not None

def extract_cubins(blob: bytes) -> list[bytes]:
    out_imgs = []
    off = 0
    while (off := blob.find(b"\\x7fELF", off)) != -1:
        start = off
        off += 4
        if len(blob) - start < 64:
            continue
        view = memoryview(blob)[start:]
        if bytes(view[:6]) != b"\\x7fELF\\x02\\x01" or struct.unpack_from("<H", view, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", view, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", view, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for idx_s in range(shcount):
            entry = shoff + idx_s * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for idx_p in range(phcount):
            entry = phoff + idx_p * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        out_imgs.append(bytes(view[:end]))
        off = start + end
    return out_imgs

rows = []
with exportable_compilation():
    for label, hidden, inter, route_e, top_k, (b0, b1), act, limit, out_dt, live_rows, use_ovr in SHAPES:
        _mt_mod._CACHE.clear()
        tile_n = 256 if (inter % 256 == 0 and hidden % 256 == 0 and inter >= 2048) else 128
        slots = max_packed_route_slots(128 * top_k, 8, route_e)
        launch = compile_mixed_trellis(
            size_m=128,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=8,
            tier1_num_experts=8,
            route_num_experts=route_e,
            top_k=top_k,
            max_m_blocks=(slots + 7) // 8,
            sms=int(target.multi_processor_count),
            max_shared_mem=int(target.shared_memory_per_block_optin),
            force_tile_config=(64, tile_n, 64, tile_n),
            tier0_bits=b0,
            tier1_bits=b1,
            trellis_codebook="mul1",
            swiglu_limit=limit,
            activation=act,
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype=out_dt,
            warp_specialized=False,
            live_rows=live_rows,
            _mul1_routed_decode_override=(True if use_ovr else None),
        )
        assert launch.v41_mul1_inline_route_pack is True, f"{{label}} did not select SM120 MUL1 decode"
        assert launch.live_rows is live_rows, label
        assert launch.topk_sum.live_rows is live_rows, label
        with tempfile.TemporaryDirectory() as td:
            for tag, compiled in (("core", launch.compiled), ("sum", launch.topk_sum.compiled)):
                compiled.export_to_c(td, tag, f"cuteafd_{{tag}}")
                obj_path = Path(td) / f"{{tag}}.o"
                cubins = extract_cubins(obj_path.read_bytes())
                assert cubins, f"No cubins in {{label}}/{{tag}}"
                for ci, cubin in enumerate(cubins):
                    cp = Path(td) / f"{{tag}}_{{ci}}.cubin"
                    cp.write_bytes(cubin)
                    res = subprocess.check_output([cuobjdump, "-res-usage", str(cp)], text=True)
                    sass = subprocess.check_output([cuobjdump, "-sass", str(cp)], text=True)
                    ldl = sum(1 for ln in sass.splitlines() if " LDL" in ln)
                    stl = sum(1 for ln in sass.splitlines() if " STL" in ln)
                    assert ldl == 0 and stl == 0, f"{{label}} {{tag}}[{{ci}}]: LDL={{ldl}} STL={{stl}}"
                    found = False
                    for line in res.splitlines():
                        s = line.strip()
                        if s.startswith("REG:"):
                            found = True
                            vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                            stack = int(vals.get("STACK", "0"))
                            local = int(vals.get("LOCAL", "0"))
                            reg = int(vals.get("REG", "0"))
                            shared = int(vals.get("SHARED", "0"))
                            assert stack == 0 and local == 0, f"{{label}} {{tag}}[{{ci}}]: {{s}}"
                            rows.append(f"{{label}}|{{tag}}[{{ci}}]|REG={{reg}}|STACK={{stack}}|LOCAL={{local}}|SHARED={{shared}}|LDL={{ldl}}|STL={{stl}}")
                    assert found, f"Missing REG line for {{label}} {{tag}}[{{ci}}]"

print("AUDIT_OK", len(rows))
for r in rows:
    print(r)
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, (
        f"Offline SM120 cuobjdump audit failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "AUDIT_OK" in proc.stdout
    print(proc.stdout)


# ---------------------------------------------------------------------------
# 3. SM120 GPU independent FP64 oracle across representative cross-family shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,hidden,inter,route_e,top_k,bits,act,limit,out_dt,live_rows,use_ovr",
    [
        ("qwen4_moe_k45", 2048, 512, 256, 8, (4, 5), "silu", None, "bf16", False, True),
        ("qwen4_moe_k23", 2048, 512, 256, 8, (2, 3), "silu", None, "bf16", False, True),
        ("hy4_k45", 6144, 2048, 256, 8, (4, 5), "silu", None, "fp32", False, True),
        ("v41_dspark_k34", 5120, 2304, 128, 3, (3, 4), "silu", 10.0, "fp32", False, True),
        ("hy4_flash_k45_exact", 1536, 1536, 512, 16, (4, 5), "silu", None, "fp32", False, True),
        ("hy4_flash_k45_live", 1536, 1536, 512, 16, (4, 5), "silu", None, "fp32", True, True),
        ("glm5_flash_k34", 4096, 2048, 288, 8, (3, 4), "silu", None, "fp32", False, True),
        ("ernie55_flash_k45_situ", 2048, 2048, 512, 10, (4, 5), "situ", None, "fp32", False, True),
        ("ling3_k45", 4096, 1280, 512, 8, (4, 5), "silu", None, "bf16", False, True),
        ("v41_k2p53_i1152", 5120, 1152, 384, 6, (25, 3), "silu", 10.0, "fp32", False, False),
    ],
)
def test_mul1_routed_decode_cross_family_fp64_oracle_gpu(
    label: str,
    hidden: int,
    inter: int,
    route_e: int,
    top_k: int,
    bits: tuple[int, int],
    act: str,
    limit: float | None,
    out_dt: str,
    live_rows: bool,
    use_ovr: bool,
) -> None:
    """Verify independent FP64 oracle accuracy across cross-family shapes, bitrates, activations, and live_rows."""
    device = _require_sm120()
    props = torch.cuda.get_device_properties(device)
    num_experts = max(top_k + 4, 12)
    (
        tiers,
        mapping,
        descriptor,
        rotations,
        slot_counts,
        gate_counts,
        up_counts,
        g_dense,
        u_dense,
        d_dense,
        tile_cfg,
    ) = _build_mul1_fixture(
        hidden=hidden,
        intermediate=inter,
        tier_bits=bits,
        activation=act,
        device=device,
        seed=912_100 + abs(hash(label)) % 10000,
        num_experts=num_experts,
        route_num_experts=route_e,
        decode_dense=True,
    )
    cap = 128
    slots = max_packed_route_slots(cap * top_k, 8, route_e)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=slot_counts[0],
        tier1_num_experts=slot_counts[1],
        route_num_experts=route_e,
        top_k=top_k,
        max_m_blocks=(slots + 7) // 8,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_cfg,
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        trellis_codebook="mul1",
        swiglu_limit=limit,
        activation=act,
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype=out_dt,
        warp_specialized=False,
        live_rows=live_rows,
        _mul1_routed_decode_override=(True if use_ovr else None),
    )
    assert launch.v41_mul1_inline_route_pack is True, label
    assert launch.live_rows is live_rows, label
    binding = bind_mixed_trellis(
        tiers[0],
        tiers[1],
        mapping,
        descriptor,
        rotations,
        launch,
        gate_experts=gate_counts,
        up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(
        launch, device=device, sms=int(props.multi_processor_count)
    )

    rng = np.random.default_rng(912_200 + abs(hash(label)) % 10000)
    for live_m in (1, 19, 83):
        x_live = torch.from_numpy(
            rng.normal(0.0, 0.05, size=(live_m, hidden)).astype(np.float32)
        ).to(device=device, dtype=torch.bfloat16)
        ids_np = np.array(
            [[(r * 3 + k) % num_experts for k in range(top_k)] for r in range(live_m)],
            dtype=np.int32,
        )
        if live_m >= 4:
            ids_np[-1, 0] = num_experts + 3
            ids_np[-1, 1] = -1
        ids_live = torch.from_numpy(ids_np).to(device=device)
        wts_live = torch.tensor(
            [[0.1 + 0.04 * ((r + k) % 5) for k in range(top_k)] for r in range(live_m)],
            dtype=torch.float32,
            device=device,
        )
        wts_live = wts_live / wts_live.sum(dim=1, keepdim=True)

        if live_rows:
            x_in = torch.full((cap, hidden), float("nan"), dtype=torch.bfloat16, device=device)
            ids_in = torch.full((cap, top_k), route_e + 99, dtype=torch.int32, device=device)
            wts_in = torch.full((cap, top_k), float("nan"), dtype=torch.float32, device=device)
            x_in[:live_m].copy_(x_live)
            ids_in[:live_m].copy_(ids_live)
            wts_in[:live_m].copy_(wts_live)
            buffers.output.fill_(float("nan"))
            live_dev = torch.tensor([live_m], dtype=torch.int32, device=device)
            full_out = run_bound_mixed_trellis(
                x_in, wts_in, ids_in, binding, buffers, live_rows_ptr=live_dev
            ).clone()
            torch.cuda.synchronize()
            assert torch.all(torch.isnan(full_out[live_m:])), f"{label} m={live_m} wrote past live_m"
            out = full_out[:live_m]
        else:
            out = run_bound_mixed_trellis(x_live, wts_live, ids_live, binding, buffers).clone()
            torch.cuda.synchronize()

        expected_dt = torch.bfloat16 if out_dt == "bf16" else torch.float32
        assert out.dtype == expected_dt, label
        assert torch.isfinite(out).all() and float(out.abs().max().item()) > 0.0, label

        ref = _reference_cross_family_moe_f64(
            x_live,
            ids_live,
            wts_live,
            mapping,
            g_dense,
            u_dense,
            d_dense,
            rotations.gate_suh,
            rotations.up_suh,
            rotations.intermediate,
            rotations.down_svh,
            activation=act,
            swiglu_limit=limit,
        )
        got_cpu = out.float().cpu()
        rel = float(torch.linalg.vector_norm(got_cpu - ref) / torch.linalg.vector_norm(ref))
        cos = float(torch.nn.functional.cosine_similarity(got_cpu.flatten(), ref.flatten(), dim=0))
        cos_bar = 0.9997 if out_dt == "bf16" else 0.9999
        rel_bar = 8e-3 if out_dt == "bf16" else 4e-3
        assert cos > cos_bar and rel < rel_bar, (
            f"{label} m={live_m}: cos={cos:.6f} rel={rel:.6e}"
        )


# ---------------------------------------------------------------------------
# 4. Strict bitwise invariance (exact 1..=128 AND live_rows=True 0..=128 graph)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,hidden,inter,route_e,top_k,bits,act,limit,out_dt,use_ovr",
    [
        ("qwen4_moe_k45", 2048, 512, 256, 8, (4, 5), "silu", None, "bf16", True),
        ("hy4_flash_k45", 1536, 1536, 512, 16, (4, 5), "silu", None, "fp32", True),
        ("ernie55_flash_k45_situ", 2048, 2048, 512, 10, (4, 5), "situ", None, "fp32", True),
        ("v41_k2p53_i1152", 5120, 1152, 384, 6, (25, 3), "silu", 10.0, "fp32", False),
    ],
)
def test_mul1_routed_decode_bitwise_invariance_exact_and_live_rows_graph_gpu(
    label: str,
    hidden: int,
    inter: int,
    route_e: int,
    top_k: int,
    bits: tuple[int, int],
    act: str,
    limit: float | None,
    out_dt: str,
    use_ovr: bool,
) -> None:
    """Prove exact bitwise invariance vs rows=1 across 1..=128 and live_rows=True 0..=128 captured graph."""
    device = _require_sm120()
    props = torch.cuda.get_device_properties(device)
    cap = 128
    num_experts = max(top_k + 4, 16)
    (
        tiers,
        mapping,
        descriptor,
        rotations,
        slot_counts,
        gate_counts,
        up_counts,
        _,
        _,
        _,
        tile_cfg,
    ) = _build_mul1_fixture(
        hidden=hidden,
        intermediate=inter,
        tier_bits=bits,
        activation=act,
        device=device,
        seed=912_300 + abs(hash(label)) % 10000,
        num_experts=num_experts,
        route_num_experts=route_e,
        decode_dense=False,
    )

    def _compile(live_rows: bool):
        slots = max_packed_route_slots(cap * top_k, 8, route_e)
        launch = compile_mixed_trellis(
            size_m=cap,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=slot_counts[0],
            tier1_num_experts=slot_counts[1],
            route_num_experts=route_e,
            top_k=top_k,
            max_m_blocks=(slots + 7) // 8,
            sms=int(props.multi_processor_count),
            max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=tile_cfg,
            tier0_bits=bits[0],
            tier1_bits=bits[1],
            trellis_codebook="mul1",
            swiglu_limit=limit,
            activation=act,
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype=out_dt,
            warp_specialized=False,
            live_rows=live_rows,
            _mul1_routed_decode_override=(True if use_ovr else None),
        )
        assert launch.v41_mul1_inline_route_pack is True, label
        binding = bind_mixed_trellis(
            tiers[0],
            tiers[1],
            mapping,
            descriptor,
            rotations,
            launch,
            gate_experts=gate_counts,
            up_experts=up_counts,
        )
        bufs = make_mixed_trellis_buffers(
            launch, device=device, sms=int(props.multi_processor_count)
        )
        return launch, binding, bufs

    _, bind_exact, bufs_exact = _compile(False)
    _, bind_live, bufs_live = _compile(True)

    rng = np.random.default_rng(912_301 + abs(hash(label)) % 10000)
    x_all = torch.from_numpy(
        rng.normal(0.0, 0.05, size=(cap, hidden)).astype(np.float32)
    ).to(device=device, dtype=torch.bfloat16)
    ids_all = torch.tensor(
        [[(r * 5 + k) % num_experts for k in range(top_k)] for r in range(cap)],
        dtype=torch.int32,
        device=device,
    )
    wts_all = torch.tensor(
        [[0.1 + 0.03 * ((r + k) % 7) for k in range(top_k)] for r in range(cap)],
        dtype=torch.float32,
        device=device,
    )
    wts_all = wts_all / wts_all.sum(dim=1, keepdim=True)

    out_torch_dt = torch.bfloat16 if out_dt == "bf16" else torch.float32
    view_dt = torch.int16 if out_dt == "bf16" else torch.int32

    single_refs = torch.empty((cap, hidden), dtype=out_torch_dt, device=device)
    for r in range(cap):
        single_refs[r].copy_(
            run_bound_mixed_trellis(
                x_all[r : r + 1], wts_all[r : r + 1], ids_all[r : r + 1], bind_exact, bufs_exact
            )[0]
        )
    torch.cuda.synchronize()

    # Exact (live_rows=False) bitwise invariance across all requested row counts.
    for m in (1, 2, 7, 16, 32, 64, 65, 80, 96, 128):
        out_m = run_bound_mixed_trellis(
            x_all[:m], wts_all[:m], ids_all[:m], bind_exact, bufs_exact
        ).clone()
        torch.cuda.synchronize()
        assert torch.equal(out_m.view(view_dt), single_refs[:m].view(view_dt)), (
            f"{label} exact bitwise mismatch at m={m}"
        )

    # live_rows=True: null pointer sentinel falls back to active_m=cap cleanly.
    out_null = run_bound_mixed_trellis(
        x_all, wts_all, ids_all, bind_live, bufs_live, live_rows_ptr=None
    ).clone()
    torch.cuda.synchronize()
    assert torch.equal(out_null.view(view_dt), single_refs.view(view_dt)), (
        f"{label} live_rows=True with null ptr diverged from exact"
    )

    # Captured CUDA graph at cap=128 serving live_m in 0..=128 with poisoned tails & scratches.
    x_cap = x_all.clone()
    ids_cap = ids_all.clone()
    wts_cap = wts_all.clone()
    live_dev = torch.tensor([16], dtype=torch.int32, device=device)
    run_bound_mixed_trellis(
        x_cap, wts_cap, ids_cap, bind_live, bufs_live, live_rows_ptr=live_dev
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = run_bound_mixed_trellis(
            x_cap, wts_cap, ids_cap, bind_live, bufs_live, live_rows_ptr=live_dev
        )
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(device)

    # Exhaustive 0..=128 sweep on hy4_flash_k45 (top_k=16 -> 2048 routes) and boundary sweep on others.
    if label == "hy4_flash_k45":
        live_values = tuple(range(0, 129))
    else:
        live_values = (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 63, 64, 65, 80, 96, 127, 128)

    with kernel_resolution_guard(f"{label}_live_rows_graph_replay"):
        for live_m in live_values:
            x_cap.fill_(float("nan"))
            ids_cap.fill_(route_e + 77)
            wts_cap.fill_(float("nan"))
            if live_m > 0:
                x_cap[:live_m].copy_(x_all[:live_m])
                ids_cap[:live_m].copy_(ids_all[:live_m])
                wts_cap[:live_m].copy_(wts_all[:live_m])
            bufs_live.fc1.fill_(float("nan"))
            bufs_live.activated.fill_(float("nan"))
            bufs_live.fc2.fill_(float("nan"))
            bufs_live.fc2_scratch.view(torch.int32).fill_(0xDEADBEEF - (1 << 32))
            bufs_live.output.fill_(float("nan"))
            live_dev.fill_(live_m)

            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == mem_before, label
            if live_m > 0:
                assert torch.equal(
                    g_out[:live_m].view(view_dt), single_refs[:live_m].view(view_dt)
                ), f"{label} live_rows graph bitwise mismatch at live_m={live_m}"
            if live_m < cap:
                assert torch.all(torch.isnan(g_out[live_m:])), (
                    f"{label} live_rows graph wrote past live_m={live_m}"
                )


def test_mul1_routed_decode_sanitizer_sweep_gpu() -> None:
    """Compact multi-family exact + live_rows=True sweep designed for compute-sanitizer memcheck & synccheck."""
    device = _require_sm120()
    props = torch.cuda.get_device_properties(device)

    cases = (
        # (label, H, I, route_E, top_k, bits, act, limit, out_dt, live_rows, use_ovr, ms)
        ("qwen4_k23_exact", 2048, 512, 256, 8, (2, 3), "silu", None, "bf16", False, True, (1, 17, 65)),
        ("hy4f_k45_exact", 1536, 1536, 512, 16, (4, 5), "silu", None, "fp32", False, True, (1, 19)),
        ("hy4f_k45_live", 1536, 1536, 512, 16, (4, 5), "silu", None, "fp32", True, True, (0, 1, 19, 83, 128)),
        ("ernie55f_situ_exact", 2048, 2048, 512, 10, (4, 5), "situ", None, "fp32", False, True, (1, 17)),
        ("v41_k2p53_live", 5120, 1152, 384, 6, (25, 3), "silu", 10.0, "fp32", True, False, (0, 7, 65)),
    )
    cap = 128
    for ci, (label, hidden, inter, route_e, top_k, bits, act, limit, out_dt, live_rows, use_ovr, ms) in enumerate(cases):
        num_experts = max(top_k + 2, 12)
        tiers, mapping, descriptor, rotations, slot_counts, gate_counts, up_counts, _, _, _, tile_cfg = (
            _build_mul1_fixture(
                hidden=hidden,
                intermediate=inter,
                tier_bits=bits,
                activation=act,
                device=device,
                seed=912_900 + ci * 17,
                num_experts=num_experts,
                route_num_experts=route_e,
                decode_dense=False,
            )
        )
        slots = max_packed_route_slots(cap * top_k, 8, route_e)
        launch = compile_mixed_trellis(
            size_m=cap,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=slot_counts[0],
            tier1_num_experts=slot_counts[1],
            route_num_experts=route_e,
            top_k=top_k,
            max_m_blocks=(slots + 7) // 8,
            sms=int(props.multi_processor_count),
            max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=tile_cfg,
            tier0_bits=bits[0],
            tier1_bits=bits[1],
            trellis_codebook="mul1",
            swiglu_limit=limit,
            activation=act,
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype=out_dt,
            warp_specialized=False,
            live_rows=live_rows,
            _mul1_routed_decode_override=(True if use_ovr else None),
        )
        assert launch.v41_mul1_inline_route_pack is True, label
        binding = bind_mixed_trellis(
            tiers[0],
            tiers[1],
            mapping,
            descriptor,
            rotations,
            launch,
            gate_experts=gate_counts,
            up_experts=up_counts,
        )
        bufs = make_mixed_trellis_buffers(
            launch, device=device, sms=int(props.multi_processor_count)
        )
        rng = np.random.default_rng(912_950 + ci)
        x_all = torch.from_numpy(
            rng.normal(0.0, 0.05, size=(cap, hidden)).astype(np.float32)
        ).to(device=device, dtype=torch.bfloat16)
        ids_all = torch.tensor(
            [[(r * 3 + k) % num_experts for k in range(top_k)] for r in range(cap)],
            dtype=torch.int32,
            device=device,
        )
        wts_all = torch.full((cap, top_k), 1.0 / top_k, dtype=torch.float32, device=device)

        if live_rows:
            live_dev = torch.zeros((1,), dtype=torch.int32, device=device)
            for lm in ms:
                bufs.output.fill_(float("nan"))
                live_dev.fill_(lm)
                out = run_bound_mixed_trellis(
                    x_all, wts_all, ids_all, binding, bufs, live_rows_ptr=live_dev
                )
                torch.cuda.synchronize()
                if lm > 0:
                    assert torch.isfinite(out[:lm]).all(), f"{label} live_m={lm}"
                if lm < cap:
                    assert torch.all(torch.isnan(out[lm:])), f"{label} live_m={lm} tail write"
        else:
            for lm in ms:
                out = run_bound_mixed_trellis(
                    x_all[:lm], wts_all[:lm], ids_all[:lm], binding, bufs
                )
                torch.cuda.synchronize()
                assert torch.isfinite(out).all(), f"{label} m={lm}"

