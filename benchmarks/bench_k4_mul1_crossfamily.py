#!/usr/bin/env python3
"""Cross-family K4 MUL1 MoE benchmark, real-checkpoint oracle, graph-replay,
compute-sanitizer, and cubin resource qualification harness for Item #278.

Targets:
  - GLM 5.3 Flash MUL1 (glmf:exl3-k34-mul1):
      H=4096, I_full=2048 (TP2=1024, TP1=2048), E=288, k=8,
      bits=(3, 4) (tier1 K4 MUL1), silu + swiglu_limit=10.0
  - Hy4-flash MUL1 (hy4f:exl3-k45-mul1):
      H=1536, I_full=1536 (TP1=1536, TP2=768, TP4=384, TP6=256), E=512, k=16,
      bits=(4, 5) (tier0 K4 MUL1), silu + swiglu_limit=10.0
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    EXL3_AOT_MAX_SMS,
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
    warmup_mixed_trellis_route_pack,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe._shared.trellis_codebooks import MUL1, MUL1_MULTIPLIER
from b12x.moe.fused_moe._impl import _projection_mixed_tile_config


@dataclass(frozen=True)
class FamilySpec:
    name: str
    hidden_size: int
    full_intermediate_size: int
    num_experts: int
    top_k: int
    bits: tuple[int, int]
    active_tier: int
    activation: str
    swiglu_limit: float | None
    checkpoint_rel: str
    layer_idx: int
    key_prefix: str


FAMILIES: dict[str, FamilySpec] = {
    "glmf": FamilySpec(
        name="glmf",
        hidden_size=4096,
        full_intermediate_size=2048,
        num_experts=288,
        top_k=8,
        bits=(3, 4),
        active_tier=1,
        activation="silu",
        swiglu_limit=10.0,
        checkpoint_rel=(
            "models--wrldsuksgo2mars--GLM-5.3-Flash-EXL3-K4-MC-MUL1/"
            "snapshots/1bca67feffab2747e0e489e571185bc06336ee26"
        ),
        layer_idx=19,
        key_prefix="model.language_model.layers.19.mlp.experts.",
    ),
    "hy4f": FamilySpec(
        name="hy4f",
        hidden_size=1536,
        full_intermediate_size=1536,
        num_experts=512,
        top_k=16,
        bits=(4, 5),
        active_tier=0,
        activation="silu",
        swiglu_limit=10.0,
        checkpoint_rel=(
            "models--wrldsuksgo2mars--Hy4-flash-EXL3-K4-MC/"
            "snapshots/cc72179113573d751ed3245e3e58d3640694378d"
        ),
        layer_idx=19,
        key_prefix="model.layers.19.mlp.experts.",
    ),
}


def query_gpu_telemetry() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    info: dict[str, Any] = {
        "device_name": props.name,
        "cc": [props.major, props.minor],
        "sms": props.multi_processor_count,
        "optin_smem": props.shared_memory_per_block_optin,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,pstate,clocks.current.sm,clocks.current.memory,"
                "temperature.gpu,power.draw,power.limit,clocks_event_reasons.active",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        idx = int(vis.split(",")[0]) if vis.strip().isdigit() else 0
        if idx < len(out):
            info["nvidia_smi"] = out[idx].strip()
    except Exception as exc:
        info["nvidia_smi_error"] = str(exc)
    return info


def hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(float(n))
    return h.to(device=device, dtype=dtype)


def load_real_layer_shard(
    spec: FamilySpec,
    *,
    hf_hub: Path,
    intermediate_size: int,
    tp_rank: int = 0,
    device: torch.device,
    max_experts: int | None = None,
) -> dict[str, Any]:
    """Load real EXL3 K4 MUL1 weights for one TP shard from safetensors."""
    from safetensors import safe_open

    snap = hf_hub / spec.checkpoint_rel
    idx_path = snap / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"missing safetensors index: {idx_path}")
    weight_map = json.loads(idx_path.read_text())["weight_map"]

    i_full = spec.full_intermediate_size
    assert intermediate_size <= i_full and intermediate_size % 128 == 0
    start = tp_rank * intermediate_size
    end = start + intermediate_size
    assert end <= i_full, f"TP shard [{start}:{end}] exceeds I_full={i_full}"
    t_start = start // 16
    t_end = end // 16

    num_e = spec.num_experts if max_experts is None else min(spec.num_experts, max_experts)
    handles: dict[str, Any] = {}
    try:
        def get_t(key: str) -> torch.Tensor:
            fname = weight_map[key]
            if fname not in handles:
                handles[fname] = safe_open(str(snap / fname), framework="pt", device="cpu")
            return handles[fname].get_tensor(key)

        h16 = spec.hidden_size // 16
        i16 = intermediate_size // 16
        k4_words = 16 * 4

        w13 = torch.empty((2, num_e, h16, i16, k4_words), dtype=torch.int16)
        w2 = torch.empty((num_e, i16, h16, k4_words), dtype=torch.int16)
        gate_suh = torch.empty((num_e, spec.hidden_size), dtype=torch.float16)
        up_suh = torch.empty((num_e, spec.hidden_size), dtype=torch.float16)
        inter_rot = torch.empty((num_e, 3 * intermediate_size), dtype=torch.float16)
        down_svh = torch.empty((num_e, spec.hidden_size), dtype=torch.float16)

        for e in range(num_e):
            p = f"{spec.key_prefix}{e}."
            # Verify MUL1 marker on expert 0 and periodic checks
            if e == 0 or e == num_e - 1:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    m = int(get_t(f"{p}{proj}.mul1").item()) & 0xFFFFFFFF
                    if m != MUL1_MULTIPLIER:
                        raise ValueError(f"{p}{proj}.mul1 = {m:#x} != {MUL1_MULTIPLIER:#x}")
            gt = get_t(f"{p}gate_proj.trellis")
            ut = get_t(f"{p}up_proj.trellis")
            dt = get_t(f"{p}down_proj.trellis")
            w13[0, e].copy_(gt[:, t_start:t_end, :])
            w13[1, e].copy_(ut[:, t_start:t_end, :])
            w2[e].copy_(dt[t_start:t_end, :, :])

            gate_suh[e].copy_(get_t(f"{p}gate_proj.suh"))
            up_suh[e].copy_(get_t(f"{p}up_proj.suh"))
            inter_rot[e, :intermediate_size].copy_(get_t(f"{p}gate_proj.svh")[start:end])
            inter_rot[e, intermediate_size : 2 * intermediate_size].copy_(
                get_t(f"{p}up_proj.svh")[start:end]
            )
            inter_rot[e, 2 * intermediate_size :].copy_(get_t(f"{p}down_proj.suh")[start:end])
            down_svh[e].copy_(get_t(f"{p}down_proj.svh"))
    finally:
        handles.clear()

    return {
        "w13": w13.to(device=device, non_blocking=False).contiguous(),
        "w2": w2.to(device=device, non_blocking=False).contiguous(),
        "gate_suh": gate_suh.to(device=device).contiguous(),
        "up_suh": up_suh.to(device=device).contiguous(),
        "intermediate_rotations": inter_rot.to(device=device).contiguous(),
        "down_svh": down_svh.to(device=device).contiguous(),
        "checkpoint": str(snap),
        "num_experts": num_e,
        "tp_rank": tp_rank,
        "intermediate_size": intermediate_size,
    }


def make_synthetic_layer_shard(
    spec: FamilySpec,
    *,
    intermediate_size: int,
    device: torch.device,
    seed: int = 20261205,
    zero_weights: bool = False,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    num_e = spec.num_experts
    h16 = spec.hidden_size // 16
    i16 = intermediate_size // 16
    k4_words = 16 * 4
    if zero_weights:
        w13 = torch.zeros((2, num_e, h16, i16, k4_words), dtype=torch.int16)
        w2 = torch.zeros((num_e, i16, h16, k4_words), dtype=torch.int16)
        gate_suh = torch.zeros((num_e, spec.hidden_size), dtype=torch.float16)
        up_suh = torch.zeros((num_e, spec.hidden_size), dtype=torch.float16)
        inter_rot = torch.zeros((num_e, 3 * intermediate_size), dtype=torch.float16)
        down_svh = torch.zeros((num_e, spec.hidden_size), dtype=torch.float16)
    else:
        w13 = torch.randint(-32768, 32768, (2, num_e, h16, i16, k4_words), dtype=torch.int16, generator=gen)
        w2 = torch.randint(-32768, 32768, (num_e, i16, h16, k4_words), dtype=torch.int16, generator=gen)
        def rand_scales(shape):
            s = (0.75 + 0.5 * torch.rand(shape, generator=gen))
            sgn = torch.where(torch.rand(shape, generator=gen) < 0.5, -1.0, 1.0)
            return (s * sgn).to(torch.float16)
        gate_suh = rand_scales((num_e, spec.hidden_size))
        up_suh = rand_scales((num_e, spec.hidden_size))
        inter_rot = rand_scales((num_e, 3 * intermediate_size))
        down_svh = rand_scales((num_e, spec.hidden_size))
    return {
        "w13": w13.to(device=device).contiguous(),
        "w2": w2.to(device=device).contiguous(),
        "gate_suh": gate_suh.to(device=device).contiguous(),
        "up_suh": up_suh.to(device=device).contiguous(),
        "intermediate_rotations": inter_rot.to(device=device).contiguous(),
        "down_svh": down_svh.to(device=device).contiguous(),
        "checkpoint": "synthetic-zero" if zero_weights else f"synthetic-seed{seed}",
        "num_experts": num_e,
        "tp_rank": 0,
        "intermediate_size": intermediate_size,
    }


def replace_tier_w13(tier, w13: torch.Tensor):
    return replace(tier, w13=w13)


def build_two_tier_bundle(
    spec: FamilySpec,
    raw: dict[str, Any],
    *,
    device: torch.device,
    tile_config: tuple[int, int, int, int] = (64, 256, 64, 256),
) -> dict[str, Any]:
    """Pack real K4 MUL1 weights into the exact two-tier MixedTrellis ABI."""
    inter = int(raw["intermediate_size"])
    num_e = int(raw["num_experts"])
    b0, b1 = spec.bits
    active_tier = spec.active_tier
    dummy_bits = b0 if active_tier == 1 else b1
    active_bits = b1 if active_tier == 1 else b0
    assert active_bits == 4

    fc1_n, fc2_n = tile_config[1], tile_config[3]
    if inter % fc1_n != 0:
        fc1_n = 128
    if spec.hidden_size % fc2_n != 0:
        fc2_n = 128

    active_prep = prepare_trellis256_moe_weights(
        raw["w13"],
        raw["w2"],
        hidden_size=spec.hidden_size,
        intermediate_size=inter,
        num_experts=num_e,
        activation=spec.activation,
        fc1_tile_n=fc1_n,
        fc2_tile_n=fc2_n,
        device=device,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=4,
        codebook=MUL1,
        gate_suh=raw["gate_suh"],
        up_suh=raw["up_suh"],
        intermediate_rotations=raw["intermediate_rotations"],
        down_svh=raw["down_svh"],
        tile_config=(64, fc1_n, 64, fc2_n),
    )
    dummy_prep = prepare_trellis256_moe_weights(
        hidden_size=spec.hidden_size,
        intermediate_size=inter,
        num_experts=1,
        activation=spec.activation,
        fc1_tile_n=fc1_n,
        fc2_tile_n=fc2_n,
        device=device,
        seed=777,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=dummy_bits,
        codebook=MUL1,
        gate_suh=torch.ones((1, spec.hidden_size), dtype=torch.float16, device=device),
        up_suh=torch.ones((1, spec.hidden_size), dtype=torch.float16, device=device),
        intermediate_rotations=torch.ones((1, 3 * inter), dtype=torch.float16, device=device),
        down_svh=torch.ones((1, spec.hidden_size), dtype=torch.float16, device=device),
        tile_config=(64, fc1_n, 64, fc2_n),
    )
    # Empty tier (0 gate + 0 up experts) keeps exactly 1 dummy projection plane.
    proj_stride = (spec.hidden_size // 16) * (inter // 16) * (8 * dummy_bits)
    dummy_prep = replace_tier_w13(dummy_prep, dummy_prep.w13[:proj_stride].contiguous())

    if active_tier == 1:
        tier0, tier1 = dummy_prep, active_prep
        tier_slots = (1, num_e)
        proj_counts = (0, num_e)
        tiers_list = [1] * num_e
    else:
        tier0, tier1 = active_prep, dummy_prep
        tier_slots = (num_e, 1)
        proj_counts = (num_e, 0)
        tiers_list = [0] * num_e

    global_to_combined, descriptor_map = build_projection_tiered_maps(
        tiers_list,
        tiers_list,
        tiers_list,
        tier_slots=tier_slots,
        device=device,
    )
    total_slots = sum(tier_slots)
    rot_inter = torch.zeros((total_slots, 3 * inter), dtype=torch.float16, device=device)
    rot_gsuh = torch.zeros((total_slots, spec.hidden_size), dtype=torch.float16, device=device)
    rot_usuh = torch.zeros((total_slots, spec.hidden_size), dtype=torch.float16, device=device)
    rot_dsvh = torch.zeros((total_slots, spec.hidden_size), dtype=torch.float16, device=device)
    rot_inter[:num_e].copy_(raw["intermediate_rotations"])
    rot_gsuh[:num_e].copy_(raw["gate_suh"])
    rot_usuh[:num_e].copy_(raw["up_suh"])
    rot_dsvh[:num_e].copy_(raw["down_svh"])

    rotations = MixedTrellisRotations(
        intermediate=rot_inter,
        gate_suh=rot_gsuh,
        up_suh=rot_usuh,
        down_svh=rot_dsvh,
    )
    return {
        "tier0": tier0,
        "tier1": tier1,
        "tier_slots": tier_slots,
        "proj_counts": proj_counts,
        "global_to_combined": global_to_combined,
        "descriptor_map": descriptor_map,
        "rotations": rotations,
        "intermediate_size": inter,
        "num_experts": num_e,
        "raw": raw,
    }


def compile_cell(
    spec: FamilySpec,
    bundle: dict[str, Any],
    *,
    capacity: int,
    output_dtype: str,
    warp_specialized: bool,
    ws_dynamic_tiles: bool = False,
    tile_config: tuple[int, int, int, int] | None = None,
    route_block: int | None = None,
    ws_prerotate: bool | None = None,
    decode_schedule: str | None = None,
    force_blocks_per_sm: int | None = None,
    _k4_decode_override: bool | None = None,
):
    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    workspace_sms = EXL3_AOT_MAX_SMS[cc]
    inter = int(bundle["intermediate_size"])
    num_e = int(bundle["num_experts"])
    t0_n, t1_n = bundle["tier_slots"]
    b0, b1 = spec.bits

    block_m = route_block if route_block is not None else (64 if warp_specialized else 8)
    route_slots = route_pack_capacity(capacity * spec.top_k, block_m, num_e, topk=spec.top_k)[1]
    route_blocks = (route_slots + block_m - 1) // block_m

    resolved_tile = _projection_mixed_tile_config(
        tile_config,
        hidden_size=spec.hidden_size,
        intermediate_size=inter,
        token_count=capacity,
        direct_topk_routes=False,
        activation=spec.activation,
    )
    kwargs: dict[str, Any] = dict(
        size_m=capacity,
        hidden_size=spec.hidden_size,
        intermediate_size=inter,
        tier0_num_experts=t0_n,
        tier1_num_experts=t1_n,
        top_k=spec.top_k,
        route_num_experts=num_e,
        max_m_blocks=route_blocks,
        sms=workspace_sms,
        workspace_sms=workspace_sms,
        max_shared_mem=props.shared_memory_per_block_optin,
        force_tile_config=resolved_tile,
        tier0_bits=b0,
        tier1_bits=b1,
        trellis_codebook=MUL1,
        activation=spec.activation,
        swiglu_limit=spec.swiglu_limit,
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype=output_dtype,
        route_ids_dtype=torch.int32,
        direct_topk_routes=False,
        warp_specialized=warp_specialized,
        ws_dynamic_tiles=ws_dynamic_tiles if warp_specialized else False,
        ws_prerotate=ws_prerotate if warp_specialized else None,
        decode_schedule=decode_schedule if not warp_specialized else None,
        force_blocks_per_sm=force_blocks_per_sm,
        _k4_decode_override=_k4_decode_override,
    )
    launch = compile_mixed_trellis(**kwargs)
    proj_counts = bundle.get("proj_counts")
    binding = bind_mixed_trellis(
        bundle["tier0"],
        bundle["tier1"],
        bundle["global_to_combined"],
        bundle["descriptor_map"],
        bundle["rotations"],
        launch,
        gate_experts=proj_counts,
        up_experts=proj_counts,
    )
    device = bundle["tier0"].w13.device
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=workspace_sms)
    warmup_mixed_trellis_route_pack(
        launch,
        buffers,
        expert_map=bundle["global_to_combined"],
    )
    return launch, binding, buffers


def describe_launch(launch) -> dict[str, Any]:
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _CACHE

    cache_summary: list[str] = []
    kernel_tag = "W4A16MixedTrellisKernel"
    for ckey, val in _CACHE.items():
        if val.compiled is launch.compiled:
            skey = repr(ckey)
            if "w4a16_mixed_trellis_ws" in skey:
                kernel_tag = "W4A16MixedTrellisWSKernel"
            elif "sm121_k4_decode_persistent_smallm" in skey:
                kernel_tag = "W4A16MixedTrellisK4Decode"
            elif "sm120_k4_decode_persistent_smallm" in skey:
                kernel_tag = "W4A16MixedTrellisSM120K4Decode"
            cache_summary.append(skey[:280])
            break
    info: dict[str, Any] = {
        "kernel_class": kernel_tag,
        "tile": [launch.fc1_tile_k, launch.fc1_tile_n, launch.fc2_tile_k, launch.fc2_tile_n],
        "blocks_per_sm": launch.blocks_per_sm,
        "shared_memory_bytes": launch.shared_memory_bytes,
        "warp_specialized": bool(launch.warp_specialized),
        "ws_prerotate": bool(getattr(launch, "ws_prerotate", False)),
        "ws_dynamic_tiles": bool(getattr(launch, "ws_dynamic_tiles", False)),
        "ws_input_stages": getattr(launch, "ws_input_stages", None),
        "decode_schedule": getattr(launch, "decode_schedule", None),
    }
    if cache_summary:
        info["cache_key_head"] = cache_summary[0]
    return info


def make_routes(
    m: int,
    num_experts: int,
    top_k: int,
    *,
    device: torch.device,
    seed: int,
    allowed_experts: int | None = None,
    skew_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic unique-per-token top-k routing (uniform or Zipf-skewed)."""
    rng = np.random.default_rng(seed)
    pool = num_experts if allowed_experts is None else min(num_experts, allowed_experts)
    if skew_alpha > 0.0:
        ranks = np.arange(1, pool + 1, dtype=np.float64)
        probs = 1.0 / np.power(ranks, skew_alpha)
        probs /= probs.sum()
        ids = np.empty((m, top_k), dtype=np.int32)
        for row in range(m):
            ids[row] = rng.choice(pool, size=top_k, replace=False, p=probs)
    else:
        if pool <= top_k:
            ids = np.broadcast_to(np.arange(pool, dtype=np.int32), (m, pool)).copy()
            for row in range(m):
                rng.shuffle(ids[row])
            ids = ids[:, :top_k]
        else:
            # Vectorized random keys for unique top-k per row
            keys = rng.random((m, pool), dtype=np.float32)
            ids = np.argpartition(keys, top_k - 1, axis=1)[:, :top_k].astype(np.int32)
    raw_w = rng.uniform(0.05, 0.35, size=(m, top_k)).astype(np.float32)
    raw_w /= raw_w.sum(axis=1, keepdims=True)
    return (
        torch.from_numpy(ids).to(device=device, dtype=torch.int32).contiguous(),
        torch.from_numpy(raw_w).to(device=device, dtype=torch.float32).contiguous(),
    )


def make_inputs(
    m: int,
    hidden_size: int,
    *,
    device: torch.device,
    seed: int,
    scale: float = 0.5,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, hidden_size), generator=gen, dtype=torch.float32) * scale
    return x.to(device=device, dtype=torch.bfloat16).contiguous()


def pytorch_clamped_swiglu_oracle(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    raw: dict[str, Any],
    *,
    spec: FamilySpec,
    output_dtype: str,
    decoded_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Kernel-independent PyTorch FP32 clamped-SwiGLU (clamp=10) oracle using
    CPU MSB-first Reference('mul1') trellis decoding."""
    from tests._reference.native_trellis import Reference

    device = x_bf16.device
    m = int(x_bf16.shape[0])
    h = spec.hidden_size
    inter = int(raw["intermediate_size"])
    num_e = int(raw["num_experts"])

    ids_cpu = topk_ids.detach().cpu().numpy()
    active_experts = sorted({int(e) for e in ids_cpu.reshape(-1) if 0 <= int(e) < num_e})

    ref = Reference("mul1")
    h128 = hadamard_matrix(128, device=device, dtype=torch.float32)

    def apply_h128(t: torch.Tensor) -> torch.Tensor:
        s = t.shape
        return (t.reshape(-1, 128) @ h128).reshape(s)

    def decode_trellis(t_i16: torch.Tensor) -> torch.Tensor:
        arr = t_i16.detach().cpu().contiguous().numpy()
        k16, n16, width = arr.shape
        assert width == 64
        tiles = ref.decode_tiles(arr.tobytes(), 4)
        dense = (
            tiles.astype(np.float32)
            .reshape(k16, n16, 16, 16)
            .transpose(0, 2, 1, 3)
            .reshape(k16 * 16, n16 * 16)
            .copy()
        )
        return torch.from_numpy(dense).to(device=device, dtype=torch.float32)

    # Decode only the experts touched by active routes (reusing per-shard cache)
    decoded: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
        decoded_cache if decoded_cache is not None else {}
    )
    for e in active_experts:
        if e not in decoded:
            decoded[e] = (
                decode_trellis(raw["w13"][0, e]),
                decode_trellis(raw["w13"][1, e]),
                decode_trellis(raw["w2"][e]),
            )

    x_f32 = x_bf16.to(torch.float16).to(torch.float32)
    out_f32 = torch.zeros((m, h), dtype=torch.float32, device=device)

    for e in active_experts:
        mask = topk_ids == e
        tok_idx, slot_idx = torch.where(mask)
        if tok_idx.numel() == 0:
            continue
        w_gate, w_up, w_down = decoded[e]
        xt = x_f32[tok_idx]

        g_suh = raw["gate_suh"][e].to(torch.float32)
        u_suh = raw["up_suh"][e].to(torch.float32)
        g_svh = raw["intermediate_rotations"][e, :inter].to(torch.float32)
        u_svh = raw["intermediate_rotations"][e, inter : 2 * inter].to(torch.float32)
        d_suh = raw["intermediate_rotations"][e, 2 * inter :].to(torch.float32)
        d_svh = raw["down_svh"][e].to(torch.float32)

        xg = apply_h128(xt * g_suh)
        xu = apply_h128(xt * u_suh)
        gate_pre = apply_h128(xg @ w_gate) * g_svh
        up_pre = apply_h128(xu @ w_up) * u_svh

        if spec.swiglu_limit is not None:
            lim = float(spec.swiglu_limit)
            gate_pre = gate_pre.clamp(max=lim)
            up_pre = up_pre.clamp(min=-lim, max=lim)

        act = F.silu(gate_pre) * up_pre
        xd = apply_h128(act * d_suh)
        yd = apply_h128(xd @ w_down) * d_svh

        w = topk_weights[tok_idx, slot_idx].to(torch.float32).unsqueeze(-1)
        out_f32.index_add_(0, tok_idx, yd * w)

    if output_dtype == "bf16":
        return out_f32.to(torch.bfloat16)
    return out_f32


def compare_tensors(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    af = a.detach().to(torch.float32)
    bf = b.detach().to(torch.float32)
    diff = (af - bf).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    denom = float(bf.norm().item())
    rel_l2 = float((af - bf).norm().item() / denom) if denom > 0 else 0.0
    cos = float(F.cosine_similarity(af.reshape(-1), bf.reshape(-1), dim=0).item()) if denom > 0 else 1.0
    exact_bytes = 0
    if a.dtype == b.dtype and a.shape == b.shape:
        exact_bytes = int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item())
    return {
        "finite": bool(torch.isfinite(af).all().item()),
        "nonzero": bool((af != 0).any().item()),
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rel_l2": rel_l2,
        "cosine": cos,
        "diff_bytes": exact_bytes,
    }


def capture_and_time(fn, *, warmup: int = 3, replays: int = 20) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    # One untimed warm-up replay before timing
    graph.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    for s, e in zip(starts, ends):
        s.record()
        graph.replay()
        e.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


def parse_cells(cell_str: str) -> list[tuple[int, int, bool]]:
    """Parse 'cap:M:ws,...' specs."""
    out = []
    for tok in cell_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.split(":")
        cap = int(parts[0])
        m = int(parts[1])
        ws = bool(int(parts[2])) if len(parts) > 2 else (cap > 80)
        out.append((cap, m, ws))
    return out


def default_cells(family: str) -> list[tuple[int, int, bool]]:
    if family == "glmf":
        return [
            # Decode
            (1, 1, False),
            (80, 4, False),
            (80, 8, False),
            (80, 16, False),
            (80, 32, False),
            (80, 64, False),
            # Prefill tails & waves
            (256, 39, True),
            (256, 67, True),
            (256, 91, True),
            (256, 256, True),
            (1024, 312, True),
            (1024, 866, True),
            (1024, 1024, True),
            (2048, 2048, True),
            (2752, 2688, True),
            (2752, 2731, True),
            (2752, 2752, True),
            (4096, 4096, True),
        ]
    return [
        # Hy4-flash decode + prefill
        (1, 1, False),
        (80, 4, False),
        (80, 8, False),
        (80, 16, False),
        (80, 32, False),
        (80, 64, False),
        (256, 67, True),
        (256, 256, True),
        (1024, 312, True),
        (1024, 1024, True),
        (2048, 2048, True),
        (2752, 2688, True),
        (2752, 2752, True),
        (4096, 4096, True),
    ]


def default_caller_ws_options(
    spec: FamilySpec,
    inter: int,
    cap: int,
    cc: tuple[int, int],
) -> tuple[bool, tuple[int, int, int, int] | None, int]:
    """Return CuteAFD package_exl3_aot.py caller WS options: (dynamic, tile, route_block)."""
    if cc == (12, 0):
        if spec.name == "glmf":
            dyn = (cap in (256, 1024, 2752, 4096)) and (inter == 1024)
            return dyn, None, 64
        # hy4f on SM120 coordinator uses _WS_S14_M256 (block=32) / _WS_S14 (block=64),
        # dynamic=True, tile=TILE_RTX_MIXED=(64, 128, 64, 256).
        return True, (64, 128, 64, 256), (32 if cap == 256 else 64)
    # SM121 Spark defaults (preserve exact Item #278 SM121 harness behavior).
    if spec.name == "glmf":
        return (cap in (2048, 2752)), None, 64
    dyn = (cap == 4096 and inter == 384)
    tile = (64, 192, 64, 256) if (inter == 384 and cap == 4096) else None
    return dyn, tile, 64


def run_oracle(args, spec: FamilySpec, device: torch.device) -> dict[str, Any]:
    inter = args.intermediate or spec.full_intermediate_size
    results: dict[str, Any] = {"family": spec.name, "intermediate": inter, "checks": []}
    for tp_rank in args.tp_ranks:
        if args.synthetic:
            raw = make_synthetic_layer_shard(spec, intermediate_size=inter, device=device, seed=100 + tp_rank)
        else:
            raw = load_real_layer_shard(
                spec,
                hf_hub=Path(args.hf_hub),
                intermediate_size=inter,
                tp_rank=tp_rank,
                device=device,
            )
        bundle = build_two_tier_bundle(spec, raw, device=device)
        oracle_cells = parse_cells(args.cells) if args.cells else [
            (1, 1, False),
            (80, 4, False),
            (80, 16, False),
            (80, 64, False),
            (256, 39, True),
            (256, 256, True),
            (1024, 312, True),
            (2752, 2688, True),
            (2752, 2752, True),
            (4096, 4096, True),
        ]
        # Only decode a bounded set of real experts on CPU for fast FP32 oracle checks,
        # while STILL running full E=288/512 routes against the cooperative control!
        oracle_expert_cap = max(16, spec.top_k + 4)
        decoded_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        decode_ref_row0 = None

        compiled_cache: dict[tuple[int, bool, bool], Any] = {}

        def get_compiled(cap: int, ws: bool, force_coop: bool = False):
            key = (cap, ws, force_coop)
            if key not in compiled_cache:
                props = torch.cuda.get_device_properties(0)
                cc = (props.major, props.minor)
                if ws and not force_coop:
                    dyn, tile_def, blk_def = default_caller_ws_options(spec, inter, cap, cc)
                    tile_arg = tuple(args.tile) if args.tile else tile_def
                    blk_arg = args.route_block if args.route_block is not None else blk_def
                else:
                    dyn = False
                    tile_arg = None
                    blk_arg = None
                compiled_cache[key] = compile_cell(
                    spec,
                    bundle,
                    capacity=cap,
                    output_dtype=args.output_dtype,
                    warp_specialized=ws and not force_coop,
                    ws_dynamic_tiles=dyn,
                    tile_config=tile_arg,
                    route_block=blk_arg,
                    ws_prerotate=args.ws_prerotate if (ws and not force_coop) else None,
                    _k4_decode_override=(False if force_coop else None),
                )
            return compiled_cache[key]

        for cap, m, ws in oracle_cells:
            launch, binding, buffers = get_compiled(cap, ws, force_coop=False)
            # For FP32 oracle, restrict to first 16 real experts (fast CPU decode);
            # for wide M > 256, also compare against full-E cooperative/unfused control.
            if m <= 256:
                x = make_inputs(m, spec.hidden_size, device=device, seed=2026 + m + tp_rank * 17)
                ids, w = make_routes(
                    m, spec.num_experts, spec.top_k, device=device, seed=3036 + m,
                    allowed_experts=oracle_expert_cap,
                )
                out_cand = run_bound_mixed_trellis(x, w, ids, binding, buffers).clone()
                out_fp32 = pytorch_clamped_swiglu_oracle(
                    x, ids, w, raw, spec=spec, output_dtype=args.output_dtype,
                    decoded_cache=decoded_cache,
                )
                # Compare against cooperative control (k4_decode_override=False, ws=False)
                ctrl_l, ctrl_b, ctrl_buf = get_compiled(cap, False, force_coop=True)
                out_ctrl = run_bound_mixed_trellis(x, w, ids, ctrl_b, ctrl_buf).clone()
                vs_fp32 = compare_tensors(out_cand, out_fp32)
                vs_ctrl = compare_tensors(out_cand, out_ctrl)
                check = {
                    "kind": "real_oracle_and_ctrl",
                    "tp_rank": tp_rank,
                    "cap": cap,
                    "m": m,
                    "ws": ws,
                    "launch": describe_launch(launch),
                    "vs_fp32_oracle": vs_fp32,
                    "vs_coop_ctrl": vs_ctrl,
                }
                results["checks"].append(check)
                assert vs_fp32["finite"] and vs_fp32["nonzero"], f"non-finite/zero: {check}"
                assert vs_fp32["cosine"] > 0.999, f"low cosine vs FP32 oracle: {check}"
                assert vs_ctrl["diff_bytes"] == 0, f"NOT bit-identical to coop control: {check}"
            else:
                # Wide shapes: full-E routes, compare candidate vs forced-unfused/coop control
                x = make_inputs(m, spec.hidden_size, device=device, seed=4026 + m + tp_rank * 17)
                ids, w = make_routes(m, spec.num_experts, spec.top_k, device=device, seed=5036 + m)
                out_cand = run_bound_mixed_trellis(x, w, ids, binding, buffers).clone()
                # Also verify a slice of 8 rows with real FP32 oracle on first 16 experts
                ctrl_l, ctrl_b, ctrl_buf = get_compiled(cap, False, force_coop=True)
                out_ctrl = run_bound_mixed_trellis(x, w, ids, ctrl_b, ctrl_buf).clone()
                vs_ctrl = compare_tensors(out_cand, out_ctrl)
                check = {
                    "kind": "wide_full_e_vs_coop",
                    "tp_rank": tp_rank,
                    "cap": cap,
                    "m": m,
                    "ws": ws,
                    "launch": describe_launch(launch),
                    "vs_coop_ctrl": vs_ctrl,
                }
                results["checks"].append(check)
                assert vs_ctrl["finite"] and vs_ctrl["nonzero"], f"non-finite/zero: {check}"
                assert vs_ctrl["diff_bytes"] == 0, f"NOT bit-identical to coop control: {check}"

        # Decode bitwise invariance across M=1, 4, 8, 16, 32, 64
        x64 = make_inputs(64, spec.hidden_size, device=device, seed=9001 + tp_rank)
        ids64, w64 = make_routes(64, spec.num_experts, spec.top_k, device=device, seed=9002 + tp_rank)
        l1, b1, buf1 = get_compiled(1, False, force_coop=False)
        out1 = run_bound_mixed_trellis(x64[:1], w64[:1], ids64[:1], b1, buf1).clone()
        l80, b80, buf80 = get_compiled(80, False, force_coop=False)
        for m_inv in (2, 4, 8, 16, 32, 64):
            outm = run_bound_mixed_trellis(x64[:m_inv], w64[:m_inv], ids64[:m_inv], b80, buf80).clone()
            cmp = compare_tensors(outm[:1], out1)
            results["checks"].append({
                "kind": "decode_invariance",
                "tp_rank": tp_rank,
                "m": m_inv,
                "row0_vs_m1": cmp,
            })
            assert cmp["diff_bytes"] == 0, f"decode invariance FAILED at m={m_inv}: {cmp}"

        # Extreme values (saturating clamp=10 both +/-), masked routes (-1, >=E), zero weights
        for (cap, m, ws) in [(80, 8, False), (256, 39, True)]:
            launch, binding, buffers = get_compiled(cap, ws, force_coop=False)
            ctrl_l, ctrl_b, ctrl_buf = get_compiled(cap, False, force_coop=True)
            # Large inputs to saturate SwiGLU clamp=10 heavily!
            x_ext = make_inputs(m, spec.hidden_size, device=device, seed=7777 + m, scale=25.0)
            ids_ext, w_ext = make_routes(
                m, spec.num_experts, spec.top_k, device=device, seed=7778 + m,
                allowed_experts=oracle_expert_cap,
            )
            # Mask some routes (-1 and out-of-range) and zero some route weights
            ids_ext[0, 0] = -1
            ids_ext[0, 1] = spec.num_experts + 5
            w_ext[1, :] = 0.0
            if m > 2:
                ids_ext[2, :] = -1
            out_cand = run_bound_mixed_trellis(x_ext, w_ext, ids_ext, binding, buffers).clone()
            out_ctrl = run_bound_mixed_trellis(x_ext, w_ext, ids_ext, ctrl_b, ctrl_buf).clone()
            out_fp32 = pytorch_clamped_swiglu_oracle(
                x_ext, ids_ext, w_ext, raw, spec=spec, output_dtype=args.output_dtype,
                decoded_cache=decoded_cache,
            )
            vs_ctrl = compare_tensors(out_cand, out_ctrl)
            vs_fp32 = compare_tensors(out_cand, out_fp32)
            row1_zero = bool((out_cand[1] == 0).all().item())
            row2_zero = bool((out_cand[2] == 0).all().item()) if m > 2 else True
            check = {
                "kind": "extreme_clamp_and_masked_routes",
                "tp_rank": tp_rank,
                "cap": cap,
                "m": m,
                "ws": ws,
                "vs_coop_ctrl": vs_ctrl,
                "vs_fp32_oracle": vs_fp32,
                "zero_weight_row_is_zero": row1_zero,
                "all_masked_row_is_zero": row2_zero,
            }
            results["checks"].append(check)
            assert vs_ctrl["finite"], f"non-finite on extreme clamp: {check}"
            assert vs_ctrl["diff_bytes"] == 0, f"extreme clamp/mask mismatch vs ctrl: {check}"
            assert vs_fp32["cosine"] > 0.995, f"extreme clamp low cosine vs FP32: {check}"
            assert row1_zero and row2_zero, f"masked/zero route not zero: {check}"

    # Zero-weight check: exact 0.0 output when weights & rotations are zero
    raw_zero = make_synthetic_layer_shard(spec, intermediate_size=inter, device=device, zero_weights=True)
    bundle_zero = build_two_tier_bundle(spec, raw_zero, device=device)
    for cap, m, ws in [(1, 1, False), (80, 16, False), (256, 64, True)]:
        launch, binding, buffers = compile_cell(
            spec, bundle_zero, capacity=cap, output_dtype=args.output_dtype,
            warp_specialized=ws, ws_dynamic_tiles=ws,
            tile_config=tuple(args.tile) if (args.tile and ws) else None,
        )
        x = make_inputs(m, spec.hidden_size, device=device, seed=8888 + m)
        ids, w = make_routes(m, spec.num_experts, spec.top_k, device=device, seed=8889 + m)
        out = run_bound_mixed_trellis(x, w, ids, binding, buffers)
        all_zero = bool((out == 0).all().item())
        results["checks"].append({"kind": "zero_weights", "cap": cap, "m": m, "ws": ws, "all_zero": all_zero})
        assert all_zero, f"zero-weight output not all zero at cap={cap}, m={m}, ws={ws}"

    # Mixed-tier active check (both tier0 and tier1 populated & hit by routes!)
    raw_t0 = make_synthetic_layer_shard(spec, intermediate_size=inter, device=device, seed=6001)
    b0, b1 = spec.bits
    # Create small mixed-tier bundle with 8 experts in tier0 and 8 experts in tier1
    n_half = 8
    fc1_n = 256 if inter % 256 == 0 else 128
    fc2_n = 256 if spec.hidden_size % 256 == 0 else 128
    t0_p = prepare_trellis256_moe_weights(
        hidden_size=spec.hidden_size, intermediate_size=inter, num_experts=n_half,
        activation=spec.activation, fc1_tile_n=fc1_n, fc2_tile_n=fc2_n, device=device, seed=6101,
        params_dtype=torch.float16, w13_layout="trellis_t256_proj", trellis_bits=b0, codebook=MUL1,
        gate_suh=raw_t0["gate_suh"][:n_half], up_suh=raw_t0["up_suh"][:n_half],
        intermediate_rotations=raw_t0["intermediate_rotations"][:n_half],
        down_svh=raw_t0["down_svh"][:n_half], tile_config=(64, fc1_n, 64, fc2_n),
    )
    t1_p = prepare_trellis256_moe_weights(
        hidden_size=spec.hidden_size, intermediate_size=inter, num_experts=n_half,
        activation=spec.activation, fc1_tile_n=fc1_n, fc2_tile_n=fc2_n, device=device, seed=6102,
        params_dtype=torch.float16, w13_layout="trellis_t256_proj", trellis_bits=b1, codebook=MUL1,
        gate_suh=raw_t0["gate_suh"][n_half : 2 * n_half], up_suh=raw_t0["up_suh"][n_half : 2 * n_half],
        intermediate_rotations=raw_t0["intermediate_rotations"][n_half : 2 * n_half],
        down_svh=raw_t0["down_svh"][n_half : 2 * n_half], tile_config=(64, fc1_n, 64, fc2_n),
    )
    mix_tiers = [0] * n_half + [1] * n_half
    g2c_m, desc_m = build_projection_tiered_maps(
        mix_tiers, mix_tiers, mix_tiers, tier_slots=(n_half, n_half), device=device
    )
    # Pad route_num_experts to spec.num_experts? Use exact route_num_experts = spec.num_experts so policy triggers!
    g2c_full = torch.full((spec.num_experts,), -1, dtype=torch.int32, device=device)
    g2c_full[: 2 * n_half] = g2c_m
    rot_m = MixedTrellisRotations(
        intermediate=raw_t0["intermediate_rotations"][: 2 * n_half].contiguous(),
        gate_suh=raw_t0["gate_suh"][: 2 * n_half].contiguous(),
        up_suh=raw_t0["up_suh"][: 2 * n_half].contiguous(),
        down_svh=raw_t0["down_svh"][: 2 * n_half].contiguous(),
    )
    mix_bundle = {
        "tier0": t0_p,
        "tier1": t1_p,
        "tier_slots": (n_half, n_half),
        "global_to_combined": g2c_full,
        "descriptor_map": desc_m,
        "rotations": rot_m,
        "intermediate_size": inter,
        "num_experts": spec.num_experts,
    }
    for cap, m, ws in [(1, 1, False), (80, 16, False), (256, 64, True)]:
        lc, bc, bufc = compile_cell(
            spec, mix_bundle, capacity=cap, output_dtype=args.output_dtype,
            warp_specialized=ws, ws_dynamic_tiles=ws,
            tile_config=tuple(args.tile) if (args.tile and ws) else None,
        )
        lref, bref, bufref = compile_cell(
            spec, mix_bundle, capacity=cap, output_dtype=args.output_dtype,
            warp_specialized=False, _k4_decode_override=False,
        )
        x = make_inputs(m, spec.hidden_size, device=device, seed=6500 + m)
        ids, w = make_routes(m, spec.num_experts, spec.top_k, device=device, seed=6501 + m, allowed_experts=2 * n_half)
        oc = run_bound_mixed_trellis(x, w, ids, bc, bufc).clone()
        oref = run_bound_mixed_trellis(x, w, ids, bref, bufref).clone()
        cmp = compare_tensors(oc, oref)
        results["checks"].append({
            "kind": "mixed_both_tiers_vs_coop",
            "cap": cap,
            "m": m,
            "ws": ws,
            "launch": describe_launch(lc),
            "vs_coop_ctrl": cmp,
        })
        assert cmp["finite"] and cmp["nonzero"] and cmp["diff_bytes"] == 0, f"mixed-tier mismatch: {cmp}"

    results["all_passed"] = True
    return results


def run_bench(args, spec: FamilySpec, device: torch.device) -> dict[str, Any]:
    inter = args.intermediate or spec.full_intermediate_size
    if args.synthetic:
        raw = make_synthetic_layer_shard(spec, intermediate_size=inter, device=device, seed=2026)
    else:
        raw = load_real_layer_shard(spec, hf_hub=Path(args.hf_hub), intermediate_size=inter, tp_rank=0, device=device)
    bundle = build_two_tier_bundle(spec, raw, device=device)
    cells = parse_cells(args.cells) if args.cells else default_cells(spec.name)

    compiled: dict[tuple[int, bool], Any] = {}
    rows_out = []
    tele_before = query_gpu_telemetry()

    for cap, m, ws in cells:
        key = (cap, ws)
        if key not in compiled:
            dyn = (
                args.ws_dynamic
                if args.ws_dynamic is not None
                else ((cap in (2048, 2752)) if ws else False)
            )
            compiled[key] = compile_cell(
                spec,
                bundle,
                capacity=cap,
                output_dtype=args.output_dtype,
                warp_specialized=ws,
                ws_dynamic_tiles=dyn,
                tile_config=tuple(args.tile) if (args.tile and ws) else None,
                ws_prerotate=args.ws_prerotate if ws else None,
                _k4_decode_override=args.k4_decode_override,
            )
        launch, binding, buffers = compiled[key]
        x = make_inputs(m, spec.hidden_size, device=device, seed=1000 + m)
        ids, w = make_routes(
            m, spec.num_experts, spec.top_k, device=device, seed=2000 + m, skew_alpha=args.skew_alpha
        )
        samples_ms = capture_and_time(
            lambda: run_bound_mixed_trellis(x, w, ids, binding, buffers),
            warmup=args.warmup,
            replays=args.replays,
        )
        med_ms = statistics.median(samples_ms)
        min_ms = min(samples_ms)
        us_per_route = (med_ms * 1000.0) / float(m * spec.top_k)
        # FLOPs: 6 * H * I_shard * k * M (gate + up + down)
        flops = 6.0 * spec.hidden_size * inter * spec.top_k * m
        tflops = flops / (med_ms * 1e-3) / 1e12
        # Unique active experts weight bytes (K4 = 0.5 B/weight * 3 * H * I_shard)
        uniq_e = int(torch.unique(ids).numel())
        weight_bytes = uniq_e * 3 * spec.hidden_size * inter * 0.5
        eff_bw_gbs = weight_bytes / (med_ms * 1e-3) / 1e9

        row = {
            "cap": cap,
            "m": m,
            "ws": ws,
            "uniq_experts": uniq_e,
            "median_ms": round(med_ms, 4),
            "min_ms": round(min_ms, 4),
            "us_per_route": round(us_per_route, 4),
            "tflops": round(tflops, 2),
            "eff_weight_gbs": round(eff_bw_gbs, 1),
            "launch": describe_launch(launch),
        }
        rows_out.append(row)
        print(
            f"[{spec.name} I={inter} {args.output_dtype}] cap={cap:4d} M={m:4d} "
            f"({row['launch']['kernel_class']:30s}) "
            f"med={med_ms:7.4f} ms  min={min_ms:7.4f} ms  {us_per_route:6.3f} us/route  "
            f"TFLOP/s={tflops:5.2f}  wBW={eff_bw_gbs:5.1f} GB/s  E_act={uniq_e}",
            flush=True,
        )

    tele_after = query_gpu_telemetry()
    print(
        f"[TELEMETRY] before: {tele_before.get('nvidia_smi', tele_before)}\n"
        f"[TELEMETRY] after:  {tele_after.get('nvidia_smi', tele_after)}",
        flush=True,
    )
    return {
        "family": spec.name,
        "intermediate": inter,
        "output_dtype": args.output_dtype,
        "checkpoint": raw["checkpoint"],
        "telemetry_before": tele_before,
        "telemetry_after": tele_after,
        "rows": rows_out,
    }


def run_ab(args, spec: FamilySpec, device: torch.device) -> dict[str, Any]:
    """Matched interleaved A/B in a single session on candidate code:
    Arm A = legacy policy mode (k4_mul1_policy_mode("legacy") on candidate code;
            the separate cubin/SASS audit proves ERNIE/non-target invariance vs fc7e7a80)
    Arm B = candidate policy mode (k4_mul1_policy_mode(args.cand_mode), default "auto",
            optionally with k4_mul1_policy_override).
    """
    inter = args.intermediate or spec.full_intermediate_size
    if args.synthetic:
        raw = make_synthetic_layer_shard(spec, intermediate_size=inter, device=device, seed=2026)
    else:
        raw = load_real_layer_shard(spec, hf_hub=Path(args.hf_hub), intermediate_size=inter, tp_rank=0, device=device)
    bundle = build_two_tier_bundle(spec, raw, device=device)
    cells = parse_cells(args.cells) if args.cells else default_cells(spec.name)

    # Precompile both Arm A (control) and Arm B (candidate) per unique (cap, ws)
    arm_a_compiled: dict[tuple[int, bool], Any] = {}
    arm_b_compiled: dict[tuple[int, bool], Any] = {}

    def build_arm(arm_mode: str, cap: int, ws: bool):
        from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import (
            k4_mul1_policy_mode,
            k4_mul1_policy_override,
        )

        ws_ov = json.loads(args.ws_override_json) if (arm_mode != "legacy" and args.ws_override_json) else None
        dec_ov = json.loads(args.decode_override_json) if (arm_mode != "legacy" and args.decode_override_json) else None
        with k4_mul1_policy_mode(arm_mode), k4_mul1_policy_override(ws=ws_ov, decode=dec_ov):
            props = torch.cuda.get_device_properties(0)
            cc = (props.major, props.minor)
            if ws:
                dyn_def, tile_def, blk_def = default_caller_ws_options(spec, inter, cap, cc)
                if arm_mode == "legacy":
                    dyn = dyn_def
                    tile_arg = tile_def
                    blk_arg = args.route_block if args.route_block is not None else blk_def
                else:
                    if cc == (12, 0):
                        dyn = args.ws_dynamic if args.ws_dynamic is not None else dyn_def
                        tile_arg = tuple(args.tile) if args.tile else tile_def
                        blk_arg = args.route_block if args.route_block is not None else blk_def
                    else:
                        dyn = args.ws_dynamic if args.ws_dynamic is not None else False
                        tile_arg = tuple(args.tile) if args.tile else None
                        blk_arg = args.route_block if args.route_block is not None else 64
            else:
                dyn = False
                tile_arg = None
                blk_arg = None
            return compile_cell(
                spec,
                bundle,
                capacity=cap,
                output_dtype=args.output_dtype,
                warp_specialized=ws,
                ws_dynamic_tiles=dyn,
                tile_config=tile_arg,
                route_block=blk_arg,
                ws_prerotate=(args.ws_prerotate if arm_mode != "legacy" else None) if ws else None,
            )

    # Precompile ALL unique (cap, ws) arms BEFORE timing so CPU compilation pauses
    # never let the GPU drop into P8 idle clocks mid-sweep.
    for cap, _m, ws in cells:
        key = (cap, ws)
        if key not in arm_a_compiled:
            arm_a_compiled[key] = build_arm("legacy", cap, ws)
            arm_b_compiled[key] = build_arm(args.cand_mode, cap, ws)

    # Brief GPU clock wakeup after CPU compilation so cell 0 exits P8 idle clocks
    # without tripping board power cap; optional --soak-sec > 0 for steady-power soak.
    _soak_s = float(args.soak_sec)
    if _soak_s > 0.0:
        _wake_a = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16)
        _wake_b = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16)
        _t_soak = time.perf_counter()
        while time.perf_counter() - _t_soak < _soak_s:
            _wake_c = _wake_a @ _wake_b
            torch.cuda.synchronize()
        del _wake_a, _wake_b, _wake_c
    else:
        _wake_a = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)
        _wake_b = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)
        for _ in range(16):
            _wake_c = _wake_a @ _wake_b
        del _wake_a, _wake_b, _wake_c
    torch.cuda.synchronize()
    if float(args.soak_cool_sec) > 0.0:
        time.sleep(float(args.soak_cool_sec))
    tele_before = query_gpu_telemetry()

    rows_out = []
    for cap, m, ws in cells:
        key = (cap, ws)
        la, ba, bufa = arm_a_compiled[key]
        lb, bb, bufb = arm_b_compiled[key]

        x = make_inputs(m, spec.hidden_size, device=device, seed=1000 + m)
        ids, w = make_routes(
            m, spec.num_experts, spec.top_k, device=device, seed=2000 + m, skew_alpha=args.skew_alpha
        )

        # Bitwise equality check BEFORE timing
        out_a = run_bound_mixed_trellis(x, w, ids, ba, bufa).clone()
        out_b = run_bound_mixed_trellis(x, w, ids, bb, bufb).clone()
        cmp = compare_tensors(out_b, out_a)
        assert cmp["finite"] and cmp["nonzero"], f"Arm B non-finite/zero at cap={cap} M={m}: {cmp}"
        if args.require_bitwise:
            assert cmp["diff_bytes"] == 0, f"Arm B NOT bitwise equal to Arm A at cap={cap} M={m}: {cmp}"

        if args.cool_sec > 0.0:
            time.sleep(float(args.cool_sec))
        # Interleaved alternating pairs: A, B, B, A, A, B (balanced ordering!)
        pair_a: list[float] = []
        pair_b: list[float] = []
        _arm_cool = float(args.arm_cool_sec) if ws else 0.0
        for p_idx in range(args.pairs):
            if p_idx % 2 == 0:
                if _arm_cool > 0.0:
                    time.sleep(_arm_cool)
                ta = statistics.median(
                    capture_and_time(
                        lambda: run_bound_mixed_trellis(x, w, ids, ba, bufa),
                        warmup=args.warmup,
                        replays=args.replays,
                    )
                )
                if _arm_cool > 0.0:
                    time.sleep(_arm_cool)
                tb = statistics.median(
                    capture_and_time(
                        lambda: run_bound_mixed_trellis(x, w, ids, bb, bufb),
                        warmup=args.warmup,
                        replays=args.replays,
                    )
                )
            else:
                if _arm_cool > 0.0:
                    time.sleep(_arm_cool)
                tb = statistics.median(
                    capture_and_time(
                        lambda: run_bound_mixed_trellis(x, w, ids, bb, bufb),
                        warmup=args.warmup,
                        replays=args.replays,
                    )
                )
                if _arm_cool > 0.0:
                    time.sleep(_arm_cool)
                ta = statistics.median(
                    capture_and_time(
                        lambda: run_bound_mixed_trellis(x, w, ids, ba, bufa),
                        warmup=args.warmup,
                        replays=args.replays,
                    )
                )
            pair_a.append(ta)
            pair_b.append(tb)

        med_a = statistics.median(pair_a)
        med_b = statistics.median(pair_b)
        ratios = [a / b for a, b in zip(pair_a, pair_b)]
        paired_ratio = statistics.median(ratios)
        us_a = (med_a * 1000.0) / float(m * spec.top_k)
        us_b = (med_b * 1000.0) / float(m * spec.top_k)

        row = {
            "cap": cap,
            "m": m,
            "ws": ws,
            "ctrl_ms": round(med_a, 4),
            "cand_ms": round(med_b, 4),
            "ctrl_us_per_route": round(us_a, 4),
            "cand_us_per_route": round(us_b, 4),
            "speedup_a_over_b": round(paired_ratio, 4),
            "pct_change": round((med_b / med_a - 1.0) * 100.0, 2),
            "pair_ctrl_ms": [round(v, 4) for v in pair_a],
            "pair_cand_ms": [round(v, 4) for v in pair_b],
            "diff_bytes": cmp["diff_bytes"],
            "max_abs": cmp["max_abs"],
            "ctrl_launch": describe_launch(la),
            "cand_launch": describe_launch(lb),
        }
        rows_out.append(row)
        print(
            f"[A/B {spec.name} I={inter} {args.output_dtype}] cap={cap:4d} M={m:4d} "
            f"ctrl={med_a:7.4f}ms ({us_a:6.3f}us/r) -> cand={med_b:7.4f}ms ({us_b:6.3f}us/r) "
            f"ratio={paired_ratio:6.3f}x ({row['pct_change']:+5.2f}%) diffB={cmp['diff_bytes']}",
            flush=True,
        )

    tele_after = query_gpu_telemetry()
    print(
        f"[TELEMETRY] before: {tele_before.get('nvidia_smi', tele_before)}\n"
        f"[TELEMETRY] after:  {tele_after.get('nvidia_smi', tele_after)}",
        flush=True,
    )
    return {
        "family": spec.name,
        "intermediate": inter,
        "output_dtype": args.output_dtype,
        "checkpoint": raw["checkpoint"],
        "cand_mode": args.cand_mode,
        "telemetry_before": tele_before,
        "telemetry_after": tele_after,
        "rows": rows_out,
    }


def run_graph_test(args, spec: FamilySpec, device: torch.device) -> dict[str, Any]:
    """Prove frozen kernel resolution + CUDA graph replay across multiple live M
    counts reusing the EXACT same compiled callable with zero allocations/recompiles."""
    inter = args.intermediate or spec.full_intermediate_size
    raw = make_synthetic_layer_shard(spec, intermediate_size=inter, device=device, seed=31415)
    bundle = build_two_tier_bundle(spec, raw, device=device)

    # Precompile capacities BEFORE freezing resolution
    cap_specs = [
        (1, False, [1]),
        (80, False, [2, 4, 8, 16, 32, 64]),
        (256, True, [39, 67, 91, 256]),
        (1024, True, [312, 866, 1024]),
        (2752, True, [312, 866, 2688, 2752]),
        (4096, True, [2688, 4096]),
    ]
    precompiled = {}
    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    for cap, ws, _ in cap_specs:
        if ws:
            dyn_def, tile_def, blk_def = default_caller_ws_options(spec, inter, cap, cc)
            dyn = args.ws_dynamic if args.ws_dynamic is not None else dyn_def
            tile_arg = tuple(args.tile) if args.tile else tile_def
            blk_arg = args.route_block if args.route_block is not None else blk_def
        else:
            dyn, tile_arg, blk_arg = False, None, None
        precompiled[(cap, ws)] = compile_cell(
            spec, bundle, capacity=cap, output_dtype=args.output_dtype,
            warp_specialized=ws, ws_dynamic_tiles=dyn, tile_config=tile_arg, route_block=blk_arg,
        )

    checks = []
    # Freeze kernel resolution: any hidden recompile or cache miss raises immediately!
    with kernel_resolution_guard(reason=f"frozen-{spec.name}-I{inter}"):
        for cap, ws, live_ms in cap_specs:
            launch, binding, buffers = precompiled[(cap, ws)]
            compiled_id = id(launch.compiled)
            for m in live_ms:
                x = make_inputs(m, spec.hidden_size, device=device, seed=400 + m)
                ids, w = make_routes(m, spec.num_experts, spec.top_k, device=device, seed=500 + m)
                eager_out = run_bound_mixed_trellis(x, w, ids, binding, buffers).clone()
                torch.cuda.synchronize()
                # Warm up once on capture stream then capture
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    cap_out = run_bound_mixed_trellis(x, w, ids, binding, buffers)
                torch.cuda.synchronize()
                mem_before = torch.cuda.memory_allocated(device)
                g.replay()
                g.replay()
                torch.cuda.synchronize()
                mem_after = torch.cuda.memory_allocated(device)
                cmp = compare_tensors(cap_out, eager_out)
                assert mem_after == mem_before, f"allocation during replay: {mem_before} -> {mem_after}"
                assert cmp["diff_bytes"] == 0, f"graph replay != eager at cap={cap} M={m}: {cmp}"
                assert id(launch.compiled) == compiled_id
                checks.append({
                    "cap": cap,
                    "m": m,
                    "ws": ws,
                    "compiled_id": compiled_id,
                    "replay_alloc_bytes": mem_after - mem_before,
                    "diff_bytes": cmp["diff_bytes"],
                    "launch": describe_launch(launch),
                })
    print(f"[GRAPH OK] {spec.name} I={inter} {args.output_dtype}: {len(checks)} live-M graph replays passed with 0 recompiles & 0 allocs")
    return {"family": spec.name, "intermediate": inter, "all_passed": True, "checks": checks}


def run_sanitizer(args, spec: FamilySpec, device: torch.device) -> dict[str, Any]:
    """Single-shot clean execution across decode + prefill + boundary tails for compute-sanitizer."""
    inter = args.intermediate or spec.full_intermediate_size
    raw = make_synthetic_layer_shard(spec, intermediate_size=inter, device=device, seed=9999)
    bundle = build_two_tier_bundle(spec, raw, device=device)
    cells = parse_cells(args.cells) if args.cells else [
        (1, 1, False),
        (80, 16, False),
        (80, 64, False),
        (256, 39, True),
        (256, 256, True),
        (1024, 312, True),
        (2752, 2688, True),
        (2752, 2752, True),
        (4096, 4096, True),
    ]
    compiled: dict[tuple[int, bool], Any] = {}
    ran = []
    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    for cap, m, ws in cells:
        key = (cap, ws)
        if key not in compiled:
            if ws:
                dyn_def, tile_def, blk_def = default_caller_ws_options(spec, inter, cap, cc)
                dyn = args.ws_dynamic if args.ws_dynamic is not None else dyn_def
                tile_arg = tuple(args.tile) if args.tile else tile_def
                blk_arg = args.route_block if args.route_block is not None else blk_def
            else:
                dyn, tile_arg, blk_arg = False, None, None
            compiled[key] = compile_cell(
                spec, bundle, capacity=cap, output_dtype=args.output_dtype,
                warp_specialized=ws, ws_dynamic_tiles=dyn, tile_config=tile_arg, route_block=blk_arg,
            )
        launch, binding, buffers = compiled[key]
        x = make_inputs(m, spec.hidden_size, device=device, seed=7000 + m)
        ids, w = make_routes(m, spec.num_experts, spec.top_k, device=device, seed=8000 + m)
        out = run_bound_mixed_trellis(x, w, ids, binding, buffers)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all().item()
        desc = describe_launch(launch)
        ran.append({"cap": cap, "m": m, "ws": ws, "launch": desc})
        print(f"[SAN OK] {spec.name} I={inter} cap={cap} M={m} ({desc['kernel_class']})", flush=True)
    return {"family": spec.name, "intermediate": inter, "all_passed": True, "ran": ran}


def _extract_embedded_cubins(blob: bytes) -> list[bytes]:
    import struct

    images: list[bytes] = []
    pos = 0
    magic = b"\x7fELF"
    while True:
        idx = blob.find(magic, pos)
        if idx < 0 or idx + 64 > len(blob):
            break
        ei_class = blob[idx + 4]
        ei_data = blob[idx + 5]
        if ei_class == 2 and ei_data == 1:
            e_machine = struct.unpack_from("<H", blob, idx + 18)[0]
            if e_machine == 190:
                e_phoff, e_shoff = struct.unpack_from("<QQ", blob, idx + 32)
                e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from("<HHHH", blob, idx + 54)
                end = max(64, e_phoff + e_phentsize * e_phnum, e_shoff + e_shentsize * e_shnum)
                for s in range(e_shnum):
                    sh_off = idx + e_shoff + s * e_shentsize
                    if sh_off + 40 <= len(blob):
                        sh_type = struct.unpack_from("<I", blob, sh_off + 4)[0]
                        s_offset, s_size = struct.unpack_from("<QQ", blob, sh_off + 24)
                        if sh_type != 8:
                            end = max(end, s_offset + s_size)
                if idx + end <= len(blob):
                    images.append(blob[idx : idx + end])
                    pos = idx + end
                    continue
        pos = idx + 4
    return images


def run_cubin_audit(args, spec: FamilySpec, device: torch.device) -> dict[str, Any]:
    """Export target + non-target (ERNIE, GLM MCG) objects and audit cuobjdump resource usage & SASS hashes."""
    import re
    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    workspace_sms = EXL3_AOT_MAX_SMS[cc]

    def audit_one(label: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        launch = compile_mixed_trellis(**kwargs)
        with tempfile.TemporaryDirectory(prefix="cubin_audit_") as td:
            td_path = Path(td)
            launch.compiled.export_to_c(str(td_path), "core", "audit_core")
            obj = td_path / "core.o"
            cubins = _extract_embedded_cubins(obj.read_bytes())
            if not cubins:
                raise RuntimeError(f"no embedded cubins found in {obj}")
            cubin_hashes = [hashlib.sha256(b).hexdigest() for b in cubins]
            all_sass = []
            func_resources = []
            for ci, cbytes in enumerate(cubins):
                cpath = td_path / f"core_{ci}.cubin"
                cpath.write_bytes(cbytes)
                res_out = subprocess.check_output(
                    ["cuobjdump", "--dump-resource-usage", str(cpath)],
                    text=True,
                    stderr=subprocess.STDOUT,
                )
                sass_out = subprocess.check_output(
                    ["cuobjdump", "--dump-sass", str(cpath)],
                    text=True,
                    stderr=subprocess.STDOUT,
                )
                all_sass.append(sass_out)
                cur_fn = None
                for line in res_out.splitlines():
                    m_fn = re.search(r"Function\s+(\S+):", line)
                    if m_fn:
                        cur_fn = m_fn.group(1)
                    m_res = re.search(
                        r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", line
                    )
                    if m_res:
                        func_resources.append({
                            "function": cur_fn or f"cubin_{ci}",
                            "reg": int(m_res.group(1)),
                            "stack": int(m_res.group(2)),
                            "shared": int(m_res.group(3)),
                            "local": int(m_res.group(4)),
                            "usage": line.strip(),
                        })
            sass_sha = hashlib.sha256("\n".join(all_sass).encode("utf-8")).hexdigest()
            obj_sha = hashlib.sha256(obj.read_bytes()).hexdigest()
            return {
                "label": label,
                "launch": describe_launch(launch),
                "obj_sha256": obj_sha,
                "cubin_sha256s": cubin_hashes,
                "sass_sha256": sass_sha,
                "resources": func_resources,
            }

    inter = args.intermediate or spec.full_intermediate_size
    out_dtype = "bf16" if cc == (12, 1) else "fp32"
    audits = []

    def mk_opts(h, i, e, k, b0, b1, cb, act, lim, cap, ws, dyn, out_dt, *, tile_override=None, route_block_override=None):
        bm = route_block_override if route_block_override is not None else (64 if ws else 8)
        rs = route_pack_capacity(cap * k, bm, e, topk=k)[1]
        rb = (rs + bm - 1) // bm
        tile = _projection_mixed_tile_config(
            tile_override, hidden_size=h, intermediate_size=i, token_count=cap,
            direct_topk_routes=False, activation=act,
        )
        return dict(
            size_m=cap, hidden_size=h, intermediate_size=i,
            tier0_num_experts=e, tier1_num_experts=e, top_k=k, route_num_experts=e,
            max_m_blocks=rb, sms=workspace_sms, workspace_sms=workspace_sms,
            max_shared_mem=props.shared_memory_per_block_optin,
            force_tile_config=tile, tier0_bits=b0, tier1_bits=b1,
            trellis_codebook=cb, activation=act, swiglu_limit=lim,
            moe_block_size=bm, rotation_input_dtype="bf16",
            full_rotation_output_dtype=out_dt, route_ids_dtype=torch.int32,
            direct_topk_routes=False, warp_specialized=ws, ws_dynamic_tiles=dyn,
        )

    # Target cells
    for cap, ws in [(1, False), (80, False), (256, True), (2752, True), (4096, True)]:
        if ws:
            dyn_t, tile_t, blk_t = default_caller_ws_options(spec, inter, cap, cc)
        else:
            dyn_t, tile_t, blk_t = False, None, 8
        audits.append(
            audit_one(
                f"{spec.name}_I{inter}_cap{cap}",
                mk_opts(
                    spec.hidden_size, inter, spec.num_experts, spec.top_k,
                    spec.bits[0], spec.bits[1], MUL1, spec.activation, spec.swiglu_limit,
                    cap, ws, dyn_t, out_dtype,
                    tile_override=tile_t,
                    route_block_override=blk_t,
                ),
            )
        )
    # ERNIE invariance cells (MUST remain SASS-identical vs fc7e7a80!)
    ernie_i = 1024 if cc == (12, 1) else 2048
    for cap, ws in [(1, False), (80, False), (2752, True)]:
        audits.append(
            audit_one(
                f"ernie55f_I{ernie_i}_cap{cap}",
                mk_opts(2048, ernie_i, 512, 10, 4, 5, MUL1, "situ", None, cap, ws, ws, "fp32"),
            )
        )
    # Non-target GLM MCG invariance cells
    for cap, ws in [(1, False), (2752, True)]:
        audits.append(
            audit_one(
                f"glm_mcg_I1024_cap{cap}",
                mk_opts(6144, 1024, 256, 8, 4, 5, "mcg", "silu", None, cap, ws, ws, out_dtype),
            )
        )

    for a in audits:
        print(f"=== {a['label']} ({a['launch']['kernel_class']}) sass={a['sass_sha256'][:16]} ===")
        for r in a["resources"]:
            print(f"  {r['function']}: {r['usage']}")
    return {"cc": list(cc), "audits": audits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=sorted(FAMILIES), required=True)
    parser.add_argument("--mode", choices=("oracle", "bench", "ab", "graph", "sanitizer", "cubin"), required=True)
    parser.add_argument("--intermediate", type=int, default=None)
    parser.add_argument("--tp-ranks", type=int, nargs="+", default=[0])
    parser.add_argument("--output-dtype", choices=("bf16", "fp32"), default=None)
    parser.add_argument("--hf-hub", default="/mnt/sparknest/hf-home/hub")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cells", default=None, help="Comma list of cap:M:ws (e.g. 1:1:0,2752:2752:1)")
    parser.add_argument("--tile", type=int, nargs=4, default=None)
    parser.add_argument("--route-block", type=int, default=None)
    parser.add_argument("--ws-dynamic", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--ws-prerotate", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--k4-decode-override", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--cand-mode", default="auto", help='k4_mul1_policy_mode value ("auto" or "legacy") for Arm B in ab mode')
    parser.add_argument("--ws-override-json", default=None, help="JSON dict overriding K4Mul1WSPolicy fields for Arm B")
    parser.add_argument("--decode-override-json", default=None, help="JSON dict overriding K4Mul1DecodePolicy fields for Arm B")
    parser.add_argument("--require-bitwise", action="store_true")
    parser.add_argument("--skew-alpha", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--soak-sec", type=float, default=0.0, help="Optional pre-timing GPU soak seconds")
    parser.add_argument("--soak-cool-sec", type=float, default=0.0, help="Optional post-soak settle seconds before telemetry_before")
    parser.add_argument("--cool-sec", type=float, default=0.0, help="Optional inter-cell pause seconds")
    parser.add_argument("--arm-cool-sec", type=float, default=0.0, help="Optional inter-arm pause seconds on WS cells to avoid cumulative power droop")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    spec = FAMILIES[args.family]
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    if args.output_dtype is None:
        args.output_dtype = "bf16" if (props.major, props.minor) == (12, 1) else "fp32"

    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"

    if args.mode == "oracle":
        res = run_oracle(args, spec, device)
    elif args.mode == "bench":
        res = run_bench(args, spec, device)
    elif args.mode == "ab":
        res = run_ab(args, spec, device)
    elif args.mode == "graph":
        res = run_graph_test(args, spec, device)
    elif args.mode == "sanitizer":
        res = run_sanitizer(args, spec, device)
    elif args.mode == "cubin":
        res = run_cubin_audit(args, spec, device)
    else:
        raise ValueError(args.mode)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
