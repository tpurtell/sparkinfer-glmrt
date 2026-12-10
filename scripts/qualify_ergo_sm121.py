#!/usr/bin/env python3
"""Standalone SM121 GPU qualification harness for Amazon Ergo native MXFP4 operators.

Exercises real official Amazon-FMR/Ergo MXFP4 checkpoint weights (never synthetic
checkpoint weights) across shipping SM121 Spark TP shard widths (672, 704, 1024)
plus coordinator widths (2048, 4096), all partial wire formats (bf16, nvfp4, fp8),
per-expert RMSNorm TP combine, shared expert_reply codecs at H=8192, rank-local
attention/norm/residual with big-pid 64-bit addressing, CUDA graph capture/replay
under kernel_resolution_guard, compute-sanitizer workloads, cubin resource usage
audits, and warmed row curves with GPU thermal/clock/throttle telemetry.

Real-checkpoint Ergo EXL3 numerical qualification is explicitly excluded here and
remains PENDING #192 checkpoint sealing; only non-checkpoint EXL3 cubin/structural
resource usage checks are performed when --mode cubin is requested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HIDDEN = 8192
INTERMEDIATE = 4096
EXPERTS = 256
TOPK = 8
EPS = 1e-12
ROPE_THETA = 1_000_000.0
ROUTED_SCALE = 2.8284271247461903

DEFAULT_SNAP = (
    "/mnt/sparknest/hf-home/hub/models--Amazon-FMR--Ergo/"
    "snapshots/746d7568105afa62f08e88f7632cef007897e1be"
)

# Exact TP partitions of INTERMEDIATE=4096 matching expert-PROGRAMS.json & coordinator-PROGRAMS.json
TP_SCHEMES = {
    "tp6": {"input_format": "fp8", "slices": [(0, 704), (704, 704), (1408, 672), (2080, 672), (2752, 672), (3424, 672)]},
    "tp4": {"input_format": "fp8", "slices": [(0, 1024), (1024, 1024), (2048, 1024), (3072, 1024)]},
    "tp2": {"input_format": "bf16", "slices": [(0, 2048), (2048, 2048)]},
    "tp1": {"input_format": "bf16", "slices": [(0, 4096)]},
}

ORACLE_ROW_COUNTS = (0, 1, 2, 4, 8, 16, 32, 39, 64, 67, 91, 256, 312, 866, 1024, 2048, 2688, 2752, 4096)
BENCH_ROW_COUNTS = (1, 4, 8, 16, 32, 64, 256, 312, 866, 1024, 2048, 2688, 2730, 2731, 2752, 4096)
WIRE_FORMATS = ("bf16", "nvfp4", "fp8", "i8")


def query_gpu_telemetry() -> dict:
    fields = [
        "name",
        "uuid",
        "compute_cap",
        "driver_version",
        "clocks.current.sm",
        "clocks.current.memory",
        "clocks.max.sm",
        "temperature.gpu",
        "power.draw",
        "pstate",
        "clocks_event_reasons.active",
    ]
    out = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    vals = [v.strip() for v in out.splitlines()[0].split(",")]
    return dict(zip(fields, vals))


# ---------------------------------------------------------------------------
# Independent pure-PyTorch FP32/BF16 numerical oracles (zero kernel helpers)
# ---------------------------------------------------------------------------

def dequant_mxfp4_weight_f32(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Independent MXFP4 weight decoder: packed [..., N, K//2] u8 + scale [..., N, K//32] u8 -> f32 [..., N, K]."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed.device,
    )
    lo = (packed & 0x0F).long()
    hi = (packed >> 4).long()
    codes = torch.stack((lo, hi), dim=-1).flatten(-2)
    # UE8M0: 2^(code - 127)
    exp = torch.exp2(scale.to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
    return lut[codes] * exp


def oracle_mxfp4_quant_dequant_f32(x: torch.Tensor) -> torch.Tensor:
    """Independent MXFP4 K32 activation quantize->dequantize oracle (matches _pack_quad pow2_ceil_ue8m0 + RNE E2M1)."""
    orig_shape = x.shape
    groups = x.float().reshape(-1, orig_shape[-1] // 32, 32)
    amax = groups.abs().amax(dim=-1).clamp_min(6.0 * (2.0 ** -126))
    # Tensor/tensor IEEE division like the kernels' div_rn_f32: PyTorch CUDA lowers
    # tensor / python_scalar to a reciprocal multiply (e.g. amax=6.0 -> 1.0000001).
    bits = (amax / torch.full_like(amax, 6.0)).contiguous().view(torch.int32)
    scale_u8 = ((bits >> 23) + ((bits & 0x7FFFFF) != 0)).to(torch.uint8)
    scale_f32 = (scale_u8.int() << 23).view(torch.float32)
    scaled = groups / scale_f32.unsqueeze(-1)
    mag = scaled.abs()
    # Exact IEEE RNE to E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} (ties -> even code index)
    q = torch.zeros_like(mag)
    q = torch.where((mag > 0.25) & (mag < 0.75), torch.full_like(q, 0.5), q)
    q = torch.where((mag >= 0.75) & (mag <= 1.25), torch.full_like(q, 1.0), q)
    q = torch.where((mag > 1.25) & (mag < 1.75), torch.full_like(q, 1.5), q)
    q = torch.where((mag >= 1.75) & (mag <= 2.5), torch.full_like(q, 2.0), q)
    q = torch.where((mag > 2.5) & (mag < 3.5), torch.full_like(q, 3.0), q)
    q = torch.where((mag >= 3.5) & (mag <= 5.0), torch.full_like(q, 4.0), q)
    q = torch.where(mag > 5.0, torch.full_like(q, 6.0), q)
    signed = torch.where(torch.signbit(scaled), -q, q)
    return (signed * scale_f32.unsqueeze(-1)).reshape(orig_shape)


def encode_wire_torch(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Independent wire-format encoder (bf16, fp8 K32 UE8M0, nvfp4 K16 E4M3, i8 K1 per-64) running on x.device."""
    if fmt == "bf16":
        return x.to(torch.bfloat16).contiguous()
    xf = x.float().contiguous()
    width = xf.shape[-1]
    lead = xf.shape[:-1]
    if fmt == "i8":
        # u8 codes, one FP16 scale and one u8 zero point per 64 (the integer KV record's Torch oracle).
        from b12x.attention._shared.kv_int_quant import quantize_group64_asym_torch
        codes, scales, zeros = quantize_group64_asym_torch(xf.reshape(-1, width), bits=8)
        out = torch.cat((codes.flatten(-2), scales.contiguous().view(torch.uint8), zeros), dim=-1)
        return out.reshape(*lead, width + width // 32 + width // 64).contiguous()
    if fmt == "fp8":
        groups = xf.reshape(-1, width // 32, 32)
        amax = groups.abs().amax(dim=-1)
        mant, exp2 = torch.frexp(amax.double())
        exp = (exp2 - 9 + (mant > 0.875)).clamp(-127, 127)
        exp = torch.where(amax == 0, torch.full_like(exp, -127), exp)
        scale = torch.exp2(exp).float()
        codes = (exp + 127).to(torch.uint8)
        payload = (groups / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        payload = torch.where((amax == 0).unsqueeze(-1), torch.zeros_like(payload), payload).reshape(-1, width)
        out = torch.cat((payload, codes), dim=-1)
        return out.reshape(*lead, width + width // 32).contiguous()
    if fmt == "nvfp4":
        groups = xf.reshape(-1, width // 16, 16)
        amax = groups.abs().amax(dim=-1)
        # IEEE division like div_rn_f32; a scalar reciprocal multiply can land on an
        # E4M3 tie (amax=0x40e3ffff: 1.1875 -> 1.25 instead of 1.1874999 -> 1.125).
        codes = (amax / torch.full_like(amax, 6.0)).clamp(max=448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        codes = torch.where(amax == 0, torch.zeros_like(codes), codes.clamp_min(1))
        scale = codes.view(torch.float8_e4m3fn).float()
        normed = groups / torch.where(scale == 0, torch.ones_like(scale), scale).unsqueeze(-1)
        mag = normed.abs()
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=xf.device)
        dist = (mag.clamp_max(6.0).unsqueeze(-1) - lut).abs()
        best = torch.zeros_like(mag, dtype=torch.int64)
        min_d = dist[..., 0]
        for i in range(1, 8):
            pick = (dist[..., i] < min_d) | ((dist[..., i] == min_d) & (i % 2 == 0) & (best % 2 == 1))
            best = torch.where(pick, i, best)
            min_d = torch.minimum(min_d, dist[..., i])
        nib = best.to(torch.uint8) | (torch.signbit(normed).to(torch.uint8) << 3)
        nib = torch.where((amax == 0).unsqueeze(-1), torch.zeros_like(nib), nib).reshape(-1, width)
        packed = nib[:, ::2] | (nib[:, 1::2] << 4)
        out = torch.cat((packed, codes), dim=-1)
        return out.reshape(*lead, width // 2 + width // 16).contiguous()
    raise ValueError(f"unsupported wire format: {fmt}")


def decode_wire_torch(data: torch.Tensor, fmt: str, width: int) -> torch.Tensor:
    """Independent wire-format decoder returning FP32 [..., width]."""
    if fmt == "bf16":
        return data.float()
    lead = data.shape[:-1]
    flat = data.reshape(-1, data.shape[-1])
    if fmt == "i8":
        codes = flat[:, :width].float().reshape(-1, width // 64, 64)
        scales = flat[:, width:width + width // 32].contiguous().view(torch.float16).float()
        zeros = flat[:, width + width // 32:].float()
        return ((codes - zeros.unsqueeze(-1)) * scales.unsqueeze(-1)).reshape(*lead, width)
    if fmt == "fp8":
        payload = flat[:, :width].view(torch.float8_e4m3fn).double()
        scales = torch.exp2(flat[:, width:].double() - 127.0)
        decoded = (payload.reshape(-1, width // 32, 32) * scales.unsqueeze(-1)).reshape(-1, width).float()
        return decoded.reshape(*lead, width)
    if fmt == "nvfp4":
        packed = flat[:, : width // 2]
        scales = flat[:, width // 2 :].view(torch.float8_e4m3fn).float()
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
            device=data.device,
        )
        codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2).long()
        decoded = (lut[codes].reshape(-1, width // 16, 16) * scales.unsqueeze(-1)).reshape(-1, width)
        return decoded.reshape(*lead, width)
    raise ValueError(f"unsupported wire format: {fmt}")


def oracle_ergo_mxfp4_slice_gpu(
    x_f32: torch.Tensor,
    ids: torch.Tensor,
    up_u8: torch.Tensor,
    up_sf: torch.Tensor,
    down_u8: torch.Tensor,
    down_sf: torch.Tensor,
    *,
    quantize_activations: bool = True,
) -> torch.Tensor:
    """Independent IEEE FP32 GPU oracle for one Ergo MXFP4 TP slice.

    Returns FP32 [rows, TOPK, HIDDEN]. Uses allow_tf32=False for exact FP32 matmul.
    """
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        rows, topk = ids.shape
        out = torch.zeros((rows, topk, HIDDEN), dtype=torch.float32, device=x_f32.device)
        if rows == 0:
            return out
        x_in = oracle_mxfp4_quant_dequant_f32(x_f32) if quantize_activations else x_f32.bfloat16().float()
        valid_mask = (ids >= 0) & (ids < EXPERTS)
        active = torch.unique(ids[valid_mask]).tolist()
        for e in active:
            r_idx, s_idx = torch.where(ids == e)
            w_up = dequant_mxfp4_weight_f32(up_u8[e], up_sf[e])      # [width, 8192]
            w_down = dequant_mxfp4_weight_f32(down_u8[e], down_sf[e])  # [8192, width]
            u = torch.matmul(x_in[r_idx], w_up.T)
            # Ergo non-gated ReLU^2 with BF16 activation boundaries
            u_act = F.relu(u.bfloat16().float()).square().bfloat16().float()
            if quantize_activations:
                u_act = oracle_mxfp4_quant_dequant_f32(u_act)
            y = torch.matmul(u_act, w_down.T)
            out[r_idx, s_idx] = y
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def oracle_ergo_tp_combine_canonical(
    rank_partials_f32: list[torch.Tensor],
    scale: torch.Tensor,
    ids: torch.Tensor,
    gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (kernel_tree_bf16, torch_rms_norm_bf16) for Ergo per-expert RMSNorm + weighted combine."""
    rows, topk = ids.shape
    device = scale.device
    if rows == 0:
        empty = torch.empty((0, HIDDEN), dtype=torch.bfloat16, device=device)
        return empty, empty

    # Sum across ranks in rank order, round to BF16
    summed = rank_partials_f32[0].clone()
    for p in rank_partials_f32[1:]:
        summed = summed + p
    val = summed.bfloat16().float()  # [rows, topk, 8192]

    valid = (ids >= 0) & (ids < EXPERTS)
    safe_ids = ids.clamp(0, EXPERTS - 1).long()

    # (1) Independent PyTorch F.rms_norm oracle
    norm_torch = F.rms_norm(val, (HIDDEN,), eps=EPS)
    scaled_torch = (norm_torch * scale[safe_ids]).bfloat16().float()
    scaled_torch = torch.where(valid.unsqueeze(-1), scaled_torch, torch.zeros_like(scaled_torch))
    weighted_torch = scaled_torch * gamma.unsqueeze(-1)
    acc_torch = torch.zeros((rows, HIDDEN), dtype=torch.float32, device=device)
    for k in range(topk):
        acc_torch = acc_torch + weighted_torch[:, k]
    out_torch = acc_torch.bfloat16()

    # (2) Kernel's exact reduction tree (col = tid + 256*i, warp butterfly, 8-warp sum)
    lanes = val.square().unflatten(-1, (-1, 8, 32))  # [rows, topk, 32, 8, 32]
    total = lanes[:, :, 0, :, :].clone()
    for slab in range(1, lanes.shape[2]):
        total = total + lanes[:, :, slab, :, :]
    for bit in range(5):
        perm = torch.arange(32, device=device) ^ (1 << bit)
        total = total + total[..., perm]
    squares = total[..., 0, 0].clone()
    for w in range(1, 8):
        squares = squares + total[..., w, 0]
    inv = 1.0 / torch.sqrt(squares / float(HIDDEN) + EPS)
    norm_tree = ((val * inv.unsqueeze(-1)) * scale[safe_ids]).bfloat16().float()
    norm_tree = torch.where(valid.unsqueeze(-1), norm_tree, torch.zeros_like(norm_tree))
    weighted_tree = norm_tree * gamma.unsqueeze(-1)
    acc_tree = torch.zeros((rows, HIDDEN), dtype=torch.float32, device=device)
    for k in range(topk):
        acc_tree = acc_tree + weighted_tree[:, k]
    out_tree = acc_tree.bfloat16()
    return out_tree, out_torch


def error_metrics(actual: torch.Tensor, ref: torch.Tensor) -> dict:
    a = actual.float()
    b = ref.float()
    diff = (a - b).abs()
    cos_global = float((a * b).sum() / (a.norm() * b.norm() + 1e-30))
    # Per-row / per-slot cosine on nonzero rows
    a2 = a.reshape(-1, a.shape[-1])
    b2 = b.reshape(-1, b.shape[-1])
    nonzero = (b2.norm(dim=-1) > 0) & (a2.norm(dim=-1) > 0)
    min_cos = float(F.cosine_similarity(a2[nonzero], b2[nonzero], dim=-1).amin()) if nonzero.any() else 1.0
    rel_l2 = float((a - b).norm() / (b.norm() + 1e-30))
    return {
        "cos_global": round(cos_global, 7),
        "cos_min": round(min_cos, 7),
        "rel_l2": round(rel_l2, 7),
        "max_abs": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_abs": float(diff.mean().item()) if diff.numel() else 0.0,
        "finite": bool(torch.isfinite(a).all().item()),
        "nonzero": int(a.count_nonzero().item()),
    }


# ---------------------------------------------------------------------------
# Checkpoint loading (real Amazon-FMR/Ergo MXFP4 layer 0 & layer 1)
# ---------------------------------------------------------------------------

class ErgoRealWeights:
    def __init__(self, cache_dir: str | None, snap_dir: str):
        from safetensors import safe_open

        self.snap_dir = Path(snap_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        cfg_path = (self.cache_dir / "config.json") if (self.cache_dir and (self.cache_dir / "config.json").is_file()) else (self.snap_dir / "config.json")
        self.config = json.loads(cfg_path.read_text())
        if not (self.config["quantization_config"]["quant_method"] == "mxfp4"):
            raise RuntimeError('qualification check failed: self.config["quantization_config"]["quant_method"] == "mxfp4"')
        if not (self.config["hidden_size"] == HIDDEN):
            raise RuntimeError('qualification check failed: self.config["hidden_size"] == HIDDEN')
        if not (self.config["moe_intermediate_size"] == INTERMEDIATE):
            raise RuntimeError('qualification check failed: self.config["moe_intermediate_size"] == INTERMEDIATE')
        if not (self.config["num_experts"] == EXPERTS):
            raise RuntimeError('qualification check failed: self.config["num_experts"] == EXPERTS')
        if not (self.config["num_experts_per_tok"] == TOPK):
            raise RuntimeError('qualification check failed: self.config["num_experts_per_tok"] == TOPK')
        if not (self.config["moe_expert_output_rms_norm"] is True):
            raise RuntimeError('qualification check failed: self.config["moe_expert_output_rms_norm"] is True')
        if not (abs(self.config["rms_norm_eps"] - EPS) < 1e-18):
            raise RuntimeError('qualification check failed: abs(self.config["rms_norm_eps"] - EPS) < 1e-18')

        self.shard3 = (self.cache_dir / "model-00003-of-00065.safetensors") if (self.cache_dir and (self.cache_dir / "model-00003-of-00065.safetensors").is_file()) else (self.snap_dir / "model-00003-of-00065.safetensors")
        self.shard2 = (self.cache_dir / "model-00002-of-00065.safetensors") if (self.cache_dir and (self.cache_dir / "model-00002-of-00065.safetensors").is_file()) else (self.snap_dir / "model-00002-of-00065.safetensors")
        emb_pt = (self.cache_dir / "tok_embeddings_4096.pt") if self.cache_dir else None
        if emb_pt and emb_pt.is_file():
            self.tok_emb_f32 = torch.load(emb_pt, map_location="cpu", weights_only=True)
        else:
            with safe_open(self.snap_dir / "model-00001-of-00065.safetensors", framework="pt", device="cpu") as f:
                self.tok_emb_f32 = f.get_slice("tok_embeddings.weight")[:4096].contiguous()

        prefix = "layers.1.feed_forward."
        with safe_open(self.shard3, framework="pt", device="cpu") as f:
            self.up_proj = f.get_tensor(prefix + "up_proj")               # [256, 4096, 4096] u8
            self.up_proj_scale = f.get_tensor(prefix + "up_proj_scale")   # [256, 4096, 256] u8
            self.down_proj = f.get_tensor(prefix + "down_proj")           # [256, 8192, 2048] u8
            self.down_proj_scale = f.get_tensor(prefix + "down_proj_scale")  # [256, 8192, 128] u8
            self.expert_output_norm_scale = f.get_tensor(prefix + "expert_output_norm.scale")  # [256, 8192] f32
            self.gate_kernel = f.get_tensor(prefix + "gate_kernel")       # [8192, 256] f32
            self.router_bias = f.get_tensor(prefix + "router_bias")       # [256] f32
            self.ffn_norm = f.get_tensor("layers.1.ffn_norm.weight")      # [8192] f32

        if not (tuple(self.up_proj.shape) == (EXPERTS, INTERMEDIATE, HIDDEN // 2)):
            raise RuntimeError('qualification check failed: tuple(self.up_proj.shape) == (EXPERTS, INTERMEDIATE, HIDDEN // 2)')
        if not (tuple(self.up_proj_scale.shape) == (EXPERTS, INTERMEDIATE, HIDDEN // 32)):
            raise RuntimeError('qualification check failed: tuple(self.up_proj_scale.shape) == (EXPERTS, INTERMEDIATE, HIDDEN // 32)')
        if not (tuple(self.down_proj.shape) == (EXPERTS, HIDDEN, INTERMEDIATE // 2)):
            raise RuntimeError('qualification check failed: tuple(self.down_proj.shape) == (EXPERTS, HIDDEN, INTERMEDIATE // 2)')
        if not (tuple(self.down_proj_scale.shape) == (EXPERTS, HIDDEN, INTERMEDIATE // 32)):
            raise RuntimeError('qualification check failed: tuple(self.down_proj_scale.shape) == (EXPERTS, HIDDEN, INTERMEDIATE // 32)')
        if not (tuple(self.expert_output_norm_scale.shape) == (EXPERTS, HIDDEN)):
            raise RuntimeError('qualification check failed: tuple(self.expert_output_norm_scale.shape) == (EXPERTS, HIDDEN)')

        # Real Layer-1 BF16 FFN activations & real sigmoid+bias routing for 4096 tokens
        normed = F.rms_norm(self.tok_emb_f32.float(), (HIDDEN,), weight=self.ffn_norm.float(), eps=EPS).bfloat16()
        self.x_bf16 = normed.contiguous()  # [4096, 8192] bf16
        scores = (self.x_bf16.float() @ self.gate_kernel.float()).sigmoid()
        self.real_ids = (scores + self.router_bias.float()).topk(TOPK, sorted=False).indices.to(torch.int32).contiguous()
        gamma = scores.gather(1, self.real_ids.long())
        self.real_gamma = (gamma / (gamma.sum(-1, keepdim=True) + 1e-20) * ROUTED_SCALE).bfloat16().float().contiguous()

    def slice_gpu(self, begin: int, width: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        up = self.up_proj[:, begin : begin + width, :].contiguous().to(device)
        us = self.up_proj_scale[:, begin : begin + width, :].contiguous().to(device)
        down = self.down_proj[:, :, begin // 2 : (begin + width) // 2].contiguous().to(device)
        ds = self.down_proj_scale[:, :, begin // 32 : (begin + width) // 32].contiguous().to(device)
        return up, us, down, ds

    def load_layer0_attention(self, device: torch.device) -> dict[str, torch.Tensor]:
        from safetensors import safe_open

        names = (
            "attention_norm.weight",
            "attention.q_norm.weight",
            "attention.k_norm.weight",
            "attention.wqkv.weight",
            "post_attention_norm.weight",
            "post_attention_residual.scale",
        )
        with safe_open(self.shard2, framework="pt", device="cpu") as f:
            return {n: f.get_tensor("layers.0." + n).to(device) for n in names}


def make_routes(kind: str, rows: int, device: torch.device, seed: int = 237) -> torch.Tensor:
    if rows == 0:
        return torch.empty((0, TOPK), dtype=torch.int32, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed + rows)
    if kind == "uniform":
        # Distinct experts per row via randperm-like topk on uniform noise
        scores = torch.rand((rows, EXPERTS), generator=g)
        return scores.topk(TOPK, dim=-1).indices.to(torch.int32).to(device).contiguous()
    if kind == "zipf0.6":
        ranks = torch.arange(1, EXPERTS + 1, dtype=torch.float64)
        probs = (ranks ** -0.6)
        probs = probs / probs.sum()
        # Gumbel-top-k without replacement
        u = torch.rand((rows, EXPERTS), generator=g, dtype=torch.float64).clamp_min(1e-12)
        keys = torch.log(probs).unsqueeze(0) - torch.log(-torch.log(u))
        return keys.topk(TOPK, dim=-1).indices.to(torch.int32).to(device).contiguous()
    if kind == "hot":
        # Single hot expert 0 in slot 0 for every row; slots 1..7 spread across 1..7
        ids = torch.arange(TOPK, dtype=torch.int32).unsqueeze(0).expand(rows, TOPK).clone()
        return ids.to(device).contiguous()
    if kind == "all256":
        # Touch all 256 experts evenly
        flat = torch.arange(rows * TOPK, dtype=torch.int32) % EXPERTS
        return flat.reshape(rows, TOPK).to(device).contiguous()
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Mode 1: Comprehensive Official MXFP4 Oracle, Edge Cases, Invariance, Graphs, Big-PID
# ---------------------------------------------------------------------------

def run_oracle_and_graphs(weights: ErgoRealWeights, out_json: Path) -> dict:
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot
    from b12x.integration.cuteafd import ergo_attention as ea
    from b12x.integration.cuteafd import ergo_residual as er
    from b12x.moe._shared.kernels.w4a16.expert_reply import (
        compile_expert_reply_aot,
        compile_expert_reply_reduce_aot,
    )
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch

    device = torch.device("cuda")
    results: dict = {
        "gpu_pre": query_gpu_telemetry(),
        "snapshot": weights.snap_dir.name,
        "slice_oracle": [],
        "tp_end_to_end": [],
        "edge_and_invariance": {},
        "expert_reply_8192": [],
        "attention_norm_residual": {},
        "big_pid_64bit": {},
        "cuda_graphs_frozen": {},
    }

    x_bf16_gpu = weights.x_bf16.to(device)
    x_fp8_gpu = encode_wire_torch(x_bf16_gpu, "fp8")
    x_fp8_dec_f32 = decode_wire_torch(x_fp8_gpu, "fp8", HIDDEN)
    real_ids_gpu = weights.real_ids.to(device)
    real_gamma_gpu = weights.real_gamma.to(device)
    scale_gpu = weights.expert_output_norm_scale.to(device)

    # 1. Precompile all shipping SM121 Spark widths + coordinator widths across all 3 wire formats
    width_configs = [
        (672, 3424, "fp8"),   # TP6 K32-odd tail rank (21 K32 blocks)
        (704, 0, "fp8"),      # TP6 head rank (22 K32 blocks)
        (1024, 0, "fp8"),     # TP4 rank (32 K32 blocks)
        (2048, 0, "bf16"),    # TP2 coordinator width
        (4096, 0, "bf16"),    # TP1 full width
    ]
    programs: dict[tuple[int, str, str], object] = {}
    for w, _, inp in width_configs:
        for fmt in WIRE_FORMATS:
            programs[(w, inp, fmt)] = compile_ergo_mxfp4_partials_aot(
                slice_width=w, input_format=inp, format=fmt, max_rows=4096
            )
    combine_progs = {fmt: compile_ergo_tp_combine_aot(format=fmt) for fmt in WIRE_FORMATS}

    # 2. Slice oracle sweep across ALL widths, ALL wire formats, ALL required row counts
    print("[oracle] Sweeping shipping SM121 widths (672, 704, 1024) + (2048, 4096) x 3 wire formats x 19 row counts...")
    for w, begin, inp in width_configs:
        planes = weights.slice_gpu(begin, w, device)
        src_full = x_fp8_gpu if inp == "fp8" else x_bf16_gpu
        x_oracle_full = x_fp8_dec_f32 if inp == "fp8" else x_bf16_gpu.float()

        # Precompute exact A4-quantized oracle and unquantized BF16-act oracle for all 4096 rows once per width!
        # Since every row's expert FFN depends ONLY on that row's x and ids, oracle[0:M] == full_oracle[0:M]!
        ref_a4_4096 = oracle_ergo_mxfp4_slice_gpu(x_oracle_full, real_ids_gpu, *planes, quantize_activations=True)
        # Also compute unquantized BF16-activation reference on first 64 rows to report quantization fidelity
        ref_bf16act_64 = oracle_ergo_mxfp4_slice_gpu(x_oracle_full[:64], real_ids_gpu[:64], *planes, quantize_activations=False)

        for fmt in WIRE_FORMATS:
            prog = programs[(w, inp, fmt)]
            scratch = torch.empty(prog.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device=device)
            record_cols = HIDDEN if fmt == "bf16" else prog.geometry["row_bytes"]
            out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8

            # Reference single-row outputs (M=1) for bitwise spec==decode invariance
            single_cache: dict[int, torch.Tensor] = {}

            def get_single_row(r: int) -> torch.Tensor:
                if r not in single_cache:
                    rm1 = torch.tensor([r], dtype=torch.int32, device=device).view(torch.uint32)
                    o1 = torch.empty((1, TOPK, record_cols), dtype=out_dtype, device=device)
                    prog.launch(src_full, real_ids_gpu, *planes, rm1, o1, scratch, scalars=(1, 4096))
                    torch.cuda.synchronize()
                    single_cache[r] = o1[0].clone()
                return single_cache[r]

            worst_cos = 1.0
            worst_rel_l2 = 0.0
            all_bitwise_spec_ok = True
            row_summaries = {}

            for m in ORACLE_ROW_COUNTS:
                if m == 0:
                    poison = torch.full((4, TOPK, record_cols), 0x5A if out_dtype == torch.uint8 else 1.5, dtype=out_dtype, device=device)
                    snap = poison.clone()
                    rm0 = torch.empty((0,), dtype=torch.uint32, device=device)
                    prog.launch(src_full, real_ids_gpu, *planes, rm0, poison, scratch, scalars=(0, 4096))
                    torch.cuda.synchronize()
                    if not (torch.equal(poison, snap)):
                        raise RuntimeError(str(f"M=0 modified output for w={w}, fmt={fmt}"))
                    row_summaries["0"] = {"noop_exact": True}
                    continue

                rm = torch.arange(m, dtype=torch.int32, device=device).view(torch.uint32)
                out = torch.empty((m, TOPK, record_cols), dtype=out_dtype, device=device)
                prog.launch(src_full[:m], real_ids_gpu[:m], *planes, rm, out, scratch, scalars=(m, m))
                torch.cuda.synchronize()

                obs_f32 = decode_wire_torch(out, fmt, HIDDEN)
                want_wire = encode_wire_torch(ref_a4_4096[:m], fmt)
                want_f32 = decode_wire_torch(want_wire, fmt, HIDDEN)
                m_a4 = error_metrics(obs_f32, want_f32)
                if not (m_a4["finite"]):
                    raise RuntimeError(str(f"Non-finite output w={w} fmt={fmt} M={m}"))
                if not (m_a4["nonzero"] > 0):
                    raise RuntimeError(str(f"All-zero output w={w} fmt={fmt} M={m}"))
                # Strict numerical gate against exact A4 oracle
                cos_bar = 0.999 if fmt != "nvfp4" else 0.995
                if not (m_a4["cos_min"] > cos_bar):
                    raise RuntimeError(str(f"Low cos_min w={w} fmt={fmt} M={m}: {m_a4}"))
                worst_cos = min(worst_cos, m_a4["cos_min"])
                worst_rel_l2 = max(worst_rel_l2, m_a4["rel_l2"])

                # Bitwise spec == decode invariance against M=1
                check_rows = list(range(m)) if m <= 64 else sorted({0, 1, 7, 15, 16, 17, m // 2, m - 2, m - 1})
                for r in check_rows:
                    ref1 = get_single_row(r)
                    if not torch.equal(out[r], ref1):
                        all_bitwise_spec_ok = False
                        raise AssertionError(f"spec!=decode bitwise mismatch w={w} inp={inp} fmt={fmt} M={m} row={r}")

                entry = {"a4_oracle": m_a4, "spec_eq_decode_rows_checked": len(check_rows), "spec_eq_decode_bitwise": True}
                if m == 64:
                    entry["bf16_act_oracle"] = error_metrics(obs_f32, ref_bf16act_64)
                row_summaries[str(m)] = entry

            # Capacity overflow / negative region_rows guard (4097 and -1)
            poison = torch.full((2, TOPK, record_cols), 0x3C if out_dtype == torch.uint8 else 2.25, dtype=out_dtype, device=device)
            snap = poison.clone()
            rm2 = torch.arange(2, dtype=torch.int32, device=device).view(torch.uint32)
            for bad_region in (-1, 4097):
                prog.launch(src_full, real_ids_gpu, *planes, rm2, poison, scratch, scalars=(bad_region, 4096))
                torch.cuda.synchronize()
                if not (torch.equal(poison, snap)):
                    raise RuntimeError(str(f"region_rows={bad_region} touched output for w={w} fmt={fmt}"))

            rec = {
                "width": w,
                "begin": begin,
                "input_format": inp,
                "partial_format": fmt,
                "row_counts_tested": list(ORACLE_ROW_COUNTS),
                "worst_cos_min_vs_a4_oracle": worst_cos,
                "worst_rel_l2_vs_a4_oracle": worst_rel_l2,
                "bf16_act_oracle_M64": row_summaries["64"]["bf16_act_oracle"],
                "all_spec_eq_decode_bitwise": all_bitwise_spec_ok,
                "capacity_guard_m1_and_4097_noop": True,
                "sample_rows": {k: row_summaries[k] for k in ("0", "1", "16", "64", "67", "256", "866", "2048", "2752", "4096")},
            }
            results["slice_oracle"].append(rec)
            print(
                f"  PASS w={w:4d} inp={inp:4s} fmt={fmt:5s} | worst_cos_min={worst_cos:.6f} "
                f"worst_rel_l2={worst_rel_l2:.6f} | vs_bf16act_cos={rec['bf16_act_oracle_M64']['cos_global']:.5f} | spec==decode=EXACT"
            )

        del planes, ref_a4_4096, ref_bf16act_64
        torch.cuda.empty_cache()

    # 3. Full End-to-End Multi-Rank TP Combine + per-expert RMSNorm across TP6, TP4, TP2, TP1
    print("[oracle] Running full end-to-end TP6 / TP4 / TP2 / TP1 -> ergo_tp_combine (per-expert RMSNorm)...")
    tp_rows = (0, 1, 2, 16, 64, 67, 256, 866, 2048, 2752, 4096)
    for tp_name, spec in TP_SCHEMES.items():
        inp = spec["input_format"]
        slices = spec["slices"]
        src_full = x_fp8_gpu if inp == "fp8" else x_bf16_gpu
        x_oracle_full = x_fp8_dec_f32 if inp == "fp8" else x_bf16_gpu.float()
        rank_planes = [weights.slice_gpu(b, w, device) for b, w in slices]

        for fmt in WIRE_FORMATS:
            comb = combine_progs[fmt]
            rank_progs = [programs[(w, inp, fmt)] for _, w in slices]
            max_scratch = max(p.scratch_bytes(4096)["scratch"] for p in rank_progs)
            scratch = torch.empty(max_scratch, dtype=torch.uint8, device=device)
            record_cols = HIDDEN if fmt == "bf16" else rank_progs[0].geometry["row_bytes"]
            out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8

            # Allocate max-capacity rank partial buffers once
            rank_bufs = [torch.empty((4096, TOPK, record_cols), dtype=out_dtype, device=device) for _ in slices]
            # Launch full 4096 once per rank to verify against full-width combine oracle AND single-row invariance
            rm4096 = torch.arange(4096, dtype=torch.int32, device=device).view(torch.uint32)
            for p, pl, buf in zip(rank_progs, rank_planes, rank_bufs):
                p.launch(src_full, real_ids_gpu, *pl, rm4096, buf, scratch, scalars=(4096, 4096))
            torch.cuda.synchronize()

            # Combine oracle on M=64 and M=4096 from the actual rank partial buffers (exact wire-to-RMSNorm contract)
            # AND full end-to-end oracle from raw checkpoint weights for M=64 (exact A4 + unquantized BF16-act)
            ref_parts_64 = [
                encode_wire_torch(oracle_ergo_mxfp4_slice_gpu(x_oracle_full[:64], real_ids_gpu[:64], *pl, quantize_activations=True), fmt)
                for pl in rank_planes
            ]
            e2e_tree_64, e2e_torch_64 = oracle_ergo_tp_combine_canonical(
                [decode_wire_torch(p, fmt, HIDDEN) for p in ref_parts_64], scale_gpu, real_ids_gpu[:64], real_gamma_gpu[:64]
            )
            # Also full-width unquantized BF16-act oracle (sum of slices == full 4096 width!)
            ref_bf16_parts_64 = [
                oracle_ergo_mxfp4_slice_gpu(x_oracle_full[:64], real_ids_gpu[:64], *pl, quantize_activations=False)
                for pl in rank_planes
            ]
            _, e2e_bf16act_64 = oracle_ergo_tp_combine_canonical(
                ref_bf16_parts_64, scale_gpu, real_ids_gpu[:64], real_gamma_gpu[:64]
            )

            # Check all TP row counts
            single_combined: dict[int, torch.Tensor] = {}
            tp_row_ok = {}
            for m in tp_rows:
                if m == 0:
                    out0 = torch.full((4, HIDDEN), 1.5, dtype=torch.bfloat16, device=device)
                    snap = out0.clone()
                    table = torch.tensor([b.data_ptr() for b in rank_bufs], dtype=torch.int64, device=device)
                    comb.launch(table, rm4096[:0], real_ids_gpu.view(torch.uint32), real_gamma_gpu, scale_gpu, out0, scalars=(len(slices), 0, 4096))
                    torch.cuda.synchronize()
                    if not (torch.equal(out0, snap)):
                        raise RuntimeError('qualification check failed: torch.equal(out0, snap)')
                    tp_row_ok["0"] = {"noop_exact": True}
                    continue

                rm = torch.arange(m, dtype=torch.int32, device=device).view(torch.uint32)
                m_bufs = [b[:m] for b in rank_bufs]
                for p, pl, buf in zip(rank_progs, rank_planes, m_bufs):
                    p.launch(src_full[:m], real_ids_gpu[:m], *pl, rm, buf, scratch, scalars=(m, m))
                table = torch.tensor([b.data_ptr() for b in m_bufs], dtype=torch.int64, device=device)
                out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
                comb.launch(table, rm, real_ids_gpu[:m].view(torch.uint32), real_gamma_gpu[:m], scale_gpu, out, scalars=(len(slices), m, m))
                torch.cuda.synchronize()

                # Check exact combine kernel against canonical tree (bitwise exact!) & independent torch F.rms_norm
                if m <= 256:
                    dec_parts = [decode_wire_torch(b, fmt, HIDDEN) for b in m_bufs]
                    tree_ref, torch_ref = oracle_ergo_tp_combine_canonical(dec_parts, scale_gpu, real_ids_gpu[:m], real_gamma_gpu[:m])
                    if not (torch.equal(out, tree_ref)):
                        raise RuntimeError(str(f"ergo_tp_combine bitwise mismatch {tp_name} {fmt} M={m}"))
                    comb_metrics = error_metrics(out, torch_ref)
                    comb_metrics["bf16_diff_elems"] = int((out != torch_ref).sum().item())
                    comb_metrics["total_elems"] = int(out.numel())
                    if not (comb_metrics["cos_min"] > 0.99999 and comb_metrics["rel_l2"] < 1e-3):
                        raise RuntimeError(str(comb_metrics))
                else:
                    # Check first 32 + middle 16 + last 16 rows exactly
                    idxs = list(range(32)) + list(range(m // 2, m // 2 + 16)) + list(range(m - 16, m))
                    idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
                    dec_parts = [decode_wire_torch(b[idx_t], fmt, HIDDEN) for b in m_bufs]
                    tree_ref, torch_ref = oracle_ergo_tp_combine_canonical(dec_parts, scale_gpu, real_ids_gpu[idx_t], real_gamma_gpu[idx_t])
                    if not (torch.equal(out[idx_t], tree_ref)):
                        raise RuntimeError(str(f"ergo_tp_combine bitwise mismatch {tp_name} {fmt} M={m}"))
                    comb_metrics = error_metrics(out[idx_t], torch_ref)
                    comb_metrics["bf16_diff_elems"] = int((out[idx_t] != torch_ref).sum().item())
                    comb_metrics["total_elems"] = int(out[idx_t].numel())
                    if not (comb_metrics["cos_min"] > 0.99999 and comb_metrics["rel_l2"] < 1e-3):
                        raise RuntimeError(str(comb_metrics))

                # Verify single-row spec == decode bitwise invariance of FULL TP pipeline
                for r in (0, m - 1):
                    if r not in single_combined:
                        rm1 = torch.tensor([r], dtype=torch.int32, device=device).view(torch.uint32)
                        s_bufs = [torch.empty((1, TOPK, record_cols), dtype=out_dtype, device=device) for _ in slices]
                        for p, pl, sb in zip(rank_progs, rank_planes, s_bufs):
                            p.launch(src_full, real_ids_gpu, *pl, rm1, sb, scratch, scalars=(1, 4096))
                        s_out = torch.empty((4096, HIDDEN), dtype=torch.bfloat16, device=device)
                        s_table = torch.tensor([sb.data_ptr() for sb in s_bufs], dtype=torch.int64, device=device)
                        comb.launch(s_table, rm1, real_ids_gpu.view(torch.uint32), real_gamma_gpu, scale_gpu, s_out, scalars=(len(slices), 1, 4096))
                        torch.cuda.synchronize()
                        single_combined[r] = s_out[r].clone()
                    if not (torch.equal(out[r], single_combined[r])):
                        raise RuntimeError(str(f"TP E2E spec!=decode {tp_name} {fmt} M={m} r={r}"))

                entry = {"combine_bitwise_exact_vs_tree": True, "combine_vs_torch_rms": comb_metrics}
                if m == 64:
                    entry["e2e_vs_a4_oracle"] = error_metrics(out, e2e_torch_64)
                    entry["e2e_vs_bf16act_oracle"] = error_metrics(out, e2e_bf16act_64)
                    if not (entry["e2e_vs_a4_oracle"]["cos_min"] > (0.998 if fmt != "nvfp4" else 0.993)):
                        raise RuntimeError(str(entry))
                tp_row_ok[str(m)] = entry

            rec = {
                "tp_scheme": tp_name,
                "ranks": len(slices),
                "slice_widths": [w for _, w in slices],
                "input_format": inp,
                "partial_format": fmt,
                "row_counts_tested": list(tp_rows),
                "e2e_M64_vs_a4_oracle": tp_row_ok["64"]["e2e_vs_a4_oracle"],
                "e2e_M64_vs_bf16act_oracle": tp_row_ok["64"]["e2e_vs_bf16act_oracle"],
                "combine_M4096_vs_torch_rms": tp_row_ok["4096"]["combine_vs_torch_rms"],
                "all_combine_bitwise_exact": True,
                "all_e2e_spec_eq_decode_bitwise": True,
            }
            results["tp_end_to_end"].append(rec)
            print(
                f"  PASS {tp_name:3s} ({len(slices)} ranks, {inp:4s}->{fmt:5s}) | "
                f"E2E M=64 cos_min(a4)={rec['e2e_M64_vs_a4_oracle']['cos_min']:.6f} "
                f"cos_global(bf16act)={rec['e2e_M64_vs_bf16act_oracle']['cos_global']:.5f} | combine=BITWISE_EXACT"
            )
        del rank_planes
        torch.cuda.empty_cache()

    # 4. Edge cases & routing regimes (zero weights, zero input, masked slots, rows=0, hot/uniform/zipf/all256, discontiguous row_map)
    print("[oracle] Testing edge cases (zero weights, zero inputs, masked slots, rows=0, hot/zipf/all256, discontiguous row_map)...")
    planes672 = weights.slice_gpu(3424, 672, device)
    edge_results = {}
    for fmt in WIRE_FORMATS:
        prog = programs[(672, "fp8", fmt)]
        comb = combine_progs[fmt]
        scratch = torch.empty(prog.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device=device)
        record_cols = HIDDEN if fmt == "bf16" else prog.geometry["row_bytes"]
        out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8

        # (a) Zero weights -> exact zero output (and zero input -> exact zero output)
        zero_up = torch.zeros_like(planes672[0])
        zero_down = torch.zeros_like(planes672[2])
        rm16 = torch.arange(16, dtype=torch.int32, device=device).view(torch.uint32)
        out_z = torch.full((16, TOPK, record_cols), 0x77 if out_dtype == torch.uint8 else 3.5, dtype=out_dtype, device=device)
        prog.launch(x_fp8_gpu[:16], real_ids_gpu[:16], zero_up, planes672[1], planes672[2], planes672[3], rm16, out_z, scratch, scalars=(16, 16))
        torch.cuda.synchronize()
        if not (decode_wire_torch(out_z, fmt, HIDDEN).abs().max().item() == 0.0):
            raise RuntimeError('qualification check failed: decode_wire_torch(out_z, fmt, HIDDEN).abs().max().item() == 0.0')
        out_z.fill_(0x77 if out_dtype == torch.uint8 else 3.5)
        prog.launch(x_fp8_gpu[:16], real_ids_gpu[:16], planes672[0], planes672[1], zero_down, planes672[3], rm16, out_z, scratch, scalars=(16, 16))
        torch.cuda.synchronize()
        if not (decode_wire_torch(out_z, fmt, HIDDEN).abs().max().item() == 0.0):
            raise RuntimeError('qualification check failed: decode_wire_torch(out_z, fmt, HIDDEN).abs().max().item() == 0.0')
        zero_x_fp8 = encode_wire_torch(torch.zeros((16, HIDDEN), dtype=torch.bfloat16, device=device), "fp8")
        out_z.fill_(0x77 if out_dtype == torch.uint8 else 3.5)
        prog.launch(zero_x_fp8, real_ids_gpu[:16], *planes672, rm16, out_z, scratch, scalars=(16, 16))
        torch.cuda.synchronize()
        if not (decode_wire_torch(out_z, fmt, HIDDEN).abs().max().item() == 0.0):
            raise RuntimeError('qualification check failed: decode_wire_torch(out_z, fmt, HIDDEN).abs().max().item() == 0.0')

        # (b) rows=0 with region_rows=8 -> all slots become masked -> exact zero bytes
        out_r0 = torch.full((8, TOPK, record_cols), 0xA5 if out_dtype == torch.uint8 else 4.0, dtype=out_dtype, device=device)
        prog.launch(x_fp8_gpu[:8], real_ids_gpu[:8], *planes672, rm16[:8], out_r0, scratch, scalars=(8, 0))
        torch.cuda.synchronize()
        if not (out_r0.count_nonzero().item() == 0):
            raise RuntimeError('qualification check failed: out_r0.count_nonzero().item() == 0')

        # (c) Masked (-1, 256, 999) slots overwrite stale poisoned bytes, valid slots unchanged
        ids_m = real_ids_gpu[:16].clone()
        ids_m[0, 0] = -1
        ids_m[3, 4] = 256
        ids_m[15, 7] = 999
        out_clean = torch.empty((16, TOPK, record_cols), dtype=out_dtype, device=device)
        prog.launch(x_fp8_gpu[:16], real_ids_gpu[:16], *planes672, rm16, out_clean, scratch, scalars=(16, 16))
        out_masked = torch.full((16, TOPK, record_cols), 0xA5 if out_dtype == torch.uint8 else 9.0, dtype=out_dtype, device=device)
        prog.launch(x_fp8_gpu[:16], ids_m, *planes672, rm16, out_masked, scratch, scalars=(16, 16))
        torch.cuda.synchronize()
        for r, s in ((0, 0), (3, 4), (15, 7)):
            if not (out_masked[r, s].count_nonzero().item() == 0):
                raise RuntimeError('qualification check failed: out_masked[r, s].count_nonzero().item() == 0')
        # Valid slots must match unmasked run bit-for-bit!
        for r in range(16):
            for s in range(TOPK):
                if (r, s) not in ((0, 0), (3, 4), (15, 7)):
                    if not (torch.equal(out_masked[r, s], out_clean[r, s])):
                        raise RuntimeError('qualification check failed: torch.equal(out_masked[r, s], out_clean[r, s])')
        # Also verify ergo_tp_combine handles masked slots cleanly
        comb_out = torch.empty((16, HIDDEN), dtype=torch.bfloat16, device=device)
        table = torch.tensor([out_masked.data_ptr()], dtype=torch.int64, device=device)
        comb.launch(table, rm16, ids_m.view(torch.uint32), real_gamma_gpu[:16], scale_gpu, comb_out, scalars=(1, 16, 16))
        torch.cuda.synchronize()
        tree_m, _ = oracle_ergo_tp_combine_canonical([decode_wire_torch(out_masked, fmt, HIDDEN)], scale_gpu, ids_m, real_gamma_gpu[:16])
        if not (torch.equal(comb_out, tree_m)):
            raise RuntimeError('qualification check failed: torch.equal(comb_out, tree_m)')

        # Also verify row_map = -1 (0xFFFFFFFF) sentinel is cleanly rejected as masked in both partials and combine!
        rm_bad = torch.tensor([-1, 0], dtype=torch.int32, device=device).view(torch.uint32)
        out_rmbad = torch.full((2, TOPK, record_cols), 0xA5 if out_dtype == torch.uint8 else 9.0, dtype=out_dtype, device=device)
        prog.launch(x_fp8_gpu[:16], real_ids_gpu[:16], *planes672, rm_bad, out_rmbad, scratch, scalars=(2, 16))
        torch.cuda.synchronize()
        if not (out_rmbad[0].count_nonzero().item() == 0):
            raise RuntimeError('qualification check failed: out_rmbad[0].count_nonzero().item() == 0')
        if not (torch.equal(out_rmbad[1], out_clean[0])):
            raise RuntimeError('qualification check failed: torch.equal(out_rmbad[1], out_clean[0])')
        comb_rmbad = torch.full((16, HIDDEN), 7.0, dtype=torch.bfloat16, device=device)
        t_rmbad = torch.tensor([out_rmbad.data_ptr()], dtype=torch.int64, device=device)
        comb.launch(t_rmbad, rm_bad, real_ids_gpu[:16].view(torch.uint32), real_gamma_gpu[:16], scale_gpu, comb_rmbad, scalars=(1, 2, 16))
        torch.cuda.synchronize()
        if not ((comb_rmbad[1:] == 7.0).all()):
            raise RuntimeError('qualification check failed: (comb_rmbad[1:] == 7.0).all()')

        # (d) Routing regimes: uniform, zipf0.6, hot single expert (256 rows = 16 tiles on expert 0!), all256 experts active
        regime_metrics = {}
        for rkind, m_reg in (("uniform", 64), ("zipf0.6", 64), ("hot", 256), ("all256", 64)):
            ids_r = make_routes(rkind, m_reg, device)
            rm_r = torch.arange(m_reg, dtype=torch.int32, device=device).view(torch.uint32)
            out_r = torch.empty((m_reg, TOPK, record_cols), dtype=out_dtype, device=device)
            prog.launch(x_fp8_gpu[:m_reg], ids_r, *planes672, rm_r, out_r, scratch, scalars=(m_reg, m_reg))
            torch.cuda.synchronize()
            ref_r = oracle_ergo_mxfp4_slice_gpu(x_fp8_dec_f32[:m_reg], ids_r, *planes672, quantize_activations=True)
            want_r = decode_wire_torch(encode_wire_torch(ref_r, fmt), fmt, HIDDEN)
            obs_r = decode_wire_torch(out_r, fmt, HIDDEN)
            met = error_metrics(obs_r, want_r)
            if not (met["cos_min"] > (0.999 if fmt != "nvfp4" else 0.995)):
                raise RuntimeError(str((fmt, rkind, met)))
            regime_metrics[rkind] = met

        # (e) Discontiguous & reversed row_map + split wave (region_rows < rows)
        rm_full = torch.arange(64, dtype=torch.int32, device=device).view(torch.uint32)
        out_full64 = torch.empty((64, TOPK, record_cols), dtype=out_dtype, device=device)
        prog.launch(x_fp8_gpu[:64], real_ids_gpu[:64], *planes672, rm_full, out_full64, scratch, scalars=(64, 64))
        idx_a = torch.cat((torch.arange(0, 17), torch.arange(45, 64))).flip(0)
        idx_b = torch.arange(17, 45)
        for idx in (idx_a, idx_b):
            rm_sub = idx.to(torch.int32).to(device).view(torch.uint32)
            out_sub = torch.empty((len(idx), TOPK, record_cols), dtype=out_dtype, device=device)
            prog.launch(x_fp8_gpu[:64], real_ids_gpu[:64], *planes672, rm_sub, out_sub, scratch, scalars=(len(idx), 64))
            torch.cuda.synchronize()
            if not (torch.equal(out_sub, out_full64[idx.to(device)])):
                raise RuntimeError('qualification check failed: torch.equal(out_sub, out_full64[idx.to(device)])')

        edge_results[fmt] = {
            "zero_up_down_input_exact_zero": True,
            "rows0_masked_exact_zero": True,
            "masked_slots_overwrite_poison_and_combine_exact": True,
            "discontiguous_reversed_rowmap_bitwise_exact": True,
            "routing_regimes": regime_metrics,
        }
    results["edge_and_invariance"] = edge_results
    print("  PASS all edge cases, masked slots, zero weights, routing regimes, and discontiguous row_maps!")

    # 5. Shared expert_reply_{quantize,stage,dequantize,reduce} at Ergo width H=8192
    print("[oracle] Testing shared expert_reply codecs & reduce at Ergo width H=8192...")
    rp_q = compile_expert_reply_aot(quantize=True)
    rp_s = compile_expert_reply_aot(stage=True)
    rp_d = compile_expert_reply_aot()
    rp_r = compile_expert_reply_reduce_aot()
    for rows_r in (0, 1, 17, 64, 256, 2752, 4096):
        if rows_r == 0:
            dummy = torch.full((4, HIDDEN), 2.5, dtype=torch.bfloat16, device=device)
            snap = dummy.clone()
            mode = torch.tensor([1], dtype=torch.uint32, device=device)
            rp_q.launch(dummy, dummy.view(torch.uint8), mode, scalars=(0, HIDDEN, 1))
            rp_s.launch(dummy.view(torch.uint8), dummy.view(torch.uint8), mode, scalars=(0, HIDDEN, -1))
            rp_d.launch(dummy.view(torch.uint8), dummy, mode, scalars=(0, HIDDEN, -1))
            rp_r.launch(dummy.view(torch.uint8), None, None, None, None, None, None, None, None, dummy, mode, scalars=(0, HIDDEN, 1, 0, -1))
            torch.cuda.synchronize()
            if not (torch.equal(dummy, snap)):
                raise RuntimeError('qualification check failed: torch.equal(dummy, snap)')
            results["expert_reply_8192"].append({"rows": 0, "noop_exact": True})
            continue
        x_r = x_bf16_gpu[:rows_r]
        for fmt_id, fmt_name in ((1, "fp8"), (2, "nvfp4")):
            exp_wire = encode_wire_torch(x_r, fmt_name)
            exp_dec = decode_wire_torch(exp_wire, fmt_name, HIDDEN).bfloat16()
            wire = torch.empty_like(exp_wire)
            stg = torch.empty_like(exp_wire)
            dec = torch.empty_like(x_r)
            mode = torch.tensor([fmt_id], dtype=torch.uint32, device=device)
            rp_q.launch(x_r, wire, None, scalars=(rows_r, HIDDEN, fmt_id))
            rp_s.launch(wire, stg, mode, scalars=(rows_r, HIDDEN, -1))
            rp_d.launch(stg, dec, mode, scalars=(rows_r, HIDDEN, -1))
            torch.cuda.synchronize()
            if not (torch.equal(wire, exp_wire)):
                raise RuntimeError(str(f"expert_reply_quantize mismatch rows={rows_r} fmt={fmt_name}"))
            if not (torch.equal(stg, exp_wire)):
                raise RuntimeError(str(f"expert_reply_stage mismatch rows={rows_r} fmt={fmt_name}"))
            if not (torch.equal(dec.view(torch.int16), exp_dec.view(torch.int16))):
                raise RuntimeError(str(f"expert_reply_dequantize mismatch rows={rows_r} fmt={fmt_name}"))
        # Test 6-rank reduce + shared at Ergo width 8192 on M <= 64 and M = 2752
        if rows_r in (1, 64, 2752):
            ranks_n = 6
            xs = [((x_bf16_gpu[:rows_r].float() * (0.15 * (rk + 1))).bfloat16()) for rk in range(ranks_n)]
            shared = (x_bf16_gpu[:rows_r].float() * 0.25).bfloat16()
            for fmt_id, fmt_name in ((0, "bf16"), (1, "fp8"), (2, "nvfp4")):
                mode = torch.tensor([fmt_id], dtype=torch.uint32, device=device)
                if fmt_id == 0:
                    planes_r = [t.view(torch.uint8).contiguous() for t in xs]
                    decs = xs
                else:
                    planes_r = [encode_wire_torch(t, fmt_name) for t in xs]
                    decs = [decode_wire_torch(p, fmt_name, HIDDEN).bfloat16() for p in planes_r]
                exp_sum = decs[0].float()
                for d in decs[1:]:
                    exp_sum = exp_sum + d.float()
                exp_sum = (exp_sum + shared.float()).bfloat16()
                out_red = torch.empty((rows_r, HIDDEN), dtype=torch.bfloat16, device=device)
                ptrs = planes_r + [None] * (8 - ranks_n)
                rp_r.launch(*ptrs, shared, out_red, mode, scalars=(rows_r, HIDDEN, ranks_n, 1, -1))
                torch.cuda.synchronize()
                if not (torch.equal(out_red.view(torch.int16), exp_sum.view(torch.int16))):
                    raise RuntimeError('qualification check failed: torch.equal(out_red.view(torch.int16), exp_sum.view(torch.int16))')
        results["expert_reply_8192"].append({"rows": rows_r, "fp8_nvfp4_byte_exact": True, "reduce_6rank_exact": rows_r in (1, 64, 2752)})
    print("  PASS shared expert_reply_{quantize,stage,dequantize,reduce} byte-exact at H=8192 up to M=4096!")

    # 6. Rank-local Ergo norm, residual gate, QKV post, full/SWA attention + BIG-PID 64-bit addressing
    print("[oracle] Testing Ergo norm/residual/attention on SM121 with real Layer-0 weights + big-pid 64-bit addressing...")
    w0 = weights.load_layer0_attention(device)
    rows_l0 = weights.tok_emb_f32[:580].to(device)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # Norms & residual gate
        pre_norm = er.compile_ergo_norm_aot(op="pre")
        post_norm = er.compile_ergo_norm_aot(op="post")
        res_gate = er.compile_ergo_residual_gate_aot()

        out_pre = torch.empty((580, HIDDEN), dtype=torch.bfloat16, device=device)
        pre_norm.launch(rows_l0, w0["attention_norm.weight"], out_pre, scalars=[580])
        ref_pre = F.rms_norm(rows_l0, (HIDDEN,), weight=w0["attention_norm.weight"], eps=EPS).bfloat16()
        torch.cuda.synchronize()
        if not (torch.equal(out_pre, ref_pre)):
            raise RuntimeError(str(f"ergo_norm_pre max_abs={(out_pre.float()-ref_pre.float()).abs().max()}"))

        fused = F.linear(ref_pre, w0["attention.wqkv.weight"])
        branch = fused[:, :HIDDEN].contiguous()
        out_post = torch.empty((580, HIDDEN), dtype=torch.float32, device=device)
        post_norm.launch(branch, w0["post_attention_norm.weight"], out_post, scalars=[580])
        ref_post = F.rms_norm(branch.float(), (HIDDEN,), weight=w0["post_attention_norm.weight"], eps=EPS)
        torch.cuda.synchronize()
        if not (torch.equal(out_post, ref_post)):
            raise RuntimeError(str(f"ergo_norm_post max_abs={(out_post-ref_post).abs().max()}"))

        b_coef, r_coef = er.residual_gate_coefficients(w0["post_attention_residual.scale"])
        out_gate = torch.empty_like(rows_l0)
        res_gate.launch(out_post, rows_l0, b_coef, r_coef, out_gate, scalars=[580])
        ref_gate = b_coef * ref_post + r_coef * rows_l0
        torch.cuda.synchronize()
        if not (torch.equal(out_gate, ref_gate)):
            raise RuntimeError('qualification check failed: torch.equal(out_gate, ref_gate)')
        # Zero-row no-op check
        snap_g = out_gate[:2].clone()
        res_gate.launch(out_post, rows_l0, b_coef, r_coef, out_gate, scalars=[0])
        pre_norm.launch(rows_l0, w0["attention_norm.weight"], out_pre, scalars=[0])
        post_norm.launch(branch, w0["post_attention_norm.weight"], out_post, scalars=[0])
        torch.cuda.synchronize()
        if not (torch.equal(out_gate[:2], snap_g)):
            raise RuntimeError('qualification check failed: torch.equal(out_gate[:2], snap_g)')
        results["attention_norm_residual"]["norm_and_residual_bitwise_exact"] = True

        # Attention across heads (32, 64), kind (full, swa), kv_cache (bf16, fp8, i8)
        def pack_kv_ref(k, v, fmt):
            g = k.size(1)
            if fmt == "bf16":
                return torch.cat((k.flatten(1), v.flatten(1)), 1), k, v
            if fmt == "i8":
                layout = integer_record_layout(g, 128, 128, fmt)
                recs = pack_gqa_record_torch(k, v, layout)
                return (recs, *unpack_gqa_record_torch(recs, layout))
            kv = torch.stack((k, v), 1).float()
            amax = kv.abs().amax(-1, keepdim=True)
            # Use exact IEEE FP32 division (div_rn_f32), avoiding CUDA ATen's scalar-recip fastpath.
            sc = torch.where(amax > 0, torch.div(amax, torch.full_like(amax, 448.0)), torch.ones_like(amax))
            pay = torch.div(kv, sc).to(torch.float8_e4m3fn)
            wide = (pay.float() * sc).bfloat16()
            recs = torch.cat((pay.view(torch.uint8).flatten(1), sc.view(torch.uint8).flatten(1)), 1)
            return recs, wide[:, 0], wide[:, 1]

        def apply_interleaved_rope_ref(x_bh, cos_t, sin_t):
            # Ergo uses interleaved pair RoPE: (x[2i], x[2i+1]) rotated by (cos[i], sin[i])
            x_f = x_bh.float()
            x0, x1 = x_f[..., 0::2], x_f[..., 1::2]
            c = cos_t.unsqueeze(1)
            s = sin_t.unsqueeze(1)
            y0 = (x0 * c - x1 * s).bfloat16()
            y1 = (x1 * c + x0 * s).bfloat16()
            return torch.stack((y0, y1), dim=-1).flatten(-2)

        attn_cases = []
        n_tok = 580
        pos = torch.arange(n_tok, dtype=torch.int64, device=device)
        cos_t, sin_t = ea.rotary_tables(pos)
        q_all, k_all, v_all = fused.reshape(n_tok, 80, 128).split([64, 8, 8], dim=1)

        for heads in (32, 64):
            g = heads // 8
            q_s, k_s, v_s = q_all[:, -heads:], k_all[:, -g:], v_all[:, -g:]
            qkv_in = torch.cat((q_s, k_s, v_s), dim=1).flatten(1).contiguous()
            q_ref = F.rms_norm(q_s.float(), (128,), weight=w0["attention.q_norm.weight"], eps=EPS).bfloat16()
            k_ref = F.rms_norm(k_s.float(), (128,), weight=w0["attention.k_norm.weight"], eps=EPS).bfloat16()
            for kind in ("full", "swa"):
                q_e = apply_interleaved_rope_ref(q_ref, cos_t, sin_t) if kind == "swa" else q_ref
                k_e = apply_interleaved_rope_ref(k_ref, cos_t, sin_t) if kind == "swa" else k_ref
                for fmt in ("bf16", "fp8", "i8"):
                    rec_ref, k_dec, v_dec = pack_kv_ref(k_e.contiguous(), v_s.contiguous(), fmt)
                    p_post = ea.compile_ergo_qkv_post_aot(heads=heads, kind=kind, kv_cache=fmt)
                    p_attn = ea.compile_ergo_attention_aot(heads=heads, kind=kind, kv_cache=fmt)
                    q_out = torch.empty_like(q_e)
                    recs = torch.empty_like(rec_ref)
                    p_post.launch(qkv_in, w0["attention.q_norm.weight"], w0["attention.k_norm.weight"], pos, cos_t, sin_t, pos, q_out, recs, scalars=[n_tok])
                    torch.cuda.synchronize()
                    if not (torch.equal(q_out, q_e)):
                        raise RuntimeError(str(f"qkv_post q mismatch h={heads} {kind} {fmt}"))
                    if not (torch.equal(recs, rec_ref)):
                        raise RuntimeError(str(f"qkv_post kv mismatch h={heads} {kind} {fmt}"))

                    a_out = torch.empty_like(q_out)
                    if kind == "full":
                        table = torch.arange((n_tok + 63) // 64, device=device, dtype=torch.int32)
                        pool = recs.new_empty((len(table) * 64, recs.shape[1]))
                        pool[:n_tok].copy_(recs)
                        p_attn.launch(q_out, pool, pos, table, a_out, scalars=[n_tok, 0])
                        # Single-row decode invariance
                        for t in (63, 64, 511, 512, 575, 576, n_tok - 1):
                            one = torch.empty_like(a_out[t : t + 1])
                            p_attn.launch(q_out[t:], pool, pos[t:], table, one, scalars=[1, 0])
                            torch.cuda.synchronize()
                            if not (torch.equal(one[0], a_out[t])):
                                raise RuntimeError('qualification check failed: torch.equal(one[0], a_out[t])')
                    else:
                        p_commit = ea.compile_ergo_swa_commit_aot(heads=heads, kv_cache=fmt)
                        slots = pos % 576
                        first = torch.zeros((n_tok,), device=device, dtype=torch.int32)
                        ring = torch.empty_like(rec_ref[:576])
                        p_attn.launch(q_out, recs, ring, pos, slots, first, a_out, scalars=[n_tok])
                        for lo, hi in zip((0, 511, 512, 575, 576), (511, 512, 575, 576, n_tok)):
                            chunk = torch.empty_like(a_out[lo:hi])
                            p_attn.launch(q_out[lo:], recs[lo:], ring, pos[lo:], slots[lo:], first, chunk, scalars=[hi - lo])
                            torch.cuda.synchronize()
                            if not (torch.equal(chunk, a_out[lo:hi])):
                                raise RuntimeError('qualification check failed: torch.equal(chunk, a_out[lo:hi])')
                            p_commit.launch(recs[lo:], ring, slots[lo:], first, scalars=[hi - lo])
                        torch.cuda.synchronize()
                        if not (torch.equal(ring[slots[-576:]], recs[-576:])):
                            raise RuntimeError('qualification check failed: torch.equal(ring[slots[-576:]], recs[-576:])')

                    # Independent F32 softmax / BF16-PV oracle on last query + exact 1-key gate
                    if not (torch.equal(a_out[0], v_dec[0].repeat_interleave(8, dim=0))):
                        raise RuntimeError('qualification check failed: torch.equal(a_out[0], v_dec[0].repeat_interleave(8, dim=0))')
                    lo = max(0, n_tok - 512) if kind == "swa" else 0
                    keys = k_dec[lo:].repeat_interleave(8, 1).transpose(0, 1).float()
                    vals = v_dec[lo:].repeat_interleave(8, 1).transpose(0, 1).float()
                    sc = (q_out[-1].float().unsqueeze(1) @ keys.transpose(1, 2)) * (128 ** -0.5)
                    prob = sc.softmax(-1).bfloat16().float()
                    direct = (prob @ vals).squeeze(1).bfloat16()
                    rel_l2 = float((direct.float() - a_out[-1].float()).norm() / direct.float().norm())
                    if not (rel_l2 < 1.0 / 128.0):
                        raise RuntimeError(str((heads, kind, fmt, rel_l2)))
                    attn_cases.append({"heads": heads, "kind": kind, "kv_cache": fmt, "rel_l2": round(rel_l2, 7), "qkv_post_exact": True, "decode_invariance_exact": True})
        results["attention_norm_residual"]["attention_cases"] = attn_cases
        print(f"  PASS all {len(attn_cases)}/12 Ergo attention (heads 32/64 x full/swa x bf16/fp8/i8) + norm + residual gate!")

        # 7. BIG-PID 64-bit Addressing Check (> 2^31 bytes pool offset!) on GB10 128 GiB unified memory
        print("[oracle] Running BIG-PID 64-bit addressing checks (live pages/slots parked past 2^31 bytes)...")
        big_pid_results = {}
        heads = 64
        g = 8
        q_s, k_s, v_s = q_all[:, -heads:], k_all[:, -g:], v_all[:, -g:]
        qkv_in = torch.cat((q_s, k_s, v_s), dim=1).flatten(1).contiguous()

        for fmt in ("bf16", "fp8", "i8"):
            p_post_full = ea.compile_ergo_qkv_post_aot(heads=heads, kind="full", kv_cache=fmt)
            p_attn_full = ea.compile_ergo_attention_aot(heads=heads, kind="full", kv_cache=fmt)
            rec_bytes = int(p_post_full.geometry["record_bytes"])
            page_bytes = 64 * rec_bytes
            # Ensure live pages start strictly past 2^31 bytes!
            pages_past_2gb = (2**31) // page_bytes + 64
            num_live_pages = (n_tok + 63) // 64  # 10 pages
            total_pages = pages_past_2gb + num_live_pages + 32
            row_cols = rec_bytes // 2 if fmt == "bf16" else rec_bytes
            pool_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8

            # Low-pid baseline
            low_table = torch.arange(num_live_pages, dtype=torch.int32, device=device)
            low_slots = pos.clone()
            low_pool = torch.empty((num_live_pages * 64, row_cols), dtype=pool_dtype, device=device)
            q_low = torch.empty((n_tok, heads, 128), dtype=torch.bfloat16, device=device)
            p_post_full.launch(qkv_in, w0["attention.q_norm.weight"], w0["attention.k_norm.weight"], pos, cos_t, sin_t, low_slots, q_low, low_pool, scalars=[n_tok])
            out_low = torch.empty_like(q_low)
            p_attn_full.launch(q_low, low_pool, pos, low_table, out_low, scalars=[n_tok, 0])
            torch.cuda.synchronize()

            # High-pid pool parked past 2^31 bytes (both qkv_post slot writes AND paged attention reads!)
            high_pages = torch.tensor([pages_past_2gb + i * 3 for i in range(num_live_pages)], dtype=torch.int32, device=device)
            if not (int(high_pages[0].item()) * page_bytes > 2**31):
                raise RuntimeError(str("Must exceed 2^31 bytes!"))
            high_slots = high_pages[pos // 64].to(torch.int64) * 64 + (pos % 64)
            big_pool = torch.empty((total_pages * 64, row_cols), dtype=pool_dtype, device=device)
            q_high = torch.empty_like(q_low)
            p_post_full.launch(qkv_in, w0["attention.q_norm.weight"], w0["attention.k_norm.weight"], pos, cos_t, sin_t, high_slots, q_high, big_pool, scalars=[n_tok])
            out_high = torch.empty_like(q_low)
            p_attn_full.launch(q_high, big_pool, pos, high_pages, out_high, scalars=[n_tok, 0])
            torch.cuda.synchronize()

            if not (torch.equal(q_high, q_low)):
                raise RuntimeError(str(f"big-pid qkv_post query mismatch {fmt}"))
            if not (torch.equal(out_high, out_low)):
                raise RuntimeError(str(f"big-pid full attention mismatch {fmt}"))
            # Also single-row decode at tail past 2^31
            one_high = torch.empty_like(out_high[-1:])
            p_attn_full.launch(q_high[-1:], big_pool, pos[-1:], high_pages, one_high, scalars=[1, 0])
            torch.cuda.synchronize()
            if not (torch.equal(one_high[0], out_low[-1])):
                raise RuntimeError(str(f"big-pid decode mismatch {fmt}"))

            byte_off = int(high_pages[0].item()) * page_bytes
            big_pid_results[f"full_{fmt}"] = {
                "record_bytes": rec_bytes,
                "page_bytes": page_bytes,
                "first_live_pid": int(high_pages[0].item()),
                "first_live_byte_offset": byte_off,
                "exceeds_2GiB": byte_off > 2**31,
                "pool_gib": round(big_pool.numel() * big_pool.element_size() / (1024**3), 3),
                "bitwise_exact_vs_low_pid": True,
            }
            del big_pool, low_pool
            torch.cuda.empty_cache()

            # SWA ring past 2^31 bytes (ring_rows = 576)
            p_post_swa = ea.compile_ergo_qkv_post_aot(heads=heads, kind="swa", kv_cache=fmt)
            p_attn_swa = ea.compile_ergo_attention_aot(heads=heads, kind="swa", kv_cache=fmt)
            p_commit_swa = ea.compile_ergo_swa_commit_aot(heads=heads, kv_cache=fmt)
            ring_bytes = 576 * rec_bytes
            ring_id_past_2gb = (2**31) // ring_bytes + 8
            total_rings = ring_id_past_2gb + 2
            q_swa = torch.empty_like(q_low)
            step_recs = torch.empty((n_tok, row_cols), dtype=pool_dtype, device=device)
            p_post_swa.launch(qkv_in, w0["attention.q_norm.weight"], w0["attention.k_norm.weight"], pos, cos_t, sin_t, pos, q_swa, step_recs, scalars=[n_tok])

            first = torch.zeros((n_tok,), dtype=torch.int32, device=device)
            low_ring = torch.empty((576, row_cols), dtype=pool_dtype, device=device)
            low_rslots = pos % 576
            out_swa_low = torch.empty_like(q_swa)
            p_commit_swa.launch(step_recs[:512], low_ring, low_rslots[:512], first[:512], scalars=[512])
            p_attn_swa.launch(q_swa[512:], step_recs[512:], low_ring, pos[512:], low_rslots[512:], first[512:], out_swa_low[512:], scalars=[n_tok - 512])
            torch.cuda.synchronize()

            big_rings = torch.empty((total_rings * 576, row_cols), dtype=pool_dtype, device=device)
            high_rslots = torch.tensor(ring_id_past_2gb * 576, dtype=torch.int64, device=device) + (pos % 576)
            if not (int(high_rslots[0].item()) * rec_bytes > 2**31):
                raise RuntimeError('qualification check failed: int(high_rslots[0].item()) * rec_bytes > 2**31')
            out_swa_high = torch.empty_like(q_swa)
            p_commit_swa.launch(step_recs[:512], big_rings, high_rslots[:512], first[:512], scalars=[512])
            p_attn_swa.launch(q_swa[512:], step_recs[512:], big_rings, pos[512:], high_rslots[512:], first[512:], out_swa_high[512:], scalars=[n_tok - 512])
            torch.cuda.synchronize()
            if not (torch.equal(out_swa_high[512:], out_swa_low[512:])):
                raise RuntimeError(str(f"big-pid SWA mismatch {fmt}"))
            big_pid_results[f"swa_{fmt}"] = {
                "record_bytes": rec_bytes,
                "ring_bytes": ring_bytes,
                "ring_id": int(ring_id_past_2gb),
                "first_live_byte_offset": int(high_rslots[0].item()) * rec_bytes,
                "exceeds_2GiB": int(high_rslots[0].item()) * rec_bytes > 2**31,
                "pool_gib": round(big_rings.numel() * big_rings.element_size() / (1024**3), 3),
                "bitwise_exact_vs_low_pid": True,
            }
            del big_rings, low_ring, step_recs
            torch.cuda.empty_cache()

        results["big_pid_64bit"] = big_pid_results
        print("  PASS all 6/6 BIG-PID 64-bit addressing checks (full + swa x bf16/fp8/i8 past 2 GiB)!")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # 8. CUDA Graph Capture/Replay & Frozen Kernel Resolution (0 recompiles, 0 replay allocations, graph == eager, in-place mutation)
    print("[oracle] Verifying CUDA Graph capture/replay under kernel_resolution_guard (0 recompiles, 0 replay allocs)...")
    graph_results = {}
    graph_ms = (0, 1, 8, 64, 256, 2752, 4096)
    for w, begin, inp in ((672, 3424, "fp8"), (704, 0, "fp8"), (1024, 0, "fp8"), (2048, 0, "bf16")):
        planes = weights.slice_gpu(begin, w, device)
        src_base = x_fp8_gpu if inp == "fp8" else x_bf16_gpu
        for fmt in WIRE_FORMATS:
            prog = programs[(w, inp, fmt)]
            comb = combine_progs[fmt]
            scratch = torch.empty(prog.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device=device)
            record_cols = HIDDEN if fmt == "bf16" else prog.geometry["row_bytes"]
            out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8

            # Fixed-address buffers for graph capture & mutation
            src_buf = src_base.clone()
            ids_buf = real_ids_gpu.clone()
            rm_buf = torch.arange(4096, dtype=torch.int32, device=device).view(torch.uint32)
            out_buf = torch.empty((4096, TOPK, record_cols), dtype=out_dtype, device=device)
            comb_out = torch.empty((4096, HIDDEN), dtype=torch.bfloat16, device=device)
            table_buf = torch.tensor([out_buf.data_ptr()], dtype=torch.int64, device=device)
            alt_buf = torch.empty_like(out_buf)

            # Warmup once on non-default stream before guard
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                prog.launch(src_buf, ids_buf, *planes, rm_buf, out_buf, scratch, scalars=(16, 4096))
                comb.launch(table_buf, rm_buf, ids_buf.view(torch.uint32), real_gamma_gpu, scale_gpu, comb_out, scalars=(1, 16, 4096))
            stream.synchronize()

            tested_ms = []
            with kernel_resolution_guard(f"ergo_sm121_graph_w{w}_{fmt}"):
                for m in graph_ms:
                    # Capture graph for live count m reusing the exact same precompiled callable!
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        prog.launch(src_buf, ids_buf, *planes, rm_buf, out_buf, scratch, scalars=(m, 4096))
                        comb.launch(table_buf, rm_buf, ids_buf.view(torch.uint32), real_gamma_gpu, scale_gpu, comb_out, scalars=(1, m, 4096))
                    stream.synchronize()

                    # Eager reference for live count m
                    eager_part = torch.full_like(out_buf[: max(m, 1)], 0xA5 if out_dtype == torch.uint8 else 3.0)
                    eager_comb = torch.full_like(comb_out[: max(m, 1)], 3.0)
                    if m > 0:
                        prog.launch(src_buf, ids_buf, *planes, rm_buf, eager_part, scratch, scalars=(m, 4096))
                        t_e = torch.tensor([eager_part.data_ptr()], dtype=torch.int64, device=device)
                        comb.launch(t_e, rm_buf, ids_buf.view(torch.uint32), real_gamma_gpu, scale_gpu, eager_comb, scalars=(1, m, 4096))
                    torch.cuda.synchronize()

                    # Poison graph outputs & measure replay allocations
                    out_buf[: max(m, 1)].fill_(0xA5 if out_dtype == torch.uint8 else 3.0)
                    comb_out[: max(m, 1)].fill_(3.0)
                    torch.cuda.synchronize()
                    st0 = torch.cuda.memory_stats(device)
                    alloc0 = st0["allocation.all.allocated"]
                    bytes0 = st0["allocated_bytes.all.current"]
                    with torch.cuda.stream(stream):
                        g.replay()
                    stream.synchronize()
                    st1 = torch.cuda.memory_stats(device)
                    if not (st1["allocation.all.allocated"] == alloc0):
                        raise RuntimeError(str(f"Replay allocated tensors! w={w} fmt={fmt} M={m}"))
                    if not (st1["allocated_bytes.all.current"] == bytes0):
                        raise RuntimeError(str(f"Replay changed allocated bytes!"))

                    if m == 0:
                        if not (torch.equal(out_buf[:1], eager_part[:1])):
                            raise RuntimeError('qualification check failed: torch.equal(out_buf[:1], eager_part[:1])')
                        if not (torch.equal(comb_out[:1], eager_comb[:1])):
                            raise RuntimeError('qualification check failed: torch.equal(comb_out[:1], eager_comb[:1])')
                    else:
                        if not (torch.equal(out_buf[:m], eager_part[:m])):
                            raise RuntimeError(str(f"graph!=eager partial w={w} fmt={fmt} M={m}"))
                        if not (torch.equal(comb_out[:m], eager_comb[:m])):
                            raise RuntimeError(str(f"graph!=eager combine w={w} fmt={fmt} M={m}"))

                    # On M=64, mutate runtime row_map & src in place and verify graph reflects mutated data!
                    if m == 64:
                        rm_buf[:64].copy_(torch.arange(63, -1, -1, dtype=torch.int32, device=device).view(torch.uint32))
                        out_buf[:64].fill_(0x5A if out_dtype == torch.uint8 else -2.0)
                        comb_out[:64].fill_(-2.0)
                        with torch.cuda.stream(stream):
                            g.replay()
                        stream.synchronize()
                        # Reversed row_map puts eager row (63-i) into partial[i], while combine scatters to comb_out[row_map[i]]!
                        if not (torch.equal(out_buf[:64], eager_part[:64].flip(0))):
                            raise RuntimeError('qualification check failed: torch.equal(out_buf[:64], eager_part[:64].flip(0))')
                        if not (torch.equal(comb_out[:64], eager_comb[:64])):
                            raise RuntimeError('qualification check failed: torch.equal(comb_out[:64], eager_comb[:64])')
                        # Restore row_map
                        rm_buf[:64].copy_(torch.arange(64, dtype=torch.int32, device=device).view(torch.uint32))
                    tested_ms.append(m)
                    del g
            graph_results[f"w{w}_{inp}_{fmt}"] = {
                "live_row_counts_reused_frozen": tested_ms,
                "zero_recompiles": True,
                "zero_replay_allocations": True,
                "graph_eq_eager_bitwise": True,
                "in_place_mutation_verified": True,
            }
        del planes
        torch.cuda.empty_cache()

    results["cuda_graphs_frozen"] = graph_results
    results["gpu_post"] = query_gpu_telemetry()
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[oracle] ALL CHECKS PASSED! Saved receipt to {out_json}")
    return results


# ---------------------------------------------------------------------------
# Mode 2: Compute-Sanitizer Workload Driver
# ---------------------------------------------------------------------------

def run_sanitizer_workload(weights: ErgoRealWeights, tool_tag: str) -> None:
    """Exercise all SM121 Ergo MXFP4, TP combine, expert_reply, and attention/norm/residual kernels under compute-sanitizer."""
    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot
    from b12x.integration.cuteafd import ergo_attention as ea
    from b12x.integration.cuteafd import ergo_residual as er
    from b12x.moe._shared.kernels.w4a16.expert_reply import (
        compile_expert_reply_aot,
        compile_expert_reply_reduce_aot,
    )

    device = torch.device("cuda")
    x_bf16 = weights.x_bf16.to(device)
    x_fp8 = encode_wire_torch(x_bf16, "fp8")
    ids_base = weights.real_ids.to(device)
    gamma = weights.real_gamma.to(device)
    scale = weights.expert_output_norm_scale.to(device)

    # Required row counts: decode (1, 64), zero/boundary (0, 17, 256), wide (2048, 2752, 4096)
    san_ms = (0, 1, 17, 64, 256, 2048, 2752, 4096)
    print(f"[sanitizer:{tool_tag}] Running MXFP4 partials + TP combine across M={san_ms}...")
    comb_progs = {fmt: compile_ergo_tp_combine_aot(format=fmt) for fmt in WIRE_FORMATS}

    # Test ALL 3 Spark widths (672, 704, 1024) + coordinator width (2048) x all 3 wire formats!
    # For racecheck/synccheck (which are slower), run all 3 formats on w=672 (odd K32 tail) and representative formats on 704, 1024, 2048 across ALL san_ms!
    if tool_tag == "memcheck":
        configs = [
            (672, 3424, "fp8", WIRE_FORMATS),
            (704, 0, "fp8", WIRE_FORMATS),
            (1024, 0, "fp8", WIRE_FORMATS),
            (2048, 0, "bf16", WIRE_FORMATS),
        ]
    else:
        configs = [
            (672, 3424, "fp8", WIRE_FORMATS),
            (704, 0, "fp8", ("bf16", "fp8")),
            (1024, 0, "fp8", ("nvfp4",)),
            (2048, 0, "bf16", ("bf16",)),
        ]

    for w, begin, inp, fmts in configs:
        planes = weights.slice_gpu(begin, w, device)
        src = x_fp8 if inp == "fp8" else x_bf16
        for fmt in fmts:
            prog = compile_ergo_mxfp4_partials_aot(slice_width=w, input_format=inp, format=fmt, max_rows=4096)
            comb = comb_progs[fmt]
            scratch = torch.empty(prog.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device=device)
            record_cols = HIDDEN if fmt == "bf16" else prog.geometry["row_bytes"]
            out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
            out = torch.empty((4096, TOPK, record_cols), dtype=out_dtype, device=device)
            comb_out = torch.empty((4096, HIDDEN), dtype=torch.bfloat16, device=device)
            table = torch.tensor([out.data_ptr()], dtype=torch.int64, device=device)
            rm = torch.arange(4096, dtype=torch.int32, device=device).view(torch.uint32)

            # Include masked slots on M=17 AND row_map=-1 sentinel to exercise sign-extension guards under sanitizer!
            ids_masked = ids_base[:17].clone()
            ids_masked[0, 0] = -1
            ids_masked[16, 7] = 256
            rm_sentinel = torch.tensor([-1, 0], dtype=torch.int32, device=device).view(torch.uint32)

            for m in san_ms:
                cur_ids = ids_masked if m == 17 else ids_base[: max(m, 1)]
                prog.launch(src[: max(m, 1)], cur_ids, *planes, rm[:m], out[: max(m, 1)], scratch, scalars=(m, m))
                comb.launch(table, rm[:m], cur_ids.view(torch.uint32), gamma[: max(m, 1)], scale, comb_out[: max(m, 1)], scalars=(1, m, m))
            # Sentinel row_map = 0xFFFFFFFF (-1) under sanitizer
            prog.launch(src[:2], ids_base[:2], *planes, rm_sentinel, out[:2], scratch, scalars=(2, 2))
            comb.launch(table, rm_sentinel, ids_base[:2].view(torch.uint32), gamma[:2], scale, comb_out[:2], scalars=(1, 2, 2))
            # Also out-of-range capacity guard (4097)
            prog.launch(src, ids_base, *planes, rm, out, scratch, scalars=(4097, 4096))
            torch.cuda.synchronize()
            print(f"  [sanitizer:{tool_tag}] clean: w={w} inp={inp} fmt={fmt} M={san_ms}+4097")
        del planes
        torch.cuda.empty_cache()

    # Shared expert_reply codecs at H=8192 across M=(0, 1, 17, 64, 256, 2048, 2752, 4096)
    rp_q = compile_expert_reply_aot(quantize=True)
    rp_s = compile_expert_reply_aot(stage=True)
    rp_d = compile_expert_reply_aot()
    rp_r = compile_expert_reply_reduce_aot()
    wire = torch.empty((4096, HIDDEN + HIDDEN // 32), dtype=torch.uint8, device=device)
    stg = torch.empty_like(wire)
    dec = torch.empty((4096, HIDDEN), dtype=torch.bfloat16, device=device)
    red_out = torch.empty((4096, HIDDEN), dtype=torch.bfloat16, device=device)
    for fmt_id in (1, 2):
        mode = torch.tensor([fmt_id], dtype=torch.uint32, device=device)
        for m in san_ms:
            rp_q.launch(x_bf16[: max(m, 1)], wire[: max(m, 1)], None, scalars=(m, HIDDEN, fmt_id))
            rp_s.launch(wire[: max(m, 1)], stg[: max(m, 1)], mode, scalars=(m, HIDDEN, -1))
            rp_d.launch(stg[: max(m, 1)], dec[: max(m, 1)], mode, scalars=(m, HIDDEN, -1))
            rp_r.launch(wire[: max(m, 1)], stg[: max(m, 1)], None, None, None, None, None, None, x_bf16[: max(m, 1)], red_out[: max(m, 1)], mode, scalars=(m, HIDDEN, 2, 1, -1))
    torch.cuda.synchronize()
    print(f"  [sanitizer:{tool_tag}] clean: expert_reply_{{quantize,stage,dequantize,reduce}} H=8192 M={san_ms}")

    # Ergo norm, residual gate, QKV post, full/swa attention
    w0 = weights.load_layer0_attention(device)
    rows_l0 = weights.tok_emb_f32[:64].to(device)
    pre_n = er.compile_ergo_norm_aot(op="pre")
    post_n = er.compile_ergo_norm_aot(op="post")
    rg = er.compile_ergo_residual_gate_aot()
    out_pre = torch.empty((64, HIDDEN), dtype=torch.bfloat16, device=device)
    out_post = torch.empty((64, HIDDEN), dtype=torch.float32, device=device)
    b_c, r_c = er.residual_gate_coefficients(w0["post_attention_residual.scale"])
    for m in (0, 1, 17, 64):
        pre_n.launch(rows_l0, w0["attention_norm.weight"], out_pre, scalars=[m])
        post_n.launch(out_pre, w0["post_attention_norm.weight"], out_post, scalars=[m])
        rg.launch(out_post, rows_l0, b_c, r_c, out_post, scalars=[m])
    # Compute QKV projection on CPU so compute-sanitizer checks only Ergo kernels (not cuBLASLt barrier pools).
    fused = F.linear(
        F.rms_norm(weights.tok_emb_f32[:64], (HIDDEN,), weight=w0["attention_norm.weight"].cpu(), eps=EPS).bfloat16(),
        w0["attention.wqkv.weight"].cpu(),
    ).to(device)
    pos = torch.arange(64, dtype=torch.int64, device=device)
    cos_t, sin_t = ea.rotary_tables(pos)
    for kind in ("full", "swa"):
        for fmt in ("bf16", "fp8", "i8"):
            p_post = ea.compile_ergo_qkv_post_aot(heads=64, kind=kind, kv_cache=fmt)
            p_attn = ea.compile_ergo_attention_aot(heads=64, kind=kind, kv_cache=fmt)
            rb = int(p_post.geometry["record_bytes"])
            rc = rb // 2 if fmt == "bf16" else rb
            dt = torch.bfloat16 if fmt == "bf16" else torch.uint8
            q_o = torch.empty((64, 64, 128), dtype=torch.bfloat16, device=device)
            kv_o = torch.empty((64, rc), dtype=dt, device=device)
            a_o = torch.empty_like(q_o)
            p_post.launch(fused, w0["attention.q_norm.weight"], w0["attention.k_norm.weight"], pos, cos_t, sin_t, pos, q_o, kv_o, scalars=[64])
            if kind == "full":
                tbl = torch.zeros((1,), dtype=torch.int32, device=device)
                p_attn.launch(q_o, kv_o, pos, tbl, a_o, scalars=[64, 0])
                p_attn.launch(q_o, kv_o, pos, tbl, a_o, scalars=[0, 0])
            else:
                p_com = ea.compile_ergo_swa_commit_aot(heads=64, kv_cache=fmt)
                ring = torch.empty((576, rc), dtype=dt, device=device)
                first = torch.zeros((64,), dtype=torch.int32, device=device)
                p_attn.launch(q_o, kv_o, ring, pos, pos, first, a_o, scalars=[64])
                p_com.launch(kv_o, ring, pos, first, scalars=[64])
                p_attn.launch(q_o, kv_o, ring, pos, pos, first, a_o, scalars=[0])
    torch.cuda.synchronize()
    print(f"  [sanitizer:{tool_tag}] clean: ergo norm/residual/attention (full+swa x bf16/fp8/i8)")


# ---------------------------------------------------------------------------
# Mode 3: Cubin Resource Usage Audit (cuobjdump --dump-resource-usage)
# ---------------------------------------------------------------------------

def extract_embedded_cubins(blob: bytes) -> list[bytes]:
    """Extract embedded EM_CUDA (e_machine=190) ELF64 cubins from CuTe DSL .o or linked .so."""
    cubins: list[bytes] = []
    pos = 0
    n = len(blob)
    while True:
        idx = blob.find(b"\x7fELF", pos)
        if idx < 0:
            break
        if idx + 64 <= n:
            ei_class = blob[idx + 4]
            e_machine = struct.unpack_from("<H", blob, idx + 18)[0]
            if ei_class == 2 and e_machine == 190:
                e_phoff = struct.unpack_from("<Q", blob, idx + 32)[0]
                e_shoff = struct.unpack_from("<Q", blob, idx + 40)[0]
                e_phentsize = struct.unpack_from("<H", blob, idx + 54)[0]
                e_phnum = struct.unpack_from("<H", blob, idx + 56)[0]
                e_shentsize = struct.unpack_from("<H", blob, idx + 58)[0]
                e_shnum = struct.unpack_from("<H", blob, idx + 60)[0]
                end = max(e_shoff + e_shentsize * e_shnum, e_phoff + e_phentsize * e_phnum)
                for i in range(e_phnum):
                    ph = idx + e_phoff + i * e_phentsize
                    if ph + 40 <= n:
                        p_off = struct.unpack_from("<Q", blob, ph + 8)[0]
                        p_filesz = struct.unpack_from("<Q", blob, ph + 32)[0]
                        end = max(end, p_off + p_filesz)
                for i in range(e_shnum):
                    sh = idx + e_shoff + i * e_shentsize
                    if sh + 40 <= n:
                        sh_type = struct.unpack_from("<I", blob, sh + 4)[0]
                        sh_off = struct.unpack_from("<Q", blob, sh + 24)[0]
                        sh_sz = struct.unpack_from("<Q", blob, sh + 32)[0]
                        if sh_type != 8:  # skip SHT_NOBITS
                            end = max(end, sh_off + sh_sz)
                if end > 64 and idx + end <= n:
                    cubins.append(blob[idx : idx + end])
                    pos = idx + end
                    continue
        pos = idx + 4
    return cubins


def cuobjdump_blob_resources(blob_path: Path) -> list[dict]:
    cubins = extract_embedded_cubins(blob_path.read_bytes())
    funcs: list[dict] = []
    with tempfile.TemporaryDirectory() as td:
        for i, c in enumerate(cubins):
            cp = Path(td) / f"k{i}.cubin"
            cp.write_bytes(c)
            raw = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(cp)], text=True)
            funcs.extend(parse_cuobjdump_resources(raw))
    return funcs


def parse_cuobjdump_resources(text: str) -> list[dict]:
    entries = []
    cur_func = None
    for line in text.splitlines():
        m_fn = re.match(r"\s*Function\s+([^:]+):", line)
        if m_fn:
            cur_func = m_fn.group(1).strip()
            continue
        m_res = re.search(
            r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)\s+CONSTANT\[0\]:(\d+).*?TEXTURE:(\d+)\s+SURFACE:(\d+)\s+SAMPLER:(\d+)",
            line,
        )
        if m_res and cur_func:
            entries.append(
                {
                    "function": cur_func,
                    "reg": int(m_res.group(1)),
                    "stack": int(m_res.group(2)),
                    "shared": int(m_res.group(3)),
                    "local": int(m_res.group(4)),
                    "const0": int(m_res.group(5)),
                }
            )
            cur_func = None
    return entries


def run_cubin_audit(out_dir: Path, linked_dso: str | None) -> dict:
    from b12x.integration.cuteafd._common import exportable_compilation
    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot
    from b12x.integration.cuteafd.ergo_exl3_rank import compile_ergo_exl3_rank_aot, compile_ergo_exl3_route_rows_aot
    from b12x.integration.cuteafd import ergo_attention as ea
    from b12x.integration.cuteafd import ergo_residual as er
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    from b12x.moe._shared.kernels.w4a16.expert_reply import (
        compile_expert_reply_aot,
        compile_expert_reply_reduce_aot,
    )

    obj_dir = out_dir / "exported_sm121_objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"exported_objects": [], "linked_dso_audit": None}

    specs = []
    # All 9 SM121 Spark MXFP4 partial programs + representative BF16 coordinator widths
    for w, inp in ((672, "fp8"), (704, "fp8"), (1024, "fp8"), (2048, "bf16"), (4096, "bf16")):
        for fmt in WIRE_FORMATS:
            specs.append((f"ergo_mxfp4_{inp}_w{w}_partials_{fmt}", "mxfp4", lambda w=w, inp=inp, fmt=fmt: compile_ergo_mxfp4_partials_aot(slice_width=w, input_format=inp, format=fmt, max_rows=4096)))
    # All 3 Ergo TP combine programs
    for fmt in WIRE_FORMATS:
        specs.append((f"ergo_tp_combine_{fmt}", "tp_combine", lambda fmt=fmt: compile_ergo_tp_combine_aot(format=fmt)))
    # All 4 shared generic expert_reply programs
    specs.extend([
        ("expert_reply_quantize", "expert_reply", lambda: compile_expert_reply_aot(quantize=True)),
        ("expert_reply_dequantize", "expert_reply", lambda: compile_expert_reply_aot()),
        ("expert_reply_stage", "expert_reply", lambda: compile_expert_reply_aot(stage=True)),
        ("expert_reply_reduce", "expert_reply", lambda: compile_expert_reply_reduce_aot()),
    ])
    # Representative Ergo norm / residual / attention programs
    specs.extend([
        ("ergo_norm_pre", "norm_residual", lambda: er.compile_ergo_norm_aot(op="pre")),
        ("ergo_norm_post", "norm_residual", lambda: er.compile_ergo_norm_aot(op="post")),
        ("ergo_residual_gate", "norm_residual", lambda: er.compile_ergo_residual_gate_aot()),
        ("ergo_qkv_post_h64_full_fp8", "attention", lambda: ea.compile_ergo_qkv_post_aot(heads=64, kind="full", kv_cache="fp8")),
        ("ergo_qkv_post_h64_swa_i8", "attention", lambda: ea.compile_ergo_qkv_post_aot(heads=64, kind="swa", kv_cache="i8")),
        ("ergo_attention_h64_full_fp8", "attention", lambda: ea.compile_ergo_attention_aot(heads=64, kind="full", kv_cache="fp8")),
        ("ergo_attention_h64_swa_i8", "attention", lambda: ea.compile_ergo_attention_aot(heads=64, kind="swa", kv_cache="i8")),
        ("ergo_swa_commit_h64_i8", "attention", lambda: ea.compile_ergo_swa_commit_aot(heads=64, kv_cache="i8")),
    ])
    # Non-checkpoint EXL3 SM121 cubin structural audit (zero fabricated weights!)
    for w in (512, 640, 768, 1024, 2048, 4096):
        specs.append((f"ergo_exl3_rank_{w}", "exl3_cubin_only_pending_192", lambda w=w: compile_ergo_exl3_rank_aot(width=w, max_rows=4096)))
    specs.extend([
        ("ergo_exl3_gather", "exl3_cubin_only_pending_192", lambda: compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=4096)),
        ("ergo_exl3_scatter", "exl3_cubin_only_pending_192", lambda: compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=4096)),
        ("ergo_exl3_partial_bf16", "exl3_cubin_only_pending_192", lambda: compile_expert_partial_aot(width=HIDDEN, topk=TOPK, format="bf16", rotated=False)),
        ("ergo_exl3_partial_nvfp4", "exl3_cubin_only_pending_192", lambda: compile_expert_partial_aot(width=HIDDEN, topk=TOPK, format="nvfp4", rotated=False)),
        ("ergo_exl3_partial_fp8", "exl3_cubin_only_pending_192", lambda: compile_expert_partial_aot(width=HIDDEN, topk=TOPK, format="fp8", rotated=False)),
    ])

    print(f"[cubin] Exporting {len(specs)} SM121 objects and auditing cuobjdump --dump-resource-usage...")
    total_spills = 0
    for name, category, fn in specs:
        with exportable_compilation():
            prog = fn()
            prog.export_to_c(str(obj_dir), name, name)
        obj_path = obj_dir / f"{name}.o"
        sha = hashlib.sha256(obj_path.read_bytes()).hexdigest()
        funcs = cuobjdump_blob_resources(obj_path)
        if not (len(funcs) > 0):
            raise RuntimeError(str(f"No EM_CUDA cubins extracted from {obj_path}"))
        max_reg = max((f["reg"] for f in funcs), default=0)
        max_stack = max((f["stack"] for f in funcs), default=0)
        max_local = max((f["local"] for f in funcs), default=0)
        max_shared = max((f["shared"] for f in funcs), default=0)
        if max_stack > 0 or max_local > 0:
            total_spills += 1
        report["exported_objects"].append(
            {
                "name": name,
                "category": category,
                "obj_sha256": sha,
                "kernel_count": len(funcs),
                "max_reg": max_reg,
                "max_stack": max_stack,
                "max_local": max_local,
                "max_shared": max_shared,
                "zero_spills": (max_stack == 0 and max_local == 0),
                "kernels": funcs,
            }
        )
        print(
            f"  {name:42s} kernels={len(funcs):2d} max_reg={max_reg:3d} "
            f"STACK={max_stack} LOCAL={max_local} SHARED={max_shared:6d}"
        )

    if linked_dso and Path(linked_dso).is_file():
        print(f"[cubin] Auditing sealed SM121 expert DSO: {linked_dso}...")
        funcs_dso = cuobjdump_blob_resources(Path(linked_dso))
        if not (len(funcs_dso) > 0):
            raise RuntimeError(str(f"No EM_CUDA cubins extracted from {linked_dso}"))
        dso_spills = [f for f in funcs_dso if f["stack"] > 0 or f["local"] > 0]
        report["linked_dso_audit"] = {
            "path": linked_dso,
            "sha256": hashlib.sha256(Path(linked_dso).read_bytes()).hexdigest(),
            "kernel_count": len(funcs_dso),
            "max_reg": max((f["reg"] for f in funcs_dso), default=0),
            "max_stack": max((f["stack"] for f in funcs_dso), default=0),
            "max_local": max((f["local"] for f in funcs_dso), default=0),
            "max_shared": max((f["shared"] for f in funcs_dso), default=0),
            "spill_kernels": dso_spills,
            "zero_spills": len(dso_spills) == 0,
        }
        print(
            f"  DSO kernels={len(funcs_dso)} max_reg={report['linked_dso_audit']['max_reg']} "
            f"STACK={report['linked_dso_audit']['max_stack']} LOCAL={report['linked_dso_audit']['max_local']} "
            f"spill_kernels={len(dso_spills)}"
        )

    report["total_exported_objects_with_spills"] = total_spills
    out_path = out_dir / "04_cubin_resources.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[cubin] Audit saved to {out_path} (objects_with_spills={total_spills})")
    return report


# ---------------------------------------------------------------------------
# Mode 4: Warmed Row Curves with Thermal / Clock / Throttle Evidence
# ---------------------------------------------------------------------------

def time_cuda_callable(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    return [float(s.elapsed_time(e)) * 1000.0 for s, e in zip(starts, ends)]  # microseconds


def run_benchmarks(weights: ErgoRealWeights, out_json: Path) -> dict:
    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot

    device = torch.device("cuda")
    x_bf16 = weights.x_bf16.to(device)
    x_fp8 = encode_wire_torch(x_bf16, "fp8")
    gamma = weights.real_gamma.to(device)
    scale = weights.expert_output_norm_scale.to(device)

    report: dict = {
        "gpu_pre": query_gpu_telemetry(),
        "snapshot": weights.snap_dir.name,
        "row_counts": list(BENCH_ROW_COUNTS),
        "roofline_hardware_note": {
            "device": "NVIDIA GB10 (SM121)",
            "memory_bandwidth_gb_s_nominal": 273.0,
            "notes": "Weight bytes per active expert = (up + down + scales) = width * (8192/2 + 8192/32 + 8192/2 + 8192/32) = width * 8704 bytes (e.g. w=672 -> 5.85 MB/expert, 256 experts = 1.497 GB; w=704 -> 6.13 MB/expert, 1.569 GB; w=1024 -> 8.91 MB/expert, 2.282 GB). FLOPs per routed pair = 2 * (8192 * width * 2) = 32768 * width.",
        },
        "mxfp4_partials": [],
        "tp_combine": [],
    }

    # Pre-generate deterministic routes for every (dist, M)
    routes = {}
    for dist in ("uniform", "zipf0.6"):
        for m in BENCH_ROW_COUNTS:
            routes[(dist, m)] = make_routes(dist, m, device, seed=900)

    # Benchmark all 3 SM121 Spark TP widths (672, 704, 1024 fp8-in) + 2048 bf16-in across all 3 wire formats!
    # Full curve (uniform + zipf0.6) for fp8/bf16/nvfp4 on Spark widths; to keep run time crisp (~3-5 min), run all 3 formats on w=672, w=704, w=1024 and bf16 on w=2048.
    bench_configs = [
        (672, 3424, "fp8", ("bf16", "fp8", "nvfp4")),
        (704, 0, "fp8", ("bf16", "fp8", "nvfp4")),
        (1024, 0, "fp8", ("bf16", "fp8", "nvfp4")),
        (2048, 0, "bf16", ("bf16",)),
    ]

    for w, begin, inp, fmts in bench_configs:
        planes = weights.slice_gpu(begin, w, device)
        src = x_fp8 if inp == "fp8" else x_bf16
        bytes_per_expert = w * (HIDDEN // 2 + HIDDEN // 32) * 2  # up + down + scales
        flops_per_pair = 2 * 2 * HIDDEN * w  # up (2*H*w) + down (2*w*H)
        rm_full = torch.arange(4096, dtype=torch.int32, device=device).view(torch.uint32)

        for fmt in fmts:
            prog = compile_ergo_mxfp4_partials_aot(slice_width=w, input_format=inp, format=fmt, max_rows=4096)
            scratch = torch.empty(prog.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device=device)
            record_cols = HIDDEN if fmt == "bf16" else prog.geometry["row_bytes"]
            out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
            out = torch.empty((4096, TOPK, record_cols), dtype=out_dtype, device=device)
            out_row_bytes = int(prog.geometry["row_bytes"])
            in_row_bytes = HIDDEN + HIDDEN // 32 if inp == "fp8" else HIDDEN * 2

            for dist in ("uniform", "zipf0.6"):
                telem_pre = query_gpu_telemetry()
                rows_table = []
                for m in BENCH_ROW_COUNTS:
                    ids_m = routes[(dist, m)]
                    active_experts = int(torch.unique(ids_m).numel())
                    routed_pairs = m * TOPK
                    # Adjust iters for clean measurement without wasting time
                    iters = 40 if m <= 64 else (20 if m <= 1024 else 12)
                    warmup = 8 if m <= 256 else 4

                    def call(m=m, ids_m=ids_m):
                        prog.launch(src[:m], ids_m, *planes, rm_full[:m], out[:m], scratch, scalars=(m, m))

                    samples_us = time_cuda_callable(call, warmup=warmup, iters=iters)
                    s_sorted = sorted(samples_us)
                    med_us = s_sorted[len(s_sorted) // 2]
                    min_us = s_sorted[0]
                    p90_us = s_sorted[int(0.9 * (len(s_sorted) - 1))]

                    total_bytes = active_experts * bytes_per_expert + m * in_row_bytes + routed_pairs * out_row_bytes
                    total_flops = routed_pairs * flops_per_pair
                    eff_gb_s = (total_bytes / 1e9) / (med_us / 1e6)
                    eff_tflops = (total_flops / 1e12) / (med_us / 1e6)

                    rows_table.append(
                        {
                            "M": m,
                            "routed_pairs": routed_pairs,
                            "active_experts": active_experts,
                            "median_us": round(med_us, 2),
                            "min_us": round(min_us, 2),
                            "p90_us": round(p90_us, 2),
                            "us_per_token": round(med_us / m, 3),
                            "us_per_routed_row": round(med_us / routed_pairs, 3),
                            "eff_bw_gb_s": round(eff_gb_s, 1),
                            "eff_tflops": round(eff_tflops, 2),
                            "raw_samples_us": [round(v, 2) for v in samples_us],
                        }
                    )
                telem_post = query_gpu_telemetry()
                report["mxfp4_partials"].append(
                    {
                        "width": w,
                        "input_format": inp,
                        "partial_format": fmt,
                        "routing": dist,
                        "telemetry_pre": telem_pre,
                        "telemetry_post": telem_post,
                        "curve": rows_table,
                    }
                )
                d1 = next(r for r in rows_table if r["M"] == 1)
                d64 = next(r for r in rows_table if r["M"] == 64)
                d2752 = next(r for r in rows_table if r["M"] == 2752)
                d4096 = next(r for r in rows_table if r["M"] == 4096)
                print(
                    f"  [bench] w={w:4d} {inp:4s}->{fmt:5s} {dist:7s} | "
                    f"M=1:{d1['median_us']:7.1f}us ({d1['us_per_routed_row']:5.2f}us/rr) | "
                    f"M=64:{d64['median_us']:8.1f}us ({d64['us_per_routed_row']:5.2f}us/rr) | "
                    f"M=2752:{d2752['median_us']:8.1f}us ({d2752['us_per_routed_row']:5.3f}us/rr, {d2752['eff_tflops']:5.1f} TF/s) | "
                    f"M=4096:{d4096['median_us']:8.1f}us ({d4096['eff_tflops']:5.1f} TF/s) | "
                    f"SM={telem_post['clocks.current.sm']}MHz T={telem_post['temperature.gpu']}C thr={telem_post['clocks_event_reasons.active']}"
                )
        del planes
        torch.cuda.empty_cache()

    # Also benchmark ergo_tp_combine (TP6 = 6 ranks) across all 3 wire formats!
    print("[bench] Measuring ergo_tp_combine (6 ranks) across bf16/fp8/nvfp4...")
    for fmt in WIRE_FORMATS:
        comb = compile_ergo_tp_combine_aot(format=fmt)
        out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
        row_bytes = HIDDEN * 2 if fmt == "bf16" else (HIDDEN + HIDDEN // 32 if fmt == "fp8" else HIDDEN // 2 + HIDDEN // 16)
        cols = HIDDEN if fmt == "bf16" else row_bytes
        rank_bufs = [torch.zeros((4096, TOPK, cols), dtype=out_dtype, device=device) for _ in range(6)]
        table = torch.tensor([b.data_ptr() for b in rank_bufs], dtype=torch.int64, device=device)
        rm = torch.arange(4096, dtype=torch.int32, device=device).view(torch.uint32)
        out = torch.empty((4096, HIDDEN), dtype=torch.bfloat16, device=device)
        ids_u = routes[("uniform", 4096)].view(torch.uint32)
        telem_pre = query_gpu_telemetry()
        curve = []
        for m in (1, 8, 64, 256, 1024, 2752, 4096):
            iters = 40 if m <= 64 else 16
            samples = time_cuda_callable(
                lambda m=m: comb.launch(table, rm[:m], ids_u[:m], gamma[:m], scale, out[:m], scalars=(6, m, m)),
                warmup=6,
                iters=iters,
            )
            med = sorted(samples)[len(samples) // 2]
            bytes_io = 6 * m * TOPK * row_bytes + m * HIDDEN * 2
            curve.append(
                {
                    "M": m,
                    "median_us": round(med, 2),
                    "us_per_token": round(med / m, 3),
                    "eff_bw_gb_s": round((bytes_io / 1e9) / (med / 1e6), 1),
                    "raw_samples_us": [round(v, 2) for v in samples],
                }
            )
        telem_post = query_gpu_telemetry()
        report["tp_combine"].append(
            {"ranks": 6, "format": fmt, "telemetry_pre": telem_pre, "telemetry_post": telem_post, "curve": curve}
        )
        print(
            f"  [bench] ergo_tp_combine_6r_{fmt:5s} | M=1:{curve[0]['median_us']:6.1f}us | "
            f"M=64:{curve[2]['median_us']:7.1f}us | M=2752:{curve[5]['median_us']:8.1f}us ({curve[5]['eff_bw_gb_s']} GB/s) | "
            f"M=4096:{curve[6]['median_us']:8.1f}us ({curve[6]['eff_bw_gb_s']} GB/s)"
        )
        del rank_bufs
        torch.cuda.empty_cache()

    report["gpu_post"] = query_gpu_telemetry()
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[bench] Benchmarks saved to {out_json}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("oracle", "sanitizer", "cubin", "bench"))
    ap.add_argument("--snap", default=os.environ.get("ERGO_CHECKPOINT", DEFAULT_SNAP))
    ap.add_argument("--cache-dir", default=os.environ.get("ERGO_LOCAL_CACHE", ""))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sanitizer-tag", default="memcheck")
    ap.add_argument("--linked-dso", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or None

    if args.mode == "cubin":
        run_cubin_audit(out_dir, args.linked_dso or None)
        return

    weights = ErgoRealWeights(cache_dir, args.snap)
    if args.mode == "oracle":
        run_oracle_and_graphs(weights, out_dir / "02_oracle_graphs_bigpid.json")
    elif args.mode == "sanitizer":
        run_sanitizer_workload(weights, args.sanitizer_tag)
    elif args.mode == "bench":
        run_benchmarks(weights, out_dir / "05_warmed_row_curves.json")


if __name__ == "__main__":
    main()
