"""Shared helpers of the FITQ 2.0 slot tests: the INT8 routed oracle and the N64-major restage of one tier.

The oracle is the A16 routed oracle (``test_fitq_routed_experts.reference_fitq_routed_moe``: exact GPU rotation,
activation and output-rotation helpers, FP32 top-k combine) with its two GEMMs replaced by the bit-exact CPU
INT8 GEMM ``tests/_reference/fitq2_routed_a8_decode.py`` over the CPU-decoded fragments (``fitq2_lowbit`` /
``fitq2_trellis``).
"""
from __future__ import annotations

from dataclasses import is_dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch

from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_routed import FITQ2_TILE_ORDER_N64_MAJOR, restage_fitq2_expert_n64_major
from b12x.moe._shared.trellis_codebooks import trellis_tile_u32
from tests._reference import fitq2_routed_a8_decode as a8ref
from tests.moe import test_nemochonk_ungated_fitq as ungated_fix
from tests.moe.test_mul1_routed_experts import (
    _run_exact_fc2_rot_f32,
    _run_exact_had128_f32,
    _run_exact_inter_rot_act_f16,
)


def _a8_gemm(a16: torch.Tensor, proj) -> torch.Tensor:
    return torch.from_numpy(a8ref.gemm(a16, proj.fragments, proj.scale)).to(a16.device)


def reference_a8_routed_moe(x, topk_ids, topk_weights, gate, up, down, rotations,
                            *, activation: str = "silu", swiglu_limit: float | None = None,
                            output_dtype=torch.bfloat16):
    """``base.reference_fitq_routed_moe`` (gated or ungated) with the INT8 GEMM."""
    m, hidden = x.shape
    top_k = topk_ids.shape[1]
    is_gated = activation not in ("relu2", CLAMPED_RELU2)
    routes = torch.zeros((m, top_k, hidden), dtype=torch.float32, device=x.device)
    ids = topk_ids.cpu().numpy()
    for expert in sorted({int(e) for e in ids.reshape(-1) if int(e) >= 0}):
        where = np.argwhere(ids == expert)
        token = torch.from_numpy(where[:, 0]).to(x.device, torch.long)
        slot = torch.from_numpy(where[:, 1]).to(x.device, torch.long)
        x_e = x.index_select(0, token).to(torch.float16).to(torch.float32)
        rot_u = _run_exact_had128_f32((x_e * rotations.up_suh[expert].float()).half().float()).half()
        if is_gated:
            rot_g = _run_exact_had128_f32((x_e * rotations.gate_suh[expert].float()).half().float()).half()
            act = _run_exact_inter_rot_act_f16(_a8_gemm(rot_g, gate[expert]), _a8_gemm(rot_u, up[expert]),
                                               rotations.intermediate[expert], activation=activation,
                                               swiglu_limit=swiglu_limit)
        else:
            act = ungated_fix._run_exact_inter_rot_ungated_f16(
                _a8_gemm(rot_u, up[expert]), rotations.intermediate[expert],
                activation=activation, swiglu_limit=swiglu_limit,
            )
        routes[token, slot] = _run_exact_fc2_rot_f32(_a8_gemm(act, down[expert]), rotations.down_svh[expert])
    acc = torch.zeros((m, hidden), dtype=torch.float32, device=x.device)
    for s in range(top_k):
        acc = torch.addcmul(acc, routes[:, s], topk_weights[:, s : s + 1].float())
    return acc.to(output_dtype)


def _restage_tier_n64(tier, hidden: int, intermediate: int, bits: int):
    """Restage one input-major tier's packed W13/W2 buffers into N64-major without extra memory."""
    tw = trellis_tile_u32(bits)
    w13_n64 = restage_fitq2_expert_n64_major(
        tier.w13.reshape(-1, hidden // 16, intermediate // 16, tw)
    ).reshape(-1)
    w2_n64 = restage_fitq2_expert_n64_major(
        tier.w2.reshape(-1, intermediate // 16, hidden // 16, tw)
    ).reshape(-1)
    assert w13_n64.nbytes == tier.w13.nbytes and w2_n64.nbytes == tier.w2.nbytes
    if is_dataclass(tier):
        new_trellis = (
            replace(tier.trellis, tile_order=FITQ2_TILE_ORDER_N64_MAJOR)
            if tier.trellis is not None
            else None
        )
        return replace(tier, w13=w13_n64, w2=w2_n64, trellis=new_trellis)
    return SimpleNamespace(**{**vars(tier), "w13": w13_n64, "w2": w2_n64, "tile_order": FITQ2_TILE_ORDER_N64_MAJOR})
